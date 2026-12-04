"""The spin CA-LDA of a cluster on the device (``PARSEC_DEVICE_SPIN_XC_CLUSTERS``, 2026-11-28).

The native evaluator of a cluster is unpolarized: the loop of two spin channels of a CA-LDA cluster evaluated
``ca_lda_spin`` with NumPy on the host at every SCF step, the orbit fields of the sectors expanded to the full grid
and reduced again.  :mod:`parsec_python.acceleration.V_xc.device_xc` now evaluates it on the device:

* the switch (``auto`` | ``off``) and ``PARSEC_CUPY_XC=off`` keep the host, the unpolarized CA-LDA keeps the native
  evaluator, and the preparation refuses a value the switch does not know;
* the device evaluator of a cluster grid equals ``ca_lda_spin`` to round-off on the full grid and on the orbit fields
  of a reduction, with a frozen core density;
* complete runs of the driver (O2 in the sectors and on the full grid, the core-corrected GeH3 with forces) give the
  numbers of ``off``, the host path, to round-off.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import numpy as np

from parsec_python.Grid.cluster import build_cluster_grid
from parsec_python.Input import parse_parsec_input
from parsec_python.V_xc.ca_lda_spin import ca_lda_spin
from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.acceleration.backends.native import native_available
from parsec_python.acceleration.V_xc import device_xc
from parsec_python.models import Atom, GridSettings
from parsec_python.tests.spin_reference import load_cases, write_case

_SWITCH = "PARSEC_DEVICE_SPIN_XC_CLUSTERS"


def _cluster_reference(functional: str = "ca", spin: bool = True):
    grid = build_cluster_grid(GridSettings(spacing=0.6, radius=3.0))
    return SimpleNamespace(
        input=SimpleNamespace(scf=SimpleNamespace(xc_functional=functional, spin_polarized=spin)),
        grid=grid,
        core_density=None,
    )


class SelectionTests(unittest.TestCase):
    def test_switch_values(self) -> None:
        for raw, mode in (("", "auto"), ("auto", "auto"), ("on", "auto"), ("off", "off"), ("host", "off")):
            with mock.patch.dict(os.environ, {_SWITCH: raw}):
                self.assertEqual(device_xc.cluster_spin_xc_mode(), mode)
        with mock.patch.dict(os.environ, {_SWITCH: "sometimes"}):
            with self.assertRaisesRegex(ValueError, _SWITCH):
                device_xc.cluster_spin_xc_mode()

    def test_spin_ca_of_a_cluster_takes_the_device(self) -> None:
        selected = device_xc.cluster_device_xc_selected
        with mock.patch.dict(os.environ, {_SWITCH: ""}):
            self.assertEqual([selected("ca", spin_polarized=True, mode=m) for m in ("auto", "on", "off")],
                             [True, True, False])
        with mock.patch.dict(os.environ, {_SWITCH: "off"}):
            for mode in ("auto", "on", "off"):
                self.assertFalse(selected("ca", spin_polarized=True, mode=mode))
        for raw in ("", "off"):
            with mock.patch.dict(os.environ, {_SWITCH: raw}):
                # the unpolarized CA-LDA keeps the native evaluator, every other functional the rule of every grid
                for mode in ("auto", "on", "off"):
                    self.assertFalse(selected("ca", mode=mode))
                    self.assertFalse(device_xc.device_xc_selected("ca", spin_polarized=True, mode=mode))
                    for functional in ("pw92", "pbe", "pw91", "lb94", "casida_salahub", "xalpha"):
                        for spin in (False, True):
                            self.assertEqual(
                                selected(functional, spin_polarized=spin, mode=mode),
                                device_xc.device_xc_selected(functional, spin_polarized=spin, mode=mode),
                            )

    def test_the_host_keeps_what_the_switches_leave_there(self) -> None:
        # (decided before an evaluator is built: no device needed)
        for environment in ({_SWITCH: "off", "PARSEC_CUPY_XC": "auto"}, {_SWITCH: "auto", "PARSEC_CUPY_XC": "off"}):
            with mock.patch.dict(os.environ, environment):
                self.assertEqual(device_xc.accelerated_xc_evaluators(_cluster_reference(), backend="cupy"),
                                 (None, None))
        with mock.patch.dict(os.environ, {_SWITCH: "auto", "PARSEC_CUPY_XC": "auto"}):
            self.assertEqual(device_xc.accelerated_xc_evaluators(_cluster_reference(), backend="numpy"), (None, None))
            self.assertEqual(
                device_xc.accelerated_xc_evaluators(_cluster_reference(spin=False), backend="cupy"), (None, None)
            )

    def test_the_preparation_refuses_an_unknown_value(self) -> None:
        from parsec_python.acceleration import driver

        case = load_cases()["h_fixed_ca"]
        with tempfile.TemporaryDirectory() as directory:
            problem = parse_parsec_input(write_case(case, Path(directory))).problem
            with mock.patch.dict(os.environ, {_SWITCH: "sometimes"}), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(ValueError, _SWITCH):
                    driver.prepare_single_point(problem, backend="numpy", symmetry="off")


def _bumps(grid, atoms):
    x = grid.coordinates
    return [
        np.exp(-np.sum((x - np.asarray(atom.position)) ** 2, axis=1) / width) for atom in atoms for width in (0.6, 1.4)
    ]


@unittest.skipUnless(cupy_available(), "CUDA runtime is unavailable")
class KernelTests(unittest.TestCase):
    """The device evaluator of a cluster grid against ``ca_lda_spin``."""

    def setUp(self) -> None:
        self.grid = build_cluster_grid(GridSettings(spacing=0.5, radius=4.5, expansion_order=8, shift=(0.5, 0.5, 0.5)))
        self.atoms = (Atom("O", (0.0, 0.0, 1.1)), Atom("O", (0.0, 0.0, -1.1)))

    def test_the_full_grid(self) -> None:
        bumps = _bumps(self.grid, self.atoms)
        up = 0.6 * bumps[0] + 0.3 * bumps[1] + 0.5 * bumps[2] + 0.2 * bumps[3]
        down = 0.4 * bumps[0] + 0.1 * bumps[1] + 0.3 * bumps[2]
        up[::31] = 0.0
        down[::7] = 0.0  # fully polarized points
        up[::7][::5] = 0.0  # and empty ones
        core = 0.05 * bumps[0] + 0.05 * bumps[2]
        volume = self.grid.volume_element
        for frozen in (None, core):
            evaluator = device_xc.DeviceSpinXCEvaluator("ca", self.grid, core_density=frozen)
            self.assertEqual(evaluator.implementation_label, "CuPy float64 spin-polarized CA-LDA")
            device = evaluator(up, down)
            host = ca_lda_spin(up, down, volume, frozen)
            with self.subTest(core=frozen is not None):
                for name in ("potential_up", "potential_down", "energy_density"):
                    np.testing.assert_allclose(getattr(device, name), getattr(host, name), rtol=2.0e-14, atol=1e-300)
                self.assertAlmostEqual(device.total_energy, host.total_energy, delta=1.0e-13 * abs(host.total_energy))
        # both branches of Perdew-Zunger are taken
        rs = (0.75 / (np.pi * (up + down)[(up + down) > 0.0])) ** (1.0 / 3.0)
        self.assertTrue(np.any(rs < 1.0) and np.any(rs >= 1.0))
        negative = up.copy()
        negative[1] = -1.0e-12
        with self.assertRaisesRegex(ValueError, "nonnegative spin densities"):
            device_xc.DeviceSpinXCEvaluator("ca", self.grid)(negative, down)
        # the unpolarized CA-LDA of a cluster is the native evaluator's
        with self.assertRaisesRegex(ValueError, "periodic cells only"):
            device_xc.DeviceXCEvaluator("ca", self.grid)

    def test_the_orbits_of_the_sectors(self) -> None:
        from parsec_python.acceleration.SCF.spin_sectors import HostSpinXCOnOrbits
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetrySCFReducer
        from parsec_python.acceleration.Symmetry.axis_reflection import AxisReflectionReduction

        reducer = SymmetrySCFReducer(AxisReflectionReduction.detect(self.grid, self.atoms))
        self.assertEqual(reducer.reduction.group_order, 8)
        bumps = _bumps(self.grid, self.atoms)
        up = reducer.from_full(0.6 * bumps[0] + 0.6 * bumps[2] + 0.3 * bumps[1] + 0.3 * bumps[3])
        down = reducer.from_full(0.4 * bumps[0] + 0.4 * bumps[2] + 0.1 * bumps[1] + 0.1 * bumps[3])
        core = reducer.to_full(reducer.from_full(0.2 * bumps[0] + 0.2 * bumps[2]))
        volume = self.grid.volume_element
        host = HostSpinXCOnOrbits(lambda a, b: ca_lda_spin(a, b, volume, core), reducer, "host")(up, down)
        evaluator = device_xc.DeviceSpinXCEvaluator("ca", self.grid, core_density=core, reducer=reducer)
        self.assertEqual(evaluator.implementation_label, "CuPy float64 spin-polarized CA-LDA on the symmetry orbits")
        self.assertGreater(evaluator.planned_device_bytes, 0)
        device = evaluator(up, down)
        for name in ("potential_up", "potential_down", "energy_density"):
            np.testing.assert_allclose(getattr(device, name).values, getattr(host, name).values, rtol=2.0e-14,
                                       atol=1e-300)
        self.assertAlmostEqual(device.total_energy, host.total_energy, delta=1.0e-13 * abs(host.total_energy))


def _solve(name, environment, *, extra=(), forces=False):
    from parsec_python.acceleration import driver

    case = load_cases()[name]
    directory = Path(tempfile.mkdtemp())
    try:
        with mock.patch.dict(os.environ, environment), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            translation = parse_parsec_input(write_case(case, directory, extra=tuple(extra)))
            system = driver.prepare_single_point(translation.problem, backend="auto")
            solver = getattr(system.backend, "symmetry_eigensolver", None)
            # (with the Hartree arrays of the device, which both routes count)
            resident = dict(getattr(solver, "resident_device_bytes", {}) or {})
            evaluator = system.spin_xc_evaluator
            resident["evaluator"] = (getattr(evaluator, "device_id", None),
                                     getattr(evaluator, "planned_device_bytes", None))
            result = driver.run_scf(system)
            total = driver.compute_forces(system, result).total if forces else None
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    return result, dict(result.backend.details), resident, total


@unittest.skipUnless(cupy_available() and native_available(), "CUDA runtime or native extension is unavailable")
class DriverTests(unittest.TestCase):
    """Complete runs of the accelerated driver: ``auto`` against ``off``."""

    def assert_same(self, device, host, forces=None) -> None:
        self.assertTrue(device.converged and host.converged)
        self.assertEqual(device.iterations, host.iterations)
        for field in ("total", "exchange_correlation", "hartree", "eigenvalue"):
            self.assertAlmostEqual(getattr(device.energies, field), getattr(host.energies, field), delta=1.0e-10,
                                   msg=field)
        for index in range(2):
            np.testing.assert_allclose(device.spin[index].eigenvalues, host.spin[index].eigenvalues, rtol=0,
                                       atol=1.0e-10)
        if forces is not None:
            np.testing.assert_allclose(forces[0], forces[1], rtol=0, atol=1.0e-9)

    def test_oxygen_molecule_in_the_sectors_and_on_the_full_grid(self) -> None:
        for extra, device_label, host_label in (
            (
                (),
                "CuPy float64 spin-polarized CA-LDA on the symmetry orbits",
                "vectorized NumPy CA/PZ local spin density on the full grid, from and to the symmetry orbits",
            ),
            (("Spin_Symmetry_Sectors: off",), "CuPy float64 spin-polarized CA-LDA",
             "vectorized NumPy CA/PZ local spin density"),
        ):
            with self.subTest(sectors=not extra):
                device, device_details, resident, _ = _solve("o2_ca", {_SWITCH: "auto"}, extra=extra)
                host, host_details, host_resident, _ = _solve("o2_ca", {_SWITCH: "off"}, extra=extra)
                self.assertEqual(device_details["xc_implementation"], device_label)
                self.assertEqual(host_details["xc_implementation"], host_label)
                self.assertEqual(host_resident.pop("evaluator"), (None, None))
                device_id, planned = resident.pop("evaluator")
                self.assertGreater(planned, 0)
                if not extra:
                    # the memory rules of the sectors count the device evaluator beside what both routes count
                    expected = dict(host_resident)
                    expected[device_id] = expected.get(device_id, 0) + planned
                    self.assertEqual(resident, expected)
                self.assert_same(device, host)

    def test_core_corrected_radical_with_forces(self) -> None:
        device, device_details, _, device_forces = _solve("geh3_nlcc_ca", {_SWITCH: "auto"}, forces=True)
        host, host_details, _, host_forces = _solve("geh3_nlcc_ca", {_SWITCH: "off"}, forces=True)
        self.assertTrue(device_details["xc_implementation"].startswith("CuPy float64 spin-polarized CA-LDA"))
        self.assertTrue(host_details["xc_implementation"].startswith("vectorized NumPy CA/PZ local spin density"))
        self.assert_same(device, host, forces=(device_forces, host_forces))


#: H2O with its plane through the diagonal x = y and its C2 axis along z: a commuting signed-permutation group of
#: order four (x <-> y, x <-> -y, the C2) and no Cartesian reflection
_H2O_DIAGONAL = (("O", (0.0, 0.0, 0.2)), ("H", (1.05, 1.05, -0.85)), ("H", (-1.05, -1.05, -0.85)))


class MetaGGAOrbitSelectionTests(unittest.TestCase):
    def test_switch_values(self) -> None:
        from parsec_python.acceleration.V_xc.meta_gga_xc import device_meta_gga_orbits_setting

        for raw, mode in (("", "auto"), ("auto", "auto"), ("on", "auto"), ("off", "off"), ("host", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_DEVICE_META_GGA_ORBITS": raw}):
                self.assertEqual(device_meta_gga_orbits_setting(), mode)
        with mock.patch.dict(os.environ, {"PARSEC_DEVICE_META_GGA_ORBITS": "sometimes"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_DEVICE_META_GGA_ORBITS"):
                device_meta_gga_orbits_setting()

    def test_the_preparation_refuses_an_unknown_value(self) -> None:
        from parsec_python.acceleration import driver

        case = load_cases()["h_fixed_ca"]
        with tempfile.TemporaryDirectory() as directory:
            problem = parse_parsec_input(write_case(case, Path(directory))).problem
            with mock.patch.dict(os.environ, {"PARSEC_DEVICE_META_GGA_ORBITS": "sometimes"}), \
                    warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(ValueError, "PARSEC_DEVICE_META_GGA_ORBITS"):
                    driver.prepare_single_point(problem, backend="numpy", symmetry="off")


@unittest.skipUnless(cupy_available(), "CUDA runtime is unavailable")
class MetaGGAOrbitKernelTests(unittest.TestCase):
    """The device meta-GGA on the orbits of a commuting signed-permutation group (abelian sectors that exchange
    axes) against the host functional of the full grid: orbital and density forms, unpolarized and spin, a core
    density."""

    def test_device_functional_on_the_orbits_of_signed_permutations(self) -> None:
        from parsec_python.V_xc.meta_gga import grid_gradient, meta_gga_xc, meta_gga_xc_spin
        from parsec_python.V_xc.scan import NativeScan
        from parsec_python.acceleration.Hamiltonian.meta_gga_device import OrbitVectorFields
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetrySCFReducer
        from parsec_python.acceleration.Symmetry.axis_reflection import SignedPermutationReduction
        from parsec_python.acceleration.V_xc.meta_gga_xc import DeviceMetaGGAOnOrbits

        grid = build_cluster_grid(GridSettings(spacing=0.45, radius=4.0, expansion_order=8, shift=(0.5, 0.5, 0.5)))
        atoms = [Atom(symbol, position) for symbol, position in _H2O_DIAGONAL]
        reduction = SignedPermutationReduction.detect(grid, atoms)
        operations = np.asarray(reduction.operations)
        self.assertEqual(int(reduction.group_order), 4)
        self.assertFalse(all(np.array_equal(o, np.diag(np.diag(o))) for o in operations))
        reducer = SymmetrySCFReducer(reduction)
        rows = np.asarray(reduction.representative_rows)
        vectors = OrbitVectorFields(grid, reduction)
        positions = np.array([position for _, position in _H2O_DIAGONAL], dtype=float)
        density = 1e-9 + sum(0.6 * np.exp(-0.9 * np.sum((grid.coordinates - p) ** 2, axis=1)) for p in positions)
        core = 0.2 * np.exp(-2.5 * np.sum((grid.coordinates - positions[0]) ** 2, axis=1))
        orbital = 0.9 * grid_gradient(grid).apply(density)
        tau = 0.3 * density + np.sum(orbital**2, axis=0) / (8.0 * density) * 1.05
        functional = NativeScan()
        with self.assertRaises(ValueError):
            DeviceMetaGGAOnOrbits(functional, grid, reducer=reducer, core_density=core)
        device = DeviceMetaGGAOnOrbits(functional, grid, reducer=reducer, core_density=core, permutations=True)

        def field(values):
            return reducer.field(np.ascontiguousarray(values[rows]))

        def wedge(value):
            return np.asarray(reducer.wedge_values(value))

        for given in (orbital, None):
            with self.subTest(form="orbital" if given is not None else "density"):
                reference = meta_gga_xc(functional, density, tau, grid, core, density_gradient=given)
                result = device(field(density), tau=field(tau),
                                density_gradient=None if given is None else tuple(field(row) for row in given))
                self.assertAlmostEqual(result.total_energy, reference.total_energy, delta=1e-11)
                for left, right in ((result.potential, reference.potential),
                                    (result.kinetic_potential, reference.kinetic_potential)):
                    np.testing.assert_allclose(wedge(left), right[rows], rtol=0, atol=1e-10 * np.max(np.abs(right)))
                if given is not None:
                    flux = vectors.expand(np.stack([wedge(component) for component in result.gradient_flux]))
                    np.testing.assert_allclose(flux, reference.gradient_flux, rtol=0, atol=1e-10)
        up, down = 0.6 * density, 0.4 * density
        spin = DeviceMetaGGAOnOrbits(functional, grid, reducer=reducer, core_density=core, spin=True, permutations=True)
        for gradients in ((0.6 * orbital, 0.4 * orbital), None):
            with self.subTest(spin=True, form="orbital" if gradients is not None else "density"):
                reference = meta_gga_xc_spin(functional, up, down, 0.6 * tau, 0.4 * tau, grid, core,
                                             density_gradients=gradients)
                result = spin(field(up), field(down), tau_up=field(0.6 * tau), tau_down=field(0.4 * tau),
                              density_gradients=None if gradients is None
                              else tuple(tuple(field(row) for row in g) for g in gradients))
                self.assertAlmostEqual(result.total_energy, reference.total_energy, delta=1e-11)
                for left, right in ((result.potential_up, reference.potential_up),
                                    (result.potential_down, reference.potential_down)):
                    np.testing.assert_allclose(wedge(left), right[rows], rtol=0, atol=1e-10 * np.max(np.abs(right)))
                if gradients is not None:
                    flux = vectors.expand(np.stack([wedge(component) for component in result.gradient_flux_up]))
                    np.testing.assert_allclose(flux, reference.gradient_flux_up, rtol=0, atol=1e-10)

    def test_planned_bytes_cover_an_evaluation(self) -> None:
        # the memory rules of the sectors read planned_device_bytes: it covers what an evaluation holds at once (the
        # evaluator's arrays and the pool's allocations during the call), within 1.2 times; on 1e5 values, where the
        # pool's rounding of each allocation to 512 bytes is negligible
        import cupy as cp

        from parsec_python.V_xc.meta_gga import grid_gradient
        from parsec_python.V_xc.scan import NativeScan
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetrySCFReducer
        from parsec_python.acceleration.Symmetry.axis_reflection import SignedPermutationReduction
        from parsec_python.acceleration.V_xc.meta_gga_xc import DeviceMetaGGAOnOrbits

        grid = build_cluster_grid(GridSettings(spacing=0.25, radius=9.0, expansion_order=8, shift=(0.5, 0.5, 0.5)))
        atoms = [Atom(symbol, position) for symbol, position in _H2O_DIAGONAL]
        reducer = SymmetrySCFReducer(SignedPermutationReduction.detect(grid, atoms))
        rows = np.asarray(reducer.reduction.representative_rows)
        positions = np.array([position for _, position in _H2O_DIAGONAL], dtype=float)
        density = 1e-9 + sum(0.6 * np.exp(-0.9 * np.sum((grid.coordinates - p) ** 2, axis=1)) for p in positions)
        core = 0.2 * np.exp(-2.5 * np.sum((grid.coordinates - positions[0]) ** 2, axis=1))
        tau = 0.3 * density + np.sum(grid_gradient(grid).apply(density) ** 2, axis=0) / (8.0 * density) * 1.05

        def field(values):
            return reducer.field(np.ascontiguousarray(values[rows]))

        functional = NativeScan()
        device = DeviceMetaGGAOnOrbits(functional, grid, reducer=reducer, core_density=core, permutations=True)
        spin = DeviceMetaGGAOnOrbits(functional, grid, reducer=reducer, core_density=core, spin=True, permutations=True)
        self.assertGreater(device.size, 50000)

        class Peak(cp.cuda.MemoryHook):
            name = "Peak"

            def __init__(self):
                self.current = self.peak = 0
                self.sizes = {}

            def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
                self.sizes[mem_ptr] = mem_size
                self.current += mem_size
                self.peak = max(self.peak, self.current)

            def free_postprocess(self, device_id, mem_size, mem_ptr, pmem_id):
                self.current -= self.sizes.pop(mem_ptr, mem_size)

        up, down = 0.6 * density, 0.4 * density
        for evaluator, call in (
            (device, lambda: device(field(density), tau=field(tau))),
            (spin, lambda: spin(field(up), field(down), tau_up=field(0.6 * tau), tau_down=field(0.4 * tau))),
        ):
            call()  # (the first call uploads the core density, which the evaluator keeps)
            cp.cuda.Device().synchronize()
            kept = int(evaluator.geometry.device_bytes) + int(evaluator._multiplicities.nbytes) + int(
                evaluator._core_device.nbytes)
            hook = Peak()
            with hook:
                call()
                cp.cuda.Device().synchronize()
            peak = kept + hook.peak
            with self.subTest(spin=evaluator.spin, planned=evaluator.planned_device_bytes, peak=peak):
                self.assertGreaterEqual(evaluator.planned_device_bytes, peak)
                self.assertLessEqual(evaluator.planned_device_bytes, 1.2 * peak)


if __name__ == "__main__":
    unittest.main()
