"""PARSEC_GGA_HOLE_WEIGHT on the device: the device GGA evaluators with the hole weight of the gradient variables
against the host functionals (``parsec_python.V_xc.hole_weight``), on the full grid of a cluster, on the orbits of
its reflection groups, and on the full grid and the orbits of the point group of a cell with the nuclei on grid
points; unpolarized PBE and PW91, spin PBE in both forms, and a libxc GGA where libxc's device build is present."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.Grid.cluster import build_cluster_grid
from parsec_python.models import Atom, GridSettings
from parsec_python.V_xc import hole_weight as hw
from parsec_python.V_xc.selection import evaluate_unpolarized_xc
from parsec_python.acceleration.backends.cupy import cupy_available

#: the hole terms sum in other orders on the two sides
FIELD_TOLERANCE = 1.0e-12


def _relative(reference, value) -> float:
    reference = np.asarray(getattr(reference, "values", reference))
    value = np.asarray(getattr(value, "values", value))
    return float(np.max(np.abs(reference - value)) / max(float(np.max(np.abs(reference))), 1e-300))


def _density(grid, atoms, side=None):
    """d-like shells with a deep hole at each nucleus (and a small s part), nearly symmetric about every other
    nucleus (the bottom of its hole below S_LOW) and less so about the others (between S_LOW and S_HIGH)."""

    density = np.full(grid.size, 1.0e-4)
    for index, atom in enumerate(atoms):
        difference = grid.coordinates - np.asarray(atom.position)
        if side is not None:
            difference -= np.round(difference / side) * side
        r2 = np.sum(difference * difference, axis=1)
        asymmetry = 1e-3 if index % 2 == 0 else 7e-3
        density += 3.0 * r2 * r2 * np.exp(-3.0 * r2) * (1.0 + asymmetry * difference[:, 0]) + 2e-4 * np.exp(-r2)
    return density


@unittest.skipUnless(cupy_available(), "CuPy is not available")
class DeviceHoleWeightTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {hw.HOLE_WEIGHT_ENV: "on"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _compare(self, grid, reducer, density, label) -> None:
        from parsec_python.acceleration.V_xc import device_xc

        wedge = density if reducer is None else reducer.from_full(density)
        full = density if reducer is None else reducer.to_full(wedge)
        values = (lambda field: field) if reducer is None else reducer.wedge_values
        self.assertIsNotNone(hw.hole_weight(full, grid), label)
        for functional in ("pbe", "pw91"):
            reference = evaluate_unpolarized_xc(functional, full, grid, None)
            if reducer is None:
                # (on the orbits the density is symmetric: the gradient at a hole on a symmetric site is zero and its
                # weight changes nothing there; the comparison with the host still covers the weighted evaluation)
                with mock.patch.dict(os.environ, {hw.HOLE_WEIGHT_ENV: "off"}):
                    without = evaluate_unpolarized_xc(functional, full, grid, None)
                self.assertGreater(abs(reference.total_energy - without.total_energy), 1e-9, label)
            value = device_xc.DeviceXCEvaluator(functional, grid, reducer=reducer)(wedge)
            self.assertLess(_relative(values(reference.potential), value.potential), FIELD_TOLERANCE, f"{functional} {label}")
            self.assertAlmostEqual(
                value.total_energy, reference.total_energy, delta=FIELD_TOLERANCE * abs(reference.total_energy),
                msg=f"{functional} {label}",
            )
        up_full, down_full = 0.6 * full, 0.4 * full
        up = up_full if reducer is None else reducer.from_full(up_full)
        down = down_full if reducer is None else reducer.from_full(down_full)
        from parsec_python.V_xc.pbe_spin import pbe_spin

        reference = pbe_spin(up_full, down_full, grid)
        evaluator = device_xc.DeviceSpinXCEvaluator("pbe", grid, reducer=reducer)
        value = evaluator(up, down)
        for field in ("potential_up", "potential_down"):
            self.assertLess(
                _relative(values(getattr(reference, field)), getattr(value, field)), FIELD_TOLERANCE, f"spin {label}"
            )
        self.assertAlmostEqual(
            value.total_energy, reference.total_energy, delta=FIELD_TOLERANCE * abs(reference.total_energy), msg=label
        )
        from parsec_python.V_xc.hybrid import HYBRID_FUNCTIONALS, hybrid_semilocal_xc, hybrid_semilocal_xc_spin
        from parsec_python.acceleration.V_xc.device_hybrid_xc import DeviceHybridXCEvaluator, DeviceSpinHybridXCEvaluator

        for label_hybrid in ("pbe0", "hse06"):
            functional = HYBRID_FUNCTIONALS[label_hybrid]
            reference = hybrid_semilocal_xc(functional, full, grid)
            value = DeviceHybridXCEvaluator(functional, grid, reducer=reducer)(wedge)
            self.assertLess(_relative(values(reference.potential), value.potential), 1e-11, f"{label_hybrid} {label}")
            reference = hybrid_semilocal_xc_spin(functional, up_full, down_full, grid)
            value = DeviceSpinHybridXCEvaluator(functional, grid, reducer=reducer)(up, down)
            self.assertLess(
                _relative(values(reference.potential_up), value.potential_up), 1e-11, f"{label_hybrid} spin {label}"
            )
        if reducer is None:
            from parsec_python.V_xc.pbe import pbe_spin_polarized

            reference = pbe_spin_polarized(up_full, down_full, grid)
            evaluator.form = "ab"
            value = evaluator(up, down)
            self.assertLess(_relative(reference.potential_up, value.potential_up), 1e-11, f"ab {label}")
            self.assertLess(_relative(reference.potential_down, value.potential_down), 1e-11, f"ab {label}")
            self.assertAlmostEqual(
                value.total_energy, reference.total_energy, delta=1e-12 * abs(reference.total_energy), msg=label
            )
            self._libxc(grid, full, up_full, down_full, label)

    def _libxc(self, grid, full, up_full, down_full, label) -> None:
        try:
            from parsec_python.acceleration.V_xc import device_libxc
            from parsec_python.V_xc.libxc import libxc_semilocal
            from parsec_python.V_xc.semilocal import semilocal_xc, semilocal_xc_spin

            semilocal = libxc_semilocal("libxc:gga_x_pbe+gga_c_pbe")
            evaluator = device_libxc.DeviceLibxcXCEvaluator(semilocal, grid)
            spin_evaluator = device_libxc.DeviceSpinLibxcXCEvaluator(semilocal, grid)
        except Exception as error:  # noqa: BLE001 - libxc or its device build missing
            self.skipTest(f"libxc on the device: {error}")
        reference = semilocal_xc(semilocal, full, grid, None)
        value = evaluator(full)
        self.assertLess(_relative(reference.potential, value.potential), 1e-11, f"libxc {label}")
        reference = semilocal_xc_spin(semilocal, up_full, down_full, grid, None)
        value = spin_evaluator(up_full, down_full)
        self.assertLess(_relative(reference.potential_up, value.potential_up), 1e-11, f"libxc spin {label}")

    def test_cluster_full_grid(self) -> None:
        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.5, expansion_order=12, shift=(0.0, 0.0, 0.0)))
        atoms = (Atom("Cu", (0.0, 0.0, 0.0)), Atom("Cu", (2.4, 2.0, -1.2)))
        self._compare(grid, None, _density(grid, atoms), "cluster")
        # full: the weight of q alone (the factor of s is 1 at every point)
        with mock.patch.dict(os.environ, {hw.HOLE_WEIGHT_ENV: "full"}):
            self._compare(grid, None, _density(grid, atoms), "cluster full")

    def test_cluster_reflection_orbits(self) -> None:
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetrySCFReducer
        from parsec_python.acceleration.Symmetry.axis_reflection import AxisReflectionReduction

        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.5, expansion_order=8, shift=(0.0, 0.0, 0.0)))
        atoms = (Atom("Cu", (2.4, 0.0, 0.0)), Atom("Cu", (-2.4, 0.0, 0.0)), Atom("Cu", (0.0, 2.0, 0.0)),
                 Atom("Cu", (0.0, -2.0, 0.0)))
        reduction = AxisReflectionReduction.detect(grid, atoms)
        self.assertEqual(reduction.group_order, 8)
        self._compare(grid, SymmetrySCFReducer(reduction), _density(grid, atoms), "D2h")

    def test_cell_point_group_orbits(self) -> None:
        from parsec_python.Grid.pbc import build_periodic_grid
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetrySCFReducer
        from parsec_python.acceleration.Symmetry import SignedPermutationReduction, detect_point_group_reduction
        from parsec_python.models import PeriodicCell, PeriodicGridSettings

        side = 7.6
        fcc = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
        atoms = [Atom("Cu", tuple(side * np.array(b))) for b in fcc]
        grid = build_periodic_grid(PeriodicCell(np.eye(3) * side), PeriodicGridSettings(spacing=side / 20, expansion_order=12))
        density = _density(grid, atoms, side)
        reduction = detect_point_group_reduction(grid, atoms, SignedPermutationReduction.detect(grid, atoms))
        self.assertGreater(reduction.group_order, 8)
        for sub in (reduction, SignedPermutationReduction.detect(grid, atoms)):
            self._compare(grid, SymmetrySCFReducer(sub), density, f"fcc order {sub.group_order}")
        self._compare(grid, None, density, "fcc full grid")

    def test_planned_bytes_with_a_weighted_point(self) -> None:
        """``planned_device_bytes`` against a pool of its own: with a weighted point the five fields of the weight (six
        for the spin forms: the total density) once an evaluation has found one, without one the bytes of ``off`` (the
        test of the weight takes no field); the GGA evaluators of device_xc against the pool, those of the hybrids by
        the difference that the weight makes."""

        import cupy as cp

        from parsec_python.acceleration.V_xc import device_xc
        from parsec_python.acceleration.V_xc.device_hybrid_xc import DeviceHybridXCEvaluator, DeviceSpinHybridXCEvaluator
        from parsec_python.V_xc.hybrid import HYBRID_FUNCTIONALS

        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.5, expansion_order=12, shift=(0.0, 0.0, 0.0)))
        atoms = (Atom("Cu", (0.0, 0.0, 0.0)), Atom("Cu", (2.4, 2.0, -1.2)))
        holes = _density(grid, atoms)
        smooth = np.full(grid.size, 1.0e-4)
        for atom in atoms:
            difference = grid.coordinates - np.asarray(atom.position)
            smooth += np.exp(-np.sum(difference * difference, axis=1))
        pbe0 = HYBRID_FUNCTIONALS["pbe0"]
        kinds = (
            ("pbe", False, lambda: device_xc.DeviceXCEvaluator("pbe", grid)),
            ("pbe", True, lambda: device_xc.DeviceSpinXCEvaluator("pbe", grid)),
            ("pbe0", False, lambda: DeviceHybridXCEvaluator(pbe0, grid)),
            ("pbe0", True, lambda: DeviceSpinHybridXCEvaluator(pbe0, grid)),
        )
        for name, spin, make in kinds:
            measured = {}
            for density, weighted in ((holes, True), (smooth, False)):
                pool = cp.cuda.MemoryPool()
                cp.cuda.set_allocator(pool.malloc)
                try:
                    evaluator = make()
                    for _ in range(2):
                        if spin:
                            evaluator(0.6 * density, 0.4 * density)
                        else:
                            evaluator(density)
                    cp.cuda.Device().synchronize()
                    planned, held = evaluator.planned_device_bytes, pool.total_bytes()
                    fields = evaluator._hole_bytes()
                finally:
                    cp.cuda.set_allocator(cp.get_default_memory_pool().malloc)
                    del evaluator
                    pool.free_all_blocks()
                label = f"{name} weighted={weighted} spin={spin}"
                self.assertEqual(fields, (6 if spin else 5) * 8 * grid.size if weighted else 0, label)
                measured[weighted] = (planned, held)
                if name == "pbe":
                    self.assertGreaterEqual(held, planned, label)
                    self.assertLessEqual(held, planned + 2**17, label)
            planned_change = measured[True][0] - measured[False][0]
            held_change = measured[True][1] - measured[False][1]
            self.assertLessEqual(abs(held_change - planned_change), 2**17, f"{name} spin={spin}")


if __name__ == "__main__":
    unittest.main()
