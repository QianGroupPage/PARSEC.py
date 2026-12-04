"""The local ionic potential of a periodic cell on the device (``acceleration/V_ion/periodic_local_device.py``).

The device sums the terms of :func:`parsec_python.acceleration.V_ion.periodic_setup.fft_local_ionic_potential` (the
structure-factor series and the short-ranged terms over the reach of every image) in another order: the potential of
the host to round-off, for cubic-spline and linear tables, both grid shifts, atoms just outside the cell, cells
smaller than the reach, two species.  ``PARSEC_PERIODIC_SETUP_DEVICE=off`` keeps the host.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from parsec_python.Grid.pbc import build_periodic_grid
from parsec_python.V_ion import ewald
from parsec_python.V_ion.ionic_potential import load_pseudopotentials
from parsec_python.acceleration.V_ion import periodic_local_device, periodic_setup
from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.models import Atom, PeriodicCell, PeriodicGridSettings, SpeciesPotential

_ROOT = Path(__file__).resolve().parents[4]
_DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
_SILICON = SpeciesPotential(_ROOT / "examples" / "3d_Si" / "Si_POTRE.DAT", 1)
_HYDROGEN = SpeciesPotential(_DATA / "H_POTRE.DAT", 0)
_FCC = np.array([(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)])


def _silicon_atoms(side: float, offset=(0.0, 0.0, 0.0)):
    sites = np.vstack([_FCC, _FCC + 0.25]) * side + np.asarray(offset)
    return [Atom("Si", tuple(site)) for site in sites]


def _potential(grid, atoms, specifications, lattice, setting):
    potentials = load_pseudopotentials(specifications, xc_functional="ca")
    with mock.patch.dict(os.environ, {periodic_local_device.SWITCH: setting}):
        return periodic_setup.fft_local_ionic_potential(grid, atoms, potentials, specifications, lattice, None, 1.0e-14)


@unittest.skipUnless(cupy_available(), "CUDA runtime is unavailable")
class DeviceLocalPotentialTests(unittest.TestCase):
    def assert_same(self, grid, atoms, specifications, lattice, label) -> None:
        self.assertIsNotNone(
            periodic_local_device.device_fft_local_ionic_potential(
                grid, atoms, load_pseudopotentials(specifications, xc_functional="ca"), specifications, lattice,
                None, 1.0e-14,
            ),
            label,
        )
        host = _potential(grid, atoms, specifications, lattice, "off")
        device = _potential(grid, atoms, specifications, lattice, "auto")
        scale = float(np.max(np.abs(host)))
        np.testing.assert_allclose(device, host, rtol=0, atol=1.0e-12 * scale, err_msg=label)

    def test_silicon_cells(self) -> None:
        side = 10.26
        for points, shift, offset in ((18, 0.5, (0.0, 0.0, 0.0)), (19, 0.0, (0.3, -0.2, 0.1))):
            lattice = side * np.eye(3)
            grid = build_periodic_grid(
                PeriodicCell(lattice), PeriodicGridSettings(spacing=side / points, expansion_order=8, shift=(shift,) * 3)
            )
            self.assert_same(grid, _silicon_atoms(side, offset), {"Si": _SILICON}, lattice, f"Si {points} {shift} {offset}")

    def test_a_cell_smaller_than_the_reach_and_two_species(self) -> None:
        lattice = np.diag([5.6, 5.6, 7.0])
        grid = build_periodic_grid(PeriodicCell(lattice), PeriodicGridSettings(spacing=0.35, expansion_order=6))
        atoms = [Atom("Si", (0.4, 0.5, 0.6)), Atom("H", (2.9, 3.1, 1.2)), Atom("H", (5.1, 0.2, 6.6))]
        self.assert_same(grid, atoms, {"Si": _SILICON, "H": _HYDROGEN}, lattice, "two species")

    def test_linear_tables(self) -> None:
        side = 10.26
        lattice = side * np.eye(3)
        grid = build_periodic_grid(PeriodicCell(lattice), PeriodicGridSettings(spacing=side / 16, expansion_order=8))
        with mock.patch.object(ewald, "LOCAL_POTENTIAL_USES_CUBIC_SPLINE", False):
            self.assert_same(grid, _silicon_atoms(side), {"Si": _SILICON}, lattice, "linear")

    def test_the_binned_atomic_density_is_the_host_sum(self) -> None:
        # periodic_device.device_bulk_atomic_density sums the images gathered from bins
        # (PARSEC_PERIODIC_DENSITY_BINS=auto): the host's image blocks to round-off; off: bit for bit
        from parsec_python.acceleration.V_ion import periodic_setup_fortran

        side = 10.26
        cases = []
        lattice = side * np.eye(3)
        grid = build_periodic_grid(
            PeriodicCell(lattice), PeriodicGridSettings(spacing=side / 18, expansion_order=8, shift=(0.5,) * 3)
        )
        cases.append((grid, _silicon_atoms(side, (0.3, -0.2, 0.1)), {"Si": _SILICON}, lattice))
        small = np.diag([5.6, 5.6, 7.0])
        small_grid = build_periodic_grid(PeriodicCell(small), PeriodicGridSettings(spacing=0.35, expansion_order=6))
        atoms = [Atom("Si", (0.4, 0.5, 0.6)), Atom("H", (2.9, 3.1, 1.2)), Atom("H", (5.1, 0.2, 6.6))]
        cases.append((small_grid, atoms, {"Si": _SILICON, "H": _HYDROGEN}, small))
        for grid, atoms, specifications, lattice in cases:
            potentials = load_pseudopotentials(specifications, xc_functional="ca")
            with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_DENSITY_BINS": "auto"}):
                binned = periodic_setup_fortran._density_provider(grid, atoms, potentials, specifications, lattice, False)
            with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_DENSITY_BINS": "off"}):
                every = periodic_setup_fortran._density_provider(grid, atoms, potentials, specifications, lattice, False)
            with mock.patch.dict(os.environ, {"PARSEC_DEVICE": "cpu"}):
                host = periodic_setup_fortran._density_provider(grid, atoms, potentials, specifications, lattice, False)
            self.assertIsNotNone(binned)
            np.testing.assert_array_equal(every, host)
            np.testing.assert_allclose(binned, host, rtol=0, atol=1.0e-13 * float(np.max(np.abs(host))))

    def test_the_series_of_one_module(self) -> None:
        # PARSEC_PERIODIC_SERIES_KERNELS=auto: the series of the module is that of the CuPy kernels and of the host to
        # round-off (shifted and unshifted grids, oblong cells, charges of two species, several blocks of atoms)
        from types import SimpleNamespace

        import cupy as cp

        rng = np.random.default_rng(11)
        cases = [
            ((18, 18, 18), (10.26,) * 3, 8, (0.5, 0.5, 0.5), None),
            ((19, 21, 23), (10.26, 11.3, 12.4), 8, (0.0, 0.0, 0.0), None),
            ((40, 44, 48), (20.0, 22.0, 24.0), 300, (0.5, 0.0, 0.5), None),
            ((40, 44, 48), (20.0, 22.0, 24.0), 300, (0.5, 0.5, 0.5), 1 << 12),
        ]
        for points, side, atoms, shift, block in cases:
            with self.subTest(points=points, atoms=atoms, shift=shift, block=block):
                grid = SimpleNamespace(points_per_axis=points, shift=shift)
                positions = rng.uniform(-1.0, 1.0 + max(side), size=(atoms, 3))
                charges = rng.choice([1.0, 4.0, 6.0], size=atoms)
                lattice = np.diag(side)
                elements = periodic_local_device._STRUCTURE_FACTOR_ELEMENTS if block is None else block
                with mock.patch.object(periodic_local_device, "_STRUCTURE_FACTOR_ELEMENTS", elements):
                    fused = periodic_local_device._series_by_module(cp, grid, positions, charges, 0.8, 1e-10, lattice)
                    kernels = periodic_local_device._structure_factor_series_device(
                        cp, grid, positions, charges, 0.8, 1e-10, lattice
                    )
                host = periodic_setup._structure_factor_series(grid, positions, charges, 0.8, 1e-10, lattice)
                scale = float(np.max(np.abs(host)))
                self.assertEqual(fused.shape, kernels.shape)
                np.testing.assert_allclose(fused.get(), host, rtol=0, atol=1.0e-13 * scale)
                np.testing.assert_allclose(fused.get(), kernels.get(), rtol=0, atol=1.0e-13 * scale)

    def test_the_potential_with_the_module_of_the_series(self) -> None:
        # the whole potential of the device series under both values of PARSEC_PERIODIC_SERIES_KERNELS (off: the CuPy
        # kernels, as before) and of the host
        side = 10.26
        lattice = side * np.eye(3)
        grid = build_periodic_grid(
            PeriodicCell(lattice), PeriodicGridSettings(spacing=side / 18, expansion_order=8, shift=(0.5,) * 3)
        )
        atoms = _silicon_atoms(side, (0.3, -0.2, 0.1))
        found = {}
        for value in ("auto", "off"):
            with mock.patch.dict(
                os.environ,
                {periodic_local_device.SERIES_SWITCH: "device", periodic_local_device.KERNELS_SWITCH: value},
            ):
                found[value] = _potential(grid, atoms, {"Si": _SILICON}, lattice, "auto")
        host = _potential(grid, atoms, {"Si": _SILICON}, lattice, "off")
        scale = float(np.max(np.abs(host)))
        np.testing.assert_allclose(found["auto"], found["off"], rtol=0, atol=1.0e-13 * scale)
        np.testing.assert_allclose(found["auto"], host, rtol=0, atol=1.0e-12 * scale)

    def test_the_switch(self) -> None:
        for value, expected in (("", "auto"), ("OFF", "off")):
            with mock.patch.dict(os.environ, {periodic_local_device.SWITCH: value}):
                self.assertEqual(periodic_local_device.setup_device_setting(), expected)
        with mock.patch.dict(os.environ, {periodic_local_device.SWITCH: "on"}):
            with self.assertRaises(ValueError):
                periodic_local_device.setup_device_setting()


class SeriesKernelsSwitchTests(unittest.TestCase):
    def test_the_values(self) -> None:
        for value, expected in (("", "auto"), ("auto", "auto"), (" OFF ", "off")):
            with mock.patch.dict(os.environ, {periodic_local_device.KERNELS_SWITCH: value}):
                self.assertEqual(periodic_local_device.series_kernels_setting(), expected)
        with mock.patch.dict(os.environ, {periodic_local_device.KERNELS_SWITCH: "on"}):
            with self.assertRaisesRegex(ValueError, periodic_local_device.KERNELS_SWITCH):
                periodic_local_device.series_kernels_setting()

    def test_the_command_line_refuses_a_wrong_value_of_any_input(self) -> None:
        # read once per run by the accelerated command line, a cluster as well (whose preparation never reads them)
        import shutil
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        from parsec_python.acceleration.cli import main

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            for name in (periodic_local_device.KERNELS_SWITCH, periodic_local_device.SERIES_SWITCH):
                folder = Path(root) / name
                folder.mkdir()
                shutil.copy(_DATA / "H2_parsec.in", folder / "parsec.in")
                shutil.copy(_DATA / "H_POTRE.DAT", folder / "H_POTRE.DAT")
                errors = StringIO()
                with self.subTest(name=name), mock.patch.dict(os.environ, {name: "bogus"}):
                    with redirect_stdout(StringIO()), redirect_stderr(errors):
                        code = main([str(folder / "parsec.in"), "--quiet", "--device", "cpu"])
                    self.assertEqual(code, 2, errors.getvalue())
                    self.assertIn(f"Input error: {name}", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
