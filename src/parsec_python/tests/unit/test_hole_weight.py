"""PARSEC_GGA_HOLE_WEIGHT: the weight of the gradient variables at the bottom of an unresolved density hole.

The setting, the off value and densities without a hole (the former bits), and the potentials under ``on`` and
``full`` against central differences of the summed energy (step 1e-8) at the points of the hole, its neighbours, the
points of the transition of the weight and ordinary points: unpolarized PBE and PW91 and both spin forms of PBE, on a
cluster, a cubic cell and an fcc cell (oblique axes).
"""

from __future__ import annotations

import importlib
import os
import unittest
from unittest import mock

import numpy as np

from parsec_python import GridSettings, PeriodicCell, PeriodicGridSettings
from parsec_python.Grid import build_cluster_grid
from parsec_python.Grid.pbc import build_periodic_grid
from parsec_python.V_xc import hole_weight as hw
from parsec_python.V_xc.pbe import pbe, pbe_spin_polarized
from parsec_python.V_xc.pbe_spin import pbe_spin
from parsec_python.V_xc.pw91 import pw91

_ENV = hw.HOLE_WEIGHT_ENV


def _cluster():
    return build_cluster_grid(GridSettings(spacing=0.4, radius=5.0, expansion_order=8, shift=(0.0, 0.0, 0.0)))


def _cube():
    return build_periodic_grid(PeriodicCell(lattice_vectors=6.4 * np.eye(3)),
                               PeriodicGridSettings(spacing=0.4, expansion_order=8))


def _fcc():
    lattice = 3.2 * (np.ones((3, 3)) - np.eye(3))
    return build_periodic_grid(PeriodicCell(lattice_vectors=lattice), PeriodicGridSettings(spacing=0.4, expansion_order=8))


def _images(grid, centre):
    """The offsets of the grid points from ``centre`` and from its periodic images next to the cell."""

    coordinates = np.asarray(grid.coordinates)
    lattice = getattr(getattr(grid, "cell", None), "lattice_vectors", None)
    if lattice is None:
        return [coordinates - centre]
    lattice = np.asarray(lattice, dtype=float)
    shifts = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T
    return [coordinates - centre - shift @ lattice for shift in shifts]


#: the holes of _density: (offset from the grid point nearest the origin, scale, asymmetry along x)
_HOLES = (
    (np.zeros(3), 1.0, 1e-3),  # on a grid point, nearly symmetric: s below S_LOW at its bottom
    (np.array([1.2, 1.2, 1.2]), 0.8, 3e-2),  # on a grid point, more asymmetric: s between S_LOW and S_HIGH
    (np.array([-1.55, 1.63, -1.18]), 0.6, 0.0),  # 0.06 bohr off a grid point: its wall is resolved (w = 1)
)


def _density(grid, *, hole: bool = True):
    """d-shell-like densities (r^4 exp(-3 r^2)) of :data:`_HOLES`, a small s part and a baseline (periodic images in a
    cell); ``hole=False`` gives smooth bumps instead of the shells."""

    coordinates = np.asarray(grid.coordinates)
    first = coordinates[int(np.argmin(np.linalg.norm(coordinates, axis=1)))]
    density = np.full(grid.size, 5e-4)
    for offset, scale, asymmetry in _HOLES:
        for relative in _images(grid, first + offset):
            s = np.einsum("ij,ij->i", relative, relative)
            shell = s * s * np.exp(-3.0 * s) if hole else np.exp(-0.8 * s)
            density += scale * 3.0 * shell * (1.0 + asymmetry * relative[:, 0])
            density += scale * 2e-4 * np.exp(-s)
    return density


def _reduced(grid, density):
    pbe_module = importlib.import_module("parsec_python.V_xc.pbe")
    gradient = pbe_module.density_gradient(density, grid)
    return hw.reduced_gradient(density, np.einsum("ij,ij->j", gradient, gradient))


def _probe_points(grid, density):
    """The hole bottoms, their neighbours, the points where the weight of ``s`` is in its transition, and one
    ordinary point."""

    q = (density + hw.DENSITY_SCALE) / (hw.neighbour_sum(density, grid) / float(hw.neighbour_count(grid))
                                        + hw.DENSITY_SCALE)
    holes = list(np.argsort(q)[:3])
    reduced = _reduced(grid, density)
    transition = list(np.flatnonzero((q < hw.Q_ONE) & (reduced > hw.S_LOW) & (reduced < hw.S_HIGH))[:2])
    neighbours = []
    for point in holes[:2]:
        marker = np.zeros(grid.size)
        marker[point] = 1.0
        neighbours += list(np.flatnonzero(hw.neighbour_sum(marker, grid) > 0.0)[:3])
    return holes + transition + neighbours + [grid.size // 3]


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {_ENV: ""}):
            self.assertEqual(hw.hole_weight_setting(), "on")
        for value in ("on", " ON ", "off", "full"):
            with mock.patch.dict(os.environ, {_ENV: value}):
                self.assertEqual(hw.hole_weight_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {_ENV: "auto"}):
            with self.assertRaisesRegex(ValueError, _ENV):
                hw.hole_weight_setting()

    def test_fortran_numerics_keeps_off(self) -> None:
        with mock.patch.dict(os.environ, {_ENV: "", "PARSEC_FORTRAN_NUMERICS": "on"}):
            self.assertEqual(hw.hole_weight_setting(), "off")

    def test_off_and_smooth_densities_keep_the_bits(self) -> None:
        for grid in (_cluster(), _fcc()):
            density = _density(grid)
            # off: the stencil's gradient, the function of before (pbe._discrete_gga) bit for bit
            pbe_module = importlib.import_module("parsec_python.V_xc.pbe")

            with mock.patch.dict(os.environ, {_ENV: "off"}):
                self.assertIsNone(hw.hole_weight(density, grid))
                energy, potential = pbe_module.discrete_gga(density, grid, pbe_module.pbe_energy_partials)
            before = pbe_module._discrete_gga(density, grid, pbe_module.pbe_energy_partials)
            np.testing.assert_array_equal(potential, before[1])
            np.testing.assert_array_equal(energy, before[0])
            with mock.patch.dict(os.environ, {_ENV: ""}):
                self.assertIsNotNone(hw.hole_weight(density, grid))
            smooth = _density(grid, hole=False)
            with mock.patch.dict(os.environ, {_ENV: "on"}):
                self.assertIsNone(hw.hole_weight(smooth, grid))
                weighted = pbe(smooth, grid)
            plain = pbe(smooth, grid)
            np.testing.assert_array_equal(weighted.potential, plain.potential)
            self.assertEqual(weighted.total_energy, plain.total_energy)

    def test_output_line(self) -> None:
        from types import SimpleNamespace

        from parsec_python.Output.parsec_output import hole_weight_lines

        pbe_settings = SimpleNamespace(xc_functional="pbe", is_meta_gga=False, is_hybrid=False)
        with mock.patch.dict(os.environ, {_ENV: "off"}):
            self.assertEqual(hole_weight_lines(pbe_settings), ())
        with mock.patch.dict(os.environ, {_ENV: "on"}):
            (line,) = hole_weight_lines(pbe_settings)
            self.assertIn("PARSEC_GGA_HOLE_WEIGHT=on", line)
            self.assertEqual(hole_weight_lines(SimpleNamespace(xc_functional="ca", is_meta_gga=False)), ())
        with mock.patch.dict(os.environ, {_ENV: "full"}):
            (line,) = hole_weight_lines(pbe_settings)
            self.assertIn("PARSEC_GGA_HOLE_WEIGHT=full", line)

    def test_the_hole_is_weighted(self) -> None:
        # the bottoms of the holes on grid points are weighted (one fully, one in the transition of s); the resolved
        # wall of the hole off the grid points is not
        grid = _cube()
        density = _density(grid)
        with mock.patch.dict(os.environ, {_ENV: "on"}):
            weights = hw.hole_weight(density, grid)
        self.assertIsNotNone(weights)
        reduced = _reduced(grid, density)
        value, _ = hw.resolved_step(reduced)
        w = 1.0 - (1.0 - weights.weight) * value
        weighted = np.flatnonzero(w < 1.0)
        self.assertEqual(len(weighted), 2)
        self.assertTrue(np.any((reduced[weighted] > hw.S_LOW) & (reduced[weighted] < hw.S_HIGH)))
        walls = np.flatnonzero((weights.weight < 1.0) & (reduced >= hw.S_HIGH))
        self.assertGreater(len(walls), 0)
        # full: the weight of q alone, the walls too
        with mock.patch.dict(os.environ, {_ENV: "full"}):
            whole = hw.hole_weight(density, grid)
        value, slope = hw.resolved_step(reduced, limits=whole.limits)
        np.testing.assert_array_equal(value, 1.0)
        np.testing.assert_array_equal(slope, 0.0)
        np.testing.assert_array_equal(whole.weight, weights.weight)
        self.assertGreater(int(np.sum(whole.weight < 1.0)), len(weighted))
        # the fcc cell: its hole bottom below S_LOW is weighted by W(q) alone
        grid = _fcc()
        density = _density(grid)
        with mock.patch.dict(os.environ, {_ENV: "on"}):
            weights = hw.hole_weight(density, grid)
        reduced = _reduced(grid, density)
        bottom = int(np.argmin(weights.weight))
        self.assertLess(reduced[bottom], hw.S_LOW)
        self.assertLess(float(weights.weight[bottom]), 1e-3)


class ExactPotentialTests(unittest.TestCase):
    """The potentials under ``on`` and ``full`` are the derivatives of the summed energy (central differences, step
    1e-8)."""

    def _check(self, grid, evaluate, channels) -> None:
        for setting in ("on", "full"):
            with self.subTest(setting=setting):
                self._check_setting(grid, evaluate, channels, setting)

    def _check_setting(self, grid, evaluate, channels, setting) -> None:
        density = _density(grid)
        with mock.patch.dict(os.environ, {_ENV: setting}):
            points = _probe_points(grid, density)
            result = evaluate(density)
            self.assertNotEqual(result.total_energy, evaluate(density, weighted=False).total_energy)
            for point in points:
                for channel, name in enumerate(channels):
                    step = np.zeros(grid.size)
                    step[point] = 1e-8
                    plus = evaluate(density, step=step, channel=channel).energy_density
                    minus = evaluate(density, step=-step, channel=channel).energy_density
                    derivative = float(np.sum(plus - minus)) / 2e-8
                    value = float(getattr(result, name)[point])
                    self.assertLess(abs(derivative - value), 5e-8 * max(1.0, abs(value)), (point, name))

    @staticmethod
    def _unpolarized(functional):
        def evaluate(density, step=None, channel=0, weighted=True):
            values = density if step is None else density + step
            if not weighted:
                with mock.patch.dict(os.environ, {_ENV: "off"}):
                    return functional(values, grid_holder[0])
            return functional(values, grid_holder[0])

        grid_holder = [None]
        return evaluate, grid_holder

    def _run_unpolarized(self, grid, functional) -> None:
        evaluate, holder = self._unpolarized(functional)
        holder[0] = grid
        # energy_density is in Rydberg: the potential too
        self._check(grid, evaluate, ("potential",))

    def _run_spin(self, grid, functional) -> None:
        def evaluate(density, step=None, channel=0, weighted=True):
            up = 0.62 * density
            down = 0.38 * density
            if step is not None:
                if channel == 0:
                    up = up + step
                else:
                    down = down + step
            if not weighted:
                with mock.patch.dict(os.environ, {_ENV: "off"}):
                    return functional(up, down, grid)
            return functional(up, down, grid)

        self._check(grid, evaluate, ("potential_up", "potential_down"))

    def test_pbe(self) -> None:
        for grid in (_cluster(), _cube(), _fcc()):
            with self.subTest(grid=type(grid).__name__):
                self._run_unpolarized(grid, pbe)

    def test_symmetric_gradient_neighbours(self) -> None:
        # the weight takes the neighbours of the lines of the symmetric gradient (more than six on an fcc grid)
        with mock.patch.dict(os.environ, {"PARSEC_SYMMETRIC_GRADIENT": "on"}):
            grid = _fcc()
            self.assertGreater(hw.neighbour_count(grid), 6)
            self._run_unpolarized(grid, pbe)
            self._run_spin(grid, pbe_spin)

    def test_pw91_cell(self) -> None:
        self._run_unpolarized(_fcc(), pw91)

    def test_spin_forms(self) -> None:
        for functional in (pbe_spin, pbe_spin_polarized):
            for grid in (_cluster(), _fcc()):
                with self.subTest(functional=functional.__name__, grid=type(grid).__name__):
                    self._run_spin(grid, functional)


if __name__ == "__main__":
    unittest.main()
