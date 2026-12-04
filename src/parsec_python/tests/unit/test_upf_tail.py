"""The tail of the local potential of a UPF table (``Pseudopotential.upf`` split, ``V_ion.upf_tail``).

Synthetic UPF files (``test_upf_pseudopotential.write_upf`` on a 0.01-bohr mesh to 12 bohr) whose ``r V + 2 Z`` carries
a smooth noise of 2e-6 beyond 3 bohr (the noise rule splits them), and the same with a rise of 3e-3 over its last bohr before 10
(the PseudoDojo Cu table: the fallback split).  Checked: the table is ``-2 Z/r`` from the split on and its spline hands
over inside the table; the tail is the file's ``r V + 2 Z`` from the split to ``r(msh) = 10`` bohr with Quantum
ESPRESSO's Simpson weights; the reciprocal-space sum is the Fourier series of the tail on the grid (oblique cell,
shifted grid, two atoms) and its force the derivative of its energy; a POTRE table has no tail (the potential of a
cell without UPF species is the same array).
"""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np

from parsec_python.Pseudopotential import potre as _potre
from parsec_python.Pseudopotential.upf import TABLE_RADIUS, read_upf_pseudopotential
from parsec_python.V_ion import upf_tail
from parsec_python.V_ion.ionic_potential import coulomb_onset_radius, coulomb_tail_radius
from parsec_python.tests.unit import test_upf_pseudopotential as _writer

_NOISE = 2.0e-6


def _noise(r: np.ndarray) -> np.ndarray:
    turn_on = np.clip((r - 3.0) / 1.0, 0.0, 1.0)
    return _NOISE * np.sin(3.0 * r) * turn_on * turn_on * (3.0 - 2.0 * turn_on)


def _rise(r: np.ndarray) -> np.ndarray:
    return 3.0e-3 * np.clip(r - 9.0, 0.0, None) ** 2


def _write(path: Path, extra) -> np.ndarray:
    """A scalar UPF file to 12 bohr whose PP_LOCAL is ``-2 Z erf(r/0.8)/r + extra(r)/r``; returns the written values."""

    with mock.patch.object(_writer, "_POINTS", 1201):
        _writer.write_upf(path, fully_relativistic=False)
        r = _writer._radii()
    text = path.read_text()
    match = re.search(r"(<PP_LOCAL\b[^>]*>)(.*?)(</PP_LOCAL>)", text, re.S)
    local = np.array([float(v) for v in match.group(2).split()])
    with np.errstate(divide="ignore", invalid="ignore"):
        local = np.where(r > 0.0, local + extra(r) / np.where(r > 0.0, r, 1.0), local)
    written = np.array([float(f"{v:.15E}") for v in local])
    rows = "\n".join(" ".join(f"{v:.15E}" for v in written[i : i + 4]) for i in range(0, written.size, 4))
    path.write_text(text[: match.start()] + match.group(1) + "\n" + rows + "\n" + match.group(3) + text[match.end() :])
    return written


def _qe_simpson(f: np.ndarray, rab: np.ndarray) -> float:
    """``simpson`` of upflib (``mesh`` odd)."""

    total = 0.0
    for i in range(1, f.size - 1, 2):
        total += f[i - 1] * rab[i - 1] + 4.0 * f[i] * rab[i] + f[i + 1] * rab[i + 1]
    return total / 3.0


class UpfTailReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.noisy_path, cls.rising_path = root / "noisy" / "Fe.upf", root / "rising" / "Fe.upf"
        cls.noisy_path.parent.mkdir()
        cls.rising_path.parent.mkdir()
        cls.noisy_values = _write(cls.noisy_path, _noise)
        cls.rising_values = _write(cls.rising_path, lambda r: _noise(r) + _rise(r))
        cls.noisy = read_upf_pseudopotential(cls.noisy_path)
        cls.rising = read_upf_pseudopotential(cls.rising_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def _check_split_table(self, potential) -> None:
        local_l = max(potential.channel_potentials)
        split = potential.local_tail_split
        radii = potential.radii
        beyond = radii >= split
        self.assertTrue(np.any(beyond))
        np.testing.assert_array_equal(potential.channel_potentials[local_l][beyond], -2.0 * _writer._Z / radii[beyond])
        # every real-space route sees a Coulomb tail from the split on, and the spline hands over inside the table
        self.assertEqual(coulomb_onset_radius(potential, local_l), split)
        self.assertIsNotNone(coulomb_tail_radius(potential, local_l))
        with mock.patch.dict(os.environ, {_potre.SPLINE_COULOMB_TAIL_ENV: "auto"}):
            self.assertLess(potential.local_spline_cutoff(local_l), potential.interpolation_cutoff)

    def test_noise_rule_split(self) -> None:
        split = self.noisy.local_tail_split
        # 2 Z erfc(r/0.8) falls below ten times the noise near 2.7 bohr; the noise starts at 3
        self.assertGreater(split, 2.3)
        self.assertLess(split, 3.0)
        self._check_split_table(self.noisy)

    def test_noisy_end_falls_back_to_the_inner_half(self) -> None:
        split = self.rising.local_tail_split
        self.assertGreater(split, 1.5)
        self.assertLess(split, 3.0)
        self._check_split_table(self.rising)

    def test_tail_is_the_file_to_ten_bohr(self) -> None:
        for potential, written in ((self.noisy, self.noisy_values), (self.rising, self.rising_values)):
            radii = potential.local_tail_radii
            self.assertEqual(radii.size, 1001)
            self.assertEqual(float(radii[-1]), TABLE_RADIUS)
            expected = np.where(radii >= potential.local_tail_split, radii * written[:1001] + 2.0 * _writer._Z, 0.0)
            np.testing.assert_array_equal(potential.local_tail_values, expected)
            # t(0) = 4 pi int r (r V + 2 Z) dr with upflib's simpson to r(msh)
            reference = 4.0 * np.pi * _qe_simpson(radii * expected, np.full(radii.size, 0.01))
            value = float(upf_tail.tail_form_factor(potential, np.array([0.0]))[0])
            self.assertAlmostEqual(value, reference, delta=1.0e-13 * max(abs(reference), 1e-12))
            q = 2.3
            bessel = np.where(radii > 0, np.sin(q * radii) / np.where(radii > 0, q * radii, 1.0), 1.0)
            reference = 4.0 * np.pi * _qe_simpson(radii * expected * bessel, np.full(radii.size, 0.01))
            value = float(upf_tail.tail_form_factor(potential, np.array([q]))[0])
            self.assertAlmostEqual(value, reference, delta=1.0e-12 * max(abs(reference), 1e-12))
        self.assertNotEqual(float(upf_tail.tail_form_factor(self.rising, np.array([0.0]))[0]), 0.0)

    def test_potre_tables_have_no_tail(self) -> None:
        table = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "H_POTRE.DAT"
        potential = _potre.read_parsec_pseudopotential(table)
        self.assertFalse(upf_tail.has_local_tail(potential))


@dataclass
class _Grid:
    points_per_axis: np.ndarray
    shift: np.ndarray
    spacing: float = 0.6


@dataclass
class _Atom:
    symbol: str
    position: list


class UpfTailPeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / "Fe.upf"
        _write(path, lambda r: _noise(r) + _rise(r))
        cls.potential = read_upf_pseudopotential(path)
        cls.lattice = 3.4 * (np.ones((3, 3)) - np.eye(3)) + np.diag([0.0, 0.2, -0.1])
        cls.grid = _Grid(np.array([10, 11, 12]), np.array([0.5, 0.0, 0.25]))
        cls.atoms = [_Atom("Fe", [0.1, 0.2, -0.3]), _Atom("Fe", [1.9, 1.6, 1.75])]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def _points(self) -> np.ndarray:
        n = self.grid.points_per_axis
        index = np.stack(np.meshgrid(*[np.arange(v) for v in n], indexing="ij"), axis=-1).reshape(-1, 3)
        return ((index + self.grid.shift) / n) @ self.lattice

    def test_reciprocal_sum_is_the_fourier_series(self) -> None:
        tail = upf_tail.upf_tail_potential(self.grid, self.atoms, {"Fe": self.potential}, {}, self.lattice)
        n = self.grid.points_per_axis
        reciprocal = 2.0 * np.pi * np.linalg.inv(self.lattice).T
        m = np.stack(np.meshgrid(*[np.arange(-((v - 1) // 2), (v - 1) // 2 + 1) for v in n], indexing="ij"), -1)
        g = m.reshape(-1, 3) @ reciprocal
        from parsec_python.Pseudopotential.local_filter import filter_mask, local_mask

        centre, width = local_mask()
        norms = np.linalg.norm(g, axis=1)
        factor = upf_tail.tail_form_factor(self.potential, norms) * filter_mask(norms, self.grid.spacing, centre, width)
        points = self._points()
        series = np.zeros(points.shape[0])
        for atom in self.atoms:
            series += (np.exp(1j * (points - np.asarray(atom.position)) @ g.T) @ factor).real
        series /= abs(np.linalg.det(self.lattice))
        scale = float(np.max(np.abs(series)))
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(tail, series, atol=2.0e-3 * scale)
        # the mean is the G = 0 term exactly: sum_a t_a(0)/Omega
        mean = 2.0 * float(upf_tail.tail_form_factor(self.potential, np.array([0.0]))[0]) / abs(np.linalg.det(self.lattice))
        self.assertAlmostEqual(float(np.mean(tail)), mean, delta=1.0e-12 * abs(mean))

    def test_forces_are_the_derivative_of_the_energy(self) -> None:
        points = self._points()
        density = 0.05 + 0.02 * np.cos(points @ np.array([0.7, -0.4, 0.9])) + 0.01 * np.sin(points @ np.array([0.2, 1.1, -0.5]))
        volume_element = abs(np.linalg.det(self.lattice)) / points.shape[0]

        def energy(atoms):
            tail = upf_tail.upf_tail_potential(self.grid, atoms, {"Fe": self.potential}, {}, self.lattice)
            return volume_element * float(np.sum(density * tail))

        forces = upf_tail.upf_tail_forces(self.grid, self.atoms, {"Fe": self.potential}, {}, self.lattice, density)
        step = 1.0e-4
        for index in range(len(self.atoms)):
            for axis in range(3):
                plus = [_Atom(a.symbol, list(a.position)) for a in self.atoms]
                minus = [_Atom(a.symbol, list(a.position)) for a in self.atoms]
                plus[index].position[axis] += step
                minus[index].position[axis] -= step
                numeric = -(energy(plus) - energy(minus)) / (2.0 * step)
                self.assertAlmostEqual(forces[index, axis], numeric, delta=1.0e-6 * max(abs(numeric), 1e-9) + 1e-14)

    def test_device_and_host_agree(self) -> None:
        density = np.linspace(0.05, 0.08, int(np.prod(self.grid.points_per_axis)))
        args = (self.grid, self.atoms, {"Fe": self.potential}, {}, self.lattice)
        results = {}
        for setting in ("auto", "off"):
            with mock.patch.dict(os.environ, {"PARSEC_UPF_TAIL_DEVICE": setting}):
                results[setting] = (upf_tail.upf_tail_potential(*args), upf_tail.upf_tail_forces(*args, density))
        np.testing.assert_allclose(results["auto"][0], results["off"][0], rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(results["auto"][1], results["off"][1], rtol=1.0e-10, atol=1.0e-16)

    def test_switch_off_and_no_upf_species(self) -> None:
        with mock.patch.dict(os.environ, {upf_tail.UPF_LOCAL_TAIL_ENV: "off"}):
            self.assertIsNone(upf_tail.upf_tail_potential(self.grid, self.atoms, {"Fe": self.potential}, {}, self.lattice))
        table = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "H_POTRE.DAT"
        hydrogen = _potre.read_parsec_pseudopotential(table)
        atoms = [_Atom("H", [0.0, 0.0, 0.0])]
        self.assertIsNone(upf_tail.upf_tail_potential(self.grid, atoms, {"H": hydrogen}, {}, self.lattice))
        field = np.arange(5.0)
        self.assertIs(upf_tail.add_upf_tail(field, self.grid, atoms, {"H": hydrogen}, {}, self.lattice), field)


class UpfTailPreparationTests(unittest.TestCase):
    """The tail through the real preparation of a periodic cell: the ionic potential and the local forces of the
    reference drivers differ from those under ``PARSEC_UPF_LOCAL_TAIL=off`` by the series and its force."""

    def test_preparation_adds_the_series_and_its_force(self) -> None:
        from parsec_python.Forces.periodic_local import periodic_local_forces
        from parsec_python.models import (
            Atom, EigensolverSettings, HartreeSettings, PeriodicCell, PeriodicGridSettings, SCFSettings,
            SinglePointInput, SpeciesPotential,
        )
        from parsec_python.SCF import prepare_periodic_single_point

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Fe.upf"
            _write(path, lambda r: _noise(r) + _rise(r))
            lattice = 3.3 * (np.ones((3, 3)) - np.eye(3))
            problem = SinglePointInput(
                atoms=[Atom("Fe", [0.05, -0.1, 0.02]), Atom("Fe", [1.7, 1.6, 1.68])],
                pseudopotentials={"Fe": SpeciesPotential(path, 3, pseudopotential_format="upf")},
                grid=PeriodicGridSettings(spacing=0.45, expansion_order=6),
                periodic_cell=PeriodicCell(lattice_vectors=lattice),
                scf=SCFSettings(max_iterations=5, number_of_states=12, convergence_criterion=1.0e-6, xc_functional="pbe"),
                hartree=HartreeSettings(relative_tolerance=1e-10, absolute_tolerance=1e-13, max_iterations=4000),
                eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-8),
            )
            system = prepare_periodic_single_point(problem)
            with mock.patch.dict(os.environ, {upf_tail.UPF_LOCAL_TAIL_ENV: "off"}):
                plain = prepare_periodic_single_point(problem)
            lattice_used = np.asarray(problem.periodic_cell.lattice_vectors, dtype=float)
            tail = upf_tail.upf_tail_potential(
                system.grid, system.atoms, system.pseudopotentials, problem.pseudopotentials, lattice_used
            )
            self.assertIsNotNone(tail)
            difference = np.asarray(system.ionic_potential) - np.asarray(plain.ionic_potential)
            np.testing.assert_allclose(difference, tail, rtol=0.0, atol=1.0e-10 * max(float(np.max(np.abs(tail))), 1e-12) + 1e-13)
            density = np.asarray(system.initial_density, dtype=float)
            xc = np.zeros_like(density)
            fields = (system.pseudopotentials, problem.pseudopotentials, lattice_used, density, xc)
            with_tail = periodic_local_forces(system.grid, system.atoms, *fields).ionic
            with mock.patch.dict(os.environ, {upf_tail.UPF_LOCAL_TAIL_ENV: "off"}):
                without = periodic_local_forces(system.grid, system.atoms, *fields).ionic
            expected = upf_tail.upf_tail_forces(system.grid, system.atoms, system.pseudopotentials,
                                                problem.pseudopotentials, lattice_used, density)
            np.testing.assert_allclose(np.asarray(with_tail) - np.asarray(without), expected, rtol=1e-9, atol=1e-14)
            self.assertGreater(float(np.max(np.abs(expected))), 0.0)


@dataclass
class _PointGrid:
    """Points of a cluster grid (``coordinates``, ``spacing``, ``volume_element``)."""

    coordinates: np.ndarray
    spacing: float

    @property
    def volume_element(self) -> float:
        return self.spacing**3


class SlabStubGrid(_PointGrid):
    """A slab grid for the real-space sums (its images run along the in-plane lattice vectors)."""


class UpfTailRealSpaceTests(unittest.TestCase):
    """Clusters, wires and slabs: the band-limited tail in real space."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / "Fe.upf"
        _write(path, lambda r: _noise(r) + _rise(r))
        cls.potential = read_upf_pseudopotential(path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_table_is_the_masked_transform(self) -> None:
        from parsec_python.Pseudopotential.local_filter import filter_mask, local_mask

        step = 0.3
        dr, table, reach = upf_tail.real_space_tail_table(self.potential, step)
        self.assertGreater(reach, 10.0)
        self.assertLess(reach, 10.0 + 14.0 / (0.2 * np.pi / step) + 0.5)
        # the integral (G = 0) is the file's: 4 pi int r^2 T dr = t(0)
        radii = dr * np.arange(table.size)
        integral = 4.0 * np.pi * np.trapezoid(radii**2 * table, radii)
        t0 = float(upf_tail.tail_form_factor(self.potential, np.array([0.0]))[0])
        self.assertAlmostEqual(integral, t0, delta=1e-6 * abs(t0))
        # a few radii against the inverse transform by quadrature
        centre, width = local_mask()
        q = np.linspace(1e-6, 2.7 * np.pi / step, 20001)
        weight = q * upf_tail.tail_form_factor(self.potential, q) * filter_mask(q, step, centre, width)
        for radius in (0.5, 3.0, 7.7, 9.9, 10.3):
            reference = np.trapezoid(weight * np.sin(q * radius), q) / (2.0 * np.pi**2 * radius)
            value = float(np.interp(radius, radii, table))
            self.assertAlmostEqual(value, reference, delta=1e-5 * float(np.max(np.abs(table))))

    def _cluster(self, spacing=0.45, half=14):
        axis = spacing * np.arange(-half, half + 1)
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        return _PointGrid(points[np.linalg.norm(points, axis=1) <= half * spacing], spacing)

    def test_cluster_forces_are_the_derivative(self) -> None:
        grid = self._cluster()
        atoms = [_Atom("Fe", [0.11, -0.07, 0.23]), _Atom("Fe", [2.3, 1.1, -1.4])]
        density = 0.03 * np.exp(-0.02 * np.sum(grid.coordinates**2, axis=1)) * (1.0 + 0.2 * np.sin(grid.coordinates[:, 0]))
        potentials = {"Fe": self.potential}

        def energy(chosen):
            tail = upf_tail.real_space_tail_potential(grid, chosen, potentials, {})
            return grid.volume_element * float(np.sum(density * tail))

        forces = upf_tail.real_space_tail_forces(grid, atoms, potentials, {}, density)
        self.assertGreater(float(np.max(np.abs(forces))), 1e-9)
        step = 1.0e-6
        for index in range(len(atoms)):
            for axis in range(3):
                plus = [_Atom(a.symbol, list(a.position)) for a in atoms]
                minus = [_Atom(a.symbol, list(a.position)) for a in atoms]
                plus[index].position[axis] += step
                minus[index].position[axis] -= step
                numeric = -(energy(plus) - energy(minus)) / (2.0 * step)
                # exact but for the grid points whose distance crosses a knot of the table within the step
                self.assertAlmostEqual(forces[index, axis], numeric, delta=1e-3 * abs(numeric) + 1e-12)

    def test_slab_forces_are_the_derivative(self) -> None:
        lattice = np.array([[4.6, 0.0, 0.0], [0.0, 4.6, 0.0], [0.0, 0.0, 30.0]])
        spacing = 0.46
        axis = spacing * np.arange(10)
        z = spacing * np.arange(-14, 15)
        points = np.stack(np.meshgrid(axis, axis, z, indexing="ij"), -1).reshape(-1, 3)
        grid = SlabStubGrid(points, spacing)
        atoms = [_Atom("Fe", [0.13, 0.21, -1.6]), _Atom("Fe", [2.4, 2.2, 1.5])]
        density = 0.04 * np.exp(-0.05 * points[:, 2] ** 2) * (1.0 + 0.1 * np.cos(2 * np.pi * points[:, 0] / 4.6))
        potentials = {"Fe": self.potential}

        def energy(chosen):
            tail = upf_tail.real_space_tail_potential(grid, chosen, potentials, {}, lattice)
            return grid.volume_element * float(np.sum(density * tail))

        forces = upf_tail.real_space_tail_forces(grid, atoms, potentials, {}, density, lattice)
        self.assertGreater(float(np.max(np.abs(forces))), 1e-9)
        step = 1.0e-6
        for index in range(len(atoms)):
            for axis_index in range(3):
                plus = [_Atom(a.symbol, list(a.position)) for a in atoms]
                minus = [_Atom(a.symbol, list(a.position)) for a in atoms]
                plus[index].position[axis_index] += step
                minus[index].position[axis_index] -= step
                numeric = -(energy(plus) - energy(minus)) / (2.0 * step)
                # exact but for the points whose distance to an image crosses a knot of the table within the step
                # (relative to the largest component: the images' terms cancel in the small ones)
                scale = float(np.max(np.abs(forces)))
                self.assertAlmostEqual(forces[index, axis_index], numeric, delta=1e-3 * (abs(numeric) + scale))

    def test_real_space_device_and_host_agree(self) -> None:
        grid = self._cluster(0.5, 12)
        atoms = [_Atom("Fe", [0.11, -0.07, 0.23]), _Atom("Fe", [2.3, 1.1, -1.4])]
        density = 0.03 * np.exp(-0.02 * np.sum(grid.coordinates**2, axis=1))
        results = {}
        for setting in ("auto", "off"):
            with mock.patch.dict(os.environ, {"PARSEC_UPF_TAIL_DEVICE": setting}):
                results[setting] = (
                    upf_tail.real_space_tail_potential(grid, atoms, {"Fe": self.potential}, {}),
                    upf_tail.real_space_tail_forces(grid, atoms, {"Fe": self.potential}, {}, density),
                )
        np.testing.assert_allclose(results["auto"][0], results["off"][0], rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(results["auto"][1], results["off"][1], rtol=1e-9, atol=1e-17)

    def test_slab_images_are_the_lattice_sum(self) -> None:
        lattice = np.array([[4.0, 0.0, 0.0], [1.3, 3.9, 0.0], [0.0, 0.0, 40.0]])
        rng = np.random.default_rng(3)
        fractional = np.column_stack([rng.uniform(0.0, 1.0, (60, 2)), rng.uniform(-0.15, 0.15, 60)])
        points = fractional @ lattice
        grid = SlabStubGrid(points, 0.3)
        atoms = [_Atom("Fe", [0.2, 0.1, 0.4]), _Atom("Fe", [2.1, 1.7, -1.3])]
        tail = upf_tail.real_space_tail_potential(grid, atoms, {"Fe": self.potential}, {}, lattice)
        dr, table, reach = upf_tail.real_space_tail_table(self.potential, 0.3)
        radii = dr * np.arange(table.size)
        brute = np.zeros(points.shape[0])
        for n1 in range(-7, 8):
            for n2 in range(-7, 8):
                for atom in atoms:
                    centre = np.asarray(atom.position) + n1 * lattice[0] + n2 * lattice[1]
                    d = np.linalg.norm(points - centre, axis=1)
                    brute += np.where(d < reach, np.interp(d, radii, table), 0.0)
        np.testing.assert_allclose(tail, brute, rtol=0.0, atol=1e-13 * float(np.max(np.abs(brute))))

    def test_cluster_preparation_and_forces(self) -> None:
        from parsec_python.Forces.local import local_forces
        from parsec_python.models import (
            Atom, EigensolverSettings, GridSettings, HartreeSettings, SCFSettings, SinglePointInput, SpeciesPotential,
        )
        from parsec_python.SCF import prepare_single_point

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Fe.upf"
            _write(path, lambda r: _noise(r) + _rise(r))
            problem = SinglePointInput(
                atoms=[Atom("Fe", [0.05, -0.1, 0.02]), Atom("Fe", [2.0, 1.1, -0.9])],
                pseudopotentials={"Fe": SpeciesPotential(path, 3, pseudopotential_format="upf")},
                grid=GridSettings(spacing=0.5, radius=8.0, expansion_order=6),
                scf=SCFSettings(max_iterations=5, number_of_states=12, convergence_criterion=1.0e-6, xc_functional="pbe"),
                hartree=HartreeSettings(relative_tolerance=1e-10, absolute_tolerance=1e-13, max_iterations=4000),
                eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-8),
            )
            system = prepare_single_point(problem)
            with mock.patch.dict(os.environ, {upf_tail.UPF_LOCAL_TAIL_ENV: "off"}):
                plain = prepare_single_point(problem)
            tail = upf_tail.real_space_tail_potential(system.grid, system.atoms, system.pseudopotentials, {})
            self.assertIsNotNone(tail)
            np.testing.assert_allclose(np.asarray(system.ionic_potential) - np.asarray(plain.ionic_potential), tail,
                                       rtol=0.0, atol=1e-12)
            density = np.asarray(system.initial_density, dtype=float)
            zero = np.zeros_like(density)
            arguments = (system.grid, system.atoms, system.pseudopotentials, problem.pseudopotentials, density, zero, zero)
            with_tail = local_forces(*arguments).ionic
            with mock.patch.dict(os.environ, {upf_tail.UPF_LOCAL_TAIL_ENV: "off"}):
                without = local_forces(*arguments).ionic
            expected = upf_tail.real_space_tail_forces(system.grid, system.atoms, system.pseudopotentials, {}, density)
            np.testing.assert_allclose(np.asarray(with_tail) - np.asarray(without), expected, rtol=1e-9, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
