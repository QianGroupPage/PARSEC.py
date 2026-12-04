"""The LDOS preconditioner of the mixing (``Mixing_Preconditioner: ldos``) and the Kerker filter of grids with vacuum.

The step ``(1 - v_c chi0)^-1 R`` of the LDOS model against dense linear algebra (one channel, two spin channels with
one Fermi level), the identity without states at the Fermi level, the Gaussian weights and their width, the box of
cluster, slab and cell grids with its Coulomb kernel and Kerker filter, a model of a metal slab in vacuum whose
loop the step converges in a few iterations where the plain and the Kerker loops need many, the keywords and
switches, and SCFs of a bulk cell and a small cluster that end at the energies of the runs without a preconditioner.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.Grid.cell import reciprocal_lattice
from parsec_python.Grid.cluster import build_cluster_grid
from parsec_python.Input.parsec_input import ParsecInputError, UnsupportedParsecOptionError, parse_parsec_input
from parsec_python.Mixer import AndersonMixer, PreconditionedMixer, make_mixer, preconditioned_mixer
from parsec_python.Mixer import ldos_preconditioner as ldos
from parsec_python.Mixer.ldos_preconditioner import (
    BoxKerkerPreconditioner,
    BoxOperator,
    GridBox,
    LdosPreconditioner,
    box_filter,
    ldos_state_weights,
    ldos_width,
    refresh_ldos,
)
from parsec_python.models import GridSettings, MixingSettings

DATA = Path(__file__).resolve().parents[1] / "data"
HOST = {ldos.LDOS_DEVICE_ENV: "host"}


def _cell_box(lattice, shape) -> GridBox:
    return GridBox(tuple(shape), np.asarray(lattice, dtype=float), (True, True, True), np.arange(int(np.prod(shape))))


def _points(lattice, shape) -> np.ndarray:
    indices = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1).reshape(-1, 3)
    return (indices / np.asarray(shape, dtype=float)) @ np.asarray(lattice, dtype=float)


def _dense(operator, size) -> np.ndarray:
    return np.column_stack([operator(np.eye(size)[:, column]) for column in range(size)])


class _Grid:
    """The attributes of a bulk periodic grid that the preconditioners read."""

    boundary_modes = ("wrap", "wrap", "wrap")

    def __init__(self, lattice, shape):
        self.cell = type("Cell", (), {"lattice_vectors": np.asarray(lattice, dtype=float)})()
        self.points_per_axis = np.asarray(shape)
        self.step_vectors = self.cell.lattice_vectors / self.points_per_axis[:, None]
        self.size = int(np.prod(shape))
        self.integer_coordinates = np.stack(
            np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1
        ).reshape(-1, 3)


class _System:
    def __init__(self, grid, mixing, temperature=500.0):
        self.grid = grid
        scf = type("SCF", (), {"fermi_temperature_kelvin": temperature, "fixed_occupations": None})()
        self.input = type("Input", (), {"mixing": mixing, "scf": scf})()


@mock.patch.dict(os.environ, HOST)
class StepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = (6, 6, 8)
        self.lattice = np.array([[6.0, 0.0, 0.0], [1.0, 5.5, 0.0], [0.5, -0.7, 8.0]])
        self.box = _cell_box(self.lattice, self.shape)
        self.size = self.box.size
        self.coulomb = _dense(BoxOperator(self.box, box_filter(self.lattice, self.shape, ldos._coulomb_kernel)).apply_native, self.size)
        rng = np.random.default_rng(3)
        self.rng = rng
        self.up = np.abs(rng.standard_normal(self.size)) * 0.04
        self.up[: self.size // 3] = 0.0  # a region without states at the Fermi level
        self.down = np.abs(rng.standard_normal(self.size)) * 0.02
        self.down[-self.size // 4 :] = 0.0

    def test_the_coulomb_kernel_of_plane_waves(self) -> None:
        operator = BoxOperator(self.box, box_filter(self.lattice, self.shape, ldos._coulomb_kernel))
        for m in ((1, 0, 0), (0, -1, 2), (1, 1, 1)):
            g = np.asarray(m, dtype=float) @ reciprocal_lattice(self.lattice)
            wave = np.cos(_points(self.lattice, self.shape) @ g + 0.4)
            np.testing.assert_allclose(operator.apply_native(wave), 8.0 * np.pi / (g @ g) * wave, atol=1.0e-11)
        np.testing.assert_allclose(operator.apply_native(np.ones(self.size)), 0.0, atol=1.0e-13)

    def test_one_channel_solves_the_dielectric_equation(self) -> None:
        preconditioner = LdosPreconditioner(self.box, 0.05, np, tolerance=1.0e-12, dimension=self.size)
        preconditioner.set_fields([self.up])
        response = -np.diag(self.up) + np.outer(self.up, self.up) / self.up.sum()
        dielectric = np.eye(self.size) - self.coulomb @ response
        residual = self.rng.standard_normal(self.size)
        step = preconditioner.apply(residual)
        np.testing.assert_allclose(dielectric @ step, residual, atol=1.0e-10)
        # the spectrum of the operator is real and at least 1; constants pass unchanged
        values = np.linalg.eigvals(dielectric)
        self.assertGreater(values.real.min(), 1.0 - 1.0e-10)
        self.assertLess(np.abs(values.imag).max(), 1.0e-8)
        np.testing.assert_allclose(preconditioner.apply(np.full(self.size, 0.7)), 0.7, atol=1.0e-12)

    def test_two_channels_share_the_correction_of_the_total_density(self) -> None:
        preconditioner = LdosPreconditioner(self.box, 0.05, np, tolerance=1.0e-12, dimension=self.size)
        preconditioner.set_fields([self.up, self.down])
        total = self.up + self.down
        n = self.size
        jacobian = np.zeros((2 * n, 2 * n))
        for source, channel in enumerate((self.up, self.down)):
            for target, other in enumerate((self.up, self.down)):
                block = np.outer(channel, other) / total.sum() - (np.diag(channel) if source == target else 0.0)
                for out in range(2):
                    jacobian[out * n : (out + 1) * n, target * n : (target + 1) * n] += self.coulomb @ block
        residual = self.rng.standard_normal(2 * n)
        step = preconditioner.apply(residual, channels=2)
        np.testing.assert_allclose((np.eye(2 * n) - jacobian) @ step, residual, atol=1.0e-10)
        # the magnetization residual passes
        np.testing.assert_allclose(step[:n] - step[n:], residual[:n] - residual[n:], atol=1.0e-12)

    def test_without_states_at_the_fermi_level_the_step_is_the_identity(self) -> None:
        preconditioner = LdosPreconditioner(self.box, 0.05, np)
        residual = self.rng.standard_normal(self.size)
        self.assertIs(preconditioner.apply(residual), residual)
        preconditioner.set_fields([None])
        np.testing.assert_array_equal(preconditioner.apply(residual), residual)
        preconditioner.set_fields([np.full(self.size, 1.0e-12)])
        np.testing.assert_array_equal(preconditioner.apply(residual), residual)
        self.assertEqual(preconditioner.apply(np.zeros(self.size)).tolist(), [0.0] * self.size)

    def test_a_mismatched_residual_is_refused(self) -> None:
        preconditioner = LdosPreconditioner(self.box, 0.05, np)
        preconditioner.set_fields([self.up])
        with self.assertRaises(ValueError):
            preconditioner.apply(np.zeros(self.size + 1))
        with self.assertRaises(ValueError):
            preconditioner.apply(np.zeros(2 * self.size), channels=2)


class DeviceTests(unittest.TestCase):
    def test_the_device_step_is_the_host_step(self) -> None:
        cupy = ldos._cupy_or_none()
        if cupy is None:
            self.skipTest("no CUDA device")
        grid = build_cluster_grid(GridSettings(spacing=0.6, radius=4.0))
        box = GridBox.for_grid(grid)
        rng = np.random.default_rng(5)
        up, down = np.abs(rng.standard_normal(grid.size)) * 0.05, np.abs(rng.standard_normal(grid.size)) * 0.02
        residual = rng.standard_normal(2 * grid.size)
        steps = []
        for xp in (np, cupy):
            preconditioner = LdosPreconditioner(box, 0.05, xp, tolerance=1.0e-12, dimension=60)
            preconditioner.set_fields([up, cupy.asarray(down)])
            steps.append(preconditioner.apply(residual, channels=2))
            # a device residual comes back on the device
            on_device = preconditioner.apply(cupy.asarray(residual), channels=2)
            self.assertTrue(type(on_device).__module__.startswith("cupy"))
        np.testing.assert_allclose(steps[1], steps[0], atol=1.0e-10)
        kerker = [BoxKerkerPreconditioner(box, 0.8, xp=xp).apply(residual[: grid.size]) for xp in (np, cupy)]
        np.testing.assert_allclose(kerker[1], kerker[0], atol=1.0e-12)


class WeightTests(unittest.TestCase):
    def test_fermi_weights(self) -> None:
        thermal = 500.0 * ldos.BOLTZMANN_RYDBERG_PER_KELVIN
        levels = np.array([-2.0, -0.006, -0.001, 0.0, 0.002, 0.5])
        # at the width of the SCF: f (1 - f)/kT of its occupations
        f = 1.0 / (np.exp(levels / thermal) + 1.0)
        f[0], f[-1] = 1.0, 0.0
        weights = ldos_state_weights(levels, 0.0, thermal, thermal)
        np.testing.assert_allclose(weights, f * (1.0 - f) / thermal, rtol=1.0e-12)
        self.assertEqual((weights[0], weights[-1]), (0.0, 0.0))
        self.assertIsNone(ldos_state_weights(levels, np.nan, thermal, thermal))
        self.assertIsNone(ldos_state_weights(levels, 0.0, 0.0, thermal))
        # a gap wide against the width: ~0 wherever the SCF put its level in the gap (of four electrons, near
        # either edge or in the middle), whereas a Gaussian centred at that level would weigh an edge level
        gapped = np.array([-0.6, -0.5, -0.3, -0.3, 0.1, 0.2])
        for level in (-0.2, -0.1, 0.0):
            broad = ldos_state_weights(gapped, level, 0.02, thermal, np.array([1, 1, 1, 1, 1, 1]))
            # (exp(-10)/0.02 = 2.3e-3 for the levels 0.2 Ry from the middle; a level at the Fermi level: 12.5)
            self.assertLess(0.0 if broad is None else float(np.max(broad)), 1.0e-2)
        # a metal: the broad weights keep the electron count of the SCF occupations
        metal = np.linspace(-0.3, 0.3, 61)
        counts = np.full(metal.size, 0.5)
        broad = ldos_state_weights(metal, 0.004, 0.05, thermal, counts)
        self.assertGreater(float(np.max(broad)), 1.0)
        preconditioner = LdosPreconditioner(_cell_box(np.eye(3) * 4.0, (4, 4, 4)), 0.05, np, thermal=thermal)
        np.testing.assert_allclose(preconditioner.state_weights(metal, 0.004, counts, multiply=True), 0.5 * broad)
        np.testing.assert_allclose(preconditioner.state_weights(metal, 0.004, counts), broad)

    def test_the_width_follows_the_temperature(self) -> None:
        kelvin = ldos.BOLTZMANN_RYDBERG_PER_KELVIN
        with mock.patch.dict(os.environ, {ldos.LDOS_TEMPERATURE_ENV: "auto"}):
            self.assertAlmostEqual(ldos_width(80.0), 100.0 * 80.0 * kelvin)
            self.assertAlmostEqual(ldos_width(1000.0), 0.2)
            self.assertAlmostEqual(ldos_width(1.0e6), 1.0e6 * kelvin)
            self.assertEqual(ldos_width(0.0), 0.0)
            self.assertEqual(ldos_width(500.0, fixed_occupations=True), 0.0)
        with mock.patch.dict(os.environ, {ldos.LDOS_TEMPERATURE_ENV: "3000"}):
            self.assertAlmostEqual(ldos_width(80.0), 3000.0 * kelvin)
            self.assertEqual(ldos_width(0.0), 0.0)
        for value in ("hot", "-5", "0", "nan"):
            with mock.patch.dict(os.environ, {ldos.LDOS_TEMPERATURE_ENV: value}), self.assertRaises(ValueError):
                ldos_width(80.0)
        with mock.patch.dict(os.environ, {ldos.LDOS_DEVICE_ENV: "gpu"}), self.assertRaises(ValueError):
            ldos.ldos_device_setting()


@mock.patch.dict(os.environ, HOST)
class BoxTests(unittest.TestCase):
    def test_the_box_of_a_cluster(self) -> None:
        grid = build_cluster_grid(GridSettings(spacing=0.7, radius=3.0))
        box = GridBox.for_grid(grid)
        self.assertEqual(box.periodic, (False, False, False))
        self.assertEqual(box.shape, tuple(int(v) for v in grid.index_max - grid.index_min + 1))
        self.assertEqual(np.unique(box.flat).size, grid.size)
        np.testing.assert_allclose(box.lattice, 0.7 * np.diag(box.shape))
        # a constant over the sphere: the Kerker filter keeps the mean of the box and damps the rest
        kerker = BoxKerkerPreconditioner(box, 1.0)
        filtered = kerker.apply(np.ones(grid.size))
        self.assertTrue(np.all(np.isfinite(filtered)))
        self.assertLess(float(np.mean(filtered)), 1.0)
        # symmetric and positive on the domain (an invertible step: the same fixed point)
        matrix = _dense(kerker.apply, grid.size)
        np.testing.assert_allclose(matrix, matrix.T, atol=1.0e-12)
        self.assertGreater(np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).min(), 0.0)

    def test_the_box_of_a_cell_and_its_kerker_filter(self) -> None:
        from parsec_python.Mixer import KerkerPreconditioner

        lattice = np.array([[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.8, -1.1, 6.5]])
        grid = _Grid(lattice, (6, 8, 4))
        box = GridBox.for_grid(grid)
        self.assertEqual(box.periodic, (True, True, True))
        residual = np.random.default_rng(2).standard_normal(grid.size)
        np.testing.assert_allclose(
            BoxKerkerPreconditioner(box, 0.9, 4.0).apply(residual),
            KerkerPreconditioner(lattice, (6, 8, 4), 0.9, 4.0).apply(residual),
            atol=1.0e-13,
        )

    def test_the_dipole_term_of_a_slab_gives_the_isolated_potential(self) -> None:
        # +q and -q Gaussian sheets across the open axis: the potential jumps by 8 pi p across them, flat in vacuum
        shape = (4, 4, 120)
        box = GridBox(shape, np.diag([4.0, 4.0, 30.0]), (True, True, False), np.arange(int(np.prod(shape))))
        z = (np.arange(shape[2]) * 0.25)
        z = np.broadcast_to(z - z.mean(), shape).reshape(-1)
        sheets = (np.exp(-((z + 2.0) ** 2) / 1.28) - np.exp(-((z - 3.0) ** 2) / 1.28)) / (np.sqrt(2 * np.pi) * 0.8 * 16.0)
        profile = sheets.reshape(shape)[0, 0]
        heights = np.arange(shape[2]) * 0.25
        isolated = np.array([-8 * np.pi * np.sum((h - heights[: k + 1]) * profile[: k + 1]) * 0.25 for k, h in enumerate(heights)])
        for dipole, limit in ((False, 1.0), (True, 1.0e-2)):
            values = ldos.BoxCoulomb(box, np, dipole=dipole).apply_native(sheets).reshape(shape)[0, 0]
            deviation = values - isolated
            if dipole:
                self.assertLess(float(np.max(np.abs(deviation - deviation.mean()))), limit)
            else:
                self.assertGreater(float(np.max(np.abs(deviation - deviation.mean()))), limit)

    def test_the_box_of_a_slab(self) -> None:
        from parsec_python.Grid.pbc import build_slab_grid
        from parsec_python.models import PeriodicCell, PeriodicGridSettings

        cell = PeriodicCell(np.array([[5.0, 0.0, 0.0], [2.5, 4.33, 0.0], [0.0, 0.0, 12.0]]), dimensions=2)
        grid = build_slab_grid(cell, PeriodicGridSettings(spacing=0.5, expansion_order=4, periodicity=2, confinement_radius=6.0))
        box = GridBox.for_grid(grid)
        self.assertEqual(box.periodic, (True, True, False))
        self.assertEqual(box.size, grid.size)
        self.assertEqual(np.unique(box.flat).size, grid.size)
        np.testing.assert_allclose(box.lattice[:2], cell.lattice_vectors[:2])
        self.assertAlmostEqual(box.lattice[2, 2], grid.z_step * grid.points_per_axis[2])


@mock.patch.dict(os.environ, HOST)
class SlabModelTests(unittest.TestCase):
    """A metal slab between vacuum: ``V_out = V* + v_c chi0 (V_in - V*)`` with the LDOS model as the true response.

    The plain loop needs many iterations (sloshing along the slab), Kerker's filter damps the vacuum too and does not
    converge in 150 (as in DFTK's aluminium slab with vacuum); the LDOS step of the true LDOS converges in a few, to the
    same fixed point.
    """

    def setUp(self) -> None:
        self.shape = (6, 6, 48)
        self.lattice = np.diag([5.0, 5.0, 60.0])
        self.box = _cell_box(self.lattice, self.shape)
        z = np.arange(self.shape[2]) * 60.0 / self.shape[2]
        profile = np.where(np.abs(z - 30.0) < 15.0, 0.08, 0.0)  # metal in the middle half, vacuum around it
        self.ldos = np.broadcast_to(profile, self.shape).reshape(-1).copy()
        self.coulomb = BoxOperator(self.box, box_filter(self.lattice, self.shape, ldos._coulomb_kernel))
        self.fixed_point = np.random.default_rng(11).standard_normal(self.box.size)
        self.total = float(self.ldos.sum())

    def output(self, potential):
        error = potential - self.fixed_point
        response = -self.ldos * error + self.ldos * (self.ldos @ error) / self.total
        return self.fixed_point + self.coulomb.apply_native(response)

    def iterations(self, mixer, limit=150, tolerance=1.0e-8):
        potential = np.zeros(self.box.size)
        for iteration in range(1, limit + 1):
            output = self.output(potential)
            if np.linalg.norm(output - potential) < tolerance * np.sqrt(potential.size):
                return iteration, potential
            refresh_ldos(mixer, lambda target: [self.ldos])
            potential = mixer.mix(potential, output, iteration=iteration)
        return limit, potential

    def test_the_step_converges_where_the_plain_and_kerker_loops_need_many(self) -> None:
        plain = MixingSettings(parameter=0.3, memory=4, restart=200)
        grid = _Grid(self.lattice, self.shape)
        counts = {}
        for name in ("none", "kerker", "ldos"):
            settings = replace(plain, preconditioner=name)
            mixer = preconditioned_mixer(make_mixer(settings), _System(grid, settings))
            if name == "ldos":
                self.assertIsInstance(mixer.preconditioner, LdosPreconditioner)
            counts[name], potential = self.iterations(mixer)
            if counts[name] < 150:
                np.testing.assert_allclose(potential, self.fixed_point, atol=1.0e-6)
        # (measured: none 57, kerker 150 = not converged, ldos 4; ldos 19 with a GMRES tolerance of 1e-2)
        self.assertLess(counts["ldos"], 10)
        self.assertGreater(counts["none"], 2 * counts["ldos"])
        self.assertGreater(counts["kerker"], counts["ldos"])

    def test_a_density_builder_of_one_density_per_solve_is_refused(self) -> None:
        # (the MPI full-SCF route: its density command releases the results of the solve)
        settings = MixingSettings(preconditioner="ldos")
        system = _System(_Grid(self.lattice, self.shape), settings)
        system.orbital_density_builder = type("Builder", (), {"builds_once_per_solve": True})()
        with self.assertRaises(NotImplementedError):
            preconditioned_mixer(make_mixer(settings), system)
        kerker = MixingSettings(preconditioner="kerker")
        system = _System(_Grid(self.lattice, self.shape), kerker)
        system.orbital_density_builder = type("Builder", (), {"builds_once_per_solve": True})()
        self.assertIsInstance(preconditioned_mixer(make_mixer(kerker), system), PreconditionedMixer)

    def test_other_mixers_ignore_the_refresh(self) -> None:
        mixer = AndersonMixer(MixingSettings())
        refresh_ldos(mixer, lambda target: self.fail("no LDOS is asked of a mixer without the preconditioner"))
        kerker = MixingSettings(preconditioner="kerker")
        wrapped = preconditioned_mixer(make_mixer(kerker), _System(_Grid(self.lattice, self.shape), kerker))
        refresh_ldos(wrapped, lambda target: self.fail("no LDOS is asked of the Kerker filter"))
        self.assertIsInstance(wrapped, PreconditionedMixer)

    def test_the_magnetization_scheme_around_the_step_hands_the_ldos_on(self) -> None:
        # (the magnetization parameter of Mixer/schemes.py wraps the preconditioned mixer of the spin loops)
        from parsec_python.Mixer.magnetization import MagnetizationMixer

        settings = MixingSettings(preconditioner="ldos")
        system = _System(_Grid(self.lattice, self.shape), settings)
        with mock.patch.dict(os.environ, HOST):
            inner = preconditioned_mixer(make_mixer(settings), system, channels=2)
        outer = MagnetizationMixer(inner, 4.0)
        asked = []
        refresh_ldos(outer, lambda target: asked.append(target) or [self.ldos, self.ldos])
        self.assertEqual(len(asked), 1)
        self.assertIs(asked[0], inner.preconditioner)
        self.assertIs(ldos.ldos_target(outer)[0], inner.preconditioner)
        self.assertIsNone(ldos.ldos_target(MagnetizationMixer(AndersonMixer(settings), 4.0)))


_BULK = """Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
 10.26 10.26 10.26
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: lattice_vectors
Grid_Spacing: 0.75
Expansion_Order: 6
States_Num: 26
Fermi_Temp: 500 K
Max_Iter: 80
Convergence_Criterion: 1.0e-6 Ry
Correlation_Type: ca
Eigensolver: chebff
Mixing_Method: Anderson
Mixing_Param: 0.3
{extra}
Atom_Types_Num: 1
Atom_Type: Si
Local_Component: p
begin Atom_Coord
 0.00 0.00 0.00
 0.00 0.50 0.50
 0.50 0.00 0.50
 0.50 0.50 0.00
 0.25 0.25 0.25
 0.25 0.75 0.75
 0.75 0.25 0.75
 0.75 0.75 0.25
end Atom_Coord
"""

_CLUSTER = """Boundary_Sphere_Radius: 9.0 bohr
Grid_Spacing: 0.7 bohr
Coordinate_Unit: Cartesian_Bohr
Expansion_Order: 6
States_Num: 8
Fermi_Temp: 1000 K
Max_Iter: 80
Convergence_Criterion: 1.0e-6 Ry
Correlation_Type: ca
Eigensolver: chebff
{extra}
Atom_Types_Num: 1
Atom_Type: Na
Local_Component: d
begin Atom_Coord
 0.0 0.0 3.1
 0.0 0.0 -3.1
 3.1 0.0 0.0
 -3.3 0.2 0.0
end Atom_Coord
"""


class _Inputs(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.directory = Path(self._folder.name)
        self.count = 0

    def write(self, text: str) -> Path:
        self.count += 1
        folder = self.directory / f"case{self.count}"
        folder.mkdir()
        for name in ("Si_POTRE.DAT", "Na_POTRE.DAT"):
            shutil.copy(DATA / name, folder / name)
        path = folder / "parsec.in"
        path.write_text(text, encoding="utf-8")
        return path


class KeywordTests(_Inputs):
    def test_the_output_line(self) -> None:
        from parsec_python.Output.parsec_output import _preconditioner_lines

        mixing = MixingSettings(preconditioner="ldos")
        warm = type("SCF", (), {"fermi_temperature_kelvin": 500.0, "fixed_occupations": None})()
        (line,) = _preconditioner_lines(mixing, warm)
        self.assertIn(f"GMRES to {ldos.LDOS_RELATIVE_TOLERANCE:.0e}", line)
        self.assertIn(f"at most {ldos.LDOS_KRYLOV_DIMENSION} Krylov vectors", line)
        self.assertIn("LDOS width 0.2 Ry", line)
        for scf in (
            type("SCF", (), {"fermi_temperature_kelvin": 0.0, "fixed_occupations": None})(),
            type("SCF", (), {"fermi_temperature_kelvin": 500.0, "fixed_occupations": (1.0, 1.0)})(),
        ):
            (line,) = _preconditioner_lines(mixing, scf)
            self.assertIn("the identity here", line)
        self.assertEqual(_preconditioner_lines(MixingSettings(), warm), [])

    def test_the_mpi_scf_refuses_ldos_before_its_preparation(self) -> None:
        from parsec_python.acceleration.driver import prepare_single_point

        problem = parse_parsec_input(self.write(_CLUSTER.format(extra="Mixing_Preconditioner: ldos"))).problem
        with self.assertRaises(NotImplementedError):
            prepare_single_point(problem, mpi_context=object())

    def test_ldos_and_kerker_on_every_geometry(self) -> None:
        for text in (_BULK, _CLUSTER):
            for name in ("ldos", "kerker"):
                with self.subTest(name=name, bulk=text is _BULK):
                    mixing = parse_parsec_input(self.write(text.format(extra=f"Mixing_Preconditioner: {name}"))).problem.mixing
                    self.assertEqual(mixing.preconditioner, name)
        self.assertIn("preconditioner='ldos'", repr(MixingSettings(preconditioner="ldos")))
        self.assertNotIn("preconditioner", repr(MixingSettings()))
        translation = parse_parsec_input(self.write(_CLUSTER.format(extra="Mixing_Preconditioner: auto")))
        self.assertEqual(translation.problem.mixing.preconditioner, "none")

    def test_refusals_and_switches(self) -> None:
        with self.assertRaises(UnsupportedParsecOptionError):
            parse_parsec_input(
                self.write(_BULK.format(extra="Mixing_Preconditioner: ldos").replace("Correlation_Type: ca", "Correlation_Type: scan"))
            )
        for name, value in ((ldos.LDOS_TEMPERATURE_ENV, "warm"), (ldos.LDOS_DEVICE_ENV, "gpu")):
            with self.subTest(name=name), mock.patch.dict(os.environ, {name: value}):
                with self.assertRaises(ParsecInputError):
                    parse_parsec_input(self.write(_CLUSTER.format(extra="")))


@mock.patch.dict(os.environ, HOST)
class SCFTests(_Inputs):
    def energy_and_iterations(self, text: str, extra: str) -> tuple[float, int]:
        from parsec_python.cli import main as cli_main

        path = self.write(text.format(extra=extra))
        self.assertEqual(cli_main([str(path), "--quiet"]), 0)
        with np.load(path.parent / "parsec_python_results.npz") as archive:
            energy = float(archive["energy_total_ry"])
        output = (path.parent / "parsec.out").read_text(encoding="utf-8", errors="replace")
        if "ldos" in extra:
            self.assertIn("LDOS preconditioner of the residual", output)
        return energy, output.count("SRE of pot. & charge weighted pot")

    def test_the_preconditioned_scf_ends_at_the_same_energy(self) -> None:
        for text in (_BULK, _CLUSTER):
            plain, _ = self.energy_and_iterations(text, "")
            for extra in ("Mixing_Preconditioner: ldos", "Mixing_Preconditioner: kerker"):
                with self.subTest(bulk=text is _BULK, extra=extra):
                    energy, _ = self.energy_and_iterations(text, extra)
                    # Convergence_Criterion 1e-6 Ry (SRE): the energies of two converged paths agree far below it
                    self.assertAlmostEqual(energy, plain, delta=2.0e-6)


if __name__ == "__main__":
    unittest.main()
