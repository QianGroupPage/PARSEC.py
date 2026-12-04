"""The mixing of a bulk cell by the class of its state (``PARSEC_BULK_METAL_PRECONDITIONER``, Mixer/metal_class.py).

The densities of states of the levels (thermal and material width, the spin degeneracy of every loop through the
electron count, and the state with no occupied band whose density of states could be read), the smallest wavevector
of a cell, the stability of the plain step, the LDOS model's condition numbers of a homogeneous metal and of a metal
with vacuum, the mixer that passes the plain mixer's arguments bit for bit while it keeps no filter and Kerker's
filter once it takes one, the rechecks, the NOTEs, the keywords and the switch, and an SCF of a small bulk cell that
ends at the energy of the loop without the rule.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.Input.parsec_input import ParsecInputError, parse_parsec_input
from parsec_python.Mixer import AndersonMixer, make_mixer, preconditioned_mixer
from parsec_python.Mixer import metal_class
from parsec_python.Mixer.ldos_preconditioner import GridBox, refresh_ldos
from parsec_python.Mixer.metal_class import (
    BULK_METAL_PRECONDITIONER_ENV,
    BulkMetalClass,
    BulkMetalMixer,
    LdosModel,
    ScreeningNumbers,
    screening_numbers,
    smallest_wavevector,
)
from parsec_python.Mixer.preconditioner import KerkerPreconditioner, PreconditionedMixer
from parsec_python.Mixer.schemes import mixer_note
from parsec_python.Occupations import fermi_level_dos as dos_module
from parsec_python.Occupations.fermi_dirac import BOLTZMANN_RYDBERG_PER_KELVIN as KELVIN
from parsec_python.Occupations.fermi_level_dos import (
    fermi_function,
    fermi_level_dos,
    level_weights,
    material_dos,
    material_window,
)
from parsec_python.models import MixingSettings

DATA = Path(__file__).resolve().parents[1] / "data"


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
    def __init__(self, grid, mixing, temperature=500.0, electrons=8.0):
        self.grid = grid
        self.electron_count = electrons
        scf = type("SCF", (), {"fermi_temperature_kelvin": temperature, "fixed_occupations": None})()
        self.input = type("Input", (), {"mixing": mixing, "scf": scf})()


def _free_electron_levels(edge: float, electrons: float, cutoff: int = 6):
    """The levels ``|G|^2`` (Ry) of free electrons in a cube of ``edge`` at the Gamma point, each holding two electrons,
    and the Fermi level of ``electrons`` at 500 K."""

    span = np.arange(-cutoff, cutoff + 1)
    m = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3)
    levels = np.sort(((2.0 * np.pi / edge) ** 2) * np.sum(m * m, axis=1))
    thermal = 500.0 * KELVIN
    lower, upper = levels.min() - 1.0, levels.max()
    for _ in range(200):
        level = 0.5 * (lower + upper)
        if 2.0 * np.sum(fermi_function(levels, level, thermal)) < electrons:
            lower = level
        else:
            upper = level
    return levels, level, thermal


class LevelTests(unittest.TestCase):
    def test_the_material_dos_of_free_electrons(self) -> None:
        # Al-like density in a cube of 4 fcc cells per edge: D = V k_F/pi^2 per Hartree = V k_F/(2 pi^2) per Ry
        edge = 4 * 7.65
        electrons = 3.0 * 4 * 64
        levels, level, thermal = _free_electron_levels(edge, electrons, cutoff=8)
        volume = edge**3
        k_fermi = (3.0 * np.pi**2 * electrons / volume) ** (1.0 / 3.0)
        expected = volume * k_fermi / (2.0 * np.pi**2)
        window = material_window(levels, level, thermal)
        self.assertAlmostEqual(window, dos_module.MATERIAL_WINDOW_RY, places=12)
        material = fermi_level_dos(levels, level, thermal, electrons, window=window)
        # (the shells of free electrons at the Gamma point, 0.042 Ry apart here: two or three in the window)
        self.assertAlmostEqual(material / expected, 1.0, delta=0.25)
        # a narrow band: the window shrinks to 0.8 of the occupied width
        self.assertAlmostEqual(material_window(np.array([0.0, 0.05, 0.3]), 0.05, thermal), 0.04, places=12)
        numbers = screening_numbers(levels, level, thermal, electrons, np.eye(3) * edge)
        self.assertAlmostEqual(numbers.material_dos, material, places=10)
        self.assertLessEqual(numbers.thomas_fermi, np.sqrt(8.0 * np.pi * material / volume) * (1.0 + 1.0e-12))
        # the supercell of a 2 x 2 x 2 mesh: the cell's longest wavelength, the density per volume of the supercell
        cell = screening_numbers(levels, level, thermal, electrons, np.eye(3) * edge, cell_lattice=np.eye(3) * edge / 2)
        self.assertAlmostEqual(cell.smallest_wavevector, 2.0 * np.pi / (edge / 2), places=12)
        self.assertAlmostEqual(cell.thomas_fermi, numbers.thomas_fermi, places=12)

    def test_the_spin_degeneracy_comes_from_the_electron_count(self) -> None:
        levels, level, thermal = _free_electron_levels(15.3, 96.0)
        unpolarized = fermi_level_dos(levels, level, thermal, 96.0)
        # both channels pooled with one Fermi level: every level twice, each holding one electron
        pooled = fermi_level_dos(np.concatenate([levels, levels]), level, thermal, 96.0)
        self.assertAlmostEqual(pooled, unpolarized, places=10)
        # k-point weights as counts: two copies of the levels with weights 1/2 each
        weighted = fermi_level_dos(np.concatenate([levels, levels]), level, thermal, 96.0,
                                   np.full(2 * levels.size, 0.5))
        self.assertAlmostEqual(weighted, unpolarized, places=10)

    def test_a_half_filled_band_at_the_gamma_point_has_no_material_dos(self) -> None:
        # one atom in a 6 bohr cube at the default Fermi_Temp (the levels of one H there): one electron in one
        # level, which its fraction pins to the Fermi level, and the next level 0.85 Ry above.  The occupied levels
        # have no width, so there is no band below the Fermi level to average over and no material measure; the
        # thermal measure of such a state is the smearing's own delta, 1/(2 kT).
        levels = np.array([-0.0638146, 0.7830712, 1.1087583])
        thermal = 80.0 * KELVIN
        self.assertEqual(material_window(levels, levels[0], thermal), 0.0)
        self.assertIsNone(level_weights(levels, levels[0], thermal, 0.0))
        self.assertEqual(material_dos(levels, levels[0], thermal, 1.0), 0.0)
        self.assertAlmostEqual(fermi_level_dos(levels, levels[0], thermal, 1.0) * thermal, 0.5, places=10)
        # no screening estimate: the plain step of the cell is alpha itself, and the cell keeps the plain mixer
        numbers = screening_numbers(levels, levels[0], thermal, 1.0, np.eye(3) * 6.0)
        self.assertEqual(numbers.thomas_fermi, 0.0)
        self.assertFalse(numbers.unstable)
        # the thermal measure alone would put the filter above every wavevector of that cell (10 points per axis:
        # the box corner is sqrt(3) pi/0.6 = 9.07/bohr), so it would damp the whole residual and not the longest
        # wavelengths alone
        thermal_wavevector = np.sqrt(8.0 * np.pi * numbers.thermal_dos / 6.0**3)
        self.assertGreater(thermal_wavevector, np.sqrt(3.0) * np.pi / 0.6)
        # the window is the band's width only while it stays wider than the smearing's own 4 kT
        hot = 500.0 * KELVIN
        self.assertEqual(material_window(np.array([0.0, 0.01, 0.3]), 0.01, hot), 0.0)
        self.assertAlmostEqual(material_window(np.array([0.0, 0.02, 0.3]), 0.02, hot), 0.016, places=12)

    def test_no_smeared_level_means_no_dos(self) -> None:
        levels = np.array([-1.0, -0.5, 0.5, 1.0])
        self.assertEqual(fermi_level_dos(levels, 0.0, 0.0, 4.0), 0.0)
        self.assertEqual(fermi_level_dos(levels, float("nan"), 0.003, 4.0), 0.0)
        # a gap of 1 Ry at 500 K: nothing at the Fermi level
        self.assertLess(fermi_level_dos(levels, 0.0, 500.0 * KELVIN, 4.0), 1.0e-30)

    def test_the_smallest_wavevector(self) -> None:
        self.assertAlmostEqual(smallest_wavevector(np.diag([10.0, 12.0, 30.0])), 2.0 * np.pi / 30.0, places=12)
        a = 7.65
        fcc = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        self.assertAlmostEqual(smallest_wavevector(fcc), 2.0 * np.pi * np.sqrt(3.0) / a, places=12)

    def test_the_stability_of_the_plain_step(self) -> None:
        # alpha (1 + q^2/G_min^2) > 2: unstable
        small = ScreeningNumbers(20.0, 20.0, 448.0, 1.05, 0.82, 0.3, 0.003)
        large = ScreeningNumbers(1300.0, 1300.0, 28650.0, 1.05, 0.205, 0.3, 0.003)
        self.assertFalse(small.unstable)
        self.assertTrue(large.unstable)
        self.assertAlmostEqual(large.plain_step, 0.3 * (1.0 + (1.05 / 0.205) ** 2), places=12)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = (12, 12, 24)
        self.lattice = np.diag([12.0, 12.0, 24.0])
        self.box = GridBox(self.shape, self.lattice, (True, True, True), np.arange(int(np.prod(self.shape))))
        self.model = LdosModel(self.box, np)

    def test_a_homogeneous_metal(self) -> None:
        q = 1.0
        field = self.model.box_field(np.full(self.box.size, q * q / (8.0 * np.pi)))
        plain, filtered = self.model.conditions(field, q)
        g_min = 2.0 * np.pi / 24.0
        # A_0 is diagonal in G: 1 + q^2/G^2 at the smallest wavevector, 1 at G = 0
        self.assertAlmostEqual(plain / (1.0 + q * q / g_min**2), 1.0, delta=0.02)
        self.assertLess(filtered, 1.05)

    def test_a_metal_with_vacuum(self) -> None:
        # the metal fills half of the cell along z: the filter damps the unscreened modes of the vacuum
        q = 1.0
        values = np.zeros(self.shape)
        values[:, :, :12] = 2.0 * q * q / (8.0 * np.pi)
        field = self.model.box_field(values.reshape(-1))
        plain, filtered = self.model.conditions(field, q)
        self.assertGreater(plain, 5.0)
        self.assertGreater(2.0 * filtered, plain)

    def test_the_coarse_box_of_the_long_wavelengths(self) -> None:
        # a field of two wavelengths along z: the coarse box holds it exactly, and the model's numbers are those of
        # the full box
        index = np.stack(np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij"), axis=-1).reshape(-1, 3)
        z = index[:, 2] / self.shape[2]
        values = 0.04 * (1.0 + 0.5 * np.cos(2.0 * np.pi * 2.0 * z))
        model, field = LdosModel.coarse(self.box, values, 1.5)
        # 2 ceil(1.5 L/(2 pi)) + 2 points along the edges of 12 and 24 bohr
        self.assertEqual(model.box.shape, (8, 8, 14))
        coarse_z = np.arange(14) / 14.0
        np.testing.assert_allclose(field[0, 0, :], 0.04 * (1.0 + 0.5 * np.cos(2.0 * np.pi * 2.0 * coarse_z)),
                                   atol=1.0e-14)
        full = self.model.conditions(self.model.box_field(values), 1.0)
        # (30 Lanczos steps from start vectors of other lengths: estimates within a few per cent)
        np.testing.assert_allclose(model.conditions(field, 1.0), full, rtol=0.05)

    def test_the_estimates_of_a_dense_operator(self) -> None:
        shape = (4, 4, 6)
        box = GridBox(shape, np.diag([5.0, 5.0, 7.5]), (True, True, True), np.arange(96))
        model = LdosModel(box, np)
        rng = np.random.default_rng(4)
        field = model.box_field(np.abs(rng.standard_normal(96)) * 0.05)
        root = model.kerker_root(0.9)
        axes = (0, 1, 2)
        for filter_root in (None, root):
            # the operator Q (1 + S (-chi0) S) Q as a dense matrix, built from its parts
            dense = []
            for column in np.eye(96):
                transformed = np.fft.rfftn(column.reshape(shape), axes=axes)
                if filter_root is not None:
                    transformed = transformed * filter_root
                potential = np.fft.irfftn(transformed * model._coulomb_root, s=shape, axes=axes)
                response = field * potential - field * (np.sum(field * potential) / np.sum(field))
                output = transformed + model._coulomb_root * np.fft.rfftn(response, axes=axes)
                if filter_root is not None:
                    output = output * filter_root
                dense.append(np.fft.irfftn(output, s=shape, axes=axes).reshape(-1))
            matrix = np.array(dense).T
            np.testing.assert_allclose(matrix, matrix.T, atol=1.0e-12)
            values = np.linalg.eigvalsh(matrix)
            low, high = model.extremes(field, filter_root, steps=96)
            with self.subTest(filtered=filter_root is not None):
                self.assertAlmostEqual(low, values[0], places=6)
                self.assertAlmostEqual(high, values[-1], places=6)


class _ClassFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.edge = 30.6
        self.shape = (16, 16, 16)
        self.lattice = np.eye(3) * self.edge
        self.grid = _Grid(self.lattice, self.shape)
        self.electrons = 768.0
        self.levels, self.level, self.thermal = _free_electron_levels(self.edge, self.electrons, cutoff=8)
        self.settings = MixingSettings(class_rule="bulk_metal")
        self.system = _System(self.grid, self.settings, electrons=self.electrons)


class MixerTests(_ClassFixture):
    def test_without_the_rule_the_mixer_object(self) -> None:
        mixer = AndersonMixer(MixingSettings())
        self.assertIs(preconditioned_mixer(mixer, _System(self.grid, MixingSettings())), mixer)
        wrapped = preconditioned_mixer(AndersonMixer(self.settings), self.system)
        self.assertIsInstance(wrapped, BulkMetalMixer)
        self.assertIsInstance(wrapped, PreconditionedMixer)
        for temperature in (0.0,):
            with self.subTest(temperature=temperature):
                mixer = AndersonMixer(self.settings)
                self.assertIs(preconditioned_mixer(mixer, _System(self.grid, self.settings, temperature)), mixer)

    def test_no_filter_passes_the_arguments_bit_for_bit(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        plain = make_mixer(self.settings)
        rng = np.random.default_rng(2)
        for iteration in range(1, 6):
            given, output = rng.standard_normal(self.grid.size), rng.standard_normal(self.grid.size)
            self.assertIsNone(wrapped.preconditioner.filter)
            np.testing.assert_array_equal(wrapped.mix(given, output, iteration=iteration),
                                          plain.mix(given, output, iteration=iteration))

    def test_a_gapped_state_decides_without_an_ldos(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        levels = np.concatenate([np.linspace(-1.0, -0.3, 20), np.linspace(0.3, 1.0, 20)])
        refresh_ldos(wrapped, lambda target: self.assertIsNone(target.state_weights(levels, 0.0, None, multiply=True))
                     or [None])
        self.assertIsNone(wrapped.preconditioner.filter)
        (note,) = mixer_note(wrapped)
        self.assertIn("(stable, <= 2): no filter", note)
        self.assertEqual(mixer_note(wrapped), ())

    def test_a_half_filled_band_at_the_gamma_point_keeps_the_plain_mixer(self) -> None:
        # one atom's cell, one electron in the level at the Fermi level (one H in a 6 bohr cube): the smearing's
        # density of states would put Kerker's filter at 10.3/bohr, above the largest wavevector of that grid, and
        # damp the whole residual (0.0102 of it at the cell's longest wavelength) instead of the longest wavelengths
        # alone.  The run reads no density of states from such levels and keeps the plain mixer, bit for bit.
        grid = _Grid(np.eye(3) * 6.0, (10, 10, 10))
        system = _System(grid, self.settings, temperature=80.0, electrons=1.0)
        wrapped = preconditioned_mixer(make_mixer(self.settings), system)
        levels = np.array([-0.0638146, 0.7830712, 1.1087583])
        refresh_ldos(wrapped, lambda target: self.assertIsNone(
            target.state_weights(levels, levels[0], None, multiply=True)) or [None])
        self.assertIsNone(wrapped.preconditioner.filter)
        (note,) = mixer_note(wrapped)
        self.assertIn("(stable, <= 2): no filter", note)
        plain = make_mixer(self.settings)
        rng = np.random.default_rng(3)
        for iteration in range(1, 4):
            given, output = rng.standard_normal(grid.size), rng.standard_normal(grid.size)
            np.testing.assert_array_equal(wrapped.mix(given, output, iteration=iteration),
                                          plain.mix(given, output, iteration=iteration))
        # and no recheck follows (the levels keep their shape)
        for _ in range(2 * metal_class.RECHECK_SPACING):
            self.assertIsNone(wrapped.preconditioner.state_weights(levels, levels[0], None, multiply=True))
        self.assertEqual(len(wrapped.preconditioner.decisions), 1)

    def test_a_large_homogeneous_metal_takes_kerker_at_its_wavevector(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        target = wrapped.preconditioner

        def fields(check):
            weights = check.state_weights(self.levels, self.level, None, multiply=True)
            self.assertIsNotNone(weights)
            # a homogeneous LDOS of the weights' integral (the free electrons' states are plane waves)
            total = 2.0 * float(np.sum(weights)) / (self.edge**3)
            return [np.full(self.grid.size, total)]

        refresh_ldos(wrapped, fields)
        self.assertIsNotNone(target.filter)
        numbers = target.decisions[-1].numbers
        self.assertTrue(numbers.unstable)
        self.assertAlmostEqual(target.filter.wavevector, numbers.thomas_fermi, places=12)
        rng = np.random.default_rng(8)
        given, output = rng.standard_normal(self.grid.size), rng.standard_normal(self.grid.size)
        kerker = KerkerPreconditioner.for_grid(self.grid, numbers.thomas_fermi)
        expected = given + self.settings.parameter * kerker.apply(output - given)
        np.testing.assert_allclose(wrapped.mix(given, output, iteration=1), expected, atol=1.0e-13)
        (note,) = mixer_note(wrapped)
        self.assertIn("Kerker's filter, q0", note)

    def test_a_change_of_the_decision_clears_the_history(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        target = wrapped.preconditioner
        target.state_weights(self.levels, self.level, None, multiply=True)
        target.set_fields([np.full(self.grid.size, 0.04)])
        self.assertIsNotNone(target.filter)
        rng = np.random.default_rng(9)
        for iteration in range(1, 5):
            wrapped.mix(rng.standard_normal(self.grid.size), rng.standard_normal(self.grid.size), iteration=iteration)
        # the levels open a gap: a recheck after RECHECK_SPACING iterations, no filter, a reset of the history
        gapped = np.concatenate([np.linspace(-1.0, -0.3, 20), np.linspace(0.3, 1.0, 20)])
        for _ in range(metal_class.RECHECK_SPACING):
            target.state_weights(gapped, 0.0, None, multiply=True)
        self.assertIsNone(target.filter)
        self.assertTrue(target.changed)
        with mock.patch.object(wrapped.inner, "reset", wraps=wrapped.inner.reset) as reset:
            wrapped.mix(rng.standard_normal(self.grid.size), rng.standard_normal(self.grid.size), iteration=5)
        reset.assert_called_once()
        self.assertEqual(target.changes, 1)

    def test_a_crystal_in_a_supercell_is_judged_on_the_grid(self) -> None:
        # an LDOS that repeats every quarter of the box: the smallest wavevector stays that of the grid (a perfect
        # crystal in a supercell, the supercell of a k-point mesh), the filter acts, and no recheck follows
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        target = wrapped.preconditioner
        target.state_weights(self.levels, self.level, None, multiply=True)
        index = np.stack(np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij"), axis=-1).reshape(-1, 3)
        phase = 2.0 * np.pi * 4.0 * index / np.asarray(self.shape, dtype=float)
        values = 0.04 * (1.0 + 0.1 * (np.cos(phase[:, 0]) + np.cos(phase[:, 1]) + np.cos(phase[:, 2])))
        target.set_fields([values])
        numbers = target.decisions[-1].numbers
        self.assertAlmostEqual(numbers.smallest_wavevector, 2.0 * np.pi / self.edge, places=12)
        self.assertTrue(numbers.unstable)
        self.assertIsNotNone(target.filter)
        for _ in range(2 * metal_class.RECHECK_SPACING):
            self.assertIsNone(target.state_weights(self.levels, self.level, None, multiply=True))
        self.assertEqual(len(target.decisions), 1)

    def test_the_box_is_built_at_the_first_check_that_needs_an_ldos(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        target = wrapped.preconditioner
        gapped = np.concatenate([np.linspace(-1.0, -0.3, 20), np.linspace(0.3, 1.0, 20)])
        target.state_weights(gapped, 0.0, None, multiply=True)
        self.assertIsNone(target._box)
        for _ in range(metal_class.RECHECK_SPACING):
            target.state_weights(self.levels, self.level, None, multiply=True)
        target.set_fields([np.full(self.grid.size, 0.04)])
        self.assertIsNotNone(target._box)
        self.assertIsNotNone(target.filter)

    def test_the_supercell_of_a_mesh_is_judged_on_its_cell(self) -> None:
        # the grid of a 4 x 4 x 4 supercell: the cell's smallest wavevector, four times the grid's, a stable plain step
        settings = MixingSettings(class_rule="bulk_metal", class_cell_repeats=(4, 4, 4))
        wrapped = preconditioned_mixer(make_mixer(settings), _System(self.grid, settings, electrons=self.electrons))
        target = wrapped.preconditioner
        self.assertIsNone(target.state_weights(self.levels, self.level, None, multiply=True))
        numbers = target.decisions[-1].numbers
        self.assertAlmostEqual(numbers.smallest_wavevector, 4.0 * 2.0 * np.pi / self.edge, places=12)
        self.assertFalse(numbers.unstable)
        grid_numbers = screening_numbers(self.levels, self.level, self.thermal, self.electrons, self.lattice)
        self.assertGreater(grid_numbers.plain_step, numbers.plain_step)
        # the model of a check runs on the cell's box with the LDOS averaged over the cell's translations
        index = np.stack(np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij"), axis=-1).reshape(-1, 3)
        cell_values = 0.04 * (1.0 + 0.2 * np.cos(2.0 * np.pi * 4.0 * index[:, 0] / self.shape[0]))
        box, folded = target._model_box(cell_values + 1.0e-3 * np.cos(2.0 * np.pi * index[:, 1] / self.shape[1]))
        self.assertEqual(box.shape, (4, 4, 4))
        np.testing.assert_allclose(box.lattice, self.lattice / 4.0, atol=1.0e-12)
        np.testing.assert_allclose(folded, np.tile(cell_values.reshape(self.shape)[:4, :4, :4].reshape(-1), 1),
                                   atol=1.0e-15)
        with self.assertRaises(ValueError):
            MixingSettings(class_cell_repeats=(2, 0, 2))
        self.assertNotIn("class_cell_repeats", repr(MixingSettings()))

    def test_stall_broyden_notes_and_ends_the_checks(self) -> None:
        from parsec_python.Mixer.stall_broyden import StallBroydenMixer

        rng = np.random.default_rng(12)

        def stalled(mixer):
            given = rng.standard_normal(self.grid.size)
            for iteration in range(1, 13):
                mixer.mix(given, given + 1.0e-3 * (1.0 + 0.01 * rng.standard_normal(self.grid.size)),
                          iteration=iteration)

        # a filter in force: the stall prints that the Broyden mixer does not take the steps
        inner = preconditioned_mixer(make_mixer(self.settings), self.system)
        inner.preconditioner.state_weights(self.levels, self.level, None, multiply=True)
        inner.preconditioner.set_fields([np.full(self.grid.size, 0.04)])
        mixer_note(inner)
        wrapped = StallBroydenMixer(inner)
        stalled(wrapped)
        self.assertIsNone(wrapped.switched_at)
        notes = mixer_note(wrapped)
        self.assertTrue(any("does not take the steps" in note for note in notes))
        # no filter: Broyden takes over and the class checks end with a NOTE
        inner = preconditioned_mixer(make_mixer(self.settings), self.system)
        gapped = np.concatenate([np.linspace(-1.0, -0.3, 20), np.linspace(0.3, 1.0, 20)])
        inner.preconditioner.state_weights(gapped, 0.0, None, multiply=True)
        mixer_note(inner)
        wrapped = StallBroydenMixer(inner)
        stalled(wrapped)
        self.assertIsNotNone(wrapped.switched_at)
        notes = mixer_note(wrapped)
        self.assertTrue(any("no further checks" in note for note in notes))
        self.assertTrue(inner.preconditioner.retired)
        for _ in range(2 * metal_class.RECHECK_SPACING):
            self.assertIsNone(inner.preconditioner.state_weights(self.levels, self.level, None, multiply=True))

    def test_a_metal_with_vacuum_keeps_the_plain_mixer(self) -> None:
        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        target = wrapped.preconditioner
        target.state_weights(self.levels, self.level, None, multiply=True)
        values = np.zeros(self.shape)
        values[:, :, :8] = 0.08
        target.set_fields([values.reshape(-1)])
        self.assertIsNone(target.filter)
        self.assertIsNotNone(target.decisions[-1].plain_condition)

    def test_stall_broyden_takes_the_plain_mixer_while_no_filter_acts(self) -> None:
        from parsec_python.Mixer.stall_broyden import _broyden_like

        wrapped = preconditioned_mixer(make_mixer(self.settings), self.system)
        self.assertIsNotNone(_broyden_like(wrapped))
        target = wrapped.preconditioner
        target.state_weights(self.levels, self.level, None, multiply=True)
        target.set_fields([np.full(self.grid.size, 0.04)])
        self.assertIsNone(_broyden_like(wrapped))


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

_CLUSTER = (
    "Boundary_Sphere_Radius: 4.0 bohr\nGrid_Spacing: 0.8 bohr\n"
    "Coordinate_Unit: Cartesian_Bohr\nExpansion_Order: 4\nStates_Num: 3\n"
    "Eigensolver: chebff\n{extra}\nAtom_Types_Num: 1\nAtom_Type: H\n"
    "Local_Component: s\nbegin Atom_Coord\n 0.0 0.0 0.0\nend Atom_Coord\n"
)


class KeywordTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.directory = Path(self._folder.name)
        self.count = 0

    def write(self, text: str) -> Path:
        self.count += 1
        folder = self.directory / f"case{self.count}"
        folder.mkdir()
        for name in ("Si_POTRE.DAT", "H_POTRE.DAT"):
            shutil.copy(DATA / name, folder / name)
        path = folder / "parsec.in"
        path.write_text(text, encoding="utf-8")
        return path

    def mixing(self, text: str, **environment):
        with mock.patch.dict(os.environ, environment):
            return parse_parsec_input(self.write(text)).problem.mixing

    def test_auto_of_a_bulk_cell_takes_the_rule(self) -> None:
        self.assertEqual(self.mixing(_BULK.format(extra="")).class_rule, "bulk_metal")
        self.assertEqual(self.mixing(_BULK.format(extra="Mixing_Preconditioner: auto")).class_rule, "bulk_metal")
        self.assertEqual(self.mixing(_BULK.format(extra=""), **{BULK_METAL_PRECONDITIONER_ENV: "off"}),
                         MixingSettings())
        for extra in ("Mixing_Preconditioner: none", "Mixing_Preconditioner: kerker", "Mixing_Preconditioner: ldos"):
            with self.subTest(extra=extra):
                self.assertEqual(self.mixing(_BULK.format(extra=extra)).class_rule, "none")
        self.assertEqual(self.mixing(_CLUSTER.format(extra="")).class_rule, "none")
        self.assertEqual(self.mixing(_BULK.format(extra="").replace("Fermi_Temp: 500 K", "Fermi_Temp: 0 K")).class_rule,
                         "none")
        self.assertEqual(
            self.mixing(_BULK.format(extra="").replace("Correlation_Type: ca", "Correlation_Type: scan")).class_rule,
            "none",
        )

    def test_the_switch_and_the_settings(self) -> None:
        with self.assertRaises(ParsecInputError):
            self.mixing(_BULK.format(extra=""), **{BULK_METAL_PRECONDITIONER_ENV: "kerker"})
        self.assertNotIn("class_rule", repr(MixingSettings()))
        self.assertIn("class_rule='bulk_metal'", repr(MixingSettings(class_rule="bulk_metal")))
        with self.assertRaises(ValueError):
            MixingSettings(class_rule="metal")
        with self.assertRaises(ValueError):
            MixingSettings(class_rule="bulk_metal", preconditioner="kerker")

    def test_the_supercell_of_a_mesh_carries_its_repeats(self) -> None:
        from parsec_python.SCF import kpoint_supercell as route
        from parsec_python.tests.unit.test_kpoint_supercell_route import _silicon_input, _translation

        path = _silicon_input(self.directory / "trim", spacing=0.85, order=6)
        with mock.patch.dict(os.environ, {route.TRIM_SWITCH: "on"}):
            supercell, repeats = route.supercell_of_trim_mesh(_translation(path).problem)
            self.assertEqual(tuple(repeats), (2, 2, 2))
            self.assertEqual(supercell.mixing.class_rule, "bulk_metal")
            self.assertEqual(supercell.mixing.class_cell_repeats, (2, 2, 2))
            with mock.patch.dict(os.environ, {BULK_METAL_PRECONDITIONER_ENV: "off"}):
                supercell, _ = route.supercell_of_trim_mesh(_translation(path).problem)
            self.assertEqual(supercell.mixing, MixingSettings())

    def test_the_output_line(self) -> None:
        from parsec_python.Output.parsec_output import _preconditioner_lines

        (line,) = _preconditioner_lines(MixingSettings(class_rule="bulk_metal"))
        self.assertIn("Mixing of the bulk cell by its class", line)
        self.assertEqual(_preconditioner_lines(MixingSettings()), [])


class BulkSCFTests(KeywordTests):
    def run_case(self, **environment) -> tuple[float, str]:
        from parsec_python.cli import main as cli_main

        path = self.write(_BULK.format(extra=""))
        with mock.patch.dict(os.environ, {"PARSEC_LDOS_DEVICE": "host", **environment}):
            self.assertEqual(cli_main([str(path), "--quiet"]), 0)
        with np.load(path.parent / "parsec_python_results.npz") as archive:
            energy = float(archive["energy_total_ry"])
        return energy, (path.parent / "parsec.out").read_text(encoding="utf-8", errors="replace")

    def test_the_rule_ends_at_the_energy_of_the_plain_loop(self) -> None:
        plain, text = self.run_case(**{BULK_METAL_PRECONDITIONER_ENV: "off"})
        self.assertNotIn("by its class", text)
        energy, text = self.run_case()
        self.assertIn("Mixing of the bulk cell by its class", text)
        self.assertIn("NOTE: mixing of the bulk cell by its class", text)
        # a gapped Si8 cell: no filter, the plain loop bit for bit
        self.assertIn("no filter", text)
        self.assertEqual(energy, plain)


if __name__ == "__main__":
    unittest.main()
