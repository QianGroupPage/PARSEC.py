"""The irreducible k-point wedge of the magnetic group of magnetic spinors (``PARSEC_MAGNETIC_KPOINT_WEDGE``).

Non-collinear magnetism and spin-polarized spin-orbit coupling kept the whole Monkhorst-Pack mesh on the default
routines (time reversal turns the moments over, and the group found from the atoms ignores them).  Under ``auto`` a
single point reduces its mesh by the magnetic group of its initial moments: the operations of the crystal that map
the grid, its finite-difference operators and the mesh onto themselves and carry every moment onto that of its image,
alone (``k -> R k``) or with time reversal (``k -> -R k``), with the density and the magnetization averaged over it.
Checked here:

* the group: bcc cells with moments along z, [111] and [110], ferromagnetic and antiferromagnetic (the translation
  between the up and the down atom times time reversal), the collinear axis, zero moments (time reversal), the
  rotations of the k-points a group, the wedge against the orbits counted by brute force;
* the averages: invariant under every element (``n(g r) = n(r)``, ``m(g r) = s U' m(r)``) and idempotent, the
  channels of a collinear loop exchanged by the elements that turn the moment over;
* the parser: the wedge, the notes, the species that differ in their polarization alone, the wedge of forces and
  relaxations (``PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE``; the subgroup of ``Move_Flag``, the force average over every
  element of a supercell's group), the cases that keep the whole mesh (``off``, molecular dynamics, ``manual``,
  ``Ignore_Symmetry``, ``Symmetrize_Charge_Density: .false.``, a wedge with more points than the mesh), the values
  of the switches;
* runs on the CPU: the energy, density and magnetization of the wedge against the whole mesh (an Au atom with
  spin-orbit coupling in a cube with its moment along z, x and [111], both loops; an antiferromagnetic Au pair; the
  ties of the zone boundary against the whole mesh with every image of them; the forces of a ferromagnetic Au pair
  moved off its axis against the whole mesh).
"""

from __future__ import annotations

import itertools
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from parsec_python.Grid.kpoints import irreducible_monkhorst_pack, kpoint_sampling, tie_shared_points
from parsec_python.Grid.magnetic_group import (
    MAGNETIC_KPOINT_FORCE_WEDGE_ENV,
    MAGNETIC_KPOINT_WEDGE_ENV,
    MagneticSpaceGroup,
    channel_signs,
    compact_translations,
    every_element,
    magnetic_kpoint_force_wedge_setting,
    magnetic_kpoint_wedge_setting,
    magnetic_space_group,
    mesh_keeping_elements,
    movable_subgroup,
    symmetrize_collinear_channels,
    symmetrize_magnetic,
    with_every_translation,
)
from parsec_python.Grid.space_group import find_grid_space_group, space_group_atom_images
from parsec_python.Input.parsec_input import parse_parsec_input
from parsec_python.models import Atom

_AU = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "Au_POTRE.DAT"
_A = 5.42


def _bcc_group(moments, axis=None):
    lattice = _A * np.eye(3)
    atoms = [Atom("Fe", [0.0, 0.0, 0.0]), Atom("Fe", [_A / 2] * 3)]
    counts, shift = (18, 18, 18), (0.0, 0.0, 0.0)
    group = with_every_translation(find_grid_space_group(lattice, atoms, counts, shift), lattice, atoms, counts, shift)
    images = space_group_atom_images(group, lattice, atoms)
    return lattice, magnetic_space_group(group, images, np.asarray(moments, dtype=float), axis=axis)


def _orbits(rotations, dims, time_reversal: bool) -> int:
    """The orbits of the Gamma-centred mesh ``dims`` under ``rotations`` (and ``k -> -k``), counted point by point."""

    def key(fraction):
        folded = np.asarray(fraction, dtype=float)
        folded = folded - np.floor(folded + 1.0e-9)
        return tuple(int(v) % 10**6 for v in np.rint(folded * 10**6))

    seen, count = set(), 0
    for point in itertools.product(*(range(n) for n in dims)):
        fraction = np.asarray(point, dtype=float) / np.asarray(dims, dtype=float)
        if key(fraction) in seen:
            continue
        count += 1
        for rotation in rotations:
            for sign in ((1, -1) if time_reversal else (1,)):
                seen.add(key(sign * (np.asarray(rotation) @ fraction)))
    return count


class GroupTests(unittest.TestCase):
    def test_bcc_cells(self) -> None:
        # (moments of the two atoms, collinear axis, elements, of them with time reversal, k-point rotations)
        for moments, axis, order, anti, rotations in (
            (((0, 0, 1), (0, 0, 1)), None, 32, 16, 16),  # 4/mm'm' with the centring translation
            (((1, 1, 1), (1, 1, 1)), None, 24, 12, 12),  # -3m'
            (((1, 1, 0), (1, 1, 0)), None, 16, 8, 8),  # mm'm'
            (((0, 0, 1), (0, 0, -1)), None, 32, 16, 16),  # the centring translation times time reversal
            (((0, 0, 1), (0, 0, 1)), (0, 0, 1), 32, 16, 16),
            (((0, 0, 1), (0, 0, -1)), (0, 0, 1), 32, 16, 16),
        ):
            with self.subTest(moments=moments, axis=axis):
                lattice, group = _bcc_group(moments, axis)
                self.assertIsInstance(group, MagneticSpaceGroup)
                self.assertFalse(group.time_reversal)
                self.assertEqual((group.order, group.antiunitary_count), (order, anti))
                matrices = group.kpoint_rotations()
                self.assertEqual(len(matrices), rotations)
                np.testing.assert_array_equal(matrices[0], np.eye(3, dtype=np.int64))
                keys = {matrix.tobytes() for matrix in matrices}
                self.assertTrue(all((x @ y).astype(np.int64).tobytes() in keys for x in matrices for y in matrices))
                for dims in ((4, 4, 4), (5, 5, 5)):
                    wedge = irreducible_monkhorst_pack(lattice, dims, (0, 0, 0), matrices, time_reversal=False)
                    self.assertEqual(wedge.count, _orbits(matrices, dims, False))
                    self.assertAlmostEqual(float(np.sum(wedge.weights)), 1.0, places=13)
                # every moment goes over into that of its image, turned with the sign of its element
                images = space_group_atom_images(group, lattice, [Atom("Fe", [0, 0, 0]), Atom("Fe", [_A / 2] * 3)])
                rows = np.asarray(moments, dtype=float)
                for index in range(group.order):
                    turned = group.signs[index] * (rows @ group.axial_matrices[index].T)
                    np.testing.assert_allclose(rows[images[index]], turned, atol=1.0e-12)
        # the antiferromagnet: the centring translation alone turns the moments over, with time reversal it keeps them
        _, afm = _bcc_group(((0, 0, 1), (0, 0, -1)))
        translations = [index for index in range(afm.order)
                        if np.array_equal(afm.rotation_matrices[index], np.eye(3, dtype=np.int64))]
        self.assertEqual([afm.signs[index] for index in translations], [1, -1])
        self.assertEqual(list(channel_signs(_bcc_group(((0, 0, 1), (0, 0, -1)), (0, 0, 1))[1])[translations]), [1, -1])

    def test_zero_moments_take_time_reversal(self) -> None:
        lattice, group = _bcc_group(((0, 0, 0), (0, 0, 0)))
        self.assertTrue(group.time_reversal)
        self.assertEqual(group.order, 96)
        wedge = irreducible_monkhorst_pack(lattice, (4, 4, 4), (0, 0, 0), group.kpoint_rotations(), time_reversal=True)
        self.assertEqual(wedge.count, 10)

    def test_a_shifted_mesh_keeps_the_elements_that_map_it(self) -> None:
        _, group = _bcc_group(((0, 0, 1), (0, 0, 1)))
        self.assertIs(mesh_keeping_elements(group, (4, 4, 4), (0.5, 0.5, 0.5)), group)
        # a shift of a quarter along z: -k is no point of the mesh, so the elements g T whose -R keeps z go
        shifted = mesh_keeping_elements(group, (4, 4, 4), (0.0, 0.0, 0.25))
        self.assertLess(shifted.order, group.order)
        for index in range(shifted.order):
            rotation = shifted.signs[index] * shifted.reciprocal_rotations[index]
            self.assertEqual(int(rotation[2, 2]), 1)


class AverageTests(unittest.TestCase):
    def setUp(self) -> None:
        from parsec_python.Grid.space_group import periodic_grid_symmetry
        from parsec_python.models import PeriodicCell, PeriodicGridSettings
        from parsec_python.Grid.pbc import build_periodic_grid

        self.lattice = _A * np.eye(3)
        grid_settings = PeriodicGridSettings(spacing=_A / 6, expansion_order=4)
        self.grid = build_periodic_grid(PeriodicCell(lattice_vectors=self.lattice), grid_settings)
        self.build = lambda group: periodic_grid_symmetry(self.grid, group)
        self.rng = np.random.default_rng(7)

    def _group(self, moments, axis=None):
        lattice = self.lattice
        atoms = [Atom("Fe", [0.0, 0.0, 0.0]), Atom("Fe", [_A / 2] * 3)]
        from parsec_python.Grid.pbc import default_periodic_grid_counts

        counts = (6, 6, 6)
        group = with_every_translation(find_grid_space_group(lattice, atoms, counts, (0, 0, 0)), lattice, atoms,
                                       counts, (0, 0, 0))
        images = space_group_atom_images(group, lattice, atoms)
        return magnetic_space_group(group, images, np.asarray(moments, dtype=float), axis=axis)

    def test_the_axial_average_is_invariant_and_idempotent(self) -> None:
        for moments in (((0, 0, 1), (0, 0, 1)), ((1, 1, 1), (-1, -1, -1)), ((0, 0, 0), (0, 0, 0))):
            with self.subTest(moments=moments):
                group = self._group(moments)
                symmetry = self.build(group)
                size = self.grid.size
                density = self.rng.random(size)
                magnetization = self.rng.standard_normal((3, size))
                n, m, reports = symmetrize_magnetic(density, magnetization, symmetry, group, 1.0)
                self.assertEqual(len(reports), 3)
                self.assertAlmostEqual(float(np.sum(n)), float(np.sum(density)), places=9)
                for index in range(group.order):
                    rows = symmetry.image_row(index)
                    np.testing.assert_allclose(n[rows], n, atol=1.0e-12)
                    turned = group.signs[index] * (group.axial_matrices[index] @ m)
                    np.testing.assert_allclose(m[:, rows], 0.0 * m if group.time_reversal else turned, atol=1.0e-12)
                again = symmetrize_magnetic(n, m, symmetry, group, 1.0)
                np.testing.assert_allclose(again[0], n, atol=1.0e-13)
                np.testing.assert_allclose(again[1], m, atol=1.0e-13)

    def test_the_pure_translations_averaged_apart(self) -> None:
        # bcc Fe with parallel moments: the centring translation keeps them alone (T of two elements), 16 cosets
        full = self._group(((0, 0, 1), (0, 0, 1)))
        compact = compact_translations(full)
        self.assertEqual((full.order, compact.order, compact.translation_count), (32, 17, 2))
        self.assertEqual((compact.element_count, compact.antiunitary_count), (32, 16))
        np.testing.assert_array_equal(compact.kpoint_rotations(), full.kpoint_rotations())
        size = self.grid.size
        density, magnetization = self.rng.random(size), self.rng.standard_normal((3, size))
        reference = symmetrize_magnetic(density, magnetization, self.build(full), full, 1.0)
        found = symmetrize_magnetic(density, magnetization, self.build(compact), compact, 1.0)
        np.testing.assert_allclose(found[0], reference[0], atol=1.0e-13)
        np.testing.assert_allclose(found[1], reference[1], atol=1.0e-13)
        collinear = self._group(((0, 0, 1), (0, 0, 1)), axis=(0, 0, 1))
        up, down = self.rng.random(size), self.rng.random(size)
        reference = symmetrize_collinear_channels(up, down, self.build(collinear), collinear, 1.0)
        compact = compact_translations(collinear)
        found = symmetrize_collinear_channels(up, down, self.build(compact), compact, 1.0)
        np.testing.assert_allclose(found[0], reference[0], atol=1.0e-13)
        np.testing.assert_allclose(found[1], reference[1], atol=1.0e-13)
        # antiparallel moments: the translation takes time reversal, no pure translation keeps them alone
        afm = self._group(((0, 0, 1), (0, 0, -1)))
        self.assertIs(compact_translations(afm), afm)

    def test_the_channels_of_an_antiferromagnet(self) -> None:
        group = self._group(((0, 0, 1), (0, 0, -1)), axis=(0, 0, 1))
        symmetry = self.build(group)
        signs = channel_signs(group)
        self.assertTrue(np.any(signs < 0))
        up, down = self.rng.random(self.grid.size), self.rng.random(self.grid.size)
        new_up, new_down, _ = symmetrize_collinear_channels(up, down, symmetry, group, 1.0)
        for index in range(group.order):
            rows = symmetry.image_row(index)
            if signs[index] > 0:
                np.testing.assert_allclose(new_up[rows], new_up, atol=1.0e-12)
            else:
                np.testing.assert_allclose(new_up[rows], new_down, atol=1.0e-12)
        np.testing.assert_allclose(new_up + new_down, symmetrize_magnetic(up + down, np.zeros((3, up.size)), symmetry,
                                                                          group, 1.0)[0], atol=1.0e-13)


_INPUT = """\
Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
{cell}
end Cell_Shape
Lattice_Vector_Scale: 1.0
Grid_Spacing: {spacing}
Expansion_Order: 4
States_Num: {states}
Fermi_Temp: {temperature}
Max_Iter: {max_iter}
Convergence_Criterion: {criterion}
Diag_Tolerance: {diag}
Mixing_Method: Anderson
Mixing_Param: 0.3
Eigensolver: chebff
SO_from_scratch: .true.
{magnetism}
{extra}
Kpoint_Method: mp
begin Monkhorst_Pack_Grid
{mesh}
end Monkhorst_Pack_Grid
Atom_Types_Num: {types}
{species}
Correlation_Type: CA
"""


def _species(symbol, positions, polarization, moments=None, soc=True) -> str:
    rows = "\n".join("  " + " ".join(f"{v:.10f}" for v in p) for p in positions)
    text = (
        f"Atom_Type: {symbol}\n" + ("" if symbol == "Au" else "Element_Symbol: Au\n")
        + f"SO_PSP: {'.true.' if soc else '.false.'}\nLocal_Component: s\n"
        f"Initial_Spin_Polarization: {polarization}\nBegin atom_coord\n{rows}\nEnd atom_coord\n"
    )
    if moments is not None:
        text += "begin Initial_NCL_Moment\n" + "\n".join(" ".join(str(v) for v in m) for m in moments)
        text += "\nend Initial_NCL_Moment\n"
    return text


_BOX = 8.0
_STEP = 0.89


def _atom_text(*, moment=(0, 0, 1), loop="nc", mesh="3 3 1", extra="", criterion="1.0e-10", spacing=_STEP,
               temperature=100.0, max_iter=200):
    """An Au atom in the centre of an 8 bohr cube with its moment along ``moment`` (``loop`` nc: non-collinear; sp:
    spin-polarized spin-orbit coupling along z)."""

    centre = [[_BOX / 2] * 3]
    magnetism = "Non_Collinear_magnetism: .true." if loop == "nc" else "Spin_Polarization: .true."
    species = _species("Au", centre, 0.3, [moment] if loop == "nc" else None)
    return _INPUT.format(
        cell=f"{_BOX} 0 0\n0 {_BOX} 0\n0 0 {_BOX}", spacing=spacing, states=20, criterion=criterion,
        diag=float(criterion) / 10, magnetism=magnetism, extra=extra, mesh=mesh, types=1, species=species,
        temperature=temperature, max_iter=max_iter,
    )


def _pair_text(*, loop="nc", mesh="3 3 1", extra="", criterion="1.0e-10", temperature=100.0, polarization=0.3,
               max_iter=200):
    """Two Au atoms 8 bohr apart along z in an 8 x 8 x 16 cell with antiparallel moments along z (``sp``: two labels
    Au1 and Au2 of the same file with opposite polarizations)."""

    first, second = [[_BOX / 2] * 3], [[_BOX / 2, _BOX / 2, 1.5 * _BOX]]
    if loop == "nc":
        species = _species("Au", first + second, polarization, [(0, 0, 1), (0, 0, -1)])
        types, magnetism = 1, "Non_Collinear_magnetism: .true."
    else:
        species = _species("Au1", first, polarization) + _species("Au2", second, -polarization)
        types, magnetism = 2, "Spin_Polarization: .true."
    return _INPUT.format(
        cell=f"{_BOX} 0 0\n0 {_BOX} 0\n0 0 {2 * _BOX}", spacing=_STEP, states=40, criterion=criterion,
        diag=float(criterion) / 10, magnetism=magnetism, extra=extra, mesh=mesh, types=types, species=species,
        temperature=temperature, max_iter=max_iter,
    )


class _Directory(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)
        for name in ("Au", "Au1", "Au2"):
            shutil.copy(_AU, self.directory / f"{name}_POTRE.DAT")

    def parse(self, text: str, environment=None):
        path = self.directory / "parsec.in"
        path.write_text(text, encoding="utf-8")
        with mock.patch.dict(os.environ, environment or {}):
            return parse_parsec_input(path)

    @staticmethod
    def note(translation) -> str:
        lines = [line for line in translation.warnings if "k-point mesh of" in line]
        return " ".join(lines)


class ParserTests(_Directory):
    def test_the_wedge_of_a_single_point(self) -> None:
        # (input, elements, of them with time reversal, k-points of the wedge, of the mesh)
        for text, order, anti, points, whole in (
            (_atom_text(), 16, 8, 3, 9),
            (_atom_text(moment=(1, 0, 0), mesh="3 3 3"), 16, 8, 6, 27),
            (_atom_text(moment=(1, 1, 1), mesh="3 3 3"), 12, 6, 6, 27),
            (_atom_text(loop="sp"), 16, 8, 3, 9),
            # the translation between the up and the down atom times time reversal (k -> -k)
            (_pair_text(), 32, 16, 3, 9),
            (_pair_text(loop="sp"), 32, 16, 3, 9),
        ):
            with self.subTest(text=text[-300:]):
                translation = self.parse(text)
                problem = translation.problem
                self.assertFalse(translation.routines.fortran)
                self.assertIsInstance(problem.space_group, MagneticSpaceGroup)
                self.assertEqual((problem.space_group.order, problem.space_group.antiunitary_count), (order, anti))
                self.assertTrue(problem.scf.symmetrize_density)
                k_points, weights = kpoint_sampling(problem)
                self.assertEqual(len(k_points), points)
                self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=13)
                self.assertIn(f"reduced to the irreducible wedge of the magnetic group of the initial moments, {order} "
                              f"operations of the space group, {anti} of them with time reversal", self.note(translation))
                self.assertIn(f"{points} of {whole} points", self.note(translation))
                off = self.parse(text, {MAGNETIC_KPOINT_WEDGE_ENV: "off"}).problem
                self.assertIsNone(off.space_group)
                self.assertEqual(len(kpoint_sampling(off)[0]), whole)

    def test_the_whole_mesh_where_the_wedge_does_not_apply(self) -> None:
        dynamics = "Molecular_Dynamics: .true.\nTinit: 300\nT_Final: 300\nT_Step: 10\nTime_Step: 20\nStep_Num: 2"
        for text, environment in (
            (_atom_text(extra="Calculate_Force: .true."), {MAGNETIC_KPOINT_FORCE_WEDGE_ENV: "off"}),
            (_atom_text(extra="Calculate_Force: .true."), {"PARSEC_KPOINT_FORCE_WEDGE": "off"}),
            (_atom_text(extra="Calculate_Force: .true."), {MAGNETIC_KPOINT_WEDGE_ENV: "off"}),
            (_atom_text(extra=dynamics), None),
            (_atom_text(extra="Minimization: manual\nMovement_Num: 2"), None),
            (_atom_text(extra="Ignore_Symmetry: .true."), None),
            (_atom_text(extra="Symmetrize_Charge_Density: .false."), None),
        ):
            with self.subTest(extra=text[-400:], environment=environment):
                translation = self.parse(text, environment)
                self.assertNotIsInstance(translation.problem.space_group, MagneticSpaceGroup)
                self.assertEqual(len(kpoint_sampling(translation.problem)[0]), 9)
        # an Au atom off the centre along x and y: only the mirror z keeps the cell, which turns a moment along x
        # over (with time reversal it keeps it): two elements, whose wedge of a 2 x 2 x 1 mesh holds more points with
        # the ties of the zone boundary than the mesh
        lowered = _atom_text(moment=(1, 0, 0), mesh="2 2 1").replace(
            f"  {_BOX / 2:.10f} {_BOX / 2:.10f} {_BOX / 2:.10f}", f"  {_BOX / 2 + 0.3:.10f} {_BOX / 2 + 0.7:.10f} "
            f"{_BOX / 2:.10f}")
        translation = self.parse(lowered)
        self.assertIsNone(translation.problem.space_group)
        self.assertIn("is kept whole", self.note(translation))
        self.assertEqual(len(kpoint_sampling(translation.problem)[0]), 4)

    def test_the_wedge_of_forces_and_relaxations(self) -> None:
        # (input, elements, of them with time reversal, k-points of the wedge, of the mesh): the forces of a single
        # point and a bfgs or simple relaxation of non-collinear magnetism (PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE=auto)
        for text, order, anti, points, whole in (
            (_atom_text(extra="Calculate_Force: .true."), 16, 8, 3, 9),
            (_atom_text(extra="Minimization: bfgs\nMovement_Num: 2"), 16, 8, 3, 9),
            (_atom_text(extra="Minimization: simple\nMovement_Num: 2"), 16, 8, 3, 9),
            (_pair_text(extra="Calculate_Force: .true."), 32, 16, 3, 9),
            # the first Au atom alone movable: the translation between the two (times time reversal) exchanges a
            # movable and a fixed atom and leaves the group, the eight elements of each atom's site with it
            (_pair_text(extra="Minimization: bfgs\nMovement_Num: 2").replace(
                "Initial_Spin_Polarization: 0.3\n", "Initial_Spin_Polarization: 0.3\nMove_Flag: 1\n"), 16, 8, 3, 9),
        ):
            with self.subTest(text=text[-500:]):
                translation = self.parse(text)
                problem = translation.problem
                self.assertFalse(translation.routines.fortran)
                self.assertIsInstance(problem.space_group, MagneticSpaceGroup)
                self.assertEqual((problem.space_group.element_count, problem.space_group.antiunitary_count),
                                 (order, anti))
                self.assertIsNone(problem.force_space_group)
                self.assertEqual(len(kpoint_sampling(problem)[0]), points)
                self.assertIn("the forces are completed and averaged over its elements", self.note(translation))
                self.assertIn(f"{points} of {whole} points", self.note(translation))
                if "Move_Flag" in text:
                    self.assertIn("16 more exchange movable and fixed atoms (Move_Flag)", self.note(translation))
                off = self.parse(text, {MAGNETIC_KPOINT_FORCE_WEDGE_ENV: "off"}).problem
                self.assertIsNone(off.space_group)
                self.assertEqual(len(kpoint_sampling(off)[0]), whole)
        # the forces complete over every element of a group whose translations are held apart (a supercell)
        from parsec_python.Forces.periodic import space_group_symmetry_operations

        lattice = 2.0 * _A * np.eye(3)
        atoms, moments = [], []
        for cell in itertools.product(range(2), repeat=3):
            base = np.asarray(cell, dtype=float) * _A
            atoms += [Atom("Fe", base), Atom("Fe", base + _A / 2)]
            moments += [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
        counts, shift = (36, 36, 36), (0.0, 0.0, 0.0)
        group = with_every_translation(find_grid_space_group(lattice, atoms, counts, shift), lattice, atoms, counts,
                                       shift)
        full = magnetic_space_group(group, space_group_atom_images(group, lattice, atoms), np.asarray(moments))
        compact = compact_translations(full)
        self.assertGreater(compact.translation_count, 1)
        self.assertEqual(every_element(compact).order, full.order)
        operations = space_group_symmetry_operations(atoms, lattice, compact)
        self.assertEqual(len(operations), full.order)
        forces = np.random.default_rng(7).standard_normal((len(atoms), 3))
        from parsec_python.Forces.symmetry import symmetrize_forces

        np.testing.assert_allclose(
            symmetrize_forces(forces, operations),
            symmetrize_forces(forces, space_group_symmetry_operations(atoms, lattice, full)), atol=1.0e-13,
        )
        # the subgroup of one movable atom: the elements of its site that keep the moments
        site = movable_subgroup(full, space_group_atom_images(full, lattice, atoms), [True] + [False] * 15)
        self.assertEqual(site.order, 16)

    def test_zero_moments_on_a_mesh_without_its_negatives(self) -> None:
        # zero moments take time reversal, which a shift of a quarter does not keep: the unitary elements whose G
        # keeps the mesh remain (the routines of the input's choice: Use_Fortran_Routines .false.)
        for shift in ("0.25 0.25 0.25", "0 0 0.25"):
            with self.subTest(shift=shift):
                text = _atom_text(mesh="2 2 2", extra="Use_Fortran_Routines: .false.\nbegin Monkhorst_Pack_Shift\n"
                                  f"{shift}\nend Monkhorst_Pack_Shift").replace(
                    "Initial_Spin_Polarization: 0.3", "Initial_Spin_Polarization: 0.0")
                translation = self.parse(text)
                group = translation.problem.space_group
                self.assertIsInstance(group, MagneticSpaceGroup)
                self.assertFalse(group.time_reversal)
                self.assertTrue(all(sign == 1 for sign in group.signs))
                k_points, weights = kpoint_sampling(translation.problem)
                self.assertLess(len(k_points), 8)
                self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=13)

    def test_the_switch(self) -> None:
        for name, setting in ((MAGNETIC_KPOINT_WEDGE_ENV, magnetic_kpoint_wedge_setting),
                              (MAGNETIC_KPOINT_FORCE_WEDGE_ENV, magnetic_kpoint_force_wedge_setting)):
            with self.subTest(switch=name):
                for value, expected in (("", "auto"), (" OFF ", "off"), ("auto", "auto")):
                    with mock.patch.dict(os.environ, {name: value}):
                        self.assertEqual(setting(), expected)
                with mock.patch.dict(os.environ, {name: "on"}):
                    with self.assertRaisesRegex(ValueError, "auto or off"):
                        setting()
                    # the parser reads it for every input
                    with self.assertRaises(ValueError):
                        self.parse(_atom_text())


def _archive(directory: Path):
    from parsec_python.tests.archives import read_archive

    return read_archive(directory / "parsec_python_results.npz")


class RunTests(_Directory):
    """Coarse cells on the CPU: the wedge against the whole mesh."""

    def run_cli(self, text: str, environment=None, kpoint_list=None, forces: bool = False) -> dict:
        from parsec_python.cli import main as cli_main

        if kpoint_list is not None:
            start = text.index("Kpoint_Method: mp")
            end = text.index("end Monkhorst_Pack_Grid\n") + len("end Monkhorst_Pack_Grid\n")
            text = text[:start] + kpoint_list + text[end:]
        path = self.directory / "parsec.in"
        path.write_text(text, encoding="utf-8")
        with mock.patch.dict(os.environ, environment or {}):
            code = cli_main([str(path), "--quiet"])
        log = (self.directory / "parsec.out").read_text(encoding="utf-8")
        self.assertEqual(code, 0, log[-2000:])
        archive = _archive(self.directory)
        self.assertTrue(bool(archive["converged"]))
        result = {
            "energy": float(archive["energy_total_ry"]),
            "k": int(archive["n_kpoints"]),
            "density": np.asarray(archive["density_e_per_bohr3"], dtype=float),
        }
        for key in ("magnetic_moment_vector", "magnetic_moment"):
            if key in archive:
                result["moment"] = np.atleast_1d(np.asarray(archive[key], dtype=float))
                break
        if "magnetization_mu_b_per_bohr3" in archive:
            result["magnetization"] = np.asarray(archive["magnetization_mu_b_per_bohr3"], dtype=float)
        if forces:
            result["forces"] = np.asarray(archive["forces_total"], dtype=float)
        return result

    def compare(self, text: str, points: tuple, *, energy: float = 2.0e-9, kpoint_list=None,
                antiparallel: bool = False, zero: bool = False) -> None:
        wedge = self.run_cli(text)
        whole = self.run_cli(text, {MAGNETIC_KPOINT_WEDGE_ENV: "off"}, kpoint_list=kpoint_list)
        self.assertEqual((wedge["k"], whole["k"]), points)
        self.assertAlmostEqual(wedge["energy"], whole["energy"], delta=energy)
        self.assertLess(float(np.max(np.abs(wedge["density"] - whole["density"]))), 1.0e-6)
        # (an antiferromagnet's net moment: zero on the wedge, whose translation times time reversal exchanges the
        # channels; the whole mesh keeps it to the precision of its eigensolver, 1.8e-6 on an A100)
        np.testing.assert_allclose(wedge["moment"], whole["moment"], atol=1.0e-5 if antiparallel else 1.0e-6)
        if zero:
            # (zero initial moments: none arises on either route)
            self.assertLess(float(np.max(np.abs(wedge["moment"]))), 1.0e-8)
            self.assertLess(float(np.max(np.abs(whole["moment"]))), 1.0e-6)
        elif "magnetization" in whole:
            # the moments persist (in an antiferromagnet the net moment is zero)
            self.assertGreater(float(np.max(np.abs(whole["magnetization"]))), 1.0e-4)
            self.assertLess(float(np.max(np.abs(wedge["magnetization"] - whole["magnetization"]))), 1.0e-6)
        elif not antiparallel:
            self.assertGreater(float(np.max(np.abs(whole["moment"]))), 1.0e-2)

    def test_an_atom_with_its_moment_along_z(self) -> None:
        self.compare(_atom_text(), (3, 9))

    def test_an_atom_in_the_collinear_loop(self) -> None:
        self.compare(_atom_text(loop="sp"), (3, 9))

    def test_an_atom_with_its_moment_along_111(self) -> None:
        self.compare(_atom_text(moment=(1, 1, 1), mesh="3 3 3"), (6, 27))

    def test_an_antiferromagnetic_pair(self) -> None:
        # the 1 x 1 x 3 mesh along the pair (the moments persist there; in the plane they decay): Gamma and +-1/3; the
        # whole mesh of the non-collinear loop converges slowly (450 iterations against 32 of the wedge at 1000 K)
        for loop in ("nc", "sp"):
            with self.subTest(loop=loop):
                self.compare(_pair_text(loop=loop, mesh="1 1 3", polarization=0.5, criterion="1.0e-9", max_iter=800,
                                        temperature=1000.0), (2, 3), antiparallel=True, energy=5.0e-9)

    def test_the_forces_of_a_pair_off_its_axis(self) -> None:
        # two Au atoms with parallel moments along z, the second moved off the axis along x: the magnetic group of the
        # mirror y alone times time reversal (k -> (-kx, ky, -kz)), 6 of the 9 points of a 3 x 3 x 1 mesh; the forces
        # (along x and z) of the wedge against the whole mesh (PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE=off)
        species = _species("Au", [[_BOX / 2, _BOX / 2, 4.0], [_BOX / 2 + 0.45, _BOX / 2, 11.3]], 0.5,
                           [(0, 0, 1), (0, 0, 1)])
        text = _INPUT.format(
            cell=f"{_BOX} 0 0\n0 {_BOX} 0\n0 0 {2 * _BOX}", spacing=_STEP, states=28, criterion="1.0e-10", diag=1.0e-11,
            magnetism="Non_Collinear_magnetism: .true.", extra="Calculate_Force: .true.\nMemory_Param: 10", mesh="3 3 1",
            types=1, species=species, temperature=100.0, max_iter=300,
        )
        group = self.parse(text).problem.space_group
        self.assertEqual((group.element_count, group.antiunitary_count), (2, 1))
        wedge = self.run_cli(text, forces=True)
        whole = self.run_cli(text, {MAGNETIC_KPOINT_FORCE_WEDGE_ENV: "off"}, forces=True)
        self.assertEqual((wedge["k"], whole["k"]), (6, 9))
        self.assertAlmostEqual(wedge["energy"], whole["energy"], delta=1.0e-9)
        # (the moments persist: 0.17 bohr magnetons along z, tilted towards x by the moved atom)
        self.assertGreater(float(np.max(np.abs(whole["magnetization"]))), 1.0e-3)
        self.assertLess(float(np.max(np.abs(wedge["magnetization"] - whole["magnetization"]))), 1.0e-6)
        self.assertGreater(float(np.max(np.abs(whole["forces"][:, 0]))), 1.0e-2)
        np.testing.assert_allclose(wedge["forces"], whole["forces"], atol=1.0e-8)
        # the mirror y keeps the forces in the xz plane
        self.assertEqual(float(np.max(np.abs(wedge["forces"][:, 1]))), 0.0)

    def test_zero_moments_in_a_cell_without_symmetry(self) -> None:
        # AuH with Au at a general position: only the identity keeps the cell; with zero moments the group is it and
        # time reversal, whose wedge holds the time-reversal pairs of the mesh and averages the magnetization to zero
        au, h = [[4.13, 4.31, 4.57]], [[4.53, 4.01, 7.37]]
        hydrogen = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "H_POTRE.DAT"
        shutil.copy(hydrogen, self.directory / "H_POTRE.DAT")
        for loop in ("nc", "sp"):
            with self.subTest(loop=loop):
                species = _species("Au", au, 0.0, [(0, 0, 1)] if loop == "nc" else None)
                species += (
                    "Atom_Type: H\nSO_PSP: .false.\nLocal_Component: s\nInitial_Spin_Polarization: 0.0\n"
                    "Begin atom_coord\n  " + " ".join(f"{v:.10f}" for v in h[0]) + "\nEnd atom_coord\n"
                    + ("begin Initial_NCL_Moment\n0 0 1\nend Initial_NCL_Moment\n" if loop == "nc" else "")
                )
                text = _INPUT.format(
                    cell=f"{_BOX} 0 0\n0 {_BOX} 0\n0 0 {_BOX}", spacing=_STEP, states=20, criterion="1.0e-9",
                    diag=1.0e-10, magnetism="Non_Collinear_magnetism: .true." if loop == "nc" else
                    "Spin_Polarization: .true.", extra="", mesh="3 3 1", types=2, species=species, temperature=1000.0,
                    max_iter=300,
                )
                group = self.parse(text).problem.space_group
                self.assertEqual((group.order, group.time_reversal), (1, True))
                self.compare(text, (5, 9), zero=True)

    def test_the_ties_of_the_zone_boundary(self) -> None:
        # a 2 x 2 x 1 mesh: the wedge of an atom with its moment along z against the whole mesh with every image of
        # the points of the zone boundary (+-1/2), each with its share of the weight
        text = _atom_text(mesh="2 2 1")
        problem = self.parse(text).problem
        whole = self.parse(text, {MAGNETIC_KPOINT_WEDGE_ENV: "off"}).problem
        k_points, weights = tie_shared_points(
            *kpoint_sampling(whole), whole.periodic_cell.lattice_vectors, all_ties=True
        )
        fractions = k_points @ whole.periodic_cell.lattice_vectors.T / (2.0 * np.pi)
        listed = "Kpoint_Method: manual\nKpoint_Unit: reciprocal_lattice_vectors\nbegin Kpoint_List\n" + "".join(
            f"  {f[0]:.12f} {f[1]:.12f} {f[2]:.12f} {w:.15f}\n" for f, w in zip(fractions, weights)
        ) + "end Kpoint_List\n"
        self.assertEqual(len(k_points), 9)
        self.compare(text, (len(kpoint_sampling(problem)[0]), 9), kpoint_list=listed)


class SpinSectorTests(_Directory):
    """``PARSEC_SOC_SPIN_KPOINT_SECTORS=auto``: the sectors about z of the collinear spin-orbit loop take the operations
    its spin densities are averaged over (the magnetic wedge) and no others (the device code with NumPy as its array
    backend)."""

    def _system(self, environment):
        from parsec_python.SCF.pbc import prepare_periodic_single_point

        problem = self.parse(_atom_text(loop="sp"), environment).problem
        return problem, prepare_periodic_single_point(problem)

    def test_the_operations_of_the_density_group_alone(self) -> None:
        try:
            import parsec_python.acceleration  # noqa: F401  (installs the parallel k-point backend)
            from parsec_python.acceleration.SCF.kpoint_spinor_sectors import (
                SPIN_SWITCH,
                SWITCH,
                plan_spinor_sectors,
                soc_spin_kpoint_sectors_setting,
            )
        except ImportError as error:  # pragma: no cover - the accelerated package is optional
            self.skipTest(f"no accelerated package: {error}")
        from parsec_python.SCF.kpoint_solver import KPointJob
        from parsec_python.SCF.kpoint_weights import validated_kpoint_weights
        from parsec_python.SCF.kpoints_soc import _sector_geometry, run_self_consistent_soc_kpoints_spin_polarized

        with mock.patch.dict(os.environ, {SPIN_SWITCH: ""}):
            self.assertEqual(soc_spin_kpoint_sectors_setting(), "auto")
        device = {"PARSEC_KPOINT_BACKEND": "numpy-device", SWITCH: "on"}
        for wedge, expected in (("auto", True), ("off", False)):
            with self.subTest(wedge=wedge):
                problem, system = self._system({MAGNETIC_KPOINT_WEDGE_ENV: wedge})
                k_points, weighting = validated_kpoint_weights(*kpoint_sampling(problem), "test")
                with mock.patch.dict(os.environ, {**device, SPIN_SWITCH: "auto"}):
                    geometry = _sector_geometry(system, k_points, weighting, False, magnetic=True)
                    job = KPointJob(len(k_points), int(problem.scf.number_of_states), None, None, None,
                                    geometry=geometry)
                    notes: list = []
                    plans = plan_spinor_sectors(job, notes)
                split = plans is not None and any(plan is not None for plan in plans)
                # the whole mesh averages no density: its sectors would rely on operations only the state keeps
                self.assertEqual(split, expected, notes)
        problem, system = self._system({})
        k_points, weights = kpoint_sampling(problem)
        results = {}
        for value in ("off", "auto"):
            with mock.patch.dict(os.environ, {**device, SPIN_SWITCH: value}):
                results[value] = run_self_consistent_soc_kpoints_spin_polarized(system, k_points, weights)
        whole, sectors = results["off"], results["auto"]
        self.assertTrue(whole.converged and sectors.converged)
        self.assertNotIn("eig_spinor_sector_tasks", whole.timings)
        self.assertGreater(sectors.timings["eig_spinor_sector_kpoints"], 0)
        self.assertGreater(abs(whole.magnetic_moment), 1.0e-2)
        self.assertLess(abs(sectors.energies.total - whole.energies.total), 1.0e-9)
        self.assertLess(abs(sectors.magnetic_moment - whole.magnetic_moment), 1.0e-8)
        self.assertLess(float(np.max(np.abs(sectors.density - whole.density))), 1.0e-9)


if __name__ == "__main__":
    unittest.main()
