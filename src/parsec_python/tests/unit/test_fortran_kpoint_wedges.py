"""Exact k-point wedges on oblique grids: the density average of a ``Kpoint_List``
(``PARSEC_KPOINT_LIST_DENSITY_GROUP``) and the wedges of the Fortran-derived routines that the input did not request
for slabs (``PARSEC_FORTRAN_SLAB_WEDGE``), generalized regular grids (``PARSEC_FORTRAN_GENERALIZED_WEDGE``) and
magnetic spinors (``PARSEC_FORTRAN_MAGNETIC_WEDGE``).

Checked at the parser: the groups, the points and their weights under each value, that the points with the group's
orbits are the whole mesh or the stars of a list at their shortest images with shared ties, the notes, the off values
(the former problem) and the refusal of unknown values.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from parsec_python.Grid.cell import reciprocal_lattice
from parsec_python.Grid.kpoints import kpoint_sampling, shortest_images
from parsec_python.Grid.list_density_group import (
    exact_list_operations,
    kpoint_list_density_group_setting,
    unfolded_list,
)
from parsec_python.Grid.magnetic_group import MagneticSpaceGroup
from parsec_python.Input.fortran_kpoint_wedges import (
    fortran_generalized_wedge_setting,
    fortran_magnetic_wedge_setting,
    fortran_slab_wedge_setting,
)
from parsec_python.Input.parsec_input import parse_parsec_input

_ROOT = Path(__file__).resolve().parents[4]
_AU = _ROOT / "examples" / "0d_AuH" / "Au_POTRE.DAT"
_C = _ROOT / "examples" / "3d_diamond_benchmark" / "C_POTRE.DAT"

_BULK = """\
Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
{cell}
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: {spacing}
Expansion_Order: 6
States_Num: {states}
Fermi_Temp: 1000.0
Correlation_Type: CA
Eigensolver: chebff
{extra}
{sampling}
Atom_Types_Num: 1
Atom_Type: Au
Local_Component: s
{species}begin Atom_Coord
{coordinates}
end Atom_Coord
{moments}"""
_BCC = "-3.2 3.2 3.2\n3.2 -3.2 3.2\n3.2 3.2 -3.2"
_A_HCP, _C_HCP = 5.45, 8.9
_HCP = f"{_A_HCP} 0.0 0.0\n{-_A_HCP / 2} {_A_HCP * 3 ** 0.5 / 2} 0.0\n0.0 0.0 {_C_HCP}"
_SYMMETRIZE = "Symmetrize_Charge_Density: .true."
_REQUESTED = "Use_Fortran_Routines: .true."

_GRAPHENE = """\
Periodic_System: .true.
Boundary_Conditions: slab
begin Cell_Shape
  4.6487000000 0.0000000000 0.0
  -2.3243500000 4.0258922946 0.0
end Cell_Shape
Boundary_Sphere_Radius: 6.0
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.35
Expansion_Order: 6
Correlation_Type: pbe
States_Num: 8
Fermi_Temp: 500 K
Kpoint_Method: mp
begin Monkhorst_Pack_Grid
6 6 1
end Monkhorst_Pack_Grid
{extra}
Atom_Types_Num: 1
Atom_Type: C
Local_Component: d
begin Atom_Coord
     0.0000000000    0.0000000000    0.0000000000
     0.0000000000    2.6839281964    0.0000000000
end Atom_Coord
"""


def _mesh(dims, shift=None) -> str:
    text = "Kpoint_Method: mp\nbegin Monkhorst_Pack_Grid\n" + " ".join(str(n) for n in dims) + "\nend Monkhorst_Pack_Grid"
    if shift is not None:
        text += "\nbegin Monkhorst_Pack_Shift\n" + " ".join(str(s) for s in shift) + "\nend Monkhorst_Pack_Shift"
    return text


def _list(fractions, weights) -> str:
    rows = "\n".join(" ".join(f"{v:.16f}" for v in f) + f" {w:.16e}" for f, w in zip(fractions, weights))
    return "Kpoint_Method: manual\nKpoint_Unit: reciprocal_lattice_vectors\nbegin Kpoint_List\n" + rows + "\nend Kpoint_List"


def _centred_mesh(n: int) -> np.ndarray:
    values = np.arange(n) / n
    values = values - np.ceil(values - 0.5)
    return np.array([(a, b, c) for a in values for b in values for c in values])


def _bcc(sampling: str, extra: str = "") -> str:
    return _BULK.format(cell=_BCC, spacing=0.35, states=12, extra=extra, sampling=sampling, species="",
                        coordinates="  0.0 0.0 0.0", moments="")


def _hcp(sampling: str, extra: str = "") -> str:
    lattice = np.array([[_A_HCP, 0.0, 0.0], [-_A_HCP / 2, _A_HCP * 3 ** 0.5 / 2, 0.0], [0.0, 0.0, _C_HCP]])
    coordinates = "\n".join(
        "  " + " ".join(f"{v:.10f}" for v in np.asarray(f) @ lattice) for f in ((1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75))
    )
    # (order 12 on 12 points per axis: a grid the default routines do not take, the Fortran-derived routines by default)
    return _BULK.format(cell=_HCP, spacing=0.45, states=24, extra=extra, sampling=sampling, species="",
                        coordinates=coordinates, moments="").replace("Expansion_Order: 6", "Expansion_Order: 12")


def _pair(kind: str, moment=(1, 0, 0), extra: str = "") -> str:
    """Two Au atoms on z in an 8 x 8 x 16 bohr cell, the first moved one grid step (the group keeps its translations
    on Fortran's grid), with non-collinear moments ``moment`` (``kind`` nc) or collinear spin with spin-orbit coupling
    (``ss``), and a shifted 4 x 4 x 2 mesh (the Fortran-derived routines by default)."""

    if kind == "nc":
        species = "SO_PSP: .true.\nInitial_Spin_Polarization: 0.3\n"
        moments = "begin Initial_NCL_Moment\n" + "".join(
            f"  {moment[0]} {moment[1]} {moment[2]}\n" for _ in range(2)) + "end Initial_NCL_Moment\n"
        extra = "Non_Collinear_magnetism: .true.\n" + extra
    else:
        species = "SO_PSP: .true.\nInitial_Spin_Polarization: 0.3\n"
        moments = ""
        extra = "Spin_Polarization: .true.\nSO_from_scratch: .true.\n" + extra
    return _BULK.format(cell="8.0 0.0 0.0\n0.0 8.0 0.0\n0.0 0.0 16.0", spacing=0.4 * (1 - 1e-9), states=40,
                        extra=extra, sampling=_mesh((4, 4, 2), (0.5, 0.5, 0.5)), species=species,
                        coordinates="  4.0 4.0 4.4\n  4.0 4.0 12.0", moments=moments)


def _expanded(points, weights, lattice, rotations):
    """The weighted points ``+-G f`` of every point under the k-space ``rotations`` (each orbit sharing the point's
    weight), as reciprocal-lattice coordinates and weights."""

    reciprocal = reciprocal_lattice(np.asarray(lattice, dtype=np.float64))
    fractions = np.atleast_2d(np.asarray(points, dtype=np.float64)) @ np.linalg.inv(reciprocal)
    matrices = [np.asarray(rotation, dtype=np.float64) for rotation in rotations]
    out, shares = [], []
    for fraction, weight in zip(fractions, np.asarray(weights, dtype=np.float64)):
        images = [m @ fraction for m in matrices]
        images += [-image for image in images]
        distinct = []
        for image in images:
            if not any(np.max(np.abs(image - other)) < 1.0e-8 for other in distinct):
                distinct.append(image)
        out += distinct
        shares += [weight / len(distinct)] * len(distinct)
    return np.asarray(out), np.asarray(shares)


def _whole_mesh_of_shared_ties(fractions, lattice):
    """Every point of a whole mesh (reciprocal-lattice coordinates) at each of its shortest images with an equal share
    of ``1/n``: coordinates and weights."""

    reciprocal = reciprocal_lattice(np.asarray(lattice, dtype=np.float64))
    groups = shortest_images(np.asarray(fractions, dtype=np.float64), reciprocal)
    shares = np.concatenate([np.full(group.shape[0], 1.0 / (len(groups) * group.shape[0])) for group in groups])
    return np.vstack(groups), shares


def _same_weighted_set(first, first_weights, second, second_weights) -> bool:
    if len(first) != len(second):
        return False
    used = np.zeros(len(second), dtype=bool)
    for point, weight in zip(first, first_weights):
        distance = np.max(np.abs(second - point[None, :]), axis=1)
        distance[used] = np.inf
        index = int(np.argmin(distance))
        if distance[index] > 1.0e-8 or abs(weight - second_weights[index]) > 1.0e-12:
            return False
        used[index] = True
    return True


class _Directory(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)
        shutil.copy(_AU, self.directory / "Au_POTRE.DAT")
        shutil.copy(_C, self.directory / "C_POTRE.DAT")

    def parse(self, text: str, environment=None):
        path = self.directory / "parsec.in"
        path.write_text(text, encoding="utf-8")
        with mock.patch.dict(os.environ, environment or {}):
            return parse_parsec_input(path)

    @staticmethod
    def notes(translation, name: str) -> list[str]:
        return [line for line in translation.warnings if name in line]


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        for function, name, values in (
            (kpoint_list_density_group_setting, "PARSEC_KPOINT_LIST_DENSITY_GROUP", ("auto", "all", "exact", "staged", "off")),
            (fortran_slab_wedge_setting, "PARSEC_FORTRAN_SLAB_WEDGE", ("auto", "all", "off")),
            (fortran_generalized_wedge_setting, "PARSEC_FORTRAN_GENERALIZED_WEDGE", ("auto", "all", "off")),
            (fortran_magnetic_wedge_setting, "PARSEC_FORTRAN_MAGNETIC_WEDGE", ("auto", "all", "off")),
        ):
            with self.subTest(name=name):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(name, None)
                    self.assertEqual(function(), "auto")
                for value in values:
                    with mock.patch.dict(os.environ, {name: value.upper()}):
                        self.assertEqual(function(), value)
                with mock.patch.dict(os.environ, {name: "sometimes"}):
                    with self.assertRaises(ValueError):
                        function()


class ListDensityGroupTests(_Directory):
    NAME = "PARSEC_KPOINT_LIST_DENSITY_GROUP"

    def whole_list(self, extra: str = "") -> str:
        fractions = _centred_mesh(3)
        return _bcc(_list(fractions, np.full(len(fractions), 1.0 / 27)), extra=_SYMMETRIZE + "\n" + extra)

    def test_a_whole_list_keeps_every_operation_under_auto(self) -> None:
        # (its error is small, and the exact average can reach another SCF solution from the start: exact, staged)
        translation = self.parse(self.whole_list())
        problem = translation.problem
        self.assertTrue(translation.routines.fortran)
        self.assertIsNot(translation.routines.requested, True)
        self.assertEqual(int(problem.space_group.order), 48)
        self.assertIsNone(problem.density_stage_group)
        self.assertEqual(self.notes(translation, self.NAME), [])
        before = self.parse(self.whole_list(), {self.NAME: "off"}).problem
        self.assertEqual(repr(before), repr(problem))
        np.testing.assert_array_equal(kpoint_sampling(before)[0], kpoint_sampling(problem)[0])
        self.assertEqual(int(self.parse(self.whole_list(), {self.NAME: "all"}).problem.space_group.order), 48)

    def test_exact_averages_over_the_operations_that_keep_the_operators(self) -> None:
        for extra in ("", _REQUESTED):
            with self.subTest(requested=bool(extra)):
                translation = self.parse(self.whole_list(extra), {self.NAME: "exact"})
                problem = translation.problem
                self.assertEqual(int(problem.space_group.order), 12)
                self.assertTrue(problem.scf.symmetrize_density)
                points, weights = kpoint_sampling(problem)
                self.assertEqual(len(points), 27)
                # the operations of the average map the solved points exactly onto themselves
                lattice = problem.periodic_cell.lattice_vectors
                self.assertEqual(int(exact_list_operations(problem.space_group, points, weights, lattice).order), 12)
                notes = self.notes(translation, self.NAME)
                self.assertEqual(len(notes), 1, notes)
                self.assertIn("averaged over the 12 operations", notes[0])

    def test_staged_keeps_every_operation_first(self) -> None:
        translation = self.parse(self.whole_list(), {self.NAME: "staged"})
        problem = translation.problem
        self.assertEqual(int(problem.space_group.order), 48)
        self.assertEqual(int(problem.density_stage_group.order), 12)
        self.assertIn("continues from that state", " ".join(self.notes(translation, self.NAME)))
        # the second SCF's system: the stage group's input and density symmetry
        from dataclasses import dataclass

        from parsec_python.SCF.staged_density import staged_density_system

        @dataclass(frozen=True)
        class _System:
            input: object
            grid: object
            density_symmetry: object

        grid = SimpleNamespace()
        marker = object()
        with mock.patch("parsec_python.Grid.space_group.periodic_grid_symmetry", return_value=marker) as built:
            staged = staged_density_system(_System(problem, grid, object()))
        built.assert_called_once_with(grid, problem.density_stage_group)
        self.assertIs(staged.density_symmetry, marker)
        self.assertIs(staged.input.space_group, problem.density_stage_group)
        self.assertIsNone(staged.input.density_stage_group)
        self.assertIsNone(staged_density_system(_System(self.parse(self.whole_list()).problem, grid, object())))

    def test_a_restart_with_another_group_takes_its_stage_group(self) -> None:
        # (a restart whose atoms have another symmetry takes the group, the k-points and the stage group of those
        # atoms: the stage group of the input's atoms would average the second SCF over operations the restarted atoms
        # do not have)
        from parsec_python.Input.restarted_symmetry import restarted_symmetry

        translation = self.parse(self.whole_list(), {self.NAME: "staged"})
        self.assertEqual(int(translation.problem.density_stage_group.order), 12)
        fresh = self.parse(self.whole_list(), {self.NAME: "exact"})
        with mock.patch("parsec_python.Input.parsec_input.read_symmetry_of_structure", return_value=fresh):
            restarted, _ = restarted_symmetry(translation, "restart.xyz")
        self.assertEqual(int(restarted.problem.space_group.order), 12)
        self.assertIsNone(restarted.problem.density_stage_group)

    def test_requested_routines_keep_parsec_15s_average_of_a_wedge(self) -> None:
        text = self.wedge_list().replace(_SYMMETRIZE, _SYMMETRIZE + "\n" + _REQUESTED)
        translation = self.parse(text)
        self.assertIs(translation.routines.requested, True)
        self.assertEqual(int(translation.problem.space_group.order), 48)
        self.assertIn(f"{self.NAME}=all", " ".join(self.notes(translation, self.NAME)))
        self.assertEqual(int(self.parse(text, {self.NAME: "all"}).problem.space_group.order), 12)

    def wedge_list(self) -> str:
        # PARSEC 1.5's wedge of the 4x4x4 mesh (every operation, folded representatives), written out with its weights
        probe = self.parse(_bcc(_mesh((4, 4, 4), (0.0, 0.0, 0.0)), extra=_REQUESTED),
                           {"PARSEC_FORTRAN_MESH_WEDGE": "off"}).problem
        self.assertEqual(int(probe.space_group.order), 48)
        points, weights = kpoint_sampling(probe)
        lattice = probe.periodic_cell.lattice_vectors
        fractions = points @ np.asarray(lattice).T / (2.0 * np.pi)
        return _bcc(_list(fractions, weights), extra=_SYMMETRIZE)

    def test_a_wedge_runs_the_stars_of_its_points(self) -> None:
        text = self.wedge_list()
        translation = self.parse(text)
        problem = translation.problem
        self.assertEqual(int(problem.space_group.order), 12)
        self.assertFalse(problem.kpoint_tie_images)
        points, weights = kpoint_sampling(problem)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=13)
        # with the orbits of the 12 operations: the whole 4x4x4 mesh at its shortest images with shared ties
        lattice = problem.periodic_cell.lattice_vectors
        reciprocal = reciprocal_lattice(np.asarray(lattice, dtype=np.float64))
        expanded, shares = _expanded(points, weights, lattice, problem.space_group.reciprocal_rotations)
        whole = np.array([(a, b, c) for a in range(4) for b in range(4) for c in range(4)]) / 4.0
        self.assertTrue(_same_weighted_set(expanded, shares, *_whole_mesh_of_shared_ties(whole, lattice)))
        notes = self.notes(translation, self.NAME)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("the stars of its", notes[0])
        for value in ("exact", "staged"):
            with self.subTest(value=value):
                same = self.parse(text, {self.NAME: value}).problem
                self.assertEqual(int(same.space_group.order), 12)
                self.assertIsNone(same.density_stage_group)
                np.testing.assert_array_equal(kpoint_sampling(same)[0], points)
        kept = self.parse(text, {self.NAME: "off"})
        self.assertEqual(int(kept.problem.space_group.order), 48)
        self.assertEqual(len(kpoint_sampling(kept.problem)[0]), 8)

    def test_unfolded_weights_follow_the_stars(self) -> None:
        # one point with a weight that is not its star's: the average shares it equally among the star
        problem = self.parse(self.wedge_list(), {self.NAME: "off"}).problem
        lattice = problem.periodic_cell.lattice_vectors
        group = problem.space_group
        reciprocal = reciprocal_lattice(np.asarray(lattice, dtype=np.float64))
        point = np.array([[0.25, 0.0, 0.0]]) @ reciprocal
        found = unfolded_list(point, [1.0], lattice, group, group)
        self.assertIsNotNone(found)
        points, weights, classes = found
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(float(weights[0]), 1.0, places=14)
        self.assertGreater(classes, 1)


class SlabWedgeTests(_Directory):
    NAME = "PARSEC_FORTRAN_SLAB_WEDGE"

    def test_the_slab_mesh_runs_at_its_shortest_images(self) -> None:
        translation = self.parse(_GRAPHENE.format(extra=""))
        problem = translation.problem
        self.assertTrue(problem.kpoint_shortest_representatives)
        self.assertTrue(problem.kpoint_tie_images)
        points, weights = kpoint_sampling(problem)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=13)
        lattice = problem.periodic_cell.lattice_vectors
        reciprocal = reciprocal_lattice(np.asarray(lattice, dtype=np.float64))
        expanded, shares = _expanded(points, weights, lattice, problem.space_group.reciprocal_rotations)
        whole = np.array([(a / 6.0, b / 6.0, 0.0) for a in range(6) for b in range(6)])
        self.assertTrue(_same_weighted_set(expanded, shares, *_whole_mesh_of_shared_ties(whole, lattice)))
        # PARSEC 1.5's folded representatives do not reach it
        before_problem = self.parse(_GRAPHENE.format(extra=""), {self.NAME: "off"}).problem
        expanded, shares = _expanded(*kpoint_sampling(before_problem), lattice, problem.space_group.reciprocal_rotations)
        self.assertFalse(_same_weighted_set(expanded, shares, *_whole_mesh_of_shared_ties(whole, lattice)))
        notes = self.notes(translation, self.NAME)
        self.assertEqual(len(notes), 1, notes)
        before = self.parse(_GRAPHENE.format(extra=""), {self.NAME: "off"}).problem
        self.assertFalse(before.kpoint_shortest_representatives)
        self.assertFalse(before.kpoint_tie_images)
        self.assertEqual(int(before.space_group.order), int(problem.space_group.order))

    def test_requested_routines_keep_the_folded_points(self) -> None:
        translation = self.parse(_GRAPHENE.format(extra=_REQUESTED))
        self.assertFalse(translation.problem.kpoint_shortest_representatives)
        notes = self.notes(translation, self.NAME)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn(f"{self.NAME}=all", notes[0])
        moved = self.parse(_GRAPHENE.format(extra=_REQUESTED), {self.NAME: "all"}).problem
        self.assertTrue(moved.kpoint_shortest_representatives)


class GeneralizedWedgeTests(_Directory):
    NAME = "PARSEC_FORTRAN_GENERALIZED_WEDGE"
    SAMPLING = "Kpoint_Method: generalized\nKpoint_Min_Distance: 30 bohr"

    def test_the_wedge_keeps_the_operations_that_keep_the_operators(self) -> None:
        translation = self.parse(_hcp(self.SAMPLING))
        problem = translation.problem
        self.assertTrue(translation.routines.fortran)
        self.assertIsNot(translation.routines.requested, True)
        self.assertEqual(int(problem.space_group.order), 8)
        self.assertTrue(problem.kpoint_tie_images)
        self.assertAlmostEqual(float(np.sum(kpoint_sampling(problem)[1])), 1.0, places=13)
        self.assertEqual(len(self.notes(translation, self.NAME)), 1)
        before = self.parse(_hcp(self.SAMPLING), {self.NAME: "off"}).problem
        self.assertEqual(int(before.space_group.order), 24)
        self.assertFalse(before.kpoint_tie_images)
        requested = self.parse(_hcp(self.SAMPLING, extra=_REQUESTED))
        self.assertEqual(int(requested.problem.space_group.order), 24)
        self.assertIn(f"{self.NAME}=all", " ".join(self.notes(requested, self.NAME)))


class MagneticWedgeTests(_Directory):
    NAME = "PARSEC_FORTRAN_MAGNETIC_WEDGE"

    def test_the_magnetic_group_of_the_moments(self) -> None:
        # moments along x: the eight elements of mmm, four with time reversal; along (1, 1, 1): four; collinear
        # spin along z: the sixteen of 4/mmm, eight with time reversal
        for kind, moment, elements in (("nc", (1, 0, 0), 8), ("nc", (1, 1, 1), 4), ("ss", None, 16)):
            with self.subTest(kind=kind, moment=moment):
                text = _pair(kind, moment or (0, 0, 1))
                translation = self.parse(text)
                problem = translation.problem
                self.assertTrue(translation.routines.fortran)
                group = problem.space_group
                self.assertIsInstance(group, MagneticSpaceGroup)
                self.assertEqual(int(group.element_count), elements)
                self.assertFalse(group.time_reversal)
                self.assertTrue(problem.kpoint_shortest_representatives)
                self.assertTrue(problem.kpoint_tie_images)
                self.assertAlmostEqual(float(np.sum(kpoint_sampling(problem)[1])), 1.0, places=13)
                if kind == "ss":
                    self.assertEqual(tuple(group.axis), (0.0, 0.0, 1.0))
                before = self.parse(text, {self.NAME: "off"}).problem
                self.assertNotIsInstance(before.space_group, MagneticSpaceGroup)
                self.assertEqual(int(before.space_group.order), 16)

    def test_requested_routines_keep_the_group_of_the_atoms(self) -> None:
        text = _pair("nc", extra=_REQUESTED + "\n")
        translation = self.parse(text)
        self.assertNotIsInstance(translation.problem.space_group, MagneticSpaceGroup)
        self.assertIn(f"{self.NAME}=all", " ".join(self.notes(translation, self.NAME)))
        self.assertIsInstance(self.parse(text, {self.NAME: "all"}).problem.space_group, MagneticSpaceGroup)


class LaplacianDirectionsTests(unittest.TestCase):
    NAME = "PARSEC_LAPLACIAN_DIRECTIONS"
    BCC = np.array([[-2.71, 2.71, 2.71], [2.71, -2.71, 2.71], [2.71, 2.71, -2.71]])

    @classmethod
    def strained(cls, strain: float) -> tuple[np.ndarray, np.ndarray]:
        lattice = cls.BCC.copy()
        lattice[:, 2] *= 1.0 + strain
        lengths = np.linalg.norm(lattice, axis=1)
        return lattice, lengths / np.rint(lengths / 0.3)

    def test_values(self) -> None:
        from parsec_python.Laplacian.nonorthogonal import laplacian_directions_setting

        with mock.patch.dict(os.environ, {self.NAME: "auto"}):
            self.assertIsNone(laplacian_directions_setting())
        with mock.patch.dict(os.environ, {self.NAME: "1 1 1; 1,1,0 ; 1 0 1"}):
            self.assertEqual(laplacian_directions_setting(), ((1, 1, 1), (1, 1, 0), (1, 0, 1)))
        for wrong in ("1 0 0", "2 1 0", "1 1", "1 1 0; -1 -1 0", "1 1 1; 1 1 0; 1 0 1; 0 1 1", "sometimes"):
            with self.subTest(value=wrong), mock.patch.dict(os.environ, {self.NAME: wrong}):
                with self.assertRaises(ValueError):
                    laplacian_directions_setting()

    def test_the_weights_follow_a_strain_linearly(self) -> None:
        from parsec_python.Laplacian.lattice_metric import second_derivative_plan
        from parsec_python.Laplacian.nonorthogonal import pbc_grid_coefficients

        def aux(strain, environment):
            lattice, spacings = self.strained(strain)
            with mock.patch.dict(os.environ, environment):
                terms = pbc_grid_coefficients(lattice, spacings).stencil_terms(spacings)[3:]
                plan = second_derivative_plan(lattice / np.rint(np.linalg.norm(lattice, axis=1) / 0.3)[:, None])
            return {tuple(int(v) for v in o): b for o, b, _ in terms}, dict(zip(plan.directions, plan.weights))

        os.environ.pop(self.NAME, None)
        # PARSEC 1.5's choice: (1, 1, 0) when the cell shortens along z, (0, 1, 1) and (1, 0, 1) when it stretches
        shorter, longer = aux(-0.005, {})[0], aux(0.005, {})[0]
        self.assertIn((1, 1, 0), shorter)
        self.assertNotIn((1, 1, 0), longer)
        given = {self.NAME: "-1 -1 -1; 1 1 0; 1 0 1"}
        for index in (0, 1):
            minus, zero, plus = (aux(strain, given)[index] for strain in (-0.005, 0.0, 0.005))
            self.assertEqual(set(minus), set(plus))
            # a weight proportional to the strain on either side (to second order)
            self.assertAlmostEqual(minus[(1, 1, 0)] + plus[(1, 1, 0)], 0.0, delta=2.0e-2 * abs(minus[(1, 1, 0)]))
            self.assertNotIn((1, 1, 0), zero)
        # on the shortened side the given directions are PARSEC 1.5's
        self.assertAlmostEqual(aux(-0.005, given)[0][(1, 1, 0)], shorter[(1, 1, 0)], places=12)

    def test_directions_that_do_not_remove_the_mixed_derivatives_stop(self) -> None:
        from parsec_python.Laplacian.nonorthogonal import pbc_grid_coefficients

        lattice, spacings = self.strained(0.005)
        with mock.patch.dict(os.environ, {self.NAME: "1 1 0"}):
            with self.assertRaises(ValueError):
                pbc_grid_coefficients(lattice, spacings)

    def test_face_diagonals_of_the_bcc_grid_are_refused(self) -> None:
        # the face diagonals of the primitive bcc grid are the cubic axes: the axes of the grid keep no weight, and the
        # two cubic sublattices of the grid decouple (the staggered mode has no kinetic energy)
        from parsec_python.Laplacian.lattice_metric import second_derivative_plan
        from parsec_python.Laplacian.nonorthogonal import pbc_grid_coefficients

        for strain in (0.0, 0.005):
            lattice, spacings = self.strained(strain)
            with self.subTest(strain=strain), mock.patch.dict(os.environ, {self.NAME: "1,1,0/1,0,1/0,1,1"}):
                with self.assertRaisesRegex(ValueError, "lattice of grid points|not positive"):
                    pbc_grid_coefficients(lattice, spacings)
                with self.assertRaisesRegex(ValueError, "lattice of grid points|not positive"):
                    second_derivative_plan(lattice / np.rint(np.linalg.norm(lattice, axis=1) / 0.3)[:, None])


if __name__ == "__main__":
    unittest.main()
