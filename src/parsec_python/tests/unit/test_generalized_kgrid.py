"""Generalized regular k-point grids (``Grid.generalized_kgrid``, ``Kpoint_Method: generalized``).

* the pruned enumeration of symmetric superlattices against a brute force over every Hermite normal form;
* the orbits of a Monkhorst-Pack grid against the port of ``irrbz``;
* the search: the Chadi-Cohen two-point set of the fcc lattice, never more irreducible points than a symmetric
  Monkhorst-Pack grid of the same distance, the Gamma choice, slabs;
* the parser: the wedge, its density average, the whole grid of forces, the refusals.
"""

from __future__ import annotations

import itertools
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from parsec_python.Grid.generalized_kgrid import (
    point_group,
    reduce_grid,
    search_generalized_grid,
    shortest_vector_length,
    symmetric_superlattices,
)
from parsec_python.Grid.kpoints import irreducible_monkhorst_pack
from parsec_python.Grid.space_group import find_space_group
from parsec_python.models import Atom

SQ3 = math.sqrt(3.0)
_SI_POTRE = Path(__file__).resolve().parents[4] / "examples" / "3d_Si" / "Si_POTRE.DAT"


def _cells():
    """(name, lattice rows, atoms, periodic): cells of the seven crystal families and a slab."""

    a = 10.26
    fcc = np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    hexa = np.array([[6.06, 0, 0], [-3.03, 6.06 * SQ3 / 2, 0], [0, 0, 9.83]])
    bcc = np.array([[-3.99, 3.99, 3.99], [3.99, -3.99, 3.99], [3.99, 3.99, -3.99]])
    tetra = np.diag([6.0, 6.0, 9.0])
    ortho = np.diag([5.0, 6.0, 7.0])
    mono = np.array([[6.0, 0, 0], [0, 7.0, 0], [1.5, 0, 8.0]])
    tri = np.array([[6.0, 0, 0], [1.1, 7.0, 0], [1.5, 0.7, 8.0]])
    graphene = np.array([[4.65, 0, 0], [-2.325, 4.65 * SQ3 / 2, 0], [0, 0, 16.0]])
    return [
        ("fcc Si", fcc, [Atom("Si", (0, 0, 0)), Atom("Si", (a / 4, a / 4, a / 4))], 3),
        ("hcp Mg", hexa, [Atom("Mg", tuple(np.array([1 / 3, 2 / 3, 0.25]) @ hexa)),
                          Atom("Mg", tuple(np.array([2 / 3, 1 / 3, 0.75]) @ hexa))], 3),
        ("bcc Na", bcc, [Atom("Na", (0, 0, 0))], 3),
        ("tetragonal", tetra, [Atom("X", (0, 0, 0))], 3),
        ("orthorhombic", ortho, [Atom("X", (0, 0, 0))], 3),
        ("monoclinic", mono, [Atom("X", (0, 0, 0))], 3),
        ("triclinic", tri, [Atom("X", (0, 0, 0))], 3),
        ("graphene", graphene, [Atom("C", tuple(np.array([1 / 3, 2 / 3, 0.0]) @ graphene)),
                                Atom("C", tuple(np.array([2 / 3, 1 / 3, 0.0]) @ graphene))], 2),
    ]


def _brute_force(lattice, group, n, distance, periodic):
    """Every Hermite normal form of index n that the group keeps and that has no vector shorter than distance."""

    found = set()
    for a in range(1, n + 1):
        if n % a:
            continue
        for c in range(1, n // a + 1):
            if (n // a) % c:
                continue
            f = n // (a * c)
            if periodic == 2 and f != 1:
                continue
            for b, d, e in itertools.product(range(c), range(f), range(f)):
                h = np.array([[a, 0, 0], [b, c, 0], [d, e, f]], dtype=np.int64)
                inverse = np.linalg.inv(h.astype(float))
                if any(np.max(np.abs(inverse @ m @ h - np.rint(inverse @ m @ h))) > 1e-9 for m in group):
                    continue
                columns = lattice[:periodic].T @ h[:periodic, :periodic]
                if shortest_vector_length(columns) < distance * (1 - 1e-8):
                    continue
                found.add(tuple(h.reshape(-1)))
    return found


def _monkhorst_pack_counts(lattice, group, dims, shift):
    """The irreducible count of the Monkhorst-Pack grid (shift t: 0 or 1 per axis, half a step), or None where the
    shifted grid is not symmetric."""

    reduced = reduce_grid(np.diag(dims).astype(np.int64), shift, [m.T for m in group])
    return None if reduced is None else len(reduced[1])


class SuperlatticeEnumerationTests(unittest.TestCase):
    def test_pruned_enumeration_is_the_brute_force(self) -> None:
        for name, lattice, atoms, periodic in _cells():
            group = point_group(find_space_group(lattice, atoms).rotation_matrices, periodic)
            for n in range(1, 17):
                for distance in (4.0, 9.0, 13.0):
                    with self.subTest(cell=name, n=n, distance=distance):
                        fast = {
                            tuple(h.reshape(-1))
                            for h in symmetric_superlattices(lattice, group, n, distance, periodic=periodic)
                        }
                        self.assertEqual(fast, _brute_force(lattice, group, n, distance, periodic))

    def test_shortest_vector_of_skewed_bases(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(20):
            basis = rng.normal(size=(3, 3))
            unimodular = np.array([[1, 7, -3], [0, 1, 5], [0, 0, 1]], dtype=float) @ np.array(
                [[1, 0, 0], [4, 1, 0], [-6, 2, 1]], dtype=float
            )
            skewed = basis @ unimodular
            box = np.array(list(itertools.product(range(-6, 7), repeat=3)), dtype=float)
            box = box[np.any(box != 0, axis=1)]
            exact = float(np.min(np.linalg.norm(box @ basis.T, axis=1)))
            self.assertAlmostEqual(shortest_vector_length(skewed), exact, places=10)


class OrbitTests(unittest.TestCase):
    def test_gamma_centred_meshes_have_the_stars_of_irrbz(self) -> None:
        for name, lattice, atoms, periodic in _cells():
            if periodic != 3:
                continue
            space_group = find_space_group(lattice, atoms)
            group = point_group(space_group.rotation_matrices)
            for dims in ((2, 2, 2), (3, 3, 3), (4, 4, 4), (4, 4, 3), (5, 3, 2)):
                reduced = reduce_grid(np.diag(dims).astype(np.int64), (0, 0, 0), [m.T for m in group])
                if reduced is None:
                    continue
                with self.subTest(cell=name, dims=dims):
                    sampling = irreducible_monkhorst_pack(
                        lattice, dims, (0.0, 0.0, 0.0), space_group.reciprocal_rotations
                    )
                    self.assertEqual(sorted(reduced[2].tolist()), sorted(sampling.counts.tolist()))

    def test_orbits_are_closed_and_weights_sum_to_one(self) -> None:
        name, lattice, atoms, _ = _cells()[1]
        group = point_group(find_space_group(lattice, atoms).rotation_matrices)
        grid = search_generalized_grid(lattice, group, 30.0)
        self.assertAlmostEqual(float(np.sum(grid.weights)), 1.0, places=14)
        modulus = 2 * grid.points
        labels = np.rint(grid.fractional * modulus).astype(np.int64)
        index = {tuple(row): i for i, row in enumerate(labels)}
        for matrix in group:
            for sign in (1, -1):
                images = np.mod(sign * labels @ matrix, modulus)
                targets = np.array([index[tuple(row)] for row in images])
                np.testing.assert_array_equal(grid.orbit[targets], grid.orbit)

    def test_a_shift_that_breaks_the_group_is_detected(self) -> None:
        name, lattice, atoms, _ = _cells()[0]
        group = point_group(find_space_group(lattice, atoms).rotation_matrices)
        # the shifted Monkhorst-Pack mesh of the fcc lattice is not symmetric under its cubic group
        self.assertIsNone(_monkhorst_pack_counts(lattice, group, (4, 4, 4), (1, 1, 1)))
        self.assertEqual(_monkhorst_pack_counts(lattice, group, (4, 4, 4), (0, 0, 0)), 8)


class SearchTests(unittest.TestCase):
    def test_chadi_cohen_two_points(self) -> None:
        name, lattice, atoms, _ = _cells()[0]
        grid = search_generalized_grid(lattice, find_space_group(lattice, atoms).rotation_matrices, 14.0)
        self.assertEqual((grid.points, grid.irreducible), (32, 2))
        self.assertAlmostEqual(grid.min_distance, 2 * 10.26, places=9)
        self.assertTrue(any(grid.shift))

    def test_never_more_points_than_a_symmetric_monkhorst_pack_grid(self) -> None:
        for name, lattice, atoms, periodic in _cells()[:3]:
            group = point_group(find_space_group(lattice, atoms).rotation_matrices)
            for distance in (15.0, 22.0, 29.0):
                grid = search_generalized_grid(lattice, group, distance)
                best = None
                for dims in itertools.product(range(1, 9), repeat=3):
                    h = np.diag(dims).astype(np.int64)
                    if shortest_vector_length(lattice.T @ h) < distance * (1 - 1e-8):
                        continue
                    for shift in itertools.product((0, 1), repeat=3):
                        count = _monkhorst_pack_counts(lattice, group, dims, shift)
                        if count is not None and (best is None or count < best):
                            best = count
                with self.subTest(cell=name, distance=distance):
                    self.assertGreaterEqual(grid.min_distance, distance * (1 - 1e-8))
                    self.assertLessEqual(grid.irreducible, best)

    def test_gamma_choice(self) -> None:
        name, lattice, atoms, _ = _cells()[0]
        rotations = find_space_group(lattice, atoms).rotation_matrices
        self.assertEqual(search_generalized_grid(lattice, rotations, 29.0, include_gamma="true").shift, (0, 0, 0))
        self.assertNotEqual(search_generalized_grid(lattice, rotations, 29.0, include_gamma="false").shift, (0, 0, 0))
        with self.assertRaises(ValueError):
            search_generalized_grid(lattice, rotations, 29.0, include_gamma="maybe")
        with self.assertRaises(ValueError):
            search_generalized_grid(lattice, rotations, -1.0)

    def test_effective_distance_and_the_ties_it_breaks(self) -> None:
        from parsec_python.Grid.generalized_kgrid import effective_distance
        from parsec_python.Grid.kpoints import stencil_preserving_operations

        name, lattice, atoms, _ = _cells()[0]
        space_group = find_space_group(lattice, atoms)
        cubic = point_group(space_group.rotation_matrices)
        nearest = 6 * 10.26 / 2 ** 0.5
        # the shifted 6x6x6 mesh cancels its first orbit (12 vectors of length 6 a / sqrt 2), the Gamma-centred one
        # does not; a lattice of the same shells that keeps only a subgroup does not either
        self.assertAlmostEqual(effective_distance(lattice, np.diag([6, 6, 6]), (0, 0, 0), cubic), nearest, places=6)
        self.assertAlmostEqual(effective_distance(lattice, np.diag([6, 6, 6]), (1, 1, 1), cubic), 6 * 10.26, places=6)
        rotated = np.array([[2, 0, 0], [2, 6, 0], [8, 12, 18]])
        self.assertAlmostEqual(effective_distance(lattice, rotated, (0, 1, 1), cubic), nearest, places=6)
        # the 12 operations of the default routines' grid of the primitive cell: the tie of those two grids goes to
        # the aligned one
        subgroup = stencil_preserving_operations(space_group, lattice, (16, 16, 16))
        self.assertEqual(subgroup.order, 12)
        grid = search_generalized_grid(
            lattice, subgroup.rotation_matrices, 43.0, physical_rotations=space_group.rotation_matrices
        )
        np.testing.assert_array_equal(grid.superlattice, np.diag([6, 6, 6]))
        self.assertEqual(grid.shift, (1, 1, 1))

    def test_trivial_groups_search_quickly(self) -> None:
        # the identity keeps every lattice to the short-vector test (marked by congruences, not tested one by one)
        import time

        name, lattice, atoms, _ = _cells()[0]
        started = time.perf_counter()
        grid = search_generalized_grid(lattice, np.eye(3, dtype=np.int64)[None], 45.0)
        self.assertLess(time.perf_counter() - started, 20.0)
        self.assertEqual((grid.points, grid.irreducible), (265, 133))
        self.assertGreaterEqual(grid.min_distance, 45.0)

    def test_whole_grid_objectives_take_the_fewest_points(self) -> None:
        name, lattice, atoms, _ = _cells()[1]
        group = point_group(find_space_group(lattice, atoms).rotation_matrices)
        fewest = None
        for n in range(1, 200):
            if any(True for _ in symmetric_superlattices(lattice, group, n, 30.0)):
                fewest = n
                break
        points = search_generalized_grid(lattice, group, 30.0, objective="points")
        pairs = search_generalized_grid(lattice, group, 30.0, objective="pairs")
        wedge = search_generalized_grid(lattice, group, 30.0)
        self.assertEqual(points.points, fewest)
        self.assertLessEqual(pairs.points, wedge.points)
        self.assertLessEqual(wedge.irreducible, points.irreducible)
        with self.assertRaises(ValueError):
            search_generalized_grid(lattice, group, 30.0, objective="fewest")

    def test_solved_points_count_the_shared_ties(self) -> None:
        import itertools

        from parsec_python.Grid.generalized_kgrid import solved_points
        from parsec_python.Grid.kpoints import negation_closed_shortest, tie_shared_points, time_reversal_reduced

        name, lattice, atoms, _ = _cells()[0]
        reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
        # the run's path: the whole grid at its shortest images, every tie shared, then its time-reversal pairs
        fractions = np.array(list(itertools.product(range(4), repeat=3)), dtype=float) / 4.0
        points, weights = tie_shared_points(negation_closed_shortest(fractions, reciprocal) @ reciprocal,
                                            np.full(64, 1.0 / 64.0), lattice)
        self.assertEqual(solved_points(np.diag([4, 4, 4]), (0, 0, 0), lattice, pairs=False, shared_ties=True),
                         len(points))
        self.assertEqual(solved_points(np.diag([4, 4, 4]), (0, 0, 0), lattice, pairs=True, shared_ties=True),
                         len(time_reversal_reduced(points, weights, lattice)[0]))
        # two shifts of 32 pairs each: 42 solves where the grid meets the zone boundary, 32 where it does not
        self.assertEqual(solved_points(np.diag([4, 4, 4]), (0, 1, 1), lattice, pairs=True, shared_ties=True), 42)
        self.assertEqual(solved_points(np.diag([4, 4, 4]), (1, 0, 0), lattice, pairs=True, shared_ties=True), 32)
        self.assertEqual(solved_points(np.diag([4, 4, 4]), (0, 1, 1), lattice, pairs=True, shared_ties=False), 32)

    def test_hermite_normal_form_and_grid_operations(self) -> None:
        from parsec_python.Grid.generalized_kgrid import hermite_normal_form, make_grid, preserves_grid

        rng = np.random.default_rng(7)
        for _ in range(30):
            h = np.array([[rng.integers(1, 5), 0, 0], [0, rng.integers(1, 5), 0], [0, 0, rng.integers(1, 5)]])
            h[1, 0] = rng.integers(0, h[1, 1])
            h[2, 0] = rng.integers(0, h[2, 2])
            h[2, 1] = rng.integers(0, h[2, 2])
            unimodular = np.array([[1, rng.integers(-3, 4), 0], [0, 1, 0], [0, 0, 1]]) @ np.array(
                [[1, 0, 0], [rng.integers(-3, 4), 1, 0], [rng.integers(-3, 4), rng.integers(-3, 4), 1]]
            )
            np.testing.assert_array_equal(hermite_normal_form(h @ unimodular), h)
        name, lattice, atoms, _ = _cells()[0]
        group = point_group(find_space_group(lattice, atoms).rotation_matrices)
        # the shifted 4x4x4 mesh of the fcc lattice keeps 12 of the 48 operations
        kept = [m for m in group if preserves_grid(m, np.diag([4, 4, 4]), (1, 1, 1))]
        self.assertEqual(len(kept), 12)
        grid = make_grid(lattice, np.diag([4, 4, 4]), (1, 1, 1), group)
        self.assertEqual((grid.points, grid.operations, grid.irreducible), (64, 12, 10))

    def test_slab_grid_stays_in_the_plane(self) -> None:
        name, lattice, atoms, periodic = _cells()[-1]
        grid = search_generalized_grid(lattice, find_space_group(lattice, atoms).rotation_matrices, 25.0, periodic=2)
        self.assertEqual(int(grid.superlattice[2, 2]), 1)
        self.assertTrue(np.all(grid.fractional[:, 2] == 0.0))
        self.assertGreaterEqual(grid.min_distance, 25.0 * (1 - 1e-8))
        self.assertEqual(tuple(grid.shift[2:]), (0,))


_SI_INPUT = """\
Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
  0.0 5.13 5.13
  5.13 0.0 5.13
  5.13 5.13 0.0
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.6
Expansion_Order: 8
Correlation_Type: ca
States_Num: 8
Fermi_Temp: 300 K
{kpoints}
{extra}
Atom_Types_Num: 1
Atom_Type: Si
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.0
  2.565 2.565 2.565
end Atom_Coord
"""


@unittest.skipUnless(_SI_POTRE.exists(), "examples/3d_Si/Si_POTRE.DAT is missing")
class ParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.directory = Path(self._tmpdir.name)
        shutil.copy(_SI_POTRE, self.directory / "Si_POTRE.DAT")

    def _parse(self, kpoints: str, extra: str = ""):
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.directory / "parsec.in"
        path.write_text(_SI_INPUT.format(kpoints=kpoints, extra=extra), encoding="utf-8")
        return parse_parsec_input(path)

    def test_single_point_takes_the_wedge_on_both_routines(self) -> None:
        from parsec_python.Grid.kpoints import kpoint_sampling

        request = "Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr"
        for routines in (".false.", ".true."):
            with self.subTest(routines=routines):
                translation = self._parse(request, f"Use_Fortran_Routines: {routines}")
                problem = translation.problem
                k_points, weights = kpoint_sampling(problem)
                self.assertTrue(problem.scf.symmetrize_density)
                self.assertIsNotNone(problem.space_group)
                self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)
                self.assertTrue(any("Kpoint_Method generalized" in note for note in translation.warnings))
                self.assertLess(len(problem.kpoints), 64)

    def test_forces_take_the_whole_grid_under_off(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"PARSEC_GENERALIZED_FORCE_WEDGE": "off"}):
            translation = self._parse(
                "Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr",
                "Use_Fortran_Routines: .false.\nSkip_Force: .false.",
            )
        problem = translation.problem
        self.assertIsNone(problem.space_group)
        self.assertFalse(problem.kpoint_wedge_list)
        weights = np.asarray(problem.kpoint_weights)
        np.testing.assert_allclose(weights, weights[0])
        self.assertEqual(len(weights) * 1, len(problem.kpoints))

    def test_forces_take_the_wedge_on_both_routines(self) -> None:
        from parsec_python.Forces.periodic import reduced_kpoint_operations
        from parsec_python.Grid.kpoints import kpoint_sampling

        request = "Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr"
        for routines in (".false.", ".true."):
            with self.subTest(routines=routines):
                # (the perfect crystal: its forces vanish by symmetry, the route is that of every structure)
                translation = self._parse(request, f"Use_Fortran_Routines: {routines}\nSkip_Force: .false.")
                problem = translation.problem
                self.assertTrue(problem.kpoint_wedge_list)
                self.assertTrue(problem.scf.symmetrize_density)
                self.assertIsNotNone(problem.space_group)
                k_points, weights = kpoint_sampling(problem)
                self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)
                self.assertLess(len(problem.kpoints), 64)
                note = next(text for text in translation.warnings if "Kpoint_Method generalized" in text)
                self.assertIn("forces of the points are completed and averaged", note)
                # the forces of the points are completed over the group even where their weights are equal
                system = type("System", (), {"input": problem, "atoms": problem.atoms})()
                equal = type("Result", (), {"k_points": k_points, "k_weights": np.full(len(k_points), 1.0 / len(k_points))})()
                self.assertIsNotNone(reduced_kpoint_operations(system, equal))

    def test_forces_keep_the_grid_of_before(self) -> None:
        import os
        import re
        from unittest import mock

        from parsec_python.Input.parsec_input import parse_parsec_input

        # the atom at (1/4, 1/4, 1/4) moved along (1, 1, 1): C3v and its forces
        path = self.directory / "moved.in"
        pins = {}
        for routines in (".false.", ".true."):
            text = _SI_INPUT.format(
                kpoints="Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr",
                extra=f"Use_Fortran_Routines: {routines}\nSkip_Force: .false.",
            ).replace("2.565 2.565 2.565", "2.605 2.605 2.605")
            path.write_text(text, encoding="utf-8")
            for value in ("auto", "off"):
                with mock.patch.dict(os.environ, {"PARSEC_GENERALIZED_FORCE_WEDGE": value}):
                    translation = parse_parsec_input(path)
                note = next(w for w in translation.warnings if "Kpoint_Method generalized" in w)
                pins[routines, value] = (
                    re.search(r"begin Kpoint_Superlattice / (.*?) / end Kpoint_Superlattice, "
                              r"begin Kpoint_Superlattice_Shift / (.*?) / end", note).groups(),
                    len(translation.problem.kpoints),
                    translation.problem.kpoint_wedge_list,
                )
            # the grid the forces took before, reduced by the group: the same grid, fewer points solved (on the
            # Fortran-derived routines the move gives a fractional translation no grid spacing takes: the average is
            # refused and the whole grid runs on both values)
            self.assertEqual(pins[routines, "auto"][0], pins[routines, "off"][0], routines)
            if routines == ".false.":
                self.assertTrue(pins[routines, "auto"][2])
                self.assertLess(pins[routines, "auto"][1], pins[routines, "off"][1])
            else:
                self.assertEqual(pins[routines, "auto"][1:], pins[routines, "off"][1:])

    def test_forces_with_move_flags(self) -> None:
        from parsec_python.Input.parsec_input import parse_parsec_input

        text = _SI_INPUT.format(
            kpoints="Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr", extra="Minimization: bfgs\nMovement_Num: 2\n{extra}"
        )
        found = {}
        for routines in (".false.", ".true."):
            for flag in ("", "Move_Flag: 1\n"):
                path = self.directory / "flags.in"
                path.write_text(
                    text.replace("{extra}", f"Use_Fortran_Routines: {routines}").replace(
                        "Local_Component: p\n", "Local_Component: p\n" + flag
                    ),
                    encoding="utf-8",
                )
                found[routines, bool(flag)] = parse_parsec_input(path)
        # the default routines: the operations that keep the fixed atom apart from the movable one (fewer)
        default = found[".false.", True].problem
        free = found[".false.", False].problem
        self.assertTrue(default.kpoint_wedge_list)
        self.assertTrue(free.kpoint_wedge_list)
        self.assertIsNotNone(default.space_group)
        self.assertLess(default.space_group.order, free.space_group.order)
        self.assertGreaterEqual(len(default.kpoints), len(free.kpoints))
        # the Fortran-derived routines: the group exchanges the two atoms, so the whole grid of equal weights
        self.assertTrue(found[".true.", False].problem.kpoint_wedge_list)
        fortran = found[".true.", True].problem
        self.assertFalse(fortran.kpoint_wedge_list)
        weights = np.asarray(fortran.kpoint_weights)
        np.testing.assert_allclose(weights, weights[0])

    def test_refusals(self) -> None:
        from parsec_python.Input.parsec_input import ParsecInputError

        with self.assertRaises(ParsecInputError):
            self._parse("Kpoint_Method: generalized")
        with self.assertRaises(ParsecInputError):
            self._parse("Kpoint_Method: generalized\nKpoint_Min_Distance: 20\nKpoint_Include_Gamma: maybe")
        with self.assertRaises(ParsecInputError):
            self._parse("Kpoint_Method: none\nKpoint_Min_Distance: 20")
        with self.assertRaises(ParsecInputError):
            self._parse("Kpoint_Method: generalized\nKpoint_Min_Distance: -2")

    def test_a_hybrid_runs_the_wedge_or_the_pairs_of_one_grid(self) -> None:
        import os
        import re
        from unittest import mock

        from parsec_python.Grid.generalized_kgrid import grid_labels
        from parsec_python.Grid.kpoints import kpoint_sampling
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.directory / "parsec.in"
        for routines in (".false.", ".true."):
            path.write_text(
                _SI_INPUT.format(
                    kpoints="Kpoint_Method: generalized\nKpoint_Min_Distance: 20",
                    extra=f"Use_Fortran_Routines: {routines}",
                ).replace("Correlation_Type: ca", "Correlation_Type: pbe0"),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"PARSEC_HYBRID_KPOINT_WEDGE": "off"}):
                pairs = parse_parsec_input(path)
            wedge = parse_parsec_input(path)
            problem = pairs.problem
            self.assertTrue(problem.scf.is_hybrid)
            self.assertFalse(problem.hybrid_kpoint_wedge)
            self.assertIsNone(problem.kpoint_superlattice)
            weights = np.asarray(problem.kpoint_weights)
            np.testing.assert_allclose(weights, weights[0])
            note = next(text for text in pairs.warnings if "Kpoint_Method generalized" in text)
            self.assertIn("a hybrid functional runs its time-reversal pairs", note)
            k_points, _weights = kpoint_sampling(problem)
            self.assertLess(len(k_points), len(problem.kpoints))
            # the default (PARSEC_HYBRID_KPOINT_WEDGE=on): the same grid, its wedge, the density averaged
            reduced = wedge.problem
            self.assertTrue(reduced.hybrid_kpoint_wedge, routines)
            self.assertTrue(reduced.scf.symmetrize_density)
            superlattice, bits = reduced.kpoint_superlattice
            pin = re.search(r"begin Kpoint_Superlattice / (.*?) / end", note).group(1)
            self.assertEqual(
                [list(column) for column in np.asarray(superlattice).T], [[int(v) for v in row.split()]
                                                                         for row in pin.split(" / ")]
            )
            self.assertLess(len(reduced.kpoints), len(k_points))
            self.assertAlmostEqual(float(np.sum(reduced.kpoint_weights)), 1.0, places=12)
            # every point of the wedge is a point of the grid
            labels = {tuple(row) for row in grid_labels(np.asarray(superlattice), bits)}
            n = len(labels)
            lattice = np.asarray(reduced.periodic_cell.lattice_vectors)
            for point in np.asarray(reduced.kpoints) @ lattice.T / (2.0 * np.pi):
                self.assertIn(tuple(int(v) for v in np.mod(np.rint(point * 2 * n), 2 * n)), labels)

    def test_ignore_symmetry_takes_the_time_reversal_pairs(self) -> None:
        translation = self._parse(
            "Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr", "Use_Fortran_Routines: .false.\nIgnore_Symmetry: .true."
        )
        problem = translation.problem
        self.assertIsNone(problem.space_group)
        self.assertAlmostEqual(float(np.sum(problem.kpoint_weights)), 1.0, places=12)
        grid_points = int(
            next(note for note in translation.warnings if "Kpoint_Method generalized" in note).split("grid of ")[1].split()[0]
        )
        weights = np.asarray(problem.kpoint_weights) * grid_points
        # each point with its partner -k (weight 2) or alone where -k is the same point (weight 1)
        self.assertTrue(np.all((np.abs(weights - 2.0) < 1e-9) | (np.abs(weights - 1.0) < 1e-9)))
        self.assertLess(len(problem.kpoints), grid_points)

    def test_a_printed_grid_is_taken_again(self) -> None:
        import re

        from parsec_python.Grid.kpoints import kpoint_sampling

        request = "Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr"
        searched = self._parse(request, "Use_Fortran_Routines: .true.")
        note = next(text for text in searched.warnings if "Kpoint_Method generalized" in text)
        found = re.search(
            r"begin Kpoint_Superlattice / (.*?) / end Kpoint_Superlattice, begin Kpoint_Superlattice_Shift / (.*?) / end",
            note,
        )
        block = (
            "Kpoint_Method: generalized\nbegin Kpoint_Superlattice\n"
            + "\n".join("  " + row for row in found.group(1).split(" / "))
            + "\nend Kpoint_Superlattice\nbegin Kpoint_Superlattice_Shift\n  "
            + found.group(2)
            + "\nend Kpoint_Superlattice_Shift"
        )
        pinned = self._parse(block, "Use_Fortran_Routines: .true.")
        for first, second in zip(kpoint_sampling(searched.problem), kpoint_sampling(pinned.problem)):
            np.testing.assert_allclose(first, second, atol=1e-12)
        # the same grid for the forces of a structure of lower symmetry, whose search would take another one
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.directory / "moved.in"
        path.write_text(
            _SI_INPUT.format(kpoints=block, extra="Use_Fortran_Routines: .true.\nSkip_Force: .false.").replace(
                "2.565 2.565 2.565", "2.635 2.565 2.565"
            ),
            encoding="utf-8",
        )
        moved = parse_parsec_input(path)
        self.assertEqual(len(moved.problem.kpoints), int(note.split("grid of ")[1].split()[0]))
        from parsec_python.Input.parsec_input import ParsecInputError

        with self.assertRaises(ParsecInputError):
            self._parse(block + "\nKpoint_Min_Distance: 20")
        with self.assertRaises(ParsecInputError):
            self._parse(block.replace("0.5", "0.25"))

    def test_a_refused_average_runs_the_time_reversal_pairs(self) -> None:
        # an atom moved off its site: a fractional translation of the space group that no grid spacing takes
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.directory / "parsec.in"
        path.write_text(
            _SI_INPUT.format(
                kpoints="Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr", extra="Use_Fortran_Routines: .true."
            ).replace("2.565 2.565 2.565", "2.635 2.565 2.565"),
            encoding="utf-8",
        )
        translation = parse_parsec_input(path)
        note = next(text for text in translation.warnings if "Kpoint_Method generalized" in text)
        self.assertIn("time-reversal pairs without the density average", note)
        # the grid chosen again for the fewest pairs (the wedge's grid of the fewest irreducible points has more)
        self.assertIn("on the grid of the fewest pairs", note)
        from parsec_python.Grid.generalized_kgrid import search_generalized_grid as search
        from parsec_python.Grid.space_group import find_space_group as group_of

        problem = translation.problem
        rotations = group_of(problem.periodic_cell.lattice_vectors, problem.atoms).rotation_matrices
        from parsec_python.Grid.generalized_kgrid import solved_points

        lattice = problem.periodic_cell.lattice_vectors
        fewest = search(lattice, rotations, 29.0, objective="pairs")
        wedge = search(lattice, rotations, 29.0, physical_rotations=rotations)
        self.assertEqual(
            len(problem.kpoints), solved_points(fewest.superlattice, fewest.shift, lattice, pairs=True, shared_ties=False)
        )
        self.assertLessEqual(
            len(problem.kpoints), solved_points(wedge.superlattice, wedge.shift, lattice, pairs=True, shared_ties=False)
        )
        self.assertFalse(translation.problem.scf.symmetrize_density)
        weights = np.asarray(translation.problem.kpoint_weights)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)

    def test_lda_u_occupations_complete_the_stars_of_reduced_lists(self) -> None:
        from parsec_python.SCF.kpoint_hubbard import reduced_kpoint_set

        wedge = self._parse("Kpoint_Method: generalized\nKpoint_Min_Distance: 29 bohr", "Use_Fortran_Routines: .true.")
        self.assertTrue(reduced_kpoint_set(wedge.problem, wedge.problem.space_group))
        mesh = "Kpoint_Method: mp\nbegin Monkhorst_Pack_Grid\n2 2 2\nend Monkhorst_Pack_Grid"
        reduced = self._parse(mesh, "Use_Fortran_Routines: .true.")
        self.assertTrue(reduced_kpoint_set(reduced.problem, reduced.problem.space_group))
        # the whole 2x2x2 mesh as an equally weighted list with the density averaged: closed under the group
        rows = "\n".join(f"  {a / 2} {b / 2} {c / 2}" for a in (0, 1) for b in (0, 1) for c in (0, 1))
        listed = self._parse(
            "Kpoint_Method: manual\nKpoint_Unit: reciprocal_lattice_vectors\nbegin Kpoint_List\n" + rows + "\nend Kpoint_List",
            "Use_Fortran_Routines: .true.\nSymmetrize_Charge_Density: .true.",
        )
        self.assertIsNotNone(listed.problem.space_group)
        self.assertFalse(reduced_kpoint_set(listed.problem, listed.problem.space_group))


_CONFINED_INPUT = """\
Periodic_System: .true.
Boundary_Conditions: {boundary}
begin Cell_Shape
{cell}end Cell_Shape
Boundary_Sphere_Radius: 8.0
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.6
Expansion_Order: 8
Correlation_Type: {functional}
States_Num: 8
Fermi_Temp: 1000 K
{kpoints}
{extra}
Atom_Types_Num: 1
Atom_Type: Si
Local_Component: p
begin Atom_Coord
{atoms}end Atom_Coord
"""

# (boundary, cell rows, atoms): a square and a hexagonal flat Si sheet, a Si chain
_CONFINED = {
    "square": ("slab", "7.2 0 0\n0 7.2 0\n", "0 0 0\n"),
    "hexagonal": ("slab", f"7.25 0 0\n-3.625 {7.25 * SQ3 / 2:.10f} 0\n",
                  f"0 {7.25 / SQ3:.10f} 0\n3.625 {7.25 / (2 * SQ3):.10f} 0\n"),
    "wire": ("wire", "4.4 0 0\n", "0 0 0\n"),
}


@unittest.skipUnless(_SI_POTRE.exists(), "examples/3d_Si/Si_POTRE.DAT is missing")
class ConfinedParserTests(unittest.TestCase):
    """Slabs and wires (PARSEC_GENERALIZED_CONFINED_WEDGE)."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.directory = Path(self._tmpdir.name)
        shutil.copy(_SI_POTRE, self.directory / "Si_POTRE.DAT")

    def _parse(self, system: str, kpoints: str, extra: str = "", functional: str = "pbe", **environment):
        import os
        from unittest import mock

        from parsec_python.Input.parsec_input import parse_parsec_input

        boundary, cell, atoms = _CONFINED[system]
        path = self.directory / "parsec.in"
        path.write_text(
            _CONFINED_INPUT.format(boundary=boundary, cell=cell, atoms=atoms, kpoints=kpoints, extra=extra,
                                   functional=functional),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, environment):
            return parse_parsec_input(path)

    def _whole(self, translation):
        return next(text for text in translation.warnings if "Kpoint_Method generalized" in text)

    def test_a_square_slab_takes_the_exact_wedge_of_its_group(self) -> None:
        from parsec_python.Grid.kpoints import kpoint_sampling

        request = "Kpoint_Method: generalized\nKpoint_Min_Distance: 30 bohr"
        auto = self._parse("square", request)
        off = self._parse("square", request, PARSEC_GENERALIZED_CONFINED_WEDGE="off")
        problem = auto.problem
        self.assertTrue(problem.scf.symmetrize_density)
        self.assertGreater(problem.space_group.order, 1)
        k_points, weights = kpoint_sampling(problem)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)
        self.assertIn("irreducible points under", self._whole(auto))
        self.assertTrue(np.all(np.abs(np.asarray(problem.kpoints)[:, 2]) < 1e-12))
        # off: every point of the grid of the fewest points, equal weights, no density average (as before)
        whole = np.asarray(off.problem.kpoint_weights)
        np.testing.assert_allclose(whole, whole[0])
        self.assertFalse(off.problem.scf.symmetrize_density)
        self.assertLess(len(problem.kpoints), len(off.problem.kpoints))
        # the grid of off, fewer points solved
        pin = self._whole(auto).split("the same grid again:")[1]
        self.assertEqual(pin, self._whole(off).split("the same grid again:")[1])
        # a pinned grid: the wedge stands for the points of off, each an exact image of its representative
        pinned = (
            "Kpoint_Method: generalized\nbegin Kpoint_Superlattice\n6 0 0\n0 6 0\n0 0 1\nend Kpoint_Superlattice\n"
            "begin Kpoint_Superlattice_Shift\n0.5 0.5 0\nend Kpoint_Superlattice_Shift"
        )
        wedge = self._parse("square", pinned).problem
        listed = self._parse("square", pinned, PARSEC_GENERALIZED_CONFINED_WEDGE="off").problem
        self.assertEqual(len(listed.kpoints), 36)
        lattice = np.asarray(wedge.periodic_cell.lattice_vectors)
        fractions = np.asarray(wedge.kpoints) @ lattice.T / (2.0 * np.pi)
        whole_fractions = np.asarray(listed.kpoints) @ lattice.T / (2.0 * np.pi)
        rotations = np.asarray(wedge.space_group.reciprocal_rotations, dtype=float)
        covered = 0.0
        for fraction, weight in zip(fractions, wedge.kpoint_weights):
            images = np.vstack([rotations @ fraction, -(rotations @ fraction)])
            hits = [np.min(np.max(np.abs(images - point), axis=1)) < 1e-9 for point in whole_fractions]
            covered += sum(hits) / 36.0
            self.assertAlmostEqual(sum(hits) / 36.0, float(weight), places=12)
        self.assertAlmostEqual(covered, 1.0, places=12)

    def test_a_hexagonal_slab_and_a_wire_take_exact_points(self) -> None:
        from parsec_python.Grid.generalized_kgrid import exact_representatives, reduce_grid

        for system, distance in (("hexagonal", 40), ("wire", 40)):
            request = f"Kpoint_Method: generalized\nKpoint_Min_Distance: {distance} bohr"
            translation = self._parse(system, request)
            problem = translation.problem
            note = self._whole(translation)
            self.assertIn("PARSEC_GENERALIZED_CONFINED_WEDGE", note)
            self.assertAlmostEqual(float(np.sum(problem.kpoint_weights)), 1.0, places=12)
            off = self._parse(system, request, PARSEC_GENERALIZED_CONFINED_WEDGE="off").problem
            self.assertLess(len(problem.kpoints), len(off.kpoints))
            if "time-reversal pairs" in note:
                # each point with its partner -k (weight 2/n) or alone where -k is the same class (1/n)
                points = int(note.split("the grid of ")[1].split()[0])
                weights = np.asarray(problem.kpoint_weights) * points
                self.assertTrue(np.all((np.abs(weights - 2.0) < 1e-9) | (np.abs(weights - 1.0) < 1e-9)))
        # a hexagonal grid through zone-boundary points that an operation maps onto images the whole grid does not
        # take: no exact wedge; the 6 x 6 grid has one
        boundary, cell, atoms = _CONFINED["hexagonal"]
        lattice = np.array([[7.25, 0, 0], [-3.625, 7.25 * SQ3 / 2, 0], [0, 0, 1.0]])
        swap = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]])
        rotations = np.array([np.eye(3, dtype=int), -np.eye(3, dtype=int), swap, -swap])
        for n, exact in ((5, False), (6, True), (7, False)):
            h = np.diag([n, n, 1])
            found = exact_representatives(h, (0, 0, 0), rotations, lattice)
            self.assertEqual(found is not None, exact, n)
            self.assertIsNotNone(exact_representatives(h, (0, 0, 0), rotations, lattice, exact=False))
            # every point of the whole grid is an exact image of its representative (the levels of the whole grid)
            self.assertIsNotNone(exact_representatives(h, (0, 0, 0), rotations, lattice, strict=False))
            pairs = exact_representatives(h, (0, 0, 0), np.eye(3, dtype=int)[None], lattice)
            self.assertIsNotNone(pairs)
            self.assertEqual(len(pairs[0]), len(reduce_grid(h, (0, 0, 0), np.eye(3, dtype=int)[None])[1]))

    def test_routes_outside_the_wedge_keep_the_whole_grid(self) -> None:
        request = "Kpoint_Method: generalized\nKpoint_Min_Distance: 30 bohr"
        reference = self._parse("square", request, PARSEC_GENERALIZED_CONFINED_WEDGE="off")
        for extra, functional in (("Skip_Force: .false.", "pbe"), ("", "scan"), ("Ignore_Symmetry: .true.", "pbe")):
            translation = self._parse("square", request, extra, functional=functional)
            weights = np.asarray(translation.problem.kpoint_weights)
            if extra.startswith("Ignore"):
                # no group: the time-reversal pairs, no density average
                self.assertIn("time-reversal pairs", self._whole(translation))
                self.assertFalse(translation.problem.scf.symmetrize_density)
            else:
                np.testing.assert_allclose(weights, weights[0])
                self.assertEqual(len(weights), len(reference.problem.kpoint_weights))
        with self.assertRaises(ValueError):
            self._parse("square", request, PARSEC_GENERALIZED_CONFINED_WEDGE="maybe")

    def test_exact_takes_the_pairs_where_an_image_is_another_shortest_one(self) -> None:
        # the 5 x 5 grid of a hexagonal sheet: edge points of the zone with two shortest images
        pinned = "Kpoint_Method: generalized\nbegin Kpoint_Superlattice\n5 0 0\n0 5 0\n0 0 1\nend Kpoint_Superlattice"
        auto = self._parse("hexagonal", pinned)
        exact = self._parse("hexagonal", pinned, PARSEC_GENERALIZED_CONFINED_WEDGE="exact")
        self.assertIsNotNone(auto.problem.space_group)
        self.assertGreater(auto.problem.space_group.order, 1)
        self.assertIn("time-reversal pairs", self._whole(exact))
        self.assertEqual(len(exact.problem.kpoints), 13)
        self.assertLess(len(auto.problem.kpoints), 13)


if __name__ == "__main__":
    unittest.main()
