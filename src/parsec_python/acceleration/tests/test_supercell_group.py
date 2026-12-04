"""The group of a supercell with its pure translations of order four (``PARSEC_PERIODIC_SUPERCELL_GROUP``).

A 2 x 2 x 2 cell of diamond has 32 pure translations, 8 of them half-cell ones; with the face centrings of order
four the full group grows from Td x 8 = 192 to Oh x 32 = 1536 operations (the glides close with them), and the
weighted sectors of a subgroup of 64 solve fewer rows times states.  The weighted spectrum must be that of the full
grid, the group of before must stay where nothing is gained (a cell without such translations), and ``off`` keeps
the group of before.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.Symmetry.axis_reflection import (
    PointGroupReduction,
    SignedPermutationReduction,
    _affine_matrix,
    detect_point_group_reduction,
)
from parsec_python.acceleration.Symmetry.orbital_groups import multiplication_table, orbital_group_plan
from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition
from parsec_python.acceleration.Symmetry.supercell_group import (
    affine_table,
    supercell_group_setting,
    supercell_group_wanted,
    supercell_operations,
)
from parsec_python.acceleration.tests.test_orbital_groups import _FCC, _periodic_model, _weighted_spectrum
from parsec_python.models import Atom

_SIDE = 6.0


def _crystal(kind: str, repeats: int):
    basis = {
        "diamond": [("C", np.array(b) + s) for s in (0.0, 0.25) for b in _FCC],
        "zincblende": [("Ga", np.array(b)) for b in _FCC] + [("As", np.array(b) + 0.25) for b in _FCC],
        "rocksalt": [("Na", np.array(b)) for b in _FCC] + [("Cl", np.array(b) + (0.5, 0.0, 0.0)) for b in _FCC],
        "fcc": [("Al", np.array(b)) for b in _FCC],
    }[kind]
    cells = [np.array((i, j, k), dtype=float) for i in range(repeats) for j in range(repeats) for k in range(repeats)]
    return [Atom(symbol, tuple(_SIDE * (cell + site))) for cell in cells for symbol, site in basis]


_DEPTHS = {"C": 2.0, "Ga": 2.5, "As": 1.5, "Na": 1.0, "Cl": 3.0, "Al": 1.7}


def _model(kind: str, repeats: int, points_per_cube: int):
    atoms = _crystal(kind, repeats)
    grid, hamiltonian = _periodic_model((_SIDE * repeats,) * 3, points_per_cube * repeats, 0.0, atoms, _DEPTHS)
    return atoms, grid, hamiltonian


def _detected(grid, atoms, supercell: bool):
    return detect_point_group_reduction(grid, atoms, SignedPermutationReduction.detect(grid, atoms), supercell=supercell)


class SupercellGroupTests(unittest.TestCase):
    def test_diamond_2x2x2_full_group_and_spectrum(self) -> None:
        atoms, grid, hamiltonian = _model("diamond", 2, 8)
        before = _detected(grid, atoms, False)
        after = _detected(grid, atoms, True)
        self.assertIsInstance(after, PointGroupReduction)
        self.assertEqual(before.full_operations.shape[0], 192)
        self.assertEqual(before.group_order, 32)
        # Oh with the 32 translations; a subgroup of 64 solved, fewer rows than before
        self.assertEqual(after.full_operations.shape[0], 1536)
        self.assertEqual(after.group_order, 64)
        self.assertLess(after.wedge_size, before.wedge_size)
        translations = {tuple(int(v) for v in row) for row, matrix in zip(after.full_translations, after.full_operations)
                        if np.array_equal(matrix, np.eye(3))}
        self.assertEqual(len(translations), 32)
        self.assertIn((4, 4, 0), translations)  # a face centring, of order four in the 2 x 2 x 2 cell
        full = np.linalg.eigvalsh(hamiltonian.toarray())[:60]
        for reduction in (before, after):
            decomposition = ReflectionRepresentationDecomposition.build(grid, reduction)
            np.testing.assert_allclose(_weighted_spectrum(decomposition, hamiltonian, 60), full, rtol=0.0, atol=1e-11)

    def test_partner_states_of_the_full_group(self) -> None:
        atoms, grid, hamiltonian = _model("diamond", 2, 8)
        reduction = _detected(grid, atoms, True)
        decomposition = ReflectionRepresentationDecomposition.build(grid, reduction)
        reduced = decomposition.reduce_operators(hamiltonian)
        checked = 0
        for sector, weight in enumerate(decomposition.sector_weights):
            if weight == 1:
                continue
            values, vectors = np.linalg.eigh(reduced[sector].toarray())
            state = decomposition.expand_vector(vectors[:, 0], sector)
            partners = reduction.partner_states(state[:, None], np.array([int(weight)]))
            self.assertEqual(partners.shape[1], int(weight))
            residual = hamiltonian @ partners - values[0] * partners
            self.assertLess(float(np.max(np.abs(residual))), 1e-10, f"sector {sector} weight {weight}")
            gram = partners.T @ partners
            np.testing.assert_allclose(gram, np.eye(int(weight)), atol=1e-10)
            checked += 1
        self.assertGreater(checked, 3)

    def test_other_crystals(self) -> None:
        for kind, points, before_order, after_order, subgroup in (
            ("zincblende", 8, 192, 768, 64),
            ("rocksalt", 4, 384, 1536, 128),
            ("fcc", 8, 384, 1536, 128),
        ):
            atoms, grid, hamiltonian = _model(kind, 2, points)
            before = _detected(grid, atoms, False)
            after = _detected(grid, atoms, True)
            self.assertEqual(before.full_operations.shape[0], before_order, kind)
            self.assertEqual(after.full_operations.shape[0], after_order, kind)
            self.assertEqual(after.group_order, subgroup, kind)
            full = np.linalg.eigvalsh(hamiltonian.toarray())[:50]
            decomposition = ReflectionRepresentationDecomposition.build(grid, after)
            np.testing.assert_allclose(
                _weighted_spectrum(decomposition, hamiltonian, 50), full, rtol=0.0, atol=1e-11, err_msg=kind
            )

    def test_cells_without_such_translations_keep_their_group(self) -> None:
        # the cube itself (its face centrings are half-cell translations) and three cubes a side (order three)
        for repeats, points in ((1, 8), (3, 4)):
            atoms, grid, _ = _model("diamond", repeats, points)
            before = _detected(grid, atoms, False)
            after = _detected(grid, atoms, True)
            self.assertEqual(after.full_operations.shape[0], before.full_operations.shape[0])
            np.testing.assert_array_equal(after.full_to_wedge, before.full_to_wedge)
            np.testing.assert_array_equal(after.sector_weights, before.sector_weights)

    def test_tables_and_the_class_search(self) -> None:
        atoms, grid, _ = _model("diamond", 2, 8)
        before = _detected(grid, atoms, False)
        found = supercell_operations(
            grid, atoms, before.full_operations, before.full_translations, atom_tolerance=1e-7, lattice_tolerance=1e-10
        )
        self.assertIsNotNone(found)
        matrices, shifts, table, half = found
        counts = np.asarray(grid.points_per_axis)
        elements = [_affine_matrix(matrix, shift) for matrix, shift in zip(matrices, shifts)]
        np.testing.assert_array_equal(table, multiplication_table(elements, modulus=counts))
        self.assertEqual(len(half), 8)
        # the classes of subgroups give the least cost of the search over every subgroup (Td with the 32 translations)
        # (the first 32 operations are the pure translations; the symmorphic ones have one of them as translation)
        pure = {tuple(int(v) for v in shift) for shift in shifts[:32]}
        symmorphic = [index for index, shift in enumerate(shifts) if tuple(int(v) for v in shift) in pure]
        part = [elements[index] for index in symmorphic]
        required = tuple(position for position, index in enumerate(symmorphic) if index in half)
        every = orbital_group_plan(part, modulus=counts, required=required)
        classes = orbital_group_plan(part, modulus=counts, required=required, classes=True)
        self.assertEqual(len(part), 768)
        self.assertAlmostEqual(classes.cost, every.cost, places=12)
        self.assertEqual(len(classes.subgroup), len(every.subgroup))
        self.assertEqual(sorted(classes.weights), sorted(every.weights))

    def test_switch(self) -> None:
        with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SUPERCELL_GROUP": "maybe"}):
            with self.assertRaises(ValueError):
                supercell_group_setting()
        with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SUPERCELL_GROUP": "on"}):
            self.assertEqual(supercell_group_setting(), "on")
        environment = {key: value for key, value in os.environ.items() if key != "PARSEC_PERIODIC_SUPERCELL_GROUP"}
        with mock.patch.dict(os.environ, environment, clear=True):
            # opt-in: the group of before unless asked for
            self.assertEqual(supercell_group_setting(), "off")

    def test_inputs_that_take_it(self) -> None:
        from types import SimpleNamespace

        def problem(**scf):
            return SimpleNamespace(
                periodic_cell=object(),
                grid=SimpleNamespace(periodicity=3),
                scf=SimpleNamespace(**scf),
                pseudopotentials={},
                eigensolver=SimpleNamespace(fixed_state_count=False),
            )

        with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SUPERCELL_GROUP": "on"}):
            self.assertTrue(supercell_group_wanted(problem(), False, None))
            self.assertFalse(supercell_group_wanted(problem(), True, None))
            # (the ranks of an MPI run take it too, where they divide its sectors: the driver decides that)
            self.assertTrue(supercell_group_wanted(problem(), False, object()))
            self.assertFalse(supercell_group_wanted(problem(is_hybrid=True), False, None))
            self.assertFalse(supercell_group_wanted(problem(is_meta_gga=True), False, None))
            self.assertFalse(supercell_group_wanted(problem(fixed_occupations=[1.0]), False, None))
            slab = problem()
            slab.grid.periodicity = 2
            self.assertFalse(supercell_group_wanted(slab, False, None))
        with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SUPERCELL_GROUP": "off"}):
            self.assertFalse(supercell_group_wanted(problem(), False, None))


if __name__ == "__main__":
    unittest.main()
