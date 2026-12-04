"""The occupations of a hybrid's wedge averaged over the operations its images need (``PARSEC_HYBRID_WEDGE_LEVELS``).

Independent references: the needed groups of the silicon cube's 2x2x2 wedge worked out by hand (the images take one
operation of a C3 axis: ``{E, C3, C3^2}`` at Gamma and R, nothing at X and M), and the partners of a level built as
the projections of a random function onto the irreducible representations of D3 at Gamma (characters of the
rotations from their traces): the partners of the two-dimensional level share their occupation, the one-dimensional
level next to them keeps its own, and a solver's mixture of the two is taken apart (its natural orbitals rebuild the
average exactly, which every operation of the group keeps).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.SCF.wedge_levels import (
    OCCUPATION_SPREAD,
    WEDGE_LEVELS_ENV,
    _phase,
    averaged_matrix,
    averaged_states,
    natural_states,
    wedge_levels_setting,
)


class SettingTests(unittest.TestCase):
    def test_the_setting(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(WEDGE_LEVELS_ENV, None)
            self.assertEqual(wedge_levels_setting(), "auto")
        for value in ("auto", "off", " OFF "):
            with mock.patch.dict(os.environ, {WEDGE_LEVELS_ENV: value}):
                self.assertEqual(wedge_levels_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {WEDGE_LEVELS_ENV: "on"}):
            with self.assertRaisesRegex(ValueError, WEDGE_LEVELS_ENV):
                wedge_levels_setting()
        self.assertLess(OCCUPATION_SPREAD, 1.0e-10)

    def test_the_phase(self) -> None:
        shape = (2, 3, 4)
        phase = _phase(np, shape, (1, 0, -1))
        i, j, k = np.unravel_index(np.arange(24), shape)
        np.testing.assert_allclose(phase, np.exp(2j * np.pi * (i / 2.0 - k / 4.0)), atol=1e-15)


def _gather(symmetry, index):
    from parsec_python.V_xc.bloch_exchange import _gather_type, _image_row

    mapped = _image_row(symmetry, getattr(symmetry, "images", None), index)
    gather = np.empty(mapped.size, dtype=_gather_type(mapped.size))
    gather[mapped] = np.arange(mapped.size, dtype=gather.dtype)
    return gather


class NeededGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from parsec_python.tests.unit.test_hybrid_image_pairs import _cube_wedge

        cls.system, cls.k_points, cls.weights, cls.box, cls.stars = _cube_wedge("2 2 2")

    def test_the_needed_groups_of_the_cube(self) -> None:
        stars, box = self.stars, self.box
        fractions = np.asarray(self.k_points) @ np.linalg.inv(np.asarray(box.reciprocal))
        np.testing.assert_allclose(fractions, [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]], atol=1e-12)
        matrices = np.asarray(self.system.density_symmetry.matrices, dtype=np.float64)
        for rep in (0, 3):
            # a C3 axis and its square, no time reversal, no reciprocal lattice vector at Gamma; R = (1/2, 1/2, 1/2)
            operations = stars.needed[rep]
            self.assertEqual(len(operations), 2)
            for operation, conjugate, steps in operations:
                self.assertFalse(conjugate)
                self.assertAlmostEqual(float(np.trace(np.linalg.inv(matrices[operation]).T)), 0.0, places=12)
                if rep == 0:
                    self.assertEqual(steps, (0, 0, 0))
        self.assertEqual(stars.needed[1], ())
        self.assertEqual(stars.needed[2], ())

    def test_partners_share_their_occupation_and_other_levels_keep_theirs(self) -> None:
        symmetry = self.system.density_symmetry
        box = self.box
        matrices = np.asarray(symmetry.matrices, dtype=np.float64)
        rotations = {index: np.linalg.inv(matrix).T for index, matrix in enumerate(matrices)}
        # D3 at Gamma: the C3 pair of the needed group and a two-fold axis that makes a group of six with it
        c3 = [operation for operation, _c, _s in self.stars.needed[0]]

        def close(indices):
            found = {tuple(np.round(np.eye(3)).astype(int).ravel())}
            frontier = [np.eye(3)]
            while frontier:
                fresh = []
                for r in frontier:
                    for index in indices:
                        product = np.round(r @ rotations[index])
                        key = tuple(product.astype(int).ravel())
                        if key not in found:
                            found.add(key)
                            fresh.append(product)
                frontier = fresh
            return found

        all_gathers = {index: _gather(symmetry, index).astype(np.int64) for index in rotations}

        def permutations(indices):
            """The grid permutations the operations generate (a lattice translation of the cell is the identity)."""

            identity = np.arange(box.size)
            found = {identity.tobytes(): identity}
            frontier = [identity]
            while frontier:
                fresh = []
                for perm in frontier:
                    for index in indices:
                        product = perm[all_gathers[index]]
                        if product.tobytes() not in found:
                            found[product.tobytes()] = product
                            fresh.append(product)
                frontier = fresh
            return found

        candidates = [
            index for index, r in rotations.items()
            if abs(np.trace(r) + 1.0) < 1e-9 and abs(np.linalg.det(r) - 1.0) < 1e-9 and len(close(c3 + [index])) == 6
        ]
        two_fold = next(index for index in candidates if len(permutations(c3 + [index])) == 6)
        group = permutations(c3 + [two_fold])
        by_bytes = {gather.tobytes(): index for index, gather in all_gathers.items()}
        members = [by_bytes[key] for key in group if key in by_bytes and key != np.arange(box.size).tobytes()]
        self.assertEqual(len(members), 5)
        gathers = {index: all_gathers[index] for index in members}
        operations = [(index, False, (0, 0, 0)) for index in members]

        def act(index, values):
            return values[gathers[index]]

        def character(index, irrep):
            trace = float(np.trace(rotations[index])) if index is not None else 3.0
            table = {"A1": {3: 1, 0: 1, -1: 1}, "E": {3: 2, 0: -1, -1: 0}}
            return table[irrep][int(round(trace))]

        generator = np.random.default_rng(11)
        seed = generator.standard_normal(box.size) + 1j * generator.standard_normal(box.size)
        everything = [None] + members

        def project(irrep):
            total = character(None, irrep) * seed
            for index in members:
                total = total + character(index, irrep) * act(index, seed)
            return total

        a1 = project("A1")
        a1 /= np.linalg.norm(a1)
        e = project("E")
        # (one copy of E: the vectors of the E component that a two-fold axis keeps form one row of it, times the
        # multiplicity space; one of them generates a single irreducible copy)
        e = e + act(two_fold, e)
        orbit = np.column_stack([e] + [act(index, e) for index in members])
        left, values, _ = np.linalg.svd(orbit, full_matrices=False)
        self.assertEqual(int(np.sum(values > 1e-8 * values[0])), 2)
        partners = left[:, :2] @ np.linalg.qr(generator.standard_normal((2, 2)))[0]
        block = np.column_stack([a1, partners, generator.standard_normal(box.size)])
        block[:, 3] -= block[:, :3] @ (block[:, :3].conj().T @ block[:, 3])
        block[:, 3] /= np.linalg.norm(block[:, 3])
        occupations = np.array([0.7, 0.9, 0.1, 0.0])
        matrix = averaged_matrix(block, np.arange(3), occupations[:3], operations, gathers, box.shape)
        np.testing.assert_allclose(matrix, np.diag([0.7, 0.5, 0.5]), atol=1e-12)
        values, rotation = natural_states(matrix, occupations[:3])
        self.assertIsNone(rotation)
        np.testing.assert_allclose(values, [0.7, 0.5, 0.5], atol=1e-12)

        def density(columns, values):
            return (columns * values[None, :]) @ columns.conj().T

        def moved(index, matrix):
            return matrix[np.ix_(gathers[index], gathers[index])]

        # A1 mixed into one partner of E (a solver's vectors at a near degeneracy): the average keeps the A1 part of the
        # density matrix, gives the two partners the mean of their E parts and holds no A1-E element; its natural
        # orbitals rebuild it exactly, and it is invariant under the group
        angle = 0.3
        mixed = np.column_stack([
            np.cos(angle) * block[:, 0] + np.sin(angle) * block[:, 1],
            -np.sin(angle) * block[:, 0] + np.cos(angle) * block[:, 1],
            block[:, 2],
        ])
        held = np.array([0.8, 0.3, 0.3])
        matrix = averaged_matrix(mixed, np.arange(3), held, operations, gathers, box.shape)
        values, rotation = natural_states(matrix, held)
        self.assertIsNotNone(rotation)
        a, e = 0.8 * np.cos(angle) ** 2 + 0.3 * np.sin(angle) ** 2, 0.5 * (0.8 * np.sin(angle) ** 2 + 0.3 * np.cos(angle) ** 2 + 0.3)
        np.testing.assert_allclose(values, [a, e, e], atol=1e-12)
        natural = mixed @ rotation
        np.testing.assert_allclose(natural.conj().T @ natural, np.eye(3), atol=1e-12)
        expected = density(block[:, :3], np.array([a, e, e]))
        rebuilt = density(natural, values)
        np.testing.assert_allclose(rebuilt, expected, atol=1e-12)
        for index in members:
            np.testing.assert_allclose(moved(index, rebuilt), rebuilt, atol=1e-12)
        # the needed group of the cube's images (C3 only) at Gamma: the A1 level keeps its occupation; C3 splits E into
        # its two complex characters, and the partners (complex combinations) take the occupations of those, the
        # natural orbitals of the average; nothing is needed at X and M (the same arrays); the electrons are kept
        stars = self.stars
        c3 = stars.needed[0][0][0]
        turn = partners.conj().T @ partners[gathers[c3]]
        _, characters = np.linalg.eig(turn)
        characters, _ = np.linalg.qr(characters)
        shares = np.abs(characters) ** 2
        expected = np.sort(np.concatenate([[0.7], 0.9 * shares[0] + 0.1 * shares[1]]))
        before = np.diag([0.9, 0.1])
        after = characters @ np.diag(0.9 * shares[0] + 0.1 * shares[1]) @ characters.conj().T
        expected_change = float(np.max(np.abs(np.linalg.eigvalsh(after - before))))
        blocks = [block] + [np.linalg.qr(generator.standard_normal((box.size, 4)))[0] for _ in range(3)]
        lists = [occupations] + [np.array([1.0, 0.6, 0.2, 0.0]) for _ in range(3)]
        held_blocks, averaged, change = averaged_states(blocks, lists, stars, box.shape)
        for t in (1, 2):
            self.assertIs(held_blocks[t], blocks[t])
            self.assertIs(averaged[t], lists[t])
        np.testing.assert_allclose(np.sort(averaged[0][:3]), expected, atol=1e-12)
        self.assertEqual(averaged[0][3], 0.0)
        self.assertIsNot(held_blocks[0], block)
        rebuilt = density(held_blocks[0][:, :3], averaged[0][:3])
        for index, _conjugate, _steps in stars.needed[0]:
            np.testing.assert_allclose(moved(index, rebuilt), rebuilt, atol=1e-12)
        self.assertAlmostEqual(change, max(expected_change, 0.0), places=12)
        self.assertGreater(change, 0.1)
        self.assertAlmostEqual(float(np.sum(averaged[3])), float(np.sum(lists[3])), places=12)
        # a mixed A1-E block at Gamma: the natural orbitals of the C3 average on a copy, the block itself unchanged
        copied = mixed.copy()
        rotated_blocks, rotated_values, _ = averaged_states(
            [np.column_stack([mixed, block[:, 3]])] + blocks[1:], [np.append(held, 0.0)] + lists[1:], stars, box.shape
        )
        np.testing.assert_array_equal(mixed, copied)
        c3_operations = [item for item in stars.needed[0]]
        rebuilt = density(rotated_blocks[0][:, :3], rotated_values[0][:3])
        for index, _conjugate, _steps in c3_operations:
            np.testing.assert_allclose(moved(index, rebuilt), rebuilt, atol=1e-12)
        self.assertAlmostEqual(float(np.sum(rotated_values[0])), float(np.sum(held)), places=12)
        # integer occupations keep their bits
        integer = [np.array([1.0, 1.0, 0.0, 0.0])] * 4
        kept_blocks, kept, kept_change = averaged_states(blocks, integer, stars, box.shape)
        self.assertTrue(all(a is b for a, b in zip(kept, integer)))
        self.assertTrue(all(a is b for a, b in zip(kept_blocks, blocks)))
        self.assertEqual(kept_change, 0.0)
        # off: the result's blocks and occupations, bit for bit (SCF.hybrid_periodic.wedge_states)
        from parsec_python.SCF.hybrid_periodic import wedge_states

        pooled = np.concatenate(lists)
        with mock.patch.dict(os.environ, {WEDGE_LEVELS_ENV: "off"}):
            changes: list = []
            off_blocks, off = wedge_states(blocks, pooled, stars, box, changes)
        self.assertEqual(np.concatenate(off).tobytes(), pooled.tobytes())
        self.assertTrue(all(a is b for a, b in zip(off_blocks, blocks)))
        self.assertEqual(changes, [])
        with mock.patch.dict(os.environ, {WEDGE_LEVELS_ENV: "auto"}):
            plain_blocks, plain = wedge_states(blocks, pooled, None, box)
            changes = []
            _, on = wedge_states(blocks, pooled, stars, box, changes)
        self.assertEqual(np.concatenate(plain).tobytes(), pooled.tobytes())
        self.assertAlmostEqual(changes[0], change, places=13)
        np.testing.assert_array_equal(np.concatenate(on), np.concatenate(averaged))

if __name__ == "__main__":
    unittest.main()
