"""Per-column degrees of the later-SCF Chebyshev filter (``Eigensolvers/filter_plan``, ``PARSEC_FILTER_DEGREE_PLAN``).

``split`` (the default) must be PARSEC's block-rounded split exactly, with settings equal to those of before;
``rate`` must give every column at or below the occupied level of the step before the degree that suppresses the
unwanted interval as much as ``p + delta`` suppresses it at that level (at least the minimum degree), every column
above it ``p + delta``, never more, and degrees that do not fall from block to block; and the filter of a column must
not depend on the block it is in.
"""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.Eigensolvers import filter_plan
from parsec_python.Eigensolvers.chebyshev import FilterBlock, chebyshev_filter, subspace_filter, subspace_filter_blocks
from parsec_python.Eigensolvers.filter_plan import (
    DEFAULT,
    GAIN_FLOOR,
    MINIMUM_DEGREE,
    SWITCH,
    filter_degree_plan_setting,
    later_filter_blocks,
    occupied_level,
    plan_level,
    rate_plan,
)
from parsec_python.Eigensolvers.subspace import SubspaceSettings
from parsec_python.SCF.filter_degree import LaterFilterDegree


def _amplification(degree, level, lower, upper):
    center, half = 0.5 * (upper + lower), 0.5 * (upper - lower)
    return math.cosh(degree * math.acosh((center - level) / half))


class SwitchTests(unittest.TestCase):
    def test_default_and_values(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(SWITCH, None)
            self.assertEqual(filter_degree_plan_setting(), DEFAULT)
            self.assertEqual(DEFAULT, "split")
        for value, expected in (("rate", "rate"), (" SPLIT ", "split"), ("", DEFAULT)):
            with mock.patch.dict(os.environ, {SWITCH: value}):
                self.assertEqual(filter_degree_plan_setting(), expected)
        for value in ("on", "auto", "chase"):
            with mock.patch.dict(os.environ, {SWITCH: value}), self.assertRaises(ValueError):
                filter_degree_plan_setting()

    def test_the_level_reaches_the_settings_only_under_rate(self):
        with mock.patch.dict(os.environ, {SWITCH: "split"}):
            self.assertEqual(plan_level(-0.3), {})
        with mock.patch.dict(os.environ, {SWITCH: "rate"}):
            self.assertEqual(plan_level(-0.3), {"occupied_level": -0.3})
            self.assertEqual(plan_level(None), {})
            self.assertEqual(plan_level(float("nan")), {})

    def test_settings_under_split_are_those_of_before(self):
        from parsec_python.models import EigensolverSettings
        from parsec_python.SCF.single_point import eigval_settings_for

        eigensolver = EigensolverSettings()
        with mock.patch.dict(os.environ, {SWITCH: "split"}):
            planned = eigval_settings_for(eigensolver, 15, occupied_level=-0.4)
        before = eigval_settings_for(eigensolver, 15)
        self.assertEqual(planned, before)
        self.assertIsNone(planned.subspace.occupied_level)
        with mock.patch.dict(os.environ, {SWITCH: "rate"}):
            planned = eigval_settings_for(eigensolver, 15, occupied_level=-0.4)
        self.assertEqual(planned.subspace.occupied_level, -0.4)


class OccupiedLevelTests(unittest.TestCase):
    def test_highest_level_at_least_half_filled_over_all_channels(self):
        up = np.array([-1.0, -0.5, -0.2, 0.1])
        down = np.array([-0.9, -0.45, -0.25, 0.2])
        self.assertEqual(occupied_level([up, down], [np.array([1, 1, 0.6, 0]), np.array([1, 1, 0.4, 0])]), -0.2)
        self.assertEqual(occupied_level(up, np.array([1.0, 0.5, 0.49, 0.0])), -0.5)
        self.assertIsNone(occupied_level(up, np.zeros(4)))
        self.assertIsNone(occupied_level([up], [up, down]))

    def test_schedule_records_the_level(self):
        schedule = LaterFilterDegree(degree=15, minimum=10, restore=False)
        self.assertIsNone(schedule.occupied_level)
        schedule.note_levels(np.array([-1.0, -0.3, 0.2]), np.array([1.0, 1.0, 0.0]))
        self.assertEqual(schedule.occupied_level, -0.3)
        with mock.patch.dict(os.environ, {SWITCH: "rate"}):
            self.assertEqual(schedule.plan_fields(), {"occupied_level": -0.3})
        with mock.patch.dict(os.environ, {SWITCH: "split"}):
            self.assertEqual(schedule.plan_fields(), {})


class RatePlanTests(unittest.TestCase):
    lower, upper = 0.3, 150.0

    def _levels(self, count=40, occupied=30, seed=3):
        rng = np.random.default_rng(seed)
        occupied_values = np.sort(rng.uniform(-2.5, -0.5, occupied))
        empty = np.sort(rng.uniform(-0.3, 0.25, count - occupied))
        return np.concatenate([occupied_values, empty]), float(occupied_values[-1])

    def test_without_a_level_the_split_stays(self):
        values, _level = self._levels()
        settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, block_size=6)
        self.assertEqual(
            later_filter_blocks(settings, values, self.lower, self.upper, 15),
            subspace_filter_blocks(values.size, 6, 15, 3),
        )

    def _check_plan(self, values, level, blocks, degree=15, delta=3):
        split = {}
        for block in subspace_filter_blocks(values.size, 6, degree, delta):
            split.update({index: block.degree for index in range(block.start, block.stop)})
        degrees = [block.degree for block in blocks]
        self.assertEqual(degrees, sorted(degrees))
        self.assertEqual((blocks[0].start, blocks[-1].stop), (0, values.size))
        occupied = [index for index in range(values.size) if values[index] <= level]
        top = occupied[-1]
        frontier = _amplification(split[top], values[top], self.lower, self.upper)
        for block in blocks:
            for index in range(block.start, block.stop):
                self.assertLessEqual(block.degree, split[index])
                if index >= top:
                    self.assertEqual(block.degree, split[index])
                    continue
                self.assertGreaterEqual(block.degree, min(MINIMUM_DEGREE, split[index]))
                own = _amplification(split[index], values[index], self.lower, self.upper)
                gain = max(frontier, min(GAIN_FLOOR, own))
                self.assertGreaterEqual(
                    _amplification(block.degree, values[index], self.lower, self.upper), min(gain, own) * (1 - 1e-9)
                )

    def test_deep_columns_are_suppressed_like_the_highest_occupied_one(self):
        values, level = self._levels(count=60, occupied=50)
        blocks = rate_plan(values, self.lower, self.upper, 15, 3, 6, level)
        self._check_plan(values, level, blocks)
        # the deepest block needs fewer than PARSEC's lower degree
        self.assertLess(blocks[0].degree, 12)

    def test_minimal_degree_of_one_column(self):
        level = -0.5
        values = np.array([-2.0, -1.0, -0.8, level, 0.1, 0.2])
        blocks = rate_plan(values, self.lower, self.upper, 15, 3, 1, level)
        split = subspace_filter_blocks(values.size, 1, 15, 3)
        target = _amplification(split[3].degree, level, self.lower, self.upper)
        for block, value in zip(blocks[:3], values[:3]):
            if block.degree > MINIMUM_DEGREE:
                self.assertLess(_amplification(block.degree - 1, value, self.lower, self.upper), target)
        self.assertEqual(blocks[3:], split[3:])

    def test_a_weak_occupied_level_keeps_the_floor_of_the_split(self):
        # a level just below the interval (a metal): the deeper columns keep min(GAIN_FLOOR, their split gain)
        values, _level = self._levels(count=60, occupied=50)
        level = self.lower - 0.01
        values = np.sort(np.concatenate([values[values < level], [level]]))
        blocks = rate_plan(values, self.lower, self.upper, 15, 3, 6, level)
        self.assertLess(_amplification(18, level, self.lower, self.upper), GAIN_FLOOR)
        self._check_plan(values, level, blocks)

    def test_without_occupied_columns_the_split_stays(self):
        values, _level = self._levels()
        self.assertIsNone(rate_plan(values, self.lower, self.upper, 15, 3, 6, float(values[0]) - 1.0))

    def test_a_small_molecule_keeps_the_split(self):
        # the highest occupied level in the lower half of the split: nothing to lower
        values = np.array([-1.9, -1.0, -0.7, -0.5] + list(np.linspace(-0.05, 0.25, 10)))
        self.assertEqual(
            rate_plan(values, self.lower, self.upper, 15, 3, 6, -0.5), subspace_filter_blocks(14, 6, 15, 3)
        )

    def test_runs_of_a_minimum_width(self):
        values, level = self._levels(count=60, occupied=50)
        settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, block_size=6, occupied_level=level)
        plain = later_filter_blocks(settings, values, self.lower, self.upper, 15)
        joined = later_filter_blocks(settings, values, self.lower, self.upper, 15, minimum_run=20)
        self.assertEqual([(b.start, b.stop) for b in plain], [(b.start, b.stop) for b in joined])
        self.assertTrue(all(b.degree >= a.degree for a, b in zip(plain, joined)))
        runs = filter_plan.degree_runs([b.degree for b in joined for _ in range(b.stop - b.start)])
        # runs of whole blocks up to a chunk (three six-column blocks of a chunk of 20), several of them of one degree
        self.assertTrue(all((stop - start) % 18 == 0 for start, stop, _ in runs[:-1]))
        self.assertLess(len(set(b.degree for b in joined)), len(set(b.degree for b in plain)) + 1)

    def test_runs_end_at_the_last_block_boundary_within_a_chunk(self):
        blocks = tuple(FilterBlock(start, min(start + 6, 204), 12 if start < 102 else 18) for start in range(0, 204, 6))
        joined = filter_plan._joined(blocks, 64)
        # runs [0, 60) [60, 120) [120, 180) [180, 204): no run of 66 columns (a launch of 64 and one of 2 per step)
        self.assertEqual(
            filter_plan.degree_runs([b.degree for b in joined for _ in range(b.stop - b.start)]),
            [(0, 60, 12), (60, 204, 18)],
        )
        wide = (FilterBlock(0, 70, 8), FilterBlock(70, 90, 9), FilterBlock(90, 130, 12), FilterBlock(130, 140, 15))
        # a block wider than the chunk: its run fills the multiple of the chunk it reaches (128)
        self.assertEqual([b.degree for b in filter_plan._joined(wide, 64)], [9, 9, 15, 15])
        self.assertEqual(filter_plan._joined(blocks, 1), blocks)

    def test_a_basis_of_no_ritz_vectors_keeps_the_split(self):
        values, level = self._levels()
        settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, block_size=6, occupied_level=level)
        self.assertNotEqual(
            later_filter_blocks(settings, values, self.lower, self.upper, 15),
            subspace_filter_blocks(values.size, 6, 15, 3),
        )
        self.assertEqual(
            later_filter_blocks(settings, values, self.lower, self.upper, 15, ritz_columns=False),
            subspace_filter_blocks(values.size, 6, 15, 3),
        )

    def test_the_lowered_degree_lowers_the_plan(self):
        values, level = self._levels(count=60, occupied=50)
        high = rate_plan(values, self.lower, self.upper, 15, 3, 6, level)
        low = rate_plan(values, self.lower, self.upper, 10, 3, 6, level)
        self.assertTrue(all(a.degree >= b.degree for a, b in zip(high, low)))
        self.assertEqual(low[-1].degree, 13)


class ReferencePassTests(unittest.TestCase):
    """The reference SUBSPACE pass takes the plan on later passes and keeps the split on the first one."""

    def _problem(self):
        import scipy.sparse as sp

        n = 257
        kinetic = sp.diags((-np.ones(n - 1), 2.2 * np.ones(n), -np.ones(n - 1)), (-1, 0, 1))
        dense = kinetic.toarray() + np.diag(-6.0 + np.linspace(0.0, 100.0, n))
        exact, vectors = np.linalg.eigh(dense)
        rng = np.random.default_rng(17)
        start = np.linalg.qr(vectors[:, :36] + 2.0e-2 * rng.normal(size=(n, 36)))[0]
        return dense, exact, start

    def test_later_passes_take_the_plan_and_converge_alike(self):
        from parsec_python.Eigensolvers.subspace import SubspaceState, run_subspace_filter

        dense, exact, start = self._problem()
        split = subspace_filter_blocks(36, 6, 15, 3)
        found = {}
        for label, level in (("split", None), ("rate", float(exact[29]))):
            state = SubspaceState(257, 36, exact[:36].copy(), start.copy(), filter_lower_bound=float(exact[35]),
                                  first_filter=False)
            settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, occupied_level=level)
            plans = []
            for _ in range(40):
                result = run_subspace_filter(dense, state, settings=settings)
                plans.append(result.filter_blocks)
                state = result.state
            found[label] = np.sort(state.eigenvalues)[:30]
            if level is None:
                self.assertTrue(all(plan == split for plan in plans))
            else:
                self.assertNotEqual(plans[0], split)
                self.assertTrue(all(a.degree <= b.degree for plan in plans for a, b in zip(plan, split)))
        np.testing.assert_allclose(found["rate"], exact[:30], rtol=0, atol=1e-9)
        np.testing.assert_allclose(found["split"], exact[:30], rtol=0, atol=1e-9)

    def test_the_first_pass_after_a_first_solve_keeps_the_split(self):
        from parsec_python.Eigensolvers.subspace import SubspaceState, run_subspace_filter

        dense, exact, start = self._problem()
        state = SubspaceState(257, 36, exact[:36].copy(), start.copy())
        settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, occupied_level=float(exact[29]))
        self.assertEqual(run_subspace_filter(dense, state, settings=settings).filter_blocks,
                         subspace_filter_blocks(36, 6, 15, 3))
        self.assertEqual(
            later_filter_blocks(settings, exact[:36], float(exact[35]), 100.0, 15, first_pass=True),
            subspace_filter_blocks(36, 6, 15, 3),
        )


class FilterTests(unittest.TestCase):
    def test_a_column_is_filtered_as_alone_whatever_its_block(self):
        rng = np.random.default_rng(11)
        size = 60
        matrix = rng.standard_normal((size, size))
        matrix = 0.5 * (matrix + matrix.T) + np.diag(np.linspace(-3.0, 40.0, size))
        vectors = np.linalg.qr(rng.standard_normal((size, 9)))[0]
        lower, upper = 2.0, float(np.linalg.eigvalsh(matrix)[-1]) + 1.0
        from parsec_python.Eigensolvers.chebyshev import FilterBlock

        blocks = (FilterBlock(0, 4, 5), FilterBlock(4, 7, 8), FilterBlock(7, 9, 11))
        filtered = subspace_filter(matrix, vectors, 9, 3, lower, upper, block_size=4, blocks=blocks)
        for block in blocks:
            for column in range(block.start, block.stop):
                alone = chebyshev_filter(matrix, vectors[:, column], block.degree, lower, upper, lower)
                np.testing.assert_allclose(filtered[:, column], alone, rtol=1e-12, atol=1e-12)

    def test_the_split_blocks_given_are_the_split(self):
        rng = np.random.default_rng(5)
        size = 50
        matrix = rng.standard_normal((size, size))
        matrix = 0.5 * (matrix + matrix.T)
        vectors = np.linalg.qr(rng.standard_normal((size, 14)))[0]
        lower, upper = 0.5, float(np.linalg.eigvalsh(matrix)[-1]) + 1.0
        plain = subspace_filter(matrix, vectors, 9, 3, lower, upper, block_size=4)
        given = subspace_filter(
            matrix, vectors, 9, 3, lower, upper, block_size=4, blocks=subspace_filter_blocks(14, 4, 9, 3)
        )
        self.assertTrue(np.array_equal(plain, given))
        with self.assertRaises(ValueError):
            subspace_filter(
                matrix, vectors, 9, 3, lower, upper, block_size=4, blocks=subspace_filter_blocks(13, 4, 9, 3)
            )


if __name__ == "__main__":
    unittest.main()
