"""The device pool of one process only where it saves enough of the fullest GPU (``PARSEC_CUPY_SECTOR_POOL_MIN_GAIN``).

CPU tests of the rule (``Eigensolvers/process_pool.py``) and of the placement of
``Eigensolvers/symmetry.process_sector_device_groups``, with the memory of the GPUs given.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest import mock

from parsec_python.acceleration.backends.implicit_stencil import FilterPlan
from parsec_python.acceleration.Eigensolvers import process_pool
from parsec_python.acceleration.Eigensolvers.symmetry import process_sector_device_groups, sector_placement_costs

_NAMES = ("PARSEC_CUPY_SECTOR_PLACEMENT", "PARSEC_SECTOR_DEVICE_POOL", "PARSEC_CUPY_SECTOR_POOL_MIN_BYTES",
          "PARSEC_CUPY_SECTOR_POOL_MIN_GAIN", "PARSEC_CUPY_DISTRIBUTED_STATE", "PARSEC_CUPY_GENERALIZED_RITZ",
          "PARSEC_CUPY_GENERALIZED_RITZ_WORK_THRESHOLD", "PARSEC_CUPY_SECTOR_MARGIN_BUDGET")
_DEVICES = (0, 1, 2, 3)
_GIB = 2 ** 30


class _Environment:
    def __init__(self, **values):
        self.values = values
        self.patcher = mock.patch.dict(os.environ)

    def __enter__(self):
        self.patcher.start()
        for name in _NAMES:
            os.environ.pop(name, None)
        os.environ.update(self.values)

    def __exit__(self, *exc):
        self.patcher.stop()


def _decomposition(sizes, weights=None):
    return SimpleNamespace(representation_count=len(sizes), sector_sizes=tuple(int(size) for size in sizes),
                           sector_weights=weights)


def _place(decomposition, plan, device_bytes, **environment):
    notes = []
    with _Environment(**environment), mock.patch.object(process_pool, "_device_bytes", lambda devices: device_bytes):
        groups = process_sector_device_groups(decomposition, _DEVICES, plan, divided=True, notes=notes)
    return groups, notes


def _pooled(groups):
    return all(tuple(group) == _DEVICES for group in groups.values())


class SettingTests(unittest.TestCase):
    def test_values(self):
        with _Environment():
            self.assertEqual(process_pool.process_pool_min_gain(), "auto")
        for value, expected in ((" 0.05 ", 0.05), ("0", 0.0), ("1", 1.0), ("", "auto"), (" Auto ", "auto")):
            with _Environment(PARSEC_CUPY_SECTOR_POOL_MIN_GAIN=value):
                self.assertEqual(process_pool.process_pool_min_gain(), expected)
        for value in ("-0.1", "1.5", "off", "pool"):
            with _Environment(PARSEC_CUPY_SECTOR_POOL_MIN_GAIN=value), self.assertRaises(ValueError):
                process_pool.process_pool_min_gain()

    def test_the_driver_refuses_a_wrong_value_at_the_preparation(self):
        from parsec_python.acceleration import driver

        with _Environment(PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="lots"), self.assertRaises(ValueError):
            driver._process_sector_placement(SimpleNamespace(input=None), _decomposition((1000,)), (0,), None)


class FitTests(unittest.TestCase):
    def test_the_fullest_gpu_holds_its_bases_and_one_more_array_of_the_largest(self):
        costs = (1e9, 1e9, 1e9, 1e9)
        groups = {sector: (sector,) for sector in range(4)}
        # 8 GB of basis and 8 GB more on every GPU: 16 GB within the budget of 0.82 of 20 GB, not of 19 GB
        with _Environment():
            self.assertTrue(process_pool.disjoint_groups_fit(costs, groups, _DEVICES, device_bytes=20e9))
            self.assertFalse(process_pool.disjoint_groups_fit(costs, groups, _DEVICES, device_bytes=19e9))
            # both spin channels
            self.assertFalse(process_pool.disjoint_groups_fit(costs, groups, _DEVICES, channels=2, device_bytes=20e9))
        # two sectors on one GPU, a sector divided by a group of two
        with _Environment():
            self.assertTrue(process_pool.disjoint_groups_fit((1e9, 1e9, 2e9), {0: (0,), 1: (0,), 2: (1, 2)},
                                                             (0, 1, 2), device_bytes=30e9))
            self.assertFalse(process_pool.disjoint_groups_fit((1e9, 1e9, 2e9), {0: (0,), 1: (0,), 2: (1, 2)},
                                                              (0, 1, 2), device_bytes=29e9))
        # no device to ask: the pool of before
        with _Environment():
            with mock.patch.object(process_pool, "_device_bytes", lambda devices: None):
                self.assertFalse(process_pool.disjoint_groups_fit(costs, groups, _DEVICES))


class RuleTests(unittest.TestCase):
    # four weighted sectors of a Td cluster, first counts as C795H300's (476, 394, 394, 476 at equal rows): 8.6 %
    _TD = _decomposition((600_000,) * 4)
    _TD_PLAN = FilterPlan(states=1746, buffer=6, applications=200)

    def _td(self, device_bytes, **environment):
        counts = (476, 394, 394, 476)
        with mock.patch("parsec_python.acceleration.Eigensolvers.symmetry.decomposition_first_count",
                        lambda decomposition, index, *args, **kwargs: counts[index]):
            return _place(self._TD, self._TD_PLAN, device_bytes, **environment)

    def test_four_unequal_sectors_take_disjoint_groups_where_they_fit(self):
        groups, notes = self._td(80 * _GIB)
        self.assertEqual(groups, {sector: (sector,) for sector in range(4)})
        self.assertTrue(any("sectors as tasks" in note and "disjoint groups" in note for note in notes), notes)
        # a gain asked for: 8.6 % is below a quarter
        groups, notes = self._td(80 * _GIB, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="0.25")
        self.assertEqual(groups, {sector: (sector,) for sector in range(4)})
        self.assertTrue(any("would save 8.6 %" in note for note in notes), notes)
        # 0.05: the pool of the memory rule, as before
        groups, notes = self._td(80 * _GIB, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="0.05")
        self.assertTrue(_pooled(groups))
        self.assertTrue(notes[0].startswith("device pool:"), notes)
        # where the disjoint groups do not fit, the pool stays
        groups, notes = self._td(2 * _GIB)
        self.assertTrue(_pooled(groups))
        self.assertTrue(any("do not fit" in note for note in notes), notes)

    def test_ten_and_five_sectors_are_tasks_where_they_fit(self):
        plan = FilterPlan(states=6000, buffer=6, applications=200)
        ten = _decomposition((1_000_000, 940_000, 970_000, 940_000, 970_000, 955_000, 955_000, 955_000, 955_000,
                              955_000))
        groups, notes = _place(ten, plan, 80 * _GIB)
        self.assertFalse(_pooled(groups))
        self.assertTrue(all(len(group) == 1 for group in groups.values()))
        self.assertTrue(any("disjoint groups" in note for note in notes), notes)
        five = _decomposition((1_000_000, 980_300, 990_100, 980_300, 990_100))
        groups, notes = _place(five, plan, 80 * _GIB)
        self.assertFalse(_pooled(groups))
        # the gain alone (a number): five sectors save 3/8 in the pool, ten 1/6
        groups, _ = _place(five, plan, 80 * _GIB, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="0.25")
        self.assertTrue(_pooled(groups))
        groups, _ = _place(ten, plan, 80 * _GIB, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="0.25")
        self.assertFalse(_pooled(groups))
        # where the disjoint groups do not fit (two sectors and one more array of 9.6 GB on 20 GB), the pool
        groups, notes = _place(five, plan, 20 * _GIB)
        self.assertTrue(_pooled(groups))
        self.assertTrue(any("do not fit" in note for note in notes), notes)
        # off of the pool itself keeps disjoint groups
        groups, _ = _place(five, plan, 20 * _GIB, PARSEC_SECTOR_DEVICE_POOL="off")
        self.assertFalse(_pooled(groups))

    def test_a_gain_of_one_keeps_disjoint_groups_wherever_they_fit(self):
        plan = FilterPlan(states=6000, buffer=6, applications=200)
        five = _decomposition((1_000_000, 980_300, 990_100, 980_300, 990_100))
        groups, _ = _place(five, plan, 80 * _GIB, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN="1")
        self.assertFalse(_pooled(groups))
        costs = sector_placement_costs(five, plan)
        self.assertTrue(process_pool.disjoint_groups_fit(costs, groups, _DEVICES, device_bytes=80 * _GIB))


if __name__ == "__main__":
    unittest.main()
