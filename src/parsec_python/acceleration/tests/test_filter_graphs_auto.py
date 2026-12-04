"""``PARSEC_CUPY_FILTER_GRAPHS=auto``: filter graphs for the sectors that one process filters on several GPUs at once.

The switch and the choice of :func:`filter_graph.graph_filter` run on the host; the filters themselves need a CUDA
device.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from parsec_python.acceleration.backends.cupy import CuPyHamiltonian, cupy_available, require_cupy
from parsec_python.acceleration.Eigensolvers import filter_graph
from parsec_python.acceleration.Eigensolvers.chebyshev import subspace_filter


class _Clean:
    def __init__(self, **environment):
        self.environment = environment
        self.patcher = patch.dict(os.environ)

    def __enter__(self):
        self.patcher.start()
        for name in ("PARSEC_CUPY_FILTER_GRAPHS", "PARSEC_CUPY_BATCH_FILTERS", "PARSEC_CUPY_DISTRIBUTED_FILTER"):
            os.environ.pop(name, None)
        os.environ.update(self.environment)

    def __exit__(self, *exc):
        self.patcher.stop()


class SettingTests(unittest.TestCase):
    def test_values(self):
        with _Clean():
            self.assertEqual(filter_graph.filter_graphs_setting(), "auto")
        for value, expected in (("1", "on"), ("on", "on"), (" True ", "on"), ("0", "off"), ("off", "off"),
                                ("false", "off"), ("auto", "auto"), ("", "auto")):
            with _Clean(PARSEC_CUPY_FILTER_GRAPHS=value):
                self.assertEqual(filter_graph.filter_graphs_setting(), expected, value)
        for value in ("yes", "2", "graphs"):
            with _Clean(PARSEC_CUPY_FILTER_GRAPHS=value), self.assertRaises(ValueError):
                filter_graph.filter_graphs_setting()

    def test_auto_leaves_an_operator_of_one_gpu_to_the_filter_without_graphs(self):
        # (no device needed: the choice comes before the stencil is looked at)
        alone = SimpleNamespace()
        with _Clean():
            self.assertIsNone(filter_graph.graph_filter(alone, None, (), 0.0, 1.0, 0.0, False))
        with _Clean(PARSEC_CUPY_FILTER_GRAPHS="off"):
            concurrent = SimpleNamespace(concurrent_sector_filter=True)
            self.assertIsNone(filter_graph.graph_filter(concurrent, None, (), 0.0, 1.0, 0.0, False))


@unittest.skipUnless(cupy_available(), "CUDA unavailable")
class FilterTests(unittest.TestCase):
    @staticmethod
    def _operator():
        n = 257
        kinetic = sp.diags([-0.2 * np.ones(n - 1), 2.0 * np.ones(n), -0.2 * np.ones(n - 1)], [-1, 0, 1], format="csr")
        projectors = sp.csr_matrix(np.random.default_rng(18).normal(size=(n, 3)) * 0.02)
        with patch.dict(os.environ, {"PARSEC_CUPY_COMPACT_FD": "1", "PARSEC_CUPY_STENCIL_MAJOR": "1",
                                     "PARSEC_CUPY_FUSED_PROJECTOR_SCATTER": "1",
                                     "PARSEC_CUPY_PROJECTOR_PROJECTION": "1"}):
            return CuPyHamiltonian(kinetic, np.linspace(-0.4, 0.3, n), projectors=projectors,
                                   projector_signs=np.array([1.0, -1.0, 1.0]))

    def test_auto_records_graphs_for_concurrent_sectors_and_keeps_the_bits(self):
        cp, _ = require_cupy()
        host = np.random.default_rng(125).normal(size=(257, 13))
        settings = dict(degree=7, degree_delta=1, lower_bound=1.7, upper_bound=3.2, block_size=6,
                        mixed_precision=False)
        results = {}
        for name, value, concurrent in (("off", "0", True), ("auto_alone", "auto", False),
                                        ("auto_concurrent", "auto", True), ("on", "1", False)):
            operator = self._operator()
            operator.concurrent_sector_filter = concurrent
            with _Clean(PARSEC_CUPY_FILTER_GRAPHS=value, PARSEC_CUPY_BATCH_FILTERS="0"):
                results[name] = cp.asnumpy(subspace_filter(operator, cp.asarray(host, order="F"), **settings))
            launches = operator.timing_stats.filter_graph_launches
            self.assertEqual(launches > 0, name in ("auto_concurrent", "on"), (name, launches))
        for name in ("auto_alone", "auto_concurrent", "on"):
            np.testing.assert_array_equal(results[name], results["off"], name)


if __name__ == "__main__":
    unittest.main()
