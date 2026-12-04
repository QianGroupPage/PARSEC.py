"""The CHEBDAV completion of the CuPy first solve (``PARSEC_CHEBDAV_COMPLETION``) on the supercell model of
``parsec_python.tests.unit.test_chebdav_completion``: the device solve misses members of degenerate levels as the
reference does, the completion finds them and counts its probe on the operator, and a first solve without missing
levels comes back bit for bit."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.backends.cupy import CuPyHamiltonian, cupy_available, require_cupy
from parsec_python.Eigensolvers.chebdav import ChebDavSettings
from parsec_python.Eigensolvers.chebdav_completion import SWITCH
from parsec_python.tests.unit.test_chebdav_completion import _WANTED, _exact_levels, _model

GPU_AVAILABLE = cupy_available()


@unittest.skipUnless(GPU_AVAILABLE, "CuPy/CUDA are not available")
class DeviceChebDavCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix, _ = _model()
        cls.exact = _exact_levels(cls.matrix)

    def _solve(self, value: str, matrix):
        from parsec_python.acceleration.Eigensolvers import run_chebdav

        operator = CuPyHamiltonian(matrix, np.zeros(matrix.shape[0]))
        with mock.patch.dict(os.environ, {SWITCH: value}):
            return run_chebdav(operator, _WANTED, settings=ChebDavSettings()), operator

    def test_completion_finds_missing_members(self):
        cp, _ = require_cupy()
        occupied = _WANTED - 6
        off, off_operator = self._solve("off", self.matrix)
        auto, auto_operator = self._solve("auto", self.matrix)
        off_values = np.sort(cp.asnumpy(off.eigenvalues))
        auto_values = np.sort(cp.asnumpy(auto.eigenvalues))
        self.assertGreater(np.max(np.abs(off_values[:occupied] - self.exact[:occupied])), 1.0e-1)
        self.assertLess(np.max(np.abs(auto_values[:occupied] - self.exact[:occupied])), 2.0e-2)
        off_stats, auto_stats = off_operator.timing_stats, auto_operator.timing_stats
        self.assertEqual(off_stats.chebdav_completion_probes + off_stats.chebdav_completion_injections, 0)
        # auto: the probe alone finds the missing members
        self.assertEqual(auto_stats.chebdav_completion_probes, 1)
        self.assertGreater(auto_stats.chebdav_completion_levels, 0)
        self.assertEqual(auto_stats.chebdav_completion_injections, 0)
        # inject: the random blocks inside the solve reach them (the probe after it finds what is left, if any)
        inject, inject_operator = self._solve("inject", self.matrix)
        inject_values = np.sort(cp.asnumpy(inject.eigenvalues))
        self.assertLess(np.max(np.abs(inject_values[:occupied] - self.exact[:occupied])), 2.0e-2)
        self.assertGreater(inject_operator.timing_stats.chebdav_completion_injections, 0)
        vectors = cp.asnumpy(auto.vectors)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(_WANTED), atol=1.0e-10)
        # the saved state of the later passes is the completed one
        np.testing.assert_array_equal(cp.asnumpy(auto.state.eigenvalues), cp.asnumpy(auto.eigenvalues))

    def test_device_and_reference_complete_alike(self):
        from parsec_python.Eigensolvers.chebdav import run_chebdav as run_reference

        cp, _ = require_cupy()
        occupied = _WANTED - 6
        device, _ = self._solve("auto", self.matrix)
        with mock.patch.dict(os.environ, {SWITCH: "auto"}):
            reference = run_reference(self.matrix, _WANTED, settings=ChebDavSettings())
        device_values = np.sort(cp.asnumpy(device.eigenvalues))[:occupied]
        reference_values = np.sort(np.asarray(reference.eigenvalues))[:occupied]
        # both hold every level of the lowest ones (the members each solve missed differ by rounding)
        np.testing.assert_allclose(device_values, self.exact[:occupied], atol=2.0e-2)
        np.testing.assert_allclose(reference_values, self.exact[:occupied], atol=2.0e-2)

    def test_first_solve_without_missing_levels_is_unchanged(self):
        cp, _ = require_cupy()
        from parsec_python.Eigensolvers import chebdav_completion

        matrix, _ = _model(noise=1.0e-3)
        off, _ = self._solve("off", matrix)
        # (the probe alone, forced: a probe that finds nothing returns the first solve as it is)
        with mock.patch.object(chebdav_completion, "completion_wanted", return_value=True):
            probed, operator = self._solve("auto", matrix)
        self.assertEqual(operator.timing_stats.chebdav_completion_probes, 1)
        self.assertEqual(operator.timing_stats.chebdav_completion_levels, 0)
        np.testing.assert_array_equal(cp.asnumpy(probed.eigenvalues), cp.asnumpy(off.eigenvalues))
        np.testing.assert_array_equal(cp.asnumpy(probed.vectors), cp.asnumpy(off.vectors))


if __name__ == "__main__":
    unittest.main()
