"""The CUDA contexts of the GPUs of one process on a thread beside its preparation.

``acceleration/context_overlap.py``.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from parsec_python.acceleration import context_overlap


class _Driver:
    made = []

    def __init__(self):
        self.library = object()

    def start(self):
        return True

    def create(self, cp, device):
        _Driver.made.append(int(device))
        return True


class StartTests(unittest.TestCase):
    def _start(self, devices, environment=None, **options):
        with patch.dict(os.environ), patch.object(context_overlap, "_devices", lambda environ: devices):
            for name in ("PARSEC_OVERLAP_CUDA_CONTEXTS", "PARSEC_CUDA_CONTEXT_CREATION"):
                os.environ.pop(name, None)
            os.environ.update(environment or {})
            return context_overlap.ContextOverlap.start(**options)

    def test_no_thread_for_one_gpu_a_cpu_run_or_the_former_route(self):
        self.assertIsNone(self._start((0,)))
        self.assertIsNone(self._start(None))
        self.assertIsNone(self._start((0, 1), device="cpu"))
        self.assertIsNone(self._start((0, 1), backend="native"))
        self.assertIsNone(self._start((0, 1), {"PARSEC_OVERLAP_CUDA_CONTEXTS": "0"}))
        self.assertIsNone(self._start((0, 1), {"PARSEC_CUDA_CONTEXT_CREATION": "runtime"}))

    def test_the_thread_creates_the_context_of_every_gpu_through_the_driver(self):
        from parsec_python.acceleration.benchmarks import mpi_full_scf

        _Driver.made = []
        fake_cupy = SimpleNamespace()
        with patch.object(mpi_full_scf, "_DriverContexts", _Driver), patch.dict(sys.modules, {"cupy": fake_cupy}):
            overlap = self._start((0, 1, 2))
            self.assertIsNotNone(overlap)
            overlap.join()
        self.assertIsNone(overlap.error)
        self.assertEqual(overlap.created, [0, 1, 2])
        self.assertEqual(_Driver.made, [0, 1, 2])

    def test_the_devices_that_the_variable_names(self):
        with patch("parsec_python.acceleration.backends.cupy.cupy_available", lambda: True), \
                patch("parsec_python.acceleration.backends.cupy.cupy_device_count", lambda: 4):
            self.assertEqual(context_overlap._devices({}), (0, 1, 2, 3))
            self.assertEqual(context_overlap._devices({"PARSEC_CUPY_DEVICES": "auto"}), (0, 1, 2, 3))
            self.assertEqual(context_overlap._devices({"PARSEC_CUPY_DEVICES": "0,2"}), (0, 2))
            self.assertIsNone(context_overlap._devices({"PARSEC_CUPY_DEVICES": "0,x"}))
            self.assertIsNone(context_overlap._devices({"PARSEC_CUPY_DEVICES": "1,1"}))


if __name__ == "__main__":
    unittest.main()
