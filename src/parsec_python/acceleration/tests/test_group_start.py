"""The start of a sector whose basis several GPUs of one process share (``PARSEC_ATOMIC_START_DEVICE_GROUPS``).

The switch runs on the host; the first solves need a CUDA device (one GPU named twice stands for a group of GPUs).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from parsec_python.Eigensolvers.chebff import ChebFFSettings
from parsec_python.acceleration.Eigensolvers import group_start

_NAMES = ("PARSEC_ATOMIC_START", "PARSEC_ATOMIC_START_CYCLES", "PARSEC_ATOMIC_START_MIN_SIZE",
          "PARSEC_ATOMIC_START_DEVICE_GROUPS", "PARSEC_FORTRAN_NUMERICS")


def _cuda() -> bool:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            return False
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


class _Clean:
    """The environment without the switches of the start, then ``environment``."""

    def __init__(self, **environment):
        self.environment = environment
        self.patcher = patch.dict(os.environ)

    def __enter__(self):
        self.patcher.start()
        for name in _NAMES:
            os.environ.pop(name, None)
        os.environ.update(self.environment)

    def __exit__(self, *exc):
        self.patcher.stop()


class SwitchTests(unittest.TestCase):
    def test_values(self):
        with _Clean():
            self.assertEqual(group_start.device_group_start_setting(), "auto")
            self.assertTrue(group_start.device_group_start_requested())
        for value, expected in ((" OFF ", "off"), ("auto", "auto"), ("", "auto"), (" Group", "group")):
            with _Clean(PARSEC_ATOMIC_START_DEVICE_GROUPS=value):
                self.assertEqual(group_start.device_group_start_setting(), expected)
        for value in ("on", "1", "all"):
            with _Clean(PARSEC_ATOMIC_START_DEVICE_GROUPS=value), self.assertRaises(ValueError):
                group_start.device_group_start_setting()

    def test_only_under_auto_of_both(self):
        # ``on`` keeps its own start of a shared basis (group_atomic_start), ``off`` none; Fortran numerics are off
        for environment, expected in (({}, True), ({"PARSEC_ATOMIC_START_DEVICE_GROUPS": "off"}, False),
                                      ({"PARSEC_ATOMIC_START_DEVICE_GROUPS": "group"}, True),
                                      ({"PARSEC_ATOMIC_START": "on"}, False), ({"PARSEC_ATOMIC_START": "off"}, False),
                                      ({"PARSEC_FORTRAN_NUMERICS": "on"}, False)):
            with _Clean(**environment):
                self.assertEqual(group_start.device_group_start_requested(), expected, environment)

    def test_the_preparation_refuses_an_unknown_value(self):
        from parsec_python.acceleration.Eigensolvers.atomic_start import atomic_start_source

        with _Clean(PARSEC_ATOMIC_START_DEVICE_GROUPS="yes"), self.assertRaises(ValueError):
            atomic_start_source(object())


class _Source:
    """The block source of a sector and the decision of the gate on it (``_SectorBlocks``)."""

    def __init__(self, block, found=True, staged=True, count=None):
        self.block, self.found, self.staged, self.count = block, found, staged, count

    def __call__(self, wanted):
        return self.block

    def gated(self):
        from types import SimpleNamespace

        if not self.staged:
            return self.found, None
        return self.found, SimpleNamespace(count=int(self.block.shape[1] if self.count is None else self.count))

    def regrown(self):
        return False, None


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class GroupTests(unittest.TestCase):
    """A sector basis that the GPUs of one process share takes a start where the gate decided that it takes one."""

    def _solve(self, operator, devices, environment, source, states=40):
        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.Eigensolvers.subspace import SubspaceSettings
        from parsec_python.acceleration.Eigensolvers import distributed_state
        from parsec_python.acceleration.Eigensolvers.eigval import CuPyEigvalSolver
        from parsec_python.acceleration.tests.test_ritz_handover import _ROUTE

        settings = EigvalSettings(
            initial_method="chebff", safety_buffer=0, chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=3),
            subspace=SubspaceSettings(polynomial_degree=8, degree_delta=1))
        environment = dict(_ROUTE, PARSEC_CUPY_EXCHANGE_CONCURRENT="0", **environment)
        if len(devices) > 1:
            environment["PARSEC_CUPY_DISTRIBUTED_STATE"] = "1"
        first = []
        original = distributed_state._run_distributed_chebff

        def recorded(*args, **kwargs):
            result = original(*args, **kwargs)
            first.append(result)
            return result

        with _Clean(**environment), patch.object(distributed_state, "_run_distributed_chebff", recorded):
            operator.distributed_filter_devices = devices
            operator.atomic_start = source
            solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                      compute_subspace_residuals=False)
            result = solver.solve(states)
        return result, first

    def test_auto_takes_the_start_of_the_group_where_the_gate_decided_it(self):
        import cupy as cp

        from parsec_python.acceleration.tests.test_ritz_handover import _operator

        rows, states = 600, 40
        operator = _operator(rows)
        dense = cp.asnumpy(operator @ cp.eye(rows, dtype=cp.float64, order="F"))
        values, vectors = np.linalg.eigh(0.5 * (dense + dense.T))
        block = sp.csc_matrix(vectors[:, :60] + 1e-3 * np.random.default_rng(6).normal(size=(rows, 60)))

        group = {"PARSEC_ATOMIC_START_DEVICE_GROUPS": "group"}
        # auto: the start of the first GPU written for the group (this source is no gated one: the start of its
        # block, as for a basis on one GPU); group: the start of the group where the gate decided it
        for environment in ({}, group):
            taken, first = self._solve(operator, (0, 0), environment, _Source(block))
            self.assertEqual(len(first), 1)
            self.assertTrue(first[0].atomic_filled)
            # the cycles of a filled start (PARSEC_ATOMIC_START_CYCLES), not the input's three
            self.assertLess(len(first[0].cycles), 3)
            np.testing.assert_allclose(np.asarray(taken.eigenvalues), values[:states], rtol=0, atol=1e-4)
            self.assertTrue(hasattr(taken.vectors, "group"))
        reference, first_ref = self._solve(operator, (0, 0), {"PARSEC_ATOMIC_START": "off"}, _Source(block))
        self.assertFalse(first_ref[0].atomic_filled)
        # off, a refused start (an open shell) and a sector the gate did not decide: the random vectors of before
        for environment, source in (({"PARSEC_ATOMIC_START_DEVICE_GROUPS": "off"}, _Source(block)),
                                    (group, _Source(block, staged=False)), (group, _Source(block, found=False))):
            random, first_random = self._solve(operator, (0, 0), environment, source)
            self.assertFalse(first_random[0].atomic_filled)
            self.assertEqual(len(first_random[0].cycles), 3)
            np.testing.assert_array_equal(np.asarray(random.eigenvalues), np.asarray(reference.eigenvalues))


    def test_a_sector_of_fewer_functions_than_states_leads_the_random_columns(self):
        import cupy as cp

        from parsec_python.acceleration.tests.test_ritz_handover import _operator

        rows, states = 600, 40
        operator = _operator(rows)
        dense = cp.asnumpy(operator @ cp.eye(rows, dtype=cp.float64, order="F"))
        values, vectors = np.linalg.eigh(0.5 * (dense + dense.T))
        result, first = self._solve(operator, (0, 0), {"PARSEC_ATOMIC_START_DEVICE_GROUPS": "group"},
                                    _Source(sp.csc_matrix(vectors[:, :24])))
        # the input's cycles, as from random vectors; seeded, so that a growth takes the start again
        self.assertTrue(first[0].atomic_filled)
        self.assertEqual(len(first[0].cycles), 3)
        self.assertEqual(operator.timing_stats.atomic_start_partial, 1)
        np.testing.assert_allclose(np.asarray(result.eigenvalues)[:20], values[:20], rtol=0, atol=1e-6)


def _two_cuda_devices() -> bool:
    try:
        import cupy as cp

        return _cuda() and int(cp.cuda.runtime.getDeviceCount()) >= 2
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(_two_cuda_devices(), "needs two CUDA devices")
class WriteAcrossDevicesTests(unittest.TestCase):
    """``DeviceAtomicStart.write_into`` for a target on another GPU than the start, on the non-blocking streams of
    sector threads on both GPUs: the columns of one GPU to the last bit, whatever spans they are written in."""

    def test_the_columns_of_another_gpu_are_those_of_one(self):
        import cupy as cp

        from parsec_python.acceleration.Eigensolvers import atomic_start as device

        rows, functions, width = 200_000, 64, 48
        rng = np.random.default_rng(7)
        columns = np.repeat(np.arange(functions), 400)
        entries = rng.standard_normal(functions * 400)
        block = sp.csc_matrix((entries, (rng.integers(0, rows, functions * 400), columns)), shape=(rows, functions))
        with cp.cuda.Device(0):
            transposed = device._unit_rows_transposed(cp, block, rows, functions)
            coefficients = cp.asarray(rng.standard_normal((int(transposed.shape[0]), width)))
            start = device.DeviceAtomicStart(values=np.zeros(width), transposed=transposed,
                                             coefficients=coefficients, count=width, seconds=0.0)
            reference = cp.empty((rows, width), dtype=cp.float64, order="F")
            start.write_into(reference, 0, 12345)
            cp.cuda.Device(0).synchronize()
            expected = cp.asnumpy(reference)
        # chunks of a few columns (many copies in flight), spans of the target as a group lays them out
        with patch.object(device, "_chunk_width", lambda *args, **kwargs: 5):
            for trial in range(3):
                with cp.cuda.Device(1):
                    target = cp.zeros((rows, width), dtype=cp.float64, order="F")
                    cp.cuda.Device(1).synchronize()
                    there = cp.cuda.Stream(non_blocking=True)
                with cp.cuda.Device(0):
                    home = cp.cuda.Stream(non_blocking=True)
                with cp.cuda.Device(0), home:
                    with cp.cuda.Device(1), there:
                        start.write_into(target[:, :17], 0, 12345)
                        start.write_into(target[:, 17:], 17, 12345)
                for index in (0, 1):
                    cp.cuda.Device(index).synchronize()
                with cp.cuda.Device(1):
                    np.testing.assert_array_equal(cp.asnumpy(target), expected, f"trial {trial}")


def _gpus() -> int:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available, cupy_device_count
        from parsec_python.acceleration.backends.native import native_available

        if not (cupy_available() and native_available()):
            return 0
        return int(cupy_device_count())
    except Exception:  # noqa: BLE001
        return 0


@unittest.skipUnless(_gpus() >= 2, "two CUDA devices and the native extension are needed")
class RunTests(unittest.TestCase):
    """Ge5 of Td on the GPUs of one process: its weighted sectors in the device pool take the starts of the gate."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from pathlib import Path

        from parsec_python.acceleration.tests.test_process_sector_placement import _ge5_problem

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.problem = _ge5_problem(Path(directory.name))

    def _run(self, placement, **extra):
        import warnings

        from parsec_python.acceleration import driver

        environment = {"PARSEC_CUPY_SECTOR_PLACEMENT": placement, "PARSEC_CUPY_DEVICES": "auto",
                       # the pool for these small sectors (they share their bases, below the least basis and the
                       # least gain of the pool), and the start for their small bases
                       "PARSEC_CUPY_DISTRIBUTED_STATE": "on", "PARSEC_CUPY_SECTOR_POOL_MIN_BYTES": "0",
                       "PARSEC_CUPY_SECTOR_POOL_MIN_GAIN": "0.05", "PARSEC_ATOMIC_START_MIN_SIZE": "0", **extra}
        with _Clean(**environment), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            system = driver.prepare_single_point(self.problem)
            result = driver.run_scf(system)
        self.assertTrue(result.converged)
        return result

    def test_the_pool_takes_the_starts_of_the_gate(self):
        cyclic = self._run("cyclic")
        if cyclic.backend_statistics.atomic_start_solves == 0:
            self.skipTest(f"the gate kept the random start: {cyclic.backend_statistics.atomic_start_refusal}")
        pooled = self._run("size")
        placement = dict(pooled.backend.details)["orbital_sector_placement"]
        self.assertIn("device pool", placement)
        # auto: the starts of the gate, the partial ones too (the sectors of Ge5 hold fewer functions than states)
        self.assertEqual(pooled.backend_statistics.atomic_start_solves, cyclic.backend_statistics.atomic_start_solves)
        self.assertAlmostEqual(pooled.energies.total, cyclic.energies.total, delta=1e-7)
        # group: a start of the group where its Ritz step keeps as many pairs as the gate's, random vectors otherwise
        grouped = self._run("size", PARSEC_ATOMIC_START_DEVICE_GROUPS="group")
        self.assertGreater(grouped.backend_statistics.atomic_start_solves, 0)
        self.assertLessEqual(grouped.backend_statistics.atomic_start_solves,
                             cyclic.backend_statistics.atomic_start_solves)
        self.assertAlmostEqual(grouped.energies.total, cyclic.energies.total, delta=1e-7)
        # off: the pool from random vectors, as before
        random = self._run("size", PARSEC_ATOMIC_START_DEVICE_GROUPS="off")
        self.assertEqual(random.backend_statistics.atomic_start_solves, 0)
        self.assertAlmostEqual(random.energies.total, cyclic.energies.total, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
