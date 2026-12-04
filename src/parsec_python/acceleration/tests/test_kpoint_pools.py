"""The k-point pools of an MPI run reproduce the one-process solver.

The ranks are threads here (:mod:`.thread_mpi`, the collectives of MPI on host arrays, in a process of
:mod:`.pool_check` with a single-threaded BLAS) and the device code runs on the host (``numpy-device``),
so the checks run without MPI or a GPU:

* the eigensolver of a basis shared by columns (:func:`..Eigensolvers.chebff_columns.solve_column_eigval`)
  gives the eigenvalues and residuals of the one-device solver to round-off, on 1, 2 and 3 ranks, with
  exchanges in many rounds, through a first solve and SUBSPACE steps, and for a converged first solve;
* the pools (:func:`..SCF.kpoint_pools.plan_pools`, :func:`..SCF.kpoint_pools.plan_pools_by_size` for tasks
  of different sizes) are balanced and fit the memory of the devices and of the nodes;
* the scalar and the collinear-spin k-point SCF on pools of one and of several ranks give the energy,
  eigenvalues and density of the one-process run, and so do the sectors of the k-points
  (:mod:`..SCF.kpoint_sectors`) as the tasks of the pools.

The same solver under MPI with CuPy runs in the diamond cases of examples/3d_diamond_benchmark/run_mpi_kpoints.py.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from parsec_python.acceleration.Eigensolvers.chebff_columns import ColumnLayout, requested_spans
from parsec_python.acceleration.SCF.kpoint_pools import plan_pools, pool_memory_bytes

_SRC = Path(__file__).resolve().parents[3]


@functools.lru_cache(maxsize=None)
def _check(*arguments: str) -> dict:
    """The ``RESULT`` of a :mod:`.pool_check` run (a process of its own: single-threaded BLAS)."""
    environment = {
        **os.environ,
        "PYTHONPATH": f"{_SRC}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        # one BLAS thread: the package imports NumPy before pool_check runs (see thread_mpi.run_ranks)
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    process = subprocess.run(
        [sys.executable, "-m", "parsec_python.acceleration.tests.pool_check", *arguments],
        capture_output=True, text=True, env=environment, timeout=1500,
    )
    for line in process.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise AssertionError(
        f"no result (exit {process.returncode})\nstdout:\n{process.stdout[-1500:]}\nstderr:\n{process.stderr[-3000:]}"
    )


class ColumnLayoutTests(unittest.TestCase):
    def test_every_column_once_and_both_degree_parts_shared(self) -> None:
        for columns, block, size in ((26, 6, 3), (36, 6, 4), (7, 6, 2), (1042, 6, 16), (5, 6, 1)):
            with self.subTest(columns=columns, block=block, size=size):
                layout = ColumnLayout(columns, block, size)
                held = np.concatenate([layout.global_columns(rank) for rank in range(size)])
                np.testing.assert_array_equal(np.sort(held), np.arange(columns))
                split = ((columns // block + 1) // 2) * block
                for part in ((0, split), (split, columns)):
                    counts = [
                        int(np.count_nonzero((layout.global_columns(r) >= part[0]) & (layout.global_columns(r) < part[1])))
                        for r in range(size)
                    ]
                    self.assertLessEqual(max(counts) - min(counts), 1)
                for rank in range(size):
                    local = 0
                    for first, offset, count in layout.spans(rank):
                        self.assertEqual(offset, local)
                        local += count
                    self.assertEqual(local, layout.widths[rank])

    def test_requested_spans_cut_the_buffer_columns(self) -> None:
        layout = ColumnLayout(26, 6, 3)
        kept = []
        for rank in range(3):
            for first, _, count in requested_spans(layout, rank, 20):
                kept.extend(range(first, first + count))
        self.assertEqual(sorted(kept), list(range(20)))


class ColumnEigensolverTests(unittest.TestCase):
    def _assert(self, report: dict, sizes) -> None:
        for size in sizes:
            with self.subTest(ranks=size):
                entry = report[str(size)]
                self.assertTrue(entry["ranks_equal"])  # every rank of a pool has the same numbers, bit for bit
                self.assertLess(entry["value_error"], 1.0e-11)
                self.assertLess(entry["norm_error"], 1.0e-11)

    def test_first_solve_and_subspace_steps_match_the_one_device_solver(self) -> None:
        self._assert(_check("eigensolver", "chebff", "1,2,3", "4", "route=rows"), (1, 2, 3))

    def test_exchanges_in_many_rounds(self) -> None:
        # rounds of 3 rows per rank: every move goes in hundreds of Alltoallv
        self._assert(_check("eigensolver", "chebff", "3", "2", str(16 * 36 * 3), "route=rows"), (3,))

    def test_smart_subspace_bound(self) -> None:
        self._assert(_check("eigensolver", "chebff-smart", "1,3", "4", "route=rows"), (1, 3))

    def test_converged_first_solve(self) -> None:
        self._assert(_check("eigensolver", "chebdav", "2", "2", "route=rows"), (2,))

    # The block route (PARSEC_KPOINT_RITZ=block): one share of the basis, the same numbers to round-off.
    def test_block_route_first_solve_and_subspace_steps(self) -> None:
        self._assert(_check("eigensolver", "chebff", "1,2,3", "4", "route=block"), (1, 2, 3))

    def test_block_route_exchanges_in_many_rounds(self) -> None:
        # rounds of 3 columns per rank: every move goes in many Alltoallv, the row block in place
        self._assert(_check("eigensolver", "chebff", "3", "2", str(16 * 3 * 2000), "route=block"), (3,))

    def test_block_route_smart_subspace_bound(self) -> None:
        self._assert(_check("eigensolver", "chebff-smart", "1,3", "4", "route=block"), (1, 3))

    def test_block_route_converged_first_solve(self) -> None:
        self._assert(_check("eigensolver", "chebdav", "2", "2", "route=block"), (2,))

    def test_start_from_the_vectors_of_a_smaller_basis(self) -> None:
        # PARSEC_KPOINT_SECTOR_WARM_GROWTH on the pools: the former basis laid out over the ranks as the leading
        # columns of the new one gives the one-device solver's start (which moves the levels from a random one)
        for route in ("rows", "block"):
            report = _check("start", "1,2,3", f"route={route}")
            self._assert(report, (1, 2, 3))
            self.assertGreater(report["moved"], 1.0e-10)


def _diamond(dimension: int, working: int):
    """The memory of a diamond cell of ``dimension`` points and ``working`` states (18 points per edge)."""
    return lambda tasks, ranks, resident=None: pool_memory_bytes(dimension, working, tasks, ranks, 6, resident=resident)


class ProjectorBuildTests(unittest.TestCase):
    def test_atoms_dealt_over_the_pool_give_the_whole_build(self) -> None:
        for result in _check("projectors", "2")["ranks"]:
            self.assertEqual(result["error"], 0.0)
            self.assertTrue(result["labels"])
            self.assertTrue(result["signs"])
            # the ranks of the pool decide together whether they build (one of them lacking the projectors)
            self.assertEqual(result["any"], [True, False])

    def test_the_spin_orbit_pairs_dealt_over_the_pool_give_the_whole_build(self) -> None:
        report = _check("spin_orbit_projectors", "2")
        self.assertEqual(report["atoms"], [0, 1])
        for result in report["ranks"]:
            self.assertTrue(result["same"])
            self.assertEqual(result["atoms"], [0, 1])


class PoolPlanTests(unittest.TestCase):
    """The plans of the rows route (three shares of a basis in a Rayleigh-Ritz pass), with the filter chunk of
    64 columns these numbers were set for (the pools take 32 by default)."""

    usable = 0.9 * 80e9  # an A100 of 80 GB

    def setUp(self) -> None:
        from unittest.mock import patch

        guard = patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": "rows", "PARSEC_SPINOR_FILTER_COLUMNS": "64"})
        guard.start()
        self.addCleanup(guard.stop)

    def test_balance_then_more_pools(self) -> None:
        free = lambda tasks, ranks, resident=None: 0  # noqa: E731 - memory no object
        self.assertEqual(plan_pools(4, 16, free, 1.0).pools, 4)  # 4 pools of 4 ranks, one k-point each
        self.assertEqual(plan_pools(4, 4, free, 1.0).pools, 4)
        self.assertEqual(plan_pools(10, 16, free, 1.0).pools, 2)  # 5 tasks on 8 ranks beats 3 on 4
        self.assertEqual(plan_pools(1, 16, free, 1.0).pools, 1)
        self.assertEqual(plan_pools(8, 3, free, 1.0).pools, 1)
        plan = plan_pools(4, 6, free, 1.0)
        self.assertEqual(sum(plan.sizes), 6)
        self.assertFalse(plan.host_storage)
        self.assertEqual(sorted(t for pool in range(plan.pools) for t in plan.tasks_of_pool(pool)), [0, 1, 2, 3])
        self.assertEqual([plan.pool_of_rank(rank) for rank in range(6)], sorted(plan.pool_of_rank(r) for r in range(6)))

    def test_memory_takes_fewer_pools(self) -> None:
        n5, n6 = _diamond(729_000, 2018), _diamond(1_259_712, 3468)
        self.assertEqual(plan_pools(4, 16, n5, self.usable).pools, 4)
        # n = 6 on 16 A100: a pool of four ranks per k-point (69 GB of the 72 the rule allows)
        plan = plan_pools(4, 16, n6, self.usable)
        self.assertEqual((plan.pools, plan.host_storage), (4, False))
        self.assertLess(plan.bytes_per_rank, self.usable)
        self.assertEqual(plan_pools(4, 16, n6, self.usable, requested=1).pools, 1)
        with self.assertRaises(MemoryError):  # four pools of n = 6 do not fit 40 GB GPUs
            plan_pools(4, 16, n6, 0.9 * 40e9, requested=4, limit=40e9)
        # on GPUs of 72 GB four pools of n = 6 (69 GB) are left out, and run when asked for
        self.assertEqual(plan_pools(4, 16, n6, 0.9 * 72e9).pools, 2)
        self.assertEqual(plan_pools(4, 16, n6, 0.9 * 72e9, requested=4, limit=72e9).pools, 4)
        # the chunk of 32 columns, the default, leaves them room there
        from unittest.mock import patch

        with patch.dict(os.environ, {"PARSEC_SPINOR_FILTER_COLUMNS": ""}):
            self.assertEqual(plan_pools(4, 16, n6, 0.9 * 72e9).pools, 4)
        with self.assertRaises(ValueError):
            plan_pools(4, 16, n6, self.usable, requested=5)

    def test_idle_subspaces_on_the_host_where_the_device_cannot_hold_them(self) -> None:
        n7 = _diamond(2_000_376, 5500)
        plan = plan_pools(4, 16, n7, self.usable)  # n = 7 on 16 A100: one pool, two subspaces on the host
        self.assertEqual((plan.pools, plan.host_storage, plan.resident), (1, True, 2))
        self.assertLess(plan.bytes_per_rank, self.usable)
        with self.assertRaises(MemoryError):
            plan_pools(4, 16, n7, self.usable, storage="device")
        self.assertTrue(plan_pools(4, 16, _diamond(729_000, 2018), self.usable, storage="host", requested=1).host_storage)
        with self.assertRaises(MemoryError):  # n = 8 does not fit 16 A100 in any way
            plan_pools(4, 16, _diamond(2_985_984, 8198), self.usable)


class BlockPoolPlanTests(unittest.TestCase):
    """The plans of the block route (PARSEC_KPOINT_RITZ=block): one share of the basis in hand."""

    usable = 0.9 * 80e9

    def setUp(self) -> None:
        from unittest.mock import patch

        guard = patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": "block"})
        guard.start()
        self.addCleanup(guard.stop)

    def test_one_share_lets_more_pools_fit(self) -> None:
        n6, n7 = _diamond(1_259_712, 3468), _diamond(2_000_376, 5500)
        with unittest.mock.patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": "rows"}):
            rows_n6 = plan_pools(4, 16, n6, self.usable)
            rows_n7 = plan_pools(4, 16, n7, self.usable)
        block_n6 = plan_pools(4, 16, n6, self.usable)
        self.assertEqual(block_n6.pools, rows_n6.pools)
        self.assertLess(block_n6.bytes_per_rank, 0.6 * rows_n6.bytes_per_rank)
        # n = 7 on 16 A100: a pool of four ranks (one node) per k-point instead of one pool of 16 ranks
        self.assertEqual((rows_n7.pools, rows_n7.host_storage), (1, True))
        block_n7 = plan_pools(4, 16, n7, self.usable)
        self.assertEqual((block_n7.pools, block_n7.host_storage), (4, False))
        self.assertLess(block_n7.bytes_per_rank, self.usable)


class AutoRouteTests(unittest.TestCase):
    """PARSEC_KPOINT_RITZ=auto: the block route where the rows route needs most of a device or plans worse."""

    usable = 0.9 * 80e9

    @staticmethod
    def _plans(dimension: int, working: int, usable: float):
        from parsec_python.acceleration.SCF.kpoint_pools import choose_route

        def plan(route):
            model = lambda tasks, ranks, resident=None: pool_memory_bytes(  # noqa: E731
                dimension, working, tasks, ranks, 6, resident=resident, route=route)
            return plan_pools(4, 16, model, usable)

        try:
            rows = plan("rows")
        except MemoryError:
            rows = None
        block = plan("block")
        return rows, block, choose_route(rows, block, usable)

    def test_the_route_of_each_size(self) -> None:
        # n = 5: rows fits a third of the device in four pools and was the faster (60.7 against 64.2 s)
        rows, block, route = self._plans(729_000, 2018, self.usable)
        self.assertEqual((rows.pools, block.pools, route), (4, 4, "rows"))
        # n = 6: the same plan, rows near the whole device -> block (205 against 215 s)
        rows, block, route = self._plans(1_259_712, 3468, self.usable)
        self.assertEqual((rows.pools, block.pools, route), (4, 4, "block"))
        self.assertGreater(rows.bytes_per_rank, 0.5 * self.usable)
        # n = 7: rows in one pool with subspaces on the host, block in four pools -> block (621 against 860 s)
        rows, block, route = self._plans(2_000_376, 5500, self.usable)
        self.assertEqual((rows.pools, rows.host_storage, block.pools, route), (1, True, 4, "block"))
        # n = 8: only the block route fits
        rows, block, route = self._plans(2_985_984, 8198, self.usable)
        self.assertIsNone(rows)
        self.assertEqual(route, "block")

    def test_the_setting(self) -> None:
        from unittest.mock import patch

        from parsec_python.acceleration.Eigensolvers.chebff_columns import kpoint_ritz_route

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PARSEC_KPOINT_RITZ", None)
            self.assertEqual(kpoint_ritz_route(), "auto")
        for value in ("rows", "block", "auto"):
            with patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": value}):
                self.assertEqual(kpoint_ritz_route(), value)
        with patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": "inplace"}):
            with self.assertRaises(ValueError):
                kpoint_ritz_route()


class SizePlanTests(unittest.TestCase):
    """Tasks of different sizes (the sectors of the k-points) planned by their sizes."""

    usable = 0.9 * 80e9

    def setUp(self) -> None:
        from unittest.mock import patch

        guard = patch.dict(os.environ, {"PARSEC_KPOINT_RITZ": "block", "PARSEC_SPINOR_FILTER_COLUMNS": ""})
        guard.start()
        self.addCleanup(guard.stop)

    def test_tasks_of_one_size_take_the_bytes_of_the_round_robin_plan(self) -> None:
        from parsec_python.acceleration.SCF.kpoint_pools import pool_task_bytes

        for route in ("block", "rows"):
            for ranks in (1, 2, 3):
                for count in (1, 2, 4):
                    for resident in range(1, count + 1):
                        uniform = pool_memory_bytes(1_000_000, 2000, count, ranks, 1, resident=resident, route=route)
                        device, host = pool_task_bytes([(1_000_000, 2000)] * count, ranks, 1, resident=resident, route=route)
                        self.assertEqual(device, uniform)
                        share = 1_000_000 * max(ColumnLayout(2000, 1, ranks).widths if ranks > 1 else [2000]) * 16
                        self.assertEqual(host, (count - resident) * share if resident < count else 0)

    def test_large_sectors_get_pools_of_their_own(self) -> None:
        from parsec_python.acceleration.SCF.kpoint_pools import plan_pools_by_size, pool_task_bytes

        # the 32 sectors of diamond 9 x 9 x 9 with a 2 x 2 x 2 mesh (162^3 points): rows and states + 6
        tasks = (
            [(1_062_882, 3805)] * 8 + [(531_522, 1909)] * 4 + [(531_360, 1909)] * 4
            + [(265_842, 961)] * 4 + [(265_680, 961)] * 12
        )
        bytes_of = lambda shapes, ranks, resident: pool_task_bytes(  # noqa: E731
            shapes, ranks, 1, resident=resident, grid_points=162**3
        )
        nodes = [rank // 4 for rank in range(16)]
        budget = {node: 0.8 * 200e9 for node in range(4)}
        plan = plan_pools_by_size(tasks, 16, bytes_of, self.usable, nodes=nodes, host_budget=budget)
        # eight pools of two ranks, one large sector each, every subspace on the device
        self.assertEqual((plan.pools, plan.sizes, plan.host_storage), (8, (2,) * 8, False))
        self.assertEqual(sorted(plan.tasks_of_pool(pool)[0] for pool in range(8)), list(range(8)))
        self.assertEqual(sorted(task for pool in range(8) for task in plan.tasks_of_pool(pool)), list(range(32)))
        self.assertLess(plan.bytes_per_rank, self.usable)
        self.assertAlmostEqual(plan.balance, (8 + 8 / 8 + 16 / 64) / 16, delta=1.0e-3)
        self.assertFalse(any(plan.spills(pool) for pool in range(8)))
        # one large sector alone on a rank needs more than 90 % of the device: sixteen pools when asked for
        asked = plan_pools_by_size(
            tasks, 16, bytes_of, self.usable, requested=16, limit=80e9, nodes=nodes, host_budget=budget
        )
        self.assertEqual([len(asked.tasks_of_pool(pool)) for pool in range(8)], [1] * 8)
        self.assertGreater(asked.bytes_per_rank, self.usable)

    def test_the_host_memory_of_a_node_steers_the_plan(self) -> None:
        from parsec_python.acceleration.SCF.kpoint_pools import plan_pools_by_size

        def bytes_of(shapes, ranks, resident):  # a share of rows / ranks per task, the moving ones on the host
            shares = [rows / ranks for rows, _ in shapes]
            kept = len(shares) if resident is None else resident
            return sum(shares[:kept]), sum(shares[kept:])

        tasks = [(4, 1), (3, 1), (2, 1)]
        # one pool of both ranks keeps one subspace on the host (balance 9 / 2 / 4); two pools are worse
        plan = plan_pools_by_size(tasks, 2, bytes_of, 4.0)
        self.assertEqual((plan.pools, plan.host_storage, plan.residents), (1, True, (2,)))
        self.assertAlmostEqual(plan.balance, 1.125)
        self.assertEqual(plan.host_bytes_per_node, 2.0)  # 1 per rank, both ranks on one node
        self.assertEqual(plan_pools_by_size(tasks, 2, bytes_of, 4.0, nodes=[0, 0], host_budget={0: 2.0}).pools, 1)
        self.assertEqual(plan_pools_by_size(tasks, 2, bytes_of, 4.0, nodes=[0, 1], host_budget={0: 1.5, 1: 1.5}).pools, 1)
        with self.assertRaisesRegex(MemoryError, "on the host"):
            plan_pools_by_size(tasks, 2, bytes_of, 4.0, nodes=[0, 0], host_budget={0: 1.5})
        # a requested count is refused for the device only
        self.assertTrue(
            plan_pools_by_size(tasks, 2, bytes_of, 4.0, requested=1, nodes=[0, 0], host_budget={0: 1.5}).host_storage
        )
        with self.assertRaises(MemoryError):
            plan_pools_by_size(tasks, 2, bytes_of, 4.0, storage="device")

    def test_the_setting(self) -> None:
        from unittest.mock import patch

        from parsec_python.acceleration.SCF.kpoint_pools import assignment_mode

        with patch.dict(os.environ, {"PARSEC_KPOINT_POOL_ASSIGN": ""}):
            self.assertEqual(assignment_mode(), "auto")
        with patch.dict(os.environ, {"PARSEC_KPOINT_POOL_ASSIGN": "Cyclic"}):
            self.assertEqual(assignment_mode(), "cyclic")
        with patch.dict(os.environ, {"PARSEC_KPOINT_POOL_ASSIGN": "size"}):
            with self.assertRaises(ValueError):
                assignment_mode()

    def test_the_spinor_pools_setting(self) -> None:
        # PARSEC_MPI_SPINOR_POOLS: auto (the default) or off; another value is an error (checked when an MPI run starts)
        from unittest.mock import patch

        from parsec_python.acceleration.SCF.kpoint_pools import mpi_spinor_pools_setting

        with patch.dict(os.environ, {"PARSEC_MPI_SPINOR_POOLS": ""}):
            self.assertEqual(mpi_spinor_pools_setting(), "auto")
        with patch.dict(os.environ, {"PARSEC_MPI_SPINOR_POOLS": "OFF"}):
            self.assertEqual(mpi_spinor_pools_setting(), "off")
        with patch.dict(os.environ, {"PARSEC_MPI_SPINOR_POOLS": "rows"}):
            with self.assertRaises(ValueError):
                mpi_spinor_pools_setting()


class GeneralizedRitzTests(unittest.TestCase):
    def test_the_whitened_problem_and_its_audit(self) -> None:
        import scipy.linalg

        from parsec_python.acceleration.Eigensolvers.chebff_columns import _whitened_ritz, generalized_ritz_setting

        rng = np.random.default_rng(4)
        rows, count = 300, 12
        # a filtered basis: nearly orthogonal columns of lengths from 1 to 1e9
        basis = np.linalg.qr(rng.normal(size=(rows, count)) + 1j * rng.normal(size=(rows, count)))[0]
        basis = (basis + 1.0e-3 * rng.normal(size=(rows, count))) * np.logspace(0, 9, count)[None, :]
        hamiltonian = rng.normal(size=(rows, rows)) + 1j * rng.normal(size=(rows, rows))
        hamiltonian = hamiltonian + hamiltonian.conj().T
        overlap, projection = basis.conj().T @ basis, basis.conj().T @ hamiltonian @ basis
        values, coefficients = _whitened_ritz(np, np.tril(overlap), np.tril(projection))
        expected = scipy.linalg.eigh(projection, overlap, eigvals_only=True)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1.0e-10 * float(np.max(np.abs(expected))))
        np.testing.assert_allclose(coefficients.conj().T @ overlap @ coefficients, np.eye(count), atol=1.0e-9)
        # two columns along one direction: not taken (the Cholesky QR does that pass)
        dependent = basis.copy()
        dependent[:, 1] = dependent[:, 0] * 3.0 + 1.0e-12 * dependent[:, 2]
        overlap = dependent.conj().T @ dependent
        self.assertIsNone(_whitened_ritz(np, np.tril(overlap), np.tril(dependent.conj().T @ hamiltonian @ dependent)))
        with unittest.mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ": "off"}):
            self.assertEqual(generalized_ritz_setting(), "off")
        with unittest.mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ": "yes"}):
            with self.assertRaises(ValueError):
                generalized_ritz_setting()

    def _rows_route_solves(self, routes: str, refuse: bool = False, steps: int = 3):
        """A first solve and SUBSPACE steps of the rows route on a pool of one rank (PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES)."""
        import contextlib
        from types import SimpleNamespace

        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.acceleration.Eigensolvers import chebff_columns

        class Dense:
            def __init__(self, matrix):
                self.matrix, self.shape = matrix, matrix.shape

            def apply(self, block):
                return self.matrix @ block

        rng = np.random.default_rng(83)
        size = 300
        values = np.concatenate([np.linspace(-2.0, 0.0, 70), np.linspace(0.2, 30.0, size - 70)])
        q, _ = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
        operator = Dense((q * values) @ q.conj().T)
        group = chebff_columns.ColumnGroup(SimpleNamespace(rank=0, size=1), np, transport="host")
        settings = EigvalSettings(safety_buffer=8)
        patch = (unittest.mock.patch.object(chebff_columns, "_whitened_ritz", return_value=None)
                 if refuse else contextlib.nullcontext())
        results = []
        with unittest.mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": routes}), patch:
            result = chebff_columns.solve_column_eigval(operator, 40, settings=settings, group=group, xp=np, route="rows")
            results.append(result)
            for _ in range(steps):
                operator.matrix = operator.matrix + 1.0e-3 * np.diag(np.sin(np.arange(size)))
                result = chebff_columns.solve_column_eigval(
                    operator, 40, settings=settings, group=group, state=result.state, xp=np, route="rows"
                )
                results.append(result)
        return results

    def test_the_rows_route_takes_the_generalized_step(self) -> None:
        former = self._rows_route_solves("block")
        new = self._rows_route_solves("all")
        for old, current in zip(former, new):
            np.testing.assert_allclose(current.eigenvalues, old.eigenvalues, rtol=0.0, atol=1.0e-12)
            np.testing.assert_allclose(current.residual_norms, old.residual_norms, rtol=0.0, atol=1.0e-12)
            self.assertNotIn("generalized_ritz_passes", old.stats)
        for current in new[1:]:
            self.assertEqual(current.stats.get("generalized_ritz_passes"), 1.0)
            self.assertNotIn("orthonormalize_seconds", current.stats)
        # a pass the audit refuses is the pass of before, bit for bit
        refused = self._rows_route_solves("all", refuse=True)
        for old, current in zip(former, refused):
            np.testing.assert_array_equal(current.eigenvalues, old.eigenvalues)
            np.testing.assert_array_equal(current.vectors, old.vectors)
        self.assertEqual(refused[-1].stats.get("generalized_ritz_fallbacks"), 1.0)


class ResidualKernelTests(unittest.TestCase):
    def test_the_device_reduction_gives_the_host_sums(self) -> None:
        from parsec_python.acceleration.backends.cupy import cupy_available
        from parsec_python.acceleration.Eigensolvers.chebff_columns import _residual_squares

        if not cupy_available():
            self.skipTest("CUDA runtime is unavailable")
        import cupy as cp

        rng = np.random.default_rng(6)
        applied = rng.normal(size=(5000, 7)) + 1j * rng.normal(size=(5000, 7))
        block = rng.normal(size=(5000, 7)) + 1j * rng.normal(size=(5000, 7))
        levels = rng.normal(size=7)
        host = _residual_squares(np, applied, block, levels)
        device = _residual_squares(cp, cp.asarray(applied), cp.asarray(block), cp.asarray(levels))
        np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1.0e-13, atol=0.0)


class SpillLayoutTests(unittest.TestCase):
    def test_a_column_major_basis_goes_to_the_host_without_a_row_major_copy(self) -> None:
        # the copy to the host asks for row-major data: a column-major basis is given as its transpose
        from parsec_python.acceleration.SCF.kpoint_pools import _column_major, _download

        seen = []

        class Backend:
            def asnumpy(self, array):
                seen.append(bool(array.flags.c_contiguous))
                return np.array(array, copy=True)

        rng = np.random.default_rng(1)
        basis = np.asfortranarray(rng.normal(size=(40, 7)) + 1j * rng.normal(size=(40, 7)))
        host = _download(Backend(), basis)
        np.testing.assert_array_equal(host, basis)
        self.assertTrue(_column_major(host))
        rows = np.ascontiguousarray(basis)
        np.testing.assert_array_equal(_download(Backend(), rows), rows)
        self.assertEqual(seen, [True, True])


class PooledSCFTests(unittest.TestCase):
    def _check(self, name: str, ranks: int, pools: int, tolerance: float, route: str = "rows") -> None:
        report = _check("scf", name, str(ranks), str(pools), f"route={route}")
        serial = report["serial"]
        for result in report["pooled"]:
            self.assertTrue(result["converged"])
            self.assertEqual(result["iterations"], serial["iterations"])
            self.assertAlmostEqual(result["energy"], serial["energy"], delta=tolerance)
            self.assertAlmostEqual(result["fermi"], serial["fermi"], delta=tolerance)
        for result in report["pooled"][1:]:  # the replicated drivers agree bit for bit
            self.assertEqual(result["energy"], report["pooled"][0]["energy"])
            self.assertEqual(result["density"], report["pooled"][0]["density"])
        np.testing.assert_allclose(report["pooled"][0]["density"], serial["density"], atol=100 * tolerance)

    def test_scalar_pools_of_one_rank_give_the_one_process_numbers(self) -> None:
        # four k-points on three ranks: pools of one rank, one of them with two k-points
        self._check("scalar", ranks=3, pools=3, tolerance=1.0e-9)

    def test_scalar_one_pool_shares_every_basis(self) -> None:
        self._check("scalar", ranks=3, pools=1, tolerance=1.0e-8)

    def test_spin_two_pools_of_two_ranks(self) -> None:
        self._check("spin_polarized", ranks=4, pools=2, tolerance=1.0e-8)

    def test_block_route_scalar_one_pool_shares_every_basis(self) -> None:
        self._check("scalar", ranks=3, pools=1, tolerance=1.0e-8, route="block")

    def test_block_route_scalar_pools_of_one_rank(self) -> None:
        self._check("scalar", ranks=3, pools=3, tolerance=1.0e-9, route="block")

    def test_block_route_spin_two_pools_of_two_ranks(self) -> None:
        self._check("spin_polarized", ranks=4, pools=2, tolerance=1.0e-8, route="block")

    def test_sectors_of_the_k_points_on_pools(self) -> None:
        # the 56 sectors of the eight k-points of the silicon cube as the tasks of three pools of one rank and of
        # one pool of two ranks (every basis shared by columns), planned by their sizes and round-robin
        for ranks, pools, assign in ((3, 3, "auto"), (2, 1, "auto"), (3, 3, "cyclic")):
            report = _check("sectors", str(ranks), str(pools), f"assign={assign}")
            serial = report["serial"]
            self.assertGreater(serial["tasks"], 8.0)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertEqual(result["tasks"], serial["tasks"])
                self.assertEqual(result["iterations"], serial["iterations"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-8)
            for result in report["pooled"][1:]:
                self.assertEqual(result["energy"], report["pooled"][0]["energy"])

    def test_forces_on_pools(self) -> None:
        # the nonlocal forces summed by the ranks of the pools over their columns: the k-points whole and in the
        # sectors of their little groups, pools of one rank and one pool of several ranks
        for sectors, layouts in (("off", ((2, 2), (3, 1))), ("auto", ((3, 3), (2, 1)))):
            for ranks, pools in layouts:
                report = _check("forces", str(ranks), str(pools), sectors)
                serial = report["serial"]
                self.assertEqual(serial["tasks"] > 2.0, sectors == "auto")
                self.assertGreater(float(np.max(np.abs(serial["forces"]))), 1.0e-3)
                for result in report["pooled"]:
                    self.assertTrue(result["converged"])
                    self.assertEqual(result["tasks"], serial["tasks"])
                    self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-8)
                    np.testing.assert_allclose(result["forces"], serial["forces"], rtol=0, atol=1.0e-8)
                for result in report["pooled"][1:]:  # the replicated drivers agree bit for bit
                    self.assertEqual(result["forces"], report["pooled"][0]["forces"])

    def test_spinor_drivers_on_pools(self) -> None:
        # the spin-orbit loops (also with collinear spin) and the non-collinear loop of two Au atoms at two k-points with
        # their spinors on the pools (PARSEC_MPI_SPINOR_POOLS=auto): the energy, the nonlocal force summed by the ranks
        # over their columns and the moments of the states placed by their columns, against one process; one pool of
        # several ranks and pools of one rank
        for name, ranks, pools, forces in (
            ("soc", 2, 1, "forces"),
            ("soc", 2, 2, "forces"),
            ("soc_spin_polarized", 3, 1, "forces"),
            ("noncollinear", 3, 2, "forces"),
            ("noncollinear", 2, 1, "none"),
            # (three pools asked for two tasks: cut to two with a NOTE, as the row-distributed solver ignored the count)
            ("soc", 3, 3, "none"),
        ):
            report = _check("spinor", name, str(ranks), str(pools), forces)
            serial = report["serial"]
            self.assertEqual(report["solvers"], ["MPIPoolKPointSolver"])
            # the projectors of a k-point built by the ranks of its pool together (the two atoms dealt where the pool has
            # two ranks; whole in a pool of one rank or of more ranks than atoms)
            made = min(pools, 2)  # (pools of the two k-points)
            self.assertTrue(report["pool_builds"])
            self.assertLessEqual(set(report["pool_builds"]), {ranks // made, -(-ranks // made)}, (name, ranks, pools))
            self.assertTrue(serial["converged"])
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertEqual(result["iterations"], serial["iterations"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-9)
                # (the moments of the states of a Kramers pair at Gamma depend on the basis of the pair: their sum)
                self.assertAlmostEqual(sum(result["moments"]), sum(serial["moments"]), delta=1.0e-9)
                self.assertEqual(len(result["moments"]), len(serial["moments"]))
                if forces == "forces":
                    self.assertGreater(float(np.max(np.abs(serial["forces"]))), 1.0e-2)
                    np.testing.assert_allclose(result["forces"], serial["forces"], rtol=0, atol=1.0e-9)
                else:
                    self.assertIsNone(result["forces"])
            for result in report["pooled"][1:]:  # the replicated drivers agree bit for bit
                self.assertEqual(result["energy"], report["pooled"][0]["energy"])
                self.assertEqual(result["forces"], report["pooled"][0]["forces"])

    def test_fortran_spinor_forces_on_pools(self) -> None:
        # the forces of the Fortran-derived routines (Forces.spin_orbit_fortran): the Kleinman-Bylander and spin-orbit
        # terms summed by the ranks over their columns in the last step (compute_forces "fortran") against those of
        # the spinors of every k-point that one process keeps; also with k-points of unequal weights (a mesh reduced by
        # its group), each force weighted by its own k-point's weight
        for name, ranks, pools, weights in (
            ("soc", 2, 1, "equal"),
            ("noncollinear", 3, 2, "equal"),
            ("noncollinear", 2, 1, "unequal"),
            ("soc_spin_polarized", 2, 1, "unequal"),
        ):
            report = _check("spinor", name, str(ranks), str(pools), "forces", "fortran", weights)
            serial = report["serial"]
            self.assertGreater(float(np.max(np.abs(serial["forces"]))), 1.0e-2)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-9)
                np.testing.assert_allclose(result["forces"], serial["forces"], rtol=0, atol=1.0e-9)

    def test_fortran_kpoint_forces_on_pools(self) -> None:
        # the forces of the Fortran-derived routines (Forces.periodic) of the scalar and the collinear spin k-point
        # loops: the nonlocal force summed by the ranks over their columns in the last step (compute_forces "fortran")
        # against the orbitals of every k-point that one process keeps; k-points of unequal weights, and the sectors of
        # the k-points as the tasks of the pools
        for name, ranks, pools, flags in (
            ("scalar", 2, 1, ()),
            ("spin_polarized", 3, 2, ()),
            ("spin_polarized", 2, 1, ("unequal",)),
            ("spin_polarized", 3, 3, ("sectors",)),
        ):
            report = _check("fortranforces", name, str(ranks), str(pools), *flags)
            serial = report["serial"]
            self.assertTrue(serial["converged"])
            self.assertGreater(float(np.max(np.abs(serial["forces"]))), 1.0e-2)
            self.assertEqual(serial["tasks"] > 2.0, "sectors" in flags)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertEqual(result["iterations"], serial["iterations"])
                self.assertEqual(result["tasks"], serial["tasks"])
                self.assertIsNotNone(result["nonlocal_forces"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-9)
                np.testing.assert_allclose(result["forces"], serial["forces"], rtol=0, atol=1.0e-9)
            for result in report["pooled"][1:]:  # the replicated drivers agree bit for bit
                self.assertEqual(result["forces"], report["pooled"][0]["forces"])

    def test_lda_plus_u_on_pools(self) -> None:
        # the k-point loops with LDA+U (an Ag cell, U = 4 eV, Gamma and X), scalar and spin-polarized: the occupation
        # matrices of the d shell summed by the ranks over their columns, against one process
        for spin, ranks, pools in (("scalar", 2, 1), ("spin", 3, 2)):
            report = _check("ldau", spin, str(ranks), str(pools))
            serial = report["serial"]
            self.assertTrue(serial["converged"])
            self.assertGreater(serial["hubbard_energy"], 0.1)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertEqual(result["iterations"], serial["iterations"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-9)
                self.assertAlmostEqual(result["hubbard_energy"], serial["hubbard_energy"], delta=1.0e-9)
            for result in report["pooled"][1:]:
                self.assertEqual(result["energy"], report["pooled"][0]["energy"])

    def test_spinor_sectors_on_pools(self) -> None:
        # the double-group sectors of the k-points of the spin-orbit loops and the sectors of the magnetic group of the
        # non-collinear loop (the guard off) as the tasks of the pools: the densities with the Kramers partners of the
        # columns of each rank, the moments of the levels and the forces of the unfolded columns, against the same
        # sectors in one process
        # (the magnetic spin-orbit loop in its sectors, PARSEC_SOC_SPIN_KPOINT_SECTORS=on, stalls between 1e-6 and 1e-8
        # Ry on this cell in one process as on the pools: its SCF to 1e-6 Ry, "loose", some 115 of its 120 iterations
        # (or all of them, by the order of the sums of a BLAS), compared at the precision of that criterion; its total
        # moment, 4.4e-4, within 1e-4: A100 nodes gave 1.0e-5 apart after the 120 iterations)
        # ("pairs": antiparallel moments about the inversion centre between the atoms, the Kramers pairs of the
        # non-collinear sectors, each rank's columns and their partners at their own occupations)
        # (The stalled magnetic loop takes the structure-factor series of the device, PARSEC_PERIODIC_SETUP_SERIES=
        # device: the host sum, the default, moves the local potential of this cell at round-off, and the loop then
        # stalls in another state, 5.9e-5 Ry higher with a moment of -3.0e-3, where the pools and one process end
        # 1.2e-4 apart in the moment after their 120 iterations; on the device series one process converges to the
        # state above in 119 and the pools end 3.7e-6 from it, the comparison this case was made for. A100.) The device
        # series in one compiled module, PARSEC_PERIODIC_SERIES_KERNELS=auto, moves that potential at round-off as well
        # (2.7e-14 relative): the pools then end in the other state, -134.26085279 against -134.26090158 Ry of one
        # process; the case keeps the CuPy kernels of the series it was made with, PARSEC_PERIODIC_SERIES_KERNELS=off.
        for name, ranks, pools, forces, tolerance, criterion in (
            ("soc", 2, 1, "forces", 1.0e-9, "tight"),
            ("soc", 3, 1, "none", 1.0e-9, "tight"),
            ("soc_spin_polarized", 2, 1, "forces", 1.0e-5, "loose"),
            ("noncollinear", 3, 2, "forces", 1.0e-9, "tight"),
            ("noncollinear", 3, 2, "none", 1.0e-9, "pairs"),
        ):
            series = (
                {"PARSEC_PERIODIC_SETUP_SERIES": "device", "PARSEC_PERIODIC_SERIES_KERNELS": "off"}
                if criterion == "loose"
                else {}
            )
            with self.subTest(name=name, ranks=ranks, pools=pools, criterion=criterion), unittest.mock.patch.dict(
                os.environ, series
            ):
                self._check_spinor_sectors(name, ranks, pools, forces, tolerance, criterion)

    def _check_spinor_sectors(self, name, ranks, pools, forces, tolerance, criterion) -> None:
        report = _check("spinor", name, str(ranks), str(pools), forces, "sectors", criterion)
        serial = report["serial"]
        self.assertGreater(serial["sector_kpoints"], 0.0)
        self.assertTrue(serial["converged"] or criterion == "loose")
        for result in report["pooled"]:
            self.assertTrue(result["converged"] or criterion == "loose")
            self.assertEqual(result["sector_tasks"], serial["sector_tasks"])
            if criterion != "loose":
                self.assertEqual(result["iterations"], serial["iterations"])
            self.assertAlmostEqual(result["energy"], serial["energy"], delta=tolerance)
            self.assertAlmostEqual(
                sum(result["moments"]), sum(serial["moments"]), delta=1.0e-4 if criterion == "loose" else tolerance
            )
            if forces == "forces":
                np.testing.assert_allclose(result["forces"], serial["forces"], rtol=0, atol=tolerance)
        for result in report["pooled"][1:]:
            self.assertEqual(result["energy"], report["pooled"][0]["energy"])

    def test_the_guard_retry_on_pools_of_another_layout(self) -> None:
        # the spin loop that leaves the sectors of its two k-points (the symmetry guard, after the start Hamiltonian)
        # and runs again with one task per k-point: the sectors on two pools of one rank, each rank caching the
        # projectors of its own k-point, the retry on one pool of both ranks, which build the projectors of a k-point
        # together where one of them lacks them (before: one rank in the build's allgather, the other in the solve)
        report = _check("guard", "2", "2", "1")
        serial = report["serial"]
        self.assertEqual(serial["notes"], [["the start Hamiltonian", "kpoint"]])
        self.assertEqual(serial["abandoned"], 1.0)
        for result in report["pooled"]:
            self.assertTrue(result["converged"])
            self.assertEqual(result["notes"], serial["notes"])
            self.assertEqual(result["abandoned"], 1.0)
            self.assertEqual(result["iterations"], serial["iterations"])
            self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-8)
            self.assertAlmostEqual(result["fermi"], serial["fermi"], delta=1.0e-8)
        for result in report["pooled"][1:]:  # the replicated drivers agree bit for bit
            self.assertEqual(result["energy"], report["pooled"][0]["energy"])
            self.assertEqual(result["density"], report["pooled"][0]["density"])

    def test_sectors_that_grow_keep_the_others_on_pools(self) -> None:
        # without margin some sectors miss levels: they get more states and are solved again alone, the pools and
        # the Ritz states of the other sectors kept (no new solver)
        for ranks, pools in ((3, 3), (2, 1)):
            report = _check("sectors", str(ranks), str(pools), "grow")
            serial = report["serial"]
            self.assertGreaterEqual(serial["regrowths"], 1.0)
            self.assertEqual(serial["rebuilds"], 0.0)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertGreaterEqual(result["regrowths"], 1.0)
                self.assertGreaterEqual(result["regrown_tasks"], result["regrowths"])
                self.assertEqual(result["rebuilds"], 0.0)
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-8)
            for result in report["pooled"][1:]:
                self.assertEqual(result["energy"], report["pooled"][0]["energy"])

    def test_grown_sectors_start_from_their_vectors_on_pools(self) -> None:
        # PARSEC_KPOINT_SECTOR_WARM_GROWTH=all (the device CHEBDAV of this input takes it): a grown sector whose states a
        # SUBSPACE step refined starts from them, its columns laid out again over the ranks of its pool; the pools give
        # the energy of one process, and the ranks of a pool agree
        for ranks, pools in ((3, 3), (2, 1)):
            report = _check("sectors", str(ranks), str(pools), "grow", "warm=all")
            serial = report["serial"]
            self.assertGreaterEqual(serial["warm_growths"], 1.0)
            self.assertGreaterEqual(sum(result["warm_growths"] for result in report["pooled"]), 1.0)
            for result in report["pooled"]:
                self.assertTrue(result["converged"])
                self.assertAlmostEqual(result["energy"], serial["energy"], delta=1.0e-8)
            for result in report["pooled"][1:]:
                self.assertEqual(result["energy"], report["pooled"][0]["energy"])


if __name__ == "__main__":
    unittest.main()
