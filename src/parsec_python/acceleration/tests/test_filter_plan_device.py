"""The per-column filter degrees of ``PARSEC_FILTER_DEGREE_PLAN=rate`` on the device filter of one GPU.

The device SUBSPACE filter must filter every column with the polynomial of its block, whatever the blocks (the block
loop and the batched route alike), so that a plan of other blocks than PARSEC's split is the same polynomial per
column as on the host; a later pass whose settings carry the occupied level must use the plan, and one without it the
split; both must converge to the same levels.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from parsec_python.Eigensolvers.chebyshev import FilterBlock, chebyshev_filter, subspace_filter_blocks
from parsec_python.Eigensolvers.subspace import SubspaceSettings
from parsec_python.acceleration.backends.cupy import CuPyHamiltonian, cupy_available, require_cupy


@unittest.skipUnless(cupy_available(), "CUDA required")
class DeviceFilterPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cp, _ = require_cupy()
        self.cp.cuda.Device(0).use()

    def _operator(self, n: int = 257):
        kinetic = sp.diags((-np.ones(n - 1), 2.2 * np.ones(n), -np.ones(n - 1)), (-1, 0, 1))
        potential = -6.0 + np.linspace(0.0, 100.0, n)
        projectors = (sp.csr_matrix(np.random.default_rng(8).normal(size=(n, 2)) * 0.002), np.array([1.0, -1.0]))
        operator = CuPyHamiltonian(kinetic, potential, projectors, retain_generic_laplacian=False)
        dense = kinetic.toarray() + np.diag(potential)
        p, signs = projectors
        dense = dense + (p.toarray() * signs) @ p.toarray().T
        return operator, dense

    def test_every_column_takes_the_polynomial_of_its_block(self) -> None:
        from parsec_python.acceleration.Eigensolvers.chebyshev import subspace_filter

        cp = self.cp
        operator, dense = self._operator()
        rng = np.random.default_rng(4)
        vectors = np.linalg.qr(rng.normal(size=(257, 20)))[0]
        lower, upper = 1.0, float(np.linalg.eigvalsh(dense)[-1]) + 1.0
        blocks = (FilterBlock(0, 6, 5), FilterBlock(6, 12, 9), FilterBlock(12, 18, 12), FilterBlock(18, 20, 12))
        for batch in ("0", "1"):
            with self.subTest(batch=batch), patch.dict(
                os.environ, PARSEC_CUPY_BATCH_FILTERS=batch, PARSEC_CUPY_MIXED_FILTER="off",
                PARSEC_CUPY_DISTRIBUTED_FILTER="0",
            ):
                filtered = cp.asnumpy(
                    subspace_filter(operator, cp.asarray(vectors, order="F"), 9, 3, lower, upper, block_size=6,
                                    blocks=blocks)
                )
            for block in blocks:
                for column in range(block.start, block.stop):
                    alone = chebyshev_filter(dense, vectors[:, column], block.degree, lower, upper, lower)
                    scale = float(np.max(np.abs(alone)))
                    np.testing.assert_allclose(filtered[:, column], alone, rtol=0, atol=1e-11 * scale)

    def test_the_split_given_as_blocks_is_the_split(self) -> None:
        from parsec_python.acceleration.Eigensolvers.chebyshev import subspace_filter

        cp = self.cp
        operator, dense = self._operator()
        vectors = cp.asarray(np.linalg.qr(np.random.default_rng(6).normal(size=(257, 20)))[0], order="F")
        lower, upper = 1.0, float(np.linalg.eigvalsh(dense)[-1]) + 1.0
        with patch.dict(os.environ, PARSEC_CUPY_MIXED_FILTER="off", PARSEC_CUPY_DISTRIBUTED_FILTER="0"):
            plain = cp.asnumpy(subspace_filter(operator, vectors, 9, 3, lower, upper, block_size=6))
            given = cp.asnumpy(subspace_filter(operator, vectors, 9, 3, lower, upper, block_size=6,
                                               blocks=subspace_filter_blocks(20, 6, 9, 3)))
            with self.assertRaises(ValueError):
                subspace_filter(operator, vectors, 9, 3, lower, upper, block_size=6,
                                blocks=subspace_filter_blocks(19, 6, 9, 3))
        self.assertTrue(np.array_equal(plain, given))

    def test_a_pass_with_the_occupied_level_takes_the_plan_and_converges_alike(self) -> None:
        from parsec_python.acceleration.Eigensolvers.subspace import DeviceSubspaceState, run_subspace_filter

        cp = self.cp
        operator, dense = self._operator()
        exact, eigenvectors = np.linalg.eigh(dense)
        rng = np.random.default_rng(17)
        # a subspace near the lowest 36 levels (the SCF state of a later pass): the lower bound stays at the top of
        # the buffer, the occupied band (30 levels) is wide against its distance to it, so the plan lowers the
        # deeper blocks below PARSEC's split
        start = np.linalg.qr(eigenvectors[:, :36] + 2.0e-2 * rng.normal(size=(257, 36)))[0]
        values = exact[:36].copy()
        found = {}
        split = tuple((b.start, b.stop, b.degree) for b in subspace_filter_blocks(36, 6, 15, 3))
        for label, level in (("split", None), ("rate", float(exact[29]))):
            # a later pass of a loop (not the first after a first solve, which keeps the split)
            state = DeviceSubspaceState(257, 36, cp.asarray(values), cp.asarray(start, order="F"),
                                        filter_lower_bound=float(exact[35]), first_filter=False)
            settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, occupied_level=level)
            plans = []
            with patch.dict(os.environ, PARSEC_CUPY_DISTRIBUTED_FILTER="0", PARSEC_CUPY_MIXED_FILTER="off"):
                for _ in range(40):
                    result = run_subspace_filter(operator, state, settings=settings, compute_residuals=False)
                    plans.append(tuple((b.start, b.stop, b.degree) for b in result.filter_blocks))
                    state = result.state
            found[label] = np.sort(cp.asnumpy(state.eigenvalues))[:30]
            if level is None:
                self.assertEqual(set(plans), {split})
            else:
                self.assertNotEqual(plans[0], split)
                self.assertTrue(all(a[2] <= b[2] for plan in plans for a, b in zip(plan, split)))
        # the first pass after a first solve keeps the split
        state = DeviceSubspaceState(257, 36, cp.asarray(values), cp.asarray(start, order="F"))
        settings = SubspaceSettings(polynomial_degree=15, degree_delta=3, occupied_level=float(exact[29]))
        with patch.dict(os.environ, PARSEC_CUPY_DISTRIBUTED_FILTER="0", PARSEC_CUPY_MIXED_FILTER="off"):
            result = run_subspace_filter(operator, state, settings=settings, compute_residuals=False)
        self.assertEqual(tuple((b.start, b.stop, b.degree) for b in result.filter_blocks), split)
        np.testing.assert_allclose(found["rate"], exact[:30], rtol=0, atol=1e-9)
        np.testing.assert_allclose(found["split"], exact[:30], rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
