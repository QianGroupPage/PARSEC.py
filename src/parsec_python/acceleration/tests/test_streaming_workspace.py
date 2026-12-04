"""The buffer of the one-array Rayleigh-Ritz step of a sector on one device (``rayleigh_ritz._streaming_workspace``).

Where the budget binds, every basis takes the budget itself, so that the block one sector gives back to CuPy's pool
serves the next sector of the device; a basis below the budget takes the buffer of its views.  The views are those of
:func:`rayleigh_ritz._streaming_shape` either way.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from parsec_python.acceleration.backends.cupy import cupy_available


@unittest.skipUnless(cupy_available(), "CuPy is not available")
class StreamingWorkspaceTests(unittest.TestCase):
    def test_bases_of_one_budget_take_buffers_of_one_size(self) -> None:
        import importlib

        import cupy as cp

        # (the package exports a function of the same name)
        ritz = importlib.import_module("parsec_python.acceleration.Eigensolvers.rayleigh_ritz")

        budget = 8 * 1000 * 130
        sizes = {}
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_STREAMING_RITZ_BYTES": str(budget)}):
            for shape in ((1000, 600), (1000, 601), (1200, 307), (1000, 64)):
                matrix = cp.zeros(shape, dtype=cp.float64, order="F")
                slab, tile = ritz._streaming_workspace(matrix)
                width, rows = ritz._streaming_shape(matrix)
                self.assertEqual(slab.shape, (shape[0], width))
                self.assertEqual(tile.shape, (rows, shape[1]))
                self.assertEqual(slab.data.ptr, tile.data.ptr)
                used = 8 * max(shape[0] * width, rows * shape[1])
                if rows < shape[0]:
                    # the views of a basis larger than the budget take all but less than a row of the tile
                    self.assertGreater(used, budget - 8 * shape[1])
                sizes[shape] = (int(slab.data.mem.size), used)
                del matrix, slab, tile
            # the three bases larger than the budget: one buffer size, that of the budget (rounded by the pool)
            larger = {sizes[shape][0] for shape in ((1000, 600), (1000, 601), (1200, 307))}
            self.assertEqual(len(larger), 1)
            self.assertGreaterEqual(larger.pop(), budget)
            self.assertNotEqual(sizes[(1000, 600)][1], sizes[(1000, 601)][1])
            # a basis below the budget (64 columns of 1000 rows): the buffer of its views, the basis itself
            self.assertEqual(sizes[(1000, 64)][1], 8 * 1000 * 64)
            self.assertLess(sizes[(1000, 64)][0], budget)


if __name__ == "__main__":
    unittest.main()
