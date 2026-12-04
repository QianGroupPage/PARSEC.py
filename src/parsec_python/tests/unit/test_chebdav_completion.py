"""The members of degenerate levels that a CHEBDAV first solve did not reach (``PARSEC_CHEBDAV_COMPLETION``).

The model is a supercell: a periodic finite-difference Hamiltonian of Gaussian wells on a simple cubic lattice of
3 x 3 x 3 cells, whose Gamma point holds the levels of the folded k stars with up to twelve members.  Its exact levels
come from the 27 Bloch blocks of one cell.  PARSEC's CHEBDAV (block 6) returns some of them with members missing; the
completion finds them, and the first solve of a model without degenerate levels is returned bit for bit.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from parsec_python.Eigensolvers.chebdav import ChebDavSettings, run_chebdav
from parsec_python.Eigensolvers.chebdav_completion import (
    SWITCH,
    InjectionTracker,
    completion_setting,
    completion_wanted,
    largest_degenerate_group,
)
from parsec_python.Eigensolvers.chebyshev import chebyshev_filter

_CELLS = 3
_PERIOD = 6
_SPACING = 0.4
_WANTED = 60


def _model(noise: float = 0.0) -> tuple[sp.csr_matrix, np.ndarray]:
    """The supercell Hamiltonian and its potential on the grid (``noise``: a random potential that lifts the
    degeneracies)."""

    n = _CELLS * _PERIOD
    one = sp.diags([np.full(n, -2.0), np.ones(n - 1), np.ones(n - 1)], [0, -1, 1], format="lil")
    one[0, n - 1] = 1.0
    one[n - 1, 0] = 1.0
    one = sp.csr_matrix(one) / _SPACING**2
    eye = sp.identity(n, format="csr")
    laplacian = (
        sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye) + sp.kron(sp.kron(eye, eye), one)
    )
    x = np.arange(n)
    d = np.minimum(np.mod(x, _PERIOD), _PERIOD - np.mod(x, _PERIOD)) * _SPACING
    r2 = d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2
    potential = -2.0 * np.exp(-r2 / (2.0 * 0.8**2))
    if noise:
        potential = potential + noise * np.random.default_rng(5).standard_normal(potential.shape)
    return (-0.5 * laplacian + sp.diags(potential.ravel())).tocsr(), potential


def _exact_levels(matrix: sp.csr_matrix) -> np.ndarray:
    """All levels of the translation-invariant supercell ``matrix`` from its Bloch blocks (ascending)."""

    n = _CELLS * _PERIOD
    cell = _PERIOD**3
    local = np.arange(cell)
    li, lj, lk = np.unravel_index(local, (_PERIOD,) * 3)
    rows = np.ravel_multi_index((li, lj, lk), (n,) * 3)
    coo = matrix[rows].tocoo()
    ci, cj, ck = np.unravel_index(coo.col, (n,) * 3)
    cells = np.stack((ci // _PERIOD, cj // _PERIOD, ck // _PERIOD), axis=1)
    target = np.ravel_multi_index((ci % _PERIOD, cj % _PERIOD, ck % _PERIOD), (_PERIOD,) * 3)
    levels = []
    for k in np.ndindex(_CELLS, _CELLS, _CELLS):
        phase = np.exp(2j * np.pi * (cells @ np.asarray(k)) / _CELLS)
        block = np.zeros((cell, cell), dtype=complex)
        np.add.at(block, (coo.row, target), coo.data * phase)
        levels.append(np.linalg.eigvalsh(0.5 * (block + block.conj().T)))
    return np.sort(np.concatenate(levels))


def _later_passes(matrix, values, vectors, upper: float, passes: int) -> np.ndarray:
    """``passes`` filtered subspace iterations of the later SCF steps (degree 15) on the fixed ``matrix``."""

    for _ in range(passes):
        top = float(np.max(values))
        q, _ = np.linalg.qr(
            chebyshev_filter(matrix, vectors, degree=15, lower_bound=top, upper_bound=upper, reference_eigenvalue=top)
        )
        values, rotation = np.linalg.eigh(q.T @ (matrix @ q))
        vectors = q @ rotation
    return np.sort(values)


class ChebDavCompletionSettingTests(unittest.TestCase):
    def test_values(self):
        environment = {key: value for key, value in os.environ.items() if key != SWITCH}
        with mock.patch.dict(os.environ, environment, clear=True):
            self.assertEqual(completion_setting(), "auto")
        for value in ("auto", "inject", "on", "off", " OFF "):
            with mock.patch.dict(os.environ, {SWITCH: value}):
                self.assertEqual(completion_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {SWITCH: "maybe"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_CHEBDAV_COMPLETION must be auto, inject, on or off"):
                completion_setting()
        # the umbrella of PARSEC 1.5's numerics gives the first solve of PARSEC 1.5; the switch itself wins
        with mock.patch.dict(os.environ, {**environment, "PARSEC_FORTRAN_NUMERICS": "on"}, clear=True):
            self.assertEqual(completion_setting(), "off")
        with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_NUMERICS": "on", SWITCH: "auto"}):
            self.assertEqual(completion_setting(), "auto")

    def test_degenerate_groups(self):
        self.assertEqual(largest_degenerate_group([], 1.0e-4), 0)
        self.assertEqual(largest_degenerate_group([0.1, 0.2, 0.3], 1.0e-4), 1)
        values = [0.1, 0.5, 0.5 + 4.0e-5, 0.5 + 8.0e-5, 0.5 + 1.6e-4, 0.9]
        self.assertEqual(largest_degenerate_group(values, 1.0e-4), 3)
        self.assertEqual(largest_degenerate_group(values, 2.0e-4), 4)
        self.assertTrue(completion_wanted(values, 3, 1.0e-4, "auto"))
        self.assertFalse(completion_wanted(values, 4, 1.0e-4, "auto"))
        self.assertTrue(completion_wanted([0.1, 0.2], 6, 1.0e-4, "on"))
        self.assertFalse(completion_wanted(values, 2, 1.0e-4, "off"))
        self.assertTrue(completion_wanted(values, 3, 1.0e-4, "inject"))

    def test_injection_tracker(self):
        tracker = InjectionTracker(3)
        group = [0.5, 0.5 + 1.0e-6, 0.5 + 2.0e-6]
        self.assertFalse(tracker.due([0.1, 0.5, 0.5 + 1.0e-6], 1.0e-4))
        # a group reaches the block: one block; the same group again only at twice the block
        self.assertTrue(tracker.due([0.1, *group], 1.0e-4))
        self.assertFalse(tracker.due([0.1, *group, 0.7], 1.0e-4))
        self.assertTrue(tracker.due([0.1, *group, *(0.5 + 3.0e-6 + 1.0e-6 * k for k in range(3))], 1.0e-4))
        first = tracker.block(10, 3)
        second = tracker.block(10, 3)
        self.assertEqual(first.shape, (10, 3))
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(tracker.injections, 2)
        # a block of one: groups count from two members, not every locked value
        single = InjectionTracker(1)
        self.assertFalse(single.due([0.1, 0.2, 0.3], 1.0e-4))
        self.assertTrue(single.due([0.1, 0.2, 0.2 + 1.0e-6], 1.0e-4))


class ChebDavCompletionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix, _ = _model()
        cls.exact = _exact_levels(cls.matrix)

    def _solve(self, value: str, matrix=None):
        with mock.patch.dict(os.environ, {SWITCH: value}):
            return run_chebdav(self.matrix if matrix is None else matrix, _WANTED, settings=ChebDavSettings())

    def test_bloch_levels_have_large_multiplicities(self):
        values = self.exact[:_WANTED]
        self.assertGreaterEqual(largest_degenerate_group(values, 1.0e-8), 12)

    def test_first_solve_misses_members_and_completion_finds_them(self):
        for value in ("auto", "inject"):
            with self.subTest(value=value):
                self._check_completed(value)

    def _check_completed(self, value: str):
        occupied = _WANTED - 6
        off = self._solve("off")
        auto = self._solve(value)
        off_values = np.sort(np.asarray(off.eigenvalues))
        auto_values = np.sort(np.asarray(auto.eigenvalues))
        upper = float(off.state.spectral_upper_bound)
        # off: members of degenerate levels missing, and the later passes on the same basis do not find them
        self.assertGreater(np.max(np.abs(off_values[:occupied] - self.exact[:occupied])), 1.0e-1)
        later_off = _later_passes(self.matrix, off.eigenvalues, off.vectors, upper, 6)
        self.assertGreater(np.max(np.abs(later_off[:occupied] - self.exact[:occupied])), 1.0e-1)
        # auto: every level of the lowest ones held; the later passes converge them
        self.assertLess(np.max(np.abs(auto_values[:occupied] - self.exact[:occupied])), 2.0e-2)
        later_auto = _later_passes(self.matrix, auto.eigenvalues, auto.vectors, upper, 6)
        self.assertLess(np.max(np.abs(later_auto[:occupied] - self.exact[:occupied])), 1.0e-8)
        vectors = np.asarray(auto.vectors)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(_WANTED), atol=1.0e-10)
        residuals = np.linalg.norm(self.matrix @ vectors - vectors * np.asarray(auto.eigenvalues), axis=0)
        np.testing.assert_allclose(np.asarray(auto.residual_norms), residuals, rtol=1.0e-8, atol=1.0e-10)
        self.assertGreater(auto.state.matrix_vector_products, off.state.matrix_vector_products)

    def test_first_solve_without_missing_levels_is_unchanged(self):
        # (the probe alone: a forced probe that finds nothing returns the first solve as it is)
        matrix, _ = _model(noise=1.0e-3)
        off = self._solve("off", matrix)
        with mock.patch.dict(os.environ, {SWITCH: "auto"}):
            from parsec_python.Eigensolvers import chebdav_completion

            with mock.patch.object(chebdav_completion, "completion_wanted", return_value=True):
                probed = run_chebdav(matrix, _WANTED, settings=ChebDavSettings())
        np.testing.assert_array_equal(np.asarray(probed.eigenvalues), np.asarray(off.eigenvalues))
        np.testing.assert_array_equal(np.asarray(probed.vectors), np.asarray(off.vectors))
        np.testing.assert_array_equal(np.asarray(probed.residual_norms), np.asarray(off.residual_norms))
        # (the probe's products are counted)
        self.assertGreater(probed.state.matrix_vector_products, off.state.matrix_vector_products)


if __name__ == "__main__":
    unittest.main()
