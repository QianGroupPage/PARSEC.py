"""Tests for the correctness-first CuPy complex CHEBFF primitives.

Like ``test_cupy_spinor.py``, the module-level helpers in
``acceleration.Eigensolvers.chebff_spinor`` take the array module as an
explicit first argument so they can be run with ``numpy`` in place of
``cupy`` and checked against the already-validated reference CPU
implementations (:mod:`parsec_python.Eigensolvers.chebyshev`,
``rayleigh_ritz``) without any CUDA runtime. The top-level
``run_chebff_spinor``/``cupy_spinor_eigenproblem_solver`` orchestration
functions call ``require_cupy()`` directly and are therefore only exercised
by the GPU-skip-gated test in ``test_self_consistent_soc_gpu.py``.
"""

from __future__ import annotations

import unittest

import numpy as np

from parsec_python.Eigensolvers.chebyshev import chebyshev_filter as reference_chebyshev_filter
from parsec_python.Eigensolvers.rayleigh_ritz import rayleigh_ritz as reference_rayleigh_ritz

from parsec_python.acceleration.Eigensolvers.chebff_spinor import (
    _chebyshev_filter,
    _lanczos_upper_bound,
    _orthonormalize,
    _rayleigh_ritz,
)


class _DenseOperator:
    """Minimal Hermitian operator exposing both ``@`` (reference) and
    ``.apply`` (cupy_spinor, called here with numpy as the array module)."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.shape = matrix.shape

    def __matmul__(self, other):
        return self.matrix @ other

    def apply(self, other):
        return self.matrix @ other


def _random_hermitian(rng: np.random.Generator, size: int) -> np.ndarray:
    raw = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    return raw + raw.conj().T


class ChebyshevFilterMatchesReferenceTests(unittest.TestCase):
    def test_matches_reference_on_complex_hermitian_operator(self) -> None:
        rng = np.random.default_rng(41)
        size = 12
        operator = _DenseOperator(_random_hermitian(rng, size))
        eigenvalues = np.linalg.eigvalsh(operator.matrix)
        block = rng.normal(size=(size, 3)) + 1j * rng.normal(size=(size, 3))

        lower_bound = float(np.median(eigenvalues))
        upper_bound = float(eigenvalues[-1]) + 1.0
        reference_eigenvalue = float(eigenvalues[0])

        mine = _chebyshev_filter(
            np, operator, block.copy(), 8, lower_bound, upper_bound, reference_eigenvalue
        )
        reference = reference_chebyshev_filter(
            operator, block.copy(), 8, lower_bound, upper_bound, reference_eigenvalue
        )
        np.testing.assert_allclose(mine, reference, rtol=1e-10, atol=1e-10)


class RayleighRitzMatchesReferenceTests(unittest.TestCase):
    def test_eigenvalues_match_reference_and_basis_orthonormal(self) -> None:
        rng = np.random.default_rng(53)
        size = 10
        operator = _DenseOperator(_random_hermitian(rng, size))
        raw_basis = rng.normal(size=(size, 4)) + 1j * rng.normal(size=(size, 4))
        basis = _orthonormalize(np, raw_basis)

        gram = basis.conj().T @ basis
        np.testing.assert_allclose(gram, np.eye(4), atol=1e-10)

        mine_eigenvalues, mine_vectors = _rayleigh_ritz(np, operator, basis)
        reference = reference_rayleigh_ritz(operator, basis)
        np.testing.assert_allclose(mine_eigenvalues, reference.eigenvalues, atol=1e-10)
        np.testing.assert_allclose(
            np.abs(mine_vectors), np.abs(reference.wavefunctions), atol=1e-8
        )


class LanczosBoundSanityTests(unittest.TestCase):
    """The complex-starting-vector bound estimate does not reproduce the
    reference's real-starting-vector bound bit-for-bit (different starting
    distributions, same documented-as-empirical algorithm), so this checks
    structural correctness: a finite interval that actually contains the
    operator's full spectrum, not literal parity with the reference."""

    def test_bound_contains_the_spectrum(self) -> None:
        rng = np.random.default_rng(61)
        size = 16
        operator = _DenseOperator(_random_hermitian(rng, size))
        true_eigenvalues = np.linalg.eigvalsh(operator.matrix)

        upper_bound, lower_estimate = _lanczos_upper_bound(
            np, operator, size, steps=8, rng=rng
        )
        self.assertTrue(np.isfinite(upper_bound))
        self.assertTrue(np.isfinite(lower_estimate))
        self.assertGreaterEqual(upper_bound, float(true_eigenvalues[-1]))


class _ShiftedDense(_DenseOperator):
    """A dense operator whose diagonal moves a little between the solves, as the potential of an SCF step."""

    def __init__(self, matrix: np.ndarray) -> None:
        super().__init__(matrix)
        self.real_arithmetic = not np.iscomplexobj(matrix)

    def step(self) -> None:
        self.matrix = self.matrix + 1.0e-3 * np.diag(np.sin(np.arange(self.shape[0])))


def _model_spectrum(rng: np.random.Generator, size: int, real: bool) -> np.ndarray:
    """A Hermitian (or real symmetric) matrix with a dense low end and a wide upper spectrum."""
    values = np.concatenate([np.linspace(-2.0, 0.0, size // 4), np.linspace(0.2, 30.0, size - size // 4)])
    raw = rng.normal(size=(size, size)) + (0.0 if real else 1j * rng.normal(size=(size, size)))
    q, _ = np.linalg.qr(raw)
    return (q * values) @ q.conj().T


class GeneralizedRitzOfOneDeviceTests(unittest.TestCase):
    """PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all: the solver of one device takes the Rayleigh-Ritz of the filtered
    block itself in the SUBSPACE steps and in the cycles of a first solve after the first; ``block`` keeps the
    QR of before."""

    def _solves(self, matrix: np.ndarray, routes: str, steps: int = 4, patch=None):
        import contextlib
        import os
        from unittest import mock

        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.acceleration.Eigensolvers import chebff_spinor

        settings = EigvalSettings(safety_buffer=8)
        operator = _ShiftedDense(matrix.copy())
        results = []
        with mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": routes}):
            with (patch if patch is not None else contextlib.nullcontext()):
                result = chebff_spinor.solve_spinor_eigval(operator, 40, settings=settings, xp=np, sync=lambda: None)
                results.append(result)
                for _ in range(steps):
                    operator.step()
                    result = chebff_spinor.solve_spinor_eigval(
                        operator, 40, settings=settings, state=result.state, xp=np, sync=lambda: None
                    )
                    results.append(result)
        return results

    def test_the_ritz_values_and_residuals_of_the_qr_route(self) -> None:
        rng = np.random.default_rng(71)
        for real in (False, True):
            matrix = _model_spectrum(rng, 320, real)
            former = self._solves(matrix, "block")
            new = self._solves(matrix, "all")
            for old, current in zip(former, new):
                np.testing.assert_allclose(current.eigenvalues, old.eigenvalues, rtol=0.0, atol=1.0e-12)
                np.testing.assert_allclose(current.residual_norms, old.residual_norms, rtol=0.0, atol=1.0e-12)
                self.assertNotIn("generalized_ritz_passes", old.stats)
            # every pass after the first cycle of the first solve: generalized, none refused
            from parsec_python.Eigensolvers.eigval import EigvalSettings

            cycles = EigvalSettings(safety_buffer=8).chebff.filter_cycles
            self.assertEqual(new[0].stats.get("generalized_ritz_passes", 0.0), float(cycles - 1))
            for current in new[1:]:
                self.assertEqual(current.stats.get("generalized_ritz_passes"), 1.0)
                self.assertNotIn("generalized_ritz_fallbacks", current.stats)
                self.assertNotIn("orthonormalize_seconds", current.stats)
            vectors = new[-1].vectors
            np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(vectors.shape[1]), atol=1.0e-10)

    def test_a_refused_pass_is_the_qr_pass(self) -> None:
        from unittest import mock

        from parsec_python.acceleration.Eigensolvers import chebff_columns

        rng = np.random.default_rng(73)
        matrix = _model_spectrum(rng, 256, False)
        former = self._solves(matrix, "block", steps=2)
        refused = self._solves(
            matrix, "all", steps=2, patch=mock.patch.object(chebff_columns, "_whitened_ritz", return_value=None)
        )
        for old, current in zip(former, refused):
            np.testing.assert_array_equal(current.eigenvalues, old.eigenvalues)
            np.testing.assert_array_equal(current.vectors, old.vectors)
        self.assertEqual(refused[-1].stats.get("generalized_ritz_fallbacks"), 1.0)

    def test_the_setting(self) -> None:
        import os
        from unittest import mock

        from parsec_python.acceleration.Eigensolvers.chebff_columns import (
            generalized_ritz_on,
            generalized_ritz_routes_setting,
        )

        with mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": ""}):
            self.assertEqual(generalized_ritz_routes_setting(), "all")
            self.assertTrue(generalized_ritz_on("device"))
        with mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": "Block"}):
            self.assertFalse(generalized_ritz_on("rows"))
            self.assertTrue(generalized_ritz_on("block"))
        with mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ": "off"}):
            self.assertFalse(generalized_ritz_on("device"))
            self.assertFalse(generalized_ritz_on("block"))
        with mock.patch.dict(os.environ, {"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": "rows"}):
            with self.assertRaises(ValueError):
                generalized_ritz_routes_setting()


if __name__ == "__main__":
    unittest.main()
