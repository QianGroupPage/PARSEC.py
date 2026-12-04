"""The device steps of the first solve of a cluster or a Gamma cell run once on a small block, so that CuPy compiles
their kernels ahead of the solve (``PARSEC_CUPY_COMPILE_AHEAD``, :mod:`..backends.compile_ahead`).

CuPy compiles its elementwise, indexing and reduction kernels only where they are first launched.  With an empty
kernel cache the first SCF step of a cluster compiled them on the thread of the solve, one after the other (A100,
first runs of a molecule of a core-level series in two reflection sectors, 0.07-0.09 s a kernel): the short Lanczos
bound of the first solve (:func:`.spectral_bounds.lanczos_upper_bound`) six of them, and the generalized
Rayleigh-Ritz step of the CHEBFF cycles (``PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ``, the same step as the later
SUBSPACE passes of a basis of at least ``PARSEC_CUPY_GENERALIZED_RITZ_WORK_THRESHOLD`` entries) ten more for its
small dense solve and its audits (:func:`.rayleigh_ritz.solve_whitened_ritz_on_device`): 1.2 s of the 2.5 s of
the step.

:func:`warm_lanczos` and :func:`warm_generalized_ritz` run those steps on a small dense symmetric operator with the
dtypes, layouts and numbers of axes of the solve, on a stream of their own that does not wait for the default
stream, and throw the numbers away: the solve then finds the binaries in CuPy's kernel cache.  The kernels of the
operator itself (the stencil, the projectors) are not among them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: The rows and columns of the small block (a few kilobytes; the kernels do not depend on the sizes).
_ROWS = 96
_COLUMNS = 12


class _WarmOperator:
    """A small dense symmetric operator; ``low_memory_ritz`` selects the Ritz route of a sector (one array)."""

    def __init__(self, matrix: Any, low_memory_ritz: bool) -> None:
        self.matrix = matrix
        self.shape = tuple(matrix.shape)
        self.low_memory_ritz = bool(low_memory_ritz)

    def __matmul__(self, block: Any) -> Any:
        return self.matrix @ block


def _symmetric(rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(size=(_ROWS, _ROWS))
    return np.diag(np.linspace(-1.0, 4.0, _ROWS)) + 1.0e-2 * (noise + noise.T)


def warm_lanczos(cp: Any) -> None:
    """Run the device Lanczos bound of the first solve once on a small operator (its scalar recurrence kernels)."""

    from .spectral_bounds import lanczos_upper_bound

    rng = np.random.default_rng(20261129)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        operator = _WarmOperator(cp.asarray(_symmetric(rng)), low_memory_ritz=False)
        lanczos_upper_bound(operator, steps=5, rng=rng)
        stream.synchronize()


def warm_generalized_ritz(cp: Any) -> None:
    """Run the generalized Rayleigh-Ritz step of the first solve once on each route (one array, as a sector on one
    device takes it, and two, as a whole grid does) on a small filtered-like block."""

    from .rayleigh_ritz import GeneralizedRitzStabilityError, generalized_rayleigh_ritz

    rng = np.random.default_rng(20261129)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        matrix = cp.asarray(_symmetric(rng))
        raw = rng.normal(size=(_ROWS, _COLUMNS))
        basis = np.linalg.qr(raw)[0] * np.logspace(0.0, 1.0, _COLUMNS)[None, :]
        for low_memory in (True, False):
            operator = _WarmOperator(matrix, low_memory_ritz=low_memory)
            vectors = cp.asfortranarray(cp.asarray(basis))
            try:
                generalized_rayleigh_ritz(operator, vectors, compute_residuals=False, consume_basis=True)
            except GeneralizedRitzStabilityError:  # (a well-conditioned block: not expected; the kernels ran)
                pass
            del vectors
        stream.synchronize()


__all__ = ["warm_generalized_ritz", "warm_lanczos"]
