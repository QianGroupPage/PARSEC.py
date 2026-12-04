"""Device eigensolver for complex spinor operators (self-consistent SOC).

The same two-phase policy as :func:`parsec_python.Eigensolvers.eigval.solve_eigval`,
on an array backend (CuPy, or NumPy as the test double) with every large array
resident on the device:

* the first SCF iteration builds ``requested + buffer`` vectors with CHEBFF
  (``filter_cycles`` cycles of filter / orthonormalize / Rayleigh-Ritz);
* every later iteration applies exactly one SUBSPACE step to the saved Ritz
  vectors of the previous iteration (:func:`parsec_python.Eigensolvers.subspace.run_subspace_filter`):
  lower bound from the saved Ritz values, a short Lanczos upper bound, degree
  ``polynomial_degree -/+ degree_delta`` on the lower/upper block groups, one
  orthonormalization and one Rayleigh-Ritz rotation; by default
  (``PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all``) the Rayleigh-Ritz of the
  filtered block itself in their place (:func:`_generalized_ritz_in_place`), as in
  the cycles of the first solve after the first.

Earlier versions of this module ran the full first-solve CHEBFF in every SCF
iteration, about eight times the matrix applications of the reference.

Memory.  The filter runs on chunks of columns, so its temporaries are a few
chunks, not a few copies of the basis; the Rayleigh-Ritz projection is
accumulated chunk by chunk and the rotation overwrites the basis in place.  The
peak is the filtered block plus its QR factor, or plus ``H X`` in the generalized
Rayleigh-Ritz.  A chunk is
``PARSEC_SPINOR_FILTER_COLUMNS`` columns (default 64 here, 32 in the k-point pools of
:mod:`.chebff_columns`).  The random start basis is drawn :data:`START_COLUMNS` columns at a
time whatever the chunk is.

Everything uses only operations NumPy and CuPy share, so the tests run the
exact code of the GPU with NumPy and compare it with the reference.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from parsec_python.Eigensolvers.chebff import ChebFFSettings
from parsec_python.Eigensolvers.filter_plan import (
    converged_solve_degrees,
    degree_runs,
    first_solve_locks,
    kpoint_filter_merge_setting,
    later_filter_blocks,
)
from parsec_python.Eigensolvers.spectral_bounds import bound_request, lanczos_bound_from_ritz, lanczos_bound_steps
from parsec_python.Eigensolvers.subspace import SubspaceSettings, _adapt_polynomial_degree, subspace_filter_bounds

from ..backends.cupy import require_cupy
from ..backends.device_checks import all_finite

_BREAKDOWN_TOLERANCE = 2.5e-16
FILTER_COLUMNS_ENV = "PARSEC_SPINOR_FILTER_COLUMNS"
_ROW_CHUNK = 1 << 16
# Columns per draw of the random start basis: the stream of the former default chunk, whatever the chunk is
# (it was drawn chunk by chunk, so that a chunk of another width started from another basis).
START_COLUMNS = 64


def _filter_columns(default: int = 64) -> int:
    """``PARSEC_SPINOR_FILTER_COLUMNS``, else ``default`` (64 on one device, :data:`.chebff_columns.POOL_FILTER_COLUMNS`
    in the k-point pools)."""
    value = os.environ.get(FILTER_COLUMNS_ENV, "").strip()
    return max(1, int(value)) if value.isdigit() else int(default)


@dataclass
class SpinorEigvalState:
    """Saved subspace: the next SCF iteration filters these Ritz vectors.

    ``vectors`` stays on the device (``(dimension, working_states)``) and is
    consumed by the next solve, which replaces it.
    """

    vectors: Any
    eigenvalues: np.ndarray
    working_states: int
    operator_dimension: int
    first_filter: bool = True
    filter_lower_bound: float | None = None
    filters_completed: int = 0
    # the gauge of the vectors where it is not the u gauge of the Bloch factor: "psi" at a time-reversal invariant
    # point solved in real arithmetic (..SCF.kpoint_real.PsiGauge); set by the k-point solvers
    gauge: str | None = None
    # where the CHEBFF cycles of a first solve stand, for a solve that continues them (ReportedFirstSolve)
    cursor: "FirstSolveCursor | None" = None


@dataclass(frozen=True)
class FirstSolveCursor:
    """Where the CHEBFF cycles of a first solve stand: the filter bounds after the last cycle and the cycles made, so
    that more cycles go on exactly as the same loop would."""

    lower_bound: float
    upper_bound: float
    smallest_ritz: float
    cycles: int


@dataclass(frozen=True)
class ReportedFirstSolve:
    """A converged first solve whose test covers only the pairs a caller can report (the band k-points in sectors,
    ``PARSEC_BAND_REPORTED_RESIDUALS``).

    ``count=None``: the ``filter_cycles`` cycles alone, the residuals of all the requested pairs measured after them
    and the :class:`FirstSolveCursor` kept in the state.  A number: the cycles continue from the cursor of ``state``
    until the lowest ``count`` pairs and every pair with ``e - r <= cut`` pass the relative test, or the extra cycles
    are spent.  That condition is a heuristic for the pairs that may still belong below ``cut``: a Hermitian operator
    has an eigenvalue within the residual ``r`` of a Ritz value, which does not prove that no level is missing from
    the subspace.  The default ``cut`` holds no pair: the levels of the first cycles lie well above their limits, so a
    cut taken from them would hold margin pairs that are never reported.
    """

    count: int | None = None
    cut: float = float("-inf")


# Name kept for the earlier state type.
ChebFFSpinorState = SpinorEigvalState


@dataclass
class SpinorEigvalResult:
    """Duck-typed like ``solve_eigval``'s result; ``vectors`` is a device view."""

    eigenvalues: np.ndarray
    vectors: Any
    state: SpinorEigvalState
    stats: dict[str, float] = field(default_factory=dict)
    residual_norms: np.ndarray | None = None
    """``||H x - e x||`` of the requested Ritz pairs when ``converge_first`` measured them."""


ChebFFSpinorResult = SpinorEigvalResult


class _Stats:
    """Matrix-application counts and seconds per phase of one solve."""

    def __init__(self, sync: Callable[[], None] | None) -> None:
        self.values: dict[str, float] = {}
        self._sync = sync

    def add(self, name: str, amount: float) -> None:
        self.values[name] = self.values.get(name, 0.0) + amount

    def timed(self, name: str):
        stats = self

        class _Timer:
            def __enter__(self):
                if stats._sync is not None:
                    stats._sync()
                self.start = time.perf_counter()

            def __exit__(self, *exc):
                if stats._sync is not None:
                    stats._sync()
                stats.add(name, time.perf_counter() - self.start)

        return _Timer()


class _CountingOperator:
    """Counts applications and columns of an operator (``apply`` on device blocks)."""

    def __init__(self, operator: Any, stats: _Stats) -> None:
        self._operator = operator
        self._stats = stats
        self.shape = operator.shape

    def __getattr__(self, name):
        # allsum, mpi, local_dimension, ... of a distributed operator
        return getattr(self._operator, name)

    def apply(self, block):
        self._stats.add("applications", 1)
        if block.ndim == 1:  # the Lanczos start vectors are single vectors
            self._stats.add("application_columns", 1)
            return self._operator.apply(block[:, None])[:, 0]
        self._stats.add("application_columns", int(block.shape[1]))
        return self._operator.apply(block)


# ------------------------------------------------- row-distributed bases (MPI)
# A distributed operator carries ``mpi`` (the context), ``allsum`` (sum a device array over the ranks),
# ``local_dimension`` (the rows this rank holds) and ``local_vector``.  Serially none of them exists and
# every helper below is the identity.
def _mpi(operator):
    return getattr(operator, "mpi", None)


def _sum_host(operator, array: np.ndarray) -> np.ndarray:
    context = _mpi(operator)
    return array if context is None else context.allsum_host(np.ascontiguousarray(array))


def _sum_device(operator, array):
    allsum = getattr(operator, "allsum", None)
    return array if allsum is None else allsum(array)


def _local_rows(operator, dimension: int) -> int:
    return int(getattr(operator, "local_dimension", dimension))


def _real_arithmetic(operator) -> bool:
    """Whether ``operator`` is a real symmetric operator on real blocks (``real_arithmetic``: the real sectors of
    :mod:`parsec_python.acceleration.SCF.soc_sectors`, the Gamma point and the psi gauge of a time-reversal invariant
    point of a k-point SCF, :mod:`parsec_python.acceleration.SCF.kpoint_real`); every other operator is complex
    Hermitian."""
    return bool(getattr(operator, "real_arithmetic", False))


def _basis_dtype(xp, operator):
    return xp.float64 if _real_arithmetic(operator) else xp.complex128


def _vdot(operator, cp, left, right) -> float:
    value = np.array([float(cp.real(cp.vdot(left, right)))])
    return float(_sum_host(operator, value)[0])


def _eigh(xp, operator, hermitian):
    """``eigh`` of a small replicated matrix; with several ranks the root's result goes to all of them,
    so that the eigenvalues (which drive the occupations of every replicated driver) agree bit for bit."""
    context = _mpi(operator)
    if context is None or context.size == 1:
        return xp.linalg.eigh(hermitian)
    eigenvalues, rotations = xp.linalg.eigh(hermitian)
    host_values = np.ascontiguousarray(np.asarray(_to_host(xp, eigenvalues), dtype=np.float64))
    host_rotations = np.ascontiguousarray(np.asarray(_to_host(xp, rotations), dtype=np.complex128))
    context.bcast(host_values)
    context.bcast(host_rotations)
    return xp.asarray(host_values), xp.asarray(host_rotations)


def _row_chunk(count: int) -> int:
    """Rows per chunk of a tall block of ``count`` columns: about 512 MB of complex numbers."""
    return max(256, min(_ROW_CHUNK, (1 << 25) // max(int(count), 1)))


def _distributed_orthonormalize(xp, vectors, operator):
    """Orthonormalize the columns of a row-distributed block in place (shifted Cholesky QR, three passes).

    ``X <- X R^-1`` with ``R^H R = X^H X (+ shift)``, the Gram matrix summed over the ranks.  The first
    pass is shifted so that it survives the poor conditioning of a filtered block; two more passes
    restore orthogonality to round-off.  Only a few chunks of rows are ever extra; the Gram matrix and
    ``R`` are ``count x count``.  Replaces the Householder QR of a block on one device.
    """
    rows, count = vectors.shape
    dimension = int(operator.shape[0])
    chunk = _row_chunk(count)
    eps = float(np.finfo(np.float64).eps)
    for pass_index in range(3):
        gram = xp.zeros((count, count), dtype=xp.complex128)
        for r0 in range(0, rows, chunk):
            block = vectors[r0 : min(r0 + chunk, rows)]
            gram += block.conj().T @ block
        gram = _sum_device(operator, gram)
        trace = float(xp.real(xp.trace(gram)))
        shift = 11.0 * (dimension * count + count * (count + 1)) * eps * trace if pass_index == 0 else 0.0
        factor = None
        for attempt in range(4):
            try:
                lower = xp.linalg.cholesky(gram + shift * xp.eye(count, dtype=xp.complex128))
                factor = lower
                break
            except Exception:  # LinAlgError (NumPy) or the backend's equivalent: not positive definite
                shift = max(shift * 100.0, 1.0e-14 * trace)
        if factor is None:
            raise FloatingPointError("the block is numerically rank deficient: Cholesky QR failed")
        # R = L^H;  X <- X R^-1 = X (L^H)^-1.  Invert the triangular factor once (count x count).
        r_inverse = _solve_triangular_inverse(xp, factor)
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            vectors[r0:r1] = vectors[r0:r1] @ r_inverse
    return vectors


def _solve_triangular_inverse(xp, lower):
    """``(L^H)^-1`` for a lower-triangular ``L`` (the inverse of the Cholesky factor ``R = L^H``)."""
    count = lower.shape[0]
    # complex128 for a complex factor; a real one (the real basis of a Gamma point) stays real
    dtype = xp.float64 if lower.dtype == xp.float64 else xp.complex128
    try:
        if xp is np:
            from scipy.linalg import solve_triangular
        else:
            from cupyx.scipy.linalg import solve_triangular
        return solve_triangular(lower.conj().T, xp.eye(count, dtype=dtype), lower=False)
    except ImportError:
        return xp.linalg.inv(lower.conj().T)


# --------------------------------------------------------------------- primitives
def _lanczos_upper_bound(
    cp, operator, dimension: int, steps: int, rng: np.random.Generator, *, with_middle=False, rule: str = "parsec",
    start=None,
):
    """Device counterpart of
    :func:`parsec_python.Eigensolvers.spectral_bounds.lanczos_upper_bound`: ``(upper, theta_min)``, with
    ``with_middle`` also the ``middle`` of the bound (the SUBSPACE rules of PARSEC 1.5); ``rule`` the bound of
    :func:`parsec_python.Eigensolvers.spectral_bounds.lanczos_bound_from_ritz` (``parsec`` or ``lanczos``).
    ``start`` (host, the whole grid) replaces the random start vector and leaves out the orbital term's margin
    (the second recurrence of ``PARSEC_META_GGA_FILTER_BOUND=targeted``)."""

    target_steps = lanczos_bound_steps(rule, int(steps), dimension)
    if start is not None:
        host_start = np.asarray(start)
    elif _real_arithmetic(operator):
        host_start = rng.random(dimension)
    else:
        host_start = rng.random(dimension) + 1j * rng.random(dimension)
    local_start = host_start
    take_local = getattr(operator, "local_vector", None)
    if take_local is not None:
        local_start = take_local(host_start)  # this rank's rows of the same global start vector
    vector = cp.asarray(local_start, dtype=_basis_dtype(cp, operator))
    vector = vector / np.sqrt(_vdot(operator, cp, vector, vector))

    projected = np.zeros((target_steps, target_steps), dtype=float)
    residual = operator.apply(vector)
    alpha = _vdot(operator, cp, vector, residual)
    residual = residual - alpha * vector
    projected[0, 0] = alpha

    actual_steps = 1
    raw_beta = float(np.sqrt(_vdot(operator, cp, residual, residual)))
    for column in range(1, target_steps):
        raw_beta = float(np.sqrt(_vdot(operator, cp, residual, residual)))
        if raw_beta <= _BREAKDOWN_TOLERANCE:
            break
        previous = vector
        vector = residual / raw_beta
        residual = operator.apply(vector) - raw_beta * previous
        alpha = _vdot(operator, cp, vector, residual)
        residual = residual - alpha * vector
        projected[column, column - 1] = raw_beta
        projected[column - 1, column] = raw_beta
        projected[column, column] = alpha
        actual_steps = column + 1

    ritz_values = np.linalg.eigvalsh(projected[:actual_steps, :actual_steps])
    bound = lanczos_bound_from_ritz(
        rule, ritz_values, raw_beta, steps=actual_steps, requested_steps=int(steps), breakdown=False
    )
    lower_bound = bound.lower_bound
    upper_bound = bound.upper_bound
    margin = 0.0 if start is not None else _orbital_term_margin(operator)
    targeted = None
    if margin > 0.0:
        from parsec_python.Eigensolvers.spectral_bounds import filter_bound_policy

        if filter_bound_policy() == "targeted":
            targeted = getattr(_term_holder(operator), "spectral_start_vector", None)
    if targeted is not None:
        # PARSEC_META_GGA_FILTER_BOUND=targeted: a second recurrence from the term's Gershgorin row sums with random
        # signs, which overlap the localized eigenvectors of a spike of vtau (the caller's generator is left as it was)
        from parsec_python.Eigensolvers.spectral_bounds import targeted_signs

        signs = targeted_signs(int(np.asarray(targeted).shape[0]))
        second, _ = _lanczos_upper_bound(
            cp, operator, dimension, steps, rng, rule=rule, start=np.asarray(targeted, dtype=np.float64) * signs
        )
        upper_bound = max(upper_bound, second)
    elif margin > 0.0:
        # A meta-GGA's orbital terms (DeviceBlochOperator.kinetic): the policy of the cluster
        # path (acceleration.Eigensolvers.spectral_bounds.with_orbital_term), max(lanczos,
        # bare + margin), with ``bare`` the Lanczos bound of the same operator without the
        # terms (a second short run from its own start vector; the caller's generator is
        # left as it was).
        holder = _term_holder(operator)
        saved = holder.kinetic
        holder.kinetic = None
        try:
            bare, _ = _lanczos_upper_bound(cp, operator, dimension, steps, np.random.default_rng(20261108), rule=rule)
        finally:
            holder.kinetic = saved
        upper_bound = max(upper_bound, bare + margin)
    if with_middle:
        return float(upper_bound), lower_bound, float(bound.middle)
    return float(upper_bound), lower_bound


def _term_holder(operator):
    """The operator that holds the orbital terms behind the wrappers of the solve (``_CountingOperator``)."""
    while "kinetic" not in vars(operator) and getattr(operator, "_operator", None) is not None:
        operator = operator._operator
    return operator


def _orbital_term_margin(operator) -> float:
    """The Gershgorin bound of a meta-GGA's orbital terms an operator holds (0 without them)."""
    if getattr(operator, "kinetic", None) is None:
        return 0.0
    from parsec_python.Eigensolvers.spectral_bounds import orbital_term_margin

    return orbital_term_margin(operator)


def _chebyshev_filter(
    cp,
    operator,
    block,
    degree: int,
    lower_bound: float,
    upper_bound: float,
    reference_eigenvalue: float,
):
    """Device counterpart of
    :func:`parsec_python.Eigensolvers.chebyshev.chebyshev_filter` (one block, one
    polynomial for every column)."""

    half_span = 0.5 * (upper_bound - lower_bound)
    if half_span <= 0.0:
        raise ValueError("upper_bound must be greater than lower_bound")
    center = 0.5 * (upper_bound + lower_bound)
    denominator = reference_eigenvalue - center
    if denominator == 0.0:
        raise ValueError("reference_eigenvalue cannot equal the interval center")

    sigma_one = half_span / denominator
    sigma = sigma_one
    previous = block.copy()
    current = operator.apply(block)
    current = (current - center * block) * (sigma_one / half_span)

    for _ in range(2, int(degree) + 1):
        sigma_next = 1.0 / (2.0 / sigma_one - sigma)
        following = operator.apply(current)
        following = (
            (following - center * current) * (2.0 / half_span) - sigma * previous
        )
        following = following * sigma_next
        previous, current = current, following
        sigma = sigma_next
    return current


def _orthonormalize(cp, vectors, operator=None):
    if operator is not None and _mpi(operator) is not None:
        return _distributed_orthonormalize(cp, vectors, operator)
    basis, _ = cp.linalg.qr(vectors)
    return basis


def _rayleigh_ritz(cp, operator, basis):
    """Device counterpart of
    :func:`parsec_python.Eigensolvers.rayleigh_ritz.rayleigh_ritz` (whole basis at once)."""

    applied = operator.apply(basis)
    raw_projection = basis.conj().T @ applied
    lower = cp.tril(raw_projection)
    hermitian = lower + cp.tril(lower, -1).conj().T
    eigenvalues, rotations = cp.linalg.eigh(hermitian)
    wavefunctions = basis @ rotations
    return eigenvalues, wavefunctions


def _rayleigh_ritz_in_place(xp, operator, basis, chunk: int):
    """Rayleigh-Ritz with the projection accumulated by column chunks and the
    rotation written over ``basis``.  Returns the Ritz values (host)."""

    dimension, count = basis.shape  # dimension: the rows held here
    projection = xp.empty((count, count), dtype=_basis_dtype(xp, operator))
    for c0 in range(0, count, chunk):
        c1 = min(c0 + chunk, count)
        applied = operator.apply(xp.ascontiguousarray(basis[:, c0:c1]))
        for r0 in range(0, count, chunk):
            r1 = min(r0 + chunk, count)
            projection[r0:r1, c0:c1] = xp.ascontiguousarray(basis[:, r0:r1]).conj().T @ applied
        del applied
    projection = _sum_device(operator, projection)
    lower = xp.tril(projection)
    hermitian = lower + xp.tril(lower, -1).conj().T
    eigenvalues, rotations = _eigh(xp, operator, hermitian)
    row_chunk = _row_chunk(count)
    for r0 in range(0, dimension, row_chunk):
        r1 = min(r0 + row_chunk, dimension)
        basis[r0:r1] = basis[r0:r1] @ rotations
    return np.asarray(_to_host(xp, eigenvalues), dtype=np.float64)


def _generalized_ritz_on(operator) -> bool:
    """Whether a pass of this solver takes :func:`_generalized_ritz_in_place` (``PARSEC_KPOINT_GENERALIZED_RITZ``
    ``auto`` with ``PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all``), on one device or on a basis whose rows the ranks of
    an MPI run share."""
    from .chebff_columns import generalized_ritz_on

    return generalized_ritz_on("device")


def _generalized_ritz_in_place(xp, operator, vectors, chunk: int, requested: int | None = None):
    """The Rayleigh-Ritz of the filtered block ``vectors`` itself, in place of its QR and the Rayleigh-Ritz of the
    orthonormal block (:func:`.chebff_columns.generalized_ritz_routes_setting`).

    ``H X`` once (a chunk of columns at a time, into one block beside ``X``), ``S = X^H X`` and ``A = X^H H X``
    summed over chunks of rows, the equilibrated generalized problem solved with its audit
    (:func:`.chebff_columns._whitened_ritz`), and ``X <- X C`` a chunk of rows at a time.  The residuals
    ``||H x_j - e_j x_j||`` of the ``requested`` lowest pairs, where asked for, come from ``(H X) C``: no further
    application of ``H``.  Returns ``(values, norms)`` (host; ``norms`` None unless asked for) with ``vectors``
    rotated to the Ritz vectors, or ``None`` where the audit refuses the pass, with ``vectors`` as they were.

    On a basis whose rows the ranks of an MPI run share (``operator.mpi``) the two matrices are summed over the
    ranks, the root solves and audits, and its verdict, values and coefficients go to every rank, so that the ranks
    rotate their rows alike, as :func:`_eigh` gives every rank the root's eigenvectors.
    """
    from .chebff_columns import _gram, _residual_squares, _whitened_ritz

    context = _mpi(operator)
    distributed = context is not None and int(getattr(context, "size", 1)) > 1

    rows, count = vectors.shape
    applied = xp.empty_like(vectors)
    for c0 in range(0, count, chunk):
        c1 = min(c0 + chunk, count)
        applied[:, c0:c1] = operator.apply(xp.ascontiguousarray(vectors[:, c0:c1]))
    row_chunk = _row_chunk(count)
    overlap = _gram(xp, vectors, row_chunk)
    projection = xp.zeros((count, count), dtype=vectors.dtype)
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        projection += vectors[r0:r1].conj().T @ applied[r0:r1]
    overlap = _sum_device(operator, overlap)
    projection = _sum_device(operator, projection)
    root = not distributed or int(context.rank) == 0
    found = _whitened_ritz(xp, xp.tril(overlap), xp.tril(projection)) if root else None
    dtype = np.dtype(vectors.dtype)
    del overlap, projection
    if distributed and bool(context.bcast(found is None if root else None)):
        return None
    if not distributed and found is None:
        return None
    if root:
        values, coefficients = found
        host_values = np.ascontiguousarray(np.asarray(_to_host(xp, values), dtype=np.float64))
    if distributed:
        host_coefficients = (
            np.ascontiguousarray(np.asarray(_to_host(xp, coefficients), dtype=dtype))
            if root else np.empty((count, count), dtype=dtype)
        )
        if not root:
            host_values = np.empty(count, dtype=np.float64)
        context.bcast(host_values)
        context.bcast(host_coefficients)
        coefficients = xp.asarray(host_coefficients)
        del host_coefficients
    coefficients = xp.ascontiguousarray(coefficients)
    squares = None
    if requested:
        wanted = xp.ascontiguousarray(coefficients[:, :requested])
        levels = xp.asarray(host_values[:requested])
        squares = xp.zeros(int(requested), dtype=xp.float64)
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        rotated = vectors[r0:r1] @ coefficients
        if squares is not None:
            squares += _residual_squares(xp, applied[r0:r1] @ wanted, rotated[:, :requested], levels)
        vectors[r0:r1] = rotated
        del rotated
    del applied
    norms = None
    if squares is not None:
        partial = np.ascontiguousarray(np.asarray(_to_host(xp, squares), dtype=np.float64))
        norms = np.sqrt(_sum_host(operator, partial))
    return host_values, norms


class _WarmOperator:
    """A small dense Hermitian operator for :func:`warm_generalized_ritz`."""

    def __init__(self, matrix) -> None:
        self.matrix = matrix
        self.shape = tuple(matrix.shape)
        self.real_arithmetic = matrix.dtype.kind == "f"

    def apply(self, block):
        return self.matrix @ block


def warm_generalized_ritz(cp, complex_values: bool = True) -> None:
    """Run :func:`_generalized_ritz_in_place` once on a small complex (or real) block, so that CuPy compiles its
    kernels before a solve asks for them (``PARSEC_CUPY_COMPILE_AHEAD``, :mod:`..backends.compile_ahead`).

    With an empty kernel cache the generalized step compiles a dozen elementwise, indexing and reduction kernels of
    its own (the equilibration and the audit of :func:`.chebff_columns._whitened_ritz`, the triangles of
    :func:`.chebff_columns._gram`, the residual reduction), where the QR of the former route compiled none of them:
    the first SCF iteration of a small k-point input took 1.2-1.4 s longer on an A100.  The blocks have the dtypes,
    layouts and numbers of axes of the solves, so CuPy compiles the same sources; it runs them on a stream of its own
    that does not wait for the default stream, and throws the numbers away.
    """

    rng = np.random.default_rng(20261128)
    rows, count, requested = 64, 8, 4
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        noise = rng.normal(size=(rows, rows)) + (1j * rng.normal(size=(rows, rows)) if complex_values else 0.0)
        hermitian = np.diag(np.linspace(-1.0, 4.0, rows)) + 1.0e-2 * (noise + noise.conj().T)
        raw = rng.normal(size=(rows, count)) + (1j * rng.normal(size=(rows, count)) if complex_values else 0.0)
        basis = np.linalg.qr(raw)[0] * np.logspace(0.0, 2.0, count)[None, :]
        operator = _WarmOperator(cp.asarray(hermitian))
        vectors = cp.ascontiguousarray(cp.asarray(basis))
        _generalized_ritz_in_place(cp, operator, vectors, 4, requested)
        del operator, vectors
        stream.synchronize()


def _residual_norms(xp, operator, vectors, eigenvalues: np.ndarray, chunk: int) -> np.ndarray:
    """``||H y_j - e_j y_j||`` of the columns of ``vectors`` (host array), chunk by chunk."""
    count = int(vectors.shape[1])
    norms = np.empty(count, dtype=np.float64)
    for c0 in range(0, count, chunk):
        c1 = min(c0 + chunk, count)
        block = xp.ascontiguousarray(vectors[:, c0:c1])
        applied = operator.apply(block)
        applied -= block * xp.asarray(np.asarray(eigenvalues[c0:c1], dtype=np.float64))[None, :]
        if applied.dtype == xp.complex128:
            squares = applied.real * applied.real + applied.imag * applied.imag
        else:
            squares = applied * applied
        partial = np.ascontiguousarray(np.asarray(_to_host(xp, squares.sum(axis=0)), dtype=np.float64))
        norms[c0:c1] = np.sqrt(_sum_host(operator, partial))
    return norms


def _to_host(xp, array):
    get = getattr(array, "get", None)
    return get() if get is not None else np.asarray(array)


def _chain(sigma_one: float, initial: float, degree: int):
    """Scalar sequence of the normalized recurrence.

    Returns ``(previous, following)`` lists for the steps ``j = 2 .. degree``
    (the ``sigma_(j-1)`` entering the step and the ``sigma_j`` it produces) and
    the final ``sigma``: the loop of
    :func:`parsec_python.Eigensolvers.chebyshev.chebyshev_filter`.
    """
    sigma = initial
    entering, produced = [], []
    for _ in range(2, degree + 1):
        sigma_next = 1.0 / (2.0 / sigma_one - sigma)
        entering.append(sigma)
        produced.append(sigma_next)
        sigma = sigma_next
    return entering, produced, sigma


def _filter_group_fused(
    xp, operator, source, out, columns: slice, degree: int, center, half_span, sigma_one, entering, produced, chunk, stats=None
):
    """:func:`_filter_group` with every step of the recurrence in the stencil kernel of the operator
    (:meth:`..Hamiltonian.device_bloch.DeviceBlochOperator.chebyshev_step`): the same steps and coefficients, the
    elementwise passes inside the kernel; the applications are counted in ``stats`` (where given)."""
    add = (lambda name, amount: None) if stats is None else stats.add
    start, stop = columns.start, columns.stop
    for c0 in range(start, stop, chunk):
        c1 = min(c0 + chunk, stop)
        local = slice(c0 - start, c1 - start)
        width = c1 - c0
        previous = xp.ascontiguousarray(source[:, c0:c1])
        current = operator.chebyshev_step(previous, None, center, sigma_one / half_span)
        add("applications", 1)
        add("application_columns", width)
        if degree >= 2:
            sigma_before = xp.asarray(np.ascontiguousarray(entering[:, local]))
            sigma_after = xp.asarray(np.ascontiguousarray(produced[:, local]))
            for step in range(degree - 1):
                following = operator.chebyshev_step(
                    current, previous, center, 2.0 / half_span, sigma_before[step], sigma_after[step]
                )
                add("applications", 1)
                add("application_columns", width)
                previous, current = current, following
        del previous
        out[:, c0:c1] = current
        del current


def _filter_group(
    xp,
    operator,
    source,
    out,
    columns: slice,
    degree: int,
    center: float,
    half_span: float,
    sigma_one: float,
    entering: np.ndarray,
    produced: np.ndarray,
    chunk: int,
):
    """Chebyshev recurrence for ``source[:, columns]`` with a scalar sequence per column.

    ``entering`` and ``produced`` are ``(degree - 1, columns)`` arrays: column
    ``j`` follows the sigma sequence of the memory block it belongs to, so the
    columns of several blocks are filtered together (one wide application per
    step) with the very coefficients the block-by-block reference uses.
    """
    if getattr(operator, "fused_sector_recurrence", False):
        # a sector of a k-point with its gathered stencil (..Hamiltonian.sector_bloch_stencil): the steps in its kernel
        return _filter_group_fused(
            xp, operator, source, out, columns, degree, center, half_span, sigma_one, entering, produced, chunk,
            getattr(operator, "_stats", None),
        )
    start, stop = columns.start, columns.stop
    for c0 in range(start, stop, chunk):
        c1 = min(c0 + chunk, stop)
        local = slice(c0 - start, c1 - start)
        block = xp.ascontiguousarray(source[:, c0:c1])
        previous = block.copy()
        current = operator.apply(block)
        current -= center * block
        current *= sigma_one / half_span
        del block
        if degree >= 2:
            sigma_before = xp.asarray(entering[:, local])
            sigma_after = xp.asarray(produced[:, local])
            for step in range(degree - 1):
                following = operator.apply(current)
                following -= center * current
                following *= 2.0 / half_span
                following -= sigma_before[step][None, :] * previous
                following *= sigma_after[step][None, :]
                previous, current = current, following
        del previous
        out[:, c0:c1] = current
        del current


def _filter_merged(
    xp,
    operator,
    source,
    out,
    columns: slice,
    degrees: np.ndarray,
    center: float,
    half_span: float,
    sigma_one: float,
    entering: np.ndarray,
    produced: np.ndarray,
    chunk: int,
    fused: bool = False,
    stats=None,
):
    """The recurrence of ``source[:, columns]`` with every column to its own degree (``PARSEC_KPOINT_FILTER_MERGE``).

    ``degrees`` (one per column) ascend along the columns, as the degrees of the memory blocks of a later filter do.
    The columns of every degree are filtered in the same launches while they are in the recurrence; a column leaves
    it after its degree, so that PARSEC's split (the lower blocks at ``p - delta``, the others at ``p + delta``) takes
    ``p - delta`` launches of all the columns and ``2 delta`` of the upper ones instead of ``p - delta`` launches of
    the lower and ``p + delta`` of the upper columns.  The chunks are cut from the last column, so that the trailing
    columns still in the recurrence at a step take the fewest launches of ``chunk`` columns.  Every column takes the
    steps and coefficients of :func:`_filter_group` (``fused``: of :func:`_filter_group_fused`, the applications
    counted in ``stats``); ``entering`` and ``produced`` are ``(largest degree - 1, columns)``, the rows beyond the
    degree of a column unread.  ``out`` may be ``source`` (every chunk is read before any of its columns is written).
    """
    add = (lambda name, amount: None) if stats is None else stats.add
    start, stop = columns.start, columns.stop
    degrees = np.asarray(degrees, dtype=np.int64).reshape(-1)
    if degrees.size != stop - start or (degrees.size and (degrees[0] < 1 or np.any(np.diff(degrees) < 0))):
        raise ValueError("the degrees of a merged filter must be at least 1 and ascend along its columns")
    chunk = max(1, int(chunk))
    for c1 in range(stop - ((stop - start - 1) // chunk) * chunk, stop + 1, chunk):
        c0 = max(start, c1 - chunk)
        own = degrees[c0 - start : c1 - start]
        width = c1 - c0
        if fused:
            previous = xp.ascontiguousarray(source[:, c0:c1])
            current = operator.chebyshev_step(previous, None, center, sigma_one / half_span)
            add("applications", 1)
            add("application_columns", width)
        else:
            block = xp.ascontiguousarray(source[:, c0:c1])
            previous = block.copy()
            current = operator.apply(block)
            current -= center * block
            current *= sigma_one / half_span
            del block
        done = 0  # the leading columns of the chunk out of the recurrence
        reached = 1
        sigma_before = sigma_after = None
        while True:
            leaving = int(np.searchsorted(own, reached, side="right")) - done
            if leaving > 0:
                out[:, c0 + done : c0 + done + leaving] = current[:, :leaving]
                done += leaving
                if done == width:
                    break
                current = xp.ascontiguousarray(current[:, leaving:])
                previous = xp.ascontiguousarray(previous[:, leaving:])
                sigma_before = sigma_after = None
            if sigma_before is None:
                part = slice(c0 - start + done, c1 - start)
                sigma_before = xp.asarray(np.ascontiguousarray(entering[:, part]))
                sigma_after = xp.asarray(np.ascontiguousarray(produced[:, part]))
            step = reached - 1
            if fused:
                following = operator.chebyshev_step(
                    current, previous, center, 2.0 / half_span, sigma_before[step], sigma_after[step]
                )
                add("applications", 1)
                add("application_columns", width - done)
            else:
                following = operator.apply(current)
                following -= center * current
                following *= 2.0 / half_span
                following -= sigma_before[step][None, :] * previous
                following *= sigma_after[step][None, :]
            previous, current = current, following
            reached += 1
        del previous, current


def _column_sequences(blocks, sigma_one: float, reset: bool):
    """``(degrees, entering, produced)`` of every column of the later filter of ``blocks`` (their columns in order):
    the degree of its block and the sigma sequence of its block, carried from one block to the next unless ``reset``
    (the sequences of :func:`_subspace_step`), as ``(largest degree - 1, columns)`` arrays for :func:`_filter_merged`."""
    count = int(blocks[-1].stop)
    top = max(int(block.degree) for block in blocks)
    degrees = np.empty(count, dtype=np.int64)
    entering = np.zeros((max(top - 1, 0), count))
    produced = np.zeros((max(top - 1, 0), count))
    carried: float | None = None
    for block in blocks:
        initial = sigma_one if (reset or carried is None) else carried
        before, after, final = _chain(sigma_one, initial, int(block.degree))
        carried = final
        degrees[block.start : block.stop] = int(block.degree)
        if block.degree > 1:
            entering[: block.degree - 1, block.start : block.stop] = np.asarray(before)[:, None]
            produced[: block.degree - 1, block.start : block.stop] = np.asarray(after)[:, None]
    return degrees, entering, produced


def _check_finite(xp, array, operator=None) -> None:
    bad = np.array([0.0 if all_finite(array) else 1.0])
    if operator is not None:
        bad = _sum_host(operator, bad)  # every rank must take the same decision
    if bad[0] > 0.0:
        raise FloatingPointError("Chebyshev recurrence produced nonfinite values")


# ------------------------------------------------------------------- first solve
def place_start_columns(xp, vectors, saved) -> None:
    """Write the saved columns ``saved`` (host or device, ``(rows, kept)``) into the leading columns of the random
    start ``vectors`` and scale the columns behind them to about unit norm, as the saved have
    (:func:`..sector_growth.new_column_scale`)."""
    rows, columns = map(int, vectors.shape)
    kept = min(int(saved.shape[1]), columns)
    if kept:
        vectors[:, :kept] = xp.asarray(saved[:, :kept])
    if kept < columns:
        vectors[:, kept:] *= start_column_scale(rows, xp.iscomplexobj(vectors))


def start_column_scale(rows: int, complex_values: bool) -> float:
    """The factor that gives a column of the random start (uniform in [-1, 1], real and imaginary parts where
    ``complex_values``) about unit norm, as saved Ritz vectors have."""
    from .sector_growth import new_column_scale

    return new_column_scale(rows) / (np.sqrt(2.0) if complex_values and rows >= 3 else 1.0)


def _first_solve(
    xp,
    operator,
    working: int,
    settings: ChebFFSettings,
    chunk: int,
    stats: _Stats,
    *,
    max_cycles: int | None = None,
    converged: Callable[[Any, np.ndarray], bool] | None = None,
    resume: "list | None" = None,
    cursor_out: "list[FirstSolveCursor] | None" = None,
    start: "list | None" = None,
    plan: "Callable[[np.ndarray, float, float], np.ndarray | None] | None" = None,
):
    """CHEBFF from a random start: ``filter_cycles`` cycles, plus more (up to ``max_cycles`` in all)
    while ``converged(vectors, eigenvalues)`` says the pairs are not yet converged.  ``plan(eigenvalues, lower,
    upper)``, after a cycle that ``converged`` tested and found unconverged, gives the degree of every column in the
    next cycle (``PARSEC_FIRST_SOLVE_LOCKING``: 0 for the converged leading columns, which stay as they are,
    :func:`parsec_python.Eigensolvers.filter_plan.converged_solve_degrees`), ``None`` the degree of the settings for
    all.  ``resume``: the list
    ``[vectors, cursor]`` of earlier cycles, which go on from there as the same loop would; it is emptied, so that
    no reference keeps the starting basis on the device during the first filter.
    ``cursor_out`` receives the :class:`FirstSolveCursor` after the last cycle.  ``start``: a list holding the saved
    columns of a basis that grows (a k-point sector, :func:`place_start_columns`), which replace the leading columns
    of the random start; it is emptied."""
    if resume is None:
        dimension = int(operator.shape[0])
        rows = _local_rows(operator, dimension)
        context = _mpi(operator)
        # each rank draws its own rows: the start of a distributed basis depends on the number of ranks
        rng = xp.random.default_rng(settings.random_seed + (0 if context is None else 7919 * context.rank))
        real = _real_arithmetic(operator)
        vectors = xp.empty((rows, working), dtype=_basis_dtype(xp, operator))
        for c0 in range(0, working, START_COLUMNS):
            c1 = min(c0 + START_COLUMNS, working)
            if real:
                vectors[:, c0:c1] = rng.uniform(-1.0, 1.0, (rows, c1 - c0))
                continue
            vectors[:, c0:c1] = rng.uniform(-1.0, 1.0, (rows, c1 - c0)) + 1j * rng.uniform(
                -1.0, 1.0, (rows, c1 - c0)
            )
        if start:
            place_start_columns(xp, vectors, start.pop())
        bound_rng = np.random.default_rng(settings.random_seed + 1)
        bound_rule, bound_steps = bound_request(settings)
        with stats.timed("lanczos_seconds"):
            upper_bound, smallest_ritz = _lanczos_upper_bound(
                xp, operator, dimension, bound_steps, bound_rng, rule=bound_rule
            )
        # chebff.f90z: lowb = (lowb0 + (lowb0 + upperb)) / 3
        lower_bound = (2.0 * smallest_ritz + upper_bound) / 3.0
        first_cycle = 0
    else:
        vectors, cursor = resume
        resume.clear()
        lower_bound, upper_bound, smallest_ritz = cursor.lower_bound, cursor.upper_bound, cursor.smallest_ritz
        first_cycle = int(cursor.cycles)

    eigenvalues = np.empty(working, dtype=float)
    total_cycles = settings.filter_cycles if converged is None else max(settings.filter_cycles, int(max_cycles or 0))
    made = first_cycle
    degrees = None
    for cycle in range(first_cycle, total_cycles):
        half_span = 0.5 * (upper_bound - lower_bound)
        if half_span <= 0.0:
            raise ValueError("upper_bound must be greater than lower_bound")
        center = 0.5 * (upper_bound + lower_bound)
        denominator = smallest_ritz - center
        if denominator == 0.0:
            raise ValueError("reference_eigenvalue cannot equal the interval center")
        sigma_one = half_span / denominator
        runs = [(0, working, int(settings.polynomial_degree))] if degrees is None else degree_runs(degrees)
        with stats.timed("filter_seconds"):
            filtered = xp.empty_like(vectors)
            for run_start, run_stop, run_degree in runs:
                if run_degree == 0:
                    # the locked leading columns of a converged first solve: as they are
                    filtered[:, run_start:run_stop] = vectors[:, run_start:run_stop]
                    stats.add("locked_columns", run_stop - run_start)
                    continue
                entering, produced, _ = _chain(sigma_one, sigma_one, run_degree)
                shape = (len(entering), run_stop - run_start)
                _filter_group(
                    xp,
                    operator,
                    vectors,
                    filtered,
                    slice(run_start, run_stop),
                    run_degree,
                    center,
                    half_span,
                    sigma_one,
                    np.broadcast_to(np.asarray(entering)[:, None], shape),
                    np.broadcast_to(np.asarray(produced)[:, None], shape),
                    chunk,
                )
            del vectors
        _check_finite(xp, filtered[:, :1], operator)
        # the first cycle filters the random start (a block of condition up to 1e10): its QR; from the second
        # cycle on the filter starts from Ritz vectors, as a SUBSPACE step does
        holder = [filtered]
        del filtered
        vectors, eigenvalues, _ = _ritz_pass(
            xp, operator, holder, chunk, stats, None, generalized=cycle > 0 and _generalized_ritz_on(operator)
        )
        if eigenvalues.shape != (working,):
            raise RuntimeError("Rayleigh-Ritz changed the CHEBFF working-subspace dimension")
        smallest_ritz = float(eigenvalues[0])
        largest_ritz = float(eigenvalues[-1])
        if largest_ritz >= upper_bound:
            new_upper = largest_ritz + 0.5 * (largest_ritz - upper_bound) + 1.0
            new_lower = min(lower_bound, (3.0 * lower_bound + new_upper) / 4.0)
            lower_bound, upper_bound = new_lower, new_upper
        else:
            lower_bound = min(
                largest_ritz + 0.001 * (upper_bound - smallest_ritz),
                largest_ritz + 0.05 * abs(largest_ritz),
            )
        made = cycle + 1
        if converged is not None and cycle + 1 >= settings.filter_cycles:
            if converged(vectors, eigenvalues):
                stats.add("extra_cycles", cycle + 1 - max(settings.filter_cycles, first_cycle))
                break
            if cycle + 1 == total_cycles:
                stats.add("extra_cycles", cycle + 1 - max(settings.filter_cycles, first_cycle))
            elif plan is not None:
                degrees = plan(eigenvalues, lower_bound, upper_bound)
    if cursor_out is not None:
        cursor_out.append(FirstSolveCursor(float(lower_bound), float(upper_bound), float(smallest_ritz), made))
    return vectors, eigenvalues


# ----------------------------------------------------------------- later solves
@dataclass(frozen=True)
class _Bounds:
    """The short-Lanczos numbers that :func:`subspace_filter_bounds` reads."""

    upper_bound: float
    lower_bound: float
    middle: float


def _next_filter_lower_bound(state: SpinorEigvalState) -> float:
    largest_saved_ritz = float(np.max(state.eigenvalues))
    if state.first_filter or state.filter_lower_bound is None:
        return max(largest_saved_ritz, 0.0)
    return max(float(state.filter_lower_bound), largest_saved_ritz)


def _subspace_step(
    xp, operator, state: SpinorEigvalState, settings: SubspaceSettings, chunk: int, stats: _Stats,
    residual_states: int | None = None,
):
    """One later-SCF SUBSPACE update of ``state`` (see the module docstring).

    Returns the Ritz vectors, values, the lower bound and degree of the filter, and the residual norms of the
    ``residual_states`` lowest pairs where the generalized Rayleigh-Ritz formed them (else None).
    """
    dimension = state.operator_dimension
    working = state.working_states
    bound_rng = np.random.default_rng(settings.random_seed + state.filters_completed)
    bound_rule, bound_steps = bound_request(settings)
    with stats.timed("lanczos_seconds"):
        upper_bound, smallest, middle = _lanczos_upper_bound(
            xp, operator, dimension, bound_steps, bound_rng, with_middle=True, rule=bound_rule
        )
    # The lower-bound rule of every SUBSPACE filter (Smart_Subspace; the default
    # "monotone" is _next_filter_lower_bound with this upper bound).
    lower_bound, upper_bound = subspace_filter_bounds(
        settings.lower_bound_rule,
        float(np.max(state.eigenvalues)),
        state.filter_lower_bound,
        state.first_filter,
        _Bounds(upper_bound, smallest, middle),
    )
    degree = _adapt_polynomial_degree(settings.polynomial_degree, lower_bound, upper_bound)
    # PARSEC's split, or the degrees of the Ritz values (PARSEC_FILTER_DEGREE_PLAN=rate).
    blocks = later_filter_blocks(
        settings, state.eigenvalues, lower_bound, upper_bound, degree, working, first_pass=state.first_filter,
        minimum_run=chunk,
    )

    half_span = 0.5 * (upper_bound - lower_bound)
    center = 0.5 * (upper_bound + lower_bound)
    sigma_one = half_span / (lower_bound - center)  # the reference is the lower edge: -1
    if kpoint_filter_merge_setting() == "auto":
        # PARSEC_KPOINT_FILTER_MERGE: the columns of every degree in the same launches, each to its own degree
        degrees, entering, produced = _column_sequences(blocks, sigma_one, settings.reset_recurrence_per_block)
        with stats.timed("filter_seconds"):
            filtered = xp.empty_like(state.vectors)
            _filter_merged(
                xp, operator, state.vectors, filtered, slice(0, working), degrees, center, half_span, sigma_one,
                entering, produced, chunk, fused=bool(getattr(operator, "fused_sector_recurrence", False)),
                stats=getattr(operator, "_stats", None),
            )
            state.vectors = None  # consumed
        _check_finite(xp, filtered[:, :1], operator)
        # the Rayleigh-Ritz pass of the other filter (PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES): the generalized step
        # where it is asked for, else the orthonormalization and the Rayleigh-Ritz of the orthonormal block
        holder = [filtered]
        del filtered
        vectors, eigenvalues, norms = _ritz_pass(xp, operator, holder, chunk, stats, residual_states)
        if eigenvalues.shape != (working,):
            raise RuntimeError("Rayleigh-Ritz changed the filtered subspace's eigenvalue count")
        return vectors, eigenvalues, lower_bound, degree, norms
    # Per block: the sigma it starts from.  The reference carries sigma from one block to
    # the next (reset_recurrence_per_block=False); the sequence does not depend on the data.
    per_column_entering: dict[int, list[np.ndarray]] = {}
    per_column_produced: dict[int, list[np.ndarray]] = {}
    carried: float | None = None
    for block in blocks:
        initial = sigma_one if (settings.reset_recurrence_per_block or carried is None) else carried
        entering, produced, final = _chain(sigma_one, initial, block.degree)
        carried = final
        width = block.stop - block.start
        per_column_entering.setdefault(block.degree, []).append(
            np.repeat(np.asarray(entering)[:, None], width, axis=1)
        )
        per_column_produced.setdefault(block.degree, []).append(
            np.repeat(np.asarray(produced)[:, None], width, axis=1)
        )

    with stats.timed("filter_seconds"):
        filtered = xp.empty_like(state.vectors)
        for group_degree in sorted({block.degree for block in blocks}):
            members = [block for block in blocks if block.degree == group_degree]
            start, stop = members[0].start, members[-1].stop
            if sum(block.stop - block.start for block in members) != stop - start:
                raise RuntimeError("blocks of equal degree are not contiguous")
            _filter_group(
                xp,
                operator,
                state.vectors,
                filtered,
                slice(start, stop),
                int(group_degree),
                center,
                half_span,
                sigma_one,
                np.concatenate(per_column_entering[group_degree], axis=1),
                np.concatenate(per_column_produced[group_degree], axis=1),
                chunk,
            )
        state.vectors = None  # consumed
    _check_finite(xp, filtered[:, :1], operator)
    holder = [filtered]
    del filtered
    vectors, eigenvalues, norms = _ritz_pass(xp, operator, holder, chunk, stats, residual_states)
    if eigenvalues.shape != (working,):
        raise RuntimeError("Rayleigh-Ritz changed the filtered subspace's eigenvalue count")
    return vectors, eigenvalues, lower_bound, degree, norms


def _ritz_pass(xp, operator, holder: list, chunk: int, stats: _Stats, residual_states: int | None, generalized=None):
    """The Rayleigh-Ritz pass of the filtered block ``holder[0]``, which it takes out of ``holder``: the generalized
    step of :func:`_generalized_ritz_in_place` where :func:`_generalized_ritz_on` says so (``generalized`` None) or
    ``generalized`` is true, else (and for a block its audit refuses) the orthonormalization, after which the
    filtered block is released as before, and the Rayleigh-Ritz of the orthonormal block.  Returns
    ``(vectors, values, norms)``; ``norms`` as :func:`_generalized_ritz_in_place` gives them, None on the other
    route."""
    filtered = holder.pop()
    if generalized is None:
        generalized = _generalized_ritz_on(operator)
    if generalized:
        with stats.timed("ritz_seconds"):
            done = _generalized_ritz_in_place(xp, operator, filtered, chunk, residual_states)
        if done is not None:
            stats.add("generalized_ritz_passes", 1)
            return filtered, done[0], done[1]
        stats.add("generalized_ritz_fallbacks", 1)
    with stats.timed("orthonormalize_seconds"):
        vectors = _orthonormalize(xp, filtered, operator)
        del filtered
    with stats.timed("ritz_seconds"):
        eigenvalues = _rayleigh_ritz_in_place(xp, operator, vectors, chunk)
    return vectors, eigenvalues, None


# ---------------------------------------------------------------------- driver
def _residual_period() -> int:
    """Every how many SCF solves the residuals of the requested pairs are measured
    (``PARSEC_KPOINT_RESIDUALS``: 0 never, 1 every solve, the default, N every Nth)."""
    text = os.environ.get("PARSEC_KPOINT_RESIDUALS", "1").strip()
    if not text.isdigit():
        raise ValueError(f"PARSEC_KPOINT_RESIDUALS must be a non-negative integer, not {text!r}")
    return int(text)


def solve_spinor_eigval(
    operator: Any,
    requested_states: int,
    *,
    settings,
    state: SpinorEigvalState | None = None,
    xp=None,
    sync: Callable[[], None] | None = None,
    converge_first: bool = False,
    tolerance: float | None = None,
    max_extra_cycles: int | None = None,
    residual_period: int | None = None,
    reported: ReportedFirstSolve | None = None,
    start=None,
) -> SpinorEigvalResult:
    """One eigensolve of the SCF loop (``solve_eigval``'s policy on the device).

    ``operator`` exposes ``shape`` and ``apply(block)`` on device blocks
    ``(dimension, vectors)``.  ``settings`` is an ``EigvalSettings`` (only its
    ``chebff``, ``subspace`` and ``safety_buffer`` are read).  With ``state=None``
    the first solve (CHEBFF) runs, otherwise one SUBSPACE step.

    ``converge_first`` makes the first solve a *converged* one, the device counterpart of CHEBDAV:
    CHEBFF cycles continue beyond ``filter_cycles`` until the residuals ``||H x - e x||`` of the
    requested pairs fall below ``tolerance * max|e|`` (CHEBDAV's relative test; default
    ``settings.chebdav.convergence_tolerance``) or ``max_extra_cycles`` more cycles (default 24,
    ``PARSEC_KPOINT_EXTRA_CYCLES``) were made.  More CHEBFF cycles from a random start converge the
    upper requested states much faster than SUBSPACE steps (measured on GaAs bands: 8 SUBSPACE steps
    left residuals of 1e-1 Ry that 10 CHEBFF cycles bring to 6e-4 Ry).  The state it returns continues
    as an ordinary subspace state, and the residuals come back in ``residual_norms``.  Under
    ``PARSEC_FIRST_SOLVE_LOCKING`` (``on``, ``auto`` from its floor of columns) the leading requested pairs whose
    residuals passed the test of a cycle are kept as they are in the next one
    (:func:`parsec_python.Eigensolvers.filter_plan.converged_solve_degrees`).

    ``residual_period`` (default ``PARSEC_KPOINT_RESIDUALS``, 1) measures the residuals of the
    requested Ritz pairs after every Nth solve, one more application of the operator to the
    requested block (about 1/16 of a solve at filter degree 15); 0 measures them only where the
    first solve's convergence test needs them.

    ``reported`` (with ``converge_first``): a first solve in the two parts of :class:`ReportedFirstSolve`, whose
    test covers only the pairs the caller can report; ``None``: the test of all the requested pairs.

    ``start``: for a first solve (no reusable ``state``) of a basis that grows, the saved columns ``(rows, kept)``
    (host or device) of its former basis, which replace the leading columns of the random start
    (``PARSEC_KPOINT_SECTOR_WARM_GROWTH``, :func:`place_start_columns`); a solve that continues earlier cycles or makes
    a SUBSPACE step does not read it.
    """
    if xp is None:
        xp, _ = require_cupy()
        if sync is None:
            sync = xp.cuda.Device().synchronize
    stats = _Stats(sync)
    counted = _CountingOperator(operator, stats)
    dimension = int(operator.shape[0])
    working = min(int(requested_states) + int(settings.safety_buffer), dimension)
    if not 1 <= requested_states <= dimension:
        raise ValueError(f"requested_states must be between 1 and {dimension}, got {requested_states}")
    chunk = _filter_columns()
    period = _residual_period() if residual_period is None else int(residual_period)

    reusable = (
        state is not None
        and state.vectors is not None
        and state.operator_dimension == dimension
        and state.working_states == working
    )
    resume = None
    cursor_out: list[FirstSolveCursor] | None = None
    if reported is not None:
        if not converge_first:
            raise ValueError("a first solve with a test of the reported pairs needs converge_first")
        cursor_out = []
        if reported.count is not None:
            if not reusable or state.cursor is None:
                raise ValueError("more CHEBFF cycles need the state of the cycles before them")
            resume = [state.vectors, state.cursor]
            state.vectors = None  # consumed
    if not reusable or reported is not None:
        residuals = None
        converged = None
        extra = 0
        if converge_first:
            relative = float(settings.chebdav.convergence_tolerance if tolerance is None else tolerance)
            if max_extra_cycles is None:
                # PARSEC_KPOINT_EXTRA_CYCLES (default 24): an invalid value is an error, as on the host solver
                from parsec_python.Eigensolvers.eigval import first_solve_extra_cycles

                max_extra_cycles = first_solve_extra_cycles()
            extra = int(max_extra_cycles)
            seen: list[np.ndarray] = []
            # PARSEC_FIRST_SOLVE_LOCKING: the tolerance of the last test, for the degrees of the next cycle
            limit: list[float] = []

            def converged(basis, values):
                with stats.timed("residual_seconds"):
                    norms = _residual_norms(
                        xp, counted, basis[:, :requested_states], values[:requested_states], chunk
                    )
                seen.append(norms)
                scale = max(float(np.max(np.abs(values[:requested_states]))), 1.0e-8)
                limit[:] = [relative * scale]
                if reported is None:
                    return bool(norms.max() <= relative * scale)
                if reported.count is None:
                    return False  # the fixed cycles: the caller tests them against the levels of every sector
                within = np.asarray(values[:requested_states], dtype=float) - norms <= reported.cut
                within[: int(reported.count)] = True
                tested = norms[within]
                return tested.size == 0 or bool(tested.max() <= relative * scale)

        plan = None
        if converge_first and first_solve_locks(working, dimension, settings):

            def plan(values, lower, upper):
                if not seen or not limit:
                    return None
                return converged_solve_degrees(seen[-1], limit[0], working, int(settings.chebff.polynomial_degree))

        vectors, eigenvalues = _first_solve(
            xp,
            counted,
            working,
            settings.chebff,
            chunk,
            stats,
            max_cycles=settings.chebff.filter_cycles + (0 if reported is not None and reported.count is None else extra),
            converged=converged,
            resume=resume,
            cursor_out=cursor_out,
            start=None if start is None or resume is not None else [start],
            plan=plan,
        )
        if converge_first:
            residuals = seen[-1] if seen else None
        new_state = SpinorEigvalState(
            vectors=vectors,
            eigenvalues=eigenvalues,
            working_states=working,
            operator_dimension=dimension,
            first_filter=True,
            filter_lower_bound=None,
            filters_completed=0,
            cursor=cursor_out[-1] if cursor_out else None,
        )
        stats.add("first_solves", 1)
        if residuals is None and period > 0:
            with stats.timed("residual_seconds"):
                residuals = _residual_norms(
                    xp, counted, vectors[:, :requested_states], eigenvalues[:requested_states], chunk
                )
    else:
        measured = period > 0 and (state.filters_completed + 1) % period == 0
        vectors, eigenvalues, lower_bound, degree, formed = _subspace_step(
            xp, counted, state, settings.subspace, chunk, stats, int(requested_states) if measured else None
        )
        new_state = SpinorEigvalState(
            vectors=vectors,
            eigenvalues=eigenvalues,
            working_states=working,
            operator_dimension=dimension,
            first_filter=False,
            filter_lower_bound=lower_bound,
            filters_completed=state.filters_completed + 1,
        )
        stats.add("subspace_steps", 1)
        stats.add("polynomial_degree", degree)
        residuals = formed
        if residuals is None and period > 0 and new_state.filters_completed % period == 0:
            with stats.timed("residual_seconds"):
                residuals = _residual_norms(
                    xp, counted, vectors[:, :requested_states], eigenvalues[:requested_states], chunk
                )
    return SpinorEigvalResult(
        eigenvalues=eigenvalues[:requested_states].copy(),
        vectors=new_state.vectors[:, :requested_states],
        state=new_state,
        stats=dict(stats.values),
        residual_norms=residuals,
    )


def run_chebff_spinor(operator, wanted_states, *, settings=None, state=None, xp=None, sync=None):
    """First-solve-only entry point kept for earlier callers (CHEBFF cycles)."""
    from parsec_python.Eigensolvers.eigval import EigvalSettings

    eig = EigvalSettings(
        safety_buffer=0,
        initial_method="chebff",
        chebff=settings if settings is not None else ChebFFSettings(),
    )
    return solve_spinor_eigval(operator, wanted_states, settings=eig, state=None, xp=xp, sync=sync)


def cupy_spinor_eigenproblem_solver(
    operator: Any,
    requested_states: int,
    *,
    settings,
    state: SpinorEigvalState | None = None,
) -> SpinorEigvalResult:
    """``eigenproblem_solver`` hook of
    :func:`parsec_python.SCF.self_consistent_soc.run_self_consistent_soc`."""
    return solve_spinor_eigval(operator, requested_states, settings=settings, state=state)


def spinor_density_on_device(xp, spinors, occupations: np.ndarray, volume_element: float) -> np.ndarray:
    """``rho = (1/dV) sum_n f_n (|psi_n,up|^2 + |psi_n,down|^2)`` computed where the
    spinors are; only the grid-length density comes back to the host."""
    dimension = int(spinors.shape[0])
    n = dimension // 2
    occupations = np.asarray(occupations, dtype=np.float64)
    total = xp.zeros(dimension, dtype=xp.float64)
    chunk = _filter_columns()
    for c0 in range(0, occupations.size, chunk):
        c1 = min(c0 + chunk, occupations.size)
        if not np.any(occupations[c0:c1]):
            continue
        block = spinors[:, c0:c1]
        total += (block.real * block.real + block.imag * block.imag) @ xp.asarray(occupations[c0:c1])
    density = total[:n] + total[n:]
    return np.asarray(_to_host(xp, density), dtype=np.float64) / volume_element


__all__ = [
    "ChebFFSpinorResult",
    "ChebFFSpinorState",
    "SpinorEigvalResult",
    "SpinorEigvalState",
    "cupy_spinor_eigenproblem_solver",
    "run_chebff_spinor",
    "solve_spinor_eigval",
    "spinor_density_on_device",
]
