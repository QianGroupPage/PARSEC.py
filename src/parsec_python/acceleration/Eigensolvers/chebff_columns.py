"""The complex eigenproblem of one k-point with its basis shared by the ranks of a pool, column by column (a real one
where the operator is real, ``real_arithmetic``: the Gamma point and the psi gauge of a time-reversal invariant point,
:mod:`..SCF.kpoint_real`; every array of the solve then float64).

:func:`.chebff_spinor.solve_spinor_eigval` solves a Bloch Hamiltonian on one device: the first SCF
iteration runs CHEBFF (``filter_cycles`` cycles of filter and Rayleigh-Ritz from a random start: the first
cycle orthonormalizes its filtered random block by QR, the later ones take the Rayleigh-Ritz of the filtered
block itself, :func:`generalized_ritz_routes_setting`), every later one a single SUBSPACE step on the saved
Ritz vectors, which takes the Rayleigh-Ritz of its filtered block as well.  Here the ``N x m``
basis (``m = requested + buffer``) is shared by the ``p`` ranks of a communicator (a *pool* of
:mod:`..SCF.kpoint_pools`), one GPU each, with the same policy and the same numbers up to round-off:

* rank ``r`` holds **all N grid rows of its columns**: its share of the low-degree and its share of
  the high-degree filter blocks (:class:`ColumnLayout`), so that the filter work of the ranks is
  balanced in the SUBSPACE steps, whose two halves are filtered at degrees ``d -/+ delta``;
* every rank holds a full replica of the device Bloch operator
  (:class:`..Hamiltonian.device_bloch.DeviceBlochOperator`) and filters its own columns **without
  communication**; the start basis is the random stream of the one-device solve, which every rank
  replays, keeping its columns; the Lanczos bound of the filter interval is the pool root's;
* one Rayleigh-Ritz pass of the rows route (:func:`_generalized_ritz_rows`, the default under
  ``PARSEC_KPOINT_GENERALIZED_RITZ=auto`` with ``PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all``) moves the
  basis between columns and blocks of rows three times (:meth:`ColumnGroup.to_rows`,
  :meth:`ColumnGroup.to_columns`: ``Alltoallv`` in rounds of at most ``PARSEC_MPI_SHARED_EXCHANGE_BYTES``
  per rank)::

      X (columns, filtered) -> rows;  H X on the own columns  ->  rows;  S = X^H X and A = X^H (H X)
      summed over the ranks;  on the pool root R^H R = D S D (D = diag(S)^-1/2),
      R^-H D A D R^-1 = V diag(e) V^H, C = D R^-1 V, broadcast;  X <- X C and the residuals
      ||H x_j - e_j x_j|| from (H X) C on the rows  ->  columns.

  A filtered basis of Ritz vectors has nearly orthogonal columns of very different lengths, so the
  equilibrated ``S`` is well conditioned.  A pass whose factor fails or misses the audit of
  :func:`_whitened_ritz`, the first cycle of a first solve (a filtered random start, of ``cond(X)`` up to
  ``1e10``) and every pass under the former values take the orthonormalization first, four moves::

      X (columns, filtered) -> rows;  X <- X R^-1  (shifted Cholesky QR, three passes: R^H R = X^H X
      summed over the ranks, the factor on the pool root)  ->  columns;  H X on the own columns  ->
      rows;  A = X^H (H X) summed over the ranks, A = V diag(e) V^H on the pool root, V broadcast;
      X <- X V and the residuals from (H X) V on the rows  ->  columns.

  Either way the residuals cost no further application of ``H``.  The block route
  (``PARSEC_KPOINT_RITZ``, :func:`_orthonormal_ritz_block`) takes the same algebra with one share of the
  basis and moves of its own.

The small dense steps (Cholesky factor and its inverse, ``eigh``) run on the pool root and are
broadcast, so the ranks of a pool agree bit for bit; the sums over the ranks are ``Allreduce``.  The
exchanges and broadcasts hand device arrays to MPI where ``MPICH_GPU_SUPPORT_ENABLED=1``
(:func:`.mpi_shared_basis.shared_transport`), else they go through the host; the sums of the
``m x m`` matrices go through the host unless ``PARSEC_MPI_CUDA_AWARE_REDUCE=1``, as those of the
row-distributed solver (:mod:`..Parallel.mpi`: on Cray MPICH a device-buffer ``Allreduce`` of a few MB
cost three times the host-staged one).  The seconds of every collective start after the device has
finished the work queued before it, so that they count the communication only.  Everything uses only
operations NumPy and CuPy share, so the tests run this code on the host with a communicator of threads.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from parsec_python.Eigensolvers.filter_plan import (
    converged_solve_degrees,
    degree_runs,
    first_solve_locks,
    kpoint_filter_merge_setting,
    later_filter_blocks,
)
from parsec_python.Eigensolvers.spectral_bounds import bound_request
from parsec_python.Eigensolvers.subspace import _adapt_polynomial_degree, subspace_filter_bounds

from ..backends.device_checks import all_finite
from .chebff_spinor import (
    _Bounds,
    SpinorEigvalResult,
    SpinorEigvalState,
    _chain,
    _CountingOperator,
    START_COLUMNS,
    _filter_columns,
    start_column_scale,
    _filter_group,
    _filter_group_fused,
    _filter_merged,
    _lanczos_upper_bound,
    _real_arithmetic,
    _residual_period,
    _row_chunk,
    _solve_triangular_inverse,
    _Stats,
)
from .mpi_shared_basis import exchange_bytes, row_edges, shared_transport

# Columns per chunk of the filter, of H X and of the residuals of a pool where PARSEC_SPINOR_FILTER_COLUMNS names
# none.  The recurrence holds five chunks at once (the three of the recurrence, the projector product and its
# contiguous copy).  Measured on 16 A100 (bulk diamond, same nodes, 32 against 64, the start basis the same):
# 1,000 atoms 2x2x2 69.7 / 67.7 s and 23.0 / 25.1 GiB, 4x4x4 138.3 / 162.1 s and 25.8 / 27.9 GiB; 1,728 atoms
# 197.4 / 216.6 s and 26.9 / 33.1 GiB (16 columns: 195.4 s, 26.9 GiB); 2,744 atoms 606.6 / 622.6 s and
# 54.8 / 63.5 GiB; the energies the same to the ten digits printed.
POOL_FILTER_COLUMNS = 32


GENERALIZED_ENV = "PARSEC_KPOINT_GENERALIZED_RITZ"
# The largest |(R^-H S R^-1 - I)_ij| of the equilibrated overlap S = R^H R that a generalized Rayleigh-Ritz pass
# takes (about cond(S) * eps); a pass beyond it is done again with the shifted Cholesky QR.
_GENERALIZED_AUDIT = 1.0e-10


def generalized_ritz_setting() -> str:
    """``PARSEC_KPOINT_GENERALIZED_RITZ``: ``auto`` (the default) or ``off``.

    ``auto``: the SUBSPACE steps of the block route take the Rayleigh-Ritz of the filtered basis itself, the
    overlap ``S = X^H X`` and ``A = X^H H X`` formed in the same pass, the generalized problem solved on the pool
    root with its columns equilibrated (``D S D``, ``D = diag(S)^-1/2``; a filtered basis of Ritz vectors has
    nearly orthogonal columns of very different lengths, so the equilibrated ``S`` is well conditioned; so do
    the cycles of the first solve after the first, which start from the Ritz vectors of the cycle before):
    ``R^H R = D S D``, ``eigh(R^-H D A D R^-1)``, ``C = D R^-1 V``, ``X <- X C``, in place of the three passes
    of the shifted Cholesky QR before it (one Gram matrix in place of three and their triangular solves, and
    no move of the basis to rows and back for them).  A pass whose ``R^-H D S D R^-1`` is further than
    :data:`_GENERALIZED_AUDIT` from the identity (or whose factor fails) is done again with the Cholesky QR,
    from the same filtered basis.  The first cycle of the first solve (a random start, filtered bases of ``cond``
    up to ``1e10``) keeps the Cholesky QR.  Diamond on 16 A100 (2 x 2 x 2 mesh, SUBSPACE steps only):
    10 x 10 x 10 cubes 360.8 -> 316.0 s, the later SCF steps 30.9 -> 22.2 s; 9 x 9 x 9 cubes 476.1 -> 395.3 s;
    the same energies to the digits printed.  ``off``: the Cholesky QR in every pass, as before (bit for bit).
    """
    value = os.environ.get(GENERALIZED_ENV, "auto").strip().lower() or "auto"
    if value not in ("auto", "off"):
        raise ValueError(f"{GENERALIZED_ENV} must be auto or off")
    return value


ROUTES_ENV = "PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES"


def generalized_ritz_routes_setting() -> str:
    """``PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES``: ``all`` (the default) or ``block``, the routes on which
    ``PARSEC_KPOINT_GENERALIZED_RITZ=auto`` takes the Rayleigh-Ritz of the filtered basis itself.

    ``all``: the block route of the pools, the rows route of the pools (:func:`_orthonormal_ritz`) and the
    solver of one device (:func:`.chebff_spinor.solve_spinor_eigval`: the k-points of one process, the workers of
    the k-point sectors, the k-points of the MPI ranks outside the pools, and the self-consistent spin-orbit
    clusters and their double-group sectors), each with the audit of :func:`_whitened_ritz` and the
    orthonormalization of before for a pass that fails it.  ``block``: the block route alone, as before: the rows
    route took the shifted Cholesky QR three times and the solver of one device the Householder QR in every pass
    (bit for bit).
    """
    value = os.environ.get(ROUTES_ENV, "all").strip().lower() or "all"
    if value not in ("all", "block"):
        raise ValueError(f"{ROUTES_ENV} must be all or block")
    return value


def generalized_ritz_on(route: str) -> bool:
    """Whether a Rayleigh-Ritz pass of ``route`` (``block``, ``rows`` or ``device``) takes the generalized step
    (:func:`generalized_ritz_setting`, :func:`generalized_ritz_routes_setting`)."""
    if generalized_ritz_setting() != "auto":
        return False
    return route == "block" or generalized_ritz_routes_setting() == "all"


def _whitened_ritz(xp, overlap_lower, projection_lower):
    """``(values, C)`` of the generalized problem ``A c = e S c`` from the lower triangles of ``S`` and ``A``, or
    ``None`` where the equilibrated ``S`` is not safely positive definite (:func:`generalized_ritz_setting`)."""
    overlap = overlap_lower + xp.tril(overlap_lower, -1).conj().T
    projection = projection_lower + xp.tril(projection_lower, -1).conj().T
    diagonal = xp.real(xp.diagonal(overlap)).copy()
    if not all_finite(diagonal) or float(diagonal.min()) <= 0.0:
        return None
    scale = 1.0 / xp.sqrt(diagonal)
    overlap = overlap * scale[:, None] * scale[None, :]
    projection = projection * scale[:, None] * scale[None, :]
    try:
        lower = xp.linalg.cholesky(overlap)
    except Exception:  # LinAlgError (NumPy) or the backend's equivalent: not positive definite
        return None
    if not all_finite(lower):
        return None
    inverse = _solve_triangular_inverse(xp, lower)  # R^-1, R = L^H
    check = inverse.conj().T @ overlap @ inverse
    count = int(check.shape[0])
    # the identity subtracted as a whole: the same differences as on the diagonal alone (x - 0 is x), without the
    # five indexing kernels that a first run would compile for the diagonal
    check -= xp.eye(count, dtype=check.dtype)
    deviation = float(xp.max(xp.abs(check)))
    del check, overlap
    if not np.isfinite(deviation) or deviation > _GENERALIZED_AUDIT:
        return None
    whitened = inverse.conj().T @ projection @ inverse
    whitened = 0.5 * (whitened + whitened.conj().T)
    values, vectors = xp.linalg.eigh(whitened)
    return values, scale[:, None] * (inverse @ vectors)


def kpoint_ritz_route() -> str:
    """``PARSEC_KPOINT_RITZ``: ``auto`` (the default), ``rows`` or ``block``, how a pool holds the basis of a task.

    ``rows`` keeps this rank's columns in row-major order, as before: the filter writes a second
    block, and a Rayleigh-Ritz pass holds the rows of ``X``, its columns and the rows of ``H X``, three
    shares of the basis.  ``block`` keeps the columns column-major in an allocation with room for the
    rows (:class:`_ColumnRounds`): the filter writes into its own block, the moves to rows and back lay
    one layout over the other in place, ``H X`` goes to rows a round at a time and is projected as it
    arrives, and the residuals of the requested pairs come from ``H`` applied to the rotated columns
    (one more product per measured pass): one share of the basis and the buffers of a round
    (:func:`_orthonormal_ritz_block`).  The eigenvalues agree with ``rows`` to round-off; the block route
    moves the basis between the layouts five times per pass where ``rows`` moves it four.

    ``auto`` lets the pools choose at their set-up (:func:`..SCF.kpoint_pools.choose_route`): ``block``
    where the plan of ``rows`` needs more than half of a device or is worse (fewer pools, subspaces on the
    host, or no fit), ``rows`` otherwise; a solve called without a route takes ``rows``.  Measured on 16
    A100, bulk diamond, same nodes: 1,000 atoms (2x2x2 and 4x4x4 meshes) rows 60.7 and 140.6 s, block 64.2
    and 151.4 s; 1,728 atoms 2x2x2 rows 215 s at 52.5 GiB of arrays per rank, block 205 s at 25.9; 2,744
    atoms 2x2x2 rows in one pool 860 s, block in four pools 621 s; the energies the same to the digits
    printed.
    """
    value = os.environ.get("PARSEC_KPOINT_RITZ", "auto").strip().lower() or "auto"
    if value not in ("auto", "rows", "block"):
        raise ValueError("PARSEC_KPOINT_RITZ must be auto, rows or block")
    return value


class _ColumnRounds:
    """The rounds in which a pool moves column-major columns to column-major rows and back, in place.

    Round ``j`` moves the local columns ``j * width`` onwards of every rank (``width`` the same on
    every rank, so that all of them take part in every round).  The rows of round ``j`` arrive as one
    contiguous column-major block of the row block (its columns in round order, :meth:`round_order`).
    The layout of the memory is that of :class:`.mpi_shared_basis._RowExchange` for real bases:
    the columns fill the allocation from its start, the row block starts :meth:`block_storage` elements
    in, the move to rows runs the rounds in decreasing order and the move back in increasing order.
    """

    def __init__(self, layout: "ColumnLayout", rank: int, size: int, rows: int, width: int) -> None:
        self.layout = layout
        self.rank, self.size, self.rows = int(rank), int(size), int(rows)
        self.edges = row_edges(self.rows, self.size)
        self.own = self.edges[self.rank + 1] - self.edges[self.rank]
        self.width = max(1, int(width))
        widest = max(layout.widths) if layout.widths else 0
        self.rounds = -(-widest // self.width) if widest else 0

    def counts(self, step: int) -> list[int]:
        first = step * self.width
        return [max(0, min(self.width, w - first)) for w in self.layout.widths]

    def heights(self) -> list[int]:
        return [self.edges[q + 1] - self.edges[q] for q in range(self.size)]

    def round_order(self) -> tuple[np.ndarray, list[int]]:
        """The global column of every column of the row block, and where each round starts in it."""
        pieces, starts = [], [0]
        for step in range(self.rounds):
            first = step * self.width
            counts = self.counts(step)
            for rank, count in enumerate(counts):
                if count:
                    pieces.append(self.layout.global_columns(rank)[first : first + count])
            starts.append(starts[-1] + sum(counts))
        order = np.concatenate(pieces).astype(np.int64) if pieces else np.zeros(0, dtype=np.int64)
        return order, starts

    def block_storage(self) -> tuple[int, int]:
        """``(offset, capacity)`` in complex elements: see :meth:`.mpi_shared_basis._RowExchange.block_storage`."""
        offset, starts = 0, 0
        mine = self.layout.widths[self.rank]
        for step in range(self.rounds + 1):
            offset = max(offset, self.rows * min(mine, step * self.width) - self.own * starts)
            if step < self.rounds:
                starts += sum(self.counts(step))
        return offset, max(self.rows * mine, offset + self.own * self.layout.columns)

    def sizes(self) -> tuple[int, int]:
        """The most complex elements a round sends (columns) and receives (rows), and the widest round."""
        sent = received = 1
        for step in range(self.rounds):
            counts = self.counts(step)
            sent = max(sent, self.rows * counts[self.rank])
            received = max(received, self.own * sum(counts))
        return sent, received

    def pack(self, xp, local, step: int, send, start: int | None = None):
        """Round ``step`` of this rank's columns (``local`` from its column ``start`` on) into ``send``."""
        counts = self.counts(step)
        mine = counts[self.rank]
        first = step * self.width if start is None else int(start)
        send_counts = [height * mine for height in self.heights()]
        buffer = send[: max(1, sum(send_counts))]
        offset = 0
        for q, height in enumerate(self.heights()):
            if height and mine:
                buffer[offset : offset + height * mine].reshape((mine, height)).T[...] = local[
                    self.edges[q] : self.edges[q + 1], first : first + mine
                ]
            offset += height * mine
        return buffer, send_counts, [self.own * count for count in counts]

    def unpack(self, receive, step: int, target) -> None:
        """The rows of round ``step`` that came back into this rank's columns ``target``."""
        counts = self.counts(step)
        mine = counts[self.rank]
        first = step * self.width
        offset = 0
        for q, height in enumerate(self.heights()):
            if height and mine:
                target[self.edges[q] : self.edges[q + 1], first : first + mine] = receive[
                    offset : offset + height * mine
                ].reshape((mine, height)).T
            offset += height * mine

    @staticmethod
    def region(xp, row_block, starts, step):
        """The columns of round ``step`` of the column-major row block: one contiguous buffer."""
        piece = row_block.T[starts[step] : starts[step + 1]]
        return piece.reshape(-1) if piece.size else xp.empty(1, dtype=row_block.dtype)


# --------------------------------------------------------------------------- layout
class ColumnLayout:
    """Which columns of an ``m``-column basis each of ``size`` ranks holds.

    The SUBSPACE filter of :func:`parsec_python.Eigensolvers.chebyshev.subspace_filter_blocks` splits
    the columns into the first ``ceil(full blocks / 2)`` memory blocks (degree ``d - delta``) and the
    rest (degree ``d + delta``); every rank takes a contiguous share of each part, so that every rank
    filters as many columns of each degree as the others.  ``spans(rank)`` lists
    ``(first global column, first local column, count)``; the local columns are in global order.
    """

    def __init__(self, columns: int, block_size: int, size: int) -> None:
        columns, block_size, size = int(columns), max(1, int(block_size)), int(size)
        if columns < 1 or size < 1:
            raise ValueError("a column layout needs columns and ranks")
        full = columns // block_size
        split = ((full + 1) // 2) * block_size
        parts = [(0, split), (split, columns)]
        self.columns = columns
        self.block_size = block_size
        self.size = size
        self._spans: list[list[tuple[int, int, int]]] = []
        for rank in range(size):
            spans: list[tuple[int, int, int]] = []
            offset = 0
            for start, stop in parts:
                first = start + (stop - start) * rank // size
                last = start + (stop - start) * (rank + 1) // size
                if last <= first:
                    continue
                if spans and spans[-1][0] + spans[-1][2] == first:
                    g0, l0, count = spans[-1]
                    spans[-1] = (g0, l0, count + last - first)
                else:
                    spans.append((first, offset, last - first))
                offset += last - first
            self._spans.append(spans)
        self.widths = tuple(sum(count for _, _, count in spans) for spans in self._spans)

    def spans(self, rank: int) -> list[tuple[int, int, int]]:
        return list(self._spans[rank])

    def global_columns(self, rank: int) -> np.ndarray:
        """The global indices of the local columns of ``rank``, in local order."""
        pieces = [np.arange(g0, g0 + count) for g0, _, count in self._spans[rank]]
        return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)

    def key(self) -> tuple[int, int, int]:
        return (self.columns, self.block_size, self.size)

    def __eq__(self, other) -> bool:
        return isinstance(other, ColumnLayout) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())


@dataclass
class ColumnEigvalState(SpinorEigvalState):
    """:class:`.chebff_spinor.SpinorEigvalState` of a shared basis: ``vectors`` is this rank's block
    ``(N, layout.widths[rank])`` of the columns of ``layout``."""

    layout: ColumnLayout | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------- group
class ColumnGroup:
    """The ranks of ``comm`` sharing the basis of one eigenproblem by columns, one device each.

    ``xp`` is the array namespace of the device (CuPy, or NumPy for the host double), ``sync`` waits
    for its stream.  ``mpi`` is the ``mpi4py.MPI`` module (its ``DOUBLE`` and ``SUM``), ``None`` for a
    communicator of the tests.  ``transport`` is ``cuda`` (device arrays to MPI) or ``host``.
    """

    root = 0

    def __init__(
        self,
        comm,
        xp,
        *,
        sync: Callable[[], None] | None = None,
        mpi=None,
        transport: str | None = None,
        reduce_transport: str | None = None,
    ) -> None:
        self.comm = comm
        self.xp = xp
        self.rank = int(comm.rank) if hasattr(comm, "rank") else int(comm.Get_rank())
        self.size = int(comm.size) if hasattr(comm, "size") else int(comm.Get_size())
        self.mpi = mpi
        self._sync = sync if sync is not None else (lambda: None)
        if xp is np:
            transport = "host"
        self.transport = shared_transport() if transport is None else transport
        if self.transport not in ("cuda", "host"):
            raise ValueError("transport must be cuda or host")
        if reduce_transport is None:
            from ..Parallel.mpi import CUDA_AWARE_REDUCE_ENV

            asked = os.environ.get(CUDA_AWARE_REDUCE_ENV, "").strip().lower() in ("1", "true", "on", "yes")
            reduce_transport = "cuda" if asked and self.transport == "cuda" else "host"
        self.reduce_transport = "host" if xp is np else reduce_transport
        # what the collectives cost this rank: seconds by kind and the bytes this rank sent
        self.seconds = {"to_rows": 0.0, "to_columns": 0.0, "reduce": 0.0, "broadcast": 0.0}
        self.sent_bytes = 0
        # the round buffers of the block route, one allocation each for the run (see _round_buffer)
        self._buffers: dict = {}
        # the route of the solves of this group (kpoint_ritz_route; a pool sets it at its set-up)
        self.route = "block" if kpoint_ritz_route() == "block" else "rows"
        self.separate_row_blocks = 0

    @property
    def is_root(self) -> bool:
        return self.rank == self.root

    # ----- host / device ------------------------------------------------------
    def _host(self, array) -> np.ndarray:
        if isinstance(array, np.ndarray):
            return array
        return self.xp.asnumpy(array)

    def _device(self, array):
        return array if self.xp is np else self.xp.asarray(array)

    # ----- collectives ----------------------------------------------------------
    def bcast(self, value: Any) -> Any:
        """A small Python object from the root to every rank."""
        if self.size == 1:
            return value
        return self.comm.bcast(value, root=self.root)

    def sum(self, array):
        """Sum of an array over the ranks (every rank gets the sum, as an array of its kind)."""
        if self.size == 1:
            return array
        xp = self.xp
        source = xp.ascontiguousarray(array)
        self._sync()
        started = time.perf_counter()
        if self.reduce_transport == "cuda":
            total = xp.empty_like(source)
            self._allreduce(source, total)
        else:
            host = np.ascontiguousarray(self._host(source))
            out = np.empty_like(host)
            self._allreduce(host, out)
            total = self._device(out)
        self.seconds["reduce"] += time.perf_counter() - started
        return total

    def _allreduce(self, send, receive) -> None:
        if self.mpi is None:
            self.comm.Allreduce(send, receive)
        else:
            self.comm.Allreduce(send, receive, op=self.mpi.SUM)

    def lower_sum_to_root(self, matrix):
        """The lower triangle of ``matrix`` (``m x m``) summed over the ranks, on the root only.

        The root gets a matrix with that triangle and zeros above it; the other ranks ``None``.  Only
        the root factors the Gram matrix and diagonalizes the projected Hamiltonian, both of which read
        the lower triangle, so the ranks send ``m (m + 1) / 2`` entries each to a ``Reduce``.
        """
        xp = self.xp
        count = int(matrix.shape[0])
        if self.size == 1:
            return xp.tril(matrix)
        rows, columns = self._lower_indices(count)
        packed = xp.ascontiguousarray(matrix[rows, columns])
        self._sync()
        started = time.perf_counter()
        if self.reduce_transport == "cuda":
            total = xp.empty_like(packed) if self.is_root else None
            self._reduce(packed, total)
        else:
            host = np.ascontiguousarray(self._host(packed))
            out = np.empty_like(host) if self.is_root else None
            self._reduce(host, out)
            total = None if out is None else self._device(out)
        self.seconds["reduce"] += time.perf_counter() - started
        if not self.is_root:
            return None
        result = xp.zeros((count, count), dtype=matrix.dtype)
        result[rows, columns] = total
        return result

    def _lower_indices(self, count: int):
        cached = getattr(self, "_lower", None)
        if cached is None or cached[0] != count:
            rows, columns = np.tril_indices(count)
            cached = (count, self._device(rows), self._device(columns))
            self._lower = cached
        return cached[1], cached[2]

    def _reduce(self, send, receive) -> None:
        if self.mpi is None:
            self.comm.Reduce(send, receive, root=self.root)
        else:
            self.comm.Reduce(send, receive, op=self.mpi.SUM, root=self.root)

    def bcast_array(self, array, shape: tuple[int, ...], dtype):
        """The root's array (device or host) on every rank, as an array of the device."""
        if self.size == 1:
            return array
        self._sync()
        started = time.perf_counter()
        xp = self.xp
        if self.transport == "cuda" and np.dtype(dtype) in (np.complex128, np.float64) and self.route == "block":
            # one allocation for the run (see _round_buffer): the factors and rotations of every pass
            buffer = self._round_buffer("bcast", int(np.prod(shape)), dtype).reshape(shape)
            if self.is_root:
                buffer[...] = xp.asarray(array, dtype=dtype)
            self._sync()
            self.comm.Bcast(buffer, root=self.root)
        elif self.transport == "cuda":
            buffer = (
                xp.ascontiguousarray(xp.asarray(array, dtype=dtype))
                if self.is_root
                else xp.empty(shape, dtype=dtype)
            )
            self._sync()
            self.comm.Bcast(buffer, root=self.root)
        else:
            host = (
                np.ascontiguousarray(self._host(array), dtype=dtype)
                if self.is_root
                else np.empty(shape, dtype=dtype)
            )
            self.comm.Bcast(host, root=self.root)
            buffer = self._device(host)
        self.seconds["broadcast"] += time.perf_counter() - started
        return buffer

    def _exchange(self, send, send_counts, receive, receive_counts) -> None:
        """One ``Alltoallv`` of complex (or, for a real basis, float64) buffers (``counts`` in their elements), as
        float64 views."""
        xp = self.xp
        parts = 2 if np.dtype(send.dtype).kind == "c" else 1
        sends = np.asarray(send_counts, dtype=np.int64) * parts
        receives = np.asarray(receive_counts, dtype=np.int64) * parts

        def offsets(counts):
            return np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int64)

        self.sent_bytes += 8 * int(sends.sum())
        self._sync()
        if self.transport == "cuda":
            send_buffer, receive_buffer = send.view(xp.float64), receive.view(xp.float64)
        else:
            send_buffer = np.ascontiguousarray(self._host(send)).view(np.float64)
            receive_buffer = np.empty(parts * int(receive.size), dtype=np.float64)
        send_spec = [send_buffer, (sends, offsets(sends))]
        receive_spec = [receive_buffer, (receives, offsets(receives))]
        if self.mpi is not None:
            send_spec.append(self.mpi.DOUBLE)
            receive_spec.append(self.mpi.DOUBLE)
        self.comm.Alltoallv(send_spec, receive_spec)
        if self.transport != "cuda":
            host = receive_buffer.view(np.complex128) if parts == 2 else receive_buffer
            if xp is np:
                receive[...] = host
            else:
                receive.set(host)

    # ----- moves between columns and rows --------------------------------------
    def _round_rows(self, columns: int, itemsize: int = 16) -> int:
        """Rows per rank and round, so that a round's buffers hold at most :func:`exchange_bytes`."""
        return max(1, exchange_bytes() // (int(itemsize) * max(int(columns), 1)))

    def to_rows(self, local, layout: ColumnLayout, dimension: int):
        """This rank's block of rows ``(N_r, m)`` (C order) of the basis whose columns the ranks hold.

        With one rank the rows are the columns: ``local`` itself comes back.
        """
        if self.size == 1:
            return local
        self._sync()
        started = time.perf_counter()
        xp = self.xp
        dtype = local.dtype
        edges = row_edges(dimension, self.size)
        heights = [edges[q + 1] - edges[q] for q in range(self.size)]
        own = heights[self.rank]
        width = layout.widths[self.rank]
        result = xp.empty((own, layout.columns), dtype=dtype)
        step = self._round_rows(layout.columns, np.dtype(dtype).itemsize)
        rounds = -(-max(heights) // step) if max(heights) else 0
        for index in range(rounds):
            first = index * step
            counts = [max(0, min(step, height - first)) for height in heights]
            send = xp.empty(max(1, sum(counts) * width), dtype=dtype)
            offset = 0
            for q, count in enumerate(counts):
                if count and width:
                    send[offset : offset + count * width].reshape(count, width)[...] = local[
                        edges[q] + first : edges[q] + first + count
                    ]
                offset += count * width
            mine = counts[self.rank]
            receive_counts = [mine * w for w in layout.widths]
            receive = xp.empty(max(1, sum(receive_counts)), dtype=dtype)
            self._exchange(send, [count * width for count in counts], receive, receive_counts)
            del send
            offset = 0
            for source, w in enumerate(layout.widths):
                if mine and w:
                    piece = receive[offset : offset + mine * w].reshape(mine, w)
                    for g0, l0, count in layout.spans(source):
                        result[first : first + mine, g0 : g0 + count] = piece[:, l0 : l0 + count]
                offset += mine * w
            del receive
        self._sync()
        self.seconds["to_rows"] += time.perf_counter() - started
        return result

    def to_columns(self, rows, layout: ColumnLayout, dimension: int, out=None, *, copy: bool = True):
        """This rank's columns ``(N, w_r)`` (C order) of the basis whose blocks of rows the ranks hold.

        With one rank the columns are the rows: a copy of ``rows``, or ``rows`` itself with ``copy=False``.
        """
        if self.size == 1:
            return rows.copy() if copy else rows
        self._sync()
        started = time.perf_counter()
        xp = self.xp
        dtype = rows.dtype
        edges = row_edges(dimension, self.size)
        heights = [edges[q + 1] - edges[q] for q in range(self.size)]
        width = layout.widths[self.rank]
        target = out
        if target is None or tuple(target.shape) != (dimension, width) or target.dtype != dtype:
            target = xp.empty((dimension, width), dtype=dtype)
        step = self._round_rows(layout.columns, np.dtype(dtype).itemsize)
        rounds = -(-max(heights) // step) if max(heights) else 0
        for index in range(rounds):
            first = index * step
            counts = [max(0, min(step, height - first)) for height in heights]
            mine = counts[self.rank]
            send_counts = [mine * w for w in layout.widths]
            send = xp.empty(max(1, sum(send_counts)), dtype=dtype)
            offset = 0
            for destination, w in enumerate(layout.widths):
                if mine and w:
                    piece = send[offset : offset + mine * w].reshape(mine, w)
                    for g0, l0, count in layout.spans(destination):
                        piece[:, l0 : l0 + count] = rows[first : first + mine, g0 : g0 + count]
                offset += mine * w
            receive_counts = [count * width for count in counts]
            receive = xp.empty(max(1, sum(receive_counts)), dtype=dtype)
            self._exchange(send, send_counts, receive, receive_counts)
            del send
            offset = 0
            for source, count in enumerate(counts):
                if count and width:
                    target[edges[source] + first : edges[source] + first + count] = receive[
                        offset : offset + count * width
                    ].reshape(count, width)
                offset += count * width
            del receive
        self._sync()
        self.seconds["to_columns"] += time.perf_counter() - started
        return target

    # ----- the block route (PARSEC_KPOINT_RITZ=block) ----------------------------
    def block_rounds(self, layout: ColumnLayout, dimension: int, dtype=np.complex128) -> _ColumnRounds:
        """The rounds of the block route for ``layout``: buffers of at most :func:`exchange_bytes` (``dtype`` that
        of the basis: complex, or float64 for a real one)."""
        width = max(1, exchange_bytes() // (np.dtype(dtype).itemsize * max(int(dimension), 1)))
        return _ColumnRounds(layout, self.rank, self.size, dimension, width)

    def allocate_block(self, layout: ColumnLayout, dimension: int, dtype=np.complex128):
        """This rank's columns, column-major, in an allocation with room for its rows (complex128, or ``dtype``)."""
        xp = self.xp
        width = layout.widths[self.rank]
        _offset, capacity = self.block_rounds(layout, dimension, dtype).block_storage()
        backing = xp.empty(max(int(capacity), int(dimension) * width, 1), dtype=dtype)
        return backing[: int(dimension) * width].reshape((width, int(dimension))).T

    def has_block_room(self, block, layout: ColumnLayout, dimension: int) -> bool:
        """Whether ``block`` is column-major and its allocation holds the rows of the block route."""
        if self.size == 1:
            return bool(block.flags.f_contiguous)
        _offset, capacity = self.block_rounds(layout, dimension, block.dtype).block_storage()
        return bool(block.flags.f_contiguous) and _room(self.xp, block) >= capacity

    def _round_buffer(self, name: str, elements: int, dtype=np.complex128):
        """A flat complex (or float64) buffer of at least ``elements``, the same allocation in every round and
        solve.

        As for the real shared basis (:meth:`.mpi_shared_basis.MPIShardGroup._round_buffer`): buffers
        taken anew in every round stay resident under the CUDA IPC handles that GPU-aware MPI keeps.  One allocation
        per name serves both dtypes (the real Gamma point of a pool beside its complex k-points): it is kept as float64
        words, an even number of them, grown only when the bytes asked for exceed it, and handed out as a view in
        ``dtype``.
        """
        elements = max(1, int(elements))
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.complex128), np.dtype(np.float64)):
            raise TypeError(f"the round buffers hold complex128 or float64 blocks, not {dtype}")
        words = elements * (dtype.itemsize // 8)
        buffer = self._buffers.get(name)
        if buffer is None or buffer.size < words:
            self._buffers.pop(name, None)
            del buffer
            buffer = self.xp.empty(words + (words & 1), dtype=np.float64)
            self._buffers[name] = buffer
        return buffer[:words].view(dtype)

    def row_block_in(self, columns, plan: _ColumnRounds):
        """The column-major row block in the allocation of ``columns`` (or a new one, counted)."""
        xp = self.xp
        if self.size == 1:
            return columns, False
        dtype = columns.dtype
        itemsize = np.dtype(dtype).itemsize
        offset, capacity = plan.block_storage()
        if columns.flags.f_contiguous and _room(xp, columns) >= capacity:
            shape = (plan.layout.columns, plan.own)
            if xp is np:
                base = _base(xp, columns)
                skip = columns.__array_interface__["data"][0] - base.__array_interface__["data"][0]
                rows = np.ndarray(shape, dtype=dtype, buffer=base, offset=skip + itemsize * offset)
            else:
                rows = xp.ndarray(shape, dtype=dtype, memptr=columns.data + itemsize * offset)
            return rows.T, False
        self.separate_row_blocks += 1
        return xp.empty((plan.layout.columns, plan.own), dtype=dtype).T, True

    def columns_to_rows_block(self, columns, row_block, plan: _ColumnRounds, starts) -> None:
        """This rank's columns to its rows of the block route, rounds in decreasing order (no ``H``)."""
        if self.size == 1:
            return
        xp = self.xp
        self._sync()
        started = time.perf_counter()
        sent, _received = plan.sizes()
        send = self._round_buffer("send", sent, columns.dtype)
        for step in reversed(range(plan.rounds)):
            buffer, send_counts, receive_counts = plan.pack(xp, columns, step, send)
            self._exchange(buffer, send_counts, plan.region(xp, row_block, starts, step), receive_counts)
        self._sync()
        self.seconds["to_rows"] += time.perf_counter() - started

    def rows_to_columns_block(self, row_block, columns, plan: _ColumnRounds, starts) -> None:
        """The way back: rounds in increasing order, each sent from where its rows lie."""
        if self.size == 1:
            return
        xp = self.xp
        self._sync()
        started = time.perf_counter()
        sent, _received = plan.sizes()
        receive = self._round_buffer("receive", max(sent, _received), columns.dtype)
        for step in range(plan.rounds):
            counts = plan.counts(step)
            receive_counts = [height * counts[self.rank] for height in plan.heights()]
            piece = receive[: max(1, sum(receive_counts))]
            self._exchange(plan.region(xp, row_block, starts, step), [plan.own * c for c in counts], piece,
                           receive_counts)
            plan.unpack(piece, step, columns)
        self._sync()
        self.seconds["to_columns"] += time.perf_counter() - started

    def statistics(self) -> dict[str, float]:
        values = {f"pool_{name}_seconds": value for name, value in self.seconds.items()}
        values["pool_sent_bytes"] = float(self.sent_bytes)
        return values


# ------------------------------------------------------------------ dense steps
def _check_finite_columns(xp, block, group: ColumnGroup) -> None:
    """Every rank of the pool stops together when the recurrence of any rank is not finite."""
    bad = 0.0 if block.shape[1] == 0 or all_finite(block[:, :1]) else 1.0
    if group.size > 1:
        bad = float(np.asarray(group._host(group.sum(xp.asarray(np.array([bad])))))[0])
    if bad > 0.0:
        raise FloatingPointError("Chebyshev recurrence produced nonfinite values")


def _gram(xp, rows, chunk: int):
    """``X^H X`` of the rows held here (``count x count``, Hermitian).

    On the device the real view ``Y = [Re X | Im X]`` (columns interleaved) gives it with one symmetric
    rank-k update, half the products of a complex matrix product:
    ``X^H X = (Y^T Y)[re, re] + (Y^T Y)[im, im] + i ((Y^T Y)[re, im] - (Y^T Y)[im, re])``.  A real basis (the
    real Gamma point) takes ``X^T X`` from one symmetric rank-k update of ``X`` itself.
    """
    own, count = rows.shape
    real_basis = np.dtype(rows.dtype) == np.float64
    if xp is np:
        gram = np.zeros((count, count), dtype=rows.dtype)
        for r0 in range(0, own, chunk):
            block = rows[r0 : min(r0 + chunk, own)]
            gram += block.conj().T @ block
        return gram
    from cupy import cublas

    if real_basis:
        gram = xp.zeros((count, count), dtype=xp.float64)
        for r0 in range(0, own, chunk):
            block = xp.ascontiguousarray(rows[r0 : min(r0 + chunk, own)])
            cublas.syrk("T", block, out=gram, alpha=1.0, beta=1.0, lower=True)
        return xp.ascontiguousarray(xp.tril(gram) + xp.tril(gram, -1).T)
    real = xp.zeros((2 * count, 2 * count), dtype=xp.float64)
    for r0 in range(0, own, chunk):
        block = xp.ascontiguousarray(rows[r0 : min(r0 + chunk, own)]).view(xp.float64)
        cublas.syrk("T", block, out=real, alpha=1.0, beta=1.0, lower=True)
    real = xp.tril(real) + xp.tril(real, -1).T
    gram = (real[0::2, 0::2] + real[1::2, 1::2]) + 1j * (real[0::2, 1::2] - real[1::2, 0::2])
    return xp.ascontiguousarray(gram)


def _right_solve(xp, rows, lower, chunk: int) -> None:
    """``X <- X (L^H)^-1`` in place, by chunks of rows: ``conj(L) X^T = Y^T``, a triangular solve on the
    device (half the products of the multiplication by the inverse)."""
    own = rows.shape[0]
    if xp is np:
        inverse = _solve_triangular_inverse(xp, lower)
        for r0 in range(0, own, chunk):
            r1 = min(r0 + chunk, own)
            rows[r0:r1] = rows[r0:r1] @ inverse
        return
    from cupyx.scipy.linalg import solve_triangular

    conjugate = xp.ascontiguousarray(xp.conj(lower))
    for r0 in range(0, own, chunk):
        r1 = min(r0 + chunk, own)
        rows[r0:r1] = solve_triangular(conjugate, rows[r0:r1].T, lower=True, overwrite_b=True).T


def _cholesky_qr_rows(xp, rows, group: ColumnGroup, dimension: int) -> None:
    """Orthonormalize the columns of the row-distributed block ``rows`` in place.

    Shifted Cholesky QR, three passes (the first shifted so that it survives the conditioning of a
    filtered block): ``G = X^H X`` summed over the ranks (:func:`_gram`), ``G + s I = L L^H`` on the
    pool root, ``L`` broadcast, ``X <- X (L^H)^-1`` by chunks of rows (:func:`_right_solve`).  The
    arithmetic of :func:`.chebff_spinor._distributed_orthonormalize`, with the factor taken on one rank.
    """
    own, count = rows.shape
    dtype = rows.dtype
    chunk = _row_chunk(count)
    eps = float(np.finfo(np.float64).eps)
    for pass_index in range(3):
        gram = group.lower_sum_to_root(_gram(xp, rows, chunk))  # the root factors it (lower triangle)
        status, factor = None, None
        if group.is_root:
            gram = gram + xp.tril(gram, -1).conj().T
            trace = float(xp.real(xp.trace(gram)))
            shift = 11.0 * (dimension * count + count * (count + 1)) * eps * trace if pass_index == 0 else 0.0
            for _attempt in range(4):
                try:
                    lower = xp.linalg.cholesky(gram + shift * xp.eye(count, dtype=dtype))
                    if all_finite(lower):
                        factor = lower
                        break
                except Exception:  # LinAlgError (NumPy) or the backend's equivalent: not positive definite
                    pass
                shift = max(shift * 100.0, 1.0e-14 * trace)
            if factor is None:
                status = "the block is numerically rank deficient: Cholesky QR failed"
        del gram
        status = group.bcast(status)
        if status is not None:
            raise FloatingPointError(status)
        factor = group.bcast_array(factor, (count, count), np.dtype(dtype))
        _right_solve(xp, rows, factor, chunk)
        del factor


def _base(xp, array):
    """The array that owns the memory of ``array`` (itself where it owns it)."""
    base = array
    while getattr(base, "base", None) is not None:
        base = base.base
    return base


def _room(xp, block) -> int:
    """Elements (complex, or float64 of a real basis) from the first one of ``block`` to the end of its allocation."""
    itemsize = np.dtype(block.dtype).itemsize
    if xp is np:
        base = _base(xp, block)
        start = block.__array_interface__["data"][0]
        end = base.__array_interface__["data"][0] + base.nbytes
        return max(0, end - start) // itemsize
    memory = getattr(block.data, "mem", None)
    if memory is None:
        return 0
    return max(0, int(memory.ptr) + int(memory.size) - int(block.data.ptr)) // itemsize


def _conjugate_product(xp, left, right):
    """``left^H @ right`` for column-major operands, without a conjugated copy on the device."""
    if xp is np:
        return left.conj().T @ right
    from cupy import cublas

    transpose = "T" if np.dtype(left.dtype) == np.float64 else "H"
    return cublas.gemm(transpose, "N", xp.asfortranarray(left), xp.asfortranarray(right))


_RESIDUAL_SQUARES = {}


def _residual_squares(xp, applied, block, levels):
    """``sum_rows |h_j - e_j x_j|^2`` of every column ``j`` of ``applied`` (``H X``) and ``block`` (``X``).

    On the host the arithmetic of before; on the device one reduction kernel over the rows (no temporary
    blocks: the difference, its square and the sum in one pass), which leaves the residuals the same to
    round-off.
    """
    if xp is np:
        difference = applied - block * levels[None, :]
        if np.dtype(difference.dtype) == np.float64:
            return (difference * difference).sum(axis=0)
        return (difference.real * difference.real + difference.imag * difference.imag).sum(axis=0)
    if np.dtype(applied.dtype) == np.float64:
        # a real basis (the real Gamma point)
        kernel = _RESIDUAL_SQUARES.get("real")
        if kernel is None:
            kernel = xp.ReductionKernel(
                "float64 h, float64 x, float64 e",
                "float64 y",
                "(h - e * x) * (h - e * x)",
                "a + b",
                "y = a",
                "0",
                "kpoint_residual_squares_real",
            )
            _RESIDUAL_SQUARES["real"] = kernel
        return kernel(applied, block, levels[None, :], axis=0)
    kernel = _RESIDUAL_SQUARES.get("kernel")
    if kernel is None:
        kernel = xp.ReductionKernel(
            "complex128 h, complex128 x, float64 e",
            "float64 y",
            "(real(h) - e * real(x)) * (real(h) - e * real(x)) + (imag(h) - e * imag(x)) * (imag(h) - e * imag(x))",
            "a + b",
            "y = a",
            "0",
            "kpoint_residual_squares",
        )
        _RESIDUAL_SQUARES["kernel"] = kernel
    return kernel(applied, block, levels[None, :], axis=0)


def _rotate_rows_in_place(xp, rows, rotations, tile: int) -> None:
    """``rows <- rows @ rotations`` a tile of rows at a time (a tile of workspace)."""
    own = int(rows.shape[0])
    for r0 in range(0, own, max(1, int(tile))):
        r1 = min(own, r0 + max(1, int(tile)))
        rows[r0:r1] = rows[r0:r1] @ rotations


def _orthonormal_ritz_block(
    xp,
    operator,
    holder: list,
    group: ColumnGroup,
    layout: ColumnLayout,
    dimension: int,
    requested: int,
    residuals: bool,
    chunk: int,
    stats: _Stats,
    generalized: bool = False,
):
    """:func:`_orthonormal_ritz` with this rank's column-major columns and rows in one allocation.

    ``generalized``: the Rayleigh-Ritz of the filtered basis itself (:func:`generalized_ritz_setting`), the
    Cholesky QR only where its audit fails.

    The columns move to rows in place (:meth:`ColumnGroup.columns_to_rows_block`, the row block in the
    order of the rounds) for the shifted Cholesky QR and back.  The Rayleigh-Ritz step then runs the
    rounds in decreasing order: ``H`` times the columns of a round, the columns to rows in place, ``H``
    times them to a round buffer, and ``A[s_j:, s_j:s_j + n_j] = X[:, s_j:]^H (H X)_j`` from the rows
    that are there by then, the lower triangle of ``X^H H X`` in round order, which the pool root
    diagonalizes.  The coefficients come back with their columns put in round order
    (``V[:, order]``), so that the rows rotated in place go back to the columns with every Ritz vector
    in its place.  The residuals of the ``requested`` lowest pairs, where asked for, are
    ``||H x_j - e_j x_j||`` on the rotated columns (``H (X V)`` where :func:`_orthonormal_ritz` takes
    ``(H X) V``).  Returns what :func:`_orthonormal_ritz` returns.
    """
    columns = holder.pop()
    count = int(layout.columns)
    dtype = np.dtype(columns.dtype)  # complex128, or float64 of a real basis
    plan = group.block_rounds(layout, dimension, dtype)
    if group.size == 1:
        order, starts = np.arange(count, dtype=np.int64), [0, count]
        rounds = 1
    else:
        order, starts = plan.round_order()
        rounds = plan.rounds
    row_block, _separate = group.row_block_in(columns, plan)
    if not generalized:
        with stats.timed("orthonormalize_seconds"):
            group.columns_to_rows_block(columns, row_block, plan, starts)
            _cholesky_qr_rows(xp, row_block, group, dimension)
            group.rows_to_columns_block(row_block, columns, plan, starts)
    with stats.timed("ritz_seconds"):
        projection = xp.zeros((count, count), dtype=dtype)
        widest = max(plan.counts(0)[group.rank], 1) if group.size > 1 else 1
        sent, received = plan.sizes()
        applied_buffer = group._round_buffer("applied", int(dimension) * widest, dtype) if group.size > 1 else None
        send_buffer = group._round_buffer("send", sent, dtype) if group.size > 1 else None
        receive_buffer = group._round_buffer("receive", max(sent, received), dtype) if group.size > 1 else None
        if group.size == 1:
            # one rank: the columns are the rows; H X a chunk at a time, projected as it comes
            for c0 in range(0, count, chunk):
                c1 = min(c0 + chunk, count)
                applied = operator.apply(xp.ascontiguousarray(columns[:, c0:c1]))
                projection[c0:, c0:c1] = _conjugate_product(xp, columns[:, c0:], applied)
                del applied
            rounds = 0
        for step in reversed(range(rounds)):
            first, last = starts[step], starts[step + 1]
            mine = plan.counts(step)[group.rank]
            local_first = step * plan.width
            applied = applied_buffer[: int(dimension) * mine].reshape((mine, int(dimension))).T
            for c0 in range(0, mine, chunk):  # H X of the round, chunk by chunk
                c1 = min(c0 + chunk, mine)
                applied[:, c0:c1] = operator.apply(xp.ascontiguousarray(columns[:, local_first + c0 : local_first + c1]))
            group._sync()
            started = time.perf_counter()
            buffer, send_counts, receive_counts = plan.pack(xp, columns, step, send_buffer)
            group._exchange(buffer, send_counts, plan.region(xp, row_block, starts, step), receive_counts)
            buffer, send_counts, receive_counts = plan.pack(xp, applied, step, send_buffer, start=0)
            arrived = receive_buffer[: max(1, sum(receive_counts))]
            group._exchange(buffer, send_counts, arrived, receive_counts)
            group._sync()
            group.seconds["to_rows"] += time.perf_counter() - started
            piece = arrived[: plan.own * (last - first)].reshape((last - first, plan.own)).T
            if last > first:
                projection[first:, first:last] = _conjugate_product(xp, row_block[:, first:], piece)
            del applied, piece
        del applied_buffer, send_buffer, receive_buffer
        lower = group.lower_sum_to_root(projection)  # the root diagonalizes it
        del projection
        overlap = None
        if generalized:
            # the overlap of the filtered rows (every round is there now), in the round order of the projection
            with stats.timed("overlap_seconds"):
                overlap = group.lower_sum_to_root(_gram(xp, row_block, _row_chunk(count)))
        values = rotations = None
        failed = False
        if group.is_root:
            if generalized:
                found = _whitened_ritz(xp, overlap, lower)
                failed = found is None
                if not failed:
                    values, rotations = found
            else:
                hermitian = lower + xp.tril(lower, -1).conj().T
                values, rotations = xp.linalg.eigh(hermitian)
                del hermitian
            if not failed:
                values = np.ascontiguousarray(group._host(values), dtype=np.float64)
                if group.size > 1:
                    rotations = xp.ascontiguousarray(rotations[:, order if xp is np else xp.asarray(order)])
        del lower, overlap
        if generalized and bool(group.bcast(failed)):
            # the filtered columns are as they were (the rounds read them): once more with the Cholesky QR
            del row_block, rotations
            stats.add("generalized_ritz_fallbacks", 1.0)
            holder.append(columns)
            return _orthonormal_ritz_block(
                xp, operator, holder, group, layout, dimension, requested, residuals, chunk, stats, False
            )
        if generalized:
            stats.add("generalized_ritz_passes", 1.0)
        values = group.bcast(values)
        rotations = group.bcast_array(rotations, (count, count), dtype)
        tile = max(1, exchange_bytes() // (dtype.itemsize * max(count, 1)))
        _rotate_rows_in_place(xp, row_block, rotations, tile)
        del rotations
        group.rows_to_columns_block(row_block, columns, plan, starts)
        del row_block
    norms = None
    if residuals:
        with stats.timed("residual_seconds"):
            levels = np.asarray(values, dtype=np.float64)
            squares = xp.zeros(int(requested), dtype=xp.float64)
            for g0, l0, width in requested_spans(layout, group.rank, int(requested)):
                for c0 in range(0, width, chunk):
                    c1 = min(c0 + chunk, width)
                    block = xp.ascontiguousarray(columns[:, l0 + c0 : l0 + c1])
                    applied = operator.apply(block)
                    squares[g0 + c0 : g0 + c1] = _residual_squares(
                        xp, applied, block, xp.asarray(levels[g0 + c0 : g0 + c1])
                    )
                    del block, applied
            norms = np.sqrt(np.asarray(group._host(group.sum(squares)), dtype=np.float64))
    return columns, np.asarray(values, dtype=np.float64), norms


def _block_columns(xp, vectors, group: ColumnGroup, layout: ColumnLayout, dimension: int):
    """``vectors`` (a saved basis, on the device or a host copy) as columns with the room of the block route."""
    on_device = not isinstance(vectors, np.ndarray) or xp is np
    if on_device and group.has_block_room(vectors, layout, dimension):
        return vectors
    dtype = np.dtype(vectors.dtype)  # complex128, or float64 of a real basis
    block = group.allocate_block(layout, dimension, dtype) if group.size > 1 else xp.empty(
        (int(dimension), layout.widths[group.rank]), dtype=dtype, order="F")
    if isinstance(vectors, np.ndarray) and xp is not np:
        block.set(np.asfortranarray(vectors))
    else:
        block[...] = vectors
    return block


def _generalized_ritz_rows(
    xp,
    operator,
    holder: list,
    group: ColumnGroup,
    layout: ColumnLayout,
    dimension: int,
    requested: int,
    residuals: bool,
    chunk: int,
    stats: _Stats,
):
    """The Rayleigh-Ritz of the filtered columns ``holder[0]`` themselves on the rows route
    (:func:`generalized_ritz_routes_setting`).

    ``X`` to rows, ``H X`` written over the filtered columns and to rows, ``S = X^H X`` and ``A = X^H H X``
    summed to the root, which solves the equilibrated problem with its audit (:func:`_whitened_ritz`), the rows
    rotated by the broadcast ``C`` and the residuals of the ``requested`` pairs, where asked for, from ``(H X) C``:
    three moves of the basis where :func:`_orthonormal_ritz` makes four, and one Gram matrix where its shifted
    Cholesky QR forms three.  Returns what :func:`_orthonormal_ritz` returns, or ``(None, rows, None)`` where the
    audit refuses the pass, with ``rows`` the rows of the filtered columns for the orthonormalization of before.
    """
    with stats.timed("ritz_seconds"):
        filtered = holder.pop()
        rows = group.to_rows(filtered, layout, dimension)  # with one rank the filtered block itself
        width = int(filtered.shape[1])
        target = xp.empty_like(filtered) if group.size == 1 else filtered
        for c0 in range(0, width, chunk):  # H X, chunk by chunk (written over the filtered X on several ranks)
            c1 = min(c0 + chunk, width)
            target[:, c0:c1] = operator.apply(xp.ascontiguousarray(filtered[:, c0:c1]))
        applied = target if group.size == 1 else group.to_rows(filtered, layout, dimension)
        del filtered, target
        own, count = rows.shape
        row_chunk = _row_chunk(count)
        projection = xp.zeros((count, count), dtype=rows.dtype)
        for r0 in range(0, own, row_chunk):
            r1 = min(r0 + row_chunk, own)
            projection += rows[r0:r1].conj().T @ applied[r0:r1]
        lower = group.lower_sum_to_root(projection)
        del projection
    with stats.timed("overlap_seconds"):
        overlap = group.lower_sum_to_root(_gram(xp, rows, row_chunk))
    with stats.timed("ritz_seconds"):
        values = rotations = None
        failed = False
        if group.is_root:
            found = _whitened_ritz(xp, overlap, lower)
            failed = found is None
            if not failed:
                values, rotations = found
                values = np.ascontiguousarray(group._host(values), dtype=np.float64)
        del lower, overlap
        if bool(group.bcast(failed)):
            del applied, rotations
            return None, rows, None
        values = group.bcast(values)
        rotations = group.bcast_array(rotations, (count, count), np.dtype(rows.dtype))
        norms = None
        squares = None
        if residuals:
            wanted = rotations[:, :requested]
            levels = xp.asarray(np.asarray(values[:requested], dtype=np.float64))
            squares = xp.zeros(requested, dtype=xp.float64)
        for r0 in range(0, own, row_chunk):
            r1 = min(r0 + row_chunk, own)
            rotated = rows[r0:r1] @ rotations
            if squares is not None:
                squares += _residual_squares(xp, applied[r0:r1] @ wanted, rotated[:, :requested], levels)
            rows[r0:r1] = rotated
            del rotated
        del applied, rotations
        if squares is not None:
            norms = np.sqrt(np.asarray(group._host(group.sum(squares)), dtype=np.float64))
        local = group.to_columns(rows, layout, dimension, copy=False)
    del rows
    return local, np.asarray(values, dtype=np.float64), norms


def _orthonormal_ritz(
    xp,
    operator,
    holder: list,
    group: ColumnGroup,
    layout: ColumnLayout,
    dimension: int,
    requested: int,
    residuals: bool,
    chunk: int,
    stats: _Stats,
    generalized: bool = False,
):
    """Orthonormalization and Rayleigh-Ritz of the filtered columns ``holder[0]``; see the module text.

    The filtered block is taken out of ``holder`` and released once it has moved to rows.  Returns
    this rank's rotated columns, the Ritz values (host, ascending) and the residual norms of the
    ``requested`` lowest pairs (host) or ``None``.  ``generalized``: the Rayleigh-Ritz of the filtered columns
    themselves (:func:`_generalized_ritz_rows`), the shifted Cholesky QR only for a pass its audit refuses.
    """
    if generalized:
        local, values, norms = _generalized_ritz_rows(
            xp, operator, holder, group, layout, dimension, requested, residuals, chunk, stats
        )
        if local is not None:
            stats.add("generalized_ritz_passes", 1.0)
            return local, values, norms
        stats.add("generalized_ritz_fallbacks", 1.0)
        rows = values  # the rows of the filtered columns, as the move of the other branch makes them
        del values
        with stats.timed("orthonormalize_seconds"):
            _cholesky_qr_rows(xp, rows, group, dimension)
    else:
        with stats.timed("orthonormalize_seconds"):
            filtered = holder.pop()
            rows = group.to_rows(filtered, layout, dimension)
            del filtered
            _cholesky_qr_rows(xp, rows, group, dimension)
    with stats.timed("ritz_seconds"):
        columns = group.to_columns(rows, layout, dimension)
        width = int(columns.shape[1])
        for c0 in range(0, width, chunk):  # H X written over X, chunk by chunk
            c1 = min(c0 + chunk, width)
            columns[:, c0:c1] = operator.apply(xp.ascontiguousarray(columns[:, c0:c1]))
        applied = group.to_rows(columns, layout, dimension)
        del columns
        own, count = rows.shape
        row_chunk = _row_chunk(count)
        projection = xp.zeros((count, count), dtype=rows.dtype)
        for r0 in range(0, own, row_chunk):
            r1 = min(r0 + row_chunk, own)
            projection += rows[r0:r1].conj().T @ applied[r0:r1]
        lower = group.lower_sum_to_root(projection)  # the root diagonalizes it
        del projection
        values = rotations = None
        if group.is_root:
            hermitian = lower + xp.tril(lower, -1).conj().T
            values, rotations = xp.linalg.eigh(hermitian)
            del hermitian
            values = np.ascontiguousarray(group._host(values), dtype=np.float64)
        del lower
        values = group.bcast(values)
        rotations = group.bcast_array(rotations, (count, count), np.dtype(rows.dtype))
        for r0 in range(0, own, row_chunk):
            r1 = min(r0 + row_chunk, own)
            rows[r0:r1] = rows[r0:r1] @ rotations
    norms = None
    if residuals:
        with stats.timed("residual_seconds"):
            wanted = rotations[:, :requested]
            levels = xp.asarray(np.asarray(values[:requested], dtype=np.float64))
            squares = xp.zeros(requested, dtype=xp.float64)
            for r0 in range(0, own, row_chunk):
                r1 = min(r0 + row_chunk, own)
                rotated = applied[r0:r1] @ wanted
                squares += _residual_squares(xp, rotated, rows[r0:r1, :requested], levels)
                del rotated
            norms = np.sqrt(np.asarray(group._host(group.sum(squares)), dtype=np.float64))
    del applied, rotations
    with stats.timed("ritz_seconds"):
        local = group.to_columns(rows, layout, dimension, copy=False)
    del rows
    return local, np.asarray(values, dtype=np.float64), norms


# ------------------------------------------------------------------- the solves
def _bounds(
    xp, operator, dimension: int, steps: int, seed: int, group: ColumnGroup, stats: _Stats, *, middle=False,
    rule: str = "parsec",
):
    """The Lanczos interval of the pool root (every rank runs the same short Lanczos on its replica):
    ``(upper, theta_min)``, with ``middle`` also PARSEC's middle of the spectrum; ``rule`` and ``steps`` as
    :func:`parsec_python.Eigensolvers.spectral_bounds.bound_request` gives them for the filter's settings."""
    with stats.timed("lanczos_seconds"):
        found = _lanczos_upper_bound(
            xp, operator, dimension, steps, np.random.default_rng(seed), rule=rule,
            **({"with_middle": True} if middle else {}),
        )
    return group.bcast(tuple(float(value) for value in found))


def _random_columns(xp, seed: int, dimension: int, working: int, layout: ColumnLayout, rank: int, chunk: int,
                    group: ColumnGroup | None = None, real_basis: bool = False):
    """This rank's columns of the start basis of :func:`.chebff_spinor._first_solve`: the same stream
    (``default_rng(seed)``, real then imaginary parts, :data:`.chebff_spinor.START_COLUMNS` columns at a
    time, whatever ``chunk`` is), replayed in full.  ``real_basis`` (a real operator, the real Gamma point): the
    real parts alone, as the one-device solver draws them.

    With ``group`` (the block route) the columns are column-major in an allocation with room for the rows.
    """
    rng = xp.random.default_rng(seed)
    dtype = xp.float64 if real_basis else xp.complex128
    if group is None:
        local = xp.empty((dimension, layout.widths[rank]), dtype=dtype)
    elif group.size > 1:
        local = group.allocate_block(layout, dimension, dtype)
    else:
        local = xp.empty((dimension, layout.widths[rank]), dtype=dtype, order="F")
    spans = layout.spans(rank)
    for c0 in range(0, working, START_COLUMNS):
        c1 = min(c0 + START_COLUMNS, working)
        real = rng.uniform(-1.0, 1.0, (dimension, c1 - c0))
        if real_basis:
            for g0, l0, count in spans:
                first, last = max(g0, c0), min(g0 + count, c1)
                if last > first:
                    local[:, l0 + first - g0 : l0 + last - g0] = real[:, first - c0 : last - c0]
            del real
            continue
        imaginary = rng.uniform(-1.0, 1.0, (dimension, c1 - c0))
        for g0, l0, count in spans:
            first, last = max(g0, c0), min(g0 + count, c1)
            if last > first:
                local[:, l0 + first - g0 : l0 + last - g0] = real[:, first - c0 : last - c0] + 1j * imaginary[
                    :, first - c0 : last - c0
                ]
        del real, imaginary
    return local


def _filter_local(
    xp, operator, source, layout: ColumnLayout, rank: int, groups, center, half_span, sigma_one, chunk, stats=None,
    in_place: bool = False, merged: bool = False,
):
    """Filter this rank's columns of every degree group ``(start, stop, degree, entering, produced)``.

    An operator with :attr:`fused_recurrence` takes every step of the recurrence in its stencil kernel.
    With ``in_place`` the filtered columns are written over ``source`` (every chunk is copied before its
    recurrence, so no chunk reads what another wrote), which then holds them.  ``merged``: all the groups in the
    same launches (:func:`.chebff_spinor._filter_merged`, ``PARSEC_KPOINT_FILTER_MERGE``).
    """
    out = source if in_place else xp.empty_like(source)
    fused = bool(getattr(operator, "fused_recurrence", False)) and stats is not None
    if merged:
        # PARSEC_KPOINT_FILTER_MERGE: this rank's columns (in global order, so their degrees ascend) in the same
        # launches, each to the degree and the sigma sequence of its group
        width = int(layout.widths[rank])
        top = max(int(degree) for _, _, degree, _, _ in groups)
        degrees = np.zeros(width, dtype=np.int64)
        before = np.zeros((max(top - 1, 0), width))
        after = np.zeros((max(top - 1, 0), width))
        for start, stop, degree, entering, produced in groups:
            for g0, l0, count in layout.spans(rank):
                first, last = max(g0, start), min(g0 + count, stop)
                if last <= first:
                    continue
                local = slice(l0 + first - g0, l0 + last - g0)
                degrees[local] = int(degree)
                if degree > 1:
                    before[: degree - 1, local] = entering[:, first - start : last - start]
                    after[: degree - 1, local] = produced[:, first - start : last - start]
        if width:
            _filter_merged(
                xp, operator, source, out, slice(0, width), degrees, center, half_span, sigma_one, before, after,
                chunk, fused=fused, stats=stats if fused else None,
            )
        return out
    for start, stop, degree, entering, produced in groups:
        for g0, l0, count in layout.spans(rank):
            first, last = max(g0, start), min(g0 + count, stop)
            if last <= first:
                continue
            (_filter_group_fused if fused else _filter_group)(
                xp,
                operator,
                source,
                out,
                slice(l0 + first - g0, l0 + last - g0),
                int(degree),
                center,
                half_span,
                sigma_one,
                entering[:, first - start : last - start],
                produced[:, first - start : last - start],
                chunk,
                *((stats,) if fused else ()),
            )
    return out


def _copy_local(source, out, layout: ColumnLayout, rank: int, start: int, stop: int) -> None:
    """Copy this rank's columns of the global range ``[start, stop)`` from ``source`` to ``out`` (local blocks)."""
    for g0, l0, count in layout.spans(rank):
        first, last = max(g0, start), min(g0 + count, stop)
        if last > first:
            out[:, l0 + first - g0 : l0 + last - g0] = source[:, l0 + first - g0 : l0 + last - g0]


def _start_columns(xp, group: ColumnGroup, saved, old_layout: ColumnLayout, layout: ColumnLayout, dimension: int,
                   dtype):
    """``(columns, kept)``: this rank's columns of ``layout`` whose leading ``kept`` global columns are the saved
    columns of a former basis (``saved``, this rank's columns of ``old_layout``, host or device) and the others zero;
    collective over ``group`` (the columns move through blocks of rows, as :func:`.kpoint_sectors.trimmed_state`
    moves a cut basis)."""
    kept = min(int(old_layout.columns), int(layout.columns))
    old = xp.asarray(saved, dtype=dtype)
    rows = group.to_rows(old, old_layout, dimension)
    del old
    padded = xp.zeros((int(rows.shape[0]), int(layout.columns)), dtype=dtype)
    padded[:, :kept] = rows[:, :kept]
    del rows
    columns = group.to_columns(padded, layout, dimension)
    del padded
    return columns, kept


def solve_column_eigval(
    operator: Any,
    requested_states: int,
    *,
    settings,
    group: ColumnGroup,
    state: ColumnEigvalState | None = None,
    xp=None,
    sync: Callable[[], None] | None = None,
    converge_first: bool = False,
    tolerance: float | None = None,
    max_extra_cycles: int | None = None,
    residual_period: int | None = None,
    route: str | None = None,
    start=None,
) -> SpinorEigvalResult:
    """One eigensolve of the SCF loop with the basis shared by the ranks of ``group``.

    The policy, arguments and result of :func:`.chebff_spinor.solve_spinor_eigval`; ``operator`` is
    this rank's replica of the whole operator; ``result.vectors`` and ``result.state.vectors`` are this
    rank's columns (``result.state.layout``); the eigenvalues and residuals are the same on every rank.

    ``start``: for a first solve of a basis that grows (a k-point sector, ``PARSEC_KPOINT_SECTOR_WARM_GROWTH``), the
    pair ``(layout, columns)`` of its former basis on this rank (host or device), whose columns replace the leading
    columns of the random start (collective: every rank of ``group`` gives its own or every rank ``None``).
    """
    if xp is None:
        from ..backends.cupy import require_cupy

        xp, _ = require_cupy()
    stats = _Stats(sync)
    counted = _CountingOperator(operator, stats)
    dimension = int(operator.shape[0])
    working = min(int(requested_states) + int(settings.safety_buffer), dimension)
    if not 1 <= requested_states <= dimension:
        raise ValueError(f"requested_states must be between 1 and {dimension}, got {requested_states}")
    chunk = _filter_columns(POOL_FILTER_COLUMNS)
    period = _residual_period() if residual_period is None else int(residual_period)
    layout = ColumnLayout(working, settings.subspace.block_size, group.size)
    block_route = (group.route if route is None else route) == "block"
    ritz_pass = _orthonormal_ritz_block if block_route else _orthonormal_ritz
    before = group.statistics()
    reusable = (
        state is not None
        and state.vectors is not None
        and state.operator_dimension == dimension
        and state.working_states == working
        and state.layout == layout
        # a real subspace for a real operator (the real Gamma point), a complex one otherwise
        and (np.dtype(state.vectors.dtype) == np.float64) == _real_arithmetic(operator)
    )
    if not reusable:
        chebff = settings.chebff
        relative = None
        extra = 0
        if converge_first:
            relative = float(settings.chebdav.convergence_tolerance if tolerance is None else tolerance)
            if max_extra_cycles is None:
                # PARSEC_KPOINT_EXTRA_CYCLES (default 24): an invalid value is an error, as on the host solver
                from parsec_python.Eigensolvers.eigval import first_solve_extra_cycles

                max_extra_cycles = first_solve_extra_cycles()
            extra = int(max_extra_cycles)
        saved = None
        if start is not None:
            # the saved columns laid out as the leading columns of the new basis, before its random start is drawn
            saved = _start_columns(
                xp, group, start[1], start[0], layout, dimension,
                xp.float64 if _real_arithmetic(operator) else xp.complex128,
            )
            start = None
        vectors = _random_columns(
            xp, chebff.random_seed, dimension, working, layout, group.rank, chunk, group if block_route else None,
            real_basis=_real_arithmetic(operator),
        )
        if saved is not None:
            columns, kept = saved
            del saved
            scale = start_column_scale(dimension, not _real_arithmetic(operator))
            for g0, l0, count in layout.spans(group.rank):
                inside = max(0, min(count, kept - g0))
                if inside:
                    vectors[:, l0 : l0 + inside] = columns[:, l0 : l0 + inside]
                if inside < count:
                    vectors[:, l0 + inside : l0 + count] *= scale
            del columns
        bound_rule, bound_steps = bound_request(chebff)
        upper_bound, smallest_ritz = _bounds(
            xp, counted, dimension, bound_steps, chebff.random_seed + 1, group, stats, rule=bound_rule
        )
        lower_bound = (2.0 * smallest_ritz + upper_bound) / 3.0  # chebff.f90z
        total_cycles = chebff.filter_cycles if not converge_first else max(chebff.filter_cycles, chebff.filter_cycles + extra)
        residuals = None
        eigenvalues = np.empty(working)
        # PARSEC_FIRST_SOLVE_LOCKING (first_solve_locks): the degree of every column in the next cycle (0: locked),
        # None: all at the degree of the cycles; the same on every rank (the residuals and the tolerance are the pool's)
        locking = converge_first and first_solve_locks(working, dimension, settings)
        degrees = None
        for cycle in range(total_cycles):
            half_span = 0.5 * (upper_bound - lower_bound)
            if half_span <= 0.0:
                raise ValueError("upper_bound must be greater than lower_bound")
            center = 0.5 * (upper_bound + lower_bound)
            denominator = smallest_ritz - center
            if denominator == 0.0:
                raise ValueError("reference_eigenvalue cannot equal the interval center")
            sigma_one = half_span / denominator
            runs = [(0, working, int(chebff.polynomial_degree))] if degrees is None else degree_runs(degrees)
            one_degree = []
            for run_start, run_stop, run_degree in runs:
                if run_degree == 0:
                    continue
                entering, produced, _ = _chain(sigma_one, sigma_one, run_degree)
                shape = (len(entering), run_stop - run_start)
                one_degree.append(
                    (
                        run_start,
                        run_stop,
                        run_degree,
                        np.broadcast_to(np.asarray(entering)[:, None], shape),
                        np.broadcast_to(np.asarray(produced)[:, None], shape),
                    )
                )
            with stats.timed("filter_seconds"):
                # the filtered block lives only in ``holder``: the Rayleigh-Ritz pass releases it
                holder = [
                    _filter_local(
                        xp, counted, vectors, layout, group.rank, one_degree, center, half_span, sigma_one, chunk, stats,
                        in_place=block_route,
                    )
                ]
                for run_start, run_stop, run_degree in runs:
                    if run_degree == 0:
                        # locked columns of a converged first solve: as they are (in place they are already there)
                        stats.add("locked_columns", run_stop - run_start)
                        if holder[0] is not vectors:
                            _copy_local(vectors, holder[0], layout, group.rank, run_start, run_stop)
                del vectors
            _check_finite_columns(xp, holder[0], group)
            last = cycle + 1 == total_cycles
            measure = (converge_first and cycle + 1 >= chebff.filter_cycles) or (last and period > 0)
            if cycle > 0 and generalized_ritz_on("block" if block_route else "rows"):
                # from the second cycle on the filter starts from Ritz vectors, as a SUBSPACE step does
                vectors, eigenvalues, residuals = ritz_pass(
                    xp, counted, holder, group, layout, dimension, int(requested_states), measure, chunk, stats, True
                )
            else:
                vectors, eigenvalues, residuals = ritz_pass(
                    xp, counted, holder, group, layout, dimension, int(requested_states), measure, chunk, stats
                )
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
            if converge_first and cycle + 1 >= chebff.filter_cycles:
                scale = max(float(np.max(np.abs(eigenvalues[:requested_states]))), 1.0e-8)
                if bool(residuals.max() <= relative * scale) or last:
                    stats.add("extra_cycles", cycle + 1 - chebff.filter_cycles)
                    break
                if locking:
                    degrees = converged_solve_degrees(
                        residuals, relative * scale, working, int(chebff.polynomial_degree)
                    )
        new_state = ColumnEigvalState(
            vectors=vectors,
            eigenvalues=eigenvalues,
            working_states=working,
            operator_dimension=dimension,
            first_filter=True,
            filter_lower_bound=None,
            filters_completed=0,
            layout=layout,
        )
        stats.add("first_solves", 1)
    else:
        subspace = settings.subspace
        bound_rule, bound_steps = bound_request(subspace)
        upper, smallest, middle = _bounds(
            xp,
            counted,
            dimension,
            bound_steps,
            subspace.random_seed + state.filters_completed,
            group,
            stats,
            middle=True,
            rule=bound_rule,
        )
        # the lower-bound rule of every SUBSPACE filter (Smart_Subspace), as the one-device solver takes it
        lower_bound, upper_bound = subspace_filter_bounds(
            subspace.lower_bound_rule,
            float(np.max(state.eigenvalues)),
            state.filter_lower_bound,
            state.first_filter,
            _Bounds(upper, smallest, middle),
        )
        degree = _adapt_polynomial_degree(subspace.polynomial_degree, lower_bound, upper_bound)
        # PARSEC's split, or the degrees of the Ritz values (PARSEC_FILTER_DEGREE_PLAN=rate; the same on every rank:
        # the saved Ritz values and the bounds are the pool's)
        blocks = later_filter_blocks(
            subspace, state.eigenvalues, lower_bound, upper_bound, degree, working, first_pass=state.first_filter,
            minimum_run=chunk,
        )
        half_span = 0.5 * (upper_bound - lower_bound)
        center = 0.5 * (upper_bound + lower_bound)
        sigma_one = half_span / (lower_bound - center)  # the reference is the lower edge: -1
        # the sigma sequences of the one-device step (carried from one block to the next)
        entering_by_degree: dict[int, list[np.ndarray]] = {}
        produced_by_degree: dict[int, list[np.ndarray]] = {}
        carried: float | None = None
        for block in blocks:
            initial = sigma_one if (subspace.reset_recurrence_per_block or carried is None) else carried
            entering, produced, final = _chain(sigma_one, initial, block.degree)
            carried = final
            width = block.stop - block.start
            entering_by_degree.setdefault(block.degree, []).append(np.repeat(np.asarray(entering)[:, None], width, axis=1))
            produced_by_degree.setdefault(block.degree, []).append(np.repeat(np.asarray(produced)[:, None], width, axis=1))
        groups = []
        for group_degree in sorted({block.degree for block in blocks}):
            members = [block for block in blocks if block.degree == group_degree]
            start, stop = members[0].start, members[-1].stop
            if sum(block.stop - block.start for block in members) != stop - start:
                raise RuntimeError("blocks of equal degree are not contiguous")
            groups.append(
                (
                    start,
                    stop,
                    group_degree,
                    np.concatenate(entering_by_degree[group_degree], axis=1),
                    np.concatenate(produced_by_degree[group_degree], axis=1),
                )
            )
        with stats.timed("filter_seconds"):
            source = _block_columns(xp, state.vectors, group, layout, dimension) if block_route else state.vectors
            state.vectors = None  # consumed
            holder = [
                _filter_local(
                    xp, counted, source, layout, group.rank, groups, center, half_span, sigma_one, chunk, stats,
                    in_place=block_route, merged=kpoint_filter_merge_setting() == "auto",
                )
            ]
            del source
        _check_finite_columns(xp, holder[0], group)
        completed = state.filters_completed + 1
        measure = period > 0 and completed % period == 0
        if generalized_ritz_on("block" if block_route else "rows"):
            vectors, eigenvalues, residuals = ritz_pass(
                xp, counted, holder, group, layout, dimension, int(requested_states), measure, chunk, stats, True
            )
        else:
            vectors, eigenvalues, residuals = ritz_pass(
                xp, counted, holder, group, layout, dimension, int(requested_states), measure, chunk, stats
            )
        if eigenvalues.shape != (working,):
            raise RuntimeError("Rayleigh-Ritz changed the filtered subspace's eigenvalue count")
        new_state = ColumnEigvalState(
            vectors=vectors,
            eigenvalues=eigenvalues,
            working_states=working,
            operator_dimension=dimension,
            first_filter=False,
            filter_lower_bound=lower_bound,
            filters_completed=completed,
            layout=layout,
        )
        stats.add("subspace_steps", 1)
        stats.add("polynomial_degree", degree)
    after = group.statistics()
    for name, value in after.items():
        stats.add(name, value - before.get(name, 0.0))
    return SpinorEigvalResult(
        eigenvalues=np.asarray(new_state.eigenvalues[:requested_states], dtype=np.float64).copy(),
        vectors=new_state.vectors,
        state=new_state,
        stats=dict(stats.values),
        residual_norms=residuals,
    )


def requested_spans(layout: ColumnLayout, rank: int, requested: int) -> list[tuple[int, int, int]]:
    """``(first global column, first local column, count)`` of this rank's columns below ``requested``."""
    spans = []
    for g0, l0, count in layout.spans(rank):
        take = min(count, int(requested) - g0)
        if take > 0:
            spans.append((g0, l0, take))
    return spans


__all__ = [
    "ColumnEigvalState",
    "ColumnGroup",
    "ColumnLayout",
    "requested_spans",
    "solve_column_eigval",
]
