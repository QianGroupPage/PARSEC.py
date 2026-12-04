"""Interpolative separable density fitting (ISDF) of the exact exchange on the devices (opt-in).

``PARSEC_FOCK_ISDF`` (``off`` by default; ``on`` or a number ``c``) replaces the pair solves of the exchange
operator ``W = V_x Psi`` of :mod:`.exchange_device` by an interpolation of the pair densities (Lu and Ying,
J. Comput. Phys. 302, 329 (2015); with the adaptively compressed exchange: Hu, Lin and Yang, J. Chem. Theory
Comput. 13, 5420 (2017), its eq. 14, 16 and 17; interpolation points from centroidal Voronoi tessellation, a
weighted K-means: Dong, Hu and Lin, J. Chem. Theory Comput. 14, 1311 (2018)).  Units and orbitals are those of
:mod:`.exchange_device` (``q = sqrt(h^3) psi``, Ry, occupations ``f`` per spin).

The pair products of the occupied orbitals ``q_i`` (``f_i`` above the exchange threshold) with every orbital
``q_j`` of the block (the ``States_Num`` columns) are interpolated through ``N`` grid points ``r_mu``,

``q_i(r) q_j(r) ~ sum_mu zeta_mu(r) q_i(r_mu) q_j(r_mu)``,

with the interpolation vectors of the least-squares fit weighted by ``f_i``:
``zeta = (P o Q) G^-1``, ``P(r, mu) = sum_i f_i q_i(r) q_i(r_mu)``, ``Q(r, mu) = sum_j q_j(r) q_j(r_mu)``,
``G = P(r_nu, r_mu) o Q(r_nu, r_mu)`` (``o`` the elementwise product: the fit never forms a pair density).  The
potential of a pair is then ``sum_mu V_mu q_i(r_mu) q_j(r_mu)`` with ``V_mu = v[zeta_mu / h^3]`` (one solve of the
pair solver per point instead of one per pair), and

``W_j(r) = (V_x q_j)(r) = - sum_mu V_mu(r) P(r, r_mu) q_j(r_mu)``,

a matrix product.  ``M = -Psi^T W`` of this ``W`` is not symmetric (by the interpolation error); its antisymmetric
part ``A`` is removed from ``W`` inside the span of ``Psi`` (``W <- W + Psi A``, per sector), so that the ACE built
from it (:func:`.exchange_device.compress_device_exchange`) gives ``E_x = (w/2) sum_i f_i <q_i|W_i>`` back at its own
orbitals: the estimate dexx of the Fock loop has no floor of the asymmetry and goes to zero at the loop's fixed point.
The interpolated exchange is not exactly quadratic in the density matrix (its fit follows the orbitals, the empty ones
too), so dexx can be negative on the way: the Fock loop of the interpolation stops at ``|dexx| < Exx_Tolerance``
(:func:`parsec_python.SCF.hybrid.run_hybrid_scf`, with a NOTE where dexx is negative), and ``|dexx|`` keeps a floor
of the fits (:data:`PIVOT_TOLERANCE`): a tolerance below it ends at ``Exx_Max_Iter``.  The result changes by the
interpolation error, which falls fast with ``c`` (Hu, Lin, Yang, Table 1: Si216 HSE06 4.1e-5 Ha/atom at ``c = 10``,
7.9e-7 at 20).

Columns of the ACE (``PARSEC_FOCK_ISDF_ACE``).  ``auto`` (default): the right factor ``Q`` of the fit, the weights of
the points and the ACE take the occupied states of each sector and its lowest empty ones only (:func:`ace_positions`,
:func:`.exchange_device.compress_device_exchange`); the ACE of those columns applies the interpolated ``V_x`` to every
occupied orbital as its build does, so ``<a|V_ACE|i> = <a|W_i>`` for every vector ``a`` and the occupied manifold and
the energies do not need the columns above, whose levels see the Nystrom approximation of the operator.  Measured
(A100, C185H124 PBE0 at ``c = 8``, 2026-11-28): with every column (the 43 empty states of ``States_Num`` 475) the
outer loop took 9 iterations against 4 of the pair solves, its dexx negative from the third on and creeping to the
tolerance; with ``States_Num`` 440 (8 empty states) 4 iterations and forces twice as close to the pair solves'
(6.6e-5 against 1.3e-4 Ry/bohr); with the right factor cut alone and ``W`` of every column in the ACE, 6 or 7
iterations and forces 1.5e-4 to 4.1e-4 Ry/bohr off (the symmetric part of ``M`` takes the unfitted ``W`` of the
columns above).  The empty columns of the block, whose products the fixed points fit worst and whose span moves from
one inner loop to the next with the convergence of the top of the block, drove the outer loop: with ``auto`` the same
run takes 5 outer iterations, its forces 5.6e-5 Ry/bohr from the pair solves' (C87H76 at 8: 4 against 7; at 12 4
against 5 for both).  ``all``: every column, as before.

Rank.  ``N = 2 c n_occ`` points for a channel of ``n_occ`` occupied orbitals: ``c`` points per electron of a closed
shell, the convention of the papers (``PARSEC_FOCK_ISDF=on`` takes :data:`DEFAULT_RANK`); a spin channel, whose pairs
are as many as those of the unpolarized orbitals, takes as many.  A channel whose ``N`` is not below the pair solves
of its exact build keeps the exact pairs: as many solves, and no error.  The decision and the points are made at the
first build of a Fock loop (the start orbitals) and kept for every build of that loop, so that the operator is a fixed
function of the orbitals (Hu, Lin and Yang keep the points of the first outer iteration as well); a new structure (a
new loop) selects them again, its K-means started from the centroids of the structure before (Dong, Hu and Lin do so
in dynamics: the points, and the energy, then follow the atoms; structures of separate runs start from their own
draw, and their energies are not a smooth function of the positions at the level of the interpolation error).

Points.  A weighted K-means (Lloyd's iterations from a weighted random draw with a fixed seed, stopped when fewer
than :data:`KMEANS_TOLERANCE` of the points change their cluster) of the candidate grid points with the weight
``(sum_i f_i q_i^2)(sum_j q_j^2)``, the squared row norm of the weighted pair matrix; each point is the member of
its cluster nearest to the centroid.  Candidates are the points that hold all but :data:`WEIGHT_TAIL` of the
weight.  At the first build a pivoted Cholesky factorization of ``G`` scaled to a unit diagonal (scaling a point
does not change the fit) keeps the points whose rows of the pair matrix are independent to :data:`PIVOT_TOLERANCE`:
redundant points are dropped (fewer solves), and the kept ``G`` is factorized by Cholesky in every build (the
pseudo-inverse with :data:`PSEUDO_INVERSE_CUTOFF` where that fails).  The sums of the iterations are formed in a
fixed order: the points do not depend on the run.

Symmetry.  Sector orbitals of a box symmetric about the origin (the parity path of :mod:`.exchange_device`, the
sectors of a group ``H`` of diagonal reflections) are interpolated in the coset form of that path, whose ``m R``
rows are a fundamental domain of ``H``; the sector orbitals of a periodic cell with half-cell translations ``T``
in the coset form of their translation classes (:mod:`.exchange_translations`), a fundamental domain of ``T``.  The
points are chosen there (among the points without a stabilizer), and their images under the group are the points
of the full grid.  A pair density of sectors ``a`` and ``b`` lies in the sector of the product character
``chi_a chi_b``; with the images of every point among the points, the fit decouples into one fit per product
character ``c`` with ``N / |H|`` points of the domain, whose vectors lie in sector ``c``:
``zeta^c = (sum_a P_a o Q_(a c)) (G^c)^-1`` on the coset rows, solved in the classes of ``c`` (on the octant, or the
reduced box of the translations), and ``W_b -= (V^c o P_a) Psi_b(r_mu)`` for ``b = a c``.  That is the fit of the
full grid with the symmetric point set, at ``1/|H|^2`` of its dense work and with the solves of the classes.  The
weighted sectors of a point group (``PARSEC_ORBITAL_GROUP_HYBRID``) add the coset images of their states as
occupied partners (left factors, never targets), as the pair solves do.  The sources of one character on the group
are one block of the fit (a cell's many sectors fall into the few characters of its translations), so that every
fit is a few large matrix products.  Other orbitals (the full grid of an input without sectors, sectors without such
classes) are interpolated on the full grid with one fit.

Devices and memory.  Every device of a build takes fits (product characters, or slices of the points of one fit),
with a copy of the orbital blocks in the rows of the layout and an accumulator of ``W`` for every target; the parts of
``W`` are added on the device of each sector and folded.  A slice of the interpolation vectors takes at most half the
free memory of its device and :data:`SLICE_BYTES` where that leaves it twice as wide as the factors of its fit; the
slices of every fit of a build on a device are views of one block, allocated once as wide as the widest fit can be
(a block per slice left CuPy's pool with a new block wherever a fit was wider than the one before).  So
a build holds about twice the orbitals of a channel (in the coset form: the full grid over ``|H|``) on every device
besides the slices; :func:`isdf_planned_bytes` is added to what stays of the exchange (the ACE projectors, the
expansions and plans of the pair solver) in the memory plan of the sectors, a plan that cannot fit a device (on the
full grid too) is refused before the SCF (:func:`require_isdf_memory`), and a build leaves out the devices whose
free memory does not hold its copies (a ``MemoryError`` where the device of the blocks cannot).  The rows of a fit are
not split across devices.

Not covered (refused by the Fock loop, :func:`parsec_python.SCF.hybrid.run_hybrid_scf`): the exchange service of
several MPI ranks, k-point meshes, the host reference engine.

Nothing here prints or opens files.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
from threading import Lock
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from parsec_python.V_xc.exact_exchange import ISDF_DEFAULT_RANK as DEFAULT_RANK
from parsec_python.V_xc.exact_exchange import ISDF_SETTING, exchange_occupation_threshold, fock_isdf_setting

#: Seed of the weighted draw that starts the K-means.
KMEANS_SEED = 1311
#: Lloyd's iterations at most, and the share of points changing their cluster below which they stop.
KMEANS_MAX_ITERATIONS = 100
KMEANS_TOLERANCE = 1.0e-3
#: Candidate points: the largest weights that hold all but this share of the total weight.
WEIGHT_TAIL = 1.0e-10
#: Relative residual (``G`` scaled to a unit diagonal) below which the pivoted Cholesky drops a point.  The kept points
#: set the condition of the fits, and with it the floor of dexx in a Fock loop (C35H36 PBE0 with an SCF of 1e-9 Ry:
#: about 1e-8 Ry at ``c`` 8 to 16; 1e-6 Ry at 12 and 16 with 1e-8, the default ``Exx_Tolerance``, whose energies are
#: 2e-6 to 5e-6 Ry per atom and forces up to 1.2e-5 Ry/bohr closer to the pair solves, and whose loop of C795H300
#: at 12 took 15 outer iterations against 25 here).
PIVOT_TOLERANCE = 1.0e-6
#: Relative eigenvalue cutoff of the pseudo-inverse of the scaled ``G`` where its Cholesky factorization fails.
PSEUDO_INVERSE_CUTOFF = 1.0e-11
#: Bytes of the work arrays of one chunk of rows (the products ``P``, ``Q`` and their sum).
CHUNK_BYTES = 512 * 1024 * 1024
#: Share of a device's free memory that a slice of interpolation vectors may take, and the bytes it takes at most
#: where that leaves it at least twice as wide as the factors of its fit (whose products every slice forms again).
SLICE_SHARE = 0.5
SLICE_BYTES = 4 * 1024**3
#: Share of a device's memory a build leaves free beside its blocks, accumulators and work (CuPy's pool, cuBLAS).
MEMORY_MARGIN = 0.05
#: ``PARSEC_FOCK_ISDF_ACE=auto``: the empty states of each sector that the fit and the ACE take beside the occupied
#: ones, this share of the sector's occupied states (rounded up), at least :data:`ACE_MINIMUM`.
ACE_SHARE = 0.02
ACE_MINIMUM = 1


def ace_positions(orbitals) -> dict | None:
    """The columns (local positions per sector index) of the ACE of the interpolated exchange of a channel, ``None``
    for every column (``PARSEC_FOCK_ISDF_ACE=all``).

    ``auto`` (the default): the occupied states of each sector and its lowest empty ones (in the order of the
    channel's states), ``ceil(ACE_SHARE n_occ)`` of them and at least ``ACE_MINIMUM``.  The ACE built on these columns
    alone applies ``V_x`` exactly to the occupied orbitals and so gives ``<a|V_ACE|i> = <a|W_i>`` for every vector
    ``a``: the occupied manifold and the energy of the Fock loop do not need the columns above (the levels there see the
    Nystrom approximation of the operator), whose products the interpolation fits worst and whose drift from one inner
    loop to the next kept the outer loop going (module text)."""

    from parsec_python.V_xc.exact_exchange import isdf_ace_setting

    if isdf_ace_setting() == "all":
        return None
    partner = np.asarray(orbitals.partner_occupations(), dtype=np.float64)
    threshold = exchange_occupation_threshold()
    found = {}
    for index, sector in enumerate(orbitals.sectors):
        states = np.asarray(sector.states, dtype=np.int64)
        if not states.size:
            continue
        occupied = partner[states] > threshold
        empty = np.flatnonzero(~occupied)
        empty = empty[np.argsort(states[empty], kind="stable")]
        extra = max(ACE_MINIMUM, int(math.ceil(ACE_SHARE * int(np.count_nonzero(occupied)))))
        chosen = np.concatenate([np.flatnonzero(occupied), empty[:extra]])
        found[index] = np.sort(chosen).astype(np.int64)
    return found


def isdf_planned_bytes(*, full_size: int, rows: int | None, group_order: int, states: int, rank: float,
                       weighted: bool) -> int:
    """Device bytes of one build of the interpolation on a device of the process (an estimate before the run).

    The copy of the orbital blocks in the rows of the layout (every column; twice as many columns for the coset
    images of weighted sectors), the accumulators of ``W``, the ``G`` of a fit with its pivoted factor and inverse
    (``N/|H|`` points, ``N = 2 c n_occ`` with ``n_occ`` at most ``states``), a chunk of rows and the narrowest slice.
    ``rows`` are the coset rows of the parity classes, ``None`` for the full grid.
    """

    rows = int(full_size) if rows is None else int(rows)
    columns = int(states) * (2 if weighted else 1)
    points = int(math.ceil(2.0 * float(rank) * int(states) / max(1, int(group_order))))
    blocks = 8 * rows * columns + 8 * rows * int(states)
    fit = 3 * 8 * points * points + CHUNK_BYTES
    return int(blocks + fit + 8 * rows * min(points, 64))


def planned_layout(parity: dict | None, *, periodic: bool) -> tuple[int | None, int]:
    """``(rows, group_order)`` of :func:`isdf_planned_bytes` from the parity plan of the sectors
    (:func:`.exchange_device.planned_parity`): the coset rows of the parity classes of a cluster's sectors, else the
    full grid (``None``, ``|H| = 1``; for a periodic cell's translation classes, whose coset rows are fewer, an upper
    bound)."""

    cosets = 0 if parity is None or periodic else int(parity.get("cosets", 0))
    if cosets < 1:
        return None, 1
    return cosets * int(parity["octant_points"]), max(1, 8 // cosets)


def require_isdf_memory(counts: dict) -> None:
    """Refuse, before the SCF, a plan of the interpolated exchange (``counts``: bytes by device) that does not fit the
    share of a device a build may take (all but :data:`MEMORY_MARGIN`)."""

    from .exchange_device import _device_memory

    for device, planned in sorted(counts.items()):
        _available, total = _device_memory(int(device))
        limit = (1.0 - MEMORY_MARGIN) * float(total)
        if float(planned) > limit:
            raise MemoryError(
                f"{ISDF_SETTING}: the exchange with interpolated pair densities needs about {planned / 2**30:.1f} GiB "
                f"on device {int(device)} (the ACE projectors and the plans of the pair solver, a copy of the orbitals "
                f"in the rows of their classes, the accumulators of W and the fits), more than the "
                f"{100.0 * (1.0 - MEMORY_MARGIN):.0f} % of its {total / 2**30:.1f} GiB that it may take "
                f"({limit / 2**30:.1f} GiB); give fewer points per electron or set {ISDF_SETTING}=off"
            )


# ---------------------------------------------------------------------------
# Points: a weighted K-means (centroidal Voronoi tessellation).
# ---------------------------------------------------------------------------


def _host(values) -> np.ndarray:
    return np.asarray(values.get() if hasattr(values, "get") else values)


_KERNEL_SOURCE = r"""
// The nearest centroid of every point (squared distances, the first of equal ones): one thread per point, the
// centroids in tiles of the block's shared memory.
extern "C" __global__ void isdf_nearest(const double* __restrict__ points, const double* __restrict__ centroids,
                                        long long* __restrict__ labels, const long long n, const int k)
{
    extern __shared__ double tile[];
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double x = 0.0, y = 0.0, z = 0.0;
    if (i < n) {
        x = points[3 * i];
        y = points[3 * i + 1];
        z = points[3 * i + 2];
    }
    double best = 1.0e300;
    int which = 0;
    for (int start = 0; start < k; start += blockDim.x) {
        const int c = start + threadIdx.x;
        if (c < k) {
            tile[3 * threadIdx.x] = centroids[3 * c];
            tile[3 * threadIdx.x + 1] = centroids[3 * c + 1];
            tile[3 * threadIdx.x + 2] = centroids[3 * c + 2];
        }
        __syncthreads();
        const int count = min((int)blockDim.x, k - start);
        for (int j = 0; j < count; ++j) {
            const double dx = x - tile[3 * j];
            const double dy = y - tile[3 * j + 1];
            const double dz = z - tile[3 * j + 2];
            const double d = dx * dx + dy * dy + dz * dz;
            if (d < best) {
                best = d;
                which = start + j;
            }
        }
        __syncthreads();
    }
    if (i < n) labels[i] = which;
}
"""
_MODULES: dict = {}
_THREADS = 256


def kernels(cp):
    """The kernel of the K-means on the current device, compiled once per process (also ahead of a run)."""

    from ..backends.cupy_compile import compile_cupy_raw

    device = int(cp.cuda.Device().id)
    found = _MODULES.get(device)
    if found is None:
        module = cp.RawModule(code=_KERNEL_SOURCE, options=("--fmad=false",))
        compile_cupy_raw(module)
        found = module.get_function("isdf_nearest")
        _MODULES[device] = found
    return found


def _nearest(xp, points, centroids):
    """The index of the nearest centroid of every point (host ``int64``; the first of equal distances)."""

    if xp is np:
        count = int(points.shape[0])
        labels = np.empty(count, dtype=np.int64)
        squares = np.sum(centroids * centroids, axis=1)
        chunk = max(1024, int(2.0e8 // max(1, centroids.shape[0])))
        for start in range(0, count, chunk):
            stop = min(count, start + chunk)
            distances = squares[None, :] - 2.0 * (points[start:stop] @ centroids.T)
            labels[start:stop] = np.argmin(distances, axis=1)
        return labels
    kernel = kernels(xp)
    count = int(points.shape[0])
    labels = xp.empty(count, dtype=xp.int64)
    device_centroids = xp.ascontiguousarray(xp.asarray(centroids, dtype=xp.float64))
    kernel(
        ((count + _THREADS - 1) // _THREADS,),
        (_THREADS,),
        (points, device_centroids, labels, np.int64(count), np.int32(int(centroids.shape[0]))),
        shared_mem=3 * 8 * _THREADS,
    )
    return xp.asnumpy(labels)


def kmeans_points(
    xp,
    coordinates,
    weights,
    count: int,
    *,
    seed: int = KMEANS_SEED,
    max_iterations: int = KMEANS_MAX_ITERATIONS,
    tolerance: float = KMEANS_TOLERANCE,
    initial=None,
    centroids_out: list | None = None,
) -> tuple[np.ndarray, int]:
    """``count`` points of ``coordinates`` (``(n, 3)``) by a weighted K-means, and the iterations it took.

    Returns the sorted indices of the chosen points (each the member of its cluster nearest the centroid; an empty
    cluster gives none, so there may be fewer).  The start is ``initial`` (``(count, 3)`` centroids, those of the
    structure before: Dong, Hu and Lin start the K-means of a step of dynamics from the points of the step before, so
    that the points, and the energy, follow the atoms smoothly) or a weighted draw without replacement (the keys
    ``log(u)/w`` of Efraimidis and Spirakis, ``u`` from a generator with ``seed``).  ``centroids_out`` receives the
    final centroids.  The assignment runs on the
    device of ``coordinates`` (one kernel, :func:`kernels`), the sums of the centroids on the host in the order of
    the points (no reduction of CuPy, whose kernels a first run would compile).
    """

    n = int(coordinates.shape[0])
    count = int(count)
    if count >= n:
        return np.arange(n, dtype=np.int64), 0
    host_points = np.ascontiguousarray(_host(coordinates), dtype=np.float64)
    host_weights = np.asarray(_host(weights), dtype=np.float64)
    points = xp.ascontiguousarray(xp.asarray(host_points)) if xp is not np else host_points
    rng = np.random.default_rng(int(seed))
    keys = np.log(rng.random(n)) / np.maximum(host_weights, np.finfo(np.float64).tiny)
    start = np.argpartition(-keys, count - 1)[:count]
    start.sort()
    centroids = host_points[start].copy()
    if initial is not None and np.shape(initial) == (count, 3):
        centroids = np.array(initial, dtype=np.float64, copy=True)
    weighted = host_weights[:, None] * host_points
    labels = None
    iterations = 0
    for iterations in range(1, int(max_iterations) + 1):
        new = _nearest(xp, points, centroids)
        changed = n if labels is None else int(np.count_nonzero(new != labels))
        labels = new
        totals = np.bincount(labels, weights=host_weights, minlength=count)
        sums = np.stack([np.bincount(labels, weights=weighted[:, d], minlength=count) for d in range(3)], axis=1)
        filled = totals > 0.0
        centroids[filled] = sums[filled] / totals[filled, None]
        if changed <= tolerance * n:
            break
    # The member of every cluster nearest its centroid (the last assignment).
    distances = np.sum((host_points - centroids[labels]) ** 2, axis=1)
    order = np.lexsort((distances, labels))
    sorted_labels = labels[order]
    first = np.ones(n, dtype=bool)
    first[1:] = sorted_labels[1:] != sorted_labels[:-1]
    if centroids_out is not None:
        centroids_out.append(centroids.copy())
    return np.sort(order[first].astype(np.int64)), int(iterations)


def candidate_mask(weights, tail: float = WEIGHT_TAIL) -> np.ndarray:
    """Host mask of the points whose weights hold all but ``tail`` of the total (the largest first)."""

    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    mask = np.zeros(weights.size, dtype=bool)
    if total <= 0.0:
        return mask
    order = np.argsort(-weights, kind="stable")
    held = np.cumsum(weights[order])
    keep = int(np.searchsorted(held, (1.0 - float(tail)) * total, side="left")) + 1
    mask[order[: min(keep, weights.size)]] = True
    mask &= weights > 0.0
    return mask


def _scaled(xp, gram):
    """``(D^-1/2 G D^-1/2, D^-1/2)`` of a symmetric ``gram`` (rows of a zero diagonal scaled by zero)."""

    gram = 0.5 * (gram + gram.T)
    diagonal = xp.diag(gram).copy()
    scale = xp.where(diagonal > 0.0, 1.0 / xp.sqrt(xp.where(diagonal > 0.0, diagonal, 1.0)), 0.0)
    return gram * scale[:, None] * scale[None, :], scale


def pivoted_points(xp, gram, tolerance: float = PIVOT_TOLERANCE) -> np.ndarray:
    """The sorted points that a pivoted Cholesky factorization of ``gram`` scaled to a unit diagonal keeps.

    The largest residual diagonal is taken in turn until it falls below ``tolerance``: the rows of the pair matrix at
    the points that are not independent of the kept ones to that tolerance are dropped.  (The pivot is found on the
    host: a reduction of CuPy is a kernel a first run compiles.)
    """

    scaled, scale = _scaled(xp, gram)
    size = int(scaled.shape[0])
    residual = xp.where(scale > 0.0, 1.0, -1.0)
    factor = xp.zeros((size, size), dtype=xp.float64, order="F")
    chosen: list[int] = []
    for step in range(size):
        host = _host(residual)
        pivot = int(np.argmax(host))
        value = float(host[pivot])
        if value <= float(tolerance):
            break
        column = scaled[:, pivot] - factor[:, :step] @ factor[pivot, :step]
        column *= 1.0 / math.sqrt(value)
        factor[:, step] = column
        residual -= column * column
        residual[pivot] = -1.0
        chosen.append(pivot)
    return np.sort(np.asarray(chosen, dtype=np.int64))


def pseudo_inverse(xp, gram, cutoff: float = PSEUDO_INVERSE_CUTOFF):
    """``G^+`` of a symmetric positive semidefinite ``gram`` (eigenvalues below ``cutoff`` of the largest dropped)."""

    gram = 0.5 * (gram + gram.T)
    values, vectors = xp.linalg.eigh(gram)
    host = _host(values)
    largest = float(host[-1]) if host.size else 0.0
    if largest <= 0.0:
        return xp.zeros_like(gram), 0
    kept = np.flatnonzero(host > float(cutoff) * largest)
    index = xp.asarray(kept)
    vectors = vectors[:, index]
    scaled = vectors / values[index][None, :]
    return scaled @ vectors.T, int(kept.size)


def fit_inverse(xp, gram):
    """``G^-1`` of the kept points: Cholesky of ``G`` scaled to a unit diagonal, scaled back; the pseudo-inverse of
    the scaled ``G`` (:data:`PSEUDO_INVERSE_CUTOFF`) where the factorization fails.  Returns ``(G^-1, rank)``."""

    scaled, scale = _scaled(xp, gram)
    size = int(scaled.shape[0])
    inverse = None
    rank = size
    try:
        lower = xp.linalg.cholesky(scaled)
        pivots = _host(xp.diag(lower))
        # (a pivot of the unit-diagonal matrix far below the cutoff: nearly singular, the pseudo-inverse instead)
        if bool(np.all(np.isfinite(pivots))) and float(np.min(pivots * pivots)) > 1.0e-2 * PSEUDO_INVERSE_CUTOFF:
            if xp is np:
                from scipy.linalg import solve_triangular
            else:
                from cupyx.scipy.linalg import solve_triangular
            factor = solve_triangular(lower, xp.eye(size, dtype=xp.float64), lower=True)
            inverse = factor.T @ factor
    except Exception:  # a factor that is not positive definite (LinAlgError, or NaN on the device)
        inverse = None
    if inverse is None:
        inverse, rank = pseudo_inverse(xp, scaled)
    return inverse * scale[:, None] * scale[None, :], int(rank)


# ---------------------------------------------------------------------------
# The fit of one product character on one device (any array module).
# ---------------------------------------------------------------------------


@dataclass
class FitBlocks:
    """The orbitals of a channel in the rows of a layout on one device.

    ``blocks[a]`` every column of source ``a`` (the sectors, then the coset images of weighted sectors; rows x
    columns, C order), ``occupied[a]`` the positions of its occupied columns and ``weights[a]`` their pair weights
    ``f``; the first ``targets`` sources are the sectors (``W`` is formed for them only); ``at_points[a]`` the rows of
    the points of the fit at hand.  ``right[b]`` (``None``: every column) the columns of block ``b`` that its right
    factor ``Q`` takes (:func:`ace_positions`).
    """

    blocks: list
    occupied: list
    weights: list
    targets: int = 0
    at_points: list = field(default_factory=list)
    right: list | None = None

    def left(self, xp, index: int):
        """``(f q_i(r_mu))^T``: the occupied columns of block ``index`` at the points, weighted (columns x points)."""

        return (self.at_points[index][:, self.occupied[index]] * self.weights[index][None, :]).T

    def right_at_points(self, index: int):
        """The columns of the right factor of block ``index`` at the points."""

        values = self.at_points[index]
        return values if self.right is None or self.right[index] is None else values[:, self.right[index]]

    def right_rows(self, index: int, rows: slice):
        """The columns of the right factor of block ``index`` on the rows ``rows``."""

        values = self.blocks[index][rows]
        return values if self.right is None or self.right[index] is None else values[:, self.right[index]]


def fit_gram(xp, data: FitBlocks, pairs) -> Any:
    """``G = sum_(L, R) (sum_(a in L) P_a) o (sum_(b in R) Q_b)`` at the points."""

    gram = None
    for left, right in pairs:
        p = None
        for a in left:
            if not len(data.occupied[a]):
                continue
            term = data.at_points[a][:, data.occupied[a]] @ data.left(xp, a)
            p = term if p is None else p + term
        if p is None:
            continue
        q = None
        for b in right:
            values = data.right_at_points(b)
            term = values @ values.T
            q = term if q is None else q + term
        if q is None:
            continue
        part = p * q
        gram = part if gram is None else gram + part
    return gram


def _products(xp, data: FitBlocks, pairs, rows: slice):
    """``sum_(L, R) (sum_a P_a) o (sum_b Q_b)`` on the rows ``rows``."""

    total = None
    for left, right in pairs:
        p = _left_product(xp, data, left, rows)
        if p is None:
            continue
        q = None
        for b in right:
            term = data.right_rows(b, rows) @ data.right_at_points(b).T
            q = term if q is None else q + term
        if q is None:
            continue
        p *= q
        total = p if total is None else total + p
    return total


def _left_product(xp, data: FitBlocks, left, rows: slice, columns=None):
    """``sum_(a in left) P_a`` on the rows ``rows`` (``None`` without occupied columns)."""

    p = None
    for a in left:
        if not len(data.occupied[a]):
            continue
        factor = data.left(xp, a)
        if columns is not None:
            factor = factor[:, columns]
        term = data.blocks[a][rows][:, data.occupied[a]] @ factor
        p = term if p is None else p + term
    return p


def fit_slice(xp, data: FitBlocks, pairs, inverse, columns: slice, chunk: int, rows: int, out=None):
    """The interpolation vectors ``zeta[:, columns]`` (rows x slice, C order) of one fit; in ``out`` (a C-ordered
    ``rows x slice`` array, zeroed here) where given."""

    width = int(columns.stop - columns.start)
    if out is None:
        zeta = xp.zeros((int(rows), width), dtype=xp.float64)
    else:
        zeta = out
        zeta.fill(0.0)
    projector = xp.ascontiguousarray(inverse[:, columns])
    for start in range(0, int(rows), int(chunk)):
        part = slice(start, min(int(rows), start + int(chunk)))
        products = _products(xp, data, pairs, part)
        if products is None:
            continue
        zeta[part] = products @ projector
    return zeta


def accumulate_slice(xp, data: FitBlocks, pairs, potentials, columns: slice, chunk: int, rows: int, applied) -> None:
    """``W_b -= (V o sum_(a in L) P_a) q_b(r_mu)`` for the points ``columns`` of one fit (``applied[b]``, C order)."""

    for left, right in pairs:
        for start in range(0, int(rows), int(chunk)):
            part = slice(start, min(int(rows), start + int(chunk)))
            p = _left_product(xp, data, left, part, columns)
            if p is None:
                continue
            p *= potentials[part]
            for b in right:
                applied[b][part] -= p @ data.at_points[b][columns]


# ---------------------------------------------------------------------------
# Layouts: the classes of a cluster's or a cell's sector orbitals, or the full grid.
# ---------------------------------------------------------------------------


@dataclass
class Layout:
    """The rows the channel is interpolated in and the fits of its product characters.

    ``kind`` ``"parity"`` (the coset form of :class:`.exchange_device.ParityContext`, ``context``),
    ``"translations"`` (that of :class:`.exchange_translations.TranslationContext`) or ``"full"`` (the full grid);
    ``groups`` the sources of every block of the fit (the sectors, then the coset images of weighted sectors, of one
    character on the group of the layout each, the sectors' blocks first: ``targets`` of them); ``fits`` lists per
    product character its key (the classes, or ``None``) and its pairs ``(left blocks, right blocks)``;
    ``group_order`` is ``|H|`` (1 on the full grid); ``signature`` identifies the rows for the points kept by a loop.
    """

    kind: str
    rows: int
    context: Any
    fits: list
    group_order: int
    signature: tuple
    groups: tuple = ()
    targets: int = 0


def _grouped(sources, targets: int, character) -> list:
    """The sources (indices) by their character (``character(index)``, hashable): the targets' groups first."""

    groups: list = []
    for part in (range(targets), range(targets, len(sources))):
        found: dict = {}
        for index in part:
            found.setdefault(character(index), []).append(index)
        groups.extend(tuple(members) for _key, members in sorted(found.items(), key=lambda item: item[1][0]))
    return groups


def channel_layout(orbitals, solvers) -> Layout:
    """The :class:`Layout` of a channel (``orbitals``) with the pair solvers ``solvers``.

    The sources of one character on the group of the layout are one block of the fit (their pair densities with any
    other block lie in the same product character): a cell's sectors of one character on its half-cell translations,
    the sectors of a group larger than the reflections of the parity classes.
    """

    from .exchange_device import parity_context

    context = parity_context(orbitals, solvers)
    sources = orbitals.all_sources()
    targets = len(orbitals.sectors)
    translations = None
    if context is None and not orbitals.images:
        translations = _translation_context(orbitals, solvers)
    if context is not None or translations is not None:
        if context is not None:
            characters = [context.sectors[index].character for index in range(len(sources))]
            product = lambda a, b: tuple(context.target_classes(a, b))  # noqa: E731
        else:
            characters = list(translations.characters)
            product = lambda a, b: tuple(translations.pair_classes(characters[a], characters[b]))  # noqa: E731
        groups = _grouped(sources, targets, lambda index: tuple(sorted(characters[index].items())))
        target_groups = sum(1 for members in groups if members[0] < targets)
        fits: dict = {}
        for g1, left in enumerate(groups):
            for g2 in range(target_groups):
                fits.setdefault(product(left[0], groups[g2][0]), []).append(((g1,), (g2,)))
        ordered = [(key, fits[key]) for key in sorted(fits)]
        if context is not None:
            order = 8 // len(context.group.cosets)
            signature = ("parity", int(context.coset_rows), tuple(context.group.cosets), int(context.layout.size))
            return Layout("parity", int(context.coset_rows), context, ordered, order, signature, tuple(groups),
                          target_groups)
        signature = (
            "translations", int(translations.coset_rows), tuple(translations.group.cosets),
            int(translations.layout.size), int(translations.layout.halved),
        )
        return Layout("translations", int(translations.coset_rows), translations, ordered, int(translations.order),
                      signature, tuple(groups), target_groups)
    groups = [tuple(range(targets))] + ([tuple(range(targets, len(sources)))] if len(sources) > targets else [])
    signature = ("full", int(orbitals.full_size))
    left = tuple(range(len(groups)))
    return Layout("full", int(orbitals.full_size), None, [(None, [(left, (0,))])], 1, signature, tuple(groups), 1)


def _translation_context(orbitals, solvers):
    """The translation classes of a periodic cell's sector orbitals (:mod:`.exchange_translations`), or ``None``."""

    from .exchange_device import pooled_exchange_applies
    from .exchange_translations import translation_context

    if not pooled_exchange_applies(orbitals, solvers):
        return None
    return translation_context(orbitals, solvers)


def layout_coordinates(layout: Layout, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, coordinates)`` of the candidate rows of ``layout`` (Cartesian bohr) from the grid's coordinates.

    The coset forms offer the coset rows of the points without a stabilizer (for the parity classes all eight
    images active, none on a mirror plane), so that every image of a point is a point of its own; the full grid
    every row.
    """

    coordinates = np.asarray(coordinates, dtype=np.float64)
    if layout.kind == "full":
        if coordinates.shape[0] != layout.rows:
            raise ValueError("the grid of the interpolation points does not match the rows of the orbitals")
        return np.arange(layout.rows, dtype=np.int64), coordinates
    context = layout.context
    octant = context.layout
    images = np.asarray(octant.images)
    size = int(octant.size)
    if layout.kind == "translations":
        # (a half-cell translation moves every point: each point of S has |T| images of its own)
        generic = np.all(images[list(context.group.cosets)] >= 0, axis=0)
    else:
        generic = np.all(images >= 0, axis=0)
        for d in range(3):
            if octant.on_plane[d]:
                generic &= np.asarray(octant.octant_coordinates)[:, d] != 0
    rows, points = [], []
    selected = np.flatnonzero(generic)
    for position, coset in enumerate(context.group.cosets):
        rows.append(position * size + selected)
        points.append(coordinates[images[coset, selected]])
    return np.concatenate(rows).astype(np.int64), np.concatenate(points, axis=0)


# ---------------------------------------------------------------------------
# The build.
# ---------------------------------------------------------------------------


@dataclass
class ChannelPoints:
    """The interpolation of one channel for the builds of one Fock loop.

    ``rows`` are the points of the K-means (rows of the layout of ``signature``; ``None`` where the channel keeps the
    exact pairs, ``exact``) and ``subsets[f]`` the positions among them that fit ``f`` keeps (the pivoted Cholesky of
    the first build); ``requested`` the ``c w n_occ`` asked for, ``pairs`` the solves of the exact build,
    ``iterations`` and ``seconds`` those of the selection.
    """

    signature: tuple
    rows: np.ndarray | None
    rank: float
    requested: int
    pairs: int
    exact: bool
    group_order: int = 1
    subsets: dict | None = None
    iterations: int = 0
    seconds: float = 0.0

    @property
    def total(self) -> int:
        """The points of the full grid: ``|H|`` images of every kept point of every fit (of the domain otherwise)."""

        if self.rows is None:
            return 0
        if self.subsets is None:
            return int(self.rows.size) * self.group_order
        return int(sum(int(subset.size) for subset in self.subsets.values()))

    @property
    def vectors(self) -> int:
        """The interpolation vectors a build solves (each in the classes of its fit)."""

        if self.rows is None:
            return 0
        if self.subsets is None:
            return int(self.rows.size)
        return int(sum(int(subset.size) for subset in self.subsets.values()))


@dataclass
class IsdfStatistics:
    """What the last ISDF build of a channel took (seconds by stage)."""

    vectors: int = 0
    fits: int = 0
    confined: int = 0
    select_seconds: float = 0.0
    gather_seconds: float = 0.0
    fit_seconds: float = 0.0
    solve_seconds: float = 0.0
    update_seconds: float = 0.0
    fold_seconds: float = 0.0


def _exact_pairs(orbitals, solvers) -> int:
    """The pair solves of the exact build of every column of ``orbitals`` (:func:`.exchange_device.plan_exchange`)."""

    from .exchange_device import plan_exchange

    return int(plan_exchange(orbitals, int(solvers.batch_size), columns="all").pair_solves)


def _occupied_orbitals(orbitals) -> int:
    """The occupied orbitals of a channel: every partner of an occupied state of weighted sectors."""

    occupied = orbitals.occupied_states()
    counts = getattr(orbitals, "partner_counts", None)
    if counts is None:
        return int(occupied.size)
    return int(round(float(np.sum(np.asarray(counts)[occupied]))))


def _free_bytes(device: int) -> int:
    return int(_device_memory_of(device)[0])


def _device_memory_of(device: int) -> tuple[int, int]:
    from .exchange_device import _device_memory

    available, total = _device_memory(int(device))
    return int(available), int(total)


def _gather(cp, layout: Layout, orbitals, index: int):
    """Every column of source ``index`` (a sector, or the coset image of a weighted one) in the layout's rows on the
    current device (C order)."""

    from .exchange_device import _Block, parity_columns

    source = orbitals.source(index)
    positions = np.arange(int(source.local.size), dtype=np.int64)
    if not positions.size:
        return cp.zeros((layout.rows, 0), dtype=cp.float64)
    if layout.kind != "full":
        # (the coset maps of the parity classes and of the translation classes alike: context.sectors)
        values = parity_columns(cp, layout.context, orbitals, _Block(index, positions, True))
    else:
        values = source.full_columns(cp, positions)
    return cp.ascontiguousarray(values)


def _fold(cp, layout: Layout, orbitals, index: int, values):
    """``W`` of sector ``index`` from the layout's rows (sector rows x its columns, F order)."""

    from .exchange_device import _Block, parity_fold

    sector = orbitals.sectors[index]
    positions = np.arange(int(sector.local.size), dtype=np.int64)
    if layout.kind != "full":
        return parity_fold(cp, layout.context, _Block(index, positions, True), values)
    if sector.expansion is None:
        return cp.asfortranarray(values)
    return sector.expansion.fold(cp, values)


def _solve(cp, layout: Layout, solvers, device: int, key, values, inverse_volume: float):
    """Potentials of the interpolation vectors ``values`` (rows x n, any order) of a fit (rows x n, F order)."""

    if layout.kind == "full":
        densities = cp.asfortranarray(values) * inverse_volume
        return solvers.solve(cp, device, densities)
    context = layout.context
    size = int(context.layout.size)
    cosets = len(context.group.cosets)
    count = int(values.shape[1])
    density_table, table, extra = context.tables(cp, key, inverse_volume)
    blocks = cp.asfortranarray(values).reshape((size, cosets, count), order="F")
    # rho_t(r_k) = (1/m) sum_c chi_t(h_c) zeta(h_c r_k) / h^3 for the classes t of the fit's character
    components = cp.tensordot(density_table, blocks, axes=([1], [1]))
    if layout.kind == "translations":
        potentials = _translation_potentials(cp, context, solvers, key, components, extra)
    else:
        potentials = cp.stack(
            [solvers.solve_parity(cp, device, parity, components[position]) for position, parity in enumerate(key)]
        )
    del components
    # V(h_c r_k) = sum_t chi_t(h_c) v_t(r_k): (cosets, count, size) -> rows c * R + k
    combined = cp.tensordot(table, potentials, axes=([0], [0]))
    del potentials
    return cp.ascontiguousarray(combined.transpose(1, 0, 2)).reshape(count, cosets * size).T


def _translation_potentials(cp, context, solvers, key, components, twists):
    """Class potentials ``(classes, n, |E|)`` of real class densities ``components`` (``(classes, |E|, n)``) of a
    periodic cell's translation classes: two densities to one twisted complex box, solved in place by the class solve
    of the cuFFT solver (:meth:`.bloch_exchange_device.DevicePeriodicPairSolvers.solve_translation_classes`) and
    untwisted (the real and imaginary parts), as :func:`.exchange_translations.translation_densities` and its update
    do for pairs."""

    classes, size, count = (int(value) for value in components.shape)
    even = components[:, :, 0::2]
    odd = components[:, :, 1::2]
    halves = int(even.shape[2])
    if int(odd.shape[2]) < halves:
        odd = cp.concatenate((odd, cp.zeros((classes, size, 1), dtype=cp.float64)), axis=2)
    boxes = cp.ascontiguousarray((even + 1j * odd).transpose(0, 2, 1))
    del even, odd
    boxes *= twists[:, None, :]
    solvers.solve_translation_classes(cp, boxes, key, context.layout)
    boxes *= cp.conj(twists)[:, None, :]
    potentials = cp.empty((classes, count, size), dtype=cp.float64)
    potentials[:, 0::2, :] = boxes.real
    potentials[:, 1::2, :] = boxes.imag[:, : count // 2, :]
    return potentials


#: Directions of ``M`` whose eigenvalue is at least this share of the largest bound ``|W u|^2 / (u^T M u)``.
BOUND_SHARE = 1.0e-3
#: A direction whose ``|W u|^2 / (u^T M u)`` exceeds the bound by this factor (or whose eigenvalue is not above
#: :data:`EIGENVALUE_FLOOR` of the largest) keeps only its part in the span.
BOUND_FACTOR = 100.0
EIGENVALUE_FLOOR = 1.0e-10


def consistent_columns(cp, orbitals, applied, ace: dict | None = None) -> tuple[float, int]:
    """``W`` of every sector made consistent with an exchange operator for its ACE; ``(asymmetry, confined)``.

    ``ace`` (:func:`ace_positions`; ``None``: every column) limits each sector to the columns of its ACE: its ``W`` is
    cut to them once, here (nothing reads the others: the energy takes the occupied columns,
    :func:`~parsec_python.acceleration.Hamiltonian.exchange_device.compress_device_exchange` the cut block as it is).

    The antisymmetric part ``X`` of ``Psi^T W`` is removed (``W <- W - Psi X``), so that ``M = -Psi^T W`` is
    symmetric and the ACE gives ``E_x`` back at its own orbitals.  For the exact operator ``V_x <= 0``,
    ``|W u|^2 <= ||V_x|| u^T M u`` for every direction ``u`` of the columns (Cauchy-Schwarz), which bounds
    ``-W M^-1 W^T``; the interpolated ``W`` keeps that bound where ``M`` is well determined, but a direction whose
    eigenvalue of ``M`` the interpolation error has made small or negative breaks it (and the factorization of ``M``).
    The bound is taken from the directions with eigenvalues of at least :data:`BOUND_SHARE` of the largest; a direction
    ``u`` beyond :data:`BOUND_FACTOR` times it, or with an eigenvalue not above :data:`EIGENVALUE_FLOOR` of the
    largest, keeps only its part in the span, ``W u = -Psi u max(lambda, floor)``: its exchange within the columns,
    small by its eigenvalue, and none outside.  ``asymmetry`` is the largest ``max|M - M^T| / max|M|`` before.
    """

    asymmetry = 0.0
    confined = 0
    for index, sector in enumerate(orbitals.sectors):
        count = int(sector.local.size)
        if not count:
            continue
        with cp.cuda.Device(int(sector.device)):
            positions = np.arange(count, dtype=np.int64)
            subset = None if ace is None else ace.get(index)
            if subset is not None and subset.size < count:
                if not subset.size:
                    continue
                positions = np.asarray(subset, dtype=np.int64)
                # (the block of every column goes once its ACE columns are copied: one copy of them, no second)
                applied[index] = cp.asfortranarray(applied[index][:, cp.asarray(positions)])
            target = applied[index]
            overlap = sector.products(cp, positions, target)
            skew = 0.5 * (overlap - overlap.T)
            host_overlap = _host(overlap)
            scale = float(np.abs(host_overlap).max())
            if scale > 0.0:
                asymmetry = max(asymmetry, float(np.abs(host_overlap - host_overlap.T).max()) / scale)
            basis = sector.columns(cp, positions)
            target -= basis @ skew
            matrix = -0.5 * (overlap + overlap.T)
            del overlap, skew
            values, vectors = cp.linalg.eigh(matrix)
            host_values = _host(values)
            top = float(host_values[-1])
            if top > 0.0:
                along = target @ vectors
                lengths = _host(cp.ones(int(along.shape[0]), dtype=cp.float64) @ (along * along))
                del along
                well = host_values >= BOUND_SHARE * top
                bound = float(np.max(lengths[well] / host_values[well]))
                floor = EIGENVALUE_FLOOR * top
                bad = (host_values <= floor) | (lengths > BOUND_FACTOR * bound * np.maximum(host_values, floor))
                if np.any(bad):
                    chosen = vectors[:, cp.asarray(np.flatnonzero(bad))]
                    kept = cp.asarray(np.maximum(host_values[bad], floor))
                    target -= (target @ chosen) @ chosen.T
                    target -= basis @ ((chosen * kept[None, :]) @ chosen.T)
                    confined += int(np.count_nonzero(bad))
            del basis, values, vectors, matrix
            cp.cuda.get_current_stream().synchronize()
    return asymmetry, confined


class IsdfExchange:
    """The ISDF exchange of the channels of one Fock loop (:class:`ChannelPoints` per channel key).

    ``rank`` is ``c`` (points per electron), ``coordinates`` the Cartesian coordinates of the rows of the pair
    solver's grid (those of the orbitals' full grid).
    """

    def __init__(self, rank: float, coordinates: np.ndarray, memory: dict | None = None) -> None:
        self.rank = float(rank)
        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        # the final centroids of every channel's K-means, kept across the structures of a run (by its device exchange)
        self.memory: dict = {} if memory is None else memory
        self.channels: dict = {}
        self.statistics: dict = {}

    # ----- points ------------------------------------------------------------

    def points(self, key, orbitals, solvers, layout: Layout, data: FitBlocks | None, cp) -> ChannelPoints:
        """The :class:`ChannelPoints` of channel ``key`` (made at its first build, from ``data`` there)."""

        found = self.channels.get(key)
        if found is not None and found.signature == layout.signature:
            return found
        started = perf_counter()
        occupied = _occupied_orbitals(orbitals)
        pairs = _exact_pairs(orbitals, solvers)
        # (c points per electron of a closed shell: 2 c per occupied orbital, also in each spin channel, whose pairs
        # are as many as those of the unpolarized orbitals)
        requested = int(math.ceil(2.0 * self.rank * occupied))
        per_domain = int(math.ceil(requested / layout.group_order))
        if occupied == 0 or per_domain * layout.group_order >= pairs:
            made = ChannelPoints(layout.signature, None, self.rank, requested, pairs, True, layout.group_order)
            self.channels[key] = made
            return made
        rows, coordinates = layout_coordinates(layout, self.coordinates)
        weights = cp.asnumpy(self._weights(cp, data, cp.asarray(rows)))
        mask = candidate_mask(weights)
        rows, coordinates, weights = rows[mask], coordinates[mask], weights[mask]
        # The centroids of the structure before (a relaxation, dynamics: the same exchange of the run) start the
        # K-means of this one.
        remembered = (key, layout.signature, per_domain)
        final: list = []
        chosen, iterations = kmeans_points(
            cp, cp.asarray(coordinates), cp.asarray(weights), per_domain, initial=self.memory.get(remembered),
            centroids_out=final,
        )
        if final:
            self.memory[remembered] = final[0]
        made = ChannelPoints(
            layout.signature, np.sort(rows[chosen]), self.rank, requested, pairs, False, layout.group_order,
            None, iterations, perf_counter() - started,
        )
        self.channels[key] = made
        return made

    @staticmethod
    def _weights(cp, data: FitBlocks, rows):
        """``(sum_i f_i q_i^2)(sum_j q_j^2)`` on ``rows`` of the layout (``i`` over every occupied source, ``j`` over
        the sectors' columns)."""

        occupied = cp.zeros(int(rows.size), dtype=cp.float64)
        every = cp.zeros(int(rows.size), dtype=cp.float64)
        for index, (block, positions, weights) in enumerate(zip(data.blocks, data.occupied, data.weights)):
            if not int(block.shape[1]):
                continue
            values = block[rows]
            if index < data.targets:
                # (the columns of the right factor, PARSEC_FOCK_ISDF_ACE: by a mask, not a copy of them on every row)
                columns = None if data.right is None else data.right[index]
                if columns is None:
                    every += (values * values) @ cp.ones(int(values.shape[1]), dtype=cp.float64)
                else:
                    mask = cp.zeros(int(values.shape[1]), dtype=cp.float64)
                    mask[columns] = 1.0
                    every += (values * values) @ mask
            if len(positions):
                chosen = values[:, positions]
                occupied += (chosen * chosen) @ weights
        return occupied * every

    # ----- one channel --------------------------------------------------------

    def apply(self, key, orbitals, solvers, devices: Sequence[int], *, columns: str = "all", known=None):
        """``W = V_x Psi`` of a channel through the interpolation (every column; see the module text).

        ``known``: an application of this channel by this exchange (an ISDF build holds every column: it is returned
        completed) or of the exact pairs (a channel that keeps them).
        """

        from ..backends.cupy import require_cupy
        from .exchange_device import apply_device_exchange, sector_exchange_energies

        cp, _ = require_cupy()
        found = self.channels.get(key)
        if known is not None:
            if isinstance(known, IsdfApplication):
                return known.completed(orbitals)
            return apply_device_exchange(orbitals, solvers, devices, columns=columns, known=known)
        if found is not None and found.exact:
            return apply_device_exchange(orbitals, solvers, devices, columns=columns, known=None)
        started = perf_counter()
        layout = channel_layout(orbitals, solvers)
        devices = tuple(int(device) for device in devices) or (int(orbitals.sectors[0].device),)
        statistics = IsdfStatistics()
        # The bases were written on the eigensolvers' streams: every stream of every device involved is done first.
        for device in sorted({source.device for source in orbitals.all_sources()} | set(devices)):
            cp.cuda.Device(device).synchronize()
        home = devices[0]
        stage = perf_counter()
        # the columns of the ACE and of the right factor of the fit (PARSEC_FOCK_ISDF_ACE; None: every column)
        ace = ace_positions(orbitals)
        with cp.cuda.Device(home):
            data = self._data(cp, layout, orbitals, ace)
        statistics.gather_seconds += perf_counter() - stage
        stage = perf_counter()
        with cp.cuda.Device(home):
            points = self.points(key, orbitals, solvers, layout, data, cp)
            # (the blocks were formed on this thread's stream; the devices' work streams read them)
            cp.cuda.Device(home).synchronize()
        statistics.select_seconds = perf_counter() - stage
        if points.exact:
            del data
            return apply_device_exchange(orbitals, solvers, devices, columns=columns, known=None)
        record = getattr(solvers, "record_path", None)
        if callable(record):
            record("isdf")
        applied, timing = self._build(cp, layout, orbitals, solvers, devices, points, data, statistics)
        _asymmetry, statistics.confined = consistent_columns(cp, orbitals, applied, ace)
        energy = 0.0
        for value in sector_exchange_energies(orbitals, applied, positions=ace).values():
            energy += value
        energy *= 0.5 * orbitals.spin_weight
        statistics.vectors = points.vectors
        statistics.fits = len(layout.fits)
        self.statistics[key] = statistics
        return IsdfApplication(
            orbitals=orbitals,
            applied=applied,
            columns=tuple(range(int(orbitals.state_count))),
            occupied=tuple(int(state) for state in orbitals.occupied_states()),
            energy=float(energy),
            pair_solves=int(points.vectors),
            poisson_seconds=float(max(timing.values(), default=0.0)),
            seconds=float(perf_counter() - started),
            isdf=points,
            ace_positions=ace,
        )

    @staticmethod
    def _data(cp, layout: Layout, orbitals, ace: dict | None = None) -> FitBlocks:
        """The :class:`FitBlocks` of the channel on the current device, one block per group of the layout (the points
        not yet); ``ace`` (:func:`ace_positions`) the columns of the right factor of the sectors' blocks."""

        pair_weights = orbitals.pair_weights()
        partner = orbitals.partner_occupations()
        threshold = exchange_occupation_threshold()
        sectors = len(orbitals.sectors)
        blocks, occupied, weights, right = [], [], [], []
        for members in layout.groups:
            parts, positions, values, columns = [], [], [], []
            offset = 0
            for index in members:
                source = orbitals.source(index)
                parts.append(_gather(cp, layout, orbitals, index))
                kept = np.flatnonzero(partner[source.states] > threshold)
                positions.append(kept + offset)
                values.append(pair_weights[source.states[kept]])
                count = int(source.local.size)
                chosen = None if ace is None or index >= sectors else ace.get(int(index))
                columns.append((np.arange(count, dtype=np.int64) if chosen is None else chosen) + offset)
                offset += count
            blocks.append(parts[0] if len(parts) == 1 else cp.ascontiguousarray(cp.concatenate(parts, axis=1)))
            del parts
            occupied.append(cp.asarray(np.concatenate(positions).astype(np.int64)))
            weights.append(cp.asarray(np.concatenate(values), dtype=cp.float64))
            joined = np.concatenate(columns).astype(np.int64)
            right.append(None if joined.size == offset else cp.asarray(joined))
        return FitBlocks(
            blocks, occupied, weights, targets=int(layout.targets), right=None if ace is None else right
        )

    @staticmethod
    def _copy(cp, data: FitBlocks) -> FitBlocks:
        """``data`` on the current device: peer copies on the current stream, so that the work queued on that stream
        after them reads them complete (a device-to-device ``cudaMemcpy`` returns before it is done and runs on the
        legacy stream, which the non-blocking streams of the exchange do not wait for).  The arrays of ``data`` are
        complete when this is called."""

        stream = cp.cuda.get_current_stream()

        def moved(array):
            copy = cp.empty(array.shape, dtype=array.dtype)
            copy.data.copy_from_device_async(array.data, array.nbytes, stream)
            return copy

        return FitBlocks(
            [moved(block) for block in data.blocks],
            [moved(values) for values in data.occupied],
            [moved(values) for values in data.weights],
            targets=data.targets,
            right=None if data.right is None else [None if values is None else moved(values) for values in data.right],
        )

    def _build(self, cp, layout: Layout, orbitals, solvers, devices, points: ChannelPoints, data: FitBlocks,
               statistics: IsdfStatistics):
        """``W`` of every sector (folded, on the sector's devices) and the solve seconds per device."""

        inverse_volume = 1.0 / float(orbitals.volume_element)
        rows = int(layout.rows)
        fits = layout.fits
        # (only the devices whose free memory holds the copies of a build take part in it)
        devices = self._fitting_devices(cp, data, points, devices)
        # Work items: (fit, piece); a fit is cut into as many pieces as it takes to keep every device busy.  The points
        # a fit keeps are chosen at the first build where its first piece runs (the pivoted Cholesky of its G at the
        # points of the K-means; every device that takes a piece of it chooses the same).
        first_build = points.subsets is None
        subsets = {} if first_build else dict(points.subsets)
        pieces = max(1, int(math.ceil(len(devices) / len(fits))))
        width_of = (lambda index: int(points.rows.size)) if first_build else (lambda index: int(subsets[index].size))
        items = [(index, piece) for index in range(len(fits)) for piece in range(pieces)]
        assigned: dict = {device: [] for device in devices}
        for position, item in enumerate(sorted(items, key=lambda item: (-width_of(item[0]), item))):
            assigned[devices[position % len(devices)]].append(item)
        chosen_lock = Lock()
        timing = {device: 0.0 for device in devices}
        results: dict = {}
        stages = {device: IsdfStatistics() for device in devices}
        factors = sum(int(block.shape[1]) for block in data.blocks) + sum(int(values.size) for values in data.occupied)

        def run(device: int) -> None:
            work = assigned[device]
            if not work:
                return
            local = stages[device]
            with cp.cuda.Device(device), solvers.stream(device):
                stage = perf_counter()
                mine = data if device == devices[0] else self._copy(cp, data)
                applied = [cp.zeros(mine.blocks[index].shape, dtype=cp.float64) for index in range(mine.targets)]
                cp.cuda.get_current_stream().synchronize()
                local.gather_seconds += perf_counter() - stage
                current = None
                inverse = None
                # One block holds the slices of every fit of this device (views of it, C order), allocated once as
                # wide as the widest fit can be.  A slice per fit took a new block of CuPy's pool wherever a fit was
                # wider than the one before, the freed block being too small: at the first build, whose fits run in
                # their order (their widths are not known before the pivoted Cholesky), C185H124 at c = 8 held two
                # more blocks of 5.8 GiB (a device peak 20 % above that of the same run with every column).
                slices = None
                widest = max(int(math.ceil(width_of(index) / pieces)) for index, _piece in work)
                for index, piece in sorted(work):
                    key, pairs = fits[index]
                    stage = perf_counter()
                    if index != current:
                        current = index
                        with chosen_lock:
                            subset = subsets.get(index)
                        if subset is None:
                            every = cp.asarray(points.rows)
                            mine.at_points = [cp.ascontiguousarray(block[every]) for block in mine.blocks]
                            gram = fit_gram(cp, mine, pairs)
                            subset = np.zeros(0, dtype=np.int64) if gram is None else pivoted_points(cp, gram)
                            del gram
                            mine.at_points = []
                            with chosen_lock:
                                subset = subsets.setdefault(index, subset)
                            local.select_seconds += perf_counter() - stage
                        if not subset.size:
                            inverse = None
                            continue
                        at = cp.asarray(points.rows[subset])
                        mine.at_points = [cp.ascontiguousarray(block[at]) for block in mine.blocks]
                        gram = fit_gram(cp, mine, pairs)
                        inverse = None if gram is None else fit_inverse(cp, gram)[0]
                        del gram
                    if inverse is None:
                        continue
                    bounds = np.linspace(0, int(subset.size), pieces + 1).astype(int)
                    begin, end = int(bounds[piece]), int(bounds[piece + 1])
                    if end <= begin:
                        continue
                    width_of_fit = max(1, int(subset.size))
                    chunk = max(256, min(rows, int(CHUNK_BYTES // (24 * width_of_fit))))
                    cp.cuda.get_current_stream().synchronize()
                    local.fit_seconds += perf_counter() - stage
                    # Slices of the interpolation vectors that fit the device's free memory now, no larger than
                    # SLICE_BYTES where that leaves them eight times as wide as the factors.
                    # (the slice itself and a quarter of it for the work of its solves and products)
                    # (the block of the slices counts as free: the slice of the fit before held it)
                    held = 0 if slices is None else int(slices.nbytes)
                    share = int(SLICE_SHARE * (_free_bytes(device) + held) // (10 * max(1, rows)))
                    cap = max(2 * factors, int(SLICE_BYTES // (8 * max(1, rows))))
                    width = max(1, min(share, cap))
                    for start in range(begin, end, width):
                        part = slice(start, min(end, start + width))
                        stage = perf_counter()
                        count = int(rows) * int(part.stop - part.start)
                        if slices is None or int(slices.size) < count:
                            slices = None
                            slices = cp.empty(int(rows) * max(int(part.stop - part.start), min(widest, width)),
                                              dtype=cp.float64)
                        view = slices[:count].reshape(int(rows), int(part.stop - part.start))
                        zeta = fit_slice(cp, mine, pairs, inverse, part, chunk, rows, out=view)
                        del view
                        cp.cuda.get_current_stream().synchronize()
                        local.fit_seconds += perf_counter() - stage
                        stage = perf_counter()
                        step = self._solve_step(solvers, layout)
                        begin_event, finish_event = cp.cuda.Event(), cp.cuda.Event()
                        begin_event.record()
                        for first in range(0, int(zeta.shape[1]), step):
                            last = min(int(zeta.shape[1]), first + step)
                            zeta[:, first:last] = _solve(
                                cp, layout, solvers, device, key, zeta[:, first:last], inverse_volume
                            )
                        finish_event.record()
                        finish_event.synchronize()
                        timing[device] += cp.cuda.get_elapsed_time(begin_event, finish_event) * 1.0e-3
                        local.solve_seconds += perf_counter() - stage
                        stage = perf_counter()
                        accumulate_slice(cp, mine, pairs, zeta, part, chunk, rows, applied)
                        del zeta
                        cp.cuda.get_current_stream().synchronize()
                        local.update_seconds += perf_counter() - stage
                inverse = None
                slices = None
                mine.at_points = []
                cp.cuda.get_current_stream().synchronize()
                results[device] = applied

        try:
            persistent = getattr(solvers, "run_on_devices", None)
            if len(devices) == 1:
                run(devices[0])
            elif callable(persistent):
                persistent(run, devices)
            else:
                with ThreadPoolExecutor(max_workers=len(devices), thread_name_prefix="parsec-isdf") as pool:
                    for future in [pool.submit(run, device) for device in devices]:
                        future.result()
        finally:
            solvers.release_blocks()
        if first_build:
            points.subsets = {index: subsets[index] for index in range(len(fits))}
            points.seconds += max((local.select_seconds for local in stages.values()), default=0.0)
        for local in stages.values():
            statistics.gather_seconds += local.gather_seconds
            statistics.fit_seconds = max(statistics.fit_seconds, local.fit_seconds)
            statistics.solve_seconds = max(statistics.solve_seconds, local.solve_seconds)
            statistics.update_seconds = max(statistics.update_seconds, local.update_seconds)
        # The parts of every device added on the device of the block's first sector and folded into the rows of each
        # of its sectors, moved to that sector's device.
        stage = perf_counter()
        applied: list = [None] * len(orbitals.sectors)
        for group in range(int(layout.targets)):
            members = layout.groups[group]
            home = int(orbitals.sectors[members[0]].device)
            with cp.cuda.Device(home):
                total = None
                for device in devices:
                    part = results.get(device)
                    if part is None:
                        continue
                    block = part[group]
                    if int(block.device.id) != home:
                        # (complete: every device's work stream was synchronized; the copy and the sum on one stream)
                        moved = cp.empty(block.shape, dtype=cp.float64)
                        moved.data.copy_from_device_async(block.data, block.nbytes, cp.cuda.get_current_stream())
                        block = moved
                    total = block if total is None else total + block
                offset = 0
                for index in members:
                    sector = orbitals.sectors[index]
                    count = int(sector.local.size)
                    if total is None:
                        values = cp.zeros((rows, count), dtype=cp.float64)
                    else:
                        values = total[:, offset : offset + count]
                    folded = _fold(cp, layout, orbitals, index, values)
                    cp.cuda.get_current_stream().synchronize()
                    if int(sector.device) != home:
                        with cp.cuda.Device(int(sector.device)):
                            moved = cp.empty(folded.shape, dtype=cp.float64, order="F")
                            moved.data.copy_from_device_async(folded.data, folded.nbytes, cp.cuda.get_current_stream())
                            cp.cuda.get_current_stream().synchronize()
                        folded = moved
                    applied[index] = folded
                    offset += count
                del total
                cp.cuda.get_current_stream().synchronize()
        results.clear()
        statistics.fold_seconds = perf_counter() - stage
        return applied, timing

    @staticmethod
    def _fitting_devices(cp, data: FitBlocks, points: ChannelPoints, devices) -> tuple:
        """The devices of a build whose free memory holds a copy of the blocks, the accumulators of ``W``, the work
        of a fit and the narrowest slice (the device of the blocks: all but the copy); a ``MemoryError`` where that
        one cannot."""

        rows = int(data.blocks[0].shape[0]) if data.blocks else 0
        copy = sum(int(block.nbytes) for block in data.blocks)
        accumulators = sum(int(data.blocks[index].nbytes) for index in range(data.targets))
        widest = int(points.rows.size) if points.rows is not None else 0
        work = 3 * 8 * widest * widest + 2 * CHUNK_BYTES + 8 * rows * min(widest, 64)
        kept = []
        for position, device in enumerate(devices):
            need = accumulators + work + (0 if position == 0 else copy)
            available, total = _device_memory_of(device)
            if need + MEMORY_MARGIN * total <= available:
                kept.append(int(device))
            elif position == 0:
                raise MemoryError(
                    f"{ISDF_SETTING}: a build of the interpolated exchange needs {need / 2**30:.1f} GiB more on device "
                    f"{int(device)}, which has {available / 2**30:.1f} GiB free; give fewer points per electron or set "
                    f"{ISDF_SETTING}=off"
                )
        return tuple(kept)

    @staticmethod
    def _solve_step(solvers, layout: Layout) -> int:
        """Interpolation vectors per call of the pair solver."""

        if layout.kind != "full":
            return max(1, int(layout.context.densities_per_solve))
        return max(1, int(getattr(solvers, "chunk_pairs", solvers.batch_size)))

    def describe(self) -> str:
        """The text of the builds (points, rank) for the records of the Fock loop."""

        made = [points for points in self.channels.values() if not points.exact]
        if not made:
            return f"ISDF requested ({ISDF_SETTING}, c = {self.rank:g}): the exact pairs, no fewer solves"
        def kept(points) -> str:
            sizes = [int(points.subsets[index].size) for index in sorted(points.subsets or {})]
            return f"{points.total} of {points.requested}" + (f" ({'+'.join(str(size) for size in sizes)})" if len(sizes) > 1 else "")

        totals = ", ".join(kept(points) for points in made)
        seconds = sum(points.seconds for points in made)
        confined = sum(statistics.confined for statistics in self.statistics.values())
        text = (
            f"the pair densities interpolated at {totals} K-means points (ISDF, c = {self.rank:g} per electron, "
            f"{ISDF_SETTING}; points chosen in {seconds:.2f} s"
        )
        if confined:
            text += f"; {confined} directions of M kept in the span in the last builds"
        return text + ")"


from .exchange_device import DeviceExchangeApplication  # noqa: E402  (the dataclass the application extends)


@dataclass
class IsdfApplication(DeviceExchangeApplication):
    """An application of the ISDF exchange: ``W`` of every column (``isdf``: the points of the channel;
    ``ace_positions`` the columns its ACE takes per sector, :func:`ace_positions`, ``None`` for every column; the ``W``
    of a sector with fewer is cut to those, in their order)."""

    isdf: Any = None
    ace_positions: Any = None

    def completed(self, orbitals) -> "IsdfApplication":
        """The application of every column (consumed: its ``W`` goes to the result)."""

        if orbitals is not self.orbitals:
            raise ValueError("the known application belongs to other orbitals")
        result = IsdfApplication(
            orbitals=self.orbitals,
            applied=self.applied,
            columns=self.columns,
            occupied=self.occupied,
            energy=self.energy,
            pair_solves=self.pair_solves,
            poisson_seconds=self.poisson_seconds,
            seconds=self.seconds,
            isdf=self.isdf,
            ace_positions=self.ace_positions,
        )
        self.applied = [None] * len(self.applied)
        return result


__all__ = [
    "DEFAULT_RANK",
    "ISDF_SETTING",
    "IsdfApplication",
    "IsdfExchange",
    "candidate_mask",
    "channel_layout",
    "fit_inverse",
    "fock_isdf_setting",
    "kmeans_points",
    "pivoted_points",
    "pseudo_inverse",
    "consistent_columns",
]
