"""Generalized regular k-point grids: the grid with the fewest irreducible points at a given periodic distance.

A regular k-point grid is the reciprocal lattice ``K`` of a real-space superlattice ``L`` of the crystal lattice,
possibly shifted, reduced modulo the reciprocal lattice of the crystal: its ``n = [Z^3 : L]`` points are the
Bloch vectors of the Born-von Karman cell ``L`` (Moreno and Soler, Phys. Rev. B 45, 13891 (1992); Froyen, Phys.
Rev. B 39, 3168 (1989)).  The Monkhorst-Pack grid ``n1 x n2 x n3`` is the case ``L = diag(n1, n2, n3) Z^3``; any
other integer matrix gives a generalized grid, which in a suitable basis of the reciprocal lattice (the Smith normal
form of the matrix) is again a Monkhorst-Pack grid.  The accuracy of a Brillouin-zone sum over the grid is set by
the shortest nonzero vector of ``L``, the minimum periodic distance ``r_min``: the error of the sum of a smooth
periodic function is that of the Fourier components on the vectors of ``L``.  Among the grids whose superlattice
keeps the point group of the crystal, the one with the fewest irreducible points at a required ``r_min`` is about
half the cost of the Monkhorst-Pack grid of the same distance (Wisesa, McGill, Mueller, Phys. Rev. B 93, 155109
(2016); Morgan et al., Comput. Mater. Sci. 173, 109340 (2020); Wang et al., Comput. Mater. Sci. 187, 110100
(2021)).

This module searches that grid as Wang et al. describe the selection (implemented here from the equations):

* every superlattice ``L = H Z^3`` in Hermite normal form (lattice coordinates, columns ``h1 = (a, b, d)``,
  ``h2 = (0, c, e)``, ``h3 = (0, 0, f)``, ``0 <= b < c``, ``0 <= d, e < f``) of index ``n = a c f``, from the
  lower bound ``n >= r_min^3 / (sqrt(2) V)`` of the densest packing (the fcc lattice of nearest-neighbour distance
  ``r_min``) upwards;
* kept where every operation ``M`` of the group maps it onto itself (``M h_j`` in ``L``) and no lattice vector
  shorter than ``r_min`` lies in it (the 1-D sublattice ``f Z e3`` and the 2-D sublattice of ``h2, h3`` first,
  which prunes the enumeration; a short vector ``x = k h1 + ...`` then excludes the few ``(b, d)`` of the linear
  congruences ``k b = x2 (mod c)``, ``k d = x3 - beta e (mod f)`` instead of a test against every lattice, which
  keeps groups of one or two operations, whose every lattice reaches it, fast);
* the shifts ``k0 = H^-T t / 2``, ``t`` in ``{0, 1}^3``, half a vector of the k lattice: the only offsets a centred
  point group can keep for every superlattice; one is kept where every operation maps the shifted grid onto itself
  (``G k0 - k0`` in ``K``);
* the irreducible points under the group (and time reversal, ``k ~ -k``) counted exactly, every point labelled by
  the integers ``2 n f`` modulo ``2 n``;
* the grid with the fewest irreducible points wins; ties go to the longer effective distance (the shortest
  superlattice vector whose orbit under the crystal's point group keeps a nonzero sum of the shift's phases,
  :func:`effective_distance`; Moreno and Soler's cut-off, which a shifted grid can push beyond ``r_min``), then to
  the larger ``r_min``, then to more points (Wang et al.'s order after the first key).  The search ends at
  ``n = |G'| N_best`` (``G'`` the group with time reversal): no grid of more points has fewer irreducible ones.
  The routes that run the whole grid minimize its points or its time-reversal pairs instead (``objective``).

Slabs (``periodic = 2``) and wires (``periodic = 1``) take the superlattices of their periodic directions alone,
the confined ones keeping one cell.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

#: A lattice vector shorter than ``r_min`` by more than this (relative) breaks the distance requirement: the written
#: distance of a Monkhorst-Pack grid (``n |a|``) is then reached by that grid.
DISTANCE_TOLERANCE = 1.0e-8

#: The largest number of points the search considers (a larger request is refused with the size it needs).
MAXIMUM_POINTS = 20000

#: The values of the ``include_gamma`` choice: grids through the Gamma point only, shifted grids only, or both.
INCLUDE_GAMMA_VALUES = ("auto", "true", "false")

#: Elements of the largest temporary of the short-vector test (candidates x vectors of one chunk).
CHUNK_ELEMENTS = 1 << 21

#: What a search minimizes: the irreducible points (a wedge), every point of the grid, or its time-reversal pairs
#: (the routes that run the whole grid).
OBJECTIVES = ("irreducible", "points", "pairs")


@dataclass(frozen=True)
class GeneralizedGrid:
    """A generalized regular k-point grid and its irreducible points under a group.

    ``superlattice`` is the Hermite normal form ``H`` (columns: the superlattice vectors in lattice coordinates),
    ``shift`` the ``t`` of the offset ``H^-T t / 2``, ``points`` ``n = det H``, ``min_distance`` the shortest
    nonzero vector of the superlattice (bohr).  ``fractional`` are all ``n`` points in reciprocal-lattice
    coordinates in ``[0, 1)``; ``representatives`` the indices (into ``fractional``) of the first point of each
    orbit and ``counts`` the points of each orbit; ``orbit`` gives every point the index of its representative's
    orbit.  ``operations`` is the order of the group (time reversal not counted) and ``time_reversal`` whether
    ``k`` and ``-k`` were identified.
    """

    superlattice: np.ndarray
    shift: tuple[int, int, int]
    points: int
    min_distance: float
    fractional: np.ndarray
    representatives: np.ndarray
    counts: np.ndarray
    orbit: np.ndarray
    operations: int
    time_reversal: bool
    periodic: int = 3
    effective_distance: float = 0.0
    candidates: int = field(default=0, compare=False)

    @property
    def irreducible(self) -> int:
        return int(self.representatives.shape[0])

    @property
    def irreducible_fractional(self) -> np.ndarray:
        return self.fractional[self.representatives]

    @property
    def weights(self) -> np.ndarray:
        return self.counts.astype(np.float64) / float(self.points)

    @property
    def generating_vectors(self) -> np.ndarray:
        """Rows: the vectors that generate the k lattice ``H^-T Z^3`` (the columns of ``H^-T``, reciprocal-lattice
        coordinates)."""

        return np.linalg.inv(self.superlattice.astype(np.float64))

    def describe(self, lattice_vectors) -> str:
        """One line for parsec.out: the size, the distance, the shift, the superlattice."""

        rows = "; ".join(
            " ".join(str(int(value)) for value in row) for row in np.asarray(self.superlattice).T
        )
        shifted = "Gamma-centred" if not any(self.shift) else "shifted by half the generating vector(s) " + "".join(
            str(int(value)) for value in self.shift
        )
        return (
            f"{self.points} points ({self.irreducible} irreducible under {self.operations} operations"
            + (" and time reversal" if self.time_reversal else "")
            + f"), minimum periodic distance {self.min_distance:.4f} bohr (effective {self.effective_distance:.4f}), "
            f"{shifted}; superlattice vectors "
            f"(lattice coordinates) {rows}"
        )


def _integer_matrices(rotations) -> list[np.ndarray]:
    """The distinct integer matrices of ``rotations`` (the identity added where missing)."""

    found: list[np.ndarray] = [np.eye(3, dtype=np.int64)]
    for matrix in np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3):
        whole = np.rint(matrix).astype(np.int64)
        if np.max(np.abs(matrix - whole)) > 1.0e-8:
            raise ValueError("the rotations of the group must be integer matrices in lattice coordinates")
        if not any(np.array_equal(whole, known) for known in found):
            found.append(whole)
    return found


def _key(matrix: np.ndarray) -> tuple:
    return tuple(int(v) for v in np.asarray(matrix).reshape(-1))


def _closure(matrices: list[np.ndarray]) -> list[np.ndarray]:
    group = {_key(m): np.asarray(m, dtype=np.int64) for m in matrices}
    frontier = list(group.values())
    while frontier:
        found = []
        for left in frontier:
            for right in list(group.values()):
                for product in (left @ right, right @ left):
                    key = _key(product)
                    if key not in group:
                        group[key] = product
                        found.append(product)
                        if len(group) > 48:
                            raise ValueError("the rotations do not form a crystallographic point group")
        frontier = found
    return list(group.values())


def _generators(group: list[np.ndarray]) -> list[np.ndarray]:
    """A small set of the matrices that generates ``group``."""

    chosen: list[np.ndarray] = []
    span = [np.eye(3, dtype=np.int64)]
    for matrix in sorted(group, key=lambda m: -_order(m)):
        if any(np.array_equal(matrix, known) for known in span):
            continue
        chosen.append(matrix)
        span = _closure(span + [matrix])
        if len(span) == len(group):
            break
    return chosen


def _order(matrix: np.ndarray) -> int:
    power = matrix.copy()
    for order in range(1, 13):
        if np.array_equal(power, np.eye(3, dtype=np.int64)):
            return order
        power = power @ matrix
    return 12


def point_group(rotations, periodic: int = 3) -> list[np.ndarray]:
    """The point group of ``rotations`` (integer ``M`` of ``T(f) = M (f - t)``), closed, the identity first.

    For a slab or wire (``periodic`` 2 or 1) only the operations that keep the confined directions apart from the
    periodic ones are kept (they act on the periodic coordinates alone).
    """

    matrices = _integer_matrices(rotations)
    if periodic < 3:
        kept = []
        for matrix in matrices:
            if np.any(matrix[periodic:, :periodic]) or np.any(matrix[:periodic, periodic:]):
                continue
            kept.append(matrix)
        matrices = kept
    group = _closure(matrices)
    group.sort(key=lambda m: (not np.array_equal(m, np.eye(3, dtype=np.int64)),))
    return group


def _member(x1, x2, x3, a, b, c, d, e, f):
    """Whether the integer vectors ``(x1, x2, x3)`` lie in ``H Z^3`` (broadcast arrays)."""

    alpha = x1 // a
    rest = x2 - alpha * b
    beta = rest // c
    return (x1 % a == 0) & (rest % c == 0) & ((x3 - alpha * d - beta * e) % f == 0)


def short_lattice_vectors(lattice_vectors, radius: float, periodic: int = 3) -> np.ndarray:
    """The integer vectors ``x`` (one of each pair ``+-x``) with ``0 < |A^T x| < radius`` (periodic directions only)."""

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    sub = lattice[:periodic]
    # |x_i| <= radius |b_i| / 2 pi with b the dual vectors of the periodic rows
    dual = np.linalg.pinv(sub).T
    reach = [int(math.floor(radius * float(np.linalg.norm(dual[i])) + 1.0e-9)) for i in range(periodic)]
    axes = [np.arange(-r, r + 1, dtype=np.int64) for r in reach]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, periodic)
    full = np.zeros((mesh.shape[0], 3), dtype=np.int64)
    full[:, :periodic] = mesh
    lengths = np.linalg.norm(full.astype(np.float64) @ lattice, axis=1)
    limit = radius * (1.0 - DISTANCE_TOLERANCE)
    keep = (lengths > 0.0) & (lengths < limit)
    # one of each pair: the first nonzero component positive
    first = np.zeros(full.shape[0], dtype=np.int64)
    for column in range(2, -1, -1):
        first = np.where(full[:, column] != 0, full[:, column], first)
    keep &= first > 0
    kept = full[keep]
    # shortest first: the membership test of a superlattice stops at its first hit (symmetric_superlattices)
    return kept[np.argsort(lengths[keep], kind="stable")]


def shortest_vector_length(basis_columns: np.ndarray) -> float:
    """The length of the shortest nonzero vector of the lattice spanned by the columns (Cartesian), exactly.

    LLL reduction (``delta = 0.99``) of the columns, then every combination ``x`` with ``|x_i| <= |b1| |d_i|``
    (``d_i`` the dual vectors), which bounds the coefficients of any vector not longer than the first.
    """

    basis = [np.asarray(basis_columns[:, j], dtype=np.float64) for j in range(basis_columns.shape[1])]
    basis = _lll(basis)
    matrix = np.column_stack(basis)
    best = min(float(np.dot(v, v)) for v in basis)
    dual = np.linalg.pinv(matrix)
    reach = [int(math.floor(math.sqrt(best) * float(np.linalg.norm(dual[i])) + 1.0e-9)) for i in range(len(basis))]
    if np.prod([2 * r + 1 for r in reach]) > 2_000_000:
        raise ValueError("lattice too badly reduced for the shortest-vector search")
    for combination in itertools.product(*(range(-r, r + 1) for r in reach)):
        if not any(combination):
            continue
        vector = matrix @ np.asarray(combination, dtype=np.float64)
        length = float(np.dot(vector, vector))
        if length < best:
            best = length
    return math.sqrt(best)


def lll_reduced(rows) -> np.ndarray:
    """The LLL-reduced basis (``delta = 0.99``, rows) of the lattice spanned by the rows of ``rows`` (Cartesian):
    integer combinations of the rows (a unimodular change of basis), the same lattice with short, nearly orthogonal
    vectors."""

    vectors = [np.asarray(row, dtype=np.float64) for row in np.atleast_2d(np.asarray(rows, dtype=np.float64))]
    return np.asarray(_lll(vectors), dtype=np.float64)


def _lll(basis: list[np.ndarray], delta: float = 0.99) -> list[np.ndarray]:
    basis = [v.copy() for v in basis]
    count = len(basis)

    def gram_schmidt():
        ortho, mu = [], np.zeros((count, count))
        for i in range(count):
            vector = basis[i].copy()
            for j in range(i):
                mu[i, j] = float(np.dot(basis[i], ortho[j]) / np.dot(ortho[j], ortho[j]))
                vector = vector - mu[i, j] * ortho[j]
            ortho.append(vector)
        return ortho, mu

    k = 1
    ortho, mu = gram_schmidt()
    guard = 0
    while k < count:
        guard += 1
        if guard > 10000:
            break
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q:
                basis[k] = basis[k] - q * basis[j]
                ortho, mu = gram_schmidt()
        if np.dot(ortho[k], ortho[k]) >= (delta - mu[k, k - 1] ** 2) * np.dot(ortho[k - 1], ortho[k - 1]):
            k += 1
        else:
            basis[k], basis[k - 1] = basis[k - 1], basis[k]
            ortho, mu = gram_schmidt()
            k = max(k - 1, 1)
    return basis


def _divisors(n: int) -> list[int]:
    small = [d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def _plane_candidates(c: int, f: int, in_plane23: np.ndarray, every: np.ndarray):
    """The values of ``e`` of the 2-D sublattice ``span(h2, h3)``, ``h2 = (0, c, e)``, ``h3 = (0, 0, f)``, that a
    symmetric superlattice can have, and for each the number every first diagonal ``a`` must divide.

    ``L`` meets the plane ``x1 = 0`` in exactly that sublattice, so: no short vector lies in it, and every image
    ``M h2``, ``M h3`` (``M`` in the group) with first coordinate 0 lies in it again; the other images have first
    coordinates that ``a`` divides (their greatest common divisor is returned, 0 where none is nonzero).
    """

    e_values = np.arange(f, dtype=np.int64)
    m = np.asarray(every, dtype=np.int64).reshape(-1, 3, 3)
    ok = np.ones(f, dtype=bool)
    # the images of h3 = (0, 0, f): those in the plane lie in the sublattice, the others give a divisor of a
    first3 = f * m[:, 0, 2]
    plane3 = first3 == 0
    if np.any(plane3):
        x2 = f * m[plane3, 1, 2]
        x3 = f * m[plane3, 2, 2]
        if np.any(x2 % c):
            return e_values[:0], e_values[:0]
        ok &= np.all((x3[:, None] - (x2 // c)[:, None] * e_values[None, :]) % f == 0, axis=0)
    divisor3 = int(np.gcd.reduce(np.abs(first3[~plane3]))) if np.any(~plane3) else 0
    # the images of h2 = (0, c, e), every operation at once (operations x values of e)
    first2 = c * m[:, 0, 1][:, None] + e_values[None, :] * m[:, 0, 2][:, None]
    x2 = c * m[:, 1, 1][:, None] + e_values[None, :] * m[:, 1, 2][:, None]
    x3 = c * m[:, 2, 1][:, None] + e_values[None, :] * m[:, 2, 2][:, None]
    inside = first2 == 0
    good = (x2 % c == 0) & ((x3 - (x2 // c) * e_values[None, :]) % f == 0)
    ok &= np.all(~inside | good, axis=0)
    divisible = np.gcd.reduce(np.where(inside, 0, np.abs(first2)), axis=0)
    divisible = np.gcd(divisible, divisor3)
    e_values, divisible = e_values[ok], divisible[ok]
    if in_plane23.shape[0] and e_values.shape[0]:
        # no short vector: x2 = c beta, x3 = e beta + f gamma
        y2 = in_plane23[None, :, 1]
        y3 = in_plane23[None, :, 2]
        hit = (y2 % c == 0) & ((y3 - (y2 // c) * e_values[:, None]) % f == 0)
        free = ~np.any(hit, axis=1)
        e_values, divisible = e_values[free], divisible[free]
    return e_values, divisible


def symmetric_superlattices(lattice_vectors, group: list[np.ndarray], n: int, min_distance: float, *,
                            periodic: int = 3, short=None, generators=None, cache: dict | None = None):
    """Yield the Hermite normal forms ``H`` (3x3 integer, lower triangular) of index ``n`` that ``group`` maps
    onto themselves and that hold no lattice vector shorter than ``min_distance``.

    Pruned before the symmetry test: the 1-D sublattice ``f Z e3`` needs ``f |a3| >= r_min``, the 2-D sublattice
    of ``h2, h3`` an area ``c f |a2 x a3| >= (sqrt(3)/2) r_min^2`` and no short vector (its values of ``e`` are kept
    in ``cache`` by ``(c, f)`` across calls).  A slab (``periodic`` 2) has ``f = 1`` and needs ``c |a2| >= r_min``,
    a wire ``c = f = 1``.
    """

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    if short is None:
        short = short_lattice_vectors(lattice, min_distance, periodic)
    if generators is None:
        generators = _generators(group)
    if cache is None:
        cache = {}
    gens = np.asarray(generators, dtype=np.int64).reshape(-1, 3, 3)
    every = np.asarray(group, dtype=np.int64).reshape(-1, 3, 3)
    m13 = [int(v) for v in gens[:, 0, 2]]
    sx1 = short[:, 0]
    in_plane23 = short[sx1 == 0]
    limit = min_distance * (1.0 - DISTANCE_TOLERANCE)
    length3 = float(np.linalg.norm(lattice[2]))
    length2 = float(np.linalg.norm(lattice[1]))
    area23 = float(np.linalg.norm(np.cross(lattice[1], lattice[2])))
    for a in _divisors(n):
        rest = n // a
        if periodic == 3 and rest * area23 < (math.sqrt(3.0) / 2.0) * limit * limit:
            continue
        if periodic == 2 and rest * length2 < limit:
            continue
        if periodic == 1 and rest != 1:
            continue
        for c in _divisors(rest):
            f = rest // c
            if periodic == 2 and f != 1:
                continue
            if periodic == 3 and f * length3 < limit:
                continue
            # the generators' images of h3 = (0, 0, f): x1 = f M13 must be a multiple of a
            if any((f * value) % a for value in m13):
                continue
            entry = cache.get((c, f))
            if entry is None:
                entry = _plane_candidates(c, f, in_plane23, every)
                cache[(c, f)] = entry
            e_values, divisible = entry
            if e_values.shape[0] == 0:
                continue
            # a divides the first coordinate of every image of h2 and h3
            keep = divisible % a == 0
            if not np.any(keep):
                continue
            candidates = short[(sx1 != 0) & (sx1 % a == 0)]
            chosen = e_values[keep]
            # the values of e in chunks: the (e, b, d) arrays of a chunk stay near CHUNK_ELEMENTS
            width = max(1, CHUNK_ELEMENTS // max(c * f, 4 * candidates.shape[0], 1))
            for first in range(0, chosen.shape[0], width):
                chunk = chosen[first:first + width]
                yield from _superlattices_of_chunk(a, c, f, chunk, gens, candidates)


def _forbidden_triples(a: int, c: int, f: int, chunk: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """``(len(chunk), c, f)``: where the lattice of ``(a, b, c, d, e, f)`` holds one of ``vectors`` (``x1 = k a``,
    ``k != 0``).

    ``x = k h1 + beta h2 + gamma h3`` lies in it when ``k b = x2 (mod c)`` and ``k d = x3 - beta e (mod f)``,
    ``beta = (x2 - k b) / c``: linear congruences, solved for ``b`` and ``d`` (``gcd(k, c)`` and ``gcd(k, f)``
    solutions where solvable), so a vector marks its few triples instead of being tested against every one.
    """

    forbidden = np.zeros((chunk.shape[0], c, f), dtype=bool)
    if vectors.shape[0] == 0 or chunk.shape[0] == 0:
        return forbidden
    ks = vectors[:, 0] // a
    positions = np.arange(chunk.shape[0], dtype=np.int64)
    for k in np.unique(ks):
        k = int(k)
        v = vectors[ks == k]
        gc = math.gcd(abs(k), c)
        mc = c // gc
        v = v[v[:, 1] % gc == 0]
        if v.shape[0] == 0:
            continue
        inverse_c = pow((k // gc) % mc, -1, mc) if mc > 1 else 0
        b0 = ((v[:, 1] // gc) * inverse_c) % mc
        b = b0[:, None] + mc * np.arange(gc, dtype=np.int64)[None, :]  # (vectors, gc)
        beta = (v[:, 1][:, None] - k * b) // c
        rhs = v[:, 2][:, None, None] - beta[:, :, None] * chunk[None, None, :]  # (vectors, gc, chunk)
        gf = math.gcd(abs(k), f)
        mf = f // gf
        solvable = rhs % gf == 0
        inverse_f = pow((k // gf) % mf, -1, mf) if mf > 1 else 0
        d0 = ((rhs // gf) * inverse_f) % mf
        where_e = np.broadcast_to(positions[None, None, :], rhs.shape)[solvable]
        where_b = np.broadcast_to(b[:, :, None], rhs.shape)[solvable]
        d0 = d0[solvable]
        for j in range(gf):
            forbidden[where_e, where_b, d0 + mf * j] = True
    return forbidden


def _superlattices_of_chunk(a: int, c: int, f: int, chunk: np.ndarray, gens: np.ndarray, candidates: np.ndarray):
    """The symmetric superlattices of the diagonal ``(a, c, f)`` and the values ``chunk`` of ``e``."""

    # the pairs (e, b) first: the second coordinates of the images of h3 = (0, 0, f) and h2 = (0, c, e),
    # f M23 - alpha3 b and e M23 - alpha2 b (c M22 drops), must be multiples of c
    index, bb = np.meshgrid(np.arange(chunk.shape[0], dtype=np.int64), np.arange(c, dtype=np.int64), indexing="ij")
    index, bb = index.reshape(-1), bb.reshape(-1)
    ee = chunk[index]
    for matrix in gens:
        alpha3 = (f * int(matrix[0, 2])) // a
        alpha2 = (c * int(matrix[0, 1]) + ee * int(matrix[0, 2])) // a
        ok = ((f * int(matrix[1, 2]) - alpha3 * bb) % c == 0) & ((ee * int(matrix[1, 2]) - alpha2 * bb) % c == 0)
        if not np.all(ok):
            index, ee, bb = index[ok], ee[ok], bb[ok]
        if bb.shape[0] == 0:
            return
    # every d with them where no short vector lies in the lattice (_forbidden_triples), then the third coordinates
    # of the images of h3 and h2, linear in d (alpha3 d + beta3 e = 0 and c M32 + e M33 - alpha2 d - beta2 e = 0
    # modulo f), then the whole test of the images
    free = ~_forbidden_triples(a, c, f, chunk, candidates)[index, bb, :]  # (pairs, f)
    pair, dd = np.nonzero(free)
    ee, bb, dd = ee[pair], bb[pair], dd.astype(np.int64)
    if bb.shape[0] == 0:
        return
    for matrix in gens:
        m = [[int(v) for v in row] for row in matrix]
        alpha3 = (f * m[0][2]) // a
        beta3 = (f * m[1][2] - alpha3 * bb) // c
        alpha2 = (c * m[0][1] + ee * m[0][2]) // a
        beta2 = (c * m[1][1] + ee * m[1][2] - alpha2 * bb) // c
        ok = ((alpha3 * dd + beta3 * ee) % f == 0) & (
            (c * m[2][1] + ee * m[2][2] - alpha2 * dd - beta2 * ee) % f == 0
        )
        if not np.all(ok):
            ee, bb, dd = ee[ok], bb[ok], dd[ok]
        if bb.shape[0] == 0:
            return
    for matrix in gens:
        image = [matrix[row, 0] * a + matrix[row, 1] * bb + matrix[row, 2] * dd for row in range(3)]
        ok = _member(image[0], image[1], image[2], a, bb, c, dd, ee, f)
        if not np.all(ok):
            ee, bb, dd = ee[ok], bb[ok], dd[ok]
        if bb.shape[0] == 0:
            return
    for e_value, b_value, d_value in zip(ee, bb, dd):
        yield np.array([[a, 0, 0], [int(b_value), c, 0], [int(d_value), int(e_value), f]], dtype=np.int64)


def _adjugate(matrix: np.ndarray) -> np.ndarray:
    """The adjugate of an integer 3x3 matrix (``det(M) M^-1``), exactly."""

    m = [[int(v) for v in row] for row in matrix]
    cof = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [k for k in range(3) if k != j]
            minor = m[rows[0]][cols[0]] * m[rows[1]][cols[1]] - m[rows[0]][cols[1]] * m[rows[1]][cols[0]]
            cof[i][j] = (-1) ** (i + j) * minor
    return np.asarray(cof, dtype=np.int64).T


def grid_labels(superlattice: np.ndarray, shift) -> np.ndarray:
    """``(n, 3)`` integers ``2 n f`` modulo ``2 n`` of every point ``f = H^-T (m + t/2)`` of the grid."""

    h = np.asarray(superlattice, dtype=np.int64)
    upper = h.T
    n = int(round(np.linalg.det(h.astype(np.float64))))
    a, c, f = int(upper[0, 0]), int(upper[1, 1]), int(upper[2, 2])
    box = np.stack(
        np.meshgrid(np.arange(a), np.arange(c), np.arange(f), indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)
    t = np.asarray(shift, dtype=np.int64)
    adjugate = _adjugate(upper)
    labels = (2 * box + t[None, :]) @ adjugate.T
    return np.mod(labels, 2 * n)


def reduce_grid(superlattice, shift, k_rotations, *, time_reversal: bool = True):
    """The orbits of the grid under the k-space matrices ``k_rotations`` (``G``, acting on reciprocal-lattice
    coordinates) and time reversal: ``(fractional, representatives, counts, orbit)``, or ``None`` where an
    operation maps a point of the shifted grid off the grid."""

    h = np.asarray(superlattice, dtype=np.int64)
    n = int(round(np.linalg.det(h.astype(np.float64))))
    modulus = 2 * n
    labels = grid_labels(h, shift)
    keys = (labels[:, 0] * modulus + labels[:, 1]) * modulus + labels[:, 2]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    count = labels.shape[0]
    representative = np.arange(count, dtype=np.int64)
    signs = (1, -1) if time_reversal else (1,)
    for matrix in np.asarray(k_rotations, dtype=np.int64).reshape(-1, 3, 3):
        for sign in signs:
            images = np.mod(sign * (labels @ matrix.T), modulus)
            image_keys = (images[:, 0] * modulus + images[:, 1]) * modulus + images[:, 2]
            where = np.searchsorted(sorted_keys, image_keys)
            where = np.minimum(where, count - 1)
            if not np.array_equal(sorted_keys[where], image_keys):
                return None
            representative = np.minimum(representative, order[where])
    # the operations form a group: the minimum over the images is the first point of the orbit
    unique, inverse, counts = np.unique(representative, return_inverse=True, return_counts=True)
    fractional = labels.astype(np.float64) / float(modulus)
    return fractional, unique.astype(np.int64), counts.astype(np.int64), inverse.astype(np.int64)


def _shifts(include_gamma: str):
    every = [t for t in itertools.product((0, 1), repeat=3)]
    if include_gamma == "true":
        return [(0, 0, 0)]
    if include_gamma == "false":
        return [t for t in every if any(t)]
    return every


def lower_point_bound(lattice_vectors, min_distance: float, periodic: int = 3) -> int:
    """The fewest points a superlattice of shortest vector ``min_distance`` can have (densest packing)."""

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    if periodic == 3:
        volume = abs(float(np.linalg.det(lattice)))
        bound = min_distance**3 / (math.sqrt(2.0) * volume)
    elif periodic == 2:
        area = float(np.linalg.norm(np.cross(lattice[0], lattice[1])))
        bound = (math.sqrt(3.0) / 2.0) * min_distance**2 / area
    else:
        bound = min_distance / float(np.linalg.norm(lattice[0]))
    return max(1, int(math.floor(bound * (1.0 - 1.0e-9))))


#: The superlattice vectors up to this multiple of the shortest one are searched for the effective distance.
EFFECTIVE_REACH = 2.5


def effective_distance(lattice_vectors, superlattice, shift, physical_group, *, periodic: int = 3,
                       reach: float = EFFECTIVE_REACH, shortest: float | None = None) -> float:
    """The length of the shortest superlattice vector whose orbit does not cancel in the grid sum (bohr).

    The sum of a periodic function ``F(k) = sum_R c_R e^{ik.R}`` over the grid ``k0 + K`` misses
    ``sum_{R in L, R != 0} c_R e^{i k0.R}``, with ``e^{i k0.R} = (-1)^{t.m}`` for ``R = H m`` (``k0 = H^-T t/2``).
    The coefficients of a band energy are the same on an orbit of the point group of the crystal
    (``physical_group``, integer ``M`` in lattice coordinates, with ``R -> -R``), so the leading error comes from the
    first orbit whose members in ``L`` have a nonzero sum of phases: the effective cut-off of Moreno and Soler (Phys.
    Rev. B 45, 13891 (1992)).  A grid through the Gamma point has the shortest vector itself; a shifted one can
    cancel its first orbits (the shifted Monkhorst-Pack grids of the fcc lattice).  Searched up to ``reach`` times
    the shortest vector (returned where every orbit there cancels).
    """

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    h = np.asarray(superlattice, dtype=np.int64)
    columns = lattice[:periodic].T @ h[:periodic, :periodic]
    shortest = shortest_vector_length(columns) if shortest is None else float(shortest)
    identity = np.eye(3, dtype=np.int64)
    if all(
        np.array_equal(np.asarray(g, dtype=np.int64), identity)
        or np.array_equal(np.asarray(g, dtype=np.int64), -identity)
        for g in physical_group
    ):
        # orbits {R, -R} alone (the identity, inversion): the two phases agree, no orbit cancels
        return float(shortest)
    radius = reach * shortest
    dual = np.linalg.pinv(columns)
    bounds = [int(math.floor(radius * float(np.linalg.norm(dual[i])) + 1.0e-9)) for i in range(periodic)]
    axes = [np.arange(-b, b + 1, dtype=np.int64) for b in bounds]
    m = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, periodic)
    m = m[np.any(m != 0, axis=1)]
    lengths = np.linalg.norm(m.astype(np.float64) @ columns.T, axis=1)
    inside = lengths <= radius * (1.0 + 1.0e-9)
    m, lengths = m[inside], lengths[inside]
    full = np.zeros((m.shape[0], 3), dtype=np.int64)
    full[:, :periodic] = m
    vectors = full @ h.T  # lattice coordinates x = H m
    phases = np.where((full @ np.asarray(shift, dtype=np.int64)) % 2 == 0, 1.0, -1.0)
    matrices = [np.asarray(g, dtype=np.int64) for g in physical_group]
    images = np.stack([vectors @ g.T for g in matrices] + [-(vectors @ g.T) for g in matrices], axis=0)
    # the orbit key of each vector: its lexicographically smallest image
    order = np.lexsort(tuple(images[:, :, axis] for axis in (2, 1, 0)), axis=0)
    first = np.take_along_axis(images, order[:1, :, None].repeat(3, axis=2), axis=0)[0]
    keys, inverse = np.unique(first, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.bincount(inverse, weights=phases, minlength=keys.shape[0])
    orbit_length = np.zeros(keys.shape[0])
    np.maximum.at(orbit_length, inverse, lengths)
    open_orbits = np.abs(sums) > 1.0e-9
    if not np.any(open_orbits):
        return float(radius)
    return float(np.min(orbit_length[open_orbits]))


def preserves_grid(matrix, superlattice, shift) -> bool:
    """Whether the operation of the integer ``matrix`` ``M`` (lattice coordinates) maps the grid of ``superlattice``
    (``H``) and ``shift`` (``t``) onto itself: ``H^-1 M H`` integer (the superlattice, so its k lattice ``H^-T Z^3`` under
    ``G = M^T``) and ``(Q - 1) t`` even with ``Q = H^T M^T H^-T`` (the shift ``H^-T t / 2`` moved by a vector of the k
    lattice).  Exact integer arithmetic."""

    h = np.asarray(superlattice, dtype=np.int64)
    m = np.rint(np.asarray(matrix, dtype=np.float64)).astype(np.int64)
    n = int(round(np.linalg.det(h.astype(np.float64))))
    adjugate = _adjugate(h)  # n H^-1
    inner = adjugate @ m @ h
    if np.any(inner % n):
        return False
    q = (inner // n).T  # (H^-1 M H)^T = H^T M^T H^-T
    t = np.asarray(shift, dtype=np.int64)
    return not np.any(((q - np.eye(3, dtype=np.int64)) @ t) % 2)


def hermite_normal_form(columns) -> np.ndarray:
    """The Hermite normal form (lower triangular, columns ``(a, b, d)``, ``(0, c, e)``, ``(0, 0, f)``, ``0 <= b < c``,
    ``0 <= d, e < f``) of the lattice spanned by the integer columns of a nonsingular 3x3 matrix."""

    work = [[int(v) for v in row] for row in np.rint(np.asarray(columns, dtype=np.float64)).astype(np.int64)]

    def column(j):
        return [work[i][j] for i in range(3)]

    def set_column(j, values):
        for i in range(3):
            work[i][j] = values[i]

    for row in range(3):
        # zero the entries right of the diagonal in this row by Euclid on the columns row .. 2
        for j in range(row + 1, 3):
            while work[row][j] != 0:
                q = work[row][row] // work[row][j]
                set_column(row, [x - q * y for x, y in zip(column(row), column(j))])
                first, second = column(row), column(j)
                set_column(row, second)
                set_column(j, first)
        if work[row][row] == 0:
            raise ValueError("the superlattice vectors are linearly dependent")
        if work[row][row] < 0:
            set_column(row, [-x for x in column(row)])
    # the entries left of the diagonal into [0, diagonal) of their row, the last column first
    for row in (1, 2):
        for j in range(row - 1, -1, -1):
            q = work[row][j] // work[row][row]
            set_column(j, [x - q * y for x, y in zip(column(j), column(row))])
    return np.asarray(work, dtype=np.int64)


def make_grid(lattice_vectors, superlattice, shift, rotations, *, periodic: int = 3, time_reversal: bool = True,
              physical_rotations=None) -> GeneralizedGrid:
    """The grid of a given superlattice (Hermite normal form) and shift, reduced by the operations of ``rotations``
    that map it onto itself (:func:`preserves_grid`; the identity where ``None``)."""

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    h = np.asarray(superlattice, dtype=np.int64)
    t = tuple(int(v) for v in shift)
    group = point_group(np.eye(3)[None] if rotations is None else rotations, periodic)
    kept = [m for m in group if preserves_grid(m, h, t)]
    physical = kept if physical_rotations is None else point_group(physical_rotations, periodic)
    fractional, representatives, counts, orbit = reduce_grid(
        h, t, [m.T.copy() for m in kept], time_reversal=time_reversal
    )
    columns = lattice[:periodic].T @ h[:periodic, :periodic]
    distance = shortest_vector_length(columns)
    return GeneralizedGrid(
        superlattice=h.copy(), shift=t, points=int(round(np.linalg.det(h.astype(np.float64)))),
        min_distance=float(distance),
        effective_distance=effective_distance(lattice, h, t, physical, periodic=periodic, shortest=distance),
        fractional=fractional, representatives=representatives, counts=counts, orbit=orbit,
        operations=len(kept), time_reversal=bool(time_reversal), periodic=periodic,
    )


def whole_grid_images(fractional, lattice_vectors) -> np.ndarray:
    """The image of every point of a grid that its whole grid takes: the shortest, the set closed under ``k -> -k``
    (:func:`parsec_python.Grid.kpoints.negation_closed_shortest`), reciprocal-lattice coordinates, in the order of
    ``fractional``."""

    from .kpoints import negation_closed_shortest

    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_vectors, dtype=np.float64)).T
    return np.atleast_2d(negation_closed_shortest(np.asarray(fractional, dtype=np.float64), reciprocal))


def exact_representatives(superlattice, shift, k_rotations, lattice_vectors, *, reduced=None, exact: bool = True,
                          strict: bool = True):
    """For each orbit of the grid under the k-space matrices ``k_rotations`` (``G = M^T``) and time reversal, a point
    that stands for its orbit exactly, or ``None`` where an orbit has none or an operation moves a point off the grid.

    The whole grid takes one image of each class modulo the reciprocal lattice (:func:`whole_grid_images`); the
    finite-difference Bloch operator is not invariant under ``k -> k + G``, so a wedge has the levels of the whole grid
    only at images ``+-G k`` that are those points.  ``strict``: the images of the point under every operation are, up
    to sign, the points the whole grid takes of their classes, so that the density averaged over the operations is
    that of the whole grid to round-off.  Otherwise (the test of ``PARSEC_SLAB_MESH_SYMMETRY=auto`` for a mesh) every
    point of the orbit the whole grid takes is an exact image ``+-G k`` of it, so that the levels of the wedge are those
    of the whole grid; the average then holds, at a point of the zone boundary with several shortest images, images
    as short as the whole grid's that differ from it by a reciprocal vector (a difference of second order in the
    error of the finite differences: the same length, the same kinetic term).  ``exact`` false: the first point of each
    orbit (only the grid is checked).  Returns ``(representatives, counts, images)``: indices into the grid's points,
    the points of each orbit, and the whole grid's images."""

    rotations = np.asarray(k_rotations, dtype=np.int64).reshape(-1, 3, 3)
    if reduced is None:
        reduced = reduce_grid(superlattice, shift, rotations, time_reversal=True)
    if reduced is None:
        return None
    fractional, representatives, counts, orbit = reduced
    images = whole_grid_images(fractional, lattice_vectors)
    n = int(fractional.shape[0])
    modulus = 2 * n
    labels = np.mod(np.rint(images * modulus).astype(np.int64), modulus)
    index = {tuple(int(v) for v in row): position for position, row in enumerate(labels)}
    if not exact:
        return np.asarray(representatives, dtype=np.int64), counts, images
    matrices = rotations.astype(np.float64)

    def stands_for_its_orbit(candidate: int, number: int, members) -> bool:
        mapped = np.einsum("rij,j->ri", matrices, images[candidate])
        reached = np.vstack([mapped, -mapped])
        if strict:
            for image in mapped:
                key = tuple(int(v) for v in np.mod(np.rint(image * modulus).astype(np.int64), modulus))
                member = index.get(key)
                if member is None or orbit[member] != number:
                    return False
                if min(np.max(np.abs(images[member] - image)), np.max(np.abs(images[member] + image))) > 1.0e-9:
                    return False
            return True
        # every point of the orbit the whole grid takes is reached exactly
        distance = np.max(np.abs(images[members][:, None, :] - reached[None, :, :]), axis=2)
        return bool(np.all(np.min(distance, axis=1) <= 1.0e-9))

    chosen = []
    for number, first in enumerate(representatives):
        # the first point of the orbit, else another (a point of the zone boundary with several shortest images is
        # one image in the whole grid, which the operations reach from some members only)
        members = [int(first)] + [int(m) for m in np.flatnonzero(orbit == number) if m != first]
        found = next((member for member in members if stands_for_its_orbit(member, number, members)), None)
        if found is None:
            return None
        chosen.append(found)
    return np.asarray(chosen, dtype=np.int64), counts, images


def _time_reversal_pairs(superlattice, shift) -> int:
    """The classes ``{k, -k}`` of the grid: ``(n + fixed) / 2``, ``fixed`` the points with ``2 k`` in ``Z^3``."""

    labels = grid_labels(superlattice, shift)
    n = labels.shape[0]
    fixed = int(np.count_nonzero(np.all(labels % n == 0, axis=1)))
    return (n + fixed) // 2


def solved_points(superlattice, shift, lattice_vectors, *, pairs: bool, shared_ties: bool) -> int:
    """The k-points a run of the whole grid solves: every point (``pairs`` false) or its time-reversal pairs, where
    ``shared_ties`` (the default routines on an oblique cell) a point of the zone boundary runs as each of its ``m``
    equally short images (:func:`parsec_python.Grid.kpoints.shortest_images`, as ``tie_shared_points`` expands the
    list): ``sum m`` points, and as pairs ``(sum m + [Gamma]) / 2``, every image ``k`` paired with the image ``-k``
    (a point ``k = -k`` modulo the reciprocal lattice other than Gamma is a tie of two images)."""

    if not shared_ties:
        if pairs:
            return _time_reversal_pairs(superlattice, shift)
        return int(round(np.linalg.det(np.asarray(superlattice, dtype=np.float64))))
    from .kpoints import shortest_images

    labels = grid_labels(superlattice, shift)
    n = labels.shape[0]
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_vectors, dtype=np.float64)).T
    images = shortest_images(labels.astype(np.float64) / float(2 * n), reciprocal)
    total = int(sum(group.shape[0] for group in images))
    if not pairs:
        return total
    gamma = int(np.count_nonzero(np.all(labels == 0, axis=1)))
    return (total + gamma) // 2


def search_generalized_grid(
    lattice_vectors,
    rotations,
    min_distance: float,
    *,
    periodic: int = 3,
    time_reversal: bool = True,
    include_gamma: str = "auto",
    maximum_points: int = MAXIMUM_POINTS,
    physical_rotations=None,
    objective: str = "irreducible",
    shared_ties: bool = False,
) -> GeneralizedGrid:
    """The generalized regular grid with the fewest irreducible points whose superlattice keeps the point group of
    ``rotations`` (integer ``M`` of ``T(f) = M (f - t)``, lattice coordinates) and has no vector shorter than
    ``min_distance`` (bohr).  ``include_gamma``: ``true`` grids through the Gamma point only, ``false`` shifted
    grids only, ``auto`` both.  The irreducible points are counted under the group and time reversal
    (``time_reversal``).  Among grids of as many irreducible points the one of the longer effective distance
    (:func:`effective_distance` under the point group of ``physical_rotations``, the crystal's; ``None``: that of
    ``rotations``) wins, then the one of the longer shortest vector, then the one of more points.

    ``objective`` (:data:`OBJECTIVES`): ``points`` or ``pairs`` minimize every point of the grid or its time-reversal
    pairs instead of the irreducible points (the routes that run the whole grid: forces and moving atoms, spinors,
    slabs and wires), with the same ties after it; the grid still keeps the group.  ``shared_ties``: those points are
    counted as the run solves them, a point of the zone boundary as each of its shortest images
    (:func:`solved_points`, the default routines on an oblique cell).
    """

    if not (isinstance(min_distance, (int, float)) and math.isfinite(min_distance) and min_distance > 0.0):
        raise ValueError("the minimum periodic distance must be a positive length")
    if include_gamma not in INCLUDE_GAMMA_VALUES:
        raise ValueError(f"include_gamma must be one of {', '.join(INCLUDE_GAMMA_VALUES)}")
    if periodic not in (1, 2, 3):
        raise ValueError("periodic must be 1, 2 or 3")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    group = point_group(rotations, periodic)
    physical = group if physical_rotations is None else point_group(physical_rotations, periodic)
    k_rotations = [m.T.copy() for m in group]
    short = short_lattice_vectors(lattice, min_distance, periodic)
    generators = _generators(group)
    cache: dict = {}
    operations = len(group)
    with_inversion = any(np.array_equal(m, -np.eye(3, dtype=np.int64)) for m in group)
    full_order = operations * (2 if time_reversal and not with_inversion else 1)
    if periodic < 3 and time_reversal and not with_inversion:
        # in-plane inversion of a slab or wire is what time reversal adds to its k points
        full_order = operations * 2
    # every grid of n points has at least n / |G'| irreducible points, n points and n / 2 pairs
    per_point = {"irreducible": full_order, "points": 1, "pairs": 2}[objective]
    n = lower_point_bound(lattice, min_distance, periodic)
    limit = maximum_points
    best = None
    best_key = None
    examined = 0
    shifts = _shifts(include_gamma)
    if periodic < 3:
        shifts = [t for t in shifts if not any(t[periodic:])]
        if not shifts:
            raise ValueError("no shift of the requested kind for these periodic directions")
    while n <= limit:
        for h in symmetric_superlattices(
            lattice, group, n, min_distance, periodic=periodic, short=short, generators=generators, cache=cache
        ):
            examined += 1
            distance = None
            for t in shifts:
                if not all(preserves_grid(m, h, t) for m in generators):
                    # a shift that the group moves off the grid (the generators decide for the whole group)
                    continue
                reduced = None
                if objective == "irreducible":
                    reduced = reduce_grid(h, t, k_rotations, time_reversal=time_reversal)
                    if reduced is None:
                        continue
                    count = int(reduced[1].shape[0])
                else:
                    pairs = objective == "pairs"
                    # the points without ties first: no more than the run solves, so a grid already beaten is dropped
                    count = _time_reversal_pairs(h, t) if pairs else n
                    if shared_ties and (best_key is None or count <= best_key[0]):
                        count = solved_points(h, t, lattice, pairs=pairs, shared_ties=True)
                if best_key is not None and count > best_key[0]:
                    continue
                if distance is None:
                    columns = (lattice[:periodic].T @ h[:periodic, :periodic]) if periodic < 3 else lattice.T @ h
                    distance = shortest_vector_length(columns)
                effective = effective_distance(lattice, h, t, physical, periodic=periodic, shortest=distance)
                key = (count, -round(effective, 6), -round(distance, 9), -n)
                if best_key is None or key < best_key:
                    best_key = key
                    if reduced is None:
                        reduced = reduce_grid(h, t, k_rotations, time_reversal=time_reversal)
                    fractional, representatives, counts, orbit = reduced
                    best = GeneralizedGrid(
                        superlattice=h.copy(),
                        shift=tuple(int(v) for v in t),
                        points=n,
                        min_distance=float(distance),
                        effective_distance=float(effective),
                        fractional=fractional,
                        representatives=representatives,
                        counts=counts,
                        orbit=orbit,
                        operations=operations,
                        time_reversal=bool(time_reversal),
                        periodic=periodic,
                    )
                    limit = min(limit, per_point * count)
        n += 1
    if best is None:
        raise ValueError(
            f"no generalized grid of at most {maximum_points} points reaches the minimum periodic distance "
            f"{min_distance:g} bohr"
        )
    return GeneralizedGrid(**{**best.__dict__, "candidates": examined})


def monkhorst_pack_superlattice(dimensions) -> np.ndarray:
    """The superlattice of the Monkhorst-Pack grid ``n1 x n2 x n3`` (its Hermite normal form)."""

    return np.diag([int(v) for v in dimensions]).astype(np.int64)


__all__ = [
    "DISTANCE_TOLERANCE",
    "CHUNK_ELEMENTS",
    "EFFECTIVE_REACH",
    "GeneralizedGrid",
    "OBJECTIVES",
    "hermite_normal_form",
    "lll_reduced",
    "make_grid",
    "preserves_grid",
    "solved_points",
    "effective_distance",
    "exact_representatives",
    "whole_grid_images",
    "INCLUDE_GAMMA_VALUES",
    "MAXIMUM_POINTS",
    "grid_labels",
    "lower_point_bound",
    "monkhorst_pack_superlattice",
    "point_group",
    "reduce_grid",
    "search_generalized_grid",
    "shortest_vector_length",
    "short_lattice_vectors",
    "symmetric_superlattices",
]
