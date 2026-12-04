"""The members of degenerate levels that a CHEBDAV first solve did not reach (``PARSEC_CHEBDAV_COMPLETION``).

PARSEC's Chebyshev--Davidson solver (:mod:`.chebdav`) expands its basis with Chebyshev-filtered Ritz vectors of its
own basis.  Every vector it holds is therefore a polynomial in ``H`` applied to the random vectors it drew: the first
block (``Matvec_Blocksize``, six by default) and the random blocks it draws where fewer than a block of active vectors
remain.  In exact arithmetic such a basis holds at most as many directions of an exactly degenerate eigenspace as
random vectors were drawn, whatever its size and however long it runs; the other members of the level are reached
only through rounding errors.  The point groups of molecules have levels of at most five members, fewer than the
block of six that a run of twelve states or more takes, but the Gamma point of a supercell holds the levels of the
k-points of its stars at once: diamond of 64 atoms on the full grid has levels of twelve members, and the sectors of
the point group of diamond supercells of 4096 atoms levels of eight and twelve.  There the first solve of 2026-11-28
returned one to three members fewer (C64: 11 of a level of twelve at 1.445 Ry, a supercell sector of 4096 atoms 6 of a
level of eight), the states above the gap took their place, and the later SUBSPACE filters, which also act on the same
basis only, grew the missing members from rounding errors by a factor of about ten per SCF step: five to nine steps
with the Fermi level in the conduction band.  A run of few states has a smaller block (``min(States_Num / 2, 6)``, as
PARSEC's ``usrinputfile.F90``): the hydrogen atom of three states solves with a block of one and returned two of the
three members of its 2p level.

The completion probes the complement of the first solve after it.  A block of random vectors (a stream of its own,
not PARSEC's, drawn on the host on the CPU and GPU routes alike) is deflated against the returned vectors, filtered
with the Chebyshev filter of the interval above the highest returned level ``[theta_top, upper bound]`` and deflated
again, three times or more; its Rayleigh--Ritz values are
those of the directions of the complement that lie below ``theta_top``, amplified by the filter.  A vector orthogonal
to the exact lowest eigenspace of that size has a Rayleigh quotient at least the next level (Courant--Fischer), so a
value below ``theta_top`` less a margin (ten times the locking tolerance, or the largest residual norm of the returned
pairs where it is larger: within it the probe may only find the rest of a pair that is not converged) is a level the
first solve missed.  The
deflation after every filter keeps the directions of the levels the solve found, which an approximate basis leaks into
the complement, at the size of its error.  Where some are found, the block is filtered on until its Ritz values
below the top settle, the Rayleigh--Ritz step of the returned vectors with them keeps the lowest ``wanted`` pairs (every
Ritz value lower or equal, Cauchy interlacing), and another block probes again until one finds nothing.

The probe filters at the top of the solve, where a missing member just below it (the top of the valence band of a
cell of small gap: Si4096 in the 1536 operations of ``PARSEC_PERIODIC_SUPERCELL_GROUP``, members 0.05 Ry below the
top, a degree-20 filter of an upper bound of 150 Ry growing them 1.28 times) is not told from the unconverged pairs
there.  The injection (:class:`InjectionTracker`) reaches such members inside the solve: each time a group of the
locked values within the locking tolerance reaches the block size (and each further multiple of it), the next block
of the expansion is a block of random columns of the completion's stream, filtered at the cut of that step and
orthonormalized against the basis; the following steps, whose cut moves up through the spectrum, filter the missing
members of that level and of the levels above it with the rest of the basis.

``PARSEC_CHEBDAV_COMPLETION`` (:func:`completion_setting`, read at preparation): ``auto`` (the default) probes a first
solve whose levels include a group of at least ``Matvec_Blocksize`` within the locking tolerance (a level the block
may have cut: a level of fewer members than the random vectors of the first block is reached whole); ``inject``
(opt-in) injects as well; ``on`` probes every CHEBDAV first solve; ``off`` neither, as before.  A probe that finds
nothing returns the first solve unchanged, bit for bit (it draws from its own generator and changes no array of the
solve); an injection changes the steps of a solve where a group of the block size locks, also where no member was
missing, and nothing elsewhere.  The injection is not the default: it costs whole first solves where many groups lock
(diamond of 8000 atoms in the group of 192 operations: 106 -> 351 s, 101 blocks), and the members it does not reach
either remain: those of the levels at the top of a restart-limited solve, which never lock (Si4096 in the larger
group of ``PARSEC_PERIODIC_SUPERCELL_GROUP`` kept two of them out with either).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

SWITCH = "PARSEC_CHEBDAV_COMPLETION"
#: The value where none is named (since 2026-11-29; the solve of before is ``off``).
DEFAULT = "auto"
#: The Chebyshev filters of a probe block (each followed by the deflation) before its first Rayleigh--Ritz test.  With
#: the degree of CHEBDAV (20) and the spectral width of a grid Hamiltonian (100 to 200 Ry), a level 0.6 Ry below the
#: top grows by about 2.7 per filter from its share of a random vector of 5e4 rows (about 0.006); the lowest
#: combination of the block has the other directions at the levels just above the top (the filter keeps them at
#: about one), so that the missing level pulls its Ritz value below the top after three filters.
PROBE_FILTERS = 3
#: The most Chebyshev filters of a probe block that found levels: it is filtered on until its Ritz values below the
#: top move by less than :data:`SETTLE_TOLERANCES` locking tolerances between two filters.
MAXIMUM_FILTERS = 16
#: The motion of the Ritz values below the top of a probe between two filters, in locking tolerances (or this
#: fraction of the margin below the top, :data:`SETTLE_FRACTION`, where it is larger), at which they are merged.
SETTLE_TOLERANCES = 50.0
SETTLE_FRACTION = 0.1
#: The most probe blocks of a first solve (each finds at most a block of missing members).
MAXIMUM_PASSES = 8
#: The margin below the top level, in units of the locking tolerance, below which a Ritz value of a probe counts as a
#: missing level; the largest residual norm of the returned pairs where it is larger (the uncertainty of the
#: unconverged pairs of CHEBDAV's restart-limited cleanup, which a probe would otherwise count as missing: diamond of
#: 4096 atoms at Diag_Tolerance 1e-10 took 96 refinements of them for missing levels).
MARGIN_TOLERANCES = 10.0
#: The seed of the probe's own random stream.
PROBE_SEED = 20261129


#: The values of the switch: the injection of random columns where a degenerate group of the block size locks
#: (:class:`InjectionTracker`) and the probe after the solve (:func:`complete_degenerate_levels`).
VALUES = ("auto", "inject", "on", "off")


def completion_setting() -> str:
    """``PARSEC_CHEBDAV_COMPLETION``: ``auto`` (default: the probe), ``inject`` (the injection and the probe), ``on``
    (the probe of every first solve) or ``off`` (see the module docstring)."""

    from parsec_python.fortran_numerics import switch_value

    # (PARSEC_FORTRAN_NUMERICS=on gives off, the first solve of PARSEC 1.5)
    value = switch_value(SWITCH, DEFAULT) or DEFAULT
    if value not in VALUES:
        raise ValueError(f"{SWITCH} must be auto, inject, on or off, not {value!r}")
    return value


def injection_wanted(setting: str | None = None) -> bool:
    """Whether CHEBDAV injects random columns where a degenerate group of the block size locks."""

    setting = completion_setting() if setting is None else setting
    return setting == "inject"


class InjectionTracker:
    """When a CHEBDAV run injects a block of random columns (``PARSEC_CHEBDAV_COMPLETION``).

    The locked Ritz values of an exactly degenerate level that lie within the locking ``window`` of each other form
    a group; its members beyond the random vectors that reached it are not in the basis.  Each time a group of the
    locked values reaches another multiple of ``block_size`` members (``block_size``, twice it, ...; at least two), the
    next block
    of the expansion is a block of random columns of the stream of :data:`PROBE_SEED` instead of the filtered Ritz
    vectors: it is filtered at the cut of that step and orthonormalized against the basis as any block, so that the
    later steps, whose cut moves up through the spectrum, filter the missing members along with the others.
    ``due`` is asked after the locking of a step, with the ascending locked values; ``block`` gives the columns.
    """

    def __init__(self, block_size: int) -> None:
        # (a block of one reaches one member of every level: a group counts from two members, as in completion_wanted)
        self.block_size = max(2, int(block_size))
        self.levels: dict[int, int] = {}
        self.injections = 0

    def due(self, locked_values, window: float) -> bool:
        values = np.asarray(locked_values, dtype=np.float64).reshape(-1)
        if values.size < self.block_size or not window > 0.0:
            return False
        found = False
        start = 0
        for index in range(1, values.size + 1):
            if index < values.size and values[index] - values[index - 1] <= window:
                continue
            size = index - start
            if size >= self.block_size:
                # the group by its lowest value, in units of a hundred windows (stable while its members lock)
                key = int(np.floor(values[start] / (100.0 * window)))
                level = size // self.block_size
                if level > self.levels.get(key, 0):
                    self.levels[key] = level
                    found = True
            start = index
        return found

    def block(self, rows: int, columns: int) -> np.ndarray:
        """The next block of random columns (host, ``uniform(-1, 1)``), the same on the CPU and the GPU routes."""

        self.injections += 1
        return np.random.default_rng((PROBE_SEED, 1000 + self.injections)).uniform(-1.0, 1.0, (rows, columns))


def largest_degenerate_group(values, window: float) -> int:
    """The most of the ascending ``values`` that lie within ``window`` of each other (one if none do)."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0
    # for each value the first index whose value exceeds it by more than the window
    stops = np.searchsorted(values, values + float(window), side="right")
    return int(np.max(stops - np.arange(values.size)))


def completion_wanted(values, block_size: int, window: float, setting: str | None = None) -> bool:
    """Whether a first solve of the ascending Ritz ``values`` is probed: ``on`` always, ``off`` never, ``auto``
    where a group of at least ``block_size`` of them lies within ``window`` (the locking tolerance)."""

    setting = completion_setting() if setting is None else setting
    if setting == "off":
        return False
    if setting == "on":
        return True
    return largest_degenerate_group(values, window) >= max(2, int(block_size))


@dataclass(frozen=True)
class CompletionOutcome:
    """What a probe of a first solve did: whether it ran, the levels it added, its blocks and matrix-vector
    products."""

    probed: bool = False
    added: int = 0
    passes: int = 0
    matrix_vector_products: int = 0


#: The columns of the returned vectors that one application of ``H`` takes in the Rayleigh--Ritz step of a merge
#: (the memory of the merge beyond the new vectors: rows times this many).
MERGE_CHUNK = 64


def _host(values) -> np.ndarray:
    return np.asarray(values.get() if hasattr(values, "get") else values, dtype=np.float64).reshape(-1)


def _adjoint(matrix):
    """The conjugate transpose of ``matrix`` (its transpose, a view, where it is real)."""

    return matrix.conj().T if np.iscomplexobj(matrix) else matrix.T


def _hermitian(matrix):
    return 0.5 * (matrix + _adjoint(matrix))


def _deflate(xp, block, basis):
    """``block`` orthogonalized twice against the orthonormal ``basis``, then orthonormalized (QR)."""

    for _ in range(2):
        block = block - basis @ (_adjoint(basis) @ block)
    q, _ = xp.linalg.qr(block)
    return q


def _merge(apply, xp, vectors, found, applied_found):
    """The Rayleigh--Ritz step of the orthonormal ``vectors`` with the orthonormal ``found`` (orthogonal to them;
    ``applied_found`` is ``H found``, ``apply`` applies ``H``): the lowest ``vectors.shape[1]`` pairs and their
    residual norms, and the matrix-vector products.  ``H vectors`` is formed :data:`MERGE_CHUNK` columns at a time."""

    wanted = int(vectors.shape[1])
    extra = int(found.shape[1])
    projected = xp.empty((wanted + extra, wanted + extra), dtype=vectors.dtype)
    for start in range(0, wanted, MERGE_CHUNK):
        stop = min(wanted, start + MERGE_CHUNK)
        applied = apply(vectors[:, start:stop])
        projected[:wanted, start:stop] = _adjoint(vectors) @ applied
        projected[wanted:, start:stop] = _adjoint(found) @ applied
        del applied
    projected[:wanted, wanted:] = _adjoint(vectors) @ applied_found
    projected[wanted:, wanted:] = _adjoint(found) @ applied_found
    values, rotation = xp.linalg.eigh(_hermitian(projected))
    rotation = rotation[:, :wanted]
    # (the new vectors column by column chunks: beside the returned vectors only chunks of rows times MERGE_CHUNK)
    merged = xp.empty_like(vectors)
    for start in range(0, wanted, MERGE_CHUNK):
        stop = min(wanted, start + MERGE_CHUNK)
        merged[:, start:stop] = vectors @ rotation[:wanted, start:stop]
        merged[:, start:stop] += found @ rotation[wanted:, start:stop]
    values = xp.ascontiguousarray(values[:wanted])
    residuals = xp.empty(wanted, dtype=values.dtype)
    for start in range(0, wanted, MERGE_CHUNK):
        stop = min(wanted, start + MERGE_CHUNK)
        applied = apply(merged[:, start:stop])
        residuals[start:stop] = xp.linalg.norm(applied - merged[:, start:stop] * values[None, start:stop], axis=0)
        del applied
    return values, merged, residuals, 2 * wanted


def complete_degenerate_levels(
    apply: Callable[[Any], Any],
    eigenvalues,
    vectors,
    residual_norms,
    *,
    xp,
    filter_block: Callable[[Any, float, float], Any],
    random_block: Callable[[int, int, int], Any],
    block_size: int,
    degree: int,
    upper_bound: float,
    tolerance: float,
    project: Callable[[Any], Any] | None = None,
    setting: str | None = None,
):
    """The first solve ``(eigenvalues, vectors, residual_norms)`` of the operator that ``apply`` applies to a block
    of columns, with the levels it missed.

    ``xp`` is the array module of ``vectors`` (NumPy or CuPy; orthonormal columns, ascending ``eigenvalues``),
    ``filter_block(block, lower, upper)`` the Chebyshev filter of CHEBDAV of ``degree`` that damps ``[lower, upper]``,
    ``random_block(rows, columns, index)`` the random block of probe ``index`` (an independent stream), ``project``
    the projection of a unit of irreducible representations (``PARSEC_ORBITAL_IRREPS``; ``None`` for a sector solved
    whole), ``tolerance`` the relative locking tolerance of CHEBDAV (``Diag_Tolerance``) and ``upper_bound`` its
    spectral bound.  Returns the three arrays (the same objects where nothing was added) and a
    :class:`CompletionOutcome`.
    """

    host_values = _host(eigenvalues)
    wanted = int(host_values.size)
    rows = int(vectors.shape[0])
    block = int(block_size)
    scale = max(abs(float(host_values[0])), abs(float(host_values[-1]))) if wanted else 0.0
    window = float(tolerance) * scale
    if wanted == 0 or block < 1 or rows - wanted < block or not completion_wanted(host_values, block, window, setting):
        return eigenvalues, vectors, residual_norms, CompletionOutcome()
    # (a Ritz value of the probe within the largest residual norm of the returned pairs below the top can be the
    # rest of a returned pair that is not converged, which the merge would only refine: not counted as missing)
    residual = float(np.max(_host(residual_norms))) if residual_norms is not None and wanted else 0.0
    margin = max(MARGIN_TOLERANCES * window, residual if np.isfinite(residual) else 0.0)
    settle = max(SETTLE_TOLERANCES * window, SETTLE_FRACTION * margin)
    matvecs = 0
    added = 0
    passes = 0
    for index in range(MAXIMUM_PASSES):
        top = float(host_values[-1])
        if not top < float(upper_bound):
            break
        passes += 1
        probe = random_block(rows, block, index)
        if project is not None:
            probe = project(probe)
        probe = _deflate(xp, probe, vectors)
        below_before = None
        for filters in range(1, MAXIMUM_FILTERS + 1):
            probe = filter_block(probe, top, float(upper_bound))
            matvecs += int(degree) * block
            if project is not None:
                probe = project(probe)
            probe = _deflate(xp, probe, vectors)
            if filters < PROBE_FILTERS:
                continue
            applied = apply(probe)
            matvecs += block
            values, rotation = xp.linalg.eigh(_hermitian(_adjoint(probe) @ applied))
            values_host = _host(values)
            below = values_host[values_host < top - margin]
            if below.size == 0:
                break
            # a level found: filtered on until the Ritz values below the top settle (each missing direction its own
            # Ritz vector, so that the merge takes every one of them)
            if below_before is not None and below.size == below_before.size and np.all(
                np.abs(below - below_before) <= settle
            ):
                break
            below_before = below
        found = int(below.size)
        if found == 0:
            break
        # the Rayleigh-Ritz step of the returned vectors with the missing directions: the lowest ``wanted`` pairs
        eigenvalues, vectors, residual_norms, merge_products = _merge(
            apply, xp, vectors, probe @ rotation[:, :found], applied @ rotation[:, :found]
        )
        del probe, applied
        matvecs += merge_products
        host_values = _host(eigenvalues)
        added += found
    return eigenvalues, vectors, residual_norms, CompletionOutcome(
        probed=True, added=added, passes=passes, matrix_vector_products=matvecs
    )


__all__ = [
    "CompletionOutcome",
    "InjectionTracker",
    "VALUES",
    "injection_wanted",
    "DEFAULT",
    "MAXIMUM_PASSES",
    "PROBE_FILTERS",
    "SWITCH",
    "complete_degenerate_levels",
    "completion_setting",
    "completion_wanted",
    "largest_degenerate_group",
]
