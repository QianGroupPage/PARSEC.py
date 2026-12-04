"""Per-column degrees of the later-SCF Chebyshev filter (``PARSEC_FILTER_DEGREE_PLAN``).

PARSEC filters the saved Ritz vectors of a later SCF step in memory blocks: the first ``ceil(B/2)`` of the ``B``
complete blocks at ``p - delta``, the others and a partial last block at ``p + delta``
(:func:`parsec_python.Eigensolvers.chebyshev.subspace_filter_blocks`, ``p`` the later degree ``Chebyshev_Degree``,
lowered near convergence, ``delta`` ``Chebyshev_Degree_Delta``).  The split is by the position of a block in the
basis, whatever the levels of its columns.

The suppression a filter gives a column follows from its Ritz value.  The filter of degree ``m`` on the unwanted
interval ``[l, u]`` (``c = (u + l)/2``, ``e = (u - l)/2``) multiplies an eigenvector of level ``theta < l`` by
``|T_m(x)|``, ``x = (c - theta)/e > 1``, and every eigenvector of the interval by at most 1, so that it reduces the
part of a column outside the subspace by ``1/|T_m(x)| ~ 2 exp(-m kappa)`` with ``kappa = arccosh(x)``
(Winkelmann, Springer, Di Napoli, ACM TOMS 45(2), 21 (2019), Algorithm 5: ``|rho| = max|t -+ sqrt(t^2 - 1)|``, the
degree of a vector ``ceil(|log(res/tol) / log|rho||)``).  A level far below ``l`` needs a lower degree for the same
reduction than one just below it.

``PARSEC_FILTER_DEGREE_PLAN``:

* ``split`` (the default): PARSEC's split, bit for bit.
* ``rate`` (opt-in): an occupied column (at or below the occupied level of the step before: the highest level whose
  occupation was at least one half, over all channels, sectors and k-points, :func:`occupied_level`) takes the lowest
  degree, not above its split degree, whose suppression reaches ``max(G_F, min(G_0, G_split))``: ``G_F`` the
  suppression the split gives the highest occupied column of the basis, ``G_split`` the one it gives this column and
  ``G_0`` = :data:`GAIN_FLOOR`, and at least :data:`MINIMUM_DEGREE`.  The highest occupied column and every column
  above it (the partly filled and empty levels and the buffer, which the occupied columns need: their error along the
  empty levels just above the gap is removed by the Rayleigh-Ritz step, not by the filter) keep the split.  A deep
  column, which the split suppresses far more than the highest occupied one, gets a lower degree; where the highest
  occupied level gets less than ``G_0`` (a metal, a buffer that ends just above the Fermi level) the deeper columns
  keep what the split gives them up to ``G_0``.  A memory block takes the largest degree of its columns, and no block
  a lower one than the block before (the saved Ritz values ascend, so this changes nothing but rounding).  A step
  without the occupations of a step before, the first SUBSPACE pass after a first solve (whose monotone lower bound
  a weaker filter of the deeper columns could raise for the rest of the loop, :func:`later_filter_blocks`), a basis
  handed over as ``X L^-T`` and a basis without an occupied column (a sector of empty levels) keep the split.

No column gets a higher degree than the split gives it, except on a solver that asks for runs of a minimum width
(``minimum_run`` of :func:`later_filter_blocks`: the k-point solvers, whose runs take their largest degree).  The
filter of a column is the same polynomial whatever block it is in, so the plan changes the subspaces of the steps and
the path of the loop, not its fixed point.

``PARSEC_FIRST_SOLVE_LOCKING`` (:func:`converged_solve_degrees`): a converged first solve (the band and nscf k-points:
CHEBFF cycles until the residuals of the requested pairs pass CHEBDAV's relative test; the device first solve of
``Eigensolver: chebdav`` on k-points) filters every column at the first-solve degree in every cycle.  ``off`` keeps
that; ``on`` keeps a requested pair whose residual passed the test of a cycle, with all the requested pairs below it,
as it is in the next one (the locking of ChASE and of CHEBDAV's contiguous prefix), on the device solver of the
k-points (``acceleration/Eigensolvers/chebff_spinor.py``), the k-point pools (``chebff_columns.py``) and the reference
solver (``chebff.py``); ``auto`` (the default) does so in the band and nscf stages only (no SCF follows them; the
CHEBFF cycles and the device first solve of ``Eigensolver: chebdav`` alike), on a basis of at least
:data:`LOCKING_FLOOR` entries (rows x columns, :func:`first_solve_locks`).  The test, and so what
the band levels are converged to, is the same; the first solve of an SCF is not locked under ``auto``: the locked
columns stay at the tolerance of the test, which the SCF of a magnetic metal amplified (fcc Co4 with 3x3x3 k-points
went to a state 58 mRy higher at 1e-6, bcc Fe16 with 2x2x2 k-points took 116 steps instead of 34).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from .chebyshev import FilterBlock, subspace_filter_blocks

SWITCH = "PARSEC_FILTER_DEGREE_PLAN"
#: The value without the variable: PARSEC's split.
DEFAULT = "split"
VALUES = ("split", "rate")
#: The lowest degree the rate plan gives a column.
MINIMUM_DEGREE = 4
#: Degrees added to the estimate of every occupied column (ChASE adds about 2 for rounding).
DEGREE_MARGIN = 0
#: The suppression per step that an occupied column keeps at least where PARSEC's split gave it as much (or what the
#: split gave it, where less): where the highest occupied column itself gets less (a metal, a buffer that ends just
#: above the Fermi level), the deeper columns are not lowered to that.
GAIN_FLOOR = 4.0
#: The occupation (of one state, in [0, 1]) from which a level counts as occupied in :func:`occupied_level`.
OCCUPIED_FRACTION = 0.5


def filter_degree_plan_setting() -> str:
    """The value of ``PARSEC_FILTER_DEGREE_PLAN`` (``split`` or ``rate``); any other value is an error.  Read through
    :func:`~parsec_python.fortran_numerics.switch_value`."""

    from ..fortran_numerics import switch_value

    value = switch_value(SWITCH, DEFAULT) or DEFAULT
    if value not in VALUES:
        raise ValueError(f"{SWITCH} must be split or rate, got {value!r}")
    return value


def _host(values: Any) -> np.ndarray:
    get = getattr(values, "get", None)
    if callable(get) and not isinstance(values, np.ndarray):
        values = get()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def occupied_level(eigenvalues: Any, occupations: Any) -> float | None:
    """The highest level whose occupation is at least :data:`OCCUPIED_FRACTION`, over every channel, sector and
    k-point given (one array each, or one array), ``None`` where there is none.

    ``occupations`` are those of one state each (``[0, 1]``, before the weights of spin, k-points or sectors).  Every
    MPI rank that holds the same levels and occupations gets the same value.
    """

    def arrays(values) -> list[np.ndarray]:
        if isinstance(values, (list, tuple)):
            return [_host(item) for item in values]
        array = values
        if hasattr(array, "get") and not isinstance(array, np.ndarray):
            array = array.get()
        array = np.asarray(array, dtype=np.float64)
        if array.dtype == object:
            return [_host(item) for item in array]
        return [array.reshape(-1)]

    levels = arrays(eigenvalues)
    fillings = arrays(occupations)
    if len(levels) != len(fillings):
        return None
    best = None
    for level, filling in zip(levels, fillings):
        count = min(level.size, filling.size)
        if count == 0:
            continue
        chosen = level[:count][filling[:count] >= OCCUPIED_FRACTION]
        chosen = chosen[np.isfinite(chosen)]
        if chosen.size:
            value = float(np.max(chosen))
            best = value if best is None else max(best, value)
    return best


def _rate(level: float, center: float, half_span: float) -> float:
    """``arccosh((c - level)/e)``: the logarithmic gain per degree of a level below the unwanted interval."""

    x = (center - float(level)) / half_span
    if not x > 1.0:
        return 0.0
    return math.acosh(x)


def _degree_for(gain: float, rate: float, cap: int, floor: int) -> int:
    """The lowest degree in ``[floor, cap]`` whose ``cosh(m rate)`` reaches ``gain`` (``cap`` where none does)."""

    if gain <= 1.0:
        return floor
    if not rate > 0.0:
        return cap
    estimate = int(math.ceil(math.acosh(gain) / rate - 1.0e-9)) + DEGREE_MARGIN
    return min(cap, max(floor, estimate))


def rate_plan(
    eigenvalues: Any,
    lower_bound: float,
    upper_bound: float,
    degree: int,
    degree_delta: int,
    block_size: int,
    level: float,
) -> tuple[FilterBlock, ...] | None:
    """The blocks of the ``rate`` plan (module docstring), ``None`` where it keeps PARSEC's split.

    ``eigenvalues`` are the saved Ritz values of the columns (ascending), ``degree`` the later degree of the step
    after PARSEC's spectral-width floor and ``level`` the occupied level of the step before.
    """

    values = _host(eigenvalues)
    count = int(values.size)
    block_size = int(block_size)
    if count < 1 or block_size < 1 or not np.all(np.isfinite(values)):
        return None
    half_span = 0.5 * (float(upper_bound) - float(lower_bound))
    if not half_span > 0.0:
        return None
    center = 0.5 * (float(upper_bound) + float(lower_bound))
    split = np.empty(count, dtype=np.int64)
    for block in subspace_filter_blocks(count, block_size, degree, degree_delta):
        split[block.start : block.stop] = block.degree
    # The occupied columns: at or below the occupied level (the same number as the saved Ritz value of the highest
    # occupied column; the tolerance only absorbs the rounding of a copy).
    edge = float(level) + 1.0e-12 * max(1.0, abs(float(level)))
    occupied = np.flatnonzero(values <= edge)
    if occupied.size == 0:
        return None
    top = int(occupied[-1])
    # The suppression PARSEC's split gives the highest occupied column of this basis.
    top_rate = _rate(values[top], center, half_span)
    frontier = math.cosh(float(split[top]) * top_rate) if top_rate > 0.0 else 1.0
    floor = MINIMUM_DEGREE
    degrees = split.copy()
    for index in occupied[:-1]:
        rate = _rate(values[index], center, half_span)
        if not rate > 0.0:
            continue
        own = math.cosh(float(split[index]) * rate)
        gain = max(frontier, min(GAIN_FLOOR, own))
        own_degree = int(split[index])
        degrees[index] = min(own_degree, _degree_for(gain, rate, own_degree, min(floor, own_degree)))
    blocks: list[FilterBlock] = []
    previous = 0
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        block_degree = max(previous, int(degrees[start:stop].max()))
        blocks.append(FilterBlock(start, stop, block_degree))
        previous = block_degree
    return tuple(blocks)


def later_filter_blocks(
    settings: Any,
    eigenvalues: Any,
    lower_bound: float,
    upper_bound: float,
    degree: int,
    vector_count: int | None = None,
    *,
    ritz_columns: bool = True,
    first_pass: bool = False,
    minimum_run: int = 1,
) -> tuple[FilterBlock, ...]:
    """The memory blocks and degrees of one later SUBSPACE filter of ``settings``
    (:class:`~parsec_python.Eigensolvers.subspace.SubspaceSettings`).

    PARSEC's split unless the settings carry the occupied level of the step before (``occupied_level``, which the SCF
    loops set only under ``PARSEC_FILTER_DEGREE_PLAN=rate``) and the rate plan applies (module docstring).
    ``degree`` is the degree of the step after PARSEC's spectral-width floor; ``vector_count`` the number of columns
    (the saved Ritz values' by default).  ``ritz_columns`` false (a basis handed over as ``X L^-T``,
    ``PARSEC_CUPY_RITZ_HANDOVER=triangular``, whose columns are no Ritz vectors) keeps the split, and so does
    ``first_pass`` (the first SUBSPACE pass after a first solve, ``first_filter`` of the saved state): the monotone
    lower bound of that pass takes the largest Ritz value of a basis that the first solve may have left with more of
    the unwanted spectrum in its columns, which the Rayleigh-Ritz step collects in the top Ritz value; a weaker filter
    of the deeper columns there can raise that value, and the bound never comes down again in the loop.
    ``minimum_run``: a solver that filters the columns of one degree together in chunks (the k-point solvers) gives
    its chunk; consecutive blocks of the plan are then joined to runs of whole blocks up to a chunk at the largest
    degree among them (:func:`_joined`; a spin cell with 3 x 3 x 3 k-points was 11 % slower with the blocks of six
    columns, more groups of fewer columns).
    """

    count = int(_host(eigenvalues).size if vector_count is None else vector_count)
    level = getattr(settings, "occupied_level", None)
    if ritz_columns and not first_pass and level is not None and np.isfinite(level):
        planned = rate_plan(
            eigenvalues, lower_bound, upper_bound, degree, settings.degree_delta, settings.block_size, float(level)
        )
        if planned is not None and planned[-1].stop == count:
            return _joined(planned, int(minimum_run))
    return subspace_filter_blocks(count, settings.block_size, degree, settings.degree_delta)


def _joined(blocks: tuple[FilterBlock, ...], minimum_run: int) -> tuple[FilterBlock, ...]:
    """``blocks`` with consecutive blocks joined to runs of one chunk of ``minimum_run`` columns, every block of a run
    at the largest degree of the run.

    A run takes the blocks up to the last block boundary not beyond the multiple of the chunk its first block reaches
    (a chunk, for blocks narrower than it), so that a run fills its chunks as far as whole blocks do and its filter
    takes no narrow launch of the few columns beyond them (runs of at least a chunk were 66 columns of six-column
    blocks, one launch of 64 and one of 2 columns per step); the last run may be shorter.
    """

    if minimum_run <= 1 or len(blocks) < 2:
        return blocks
    joined: list[FilterBlock] = []
    first = 0
    while first < len(blocks):
        width = blocks[first].stop - blocks[first].start
        limit = minimum_run * max(1, -(-width // minimum_run))
        last = first + 1
        while last < len(blocks) and width + blocks[last].stop - blocks[last].start <= limit:
            width += blocks[last].stop - blocks[last].start
            last += 1
        top = max(block.degree for block in blocks[first:last])
        joined.extend(FilterBlock(block.start, block.stop, top) for block in blocks[first:last])
        first = last
    return tuple(joined)


MERGE_SWITCH = "PARSEC_KPOINT_FILTER_MERGE"
#: The value without the variable: every degree in the same launches.
MERGE_DEFAULT = "auto"


def kpoint_filter_merge_setting() -> str:
    """The value of ``PARSEC_KPOINT_FILTER_MERGE`` (``auto`` or ``off``); any other value is an error.

    ``auto``: the later filter of the k-point solvers (one device, pools) takes the columns of every degree in the
    same launches while they are in the recurrence, each column leaving it after its own degree
    (:func:`parsec_python.acceleration.Eigensolvers.chebff_spinor._filter_merged`); ``off``: one degree group after
    the other, as before (the same polynomial of every column; the same bits where the products of the operator treat
    every column of a block alike, round-off otherwise).
    """

    from ..fortran_numerics import switch_value

    value = switch_value(MERGE_SWITCH, MERGE_DEFAULT) or MERGE_DEFAULT
    if value not in ("auto", "off"):
        raise ValueError(f"{MERGE_SWITCH} must be auto or off, got {value!r}")
    return value


def plan_level(level: float | None) -> dict:
    """The field of :class:`~parsec_python.Eigensolvers.subspace.SubspaceSettings` that carries ``level`` under
    ``PARSEC_FILTER_DEGREE_PLAN=rate``: ``{"occupied_level": level}``, empty under ``split`` or without a level (the
    settings are then those of before)."""

    if level is None or not np.isfinite(level) or filter_degree_plan_setting() != "rate":
        return {}
    return {"occupied_level": float(level)}


LOCKING_SWITCH = "PARSEC_FIRST_SOLVE_LOCKING"
#: The value without the variable: the converged leading columns of a band or nscf stage's basis of at least
#: :data:`LOCKING_FLOOR` entries kept as they are.
LOCKING_DEFAULT = "auto"
LOCKING_VALUES = ("off", "auto", "on")
#: The entries (rows x columns) of a basis from which ``auto`` locks.  The locked columns save filter time where the
#: filter of the basis is bound by its arithmetic, and nothing where it is bound by its launches, whose number does
#: not change (A100, first runs, the first solves of every basis of band stages and k-point SCFs, off -> on:
#: 0.07-0.64 million entries (Ag4, Si8, C7N, the sectors of C64, Fe2, Ni4, the small sectors of a 216-atom diamond)
#: +0.8 to +10 % with two exceptions within the spread, 1.2-15 million (the larger sectors of that diamond, Ag32, Ag4
#: and spin C7N on finer grids, Ni4 with 80 states) -6 to -36 %).
LOCKING_FLOOR = 1_000_000


def first_solve_locking_setting() -> str:
    """The value of ``PARSEC_FIRST_SOLVE_LOCKING`` (``off``, ``auto`` or ``on``); any other value is an error."""

    from ..fortran_numerics import switch_value

    value = switch_value(LOCKING_SWITCH, LOCKING_DEFAULT) or LOCKING_DEFAULT
    if value not in LOCKING_VALUES:
        raise ValueError(f"{LOCKING_SWITCH} must be off, auto or on, got {value!r}")
    return value


def first_solve_locks(working: int, rows: int, settings: Any = None) -> bool:
    """Whether a converged first solve of ``working`` columns of ``rows`` rows (those of the whole operator) under the
    eigensolver ``settings`` locks its converged leading columns: ``on`` always; ``auto`` in a band or nscf stage
    (``settings`` a :class:`~parsec_python.Eigensolvers.eigval.BandStageSettings`, which only those stages use: the
    converged CHEBFF cycles of :class:`~parsec_python.Eigensolvers.eigval.ConvergedFirstSolveSettings` and the device
    first solve of ``Eigensolver: chebdav``) from :data:`LOCKING_FLOOR` entries, not in the first solve of an SCF
    (module docstring); ``off`` never.  The same on every rank of a basis (the rows and columns of the whole basis,
    the settings of the stage)."""

    value = first_solve_locking_setting()
    if value != "auto":
        return value == "on"
    band_stage = bool(getattr(settings, "converge_first_solve", False) or getattr(settings, "band_stage", False))
    return band_stage and int(working) * int(rows) >= LOCKING_FLOOR


def converged_solve_degrees(residuals: Any, tolerance: float, working: int, degree: int) -> np.ndarray | None:
    """The degree of every column in the next cycle of a converged first solve (``PARSEC_FIRST_SOLVE_LOCKING``,
    :func:`first_solve_locks`).

    ``residuals`` are the norms ``||H x - e x||`` of the leading (requested) Ritz pairs measured after the cycle,
    ``tolerance`` the absolute residual of the convergence test, ``working`` the number of columns and ``degree``
    the degree of the cycles.  The leading requested columns within the tolerance, up to the first one above it, take
    0 (locked: they stay as they are, and keep their place in the orthonormalization and the Rayleigh-Ritz step of the
    cycle), every other column ``degree``.  ``None`` where the first column is not within the tolerance.

    ChASE (Winkelmann, Springer, Di Napoli, ACM TOMS 45(2), 21 (2019), Algorithms 1 and 5) locks the converged
    vectors and also lowers the degree of the others to ``ceil(ln(r/tol)/kappa)`` plus about 2.  On the cycles of a
    converged first solve (a 3-D Laplacian with wells, 40-120 states) that estimate plus 2 took 2-5 cycles more than
    the full degree, plus 5 up to one more, and saved little beyond the locking, which saved 40-57 % of the filtered
    columns at the cycles of the full filter; the lowered degrees are not taken.  Locking every converged column
    instead of the converged leading ones locked 285 / 357 / 1051 columns against 283 / 355 / 1043 there, but cut the
    filter of the k-point solvers, which filter runs of columns in chunks, into narrower launches (small band stages
    on A100 3-11 % slower): the lowest levels converge first, so the leading run holds nearly all of them, as in
    CHEBDAV's locking of a contiguous prefix.
    """

    norms = _host(residuals)
    count = min(int(norms.size), int(working))
    if count < 1 or not tolerance > 0.0:
        return None
    passed = np.isfinite(norms[:count]) & (norms[:count] <= tolerance)
    leading = int(np.argmin(passed)) if not np.all(passed) else count
    if leading == 0:
        return None
    degrees = np.full(int(working), int(degree), dtype=np.int64)
    degrees[:leading] = 0
    return degrees


def degree_runs(degrees: Any) -> list[tuple[int, int, int]]:
    """The maximal runs ``(start, stop, degree)`` of equal degrees of the columns, in order."""

    values = np.asarray(degrees, dtype=np.int64).reshape(-1)
    runs: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, values.size + 1):
        if index == values.size or values[index] != values[start]:
            runs.append((start, index, int(values[start])))
            start = index
    return runs


def column_work(blocks: Iterable[FilterBlock]) -> int:
    """Column applications of the operator that a filter of ``blocks`` makes."""

    return int(sum((block.stop - block.start) * block.degree for block in blocks))


__all__ = [
    "DEFAULT",
    "DEGREE_MARGIN",
    "GAIN_FLOOR",
    "LOCKING_DEFAULT",
    "LOCKING_FLOOR",
    "LOCKING_SWITCH",
    "LOCKING_VALUES",
    "MERGE_DEFAULT",
    "MERGE_SWITCH",
    "converged_solve_degrees",
    "degree_runs",
    "first_solve_locking_setting",
    "first_solve_locks",
    "kpoint_filter_merge_setting",
    "MINIMUM_DEGREE",
    "OCCUPIED_FRACTION",
    "SWITCH",
    "VALUES",
    "column_work",
    "filter_degree_plan_setting",
    "later_filter_blocks",
    "occupied_level",
    "plan_level",
    "rate_plan",
]
