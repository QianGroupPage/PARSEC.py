"""CuPy implementation of PARSEC's fixed-cycle first CHEBFF solve."""

from __future__ import annotations

import os

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from parsec_python.Eigensolvers.chebff import ChebFFCycle, ChebFFSettings
from ..backends.cupy import device_stage, require_cupy
from .chebyshev import chebff_filter
from .handover import first_cycle_condition_limit
from .irrep_projection import orthonormal_in_unit
from .lapack_random import LapackRandom, device_random_requested
from .orthogonalize import orthonormalize_complete_subspace
from .rayleigh_ritz import (
    DeviceRayleighRitzResult,
    GeneralizedRitzStabilityError,
    generalized_rayleigh_ritz,
    generalized_ritz_requested,
    rayleigh_ritz,
    ritz_route_rows,
    streaming_ritz_requested,
)
from .sector_growth import SavedColumns, place_saved_columns
from .spectral_bounds import LanczosBoundResult, lanczos_upper_bound


def _generalized_cycles_requested() -> bool:
    """Whether CHEBFF cycles may use the audited non-orthogonal Ritz solve (``PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ``).

    ``1`` (``on``, ``true``; the default since 2026-11-28, also unset or empty): a cycle of a basis on one device
    solves the Rayleigh-Ritz of its filtered basis, with the audits of :func:`.rayleigh_ritz.generalized_rayleigh_ritz`
    and the QR of before for a cycle they refuse (the first, of a random start, as a rule).  ``0`` (``off``,
    ``false``): every cycle orthonormalizes first, the former default, bit for bit.  A basis that several devices
    share takes the generalized solve in every cycle either way (:mod:`.distributed_state`).
    """

    value = os.environ.get("PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ", "1").strip().lower() or "1"
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ must be on or off")
    return value in {"1", "on", "true"}


@dataclass(frozen=True)
class DeviceChebFFState:
    """Complete buffered first-solve state; arrays remain on the GPU."""

    operator_dimension: int
    wanted_states: int
    eigenvalues: Any
    vectors: Any
    filter_lower_bound: float
    spectral_upper_bound: float
    smallest_ritz_value: float


@dataclass(frozen=True)
class DeviceChebFFResult:
    eigenvalues: Any
    vectors: Any
    state: DeviceChebFFState
    lanczos_bound: LanczosBoundResult
    cycles: tuple[ChebFFCycle, ...]
    last_rayleigh_ritz: DeviceRayleighRitzResult
    # What the Ritz step of each cycle handed over where a hand-over was
    # asked for (PARSEC_CUPY_RITZ_HANDOVER): plain records, else empty.
    handover_cycles: tuple = ()
    # Whether the trial basis was the pseudo-atomic start (PARSEC_ATOMIC_START): a growth of the sector before any
    # later pass then takes the start again (CuPyEigvalSolver.allow_atomic_regrow).
    atomic_filled: bool = False


def atomic_fallback(operator: Any, reason: str) -> None:
    """Count a first solve whose atomic start :func:`atomic_start_worse` refused: it starts again from random vectors."""

    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_fallbacks"):
        stats.atomic_start_fallbacks += 1
    try:
        operator.atomic_start_fallback = str(reason)
    except AttributeError:
        pass


def atomic_growth_random(operator: Any) -> None:
    """Count a growth of a first solve from the start that found neither the start of its larger count nor the
    columns kept for it: it starts from random vectors (``parsec.out`` says how often)."""

    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_growth_random"):
        stats.atomic_start_growth_random += 1


def first_solve_modes(handover: str, cycles: int) -> tuple[str, ...]:
    """What the Ritz step of each CHEBFF cycle is asked to hand over.

    ``rotation`` everywhere under that policy.  Under ``triangular`` the
    first cycle hands on its filtered columns (``values``, guarded by
    :func:`handover.first_cycle_condition_limit`), the cycles before the
    last ``X L^-T`` (``factor``), and the last one rotates: the first solve
    ends with Ritz vectors.
    """

    cycles = int(cycles)
    if handover != "triangular":
        return ("rotation",) * cycles
    return tuple(
        "rotation" if number == cycles else "values" if number == 1 else "factor"
        for number in range(1, cycles + 1)
    )


def _initial_filter_lower_bound(lowest: float, upper: float) -> float:
    return (2.0 * lowest + upper) / 3.0


def _updated_filter_bounds(
    lower: float,
    upper: float,
    smallest_ritz: float,
    largest_ritz: float,
) -> tuple[float, float]:
    if largest_ritz >= upper:
        new_upper = largest_ritz + 0.5 * (largest_ritz - upper) + 1.0
        new_lower = min(lower, (3.0 * lower + new_upper) / 4.0)
        return float(new_lower), float(new_upper)
    new_lower = min(
        largest_ritz + 0.001 * (upper - smallest_ritz),
        largest_ritz + 0.05 * abs(largest_ritz),
    )
    return float(new_lower), float(upper)


class NoAtomicStart(RuntimeError):
    """A first solve of ``run_chebff(..., atomic_only=True)`` that the pseudo-atomic start does not fill: the caller
    runs its CHEBDAV instead (``PARSEC_DEFAULT_FIRST_SOLVE=auto``).  Raised before any random column is drawn."""


def run_chebff(
    operator: Any,
    wanted_states: int,
    *,
    settings: ChebFFSettings = ChebFFSettings(),
    spectral_bound: LanczosBoundResult | None = None,
    handover: str = "rotation",
    start_columns: SavedColumns | None = None,
    atomic_start: bool = True,
    atomic_only: bool = False,
) -> DeviceChebFFResult:
    """Build the initial buffered eigensubspace without host round trips.

    The initial trial basis retains PARSEC's DLARNV stream. With
    ``PARSEC_CUPY_DEVICE_RANDOM=1`` the identical sequence is generated directly
    on the GPU; otherwise it is generated on the host and uploaded as float64.

    ``handover="triangular"`` gives the cycles the modes of
    :func:`first_solve_modes`; a cycle on the QR route rotates.

    ``start_columns``, for a sector that grows during the SCF
    (:mod:`sector_growth`), replaces the leading columns of the trial basis.
    ``atomic_start``: the operator's pseudo-atomic start where
    ``PARSEC_ATOMIC_START`` asks for one (:mod:`atomic_start`) and the solver
    has not used it (``operator.atomic_start_blocked``): its Ritz vectors (with
    5 % of a device random column) are the trial basis where they fill it (the
    random stream is not drawn then), their Ritz values set the first window,
    and the cycles are those of ``PARSEC_ATOMIC_START_CYCLES``, one more of
    ``FF_MaxIter`` while the values still move (``atomic_values_moving``).
    A start that :func:`atomic_start_worse` finds clearly worse (before the
    first cycle and after the last) is dropped, and the solve runs again from
    the random vectors of ``atomic_start=False``, bit for bit.

    ``atomic_only``: a solve that the atomic start does not fill (no start, a start
    refused, one dropped as worse) raises :class:`NoAtomicStart` instead of starting
    from random vectors (``PARSEC_DEFAULT_FIRST_SOLVE=auto``: CHEBDAV then).
    """

    from parsec_python.Eigensolvers.atomic_start import AtomicStartWorse

    reason = None
    try:
        return _run_chebff(
            operator, wanted_states, settings=settings, spectral_bound=spectral_bound, handover=handover,
            start_columns=start_columns, atomic_start=atomic_start, atomic_only=atomic_only,
        )
    except AtomicStartWorse as error:
        reason = str(error)
    # (outside the handler: its traceback would keep the arrays of the refused start)
    atomic_fallback(operator, reason)
    if atomic_only:
        raise NoAtomicStart(reason)
    return _run_chebff(
        operator, wanted_states, settings=settings, spectral_bound=spectral_bound, handover=handover,
        start_columns=start_columns, atomic_start=False,
    )


def _run_chebff(
    operator: Any,
    wanted_states: int,
    *,
    settings: ChebFFSettings,
    spectral_bound: LanczosBoundResult | None,
    handover: str,
    start_columns: SavedColumns | None,
    atomic_start: bool,
    atomic_only: bool = False,
) -> DeviceChebFFResult:
    cp, _ = require_cupy()
    dimension = int(operator.shape[0])
    if tuple(operator.shape) != (dimension, dimension):
        raise ValueError("operator must be square")
    wanted_states = int(wanted_states)
    if not 1 <= wanted_states <= dimension:
        raise ValueError("wanted_states is outside the operator dimension")

    basis_generator = LapackRandom(settings.basis_seed)
    atomic = None
    # (a growth of a first solve from the start: the start of the larger count, else the columns kept for it)
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    if atomic_start and (start_columns is None or regrow):
        # PARSEC_ATOMIC_START: the trial basis from the pseudo-atomic orbitals where they fill it
        # (Eigensolvers/atomic_start.py), without PARSEC's random stream, whatever the cycles orthonormalize by (QR or
        # the generalized Ritz solve of PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ=1; auto's guards in operator_atomic_start)
        from .atomic_start import operator_atomic_start

        atomic = operator_atomic_start(operator, wanted_states)
    if regrow and atomic is None and start_columns is None:
        atomic_growth_random(operator)
    if atomic_only and (atomic is None or getattr(atomic, "partial", False)):
        # (no start fills this first solve, or one fills only part of it beside random columns: CHEBDAV in its place,
        # PARSEC_DEFAULT_FIRST_SOLVE=auto)
        if atomic is not None:
            atomic.release()
        raise NoAtomicStart("no pseudo-atomic start" if atomic is None else "a start of part of the basis")
    # (a start of fewer columns than the basis: they lead the random columns, and the solve runs as from random)
    partial = atomic if atomic is not None and getattr(atomic, "partial", False) else None
    if partial is not None:
        atomic = None
        stats = getattr(operator, "timing_stats", None)
        if stats is not None and hasattr(stats, "atomic_start_partial"):
            stats.atomic_start_partial += 1
    if atomic is not None:
        start_columns = None
        vectors = cp.empty((dimension, wanted_states), dtype=cp.float64, order="F")
        atomic.write_into(vectors, 0, settings.random_seed)
        # (the start's arrays and the chunks of its columns back to the device before the filter allocates)
        atomic.release()
    elif device_random_requested():
        vectors = basis_generator.device_uniform_minus_1_1(
            (dimension, wanted_states), column_major=True
        )
        stats = getattr(operator, "timing_stats", None)
        if stats is not None:
            stats.initial_random_device_values += dimension * wanted_states
    else:
        host_trial = basis_generator.uniform_minus_1_1(
            (dimension, wanted_states), column_major=True
        )
        vectors = cp.asarray(host_trial, dtype=cp.float64, order="F")
        del host_trial
    if partial is not None:
        partial.write_into(vectors[:, : int(partial.count)], 0, settings.random_seed)
        partial.release()
    seeded = atomic is not None or partial is not None
    del partial
    if start_columns is not None:
        place_saved_columns(vectors, start_columns)

    if spectral_bound is None:
        from parsec_python.Eigensolvers.spectral_bounds import bound_request

        bound_generator = np.random.default_rng(settings.random_seed)
        rule, steps = bound_request(settings)
        bound = lanczos_upper_bound(
            operator, steps=steps, rng=bound_generator, rule=rule
        )
    else:
        bound = spectral_bound
    upper_bound = float(bound.upper_bound)
    smallest_ritz = float(bound.lower_bound)
    lower_bound = _initial_filter_lower_bound(smallest_ritz, upper_bound)
    filled = atomic is not None
    previous_values = None if atomic is None else np.asarray(atomic.values)
    from parsec_python.Eigensolvers.atomic_start import (
        AtomicStartWorse,
        atomic_first_cycles,
        atomic_start_worse,
        atomic_values_moving,
    )

    start_values = previous_values
    if filled:
        # The Ritz values of the atomic start, which fills the basis, set the first window as a cycle's would.
        smallest_ritz = float(atomic.values[0])
        lower_bound, upper_bound = _updated_filter_bounds(
            lower_bound, upper_bound, smallest_ritz, float(atomic.values[-1])
        )
        refusal = atomic_start_worse(start_values, float(bound.lower_bound), lower_bound, upper_bound)
        if refusal is not None:
            del vectors, atomic
            raise AtomicStartWorse(refusal)
    del atomic
    # PARSEC_ATOMIC_START_CYCLES: fewer cycles where the atomic start fills the basis, one more of the input's while
    # its values still move (atomic_values_moving); the triangular hand-over plans its cycles ahead and keeps the
    # input's
    extendable = filled and handover == "rotation"
    filter_cycles = atomic_first_cycles(settings.filter_cycles, extendable)
    records: list[ChebFFCycle] = []
    last_ritz: DeviceRayleighRitzResult | None = None
    generalized = _generalized_cycles_requested()
    modes = first_solve_modes(handover, filter_cycles)
    handover_cycles: list[dict] = []

    cycle_number = 0
    while cycle_number < filter_cycles:
        cycle_number += 1
        lower_in = lower_bound
        upper_in = upper_bound
        last_ritz = None
        asked = modes[cycle_number - 1] if cycle_number <= len(modes) else "rotation"
        note = None
        with device_stage(operator, "initial_filter_seconds"):
            vectors = chebff_filter(
                operator,
                vectors,
                degree=settings.polynomial_degree,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                reference_eigenvalue=smallest_ritz,
                block_size=settings.block_size,
                reset_recurrence_per_block=settings.reset_recurrence_per_block,
                # This loop owns ``vectors``; filter it in place when asked
                # to keep a single tall array.
                out=vectors if streaming_ritz_requested(operator) else None,
            )
        if generalized and generalized_ritz_requested(
            ritz_route_rows(operator, int(vectors.shape[0])), int(vectors.shape[1])
        ):
            # Opt-in: solve Rayleigh--Ritz directly in the filtered basis, as
            # later SUBSPACE passes do.  For large sectors the tall QR below
            # is about two thirds of the whole first solve, while the Gram
            # products run at GEMM speed.  The overlap-condition, Cholesky
            # and coefficient audits are unchanged.  A failed audit leaves the
            # filtered basis intact and this cycle uses QR; the filtered
            # random start is the worst-conditioned basis, so later cycles
            # may try again.
            try:
                with device_stage(operator, "initial_projection_seconds"):
                    last_ritz = generalized_rayleigh_ritz(
                        operator,
                        vectors,
                        compute_residuals=False,
                        consume_basis=True,
                        handover=asked,
                        values_condition_limit=(
                            first_cycle_condition_limit() if asked == "values" else 0.0
                        ),
                    )
                # Do not hold a second tall buffer through the next filter.
                last_ritz = replace(last_ritz, workspace=None)
            except GeneralizedRitzStabilityError:
                last_ritz = None
                note = "QR fallback"
        elif handover != "rotation":
            note = "QR cycles"
        if last_ritz is None:
            # CHEBFF orthogonalizes the complete filtered trial space.  Route
            # it through the same size-adaptive implementation as later
            # SUBSPACE iterations: small problems retain PARSEC's selective
            # MGS, moderate GPU problems use one blocked QR, and
            # multi-gigabyte tall bases use memory-bounded TSQR.  All three
            # construct the same FP64 column span.  A unit of irreducible
            # representations keeps its basis in their range (columns drawn
            # for dependent ones, or the rounding of nearly dependent ones,
            # projected back: irrep_projection.orthonormal_in_unit).
            with device_stage(operator, "initial_orthogonalization_seconds"):
                vectors = orthonormal_in_unit(
                    operator,
                    orthonormalize_complete_subspace(vectors, rng=basis_generator),
                    basis_generator,
                )
            # CHEBFF uses only eigenvalues and rotated vectors.  Forming
            # ``(H Q) C - (Q C) Lambda`` here is both absent from PARSEC's
            # CHEBFF control flow and an unnecessary grid-by-state GPU
            # operation.
            with device_stage(operator, "initial_projection_seconds"):
                last_ritz = rayleigh_ritz(operator, vectors, compute_residuals=False)
        eigenvalues = last_ritz.eigenvalues
        vectors = last_ritz.wavefunctions
        if handover != "rotation":
            step = last_ritz.handover
            summary = (
                step.summary()
                if step is not None
                else dict(mode="rotation", condition=None, note=None, band=None, product=None)
            )
            if note is not None:
                summary["note"] = note
            elif asked == "rotation" and summary["note"] is None:
                summary["note"] = "last cycle"
            handover_cycles.append(summary)
        if eigenvalues.shape != (wanted_states,):
            raise RuntimeError("Rayleigh--Ritz changed the working state count")
        if extendable:
            current_values = cp.asnumpy(eigenvalues)
            if cycle_number == filter_cycles < settings.filter_cycles:
                if atomic_values_moving(previous_values, current_values):
                    filter_cycles += 1
            previous_values = current_values
        smallest_ritz = float(eigenvalues[0].item())
        largest_ritz = float(eigenvalues[-1].item())
        lower_bound, upper_bound = _updated_filter_bounds(
            lower_bound,
            upper_bound,
            smallest_ritz,
            largest_ritz,
        )
        records.append(
            ChebFFCycle(
                number=cycle_number,
                lower_bound_in=float(lower_in),
                upper_bound_in=float(upper_in),
                lower_bound_out=float(lower_bound),
                upper_bound_out=float(upper_bound),
                smallest_ritz_value=smallest_ritz,
                largest_ritz_value=largest_ritz,
            )
        )

    assert last_ritz is not None
    if filled:
        refusal = atomic_start_worse(
            start_values, float(bound.lower_bound), lower_bound, upper_bound, cp.asnumpy(last_ritz.eigenvalues)
        )
        if refusal is not None:
            del vectors, last_ritz, eigenvalues
            raise AtomicStartWorse(refusal)
    state = DeviceChebFFState(
        operator_dimension=dimension,
        wanted_states=wanted_states,
        eigenvalues=last_ritz.eigenvalues,
        vectors=vectors,
        filter_lower_bound=lower_bound,
        spectral_upper_bound=upper_bound,
        smallest_ritz_value=smallest_ritz,
    )
    return DeviceChebFFResult(
        eigenvalues=last_ritz.eigenvalues,
        vectors=vectors,
        state=state,
        lanczos_bound=bound,
        cycles=tuple(records),
        last_rayleigh_ritz=last_ritz,
        handover_cycles=tuple(handover_cycles),
        atomic_filled=seeded,
    )


__all__ = [
    "ChebFFCycle",
    "ChebFFSettings",
    "DeviceChebFFResult",
    "DeviceChebFFState",
    "first_solve_modes",
    "run_chebff",
]
