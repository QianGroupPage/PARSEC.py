"""Stateful CuPy first-solver-to-SUBSPACE eigensolver policy."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import os
from time import perf_counter
from typing import Any, Literal

import numpy as np

from parsec_python.Eigensolvers.eigval import EigvalSettings

from ..backends.cupy import (
    CuPyHamiltonian,
    CuPyTimingStats,
    require_cupy,
    resolve_device_stages,
    synchronized_call,
)
from .chebdav import DeviceChebDavResult, run_chebdav
from .chebff import DeviceChebFFResult, NoAtomicStart, run_chebff
from .distributed_state import (
    DistributedBasis,
    run_distributed_chebff,
    run_distributed_subspace,
    sector_device_group,
)
from .handover import ritz_handover_policy
from .sector_growth import SavedColumns, host_bytes, host_room, saved_columns, staged_on_every_rank
from .subspace import (
    DeviceSubspaceResult,
    DeviceSubspaceState,
    as_ritz_state,
    run_subspace_filter,
)
from .spectral_bounds import LanczosBoundResult, lanczos_upper_bound
from .spill_buffers import SpillBuffer, copies_directly


SolverPath = Literal["chebff", "chebdav", "subspace", "arpack"]

# Eigensolver: arpack on the device (.arpack); DIAGLA stays on the reference
# solver (see the accelerated CLI).
DEVICE_ITERATIVE_SOLVERS = frozenset({"arpack"})


@dataclass(frozen=True)
class CuPyEigvalDeviceState:
    """Complete device state retained privately between public solves."""

    operator_dimension: int
    requested_states: int
    working_states: int
    initial_method: str
    subspace: DeviceSubspaceState
    solves_completed: int
    # ARPACK: the LAPACK seed of dgetv0 after the last start vector, which the
    # next solve continues (None for the other solvers).
    start_seed: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class CuPyEigvalResult:
    """Host view of requested states returned to SCF/modular callers."""

    eigenvalues: np.ndarray
    vectors: Any
    residual_norms: np.ndarray | None
    state: CuPyEigvalDeviceState
    solver_path: SolverPath
    restarted: bool
    restart_reason: str | None
    requested_states: int
    working_states: int
    solve_seconds: float
    # What the Chebyshev recurrence of this solve ran in: ``float32`` for a
    # later pass that took the opt-in FP32 filter, ``float64`` otherwise.
    filter_precision: str = "float64"
    # The hand-over that the saved state holds (PARSEC_CUPY_RITZ_HANDOVER):
    # the record that makes Ritz vectors of the columns ``vectors`` views,
    # None where they are Ritz vectors.  It holds a device array, so the
    # results that MPI sends carry None here.
    handover: Any | None = None
    # What the Ritz steps of this solve handed over, as plain data that MPI
    # may send: ``path``, ``steps`` (mode, condition, note, band, product of
    # each step) and ``holds`` (whether the state now holds a hand-over).
    # None where no hand-over was asked for.
    handover_step: dict | None = None
    # ``(nec, maxmvs)`` of an ARPACK solve, as eigval.F90 reports them; None
    # for the other solvers.
    iterative_counts: tuple[int, int] | None = None

    @property
    def wavefunctions(self) -> np.ndarray:
        """Alias matching the physical name used by the SCF result model."""

        return self.vectors


def _reject_unsupported_settings(settings: EigvalSettings) -> None:
    if settings.initial_method in DEVICE_ITERATIVE_SOLVERS:
        return
    if settings.initial_method not in {"chebff", "chebdav"}:
        raise ValueError("CuPy initial_method must be 'chebff' or 'chebdav'")


def spill_download_order() -> str:
    """The order that the download of a spilled basis asks of ``cupy.asnumpy``.

    ``PARSEC_CUPY_SPILL_DOWNLOAD_ORDER``: ``A``, the default, takes the
    array in the order it has; ``C`` asks for C order, which is what the
    download asked before by naming none.  The basis of a sector is
    Fortran-ordered.  Asked for C order, CuPy first makes a C-ordered copy
    of it on its device, a second array of its size, and the host array it
    returns is copied once more into Fortran order: a spill then needs twice
    the basis on the device and cannot move one above half of it.  With
    ``A`` no array is taken on the device and none is copied on the host,
    and the host array is the same to the last bit.  A C-ordered array is
    downloaded as before under either value.

    This is the download of ``PARSEC_CUPY_SPILL_BUFFERS=fresh``.  With the
    host buffers of a spill, the default, a Fortran-ordered basis is
    written into its buffer by one copy whatever this says
    (:meth:`spill_buffers.SpillBuffer.download`), and the order is read only
    for vectors of another layout, so ``C`` is the former download only
    with ``fresh`` beside it.
    """

    order = os.environ.get("PARSEC_CUPY_SPILL_DOWNLOAD_ORDER", "A").strip().upper()
    if order not in {"A", "C"}:
        raise ValueError("PARSEC_CUPY_SPILL_DOWNLOAD_ORDER must be A or C")
    return order


class CuPyEigvalSolver:
    """GPU-resident first/later SCF eigensolver.

    Construct from host static operators, then call :meth:`solve` once per SCF
    iteration.  Between calls, :meth:`update_local_potential` uploads only the
    new length-``N`` local field.  The buffered ``N x (states + safety)`` Ritz
    subspace remains in :attr:`device_state`; only the requested eigenpairs are
    downloaded in each returned :class:`CuPyEigvalResult`.
    """

    def __init__(
        self,
        negative_laplacian: Any,
        effective_potential: Any | None = None,
        nonlocal_operator: Any | None = None,
        *,
        settings: EigvalSettings = EigvalSettings(),
        timing_stats: CuPyTimingStats | None = None,
        retain_vectors_on_device: bool = False,
        compute_subspace_residuals: bool = True,
        handover_capable: bool = False,
    ) -> None:
        _reject_unsupported_settings(settings)
        # (where the random trial basis is drawn, PARSEC_CUPY_DEVICE_RANDOM, whether filters record graphs,
        # PARSEC_CUPY_FILTER_GRAPHS, and the placement of the sectors of one process, PARSEC_CUPY_SECTOR_POOL_MIN_GAIN,
        # read wherever a GPU solver is made: a wrong value stops the run here, before the SCF)
        from .filter_graph import filter_graphs_setting
        from .lapack_random import device_random_requested
        from .process_pool import process_pool_min_gain

        device_random_requested()
        filter_graphs_setting()
        process_pool_min_gain()
        self.settings = settings
        self.retain_vectors_on_device = bool(retain_vectors_on_device)
        self.compute_subspace_residuals = bool(compute_subspace_residuals)
        # Whether the Ritz steps of this solver may hand over X L^-T
        # (PARSEC_CUPY_RITZ_HANDOVER): the solvers of symmetry sectors, whose
        # density and forces know the hand-over.  The full grid and spin
        # keep the rotation.
        self.handover_capable = bool(handover_capable)
        self._handover_disabled = False
        # Of this solver: Ritz-vector rotations that ensure_ritz_vectors
        # formed, trims that a later pass carries out, and whether a density
        # turned the hand-over off (see RitzHandover.disable).
        self.handover_record = dict(ensure_rotations=0, deferred_trims=0, disabled=False)
        self.timing_stats = timing_stats or CuPyTimingStats()
        if isinstance(negative_laplacian, CuPyHamiltonian):
            if effective_potential is not None or nonlocal_operator is not None:
                raise ValueError(
                    "a prebuilt CuPyHamiltonian cannot be combined with host terms"
                )
            self.operator = negative_laplacian
            # Keep one shared timing record even for a caller-built operator.
            self.timing_stats = self.operator.timing_stats
        else:
            if effective_potential is None:
                raise ValueError("effective_potential is required with a host Laplacian")
            self.operator = CuPyHamiltonian(
                negative_laplacian,
                effective_potential,
                nonlocal_operator,
                timing_stats=self.timing_stats,
            )
        self._state: CuPyEigvalDeviceState | None = None
        # The saved columns that the next first solve starts from (stage_growth_start).
        self._growth_start: SavedColumns | None = None
        self._growth_solves = 0
        # Growths of this solver: from the saved vectors, and from random vectors because the host had no room,
        # staging failed on this rank, or another rank of a shared basis could not stage.
        self.growth_record = dict(saved=0, no_room=0, failed=0, other_rank=0)

    @classmethod
    def from_reference_hamiltonian(
        cls,
        hamiltonian: Any,
        *,
        settings: EigvalSettings = EigvalSettings(),
        timing_stats: CuPyTimingStats | None = None,
    ) -> "CuPyEigvalSolver":
        """Upload a ``parsec_python.KohnShamHamiltonian`` once."""

        return cls(
            hamiltonian.negative_laplacian,
            hamiltonian.effective_potential,
            hamiltonian.nonlocal_operator,
            settings=settings,
            timing_stats=timing_stats,
        )

    @property
    def device_state(self) -> CuPyEigvalDeviceState | None:
        """Expose state for diagnostics without converting its CuPy arrays."""

        return self._state

    def reset(self) -> None:
        """Discard the reusable GPU eigensubspace."""

        self._state = None
        self._growth_start = None
        self._growth_solves = 0
        self._keep_first_vectors = False

    def allow_atomic_regrow(self, count: int | None = None) -> bool:
        """Let the next first solve take the pseudo-atomic start again (``PARSEC_ATOMIC_START``), where the saved
        state is that of a first solve from the start and no later pass followed it.

        The symmetry solver asks this before a sector grows in the spectral bracket (``_ensure_spectral_bracket``,
        and ``_run_one_sector`` on the rank that solves it): the growth of a first solve is part of that solve.
        Without it the grown sector started from random vectors (its start spent, and its vectors, which no later
        pass refined, not kept), and its levels, far above those of the
        start, raised the cutoff of the bracket, so that the other sectors grew from random vectors as well: a
        nanodiamond of 663 atoms whose structure was shifted off the centre of its grid (four abelian sectors, the
        first of which held 284 of the 1020 pairs instead of the 262 states it was given) began from the first
        density of random vectors.  The start of the larger count slices the Ritz pairs that the gate staged for the
        sector (``kept_count`` of the operator's source); where they, or the functions of the sector (``usable``), are
        fewer than ``count``, the growth starts instead from the vectors of this first solve and new random columns
        (:meth:`stage_growth_start`, ``PARSEC_CUPY_SECTOR_WARM_GROWTH``): they hold the levels of the start.  Without
        staged pairs (a start that the gate did not form) it is asked for both, and the saved vectors serve where the
        rebuilt start does not fill the basis.  Returns whether the start is allowed again.
        """

        state = self._state
        if state is None or int(state.solves_completed) != 1 or not getattr(self, "_atomic_first", False):
            return False
        source = getattr(self.operator, "atomic_start", None)
        kept = getattr(source, "kept_count", None)
        kept = kept() if callable(kept) else None
        usable = getattr(source, "usable", None)
        usable = usable() if callable(usable) else None
        if count is not None:
            if kept is not None:
                if int(kept) < int(count):
                    self._keep_first_vectors = True
                    return False
            elif usable is not None and int(usable) < int(count):
                self._keep_first_vectors = True
                return False
            else:
                self._keep_first_vectors = True
        try:
            self.operator.atomic_start_regrow = True
        except AttributeError:
            return False
        self._atomic_start_spent = False
        return True

    def stage_growth_start(self, requested_states: int, settings: EigvalSettings | None = None) -> bool:
        """Move the saved vectors to the host for the first solve of a larger count, and drop the saved state.

        For a sector that grows during the SCF (:mod:`sector_growth`): the
        next :meth:`solve` starts from these columns and new random ones.
        The device then holds no more than for a first solve from random
        vectors.  Only for a CHEBFF first solve (``settings``, else those of
        the solver) and vectors that a later pass refined.  Where the host has
        no room for them, the copy fails, or another MPI rank that shares the
        basis could not stage its columns, the sector starts from random
        vectors as before; the ranks of a shared basis agree on that before
        any of them solves.  Returns whether the next solve starts from the
        saved vectors.
        """

        if settings is not None:
            self.update_settings(settings)
        state = self._state
        self._growth_start = None
        self._growth_solves = 0
        self._state = None
        # (the vectors of a first solve from the pseudo-atomic start, whose functions cannot fill the larger basis:
        # allow_atomic_regrow)
        keep_first = bool(getattr(self, "_keep_first_vectors", False))
        self._keep_first_vectors = False
        if (
            state is None
            or (state.solves_completed < 2 and not keep_first)
            or self.settings.initial_method != "chebff"
        ):
            return False
        solves = int(state.solves_completed)
        record = getattr(self, "growth_record", None)
        if record is None:
            record = self.growth_record = dict(saved=0, no_room=0, failed=0, other_rank=0)
        vectors = state.subspace.vectors
        keep = min(int(vectors.shape[1]), self._working_state_count(int(requested_states)))
        saved = None
        with host_room(host_bytes(vectors, keep)) as fits:
            if not fits:
                record["no_room"] += 1
            else:
                try:
                    saved = saved_columns(vectors, keep)
                except Exception:  # noqa: BLE001 - any failure of the copy falls back to random vectors
                    saved = None
                    record["failed"] += 1
        if not staged_on_every_rank(vectors, saved is not None):
            if saved is not None:
                record["other_rank"] += 1
            saved = None
        del state, vectors
        if saved is None:
            return False
        record["saved"] += 1
        self._growth_start = saved
        self._growth_solves = solves
        return True

    def _handover(self) -> str:
        """What the Ritz steps of the next solve are asked to hand over: ``rotation`` or ``triangular``."""

        # Read with defaults: a solver made without its constructor, as some
        # tests make one, is not capable and keeps the rotation.
        if not getattr(self, "handover_capable", False) or getattr(self, "_handover_disabled", False):
            return "rotation"
        return ritz_handover_policy()

    def ensure_ritz_vectors(self) -> bool:
        """Rotate a hand-over basis into its Ritz vectors in place, once; True if it did.

        The one place where a full rotation is formed outside a pass (see
        :class:`handover.RitzHandover`): for the export of the orbitals and
        what reads them.  The memory of the saved basis is rotated, which
        the views of the results of the last solve read too, and the record
        is marked rotated; a trim that was pending is then the view of the
        leading columns.  A basis on the device is rotated tile by tile in
        place, one spilled to the host a tile of rows at a time through the
        device.  A basis that several devices share holds the hand-over
        outside a pass, which nothing needs to rotate; it is refused.
        """

        state = self._state
        if state is None or getattr(state.subspace, "handover", None) is None:
            return False
        saved = state.subspace
        record = saved.handover
        if record.rotated:
            self._state = replace(state, subspace=as_ritz_state(saved))
            return False
        if hasattr(saved.vectors, "group"):
            raise RuntimeError(
                "a shared sector basis holds the triangular hand-over and forms no Ritz "
                "vectors outside a pass; run with PARSEC_CUPY_RITZ_HANDOVER=rotation"
            )
        from .rayleigh_ritz import _rotate_in_place

        cp, _ = require_cupy()
        with cp.cuda.Device(record.device):
            coefficients = cp.asarray(record.coefficients, dtype=cp.float64)
            if record.rows is not None:
                coefficients = coefficients[cp.asarray(record.rows)]
            vectors = saved.vectors
            if isinstance(vectors, np.ndarray):
                # Rows of all columns through the device, back into the
                # same host array, which the results of the solve view.
                rows, columns = map(int, vectors.shape)
                tile = max(1, min(rows, (1 << 30) // max(1, 8 * columns)))
                for start in range(0, rows, tile):
                    stop = min(rows, start + tile)
                    block = cp.asarray(vectors[start:stop, :], dtype=cp.float64)
                    vectors[start:stop, :] = cp.asnumpy(block @ coefficients)
            else:
                _rotate_in_place(vectors, coefficients)
            cp.cuda.get_current_stream().synchronize()
        record.rotated = True
        self._state = replace(state, subspace=as_ritz_state(saved))
        self.handover_record["ensure_rotations"] += 1
        return True

    def translate_saved_rows(self, source_rows) -> CuPyEigvalDeviceState | None:
        """Translate the saved subspace on the grid (FDET warm start, ``parsec.F90:2815-2899``).

        Row ``i`` of every saved vector takes row ``source_rows[i]``, zero
        where that is negative (``parsec_python.Embedding.warm_start``); the
        Ritz values and filter bounds are kept.  A basis that several devices
        share is refused.  Returns the state to hand to the next SCF loop.
        """

        state = self._state
        if state is None:
            return None
        saved = state.subspace
        vectors = saved.vectors
        if hasattr(vectors, "group"):
            raise NotImplementedError("a sector basis shared by several devices is not translated")
        cp, _ = require_cupy()
        xp = cp if isinstance(vectors, cp.ndarray) else np
        rows = xp.asarray(np.asarray(source_rows, dtype=np.int64))
        valid = rows >= 0
        moved = xp.zeros_like(vectors)
        moved[valid] = vectors[rows[valid]]
        self._state = replace(state, subspace=replace(saved, vectors=moved, ritz_workspace=None))
        return self._state

    def start_new_scf_loop(self) -> CuPyEigvalDeviceState | None:
        """Mark the saved subspace as the start of another SCF loop.

        ``parsec.F90`` sets ``solver%firstfilt`` again after every SCF loop,
        so that the first SUBSPACE pass for the next structure takes its
        lower filter bound from the saved Ritz values.  The subspace itself
        is kept.  Returns the state to hand to that loop.
        """

        state = self._state
        if state is not None and not state.subspace.first_filter:
            self._state = replace(
                state, subspace=replace(state.subspace, first_filter=True)
            )
        return self._state

    def offload_state_to_host(
        self, buffer: SpillBuffer | None = None
    ) -> CuPyEigvalDeviceState | None:
        """Move the persistent Ritz state to exact FP64 host storage.

        This is a memory-capacity policy used by the symmetry scheduler for
        systems whose independent representation states do not all fit on one
        device.  The Rayleigh--Ritz workspace is scratch and is deliberately
        discarded; all mathematical state (vectors, eigenvalues, bounds, and
        filter counters) is retained without conversion loss.  A basis that
        several devices share stays on them.  The vectors are downloaded in
        the order they have on the device (:func:`spill_download_order`),
        so that the download takes no second array there.

        With ``buffer``, the host buffer that the sector keeps
        (:class:`spill_buffers.SpillBuffer`), the host array of the state
        is a view of it, which holds the vectors until the next download
        of this solver.  A Fortran-ordered matrix of doubles is written
        into it by one copy.  Vectors of another layout, as the Ritz step
        of a small sector leaves them, are downloaded by the former call,
        which may copy them on their device first, and laid into the
        buffer in Fortran order.  Without a buffer the download is the
        former one, into new arrays.
        """

        state = self._state
        if state is None:
            return None
        cp, _ = require_cupy()
        saved = state.subspace
        if not isinstance(saved.vectors, cp.ndarray):
            return state
        eigenvalues = np.ascontiguousarray(
            cp.asnumpy(saved.eigenvalues), dtype=np.float64
        )
        if buffer is not None and copies_directly(saved.vectors):
            vectors = buffer.download(cp, saved.vectors)
        else:
            downloaded = cp.asnumpy(saved.vectors, order=spill_download_order())
            if buffer is not None and downloaded.ndim == 2 and downloaded.size:
                vectors = buffer.store(cp, downloaded)
            else:
                vectors = np.asfortranarray(downloaded, dtype=np.float64)
        host_subspace = replace(
            saved,
            eigenvalues=eigenvalues,
            vectors=vectors,
            ritz_workspace=None,
        )
        self._state = replace(state, subspace=host_subspace)
        return self._state

    def restore_state_to_device(
        self, buffer: SpillBuffer | None = None
    ) -> CuPyEigvalDeviceState | None:
        """Upload a previously host-spilled Ritz state to the active CUDA device.

        With ``buffer`` the vectors go to the device by one copy from where
        they lie (:func:`spill_buffers.upload`); without one, and for
        vectors that are no Fortran-ordered matrix of doubles, through a
        staging block of CuPy's pinned pool, as before.
        """

        state = self._state
        if state is None:
            return None
        cp, _ = require_cupy()
        saved = state.subspace
        # A basis shared among devices never left them: the spill above
        # moves a single device array only.
        if isinstance(saved.vectors, (cp.ndarray, DistributedBasis)):
            return state
        eigenvalues = cp.asarray(saved.eigenvalues, dtype=cp.float64)
        if buffer is not None and copies_directly(saved.vectors):
            vectors = buffer.upload(cp, saved.vectors)
        else:
            vectors = cp.asarray(saved.vectors, dtype=cp.float64, order="F")
        device_subspace = replace(
            saved,
            eigenvalues=eigenvalues,
            vectors=vectors,
            ritz_workspace=None,
        )
        self._state = replace(state, subspace=device_subspace)
        return self._state

    def truncate_state(self, requested_states: int) -> CuPyEigvalDeviceState:
        """Reduce the active saved subspace without restarting the solver.

        PARSEC changes ``eigen%nn`` after globally sorting representation
        eigenvalues while retaining the already allocated state arrays.  A
        CuPy view of the leading Ritz columns provides the equivalent active
        state: later SUBSPACE work uses fewer vectors, and a future request
        to grow again is handled by the normal explicit restart policy.
        """

        state = self._state
        if state is None:
            raise ValueError("cannot truncate an empty eigensolver state")
        requested_states = int(requested_states)
        working_states = self._working_state_count(requested_states)
        if working_states > state.working_states:
            raise ValueError("truncate_state cannot grow the saved subspace")
        if (
            requested_states == state.requested_states
            and working_states == state.working_states
        ):
            return state
        saved = state.subspace
        record = getattr(saved, "handover", None)
        if record is not None and not record.rotated:
            # The leading columns of a hand-over basis are no Ritz vectors,
            # and the density of this step still reads all of them: nothing
            # is launched and nothing changes in the subspace.  The next pass
            # rotates and keeps this many Ritz pairs (run_subspace_filter).
            record.pending_count = working_states
            self.handover_record["deferred_trims"] += 1
            self._state = replace(
                state,
                requested_states=requested_states,
                working_states=working_states,
            )
            return self._state
        if record is not None:
            # Rotated in place since: Ritz vectors, which the view below trims.
            saved = replace(saved, handover=None)
        subspace = replace(
            saved,
            working_states=working_states,
            eigenvalues=saved.eigenvalues[:working_states],
            vectors=saved.vectors[:, :working_states],
        )
        self._state = replace(
            state,
            requested_states=requested_states,
            working_states=working_states,
            subspace=subspace,
        )
        return self._state

    def update_settings(self, settings: EigvalSettings) -> None:
        """Replace settings; an initial-method change restarts on next solve."""

        _reject_unsupported_settings(settings)
        self.settings = settings

    def update_local_potential(self, effective_potential: Any) -> None:
        """Update ``V_ion,local + V_H + V_xc`` without moving eigensubspace data."""

        self.operator.update_local_potential(effective_potential)

    def _working_state_count(self, requested_states: int) -> int:
        dimension = int(self.operator.shape[0])
        requested_states = int(requested_states)
        if not 1 <= requested_states <= dimension:
            raise ValueError("requested_states is outside the operator dimension")
        return min(dimension, requested_states + self.settings.safety_buffer)

    def prepare_spectral_bound(
        self,
        requested_states: int,
        *,
        settings: EigvalSettings | None = None,
        reset: bool = False,
    ) -> LanczosBoundResult:
        """Run exactly the bound that the next :meth:`solve` would request.

        Symmetry-sector orchestration may execute these independent, narrow
        Lanczos recurrences on separate CUDA streams before serializing the
        bandwidth-heavy filters.  Seeds, steps, and saved-state policy are
        identical to the in-solver path.
        """

        if settings is not None:
            self.update_settings(settings)
        working_states = self._working_state_count(int(requested_states))
        reason = self._incompatibility(int(requested_states), working_states)
        first = reset or self._state is None or reason is not None
        if self.settings.initial_method in DEVICE_ITERATIVE_SOLVERS and (
            first or not self.settings.later_subspace_filter
        ):
            # An ARPACK solve takes no filter bound.
            return None
        if first:
            options = (
                self.settings.chebff
                if self.settings.initial_method == "chebff"
                else self.settings.chebdav
            )
            seed = options.random_seed
        else:
            assert self._state is not None
            options = self.settings.subspace
            seed = options.random_seed + self._state.subspace.filters_completed
        from parsec_python.Eigensolvers.spectral_bounds import bound_request

        rule, steps = bound_request(options)
        return lanczos_upper_bound(
            self.operator,
            steps=steps,
            rng=np.random.default_rng(seed),
            rule=rule,
        )

    def _incompatibility(
        self,
        requested_states: int,
        working_states: int,
    ) -> str | None:
        state = self._state
        if state is None:
            return None
        dimension = int(self.operator.shape[0])
        if state.operator_dimension != dimension:
            return "operator_dimension_changed"
        if state.requested_states != requested_states:
            return "requested_state_count_changed"
        if state.working_states != working_states:
            return "working_state_count_changed"
        if state.initial_method != self.settings.initial_method:
            return "initial_solver_changed"
        if state.solves_completed < 1:
            return "invalid_saved_solve_count"
        saved = state.subspace
        if saved.operator_dimension != dimension:
            return "saved_subspace_dimension_changed"
        record = getattr(saved, "handover", None)
        if (
            record is not None
            and not record.rotated
            and record.pending_count == working_states
        ):
            # A hand-over whose trim the next pass carries out keeps all its
            # columns until then (truncate_state).
            working_states = saved.working_states
        if saved.working_states != working_states:
            return "saved_subspace_state_count_changed"
        if saved.eigenvalues.shape != (working_states,):
            return "saved_eigenvalue_shape_changed"
        if saved.vectors.shape != (dimension, working_states):
            return "saved_vector_shape_changed"
        return None

    @staticmethod
    def _state_from_first(
        first: DeviceChebFFResult | DeviceChebDavResult,
        requested_states: int,
        initial_method: str,
    ) -> CuPyEigvalDeviceState:
        subspace = DeviceSubspaceState(
            operator_dimension=first.state.operator_dimension,
            working_states=first.state.wanted_states,
            eigenvalues=first.state.eigenvalues,
            vectors=first.state.vectors,
            filter_lower_bound=None,
            first_filter=True,
            filters_completed=0,
        )
        return CuPyEigvalDeviceState(
            operator_dimension=first.state.operator_dimension,
            requested_states=requested_states,
            working_states=first.state.wanted_states,
            initial_method=initial_method,
            subspace=subspace,
            solves_completed=1,
        )

    def _solve_iterative(
        self,
        requested_states: int,
        working_states: int,
        previous_state: CuPyEigvalDeviceState | None,
        reason: str | None,
    ) -> CuPyEigvalResult:
        """One ARPACK solve of ``working_states`` pairs on the device.

        The counterpart of ``_solve_iterative`` of
        :mod:`parsec_python.Eigensolvers.eigval`: the budget is
        ``max(Maximum_matvec, n * n_states)`` of this operator, the start
        vectors continue the LAPACK stream of the saved state, and the pairs
        become the saved subspace exactly as after CHEBFF, so a run with
        ``Chebyshev_Filtering`` continues with SUBSPACE.
        """

        from .arpack import matvec_budget, run_device_arpack

        dimension = int(self.operator.shape[0])
        arpack = self.settings.arpack
        solved, solve_seconds = synchronized_call(
            run_device_arpack,
            self.operator,
            working_states,
            settings=arpack,
            matvec_budget=matvec_budget(
                arpack.maximum_matvec, dimension, requested_states
            ),
            start_seed=None if previous_state is None else previous_state.start_seed,
        )
        reusable = previous_state is not None and reason is None
        self._state = CuPyEigvalDeviceState(
            operator_dimension=dimension,
            requested_states=requested_states,
            working_states=working_states,
            initial_method=self.settings.initial_method,
            subspace=DeviceSubspaceState(
                operator_dimension=dimension,
                working_states=working_states,
                eigenvalues=solved.eigenvalues,
                vectors=solved.vectors,
                # subspace.f90z recomputes this from max(saved Ritz) on firstfilt.
                filter_lower_bound=None,
                first_filter=True,
                filters_completed=0,
            ),
            solves_completed=previous_state.solves_completed + 1 if reusable else 1,
            start_seed=solved.start_seed,
        )
        self.timing_stats.first_solve_seconds += solve_seconds
        self.timing_stats.first_solve_calls += 1
        self.timing_stats.solve_calls += 1
        cp, _ = require_cupy()
        download_started = perf_counter()
        saved = self._state.subspace
        eigenvalues = cp.asnumpy(saved.eigenvalues[:requested_states])
        vectors = (
            saved.vectors[:, :requested_states]
            if self.retain_vectors_on_device
            else np.asarray(cp.asnumpy(saved.vectors[:, :requested_states]), dtype=np.float64)
        )
        self.timing_stats.download_seconds += perf_counter() - download_started
        return CuPyEigvalResult(
            eigenvalues=np.asarray(eigenvalues, dtype=np.float64),
            vectors=vectors,
            residual_norms=None,
            state=self._state,
            solver_path="arpack",
            restarted=previous_state is not None and reason is not None,
            restart_reason=reason,
            requested_states=requested_states,
            working_states=working_states,
            solve_seconds=float(solve_seconds),
            iterative_counts=(int(solved.converged_states), int(solved.matvecs)),
        )

    def solve(
        self,
        requested_states: int,
        *,
        settings: EigvalSettings | None = None,
        spectral_bound: LanczosBoundResult | None = None,
    ) -> CuPyEigvalResult:
        """Run the selected first solver, then one SUBSPACE pass per later call."""

        if settings is not None:
            self.update_settings(settings)
        requested_states = int(requested_states)
        working_states = self._working_state_count(requested_states)
        previous_state = self._state
        reason = self._incompatibility(requested_states, working_states)
        restart = previous_state is not None and reason is not None
        if self.settings.initial_method in DEVICE_ITERATIVE_SOLVERS and (
            previous_state is None
            or reason is not None
            or not self.settings.later_subspace_filter
        ):
            # Eigensolver: arpack, in every call or (Chebyshev_Filtering) in
            # the first; the later passes are the SUBSPACE below.
            return self._solve_iterative(
                requested_states, working_states, previous_state, reason
            )
        fallback_reason = None
        # A first solve filters in FP64 whatever the later filter is set to.
        filter_precision = "float64"
        held = None if previous_state is None else getattr(previous_state.subspace, "handover", None)
        if held is not None and held.disable and not self._handover_disabled:
            # A density needed more corrections than the hand-over allows.
            self._handover_disabled = True
            self.handover_record["disabled"] = True
        handover = self._handover()
        handover_steps = None

        if previous_state is None or reason is not None:
            start_columns, self._growth_start = getattr(self, "_growth_start", None), None
            if self.settings.initial_method == "chebff":
                # Several devices serving this one sector may hold its basis
                # jointly.  Only the CHEBFF first solve creates such a basis,
                # so no group (and no operator replica on its devices) is
                # asked for with another one.
                group = sector_device_group(self.operator, working_states)
                first_solver = run_chebff if group is None else run_distributed_chebff
                first_settings = self.settings.chebff
            else:
                first_solver = run_chebdav
                first_settings = self.settings.chebdav
            first_options = {"settings": first_settings}
            if start_columns is not None and first_solver is not run_chebdav:
                # Only CHEBFF starts from saved columns (stage_growth_start).
                first_options["start_columns"] = start_columns
            if first_solver is not run_chebdav:
                # PARSEC_ATOMIC_START: the pseudo-atomic orbitals of the structure the solver was made for start its
                # first solve only, and the growth of that solve in the spectral bracket (allow_atomic_regrow; a later
                # first solve, after a later pass or a reset, starts as before); the operator carries the answer to
                # this call (the channels of a spin loop share it and solve in turn).
                try:
                    self.operator.atomic_start_blocked = bool(getattr(self, "_atomic_start_spent", False))
                except AttributeError:  # an operator that takes no attributes has no atomic start either
                    pass
                self._atomic_start_spent = True
            del start_columns
            if first_solver is run_distributed_chebff:
                first_options["group"] = group
            if spectral_bound is not None:
                first_options["spectral_bound"] = spectral_bound
            if handover != "rotation" and first_solver is not run_chebdav:
                first_options["handover"] = handover
            first = None
            if (
                first_solver is run_chebdav
                and "start_columns" not in first_options
                and getattr(self.operator, "atomic_chebff", False)
                and not getattr(self, "_atomic_start_spent", False)
            ):
                # PARSEC_DEFAULT_FIRST_SOLVE=auto (an input without Eigensolver): CHEBFF from the pseudo-atomic start
                # in place of CHEBDAV where the start fills this first solve (its gate, PARSEC_ATOMIC_START), with the
                # FF_MaxIter of PARSEC 1.5; any other first solve is the CHEBDAV below, bit for bit
                from parsec_python.Input.first_solve_default import ATOMIC_FIRST_SOLVE_CYCLES

                try:
                    self.operator.atomic_start_blocked = False
                except AttributeError:
                    pass
                self._atomic_start_spent = True
                atomic_options = {
                    "settings": replace(self.settings.chebff, filter_cycles=ATOMIC_FIRST_SOLVE_CYCLES),
                    "atomic_only": True,
                }
                if spectral_bound is not None:
                    atomic_options["spectral_bound"] = spectral_bound
                if handover != "rotation":
                    atomic_options["handover"] = handover
                try:
                    first, solve_seconds = synchronized_call(
                        run_chebff, self.operator, working_states, **atomic_options
                    )
                    first_solver = run_chebff
                except NoAtomicStart:
                    first = None
            try:
                if first is None:
                    first, solve_seconds = synchronized_call(
                        first_solver,
                        self.operator,
                        working_states,
                        **first_options,
                    )
            except np.linalg.LinAlgError as error:
                fallback = os.environ.get(
                    "PARSEC_CUPY_CHEBDAV_FAILURE_FALLBACK", "off"
                ).strip().lower()
                if fallback not in {"off", "chebff"}:
                    raise ValueError(
                        "PARSEC_CUPY_CHEBDAV_FAILURE_FALLBACK must be off or chebff"
                    ) from error
                if self.settings.initial_method != "chebdav" or fallback != "chebff":
                    raise
                # This opt-in recovery changes only the eigensolver used for
                # the first invariant subspace.  It retains the requested
                # state count, Hamiltonian, precision, and all later PARSEC
                # SUBSPACE iterations.  Drop failed Davidson temporaries
                # before launching CHEBFF in the same CUDA context.
                cp, _ = require_cupy()
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                first_options = {"settings": self.settings.chebff}
                first, solve_seconds = synchronized_call(
                    run_chebff,
                    self.operator,
                    working_states,
                    **first_options,
                )
                first_solver = run_chebff
                fallback_reason = (
                    "chebdav orthogonalization failed; explicit chebff "
                    f"fallback: {error}"
                )
            try:
                # (a growth's permission to take the atomic start again holds for this one solve)
                self.operator.atomic_start_regrow = False
            except AttributeError:
                pass
            self._keep_first_vectors = False
            resolve_device_stages(self.timing_stats)
            # (whether this first solve started from the pseudo-atomic orbitals: allow_atomic_regrow)
            self._atomic_first = bool(getattr(first, "atomic_filled", False))
            self._state = self._state_from_first(
                first,
                requested_states,
                self.settings.initial_method,
            )
            if getattr(self, "_growth_solves", 0):
                # A basis that continues refined vectors counts as refined: a second growth keeps it too.
                self._state = replace(self._state, solves_completed=self._growth_solves + 1)
                self._growth_solves = 0
            solver_path = (
                "chebff"
                if first_solver in (run_chebff, run_distributed_chebff)
                else "chebdav"
            )
            residual_device = (
                None
                if solver_path == "chebff"
                else first.residual_norms
            )
            self.timing_stats.first_solve_seconds += solve_seconds
            self.timing_stats.first_solve_calls += 1
            if handover != "rotation":
                handover_steps = list(getattr(first, "handover_cycles", ()) or ())
                if not handover_steps:
                    # CHEBDAV, or its CHEBFF fallback: no hand-over.
                    handover_steps = [dict(mode="rotation", condition=None, note=f"{solver_path} first solve",
                                           band=None, product=None)]
        else:
            # (no growth of the first solve follows a later pass: the staged pairs of the pseudo-atomic start go)
            release_kept = getattr(getattr(self.operator, "atomic_start", None), "release_kept", None)
            if callable(release_kept):
                release_kept()
            subspace_options = {"settings": self.settings.subspace}
            if spectral_bound is not None:
                subspace_options["spectral_bound"] = spectral_bound
            if handover != "rotation":
                subspace_options["handover"] = handover
            if not self.compute_subspace_residuals:
                subspace_options["compute_residuals"] = False
                if os.environ.get("PARSEC_CUPY_RECYCLE_STATE", "0") == "1":
                    subspace_options["consume_state"] = True
            later_solver = run_subspace_filter
            saved_basis = previous_state.subspace.vectors
            if isinstance(saved_basis, DistributedBasis):
                # A later pass follows the basis that the first solve left:
                # the devices that hold it filter and rotate it.  Asking the
                # policy again could answer differently for the fewer states
                # of a trimmed sector.
                later_solver = run_distributed_subspace
                subspace_options["group"] = saved_basis.group
            # ``subspace_filter`` counts, on the record of this operator, the
            # passes that it ran in the FP32 recurrence.
            float32_passes = getattr(
                self.timing_stats, "subspace_filter_float32_passes", 0
            )
            later, solve_seconds = synchronized_call(
                later_solver,
                self.operator,
                previous_state.subspace,
                **subspace_options,
            )
            if (
                getattr(self.timing_stats, "subspace_filter_float32_passes", 0)
                > float32_passes
            ):
                filter_precision = "float32"
            resolve_device_stages(self.timing_stats)
            self._state = CuPyEigvalDeviceState(
                operator_dimension=previous_state.operator_dimension,
                requested_states=requested_states,
                working_states=working_states,
                initial_method=previous_state.initial_method,
                subspace=later.state,
                solves_completed=previous_state.solves_completed + 1,
            )
            solver_path = "subspace"
            residual_device = later.residual_norms
            self.timing_stats.subspace_solve_seconds += solve_seconds
            self.timing_stats.subspace_solve_calls += 1
            later_pass = getattr(later, "handover_pass", None)
            if later_pass is not None:
                handover_steps = [later_pass]
            elif (getattr(self, "handover_capable", False) and getattr(self, "_handover_disabled", False)
                  and ritz_handover_policy() != "rotation"):
                handover_steps = [dict(mode="rotation", condition=None, note="hand-over turned off by a density",
                                       band=None, product=None)]

        self.timing_stats.solve_calls += 1
        assert self._state is not None
        cp, _ = require_cupy()
        projection = getattr(self.operator, "irrep_projection", None)
        if projection is not None:
            # A unit of irreducible representations (PARSEC_ORBITAL_IRREPS): its states must lie in the range of
            # its projector.  The rounding of a Ritz step on an ill-conditioned block is projected back here; a
            # column that no projection reached (far beyond rounding) stops the run.
            from .irrep_projection import check_unit_basis

            check_unit_basis(projection, self._state.subspace.vectors, requested_states)

        def download():
            saved = self._state.subspace
            eigenvalues = cp.asnumpy(saved.eigenvalues[:requested_states])
            vectors = (
                saved.vectors[:, :requested_states]
                if self.retain_vectors_on_device
                else cp.asnumpy(saved.vectors[:, :requested_states])
            )
            residuals = (
                None
                if residual_device is None
                else cp.asnumpy(residual_device[:requested_states])
            )
            return eigenvalues, vectors, residuals

        # The first/subspace call above has already synchronized this solver's
        # stream.  cp.asnumpy performs the only synchronization needed by the
        # transfer itself, so wrapping it in synchronized_call would add two
        # empty stream barriers to every representation and every SCF step.
        download_started = perf_counter()
        downloaded = download()
        download_seconds = perf_counter() - download_started
        self.timing_stats.download_seconds += download_seconds
        eigenvalues, vectors, residuals = downloaded
        return CuPyEigvalResult(
            eigenvalues=np.asarray(eigenvalues, dtype=np.float64),
            vectors=(
                vectors
                if self.retain_vectors_on_device
                else np.asarray(vectors, dtype=np.float64)
            ),
            residual_norms=(
                None
                if residuals is None
                else np.asarray(residuals, dtype=np.float64)
            ),
            state=self._state,
            solver_path=solver_path,
            restarted=restart,
            restart_reason=(reason if reason is not None else fallback_reason),
            requested_states=requested_states,
            working_states=working_states,
            solve_seconds=float(solve_seconds),
            filter_precision=filter_precision,
            handover=getattr(self._state.subspace, "handover", None),
            handover_step=(
                None
                if handover_steps is None
                else dict(
                    path=solver_path,
                    steps=handover_steps,
                    holds=getattr(self._state.subspace, "handover", None) is not None,
                )
            ),
        )


__all__ = [
    "CuPyEigvalDeviceState",
    "CuPyEigvalResult",
    "CuPyEigvalSolver",
    "EigvalSettings",
    "spill_download_order",
]
