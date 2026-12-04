"""Stateful CuPy eigensolver over real reflection representations.

PARSEC assigns an independent eigenproblem to every Abelian representation,
then globally sorts their Ritz values for occupations.  This adapter applies
the same decomposition while reusing the existing CuPy CHEBFF/CHEBDAV and
later-SUBSPACE implementations for each reduced Hamiltonian.

The representations go to the CUDA devices selected by
``PARSEC_CUPY_DEVICES`` by their cost (``PARSEC_CUPY_SECTOR_PLACEMENT=size``,
:func:`process_sector_device_groups`; an MPI rank by its sector context), or
round-robin (``cyclic``, as before 2026-11-19).  Independent sectors run concurrently across devices
and are gathered in fixed PARSEC representation order before the stable global
eigenvalue sort.  A single GPU remains serialized by default because each
sparse/filter kernel already saturates it; ``PARSEC_CUPY_SECTOR_SCHEDULER``
can explicitly request stream overlap without changing the mathematics.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np

from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.V_ion import NonlocalProjectorOperator

from ..Symmetry import ReflectionRepresentationDecomposition
from ..Symmetry.operator_cache import load_or_build_reduced_operators
from ..backends.cupy import (
    CuPyHamiltonian,
    CuPyTimingStats,
    cupy_device_count,
    require_cupy,
    synchronize,
)
from ..backends.cupy_mixed_precision import float32_filter_requested
from ..backends.implicit_stencil import (
    FilterPlan,
    FilterWork,
    implicit_tile_for_sector,
    regular_tile_share,
)
from .distributed_state import shared_basis_devices, shared_block_bytes
from .eigval import DEVICE_ITERATIVE_SOLVERS, CuPyEigvalResult, CuPyEigvalSolver, spill_download_order
from .filter_graph import graph_route_name
from .handover import (
    CORRECTION_BYTES,
    correction_column_limit,
    correction_set,
    ritz_columns,
    validate_handover_settings,
)
from .sector_growth import sector_warm_growth_setting, warm_growth_host_setting
from .rayleigh_ritz import (
    gram_multiple,
    one_array_buffer_limit,
    streaming_ritz_requested,
    streaming_workspace_bytes,
)
from .spill_buffers import (
    SpillBuffers,
    spill_buffer_mode,
    spill_pinned_bytes,
    spill_pinned_pool,
)

# The share of a device's memory that the states of its sectors and one Ritz
# buffer may take where ``auto`` decides their storage
# (:meth:`CuPySymmetrySCFEigensolver._configure_large_problem_allocator`).
_SECTOR_STATE_SHARE = "0.974"


@dataclass(frozen=True)
class CuPySymmetryEigvalState:
    """Per-representation device states retained across SCF iterations."""

    requested_states: int
    sector_state_counts: tuple[int, ...]
    sector_states: tuple[object, ...]
    solves_completed: int

    def release_sector_snapshots(self) -> None:
        """Release consumed aliases while sector solvers own restart state.

        Otherwise this previous global result pins already-replaced orbital
        matrices until every device finishes the successor solve. Metadata
        remains valid; the successor returns a fresh sector-state snapshot.
        """
        object.__setattr__(self, "sector_states", (None,) * len(self.sector_states))


@dataclass(frozen=True)
class CuPySymmetryEigvalResult:
    """Global lowest eigenpairs expanded from their representation wedges."""

    eigenvalues: np.ndarray
    vectors: Any
    residual_norms: np.ndarray | None
    state: CuPySymmetryEigvalState
    solver_path: str
    restarted: bool
    restart_reason: str | None
    representations: np.ndarray
    representation_columns: np.ndarray
    # ``(nec, maxmvs)`` of an ARPACK solve of every sector, each a tuple of
    # one count per representation (eigval.F90 lists them so); else None.
    iterative_counts: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    # How many states each returned state counts for (the weight of its sector, Symmetry/orbital_groups.py),
    # or None where every state counts once (the groups of before).
    state_weights: np.ndarray | None = None
    # With ``state_weights``: per state, the bit mask of the representations of the full group held by its sector
    # whose partners several solved states share (decomposition.sector_partner_masks; 0: none), which fixed
    # occupations must fill alike (Occupations.partner_occupations).  None otherwise.
    state_partners: tuple[int, ...] | None = None
    # The levels of every solved state of the sectors in ascending order, those returned and the rest of each
    # sector's count (one sector of the identity: the eigensolver's buffer), read by SCF/state_extension.py.
    working_eigenvalues: np.ndarray | None = None


@dataclass(frozen=True)
class CuPySymmetryOrbitals:
    """Selected representation vectors retained on the normalized wedge.

    ``scaled_wedge_vectors`` has one row per scalar-field orbit and already
    includes ``1/sqrt(|O_w|)`` on the orbits admitted by each selected
    representation.  Rejected stabilizer orbits are exactly zero.  Its
    squared rows are therefore the physical density on every point in an
    orbit; phases are needed only when materializing signed full-grid states.

    The SCF loop never reads the two full-grid expansion maps, so they may
    stay on the host: ``phases`` is then the host character table and
    ``device_full_to_wedge`` is ``None``.  :meth:`to_full_device` uploads what
    it needs when it is called.  Device arrays are accepted as before.
    """

    scaled_wedge_vectors: Any | None
    representations: np.ndarray
    full_to_wedge: np.ndarray
    device_full_to_wedge: Any
    phases: Any
    full_size: int
    representation_columns: np.ndarray | None = None
    sector_vectors: tuple[Any, ...] | None = None
    sector_orbits: tuple[np.ndarray | None, ...] | None = None
    sector_scales: tuple[np.ndarray | None, ...] | None = None
    wedge_size: int | None = None
    # Per sector, ``None`` or for a unit on partner rows (PARSEC_ORBITAL_IRREP_ROWS=partner) the ``(orbits, rows,
    # values)`` of ``ReflectionRepresentationDecomposition.partner_expansion``: its orbit values are ``values *
    # x[rows]`` on ``orbits``.  Its ``sector_orbits`` and ``sector_scales`` name one orbit of ``H`` per partner row,
    # which take the density of the whole orbit of ``K`` (averaged over the full group with the others); an export
    # takes the expansion instead.
    sector_expansions: tuple[Any, ...] | None = None
    remote_sectors: bool = False
    # The spin channel whose orbitals these are, where the solver serves the
    # two channels of a spin-polarized loop (``None`` otherwise): an MPI
    # density command names it to the ranks.
    spin_channel: int | None = None
    # Per sector, the hand-over that the columns of ``sector_vectors`` hold
    # (:class:`handover.RitzHandover`), or None where they are Ritz vectors
    # (PARSEC_CUPY_RITZ_HANDOVER).  The density reads it; an export takes
    # the Ritz vectors that ensure_ritz_vectors of the solver formed first.
    sector_handovers: tuple[Any, ...] | None = None
    # A reduction whose sectors are the one-dimensional ones of a subgroup of the full point group
    # (Symmetry.PointGroupReduction): their weighted density is averaged over the full group, which adds the
    # partners of degenerate levels that no solved sector holds.  ``None`` for the groups of before.
    point_group: Any = None
    # Set on the orbitals of a result (not those the SCF loop reads): the weight of every selected state,
    # whose partners :meth:`to_full_host` adds and :attr:`shape` counts.
    state_weights: np.ndarray | None = None
    # With ``state_weights``: the level of every selected state, so that the partners of solved states of one
    # multiplet are formed orthogonal to each other (PointGroupReduction.partner_states).
    state_levels: np.ndarray | None = None
    # With a level at the end of the window that shares the states left (PARSEC_WEIGHTED_STATE_COUNT, whose listed
    # partners do not follow the solved states one by one): the occupations of the SCF loop, times the shares.
    state_occupations: np.ndarray | None = None
    # With such a level: ``(levels, occupations, weights)`` of every partner of each solved state of a share, each
    # with its part of the occupation of its solved state (s f / w for a share s of a state of weight w, as the
    # density spreads it; the lists add up to the electrons): the levels of the k-points of the TRIM supercell route
    # (``SCF/supercell_levels.cell_levels``) give every k-point of the star of such a level its partner, and
    # parsec.dat holds every partner (``acceleration.SCF.single_point.whole_partner_states``).
    whole_levels: tuple | None = None

    def to_full_host(self, block_states: int = 8) -> np.ndarray:
        """Export orbitals in bounded host blocks, without a primary-GPU gather.

        The requested final host matrix is necessarily full-sized, but neither
        the full-grid matrix nor the union of all sector states is allocated
        on any GPU. This also supports systems larger than one device's VRAM.
        """
        if block_states < 1:
            raise ValueError("block_states must be positive")
        if self.remote_sectors:
            raise RuntimeError("MPI symmetry orbitals require distributed export; disable final materialization")
        from .distributed_state import DistributedBasis
        from .mpi_shared_basis import SharedBasis

        if any(
            hasattr(item, "group") and (isinstance(item, SharedBasis) or not isinstance(item, DistributedBasis))
            for item in self.sector_vectors or ()
        ):
            # (the share of a basis that MPI ranks hold; the columns of a basis that the GPUs of this process
            # share are read from their devices below)
            raise RuntimeError("a sector basis shared by several devices cannot be exported as one host array here")
        self._require_ritz_vectors()
        cp, _ = require_cupy()
        # The solved states first; the partners of weighted ones are added below.
        full = np.empty(self.solved_shape, dtype=np.float64, order="F")
        for representation in range(int(self.phases.shape[0])):
            output_columns = np.flatnonzero(self.representations == representation)
            if not output_columns.size:
                continue
            # A phase table kept on the host passes through unchanged.
            phases = cp.asnumpy(self.phases[representation])
            for start in range(0, output_columns.size, block_states):
                columns = output_columns[start : start + block_states]
                if self.scaled_wedge_vectors is not None:
                    source = self.scaled_wedge_vectors
                    with source.device:
                        wedge = cp.asnumpy(source[:, columns])
                else:
                    if (self.sector_vectors is None or self.sector_orbits is None
                            or self.sector_scales is None or self.wedge_size is None
                            or self.representation_columns is None):
                        raise RuntimeError("lazy symmetry orbitals are incomplete")
                    source = self.sector_vectors[representation]
                    source_columns = self.representation_columns[columns]
                    if isinstance(source, DistributedBasis):
                        # A basis that the devices of one process share (its sector placed by size,
                        # PARSEC_CUPY_SECTOR_PLACEMENT, or the shared full grid of a spin fallback,
                        # PARSEC_SPIN_FALLBACK_SHARED): each device copies the columns it holds.
                        selected = source.column_array(source_columns)
                    elif isinstance(source, cp.ndarray):
                        with source.device:
                            selected = cp.asnumpy(source[:, source_columns])
                    else:
                        selected = np.asarray(source[:, source_columns])
                    wedge = np.zeros((self.wedge_size, columns.size), dtype=np.float64)
                    expansion = None if self.sector_expansions is None else self.sector_expansions[representation]
                    if expansion is not None:
                        # a unit on partner rows: every coefficient of its sector of H from its partner row
                        orbits, rows, values = expansion
                        wedge[orbits, :] = np.asarray(selected)[rows] * values[:, None]
                    else:
                        wedge[self.sector_orbits[representation], :] = (
                            selected * self.sector_scales[representation][:, None]
                        )
                full[:, columns] = wedge[self.full_to_wedge, :] * phases[:, None]
        if self.state_weights is not None:
            # Every partner of a weighted state, from its images under the coset representatives.
            return self.point_group.partner_states(full, self.state_weights, self.state_levels)
        return full

    @property
    def shape(self) -> tuple[int, int]:
        if self.state_weights is not None:
            return self.full_size, int(np.sum(self.state_weights))
        return self.solved_shape

    @property
    def solved_shape(self) -> tuple[int, int]:
        """Full grid x the states the sectors solved (without the partners of weighted ones)."""

        if self.scaled_wedge_vectors is not None:
            count = int(self.scaled_wedge_vectors.shape[1])
        else:
            count = int(self.representations.size)
        return self.full_size, count

    @property
    def ndim(self) -> int:
        return 2

    def release_intermediate_storage(self) -> None:
        """Drop the preceding iteration's sector references before its successor."""

        if self.scaled_wedge_vectors is None:
            object.__setattr__(self, "sector_vectors", None)
            object.__setattr__(self, "sector_handovers", None)

    def _require_ritz_vectors(self) -> None:
        """Refuse sector columns that still hold a hand-over: they are no Ritz vectors to export."""

        for record in self.sector_handovers or ():
            if record is not None and not record.rotated:
                raise RuntimeError(
                    "the sector orbitals hold the triangular Ritz hand-over; the eigensolver's "
                    "ensure_ritz_vectors forms the Ritz vectors before an export"
                )

    def to_full_device(self):
        """Expand signed orbitals once, preserving global eigenvalue order."""

        if self.remote_sectors:
            raise RuntimeError("MPI symmetry orbitals cannot be materialized on one device")
        self._require_ritz_vectors()
        cp, _ = require_cupy()
        wedge = self.scaled_wedge_vectors
        if wedge is None:
            if (
                self.representation_columns is None
                or self.sector_vectors is None
                or self.sector_orbits is None
                or self.sector_scales is None
                or self.wedge_size is None
            ):
                raise RuntimeError("lazy symmetry orbitals are incomplete")
            wedge = cp.zeros(
                (self.wedge_size, self.representations.size),
                dtype=cp.float64,
                order="F",
            )
            for representation, source in enumerate(self.sector_vectors):
                output_columns = np.flatnonzero(
                    self.representations == representation
                )
                if output_columns.size == 0:
                    continue
                source_columns = self.representation_columns[output_columns]
                if hasattr(source, "group"):
                    # A basis that the devices of its sector share: its columns gathered on this device.
                    selected = source.column_array(source_columns, device=int(cp.cuda.Device().id))
                else:
                    selected = cp.asfortranarray(source[:, source_columns])
                expansion = None if self.sector_expansions is None else self.sector_expansions[representation]
                if expansion is not None:
                    # a unit on partner rows: every coefficient of its sector of H from its partner row
                    orbits, rows, values = expansion
                    wedge[
                        cp.asarray(orbits, dtype=cp.int64)[:, None],
                        cp.asarray(output_columns, dtype=cp.int64)[None, :],
                    ] = selected[cp.asarray(rows, dtype=cp.int64)] * cp.asarray(values, dtype=cp.float64)[:, None]
                    continue
                selected *= cp.asarray(
                    self.sector_scales[representation], dtype=cp.float64
                )[:, None]
                wedge[
                    cp.asarray(
                        self.sector_orbits[representation], dtype=cp.int64
                    )[:, None],
                    cp.asarray(output_columns, dtype=cp.int64)[None, :],
                ] = selected
        full = cp.empty(self.solved_shape, dtype=cp.float64, order="F")
        # Maps kept on the host are uploaded here, one phase row at a time;
        # ``cp.asarray`` returns an already matching device array unchanged.
        device_full_to_wedge = cp.asarray(
            self.full_to_wedge
            if self.device_full_to_wedge is None
            else self.device_full_to_wedge,
            dtype=cp.int64,
        )
        for representation in range(int(self.phases.shape[0])):
            output_columns = np.flatnonzero(
                self.representations == representation
            )
            if output_columns.size == 0:
                continue
            expanded = wedge[
                :, output_columns
            ][device_full_to_wedge, :]
            expanded *= cp.asarray(
                self.phases[representation], dtype=cp.float64
            )[:, None]
            full[:, output_columns] = expanded
        if self.state_weights is not None:
            # The partners of weighted states are formed on the host (as in to_full_host).
            return cp.asfortranarray(
                cp.asarray(
                    self.point_group.partner_states(cp.asnumpy(full), self.state_weights, self.state_levels)
                )
            )
        return full


def selected_device_ids(primary_device_id: int) -> tuple[int, ...]:
    """Return the CUDA devices ``PARSEC_CUPY_DEVICES`` gives to this process.

    ``primary_device_id`` is the current device of the calling thread, the
    only one used under the ``current`` setting.  Preparation needs this list
    before the eigensolver exists to place the Hartree objects.
    """

    available_devices = cupy_device_count()
    device_setting = os.environ.get("PARSEC_CUPY_DEVICES", "auto").strip().lower()
    if device_setting in {"", "auto"}:
        return tuple(range(available_devices))
    if device_setting in {"current", "off"}:
        return (int(primary_device_id),)
    try:
        device_ids = tuple(
            dict.fromkeys(
                int(value.strip())
                for value in device_setting.split(",")
                if value.strip()
            )
        )
    except ValueError as error:
        raise ValueError(
            "PARSEC_CUPY_DEVICES must be 'auto', 'current', or a "
            "comma-separated list of CUDA device indices"
        ) from error
    if not device_ids or any(
        value < 0 or value >= available_devices for value in device_ids
    ):
        raise ValueError("PARSEC_CUPY_DEVICES contains an unavailable device")
    return device_ids


def sector_pool_release_requested() -> bool:
    """Whether a finished sector returns the unused pool blocks of its stream.

    CuPy's memory pool keeps the blocks that arrays gave back in one free
    list per stream, and a process with several devices gives each sector a
    stream of its own.  The Ritz buffer that a sector gave back (1 to 2 GiB,
    :func:`rayleigh_ritz._streaming_workspace`) can then not serve the next
    sector of the same device, which takes another one: both stay until the
    density step empties the pool, although the sectors of a device are
    solved one after another so that they need not hold workspace together.

    ``PARSEC_CUPY_SECTOR_POOL_RELEASE=1``, the default, returns the unused
    blocks of a sector's stream to the device when the sector has finished,
    where the device solves several sectors one after another on streams of
    their own (two devices for four sectors), from the bytes of sector
    vectors at which the density step empties the pool
    (:meth:`CuPySymmetrySCFEigensolver._release_sector_blocks`).  ``0``
    leaves every block to the density step, as before.  Neither changes a
    result.
    """

    value = os.environ.get("PARSEC_CUPY_SECTOR_POOL_RELEASE", "1").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_SECTOR_POOL_RELEASE must be on or off")
    return value in {"1", "on", "true"}


def force_prefetch_setting() -> str:
    """``PARSEC_CUPY_FORCE_PREFETCH``: ``on`` (default) or ``off``.

    ``on`` builds the projector gradients of a moved structure on a host
    thread while its SCF loop runs (:meth:`CuPySymmetrySCFEigensolver.prefetch_force_gradients`);
    ``off`` builds them when the forces are asked for, as before.  Neither
    changes a result.
    """

    value = os.environ.get("PARSEC_CUPY_FORCE_PREFETCH", "on").strip().lower() or "on"
    if value in {"1", "true", "yes"}:
        value = "on"
    if value in {"0", "false", "no"}:
        value = "off"
    if value not in {"on", "off"}:
        raise ValueError("PARSEC_CUPY_FORCE_PREFETCH must be on or off")
    return value


def _pool_release_orbital_bytes() -> int:
    """``PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES``, 512 MiB by default.

    The bytes of sector vectors from which the density step empties the pool
    (:meth:`CuPySymmetryDensityBuilder._release_large_unused_pool`) and a
    finished sector returns the blocks of its stream
    (:meth:`CuPySymmetrySCFEigensolver._release_sector_blocks`).  Both read
    it here: one value moves both, and a value that is no nonnegative
    integer is the same error of either.  The solver and the density builder
    read it when they are built as well, as they do their switches: its
    first use follows a complete eigensolve of every sector.
    """

    name = "PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES"
    try:
        threshold = int(os.environ.get(name, str(512 * 1024 * 1024)))
    except ValueError as error:
        raise ValueError(f"{name} must be a nonnegative integer") from error
    if threshold < 0:
        raise ValueError(f"{name} must be nonnegative")
    return threshold


def _vectors_on_host(solver: Any) -> bool:
    """Whether the saved state of a sector solver holds its vectors on the host, as a spill leaves them.

    Not so for a basis on its device, nor for one that the devices of a
    sector share (:class:`distributed_state.DistributedBasis`), which no
    spill moves.
    """

    state = getattr(solver, "device_state", None)
    return state is not None and isinstance(state.subspace.vectors, np.ndarray)


def fixed_state_count_requested(reference) -> bool:
    """Whether the sectors of a prepared system keep the counts of their first solve: ``Fix_Number_Eigenvalues``
    under ``PARSEC_FIXED_STATES_BUFFER=off`` (``auto``, the default, keeps the counts a run without the keyword
    finds, with the buffer: :func:`parsec_python.models.fixed_states_buffer_setting`)."""

    from parsec_python.models import fixed_states_keep_parsec_counts

    eigensolver = getattr(getattr(reference, "input", None), "eigensolver", None)
    return fixed_states_keep_parsec_counts(eigensolver)


# The margin of the initial state count of every weighted sector over its even share (see
# CuPySymmetrySCFEigensolver._initial_sector_count).
_WEIGHTED_SECTOR_MARGIN = 0.10
# The share of a device that the count of the state storage (CuPySymmetrySCFEigensolver._state_fit_bytes)
# may take before the margin is cut (PARSEC_CUPY_SECTOR_MARGIN_BUDGET).  On 16 A100 of 80 GB the
# nanodiamond C19395H2556 counted 0.805 of a device with the full margin and peaked at 0.875 of it
# (nvidia-smi), and 8 % more basis in the same domain stopped for memory in the first Ritz step, where it
# counted about 0.87.
_SECTOR_MARGIN_BUDGET = "0.82"
# The margin of the first count of a weighted sector over its share of the valence orbitals of the atoms
# (PARSEC_WEIGHTED_FIRST_SHARE=orbitals, Symmetry/sector_shares.py): the shares of the nanodiamonds k02 to k14
# predict those of their occupied levels to the third digit.
_PREDICTED_SHARE_MARGIN = 0.03


def first_level_share(decomposition, representation: int, requested_states: int) -> float | None:
    """The predicted share of the lowest ``requested_states`` levels that weighted sector ``representation`` holds,
    from the valence orbitals that ``decomposition`` was given
    (:func:`..Symmetry.sector_shares.attach_valence_orbital_counts`), or ``None`` (the even share)."""

    counts = getattr(decomposition, "valence_orbital_counts", None)
    if counts is None:
        return None
    from ..Symmetry.sector_shares import predicted_level_shares

    shares = predicted_level_shares(counts, decomposition.sector_weights, int(requested_states))
    return None if shares is None else float(shares[int(representation)])


def irrep_units_refusal(decomposition, settings) -> str | None:
    """Why the units of irreducible representations of ``decomposition`` cannot be solved with ``settings``.

    The units with a projector (``PARSEC_ORBITAL_IRREPS``) keep their bases in the range of the projector after
    every Chebyshev filter (:mod:`.irrep_projection`): the CHEBFF and CHEBDAV first solves (CHEBDAV projects every
    filtered block it appends, random candidates included, and keeps each appended block in the range after its
    orthonormalization, ``chebdav._orthonormalize_appended_in_unit``) and the SUBSPACE passes.  ARPACK and the dense
    solver filter nothing, so those first solves are refused (``Eigensolver: chebff`` or ``chebdav``, or
    ``PARSEC_ORBITAL_IRREPS=off``).  So is a unit whose representations have no function on the grid (its
    projector's range is empty: a grid of a few points per edge of a large group,
    :attr:`..Symmetry.representations.ReflectionRepresentationDecomposition.empty_units`), with any first solve.
    ``None`` where nothing stands in the way.
    """

    projected = getattr(decomposition, "projected_sectors", ())
    if not projected:
        return None
    empty = getattr(decomposition, "empty_units", ())
    if empty:
        return (
            f"PARSEC_ORBITAL_IRREPS: the unit(s) {', '.join(map(str, empty))} of irreducible representations have no "
            f"function on this grid (the range of their projector is empty: the grid is too coarse for the "
            f"representations of its point group); PARSEC_ORBITAL_IRREPS=off solves the sectors of before"
        )
    method = getattr(settings, "initial_method", "chebff")
    if method not in ("chebff", "chebdav"):
        return (
            f"PARSEC_ORBITAL_IRREPS solves units of irreducible representations whose bases its CHEBFF and CHEBDAV "
            f"filters project; the first solve {method!r} is refused there (Eigensolver: chebff or chebdav, or "
            f"PARSEC_ORBITAL_IRREPS=off)"
        )
    return None


def sector_limit(decomposition, representation: int, count: int) -> int:
    """The most states sector ``representation`` can hold: its rows, or for a unit of irreducible representations
    (``PARSEC_ORBITAL_IRREPS``) the dimension of its projector's range.

    A unit's range holds about ``1 / [G:H]`` of its rows or more; the trace of its projector
    (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.sector_rank`, which builds its tables) is
    computed only where ``count`` comes near that (a small grid), so that a process does not build the tables of the
    units it does not solve.
    """

    size = int(decomposition.sector_size(representation))
    projected = getattr(decomposition, "sector_projected", None)
    if projected is None or not projected(representation):
        return size
    partner = getattr(decomposition, "partner_cosets", None)
    if partner is not None and partner(representation) is not None:
        # a unit on partner rows (PARSEC_ORBITAL_IRREP_ROWS=partner): its rows are the range of its projector
        return int(decomposition.solved_size(representation))
    cosets = int(getattr(decomposition.reduction, "coset_count", 1) or 1)
    if int(count) <= size // (2 * cosets):
        return size
    return int(decomposition.sector_rank(representation))


def _solved_rows_of(solver, representation: int) -> int:
    """The rows on which ``solver`` solves sector ``representation`` (``CuPySymmetrySCFEigensolver._solved_rows``:
    its own, or the partner rows of a unit, ``PARSEC_ORBITAL_IRREP_ROWS``); those of the sector for a solver built
    without them."""

    rows = getattr(solver, "_solved_rows", None)
    if rows is None:
        return int(solver.decomposition.sector_size(representation))
    return int(rows[int(representation)])


def _reduce_sector_projectors(solver, operator) -> list:
    """Full-grid projectors (or one component of their gradients) reduced to every sector ``solver`` solves.

    The sectors of ``H`` by its decomposition, a unit on partner rows (``solver._partner_units``,
    ``PARSEC_ORBITAL_IRREP_ROWS``) by its sector of ``K``
    (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.partner_decomposition`), the reduction
    its operators were built with.  ``None`` for the sectors of other ranks.
    """

    decomposition = solver.decomposition
    count = decomposition.representation_count
    partner_units = getattr(solver, "_partner_units", ())
    regular = tuple(index for index in solver._owned_representations if index not in partner_units)
    reduced = list(decomposition.reduce_nonlocal_operators(operator, regular)) if regular else [None] * count
    for representation in partner_units:
        reduced[representation] = decomposition.partner_decomposition(representation).reduce_nonlocal_operators(
            operator
        )[0]
    return reduced


def solved_sector_sizes(decomposition) -> tuple[int, ...]:
    """The rows on which every sector of ``decomposition`` is solved: its own, or for a unit on partner rows
    (``PARSEC_ORBITAL_IRREP_ROWS=partner``) those of its sector of the larger subgroup
    (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.solved_size`).  The same on every MPI
    rank, which places the sectors by these costs."""

    sizes = getattr(decomposition, "solved_sizes", None)
    if sizes is None:
        sizes = getattr(decomposition, "sector_sizes", None)
    if sizes is None:
        sizes = [decomposition.sector_size(index) for index in range(int(decomposition.representation_count))]
    return tuple(int(size) for size in sizes)


def _unit_shares(decomposition):
    """The expected shares of the states of the units of irreducible representations, ``None`` without units."""

    shares = getattr(decomposition, "sector_shares", None)
    return None if shares is None else np.asarray(shares, dtype=np.float64)


def first_sector_count(
    size: int,
    weights,
    requested_states: int,
    safety_buffer: int,
    margin: float = _WEIGHTED_SECTOR_MARGIN,
    shares=None,
    index: int | None = None,
    share: float | None = None,
) -> int:
    """The state count of a sector of ``size`` rows at its first solve (``_initial_sector_count``).

    PARSEC initeigval: nadd + nstate/nrep (integer division).  The ceil guard matters only for an unusual user
    choice nadd=0 and ensures the union contains at least the globally requested number of states.  With weighted
    sectors (a subgroup's one-dimensional sectors, ``weights`` not all 1) every sector holds about
    requested / sum(weights) of the states: the sum is the count of sectors of before.

    ``share`` (weighted sectors under ``PARSEC_WEIGHTED_FIRST_SHARE=orbitals``): the predicted share of the requested
    levels that the sector holds (:func:`first_level_share`), taken with a margin of at most 3 % instead of the
    even share with 10 %.

    ``shares`` (with ``index``): the units of irreducible representations of the full group
    (``PARSEC_ORBITAL_IRREPS``), whose shares of the states differ (Td: 1/24 for A1 and A2, 1/12 for E, 1/8 for T1
    and T2): unit ``index`` holds ``requested * share`` of them with a margin that grows as ``1/sqrt(share)``
    from ``margin`` at the largest share (the counts of the levels of one small representation scatter more).
    Where both are given the units' ``shares`` decide: the share of a unit is that of its
    representations, which the predicted share of the valence orbitals only estimates.
    """

    if shares is not None and index is not None:
        shares = np.asarray(shares, dtype=np.float64)
        share = float(shares[int(index)])
        largest = float(np.max(shares))
        widened = margin * np.sqrt(largest / share) if share > 0.0 else margin
        count = int(np.ceil(requested_states * share * (1.0 + widened))) + int(safety_buffer)
        return min(int(size), max(1, count))
    weights = np.asarray(weights, dtype=np.int64)
    shares = int(np.sum(weights))
    if share is not None and bool(np.any(weights != 1)):
        count = math.ceil(float(requested_states) * float(share) * (1.0 + min(float(margin), _PREDICTED_SHARE_MARGIN)))
        return min(int(size), max(1, count + safety_buffer))
    if bool(np.any(weights != 1)):
        # The sectors of a non-abelian subgroup hold different kinds of levels (Td in D2d: A1 with one
        # partner of E, A2 with E, and one partner of T1 or T2), not equal shares of the lowest ones: on
        # 16 A100 the A1 and T2 sectors of the nanodiamonds k14 and k15 needed 4 % more than the even
        # share, failed the spectral bracket of the first solve and were solved again with half as many
        # columns more, the first basis still held (k15: 55 GiB at the fullest GPU instead of about 25).
        # Each starts with a margin instead.
        share = -(-int(requested_states * (1.0 + margin)) // shares)
        return min(int(size), max(1, share + safety_buffer))
    count = max(
        (requested_states + shares - 1) // shares,
        requested_states // shares + safety_buffer,
    )
    return min(int(size), max(1, count))


def decomposition_first_count(
    decomposition,
    representation: int,
    size: int,
    weights,
    requested_states: int,
    safety_buffer: int,
    margin: float = _WEIGHTED_SECTOR_MARGIN,
) -> int:
    """:func:`first_sector_count` of sector ``representation`` of ``decomposition``: by the shares of its units of
    irreducible representations where it has them (bounded by :func:`sector_limit`), as before otherwise (the
    predicted share of ``PARSEC_WEIGHTED_FIRST_SHARE=orbitals`` included, :func:`first_level_share`)."""

    size = int(size)
    shares = _unit_shares(decomposition)
    if shares is None:
        return first_sector_count(
            size, weights, requested_states, safety_buffer, margin,
            share=first_level_share(decomposition, representation, requested_states),
        )
    count = first_sector_count(size, weights, requested_states, safety_buffer, margin, shares, representation)
    return min(count, sector_limit(decomposition, representation, count))


def sector_placement_costs(decomposition, filter_plan: FilterPlan | None = None) -> tuple[float, ...]:
    """The cost of every sector for its place on the MPI ranks and GPUs (``experimental/mpi_scf.py``).

    The rows of a sector times its state count at the first solve (:func:`first_sector_count` of the states and
    buffer of ``filter_plan``): the memory of its basis and the work of its filter.  Without a plan the rows alone
    (the counts of the sectors are equal but where a sector has fewer rows than its share).  Every rank computes
    the same costs from the same decomposition, so that all of them place the sectors alike.
    """

    sizes = solved_sector_sizes(decomposition)
    if filter_plan is None:
        return tuple(float(size) for size in sizes)
    weights = getattr(decomposition, "sector_weights", None)
    weights = np.ones(len(sizes), dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    return tuple(
        float(size) * float(decomposition_first_count(
            decomposition, index, size, weights, int(filter_plan.states), int(filter_plan.buffer)))
        for index, size in enumerate(sizes)
    )


def units_fit_whole(
    decomposition, filter_plan: FilterPlan | None, devices, device_bytes: int | None = None, owned=None
) -> bool:
    """Whether the units of irreducible representations (``PARSEC_ORBITAL_IRREPS``) of a process fit whole on
    single devices.

    Placed on disjoint devices, more units than devices lie whole on one device each, the costliest first
    (``experimental/mpi_scf._rank_device_groups``).  A device then holds at most the mean of the bases of the
    process's units over its devices plus the largest one, and its first solve forms one more array of the size of
    the largest (the 20^3 cube of 64,000 diamond atoms on 16 A100: a unit of 4407 states on one GPU asked for a
    second array of 51.4 GB beside its basis and ran out of memory).  This counts the bases at their first counts
    (:func:`decomposition_first_count`, FP64 real orbitals) of the units ``owned`` (those of an MPI rank,
    :func:`planned_owned_units`; ``None`` counts every unit, as a process without MPI solves them all) and
    compares ``sum / len(devices) + 2 * largest`` with the share :func:`sector_margin_budget` of the smallest of
    ``devices`` (``device_bytes``, or ``cudaMemGetInfo`` of each).  ``False`` without units, a plan, devices or
    owned units.
    """

    if _unit_shares(decomposition) is None or filter_plan is None or not devices:
        return False
    sizes = solved_sector_sizes(decomposition)
    weights = getattr(decomposition, "sector_weights", None)
    weights = np.ones(len(sizes), dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    chosen = range(len(sizes)) if owned is None else sorted({int(index) for index in owned})
    bases = [
        8.0 * float(sizes[index]) * float(decomposition_first_count(
            decomposition, index, sizes[index], weights, int(filter_plan.states), int(filter_plan.buffer)))
        for index in chosen
    ]
    if not bases:
        return False
    if device_bytes is None:
        cp, _ = require_cupy()
        totals = []
        for device_id in devices:
            with cp.cuda.Device(int(device_id)):
                totals.append(int(cp.cuda.runtime.memGetInfo()[1]))
        device_bytes = min(totals)
    need = sum(bases) / len(tuple(devices)) + 2.0 * max(bases)
    return need <= sector_margin_budget() * float(device_bytes)


def sector_bases_divisible(
    decomposition, filter_plan: FilterPlan | None = None, devices=None, device_bytes: int | None = None, owned=None
) -> tuple[bool, ...] | None:
    """Whether a CHEBFF first solve divides the basis of each sector over the devices of a group.

    The placement of the sectors on the GPUs of an MPI rank (``experimental/mpi_scf.sector_device_groups``,
    ``divisible``) spreads several sectors over all of them only where their bases are divided there.  This asks
    what :func:`distributed_state.shared_basis_devices` asks of a sector at its first counts
    (:func:`first_sector_count`), without its operator: ``PARSEC_CUPY_DISTRIBUTED_STATE`` ``off`` divides none,
    ``on`` every one, and ``auto`` (the default) those whose rows times columns squared reach the threshold of
    the generalized Ritz step (:func:`rayleigh_ritz.generalized_ritz_requested`); below it the basis stays on
    the first device of the group.  ``None`` without a plan (the counts are not known).  Every rank computes the
    same flags from the same decomposition (the units of irreducible representations: from the units it solves,
    below).

    The units of irreducible representations (``PARSEC_ORBITAL_IRREPS``) are marked not divided where the units
    that the process solves (``owned``: those of its MPI rank, :func:`planned_owned_units`; ``None`` for all)
    fit whole on single devices of the process (:func:`units_fit_whole` with ``devices``), so that a rank keeps
    them on disjoint groups of its GPUs: the pool of five units on four A100 measured 19.9 s against 16.0 s for the
    disjoint groups (nanodiamond k10, eigensolves).  Larger units follow the rule of the sectors (the 20 units of
    a cube of 64,000 diamond atoms on 16 A100 ran in the pool and ran out of memory on disjoint GPUs).  That
    choice is the layout of a rank's own units on its own GPUs (only the flags of its sectors are read); which
    rank solves which unit does not depend on it.
    """

    from .distributed_state import distributed_state_policy
    from .rayleigh_ritz import generalized_ritz_requested

    sizes = solved_sector_sizes(decomposition)
    policy = distributed_state_policy()
    if units_fit_whole(decomposition, filter_plan, devices, device_bytes, owned=owned):
        return (False,) * len(sizes)
    if policy != "auto":
        return (policy == "on",) * len(sizes)
    if filter_plan is None:
        return None
    weights = getattr(decomposition, "sector_weights", None)
    weights = np.ones(len(sizes), dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    # (a unit on partner rows takes the Ritz route of its sector of H, rayleigh_ritz.ritz_route_rows)
    partner = getattr(decomposition, "partner_cosets", None)
    return tuple(
        bool(generalized_ritz_requested(
            int(decomposition.sector_size(index)) if partner is not None and partner(index) is not None else size,
            decomposition_first_count(
                decomposition, index, size, weights, int(filter_plan.states), int(filter_plan.buffer))))
        for index, size in enumerate(sizes)
    )


# The value of PARSEC_CUPY_SECTOR_PLACEMENT where none is named (process_sector_placement_setting).
_PROCESS_SECTOR_PLACEMENT = "size"


def process_sector_placement_setting() -> str:
    """``PARSEC_CUPY_SECTOR_PLACEMENT``: how one process with several GPUs (``main.py``) places its sectors.

    ``size`` (the default) places them as the MPI full-SCF runner places the sectors of one rank
    (:func:`process_sector_device_groups`): by their cost, with the device pool where the first solve divides
    the bases, and the one sector of the identity (``PARSEC_CUPY_SINGLE_SECTOR=on``) shared by all the GPUs.
    ``cyclic`` deals sector ``s`` to GPU ``s mod`` (number of GPUs), each basis whole on its GPU, as before
    2026-11-19.  The sectors are the same; which GPU holds a basis, whether several share it, and so the order
    of the sums of the Ritz step and the density differ (round-off).  So are the state counts, unless
    ``PARSEC_CUPY_SECTOR_MARGIN=auto`` cuts the margins for memory: it judges the fit per device of the
    placement (``_state_fit_bytes``).  An MPI rank places its sectors by ``PARSEC_SECTOR_PLACEMENT`` instead.
    """

    value = os.environ.get("PARSEC_CUPY_SECTOR_PLACEMENT", _PROCESS_SECTOR_PLACEMENT).strip().lower()
    value = value or _PROCESS_SECTOR_PLACEMENT
    if value not in {"size", "cyclic"}:
        raise ValueError(f"PARSEC_CUPY_SECTOR_PLACEMENT must be size or cyclic, not {value!r}")
    return value


# The basis bytes per GPU of the mean sector below which one process keeps disjoint device groups instead of
# the device pool (PARSEC_CUPY_SECTOR_POOL_MIN_BYTES, process_pool_min_bytes).
_PROCESS_POOL_MIN_BYTES = 24 * 2**20


def process_pool_min_bytes() -> int:
    """``PARSEC_CUPY_SECTOR_POOL_MIN_BYTES``: the least basis per GPU and sector of the device pool of one process.

    The device pool solves the sectors one after another, each basis shared by all the GPUs; it saves the
    imbalance of disjoint groups but adds the exchanges and synchronizations of a shared basis to every sector
    it solves, whatever its size.  One process (:func:`process_sector_device_groups`) takes it only where the
    mean sector gives every GPU at least this many bytes of basis (:func:`process_pool_share_bytes`), and since
    2026-11-21 so do the GPUs of each rank of the MPI runner under its launch settings (``PARSEC_CUPY_DEVICE_RANDOM=1``
    or ``PARSEC_CUPY_DISTRIBUTED_FILTER=1``, ``experimental/mpi_scf.runner_pool_floor_applies``; under the code
    defaults of both the runner keeps the memory rule alone).  A
    nonnegative integer of bytes; ``0`` takes the pool by the memory rule alone in one process.  The ranks of the
    runner also ask the pool to save ``PARSEC_MPI_SECTOR_POOL_MIN_GAIN`` of the fullest GPU since 2026-11-22
    (``experimental/mpi_scf.runner_pool_min_gain``): their memory rule alone needs ``0`` together with
    ``PARSEC_MPI_SECTOR_POOL_MIN_GAIN=0.05``.
    """

    raw = os.environ.get("PARSEC_CUPY_SECTOR_POOL_MIN_BYTES", "").strip()
    if not raw:
        return _PROCESS_POOL_MIN_BYTES
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(
            f"PARSEC_CUPY_SECTOR_POOL_MIN_BYTES must be a nonnegative integer number of bytes, not {raw!r}"
        ) from error
    if value < 0:
        raise ValueError(
            f"PARSEC_CUPY_SECTOR_POOL_MIN_BYTES must be a nonnegative integer number of bytes, not {raw!r}"
        )
    return value


def process_pool_share_bytes(costs, device_count: int) -> float:
    """The basis bytes that the mean sector of ``costs`` gives each of ``device_count`` GPUs in the device pool.

    ``costs`` are those of :func:`sector_placement_costs` with a filter plan: the rows of a sector times its
    first state count, counted here as FP64 values.
    """

    costs = tuple(float(cost) for cost in costs)
    return 8.0 * sum(costs) / (len(costs) * int(device_count))


def process_sector_device_groups(
    decomposition,
    device_ids,
    filter_plan: FilterPlan | None = None,
    *,
    divided: bool,
    notes: list[str] | None = None,
    channels: int = 1,
) -> dict[int, tuple[int, ...]] | None:
    """The devices of every sector of one process with several GPUs, or ``None`` for the cyclic deal of before.

    ``PARSEC_CUPY_SECTOR_PLACEMENT=size`` (:func:`process_sector_placement_setting`) with two devices or more:
    the groups that the MPI full-SCF runner gives the sectors of a rank that owns all of them
    (``experimental/mpi_scf._rank_device_groups``, by the costs of :func:`sector_placement_costs`).  At most
    as many sectors as devices take disjoint groups in proportion to their costs; more sectors go to the
    devices costliest first.  Every sector spreads over all the devices instead, solved one after another (the
    device pool, ``PARSEC_SECTOR_DEVICE_POOL=auto``), where that lowers the fullest device by more than 5 % and
    the first solve divides every basis over the devices of a group: ``divided`` (``Eigensolver: chebff``)
    and every sector marked by :func:`sector_bases_divisible`.  One process also asks that
    the mean sector give every device at least ``PARSEC_CUPY_SECTOR_POOL_MIN_BYTES`` of basis
    (:func:`process_pool_min_bytes`; not judged without ``filter_plan``, whose counts the costs need): below it
    the shared bases cost more time than the imbalance of disjoint groups, and their memory matters nowhere.
    Since 2026-11-29 one process keeps the disjoint groups wherever they fit the devices
    (``PARSEC_CUPY_SECTOR_POOL_MIN_GAIN=auto``, ``Eigensolvers/process_pool.py``; ``channels``: the spin channels
    whose bases a device holds).
    The ranks of the runner ask it only under ``PARSEC_CUPY_DEVICE_RANDOM=1`` or ``PARSEC_CUPY_DISTRIBUTED_FILTER=1``
    (since 2026-11-21, ``experimental/mpi_scf.runner_pool_floor_applies``).
    One sector (the identity of ``PARSEC_CUPY_SINGLE_SECTOR=on``) gets all the devices.  A group of several
    devices shares the basis of its sector where :func:`distributed_state.shared_basis_devices` allows it, and
    the first device of a group holds the sector otherwise.  ``None`` under ``cyclic`` or with one device:
    sector ``s`` on device ``s mod len(device_ids)``, as before.  ``notes`` (a list) receives the reason of a
    pool decision for the backend details.
    """

    devices = tuple(int(device) for device in device_ids)
    if len(devices) < 2 or process_sector_placement_setting() == "cyclic":
        return None
    from ..experimental.mpi_scf import _rank_device_groups

    count = int(decomposition.representation_count)
    costs = sector_placement_costs(decomposition, filter_plan)
    divisible = sector_bases_divisible(decomposition, filter_plan)
    pool = bool(divided) and (divisible is None or all(bool(flag) for flag in divisible))
    groups = _rank_device_groups(tuple(range(count)), costs, devices, pool=pool)
    pooled = count > 1 and all(tuple(groups[sector]) == devices for sector in range(count))
    if pooled and filter_plan is not None:
        floor = process_pool_min_bytes()
        share = process_pool_share_bytes(costs, len(devices))
        if share < floor:
            groups = _rank_device_groups(tuple(range(count)), costs, devices, pool=False)
            reason = "disjoint groups: the device pool would give"
        else:
            reason = "device pool:"
        if notes is not None:
            notes.append(
                f"{reason} {share / 2**20:.1f} MiB of basis per GPU per sector, "
                f"{'below' if share < floor else 'at least'} PARSEC_CUPY_SECTOR_POOL_MIN_BYTES = {floor / 2**20:g} MiB"
            )
        if share >= floor:
            # The pool only where it saves enough of the fullest GPU, or where the disjoint groups do not fit
            # (PARSEC_CUPY_SECTOR_POOL_MIN_GAIN, Eigensolvers/process_pool.py)
            from .process_pool import keep_disjoint_groups

            disjoint = _rank_device_groups(tuple(range(count)), costs, devices, pool=False)
            if keep_disjoint_groups(costs, devices, disjoint, channels=channels, notes=notes):
                groups = disjoint
    return {int(sector): tuple(int(device) for device in groups[sector]) for sector in range(count)}


def process_placement_record(groups, device_ids, count: int) -> str:
    """The placement of the sectors of one process as the backend details list it."""

    devices = tuple(int(device) for device in device_ids)
    if not groups:
        if len(devices) < 2:
            return f"all {int(count)} sectors on CUDA device {devices[0] if devices else 0}"
        return f"cyclic: sector s on CUDA device s mod {len(devices)} (devices {','.join(map(str, devices))})"
    by_group: dict[tuple[int, ...], list[int]] = {}
    for sector in range(int(count)):
        by_group.setdefault(tuple(groups[sector]), []).append(sector)
    parts = [
        f"sectors {' '.join(map(str, sectors))} on CUDA device{'s' if len(group) > 1 else ''} "
        f"{','.join(map(str, group))}"
        for group, sectors in by_group.items()
    ]
    pooled = len(by_group) == 1 and len(next(iter(by_group))) == len(devices) and int(count) > 1
    return "size: " + "; ".join(parts) + (" (device pool, solved in turn)" if pooled else "")
def planned_owned_units(decomposition, mpi_context, devices, costs=None) -> tuple[int, ...] | None:
    """The units of irreducible representations that this MPI rank will solve, as ``configure`` assigns them.

    The keys of ``mpi_context.planned_groups`` (no MPI call: the same placement by ``costs`` that ``configure``
    makes), for :func:`units_fit_whole`.  ``None`` without units (``PARSEC_ORBITAL_IRREPS`` off: nothing is
    asked), without a context that places by costs, or where the placement fails (``configure`` then reports the
    error of every rank together).
    """

    if mpi_context is None or _unit_shares(decomposition) is None:
        return None
    planned = getattr(mpi_context, "planned_groups", None)
    if not callable(planned) or not getattr(mpi_context, "accepts_sector_costs", False):
        return None
    try:
        groups = planned(int(decomposition.representation_count), tuple(devices), costs=costs)
    except Exception:  # noqa: BLE001 - configure reports it on every rank
        return None
    return tuple(sorted(int(sector) for sector in groups))


def unit_device_ids(decomposition, filter_plan: FilterPlan | None, device_ids) -> tuple[int, ...] | None:
    """The GPU of every unit of irreducible representations in one process without an MPI context.

    Such a process spreads its sectors over its GPUs in turn (sector ``s`` on device ``s % n``).  The units
    (``PARSEC_ORBITAL_IRREPS``) have unequal costs, and five of them on four GPUs in turn put the T2 unit of Td
    beside the A1 unit; here the costliest goes first to the GPU that then holds the least
    (``experimental/mpi_scf._fill_groups`` with :func:`sector_placement_costs`): T1, T2, E and A1 + A2 on four.
    ``None`` without units, with one GPU, or with at most as many units as GPUs (the GPUs in turn, as before).
    """

    device_ids = tuple(int(device) for device in device_ids)
    count = int(decomposition.representation_count)
    if _unit_shares(decomposition) is None or len(device_ids) < 2 or count <= len(device_ids):
        return None
    from ..experimental.mpi_scf import _fill_groups

    filled = _fill_groups(sector_placement_costs(decomposition, filter_plan), (1,) * len(device_ids))
    if filled is None:
        return None
    members, _ = filled
    owners = [device_ids[0]] * count
    for device, items in zip(device_ids, members, strict=True):
        for sector in items:
            owners[sector] = device
    return tuple(owners)


def _first_solve_divides_bases(solver: Any, representation: int) -> bool:
    """Whether the first solve of a sector divides its basis (CHEBFF) over a group of devices or ranks.

    The memory rules of ``solver`` (a :class:`CuPySymmetrySCFEigensolver`) count before that solve, when the
    sector solvers still hold the settings of their construction (CHEBFF, whatever the input names): an MPI
    context says what the input names (``divided_bases``, which the full-SCF runner sets from its
    ``Eigensolver``), and so does the driver of one process that placed its sectors by size
    (``process_divided_bases``, :func:`process_sector_device_groups`); without either, the settings of the
    sector solver are read, as before.
    """

    divided = getattr(getattr(solver, "mpi_context", None), "divided_bases", None)
    if divided is None:
        divided = getattr(solver, "process_divided_bases", None)
    if divided is not None:
        return bool(divided)
    return getattr(
        getattr(solver._solvers[representation], "settings", None), "initial_method", "chebff"
    ) == "chebff"


def sector_scheduler_setting(mpi_context: Any | None = None, owned_representations=()) -> str:
    """``PARSEC_CUPY_SECTOR_SCHEDULER`` (``sequential``, the default, or ``streams``) as this process takes it.

    The sectors of a rank whose group of MPI ranks shares their bases (``mpi_context.shared``) run every
    collective of their solves on the one communicator of the group (``sector_comm``) and share one set of
    round buffers (``mpi_shared_basis.attach_shared_group``): a rank that solves several of them solves them one
    after another, ``sequential`` whatever was named, since sectors on threads of their own would interleave
    their collectives differently on the ranks of the group.
    """

    scheduler = os.environ.get("PARSEC_CUPY_SECTOR_SCHEDULER", "sequential").strip().lower()
    if scheduler not in {"streams", "sequential"}:
        raise ValueError("PARSEC_CUPY_SECTOR_SCHEDULER must be 'streams' or 'sequential'")
    if (scheduler == "streams" and getattr(mpi_context, "shared", False)
            and len(tuple(owned_representations)) > 1):
        return "sequential"
    return scheduler


def sector_margin_policy() -> str:
    """``PARSEC_CUPY_SECTOR_MARGIN``: ``auto`` (the default) or ``fixed``.

    ``auto`` cuts the margin of the first state counts of weighted sectors
    where the full margin would take more than the budget of a device
    (:func:`sector_margin_budget`), down to none, and lets a sector so cut
    that misses states grow by its estimated deficit from a new start
    (:func:`bracket_deficits`).  ``fixed`` keeps the full margin and the
    growth of before everywhere.  A run whose devices hold the full margin
    is the same under both.
    """

    value = os.environ.get("PARSEC_CUPY_SECTOR_MARGIN", "auto").strip().lower() or "auto"
    if value not in {"auto", "fixed"}:
        raise ValueError("PARSEC_CUPY_SECTOR_MARGIN must be auto or fixed")
    return value


def sector_margin_budget() -> float:
    """``PARSEC_CUPY_SECTOR_MARGIN_BUDGET``: the share of a device for the counted states, in (0, 1]."""

    value = float(os.environ.get("PARSEC_CUPY_SECTOR_MARGIN_BUDGET", _SECTOR_MARGIN_BUDGET))
    if not 0.0 < value <= 1.0:
        raise ValueError("PARSEC_CUPY_SECTOR_MARGIN_BUDGET must be in (0, 1]")
    return value


def sector_growth_release_setting() -> str:
    """``PARSEC_CUPY_SECTOR_GROWTH_RELEASE``: ``auto`` (the default) or ``off``.

    A sector that misses states in the spectral bracket
    (:meth:`CuPySymmetrySCFEigensolver._ensure_spectral_bracket`) is solved
    again with more states by a first solve, which from random vectors reads
    nothing of the basis it replaces (where a CHEBFF solve starts from the saved
    vectors, ``PARSEC_CUPY_SECTOR_WARM_GROWTH``, the basis waits on the host and leaves
    the devices under either value).  ``auto`` gives that basis back before the new one is
    formed, for every growing sector, as the sectors whose margin was cut
    did already.  ``off`` keeps the basis of a sector that grows by half
    until its new one is formed, as before: its devices then hold both, 2.5
    times the states of the sector (a 22^3 diamond cell on 16 A100 ran out
    of memory there).  Neither changes a result.  An ARPACK solve continues
    the LAPACK seed of the saved state, which it keeps under either.
    """

    value = os.environ.get("PARSEC_CUPY_SECTOR_GROWTH_RELEASE", "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError("PARSEC_CUPY_SECTOR_GROWTH_RELEASE must be auto or off")
    return value


def cut_sectors_first_setting() -> str:
    """``PARSEC_CUPY_CUT_SECTORS_FIRST``: ``auto`` (the default) or ``off``.

    In a round of the spectral bracket in which sectors whose margin was cut
    for memory (:func:`sector_margin_policy`) miss states, ``auto`` grows
    those alone, from a new start, and tests the bracket again with their
    new states before any other sector grows.  The states they miss lie
    below the cutoff of that round, which therefore lies too high, so that
    a sector that holds every state below the true cutoff can fail it too:
    a 22^3 diamond cell on 16 A100 grew a sector of another rank by half in
    the same round of its second step (a first solve of 1.5 times its
    states, which ran out of memory beside its former basis).  ``off``
    grows every failing sector in the same round, as before.  A run whose
    margins are not cut is the same under both.
    """

    value = os.environ.get("PARSEC_CUPY_CUT_SECTORS_FIRST", "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError("PARSEC_CUPY_CUT_SECTORS_FIRST must be auto or off")
    return value


def regrown_trim_setting() -> str:
    """``PARSEC_CUPY_REGROWN_SECTOR_TRIM``: ``auto`` (the default) or ``off``.

    A sector whose margin was cut for memory and that misses states grows
    from a new start (:meth:`CuPySymmetrySCFEigensolver._ensure_spectral_bracket`):
    its states are then those of a first solve, whose uppermost Ritz values
    lie above the levels they stand for.  The trim of PARSEC that follows
    every step (:meth:`CuPySymmetrySCFEigensolver._trim_sector_states_like_parsec`)
    keeps at most six of its states above those selected; the next pass
    lowers them below the cutoff, and the sector grows from a new start
    again.  A 22^3 diamond cell on 16 A100 did so in every step from its
    second on (67 to 177 s of eigensolves a step against 18 s), and its SCF
    diverged; with ``auto`` it converged in 18 steps to the energy of the
    full margin.  ``auto`` leaves the states of a sector that grew from a
    new start untrimmed in that step, so that the next pass refines all of
    them; the trims of the later steps apply as before.  ``off`` trims it in
    the same step, as before.  A run whose margins are not cut is the same
    under both.
    """

    value = os.environ.get("PARSEC_CUPY_REGROWN_SECTOR_TRIM", "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError("PARSEC_CUPY_REGROWN_SECTOR_TRIM must be auto or off")
    return value


def identity_sector_states_setting() -> str:
    """``PARSEC_IDENTITY_SECTOR_STATES``: ``auto`` (the default) or ``off``.

    One sector of the identity stands for the full grid of a structure without
    a point group (``PARSEC_CUPY_SINGLE_SECTOR``: the sector of the MPI
    full-SCF runner, ``on`` in one process, and the shared full grid of a spin
    fallback).  Its first solve takes the states of the full grid,
    ``States_Num`` plus the buffer; the trim that follows every step of the
    sectors (:meth:`CuPySymmetrySCFEigensolver._trim_sector_states_like_parsec`,
    the lowest ``States_Num - 1`` plus at most the buffer per sector) then
    left it one state fewer than the full grid, whose later filters keep all
    of them.  The filter of the next step starts at the largest Ritz value
    that is kept, so the two routes took different SCF steps from the second
    on, and an SCF stopped at a loose criterion gave different totals (CO at
    5e-5 Ry: -43.27051923 against -43.27040822 Ry in 33 and 24 steps; both
    -43.270526327479 at 1e-9 Ry).  ``auto`` keeps the states of the first
    solve in such a sector, as the full grid does; ``off`` trims it as before.
    Sectors of a point group are trimmed under both.
    """

    value = os.environ.get("PARSEC_IDENTITY_SECTOR_STATES", "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError("PARSEC_IDENTITY_SECTOR_STATES must be auto or off")
    return value


def weighted_state_count_setting() -> str:
    """``PARSEC_WEIGHTED_STATE_COUNT``: ``auto`` (the default since 2026-11-22) or ``off``.

    The states that weighted sectors return to the SCF are the lowest of their global order that hold ``States_Num``
    states counted with their weights (:meth:`CuPySymmetrySCFEigensolver._leading_states`).  The last of them can
    hold more partners than are left (a level of weight 3 at the top of the window where one state is left): under
    ``off``, as before, all its partners enter the Fermi level, the occupations, the density and the energy, so the
    run occupies more states than ``States_Num`` (19 instead of 17 in conventional bcc Na 2x2x2).  Where those states
    take part of the electrons (Fermi smearing, a window that ends near the Fermi level) the energy differed from that
    of the full grid with ``States_Num`` states: 8.7e-9 Ry at 300 K, 2.6e-4 Ry at 1000 K and 3.8e-3 Ry at 3000 K in
    that cell, where the full grid takes ``States_Num`` states and with them some partners of that level.  ``auto``
    lets the level that the window ends in share the states that are left, each of its solved states by its weight
    (:meth:`CuPySymmetrySCFEigensolver._weighted_selection`), so that the weights add up to ``States_Num`` as the full
    grid counts its states and its density stays symmetric.  Runs with ``occup.in`` and the spin channels keep the
    whole level; a window that ends between whole levels is the same under both values.
    """

    value = os.environ.get("PARSEC_WEIGHTED_STATE_COUNT", "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError("PARSEC_WEIGHTED_STATE_COUNT must be auto or off")
    return value


# The bounds of the width of a level at the end of the window (Ry, times max(1, |e|)): weighted_level_width.
WEIGHTED_LEVEL_WIDTH_BOUNDS = (1.0e-4, 1.0e-3)
# The width (Ry, times max(1, |e|)) within which any two solved states count as one level at the end of the window.
WEIGHTED_LEVEL_EXACT = 1.0e-8


def weighted_level_width(tolerance: float | None, energy: float) -> float:
    """The width (Ry) within which solved states belong to the level that the window ends in, at energy ``energy``.

    ``tolerance`` is the eigensolver tolerance of the run (``Diag_Tolerance``, 1e-4 if unknown): states closer than
    the accuracy of their eigenvalues cannot be told apart.  The partners of one level that two solved states of a
    sector hold differ by the error of those states, which the Chebyshev filters near the top of the window leave
    them, far more than rounding: 8e-7 to 4.3e-5 Ry in conventional bcc Na 2x2x2 at the default tolerance 1e-4, up to
    8.7e-5 Ry after a CHEBFF first solve.  The later SCF steps filter once per step whatever ``Diag_Tolerance`` is
    (CHEBFF at ``Diag_Tolerance`` 1e-8 left the pair 1.7e-8 Ry apart: a width of 1e-8 Ry did not converge in 150
    steps), so the width is ``tolerance max(1, |e|)`` but at least 1e-4 and at most 1e-3 times ``max(1, |e|)``
    (:data:`WEIGHTED_LEVEL_WIDTH_BOUNDS`).  At 1e-10 Ry a width of 1e-4 Ry gave the energies of 1e-8 Ry bit for bit
    in that cell.
    """

    floor, cap = WEIGHTED_LEVEL_WIDTH_BOUNDS
    value = 1.0e-4 if tolerance is None else float(tolerance)
    return min(max(value, floor), cap) * max(1.0, abs(float(energy)))


def regrown_count(count: int, increment: int) -> int:
    """The count of a sector after one growth from a new start at most (:meth:`_ensure_spectral_bracket`)."""

    return int(count) + int(increment) + -(-2 * int(count) // 100)


def largest_fitting_fraction(fit_bytes, totals, budget, low, high, steps=64, increment=None) -> float:
    """The largest ``f`` in ``[0, 1]`` (to ``1/steps``) whose counts fit the budget on every device.

    ``low`` and ``high`` are the counts without and with the full margin;
    the counts of ``f`` are ``low + floor(f (high - low))``.
    ``fit_bytes(counts)`` returns the counted bytes per device, ``totals``
    the memory per device.  With ``increment`` the counts are weighed after
    one growth (:func:`regrown_count`): a sector cut short that grows once
    still fits.  1 where the full margin fits, 0 where not even the counts
    without margin fit.
    """

    def counts(fraction):
        chosen = [int(a) + int(fraction * (int(b) - int(a))) for a, b in zip(low, high)]
        if increment is None or fraction >= 1.0:
            return chosen
        return [regrown_count(count, increment) for count in chosen]

    def fits(fraction):
        used = fit_bytes(counts(fraction))
        return all(used[device] <= budget * totals[device] for device in used)

    if fits(1.0):
        return 1.0
    if not fits(0.0):
        return 0.0
    lo, hi = 0, steps
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if fits(middle / steps):
            lo = middle
        else:
            hi = middle
    return lo / steps


def bracket_deficits(values, weights, requested, failing) -> dict[int, int]:
    """Estimated states that each failing sector lacks below the cutoff of all sectors.

    ``values[s]`` are the ascending computed values of sector ``s``, which
    counts ``weights[s]`` times; ``requested`` is the weighted count of the
    lowest states asked for.  A sector that brackets the cutoff holds every
    state of its own below its last value.  A failing sector (its last value
    at or below the cutoff of the union) is continued past its last value
    with its density of states between the values at a half and at four
    fifths of its count, which a first solve has converged: its uppermost
    Ritz values lie above the levels they stand for and closer together, and
    their density would overstate the deficit.  The cutoff is the lowest
    energy at which the weighted counts reach ``requested``: every missing
    state of a failing sector lies below the cutoff of the union and lowers
    it.  The deficit of a failing sector is its continued count there less
    what it holds.
    """

    arrays = [np.sort(np.asarray(v, dtype=np.float64)) for v in values]
    weights = [int(w) for w in weights]
    failing = [int(s) for s in failing]
    slopes = {}
    for sector in failing:
        array = arrays[sector]
        if array.size >= 16:
            first, last = array.size // 2, (4 * array.size) // 5
        else:
            first, last = 0, array.size - 1
        span = float(array[last] - array[first]) if last > first else 0.0
        slopes[sector] = (last - first) / span if span > 0 else float(max(1, last - first))

    def count(energy):
        total = 0.0
        for sector, array in enumerate(arrays):
            held = int(np.searchsorted(array, energy, side="right"))
            if sector in slopes and energy > array[-1]:
                held = array.size + slopes[sector] * (energy - float(array[-1]))
            total += weights[sector] * held
        return total

    union = np.sort(np.concatenate(arrays))
    high = float(union[-1])
    low = min(float(arrays[sector][-1]) for sector in failing)
    if count(low) >= requested:
        cutoff = low
    else:
        for _ in range(100):
            middle = 0.5 * (low + high)
            if count(middle) >= requested:
                high = middle
            else:
                low = middle
        cutoff = high
    return {
        sector: int(np.ceil(max(0.0, slopes[sector] * (cutoff - float(arrays[sector][-1])))))
        for sector in failing
    }


class CuPySymmetrySCFEigensolver:
    """Merge persistent wedge eigensolvers into one SCF eigensolver callable.

    ``fixed_state_count`` is ``Fix_Number_Eigenvalues`` under
    ``PARSEC_FIXED_STATES_BUFFER=off`` (set by the driver that prepared the
    system; see :meth:`_fix_sector_states`); ``fixed_state_buffer`` the
    working buffer the sectors take back under ``Fix_Number_Eigenvalues``
    with ``auto``, whose settings arrive without one
    (:func:`parsec_python.models.fixed_states_sector_buffer`).
    """

    fixed_state_count = False
    fixed_state_buffer = 0

    def __init__(
        self,
        full_operator: Any,
        negative_laplacian: Any,
        nonlocal_operator: NonlocalProjectorOperator,
        decomposition: ReflectionRepresentationDecomposition,
        *,
        timing_stats: CuPyTimingStats,
        local_potential_getter: Callable[[], np.ndarray] | None = None,
        operator_cache_directory: Path | None = None,
        kinetic_cache_key: str | None = None,
        decomposition_cache_key: str | None = None,
        mpi_context: Any | None = None,
        filter_plan: FilterPlan | None = None,
        process_device_group: bool = False,
        sector_device_groups: dict[int, tuple[int, ...]] | None = None,
        divided_bases: bool | None = None,
    ) -> None:
        self.full_operator = full_operator
        self.decomposition = decomposition
        self.timing_stats = timing_stats
        self._local_potential_getter = local_potential_getter
        self._state: CuPySymmetryEigvalState | None = None
        self._sector_counts: list[int] | None = None
        self._solvers: list[CuPyEigvalSolver] = []
        self._operators: list[CuPyHamiltonian] = []
        self._sector_timing_stats: list[CuPyTimingStats] = []
        self.scheduler_batches = 0
        self.scheduler_wall_seconds = 0.0
        self.memory_allocator_policy = "cupy default pool (not evaluated)"
        self.sector_state_storage = "device"
        # Per device, what ``auto`` held against its memory (see
        # ``_state_fit_bytes``); ``None`` where no ``auto`` asked, and
        # where it decided by the former rule, which counts no such bytes.
        self.state_fit_bytes: dict[int, int] | None = None
        # Of sector states kept on the host: the staging, the host buffers
        # of the sectors where it has them, and per sector the calls and
        # seconds of its moves (see ``spill_staging``).
        self._spill_staging: str | None = None
        self._spill_buffers: SpillBuffers | None = None
        self._spill_seconds: dict[int, list] = {}
        self._previous_memory_allocator = None
        self._memory_allocator_evaluated = False
        self.mpi_context = mpi_context
        self._mpi_latest_results = {}
        # The results of the last solve of every sector of this rank, kept for
        # a hybrid's exchange (experimental/mpi_scf.py, retain_orbitals).
        self._mpi_retained_results = {}
        # Sector -> [later passes, later passes that filtered in FP32].
        self._later_filter_passes: dict[int, list[int]] = {}
        # PARSEC_CUPY_RITZ_HANDOVER and its knobs, read when the solver is
        # built so that a value they do not know stops the run here; and,
        # per sector, what its Ritz steps handed over (_record_handover).
        self.ritz_handover_policy = validate_handover_settings()
        # PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ, read here for the same reason
        from .chebff import _generalized_cycles_requested

        _generalized_cycles_requested()
        self._handover_passes: dict[int, dict] = {}
        # Read by the spectral bracket where a sector grows: a value they do not know stops the run here.
        sector_growth_release_setting()
        cut_sectors_first_setting()
        regrown_trim_setting()
        # (and of one sector of the identity, which keeps the states of the full grid)
        self.identity_sector_states = identity_sector_states_setting()
        sector_warm_growth_setting()
        warm_growth_host_setting()
        # (and the count of the states the SCF receives, PARSEC_WEIGHTED_STATE_COUNT)
        weighted_state_count_setting()

        # A unit of irreducible representations without a function on the grid stops the run before its sizes
        # place the sectors (the driver refuses it earlier, with the first solve of the input).
        refusal = irrep_units_refusal(decomposition, None)
        if refusal is not None:
            raise ValueError(refusal)

        cp, _ = require_cupy()
        self._primary_device_id = int(cp.cuda.Device().id)
        device_ids = selected_device_ids(self._primary_device_id)
        self.device_ids = device_ids
        self._owned_representations = tuple(range(decomposition.representation_count))
        self.sector_device_groups = {}
        if mpi_context is not None:
            # The ranks and GPUs of the sectors are chosen by their costs (experimental/mpi_scf.py,
            # PARSEC_SECTOR_PLACEMENT); the driver planned the device of its Hartree objects from the same costs.
            if getattr(mpi_context, "accepts_sector_costs", False):
                # The GPUs of a rank pool several sectors only where their bases are divided over them (units of
                # irreducible representations: where this rank's own units do not fit whole on single devices).
                costs = sector_placement_costs(decomposition, filter_plan)
                self.sector_device_groups = mpi_context.configure(
                    decomposition.representation_count, device_ids,
                    costs=costs,
                    divisible=sector_bases_divisible(
                        decomposition, filter_plan, device_ids,
                        owned=planned_owned_units(decomposition, mpi_context, device_ids, costs)))
            else:
                self.sector_device_groups = mpi_context.configure(decomposition.representation_count, device_ids)
            self._owned_representations = mpi_context.owned_sectors
        elif process_device_group and decomposition.representation_count == 1 and len(device_ids) > 1:
            # One sector of the identity whose basis the GPUs of this process share (the full grid of both channels
            # of a spin-polarized run that left its sectors, PARSEC_SPIN_FALLBACK_SHARED; distributed_state decides
            # whether the basis is divided where it is solved), as one rank of the runner shares a sector over the
            # GPUs of its node.
            self.sector_device_groups = {0: tuple(int(device) for device in device_ids)}
        # Whether the first solve divides the bases of the groups of one process (process_sector_device_groups);
        # None where it placed none (read as before, _first_solve_divides_bases).
        self.process_divided_bases = None
        if mpi_context is None and sector_device_groups:
            # One process with several GPUs whose driver placed the sectors by size (PARSEC_CUPY_SECTOR_PLACEMENT).
            count = int(decomposition.representation_count)
            groups = {int(sector): tuple(int(device) for device in group)
                      for sector, group in dict(sector_device_groups).items()}
            if (sorted(groups) != list(range(count))
                    or any(not group or len(set(group)) != len(group) or not set(group) <= set(device_ids)
                           for group in groups.values())):
                raise ValueError(
                    f"the sector device groups {groups!r} do not place {count} sectors on the devices {device_ids}"
                )
            self.sector_device_groups = groups
            self.process_divided_bases = None if divided_bases is None else bool(divided_bases)
        # One process with the units of irreducible representations: by cost instead of in turn (PARSEC_ORBITAL_IRREPS).
        # Where the driver placed the sectors of this process by size (PARSEC_CUPY_SECTOR_PLACEMENT=size,
        # whose costs count the states of the units, sector_placement_costs) or shared one sector over its GPUs, that
        # placement stands and this one is not made; under cyclic the units go by cost.
        unit_devices = (
            None if mpi_context is not None or self.sector_device_groups
            else unit_device_ids(decomposition, filter_plan, device_ids)
        )
        if mpi_context is not None:
            self.placement_record = None
        elif unit_devices is not None:
            by_unit = {sector: (int(device),) for sector, device in enumerate(unit_devices)}
            record = process_placement_record(by_unit, device_ids, decomposition.representation_count)
            self.placement_record = "units by cost (PARSEC_ORBITAL_IRREPS): " + record.partition(": ")[2]
        else:
            self.placement_record = process_placement_record(
                self.sector_device_groups, device_ids, decomposition.representation_count
            )
        self._sector_device_ids = tuple(
            self.sector_device_groups[index][0]
            if index in self.sector_device_groups
            else (unit_devices[index] if unit_devices is not None else device_ids[index % len(device_ids)])
            for index in range(decomposition.representation_count)
        )
        # Several sectors of a shared group of ranks are solved one after another (their collectives share one
        # communicator), whatever PARSEC_CUPY_SECTOR_SCHEDULER names.
        scheduler = sector_scheduler_setting(mpi_context, self._owned_representations)
        requested_streams = int(
            os.environ.get(
                "PARSEC_CUPY_SECTOR_STREAMS",
                str(decomposition.representation_count),
            )
        )
        if requested_streams < 1:
            raise ValueError("PARSEC_CUPY_SECTOR_STREAMS must be positive")
        self.scheduler_workers = (
            min(len(device_ids), decomposition.representation_count)
            if len(device_ids) > 1 and scheduler == "sequential"
            else 1
            if scheduler == "sequential"
            else min(requested_streams, decomposition.representation_count)
        )
        self.scheduler_mode = (
            "sequential"
            if self.scheduler_workers == 1
            else "multi-gpu"
            if len(device_ids) > 1
            else "cuda-streams"
        )
        self._serial_per_device = scheduler == "sequential" and len(device_ids) > 1
        if getattr(mpi_context, "nested", False):
            # The shared bases of a rank spread over all its devices (Eigensolvers/mpi_nested_basis.py): every
            # sector of the rank is solved on the calling thread, one after another, since that thread alone calls
            # MPI for the device threads of each step (as one device per rank does: one worker, no batches).
            self.scheduler_workers = 1
            self.scheduler_mode = "sequential"
            self._serial_per_device = False
        self._streams = []
        for representation, device_id in enumerate(self._sector_device_ids):
            if representation not in self._owned_representations:
                self._streams.append(None)
                continue
            with cp.cuda.Device(device_id):
                self._streams.append(
                    cp.cuda.Stream.null
                    if self.scheduler_workers == 1
                    else cp.cuda.Stream(non_blocking=True)
                )
        self._executor = (
            None
            if self.scheduler_workers == 1
            else ThreadPoolExecutor(
                max_workers=self.scheduler_workers,
                thread_name_prefix="parsec-cuda-sector",
            )
        )
        # Devices on which a finished sector returns the unused pool blocks
        # of its stream (see ``sector_pool_release_requested``): those that
        # solve several sectors of this process one after another, each on
        # a stream of its own.  The sectors of a single device share the
        # default stream, where a freed block serves the next one already.
        release = sector_pool_release_requested() and self._serial_per_device
        # The limit of that release and of the density step is next read
        # when the first sector has been solved: a value that neither can
        # use is refused here, by every solver.  So is the multiple at which
        # the Ritz step cuts its Gram products, which a sector on one device
        # first reads behind its first filter.
        _pool_release_orbital_bytes()
        gram_multiple()
        self.pool_release_devices = tuple(sorted({
            self._sector_device_ids[representation]
            for representation in self._owned_representations
            if release and self._device_sector_count(representation) > 1
        }))
        # Per device: the releases and the bytes that went back to the driver.
        self._pool_releases = {
            device_id: [0, 0] for device_id in self.pool_release_devices
        }
        self.bound_schedule = os.environ.get("PARSEC_CUPY_BOUND_SCHEDULE", "inline").strip().lower()
        if self.bound_schedule not in {"inline", "before_sectors"}:
            raise ValueError("PARSEC_CUPY_BOUND_SCHEDULE must be inline or before_sectors")
        self._precompute_bounds = self.bound_schedule == "before_sectors"
        collective_lanczos_requested = os.environ.get(
            "PARSEC_CUPY_COLLECTIVE_LANCZOS", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        # Narrow one-vector Lanczos kernels underfill the GPU.  Overlap only
        # those independent representation bounds; the large Chebyshev and
        # orthogonalization phases retain the measured-fast sequential policy.
        self.collective_lanczos = bool(
            collective_lanczos_requested
            and not self._precompute_bounds
            and self.scheduler_workers == 1
            and decomposition.representation_count > 1
        )
        self._bound_streams = (
            [cp.cuda.Stream.null] * decomposition.representation_count
            if not self.collective_lanczos
            else [
                cp.cuda.Stream(non_blocking=True)
                for _ in range(decomposition.representation_count)
            ]
        )
        self._bound_executor = (
            None
            if not self.collective_lanczos
            else ThreadPoolExecutor(
                max_workers=decomposition.representation_count,
                thread_name_prefix="parsec-cuda-lanczos",
            )
        )
        if self._precompute_bounds:
            # Use each sector's own device/stream. Each unchanged Lanczos
            # recurrence completes its scalar download before any large
            # filter or host Ritz solve is submitted by the worker threads.
            self._bound_streams = self._streams
        # The units of irreducible representations of this process solved on the orbits of a larger subgroup K
        # (PARSEC_ORBITAL_IRREP_ROWS=partner, Symmetry/representations.partner_rows): one partner row of each of
        # their representations, [K:H] times fewer rows, with a stencil and projectors of their own and no projector
        # after the filters.  Their orbit list names, for every row, the orbit of H of the first coefficient of its
        # orbit of K: that orbit takes the density of the whole orbit of K (the average over the full group, which
        # every density of these sectors takes, spreads it) and gives the row its local potential; the export
        # expands them (CuPySymmetryOrbitals.sector_expansions).
        partner_cosets = getattr(decomposition, "partner_cosets", None)
        self._partner_units = tuple(
            representation for representation in self._owned_representations
            if partner_cosets is not None and partner_cosets(representation) is not None
        )
        # The rows on which every sector is solved (its own, or the partner rows of such a unit).
        self._solved_rows = tuple(
            int(decomposition.solved_size(representation))
            if representation in self._partner_units
            else int(decomposition.sector_size(representation))
            for representation in range(decomposition.representation_count)
        )

        # The partner rows, their sectors of K and their operators (Symmetry/operator_cache.build_partner_operators:
        # the stencil from the grid as for every sector, the projectors of one atom per orbit of H) are prepared on a
        # thread beside the operators of the sectors of H below, which they do not read; the same arrays as one after
        # the other.
        partner_job = partner_executor = compressed_projectors = None
        if self._partner_units:
            from ..Symmetry.axis_reflection import compress_projectors_for_sectors
            from ..Symmetry.operator_cache import build_partner_operators
            from ..Symmetry.representations import operator_build_workers

            partner_units = self._partner_units
            # one atom per orbit of the group of the sectors, for both
            compressed_projectors = compress_projectors_for_sectors(nonlocal_operator, decomposition.reduction)

            def prepare_partner(representation: int):
                started = perf_counter()
                decomposition.partner_rows(representation)
                decomposition.partner_expansion(representation)
                partner = decomposition.partner_decomposition(representation)
                rows_seconds = perf_counter() - started
                stencil, reduced, builder = build_partner_operators(
                    partner, negative_laplacian, compressed_projectors
                )
                return stencil, reduced, builder, rows_seconds, perf_counter() - started - rows_seconds

            def prepare_partners():
                started = perf_counter()
                # One worker per unit (at most four): the rank of the A1 and A2 units of a Td cluster waits for them
                # (k14 on 16 GPUs: 1.8 s waited for both in turn); an explicit PARSEC_SYMMETRY_OPERATOR_WORKERS rules.
                workers = (
                    operator_build_workers(len(partner_units))
                    if os.environ.get("PARSEC_SYMMETRY_OPERATOR_WORKERS") is not None
                    else min(len(partner_units), 4)
                )
                if workers == 1:
                    built = [prepare_partner(representation) for representation in partner_units]
                else:
                    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="parsec-partner-rows") as executor:
                        built = list(executor.map(prepare_partner, partner_units))
                return built, perf_counter() - started

            partner_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parsec-partner-units")
            partner_job = partner_executor.submit(prepare_partners)

        symmetric_rows = np.flatnonzero(
            np.all(decomposition.characters == 1, axis=1)
        )
        # Units of irreducible representations (PARSEC_ORBITAL_IRREPS) may share the totally symmetric character;
        # the first of them gives the Poisson stencil (the same stencil for all of them).
        units = getattr(decomposition, "projected_sectors", ())
        if symmetric_rows.size != 1 and not (units and symmetric_rows.size >= 1):
            raise RuntimeError(
                "reflection character table has no unique totally symmetric sector"
            )
        self.totally_symmetric_representation = int(symmetric_rows[0])
        # An MPI rank assembles only the sectors it owns.  The root rank adds
        # the totally symmetric one, whose reduced Laplacian its Poisson
        # setup reuses; the other ranks never solve Poisson.
        prepares_poisson = (
            mpi_context is None or mpi_context.rank == mpi_context.root
        )
        assembled = (
            None
            if mpi_context is None
            else (*self._owned_representations,
                  self.totally_symmetric_representation)
            if prepares_poisson
            else self._owned_representations
        )
        if self._partner_units:
            # The units on partner rows take the operators of their sector of K (below); the sector of H of the
            # totally symmetric one is still assembled where it gives the Poisson stencil.
            base = range(decomposition.representation_count) if assembled is None else assembled
            assembled = tuple(sorted(
                {int(index) for index in base if int(index) not in self._partner_units}
                | ({self.totally_symmetric_representation} if prepares_poisson else set())
            ))
        if (prepares_poisson or self._owned_representations) and assembled != ():
            from ..Symmetry.axis_reflection import compress_projectors_for_sectors

            # A totally symmetric unit on partner rows: its sector of H gives the Poisson stencil alone, its
            # projectors are those of its sector of K.
            stencil_only = tuple(
                index for index in (self.totally_symmetric_representation,) if index in self._partner_units
            )
            try:
                static_operators = load_or_build_reduced_operators(
                    decomposition,
                    negative_laplacian,
                    # one atom per orbit of the group of the sectors (the same sector operators)
                    compress_projectors_for_sectors(nonlocal_operator, decomposition.reduction)
                    if compressed_projectors is None
                    else compressed_projectors,
                    cache_directory=operator_cache_directory,
                    kinetic_key_seed=kinetic_cache_key,
                    decomposition_key_seed=decomposition_cache_key,
                    representations=assembled,
                    **({"stencil_only": stencil_only} if stencil_only else {}),
                )
            except BaseException:
                if partner_executor is not None:
                    partner_executor.shutdown(wait=True)
                raise
        else:
            # A rank of a hybrid's MPI run that owns no sector assembles no
            # sector operator: it solves pair densities of the exchange only.
            from types import SimpleNamespace

            from ..Symmetry.operator_cache import ReducedOperatorCacheInfo

            count = decomposition.representation_count
            static_operators = SimpleNamespace(
                stencil_metadata=[None] * count,
                nonlocal_operators=[None] * count,
                cache_info=ReducedOperatorCacheInfo(
                    enabled=False, status="no sector on this rank", key=None, path=None,
                    hash_seconds=0.0, load_seconds=0.0, build_seconds=0.0, write_seconds=0.0,
                    stencil_builder="none",
                ),
            )
        self.operator_cache_info = static_operators.cache_info
        # The GPU Poisson solver reads this packed stencil as it is.  Its
        # CSR form is rebuilt only for a consumer that asks for one, and
        # then takes its place.
        self.totally_symmetric_stencil = (
            static_operators.stencil_metadata[
                self.totally_symmetric_representation
            ]
            if prepares_poisson
            else None
        )
        self._totally_symmetric_negative_laplacian = None
        # The operators every owned sector is solved with: those of the bundle, or for a unit on partner rows those
        # of its sector of K (Symmetry/operator_cache.build_partner_operators: the stencil from the grid as for every
        # sector, the projectors of one atom per orbit of H).
        sector_stencils = list(static_operators.stencil_metadata)
        sector_nonlocals = list(static_operators.nonlocal_operators)
        self.partner_rows_record = None
        if partner_job is not None:
            waited = perf_counter()
            try:
                built, partner_seconds = partner_job.result()
            finally:
                partner_executor.shutdown(wait=True)
            waited = perf_counter() - waited
            builders = set()
            for representation, (stencil, reduced, builder, _, _) in zip(self._partner_units, built, strict=True):
                sector_stencils[representation] = stencil
                sector_nonlocals[representation] = reduced
                builders.add(builder)
            self.partner_rows_record = (
                f"{len(self._partner_units)} unit(s) on the orbits of a larger subgroup "
                f"(PARSEC_ORBITAL_IRREP_ROWS=partner): "
                + ", ".join(
                    f"{representation}: {decomposition.sector_size(representation)} -> "
                    f"{self._solved_rows[representation]} rows"
                    for representation in self._partner_units
                )
                + f"; rows {sum(item[3] for item in built):.2f} s and operators {sum(item[4] for item in built):.2f} s "
                f"({', '.join(sorted(builders))}) in {partner_seconds:.2f} s beside the sectors of H, "
                f"{waited:.2f} s waited for"
            )

        def solved_orbits(representation: int) -> np.ndarray:
            orbits = decomposition.sector_orbit_indices(representation)
            if representation not in self._partner_units:
                return orbits
            first = np.ascontiguousarray(orbits[decomposition.partner_rows(representation).first])
            first.setflags(write=False)
            return first

        # Host orbit index list of every sector this process solves; an MPI
        # rank keeps none for the sectors of other ranks.  No device copy of
        # these lists or of the full-grid expansion maps is made here: the
        # SCF loop reads none, and the orbital export uploads its own.
        self._sector_orbits = tuple(
            solved_orbits(representation)
            if representation in self._owned_representations
            else None
            for representation in range(decomposition.representation_count)
        )
        self._sector_expansions = (
            None
            if not self._partner_units
            else tuple(
                decomposition.partner_expansion(representation) if representation in self._partner_units else None
                for representation in range(decomposition.representation_count)
            )
        )
        # ``1/sqrt(|O_w|)`` on the orbits of the same sectors.  Every density
        # command reads these constant arrays, so they are formed once here
        # and, like the orbit lists, shared read-only by all SCF steps.
        sector_scales: list[np.ndarray | None] = []
        for orbits in self._sector_orbits:
            if orbits is None:
                sector_scales.append(None)
                continue
            scales = np.ascontiguousarray(
                1.0 / np.sqrt(decomposition.reduction.multiplicities[orbits]),
                dtype=np.float64,
            )
            scales.setflags(write=False)
            sector_scales.append(scales)
        self._sector_scales = tuple(sector_scales)
        built_metadata = [
            item for item in static_operators.stencil_metadata if item is not None
        ]
        # Sectors assembled by this process; sizes its stencil-packing pool.
        self.assembled_sector_count = len(built_metadata) + len(self._partner_units)
        # (A rank of a hybrid's MPI run may own no sector: it solves pair
        # densities of the exchange only.)  The sectors of H may share their
        # neighbor table on a device; a unit on partner rows has its own.
        built_metadata = [
            item
            for representation, item in enumerate(static_operators.stencil_metadata)
            if item is not None and representation not in self._partner_units
        ]
        first_neighbors = built_metadata[0].neighbors if built_metadata else None
        neighbors_are_shared = bool(built_metadata) and all(
            np.array_equal(first_neighbors, item.neighbors)
            for item in built_metadata[1:]
        )
        # Tile size of the stencil of every sector solved here; 0 keeps the
        # slot-major layout (see ``implicit_tile_for_sector``).
        sector_tiles = {
            representation: implicit_tile_for_sector(
                self._solved_rows[representation],
                self._filter_device_count(representation),
                float32_filter_requested(
                    self._solved_rows[representation]
                ),
                sectors_on_device=self._device_sector_count(representation),
                work=self._sector_filter_work(
                    representation,
                    filter_plan,
                    sector_stencils[representation],
                ),
            )
            for representation in self._owned_representations
        }
        # Affine-tile descriptors depend on coefficients as well as neighbor
        # indices; different representations must own their packed metadata.
        if any(sector_tiles.values()):
            neighbors_are_shared = False
        shared_device_neighbors: dict[int, Any] = {}
        shared_device_potentials: dict[tuple[int, bytes], Any] = {}
        sector_local_potentials: list[Any] = []
        # The round buffers of the shared bases of this rank (one device, sectors solved in turn); with nested
        # sharing one dict per device, and one hub per communicator (Eigensolvers/mpi_nested_basis.py).
        shared_round_buffers: dict = {}
        nested_hubs: dict = {}
        # The sectors whose shared basis this rank spreads over its devices (the MPI runner names them in
        # parsec.out).
        self.nested_representations: tuple[int, ...] = ()
        for representation, (stencil_metadata, reduced_nonlocal) in enumerate(zip(
            sector_stencils,
            sector_nonlocals,
            strict=True,
        )):
            if representation not in self._owned_representations:
                self._operators.append(None)
                self._solvers.append(None)
                self._sector_timing_stats.append(CuPyTimingStats())
                sector_local_potentials.append(None)
                continue
            device_id = self._sector_device_ids[representation]
            sector_orbits = self._sector_orbits[representation]
            potential_key = (device_id, sector_orbits.tobytes())
            zero_local = np.zeros(
                self._solved_rows[representation], dtype=np.float64
            )
            with cp.cuda.Device(device_id):
                sector_timing = CuPyTimingStats()
                operator = CuPyHamiltonian(
                    None,
                    zero_local,
                    reduced_nonlocal,
                    timing_stats=sector_timing,
                    retain_generic_laplacian=False,
                    finite_difference_metadata=stencil_metadata,
                    shared_stencil_neighbors=(
                        shared_device_neighbors.get(device_id)
                        if neighbors_are_shared and representation not in self._partner_units
                        else None
                    ),
                    shared_effective_potential=shared_device_potentials.get(
                        potential_key
                    ),
                    implicit_tile=sector_tiles[representation],
                )
                if representation in self.sector_device_groups:
                    # (every sector of an MPI rank; in one process the sectors placed by size,
                    # PARSEC_CUPY_SECTOR_PLACEMENT, whose group devices share a basis where
                    # distributed_state.shared_basis_devices allows it, or the shared sector of the identity of a spin
                    # fallback, PARSEC_SPIN_FALLBACK_SHARED)
                    operator.distributed_filter_devices = self.sector_device_groups[representation]
                if mpi_context is not None:
                    nested_group = self.sector_device_groups.get(representation, ())
                    if getattr(mpi_context, "nested", False) and len(nested_group) > 1:
                        # The ranks of this sector's group share its basis, each over all its devices
                        # (one rank per node, PARSEC_MPI_NESTED_SHARING).  Every device filters its columns with
                        # graphs where they can record the operator and without them otherwise
                        # (filter_graph.device_filter: an operator without the stencil-major kernels,
                        # PARSEC_CUPY_STENCIL_MAJOR=0 or a failed build, gets replicas in its CSR layout,
                        # distributed_filter.replica_csr), so every rank of the group attaches this group alike.
                        # From 2026-11-20 to 2026-11-21 such an operator stopped the run here with an error.
                        from .mpi_nested_basis import attach_nested_group

                        sector_comm = getattr(mpi_context, "sector_comm", mpi_context.comm)
                        attach_nested_group(
                            operator,
                            sector_comm,
                            self.sector_device_groups[representation],
                            ritz_route=getattr(mpi_context, "shared_ritz_route", "rows"),
                            round_buffers=shared_round_buffers,
                            hubs=nested_hubs,
                        )
                        self.nested_representations = (*self.nested_representations, representation)
                    elif getattr(mpi_context, "shared", False):
                        # The ranks of this sector's group share its basis, one device each (all ranks for
                        # the one sector of a run without symmetry).
                        from .mpi_shared_basis import attach_shared_group

                        attach_shared_group(
                            operator,
                            getattr(mpi_context, "sector_comm", mpi_context.comm),
                            ritz_route=getattr(mpi_context, "shared_ritz_route", "rows"),
                            # A rank that solves several sectors of its group (placed by size,
                            # experimental/mpi_scf.sector_rank_plan) does so one after another on its
                            # device: one set of round buffers for all of them, as _state_fit_bytes counts.
                            round_buffers=shared_round_buffers,
                        )
                if representation in self._partner_units:
                    # its Ritz route is that of its sector of H (rayleigh_ritz.ritz_route_rows)
                    operator.ritz_route_rows = int(decomposition.sector_size(representation))
                if (
                    representation not in self._partner_units
                    and getattr(decomposition, "sector_projected", lambda index: False)(representation)
                ):
                    # A unit of irreducible representations of the full group: its filtered blocks are projected
                    # onto them (irrep_projection; PARSEC_ORBITAL_IRREPS).
                    from .irrep_projection import IrrepProjection

                    operator.irrep_projection = IrrepProjection(
                        *decomposition.projection_tables(representation), representation=representation)
                if (
                    neighbors_are_shared
                    and representation not in self._partner_units
                    and device_id not in shared_device_neighbors
                ):
                    selected_stencil = operator.compact_finite_difference
                    shared_device_neighbors[device_id] = getattr(
                        selected_stencil, "neighbors", None
                    )
                if potential_key not in shared_device_potentials:
                    shared_device_potentials[potential_key] = (
                        operator.effective_potential
                    )
                sector_local_potentials.append(operator.effective_potential)
                self._sector_timing_stats.append(sector_timing)
                # The sectors of this process are filtered on threads of several GPUs at once: there
                # PARSEC_CUPY_FILTER_GRAPHS=auto records the filter graphs (Eigensolvers/filter_graph.py)
                operator.concurrent_sector_filter = self.scheduler_mode == "multi-gpu"
                self._operators.append(operator)
                self._solvers.append(self._new_sector_solver(representation))
        self._sector_local_potentials = tuple(sector_local_potentials)
        local_potential_buffer_count = len(
            {
                (device_id, int(potential.data.ptr))
                for device_id, potential in zip(
                    self._sector_device_ids,
                    self._sector_local_potentials,
                    strict=True,
                )
                if potential is not None
            }
        )
        device_count = len({self._sector_device_ids[index] for index in self._owned_representations})
        if local_potential_buffer_count == device_count:
            self.local_potential_storage = (
                "one persistent shared device buffer per CUDA device"
            )
        else:
            self.local_potential_storage = (
                "one persistent device buffer per distinct "
                "stabilizer-filtered sector map and CUDA device"
            )
        # Static uploads occurred sequentially during construction and are
        # therefore additive wall time.  Later per-sector counters are merged
        # only after worker completion, avoiding shared Python mutations.
        self.timing_stats.initialization_seconds += sum(
            item.initialization_seconds for item in self._sector_timing_stats
        )
        storage_modes = {
            (
                operator.compact_finite_difference.storage_mode
                if operator.compact_finite_difference is not None
                else "float64_csr"
            )
            for operator in self._operators
            if operator is not None
        }
        self.finite_difference_storage = (
            storage_modes.pop() if len(storage_modes) == 1 else "mixed"
        )
        self.finite_difference_neighbors = (
            "shared_across_representations"
            if neighbors_are_shared and shared_device_neighbors is not None
            else "private_per_representation"
        )

    def _new_sector_solver(self, representation: int) -> CuPyEigvalSolver:
        """A persistent eigensolver of one sector, on its operator (no subspace yet)."""

        operator = self._operators[representation]
        return CuPyEigvalSolver(
            operator,
            settings=EigvalSettings(safety_buffer=0),
            timing_stats=self._sector_timing_stats[representation],
            retain_vectors_on_device=True,
            compute_subspace_residuals=False,
            # The density and the forces of the sectors know the hand-over; a
            # basis that MPI ranks share does not hold one (mpi_shared_basis),
            # see _record_handover.
            handover_capable=getattr(operator, "_mpi_shared_group", None) is None,
        )

    # ----- spin channels ------------------------------------------------

    def for_spin_channel(self, index: int) -> "SectorSpinChannel":
        """The eigensolver of one channel of a spin-polarized loop (``Spin_Symmetry_Sectors``).

        The two channels share the sector operators: stencils, projectors,
        the local-potential buffer of each device, which the loop binds to
        the channel it solves, and an exact-exchange term bound for that
        channel.  Each channel has sector solvers of its own (the saved
        subspaces), its own state and sector counts.  The first call makes
        the second channel's solvers; channel 0 keeps those of the
        construction.  The loop solves the channels in turn, and each call of
        a channel's solver puts that channel's attributes in place
        (:meth:`_activate_spin_channel`).
        """

        if index not in (0, 1):
            raise ValueError("a spin channel is 0 (up) or 1 (down)")
        channels = getattr(self, "_spin_channels", None)
        if channels is None:
            cp, _ = require_cupy()
            solvers = []
            for representation, solver in enumerate(self._solvers):
                if solver is None:
                    solvers.append(None)
                    continue
                with cp.cuda.Device(self._sector_device_ids[representation]):
                    solvers.append(self._new_sector_solver(representation))
            self._channel_store = [
                None,
                {
                    "_solvers": solvers,
                    "_state": None,
                    "_sector_counts": None,
                    "_mpi_latest_results": {},
                    "_mpi_retained_results": {},
                },
            ]
            self._active_spin_channel = 0
            channels = self._spin_channels = (SectorSpinChannel(self, 0), SectorSpinChannel(self, 1))
        return channels[index]

    # The results an MPI rank keeps of its last solves are per channel too.
    _SPIN_CHANNEL_ATTRIBUTES = (
        "_solvers",
        "_state",
        "_sector_counts",
        "_mpi_latest_results",
        "_mpi_retained_results",
    )

    def _activate_spin_channel(self, index: int) -> None:
        """Put the sector solvers, state and counts of channel ``index`` in place."""

        current = self._active_spin_channel
        if index == current:
            return
        self._channel_store[current] = {name: getattr(self, name) for name in self._SPIN_CHANNEL_ATTRIBUTES}
        for name, value in self._channel_store[index].items():
            setattr(self, name, value)
        self._channel_store[index] = None
        self._active_spin_channel = index

    @property
    def spin_channel_count(self) -> int:
        """2 once the solver serves the channels of a spin-polarized loop, else 1."""

        return 1 if getattr(self, "_spin_channels", None) is None else 2

    def _channel_value(self, index: int, name: str):
        if index == self._active_spin_channel:
            return getattr(self, name)
        return self._channel_store[index][name]

    @property
    def sector_state_counts_record(self) -> str | None:
        """The vectors kept per sector after the last solve, as the backend details list them.

        One count per sector; ``up: ...; down: ...`` for the two channels of
        a spin-polarized loop.  ``None`` before any solve.
        """

        if getattr(self, "_spin_channels", None) is None:
            state = self._state
            return None if state is None else " ".join(str(value) for value in state.sector_state_counts)
        parts = []
        for index, name in enumerate(("up", "down")):
            state = self._channel_value(index, "_state")
            if state is not None:
                parts.append(f"{name}: " + " ".join(str(value) for value in state.sector_state_counts))
        return "; ".join(parts) or None

    def spin_projector_force_terms(self, selections) -> np.ndarray:
        """Nonlocal force terms per projector of both spin channels, summed.

        ``selections`` holds per channel what :meth:`projector_force_terms`
        takes (sectors and sector columns of the selected states, and their
        occupations with the weight of one channel, half the electrons of a
        state).  The projector gradients are built once for both.  On several
        MPI ranks every rank sums those of its sectors and the root adds them.
        """

        context = getattr(self, "mpi_context", None)
        if context is not None:
            return context.execute(self, "spin_forces", tuple(selections))
        return self._spin_projector_force_terms_local(selections)

    def _spin_projector_force_terms_local(self, selections) -> np.ndarray:
        gradients = self._force_gradients_now()
        total = None
        for index, (representations, columns, occupations) in enumerate(selections):
            self._activate_spin_channel(index)
            terms = self._projector_force_terms_local(
                np.ascontiguousarray(representations, dtype=np.int32),
                np.ascontiguousarray(columns, dtype=np.int32),
                np.ascontiguousarray(occupations, dtype=np.float64),
                gradients=gradients,
            )
            total = terms if total is None else total + terms
        return total

    def _sector_filter_work(
        self,
        representation: int,
        filter_plan: FilterPlan | None,
        stencil_metadata: Any,
    ) -> FilterWork | None:
        """Return the filter work of a run in one sector, for the rule of its tiles.

        ``None`` where the caller of the constructor gave no plan: the tiles
        then follow the row limits.  The columns are those the first solve
        gives the sector, the devices those of this process, which work side
        by side while its host packs, and the share of regular tiles is
        taken from the stencil of the sector when the rule asks for it.
        """

        if filter_plan is None:
            return None
        return FilterWork(
            columns=self._initial_sector_count(
                representation, filter_plan.states, filter_plan.buffer
            ),
            applications=filter_plan.applications,
            devices=len(self.device_ids),
            regular_share=lambda: regular_tile_share(stencil_metadata),
        )

    def _filter_device_count(self, representation: int) -> int:
        """Return how many devices filter the basis of one sector solved here.

        An MPI rank counts the group it was given for the sector, which may
        share the basis (:mod:`distributed_state`) or its filter, and so does
        one process that placed its sectors by size
        (:func:`process_sector_device_groups`).  Otherwise the filter is spread over every device of the process
        under ``PARSEC_CUPY_DISTRIBUTED_FILTER=1``
        (:func:`distributed_filter.distributed_filter`) and stays on the
        device of the sector otherwise.
        """

        group = self.sector_device_groups.get(representation)
        if group is not None:
            return len(group)
        if os.environ.get("PARSEC_CUPY_DISTRIBUTED_FILTER", "0") == "1":
            return len(self.device_ids)
        return 1

    def _device_sector_count(self, representation: int) -> int:
        """Return how many sectors solved here have the device of this one.

        The device of a sector is the one that holds its basis, or the first
        of the group that shares it.  The default scheduler solves the
        sectors of a device one after another.
        """

        device_id = self._sector_device_ids[representation]
        return sum(
            self._sector_device_ids[index] == device_id
            for index in self._owned_representations
        )

    @property
    def hartree_device(self) -> int | None:
        """The device that holds the Hartree objects of this process, as the driver names it.

        ``None`` where they share no device.  Every sector operator is told:
        a sector that shares its basis gives that device work beside its
        own only where it has no other device for it,
        ``PARSEC_CUPY_RITZ_CONDITION_HELPER=any`` is named and the sharing
        rule counts the room
        (:meth:`distributed_state.SectorDeviceGroup._condition_helper`).
        """

        return getattr(self, "_hartree_device", None)

    @hartree_device.setter
    def hartree_device(self, device_id: int | None) -> None:
        self._hartree_device = device_id
        for operator in self._operators:
            if operator is not None:
                operator.hartree_device = device_id

    @property
    def resident_device_bytes(self) -> dict[int, int]:
        """Bytes that other objects of this process keep on a device, by device, as the driver names them.

        The device exchange-correlation evaluator (``V_xc/device_xc.py``,
        ``planned_device_bytes``) on its device; empty where the driver
        named none (CA, a functional on the host).  The memory rules of the
        sectors count them: the rule of the state storage
        (:meth:`_state_fit_bytes`) on that device, and the rule that shares
        a basis, through every sector operator, which is told
        (:func:`distributed_state.resident_bytes_of`).
        """

        return dict(getattr(self, "_resident_device_bytes", {}))

    @resident_device_bytes.setter
    def resident_device_bytes(self, counts: dict[int, int] | None) -> None:
        counts = {int(device): int(count) for device, count in dict(counts or {}).items()}
        self._resident_device_bytes = counts
        for operator in self._operators:
            if operator is not None:
                operator.resident_device_bytes = dict(counts)

    @property
    def state(self) -> CuPySymmetryEigvalState | None:
        return self._state

    @property
    def representation_count(self) -> int:
        return self.decomposition.representation_count

    @property
    def totally_symmetric_negative_laplacian(self):
        """Canonical CSR of the totally symmetric sector, built on first use.

        The CSR then replaces ``totally_symmetric_stencil``, which becomes
        ``None``.  ``None`` on an MPI rank that does not prepare the Poisson
        solver.
        """

        if (
            self._totally_symmetric_negative_laplacian is None
            and self.totally_symmetric_stencil is not None
        ):
            self._totally_symmetric_negative_laplacian = (
                self.totally_symmetric_stencil.to_csr()
            )
            # A consumer takes one form or the other.  Keeping the packed
            # arrays beside the CSR would hold this sector twice on the host.
            self.totally_symmetric_stencil = None
        return self._totally_symmetric_negative_laplacian

    @property
    def fused_projector_scatter(self) -> bool:
        """Whether every nonempty sector fuses the large KB scatter."""

        relevant = [operator for operator in self._operators if operator is not None and operator.projector_count]
        return bool(relevant) and all(
            operator.fused_projector_scatter for operator in relevant
        )

    @property
    def custom_projector_projection(self) -> bool:
        """Whether every nonempty sector replaces tiny cuSPARSE B.T calls."""

        relevant = [operator for operator in self._operators if operator is not None and operator.projector_count]
        return bool(relevant) and all(
            operator.custom_projector_projection is not None
            for operator in relevant
        )

    @property
    def projector_reduction_modes(self) -> str:
        """Report the selected short/long-row CUDA dot policies.

        An operator forms its coefficients with its projection only where
        the stencil kernel fuses the scatter; elsewhere cuSPARSE forms them,
        and the operator reports ``none``, as one without a projection does.
        """

        modes = {
            getattr(operator.custom_projector_projection, "reduction_mode", "none")
            if operator.fused_projector_scatter
            else "none"
            for operator in self._operators
            if operator is not None and operator.projector_count
        }
        return "+".join(sorted(modes)) if modes else "none"

    @property
    def stencil_kernel(self) -> str:
        """Which recurrence kernels the stencils of the sectors solved here launch.

        ``PARSEC_CUPY_STENCIL_KERNEL`` as the stencil of each sector was
        built with it (``stencil_kernel_record``: ``former``, ``pipelined:
        fast path for 25 slots``, or why a stencil of ``pipelined`` holds the
        former kernels); ``none`` for an operator without the stencil-major
        kernels.  One record where every sector gives the same, which is the
        rule, else each record with its sectors.  The stencils of the other
        devices of a shared sector are built as their owner's.
        """

        sectors: dict[str, list[int]] = {}
        for sector, operator in enumerate(self._operators):
            if operator is None:
                continue
            record = getattr(
                operator.compact_finite_difference, "stencil_kernel_record", None
            )
            sectors.setdefault(record or "none", []).append(sector)
        if len(sectors) == 1:
            return next(iter(sectors))
        return "; ".join(
            f"{record} (sectors {' '.join(map(str, indices))})"
            for record, indices in sectors.items()
        ) or "none"

    @property
    def coefficient_codes(self) -> str:
        """How the stencils of the sectors solved here code their coefficients (``PARSEC_SECTOR_PALETTE_CODES``).

        ``one byte`` (a palette of at most 256 values) or ``two bytes`` (more, or every stencil under ``on``), with
        the sectors of each where they differ, and the largest palette; ``none`` for an operator without the
        stencil-major kernels.
        """

        sectors: dict[str, list[int]] = {}
        largest = 0
        for sector, operator in enumerate(self._operators):
            if operator is None:
                continue
            stencil = operator.compact_finite_difference
            width = getattr(stencil, "code_bytes", None)
            record = "none" if width is None else "two bytes" if width == 2 else "one byte"
            sectors.setdefault(record, []).append(sector)
            largest = max(largest, int(getattr(stencil, "palette_size", 0) or 0))
        if not sectors:
            return "none"
        text = (
            next(iter(sectors))
            if len(sectors) == 1
            else "; ".join(f"{record} (sectors {' '.join(map(str, indices))})" for record, indices in sectors.items())
        )
        return f"{text}; largest palette {largest} values"

    @property
    def later_filter_precision(self) -> str:
        """Precision of the later filter passes of the symmetry sectors.

        Once a later pass has run, this is what ran, in every sector of the
        calculation (the record of a solve says so, also for a sector of
        another MPI rank): ``float64`` if no pass took the FP32 recurrence,
        the number of passes and the sectors that did otherwise.  A sector
        that holds an FP32 recurrence still filters in FP64 where its basis
        is shared among devices and, under ``auto``, where a pass is below
        the work threshold.

        Before any later pass it is what this process prepared: ``float64``
        if none of its sectors holds an FP32 recurrence, which only
        ``PARSEC_CUPY_MIXED_FILTER`` asks for.
        """

        passes = getattr(self, "_later_filter_passes", None) or {}
        total = sum(count[0] for count in passes.values())
        if total:
            float32 = {
                sector: count[1] for sector, count in passes.items() if count[1]
            }
            if not float32:
                return "float64"
            sectors = " ".join(map(str, sorted(float32)))
            return (
                "float32 stencil/projectors/recurrence in "
                f"{sum(float32.values())} of {total} later filter passes "
                f"(sectors {sectors}); float64 Ritz and SCF"
            )
        prepared = [
            index
            for index, operator in enumerate(self._operators)
            if operator is not None
            and operator.mixed_precision_recurrence is not None
        ]
        if not prepared:
            return "float64"
        sectors = " ".join(map(str, prepared))
        return (
            "float32 stencil/projectors/recurrence prepared for sectors "
            f"{sectors}; float64 Ritz and SCF"
        )

    @property
    def recorded_filter_graphs(self) -> str:
        """How the filters of the sectors of this process recorded their graphs.

        Reports what ran, so it is read after a solve:
        :func:`filter_graph.graph_route_name` of the graph workspaces that
        hold a graph, those of the devices that filter for a sector
        included, or ``none recorded``.  A filter records graphs only where
        ``PARSEC_CUPY_FILTER_GRAPHS`` or ``PARSEC_CUPY_DISTRIBUTED_FILTER``
        is set or the basis of its sector is shared, so
        ``PARSEC_CUPY_FILTER_GRAPH_REUSE`` alone says nothing about a run.
        """

        routes = set()
        for operator in self._operators:
            if operator is None:
                continue
            workspaces = [getattr(operator, "_filter_graph_workspace", None)]
            shared = getattr(operator, "_distributed_filter", None)
            if shared is not None:
                workspaces.extend(shared.graphs.values())
            routes.update(
                workspace.reuse
                for workspace in workspaces
                if workspace is not None and workspace.recorded
            )
        if not routes:
            return "none recorded"
        return "; ".join(graph_route_name(reuse) for reuse in sorted(routes, reverse=True))

    @property
    def ritz_pipeline(self) -> str | None:
        """What the rounds of the latest Ritz steps of the shared sector bases of this process ran side by side.

        Reports what ran, so it is read after a solve: ``pipeline`` of the
        device group of every sector that has taken a step
        (:func:`distributed_state.ritz_pipeline`: ``off``, ``p1`` or ``p2``;
        ``off`` for a step with two or three tall blocks), one value where
        all of them give the same, else each with its sectors.  None where no
        basis of this process is shared or none has taken a step.
        """

        return self._shared_group_record("pipeline")

    @property
    def exchange_copies(self) -> str | None:
        """How the pieces of the latest conversions of the shared sector bases of this process travelled.

        ``packed`` or ``strided`` (:func:`distributed_state.strided_exchange_requested`),
        read after a solve like :attr:`ritz_pipeline`; None where no basis of
        this process is shared or none has been converted.
        """

        return self._shared_group_record("exchange_copies")

    def _shared_group_record(self, name: str) -> str | None:
        sectors: dict[str, list[int]] = {}
        for sector, operator in enumerate(self._operators):
            group = getattr(operator, "_sector_device_group", None) if operator is not None else None
            value = getattr(group, name, None) if group is not None else None
            if value is not None:
                sectors.setdefault(str(value), []).append(sector)
        if not sectors:
            return None
        if len(sectors) == 1:
            return next(iter(sectors))
        return "; ".join(
            f"{value} (sectors {' '.join(map(str, indices))})" for value, indices in sectors.items()
        )

    @property
    def low_memory_ritz_sectors(self) -> tuple[int, ...]:
        """Sectors of this process that keep their basis as one array.

        Reports what ran, so it is read after a solve.  A sector is left out
        if its first solve spread the basis over the devices of its group
        (:func:`distributed_state.sector_device_group`): only a route that
        holds the basis on one device reads the ``low_memory_ritz`` mark.
        For the others :func:`rayleigh_ritz.streaming_ritz_requested` answers
        under the setting in force, an explicit on or off included.
        """

        return tuple(
            representation
            for representation, operator in enumerate(self._operators)
            if operator is not None
            and getattr(operator, "_sector_device_group", None) is None
            and streaming_ritz_requested(operator)
        )

    def reset(self) -> None:
        """Discard every saved representation subspace."""

        context = getattr(self, "mpi_context", None)
        if context is not None:
            context.execute(self, "reset")
            return
        self._reset_local()

    def _reset_local(self) -> None:
        for solver in self._solvers:
            if solver is not None:
                solver.reset()
        self._state = None
        self._sector_counts = None
        # A result of an earlier solve may hold views of the spill buffers:
        # the next solve must not write over them.
        buffers = getattr(self, "_spill_buffers", None)
        if buffers is not None:
            buffers.release()

    # ----- ionic steps --------------------------------------------------

    #: Set by the driver that prepared the system: a callable returning the
    #: gradients of the present projectors
    #: (:class:`parsec_python.Forces.NonlocalProjectorGradients`), with their
    #: columns in the order of the projectors.
    projector_gradient_provider = None
    #: Set by the same driver: a callable taking the ``(atoms, 3)`` positions
    #: of moved atoms and rebuilding what this process holds for them.
    geometry_handler = None

    def start_new_scf_loop(self):
        """Keep every sector subspace for the SCF loop of the next structure.

        Each sector solver, on whichever rank holds it, marks its saved
        subspace as the start of a new loop (``solver%firstfilt`` of
        ``parsec.F90``).  Returns the state to hand to that loop, ``None``
        before any solve.
        """

        context = getattr(self, "mpi_context", None)
        if context is not None:
            context.execute(self, "new_scf_loop")
        else:
            self._start_new_scf_loop_local()
        return self._state

    def _start_new_scf_loop_local(self) -> None:
        for solver in self._solvers:
            if solver is not None:
                solver.start_new_scf_loop()
        self._mpi_latest_results = {}

    def replace_nonlocal_operator(self, nonlocal_operator) -> None:
        """Install the projectors of moved atoms in the sectors solved here.

        The full-grid projectors are reduced to every sector of this process
        as they were at construction, and each sector operator takes them in
        place, with its replicas on the other devices of a shared sector.
        Stencils, potential buffers and saved subspaces stay.  In an MPI run
        every rank does this for its own sectors.
        """

        from .distributed_filter import replace_operator_projectors

        if not self._owned_representations:
            return  # (a rank of a hybrid's MPI run without sectors)
        from ..Symmetry.axis_reflection import compress_projectors_for_sectors

        reduced = _reduce_sector_projectors(
            self, compress_projectors_for_sectors(nonlocal_operator, self.decomposition.reduction)
        )
        for representation in self._owned_representations:
            replace_operator_projectors(
                self._operators[representation], reduced[representation]
            )

    def projector_force_terms(
        self,
        representations: np.ndarray,
        columns: np.ndarray,
        occupations: np.ndarray,
    ) -> np.ndarray:
        """Nonlocal force terms per projector, summed over all sectors.

        ``representations`` and ``columns`` name, in global eigenvalue order,
        the sector and the sector column of every selected state, and
        ``occupations`` holds their occupations: what the density of the last
        SCF iteration was built from.  The result is the host array
        ``t[q, c] = 4*sum_n f_n s_q <beta_q|psi_n><d_c beta_q|psi_n>`` of
        shape ``(projectors, 3)``; the orbitals stay on their devices and
        ranks.
        """

        payload = (
            np.ascontiguousarray(representations, dtype=np.int32),
            np.ascontiguousarray(columns, dtype=np.int32),
            np.ascontiguousarray(occupations, dtype=np.float64),
        )
        context = getattr(self, "mpi_context", None)
        if context is not None:
            return context.execute(self, "forces", payload)
        return self._projector_force_terms_local(*payload)

    def _force_gradients_now(self):
        """``(projectors, transposes, phases)`` of the present atoms: those built beside the SCF loop where a thread did."""

        from time import perf_counter

        started = perf_counter()
        prepared = getattr(self, "_prepared_force_gradients", None)
        self._prepared_force_gradients = None
        if prepared is None:
            return self._sector_force_gradients()
        count, transposes, phases = prepared.result()
        # Built beside the SCF loop: what remains here is the wait.
        return count, transposes, {
            "gradients": perf_counter() - started,
            "reduction": 0.0,
            "background": phases["gradients"] + phases["reduction"],
        }

    def _projector_force_terms_local(
        self,
        representations: np.ndarray,
        columns: np.ndarray,
        occupations: np.ndarray,
        gradients=None,
    ) -> np.ndarray:
        from time import perf_counter

        from ..Forces.nonlocal_device import projector_force_terms

        count, transposes, phases = self._force_gradients_now() if gradients is None else gradients
        reduced_at = perf_counter()
        total = np.zeros((count, 3), dtype=np.float64)
        for representation in self._owned_representations:
            selected = np.flatnonzero(representations == representation)
            if not selected.size:
                continue
            weights = occupations[selected]
            if not np.array_equal(columns[selected], np.arange(selected.size)):
                raise RuntimeError(
                    "the selected states of a sector are not its leading columns"
                )
            occupied = np.flatnonzero(weights != 0.0)
            if not occupied.size:
                continue
            state = self._solvers[representation].device_state
            record = None if state is None else state.subspace.handover
            if record is not None and not record.rotated:
                # A hand-over basis: all its columns, minus the Ritz vectors
                # whose occupation is not one (the identity of the density).
                total += self._handover_force_terms(
                    representation, state.subspace.vectors, record, weights, transposes[representation]
                )
                continue
            weights = weights[: int(occupied[-1]) + 1]
            if state is None or int(state.subspace.vectors.shape[1]) < weights.size:
                raise RuntimeError(
                    "a sector no longer holds the orbitals of the last SCF iteration"
                )
            total += projector_force_terms(
                self._operators[representation],
                state.subspace.vectors,
                weights,
                transposes[representation],
            )
        # Wall seconds of this process: building the gradients on the full
        # grid, reducing them to its sectors, contracting them on its devices.
        self.force_phase_seconds = {
            **phases,
            "contraction": perf_counter() - reduced_at,
        }
        return total

    def _handover_force_terms(self, representation, vectors, record, weights, transposes) -> np.ndarray:
        """The nonlocal force terms of a sector whose saved basis holds a hand-over.

        The terms are linear in the occupied density matrix, so they are
        those of all ``m`` columns ``q_j`` with weight one less those of the
        Ritz vectors ``y_n`` whose occupation is not one, weighted ``1 -
        f_n`` (:func:`handover.correction_set`): ``sum_n f_n B(v_n, v_n) =
        sum_j B(q_j, q_j) - sum_S (1 - f_n) B(y_n, y_n)``, which needs no
        rotation.  ``weights`` are the occupations of the leading Ritz
        vectors of the sector; the rest of its columns are empty.  The
        corrections are formed a few at a time, at most
        :data:`handover.CORRECTION_BYTES` of them in all rows, so that the
        forces take no memory beside that of the SCF.
        """

        from ..Forces.nonlocal_device import projector_force_terms

        width = int(vectors.shape[1])
        if weights.size > width:
            raise RuntimeError("a sector no longer holds the orbitals of the last SCF iteration")
        _full, correction, corrections = correction_set(weights, np.arange(weights.size), width)
        operator = self._operators[representation]
        total = projector_force_terms(operator, vectors, np.ones(width, dtype=np.float64), transposes)
        # A few columns at a time, at most CORRECTION_BYTES of Ritz vectors
        # of all rows: the forces take no memory beside the SCF.
        step = max(1, CORRECTION_BYTES // (8 * max(1, int(vectors.shape[0]))))
        for start in range(0, correction.size, step):
            chunk = slice(start, start + step)
            ritz = ritz_columns(vectors, record, correction[chunk])
            total = total + projector_force_terms(operator, ritz, -corrections[chunk], transposes)
            del ritz
        return total

    def _sector_force_gradients(self):
        """Projector gradients of the present atoms, ready for the sectors of this process.

        Returns the number of projectors, the host transposes of the three
        reduced gradient matrices of every owned sector
        (:func:`..Forces.nonlocal_device.gradient_transposes`) and the
        seconds of the build and of the reduction.
        """

        from time import perf_counter
        from types import SimpleNamespace

        from ..Forces.nonlocal_device import gradient_transposes, share_device_gradients

        provider = self.projector_gradient_provider
        if provider is None:
            raise RuntimeError(
                "this eigensolver was not given the projector gradients of its system"
            )
        from ..Symmetry.axis_reflection import compress_gradients_for_sectors, sector_gradient_atoms

        started = perf_counter()
        # The columns of the projectors of the sector operators (one atom per orbit of the group of the sectors,
        # compress_projectors_for_sectors): the terms then belong to these labels (projector_force_labels), and
        # the average over the group of the reduction gives the other atoms of each orbit theirs.  Only the
        # representative atoms are sampled where those are all the sectors read (PARSEC_SECTOR_GRADIENT_ATOMS).
        reduction = self.decomposition.reduction
        atoms = sector_gradient_atoms(reduction)
        gradients = compress_gradients_for_sectors(
            provider() if atoms is None else provider(atom_indices=atoms), reduction
        )
        self.projector_force_labels = tuple(gradients.labels)
        built = perf_counter()
        if not self._owned_representations:
            # A rank of a hybrid's MPI run without sectors adds no terms.
            return len(gradients.labels), {}, {"gradients": built - started, "reduction": 0.0}
        reduced = [
            _reduce_sector_projectors(
                self,
                SimpleNamespace(
                    projectors=component,
                    signs=gradients.signs,
                    labels=gradients.labels,
                )
            )
            for component in gradients.components
        ]
        transposes = {
            representation: gradient_transposes(
                tuple(reduced[axis][representation].projectors for axis in range(3))
            )
            for representation in self._owned_representations
        }
        # Each device puts the gradients of a sector on itself once per force call and holds those of one
        # sector at a time (the hand-over corrections and the spin channels contract with that copy).
        share_device_gradients(transposes.values())
        return (
            len(gradients.labels),
            transposes,
            {"gradients": built - started, "reduction": perf_counter() - built},
        )

    def prefetch_force_gradients(self) -> None:
        """Build the host part of the next nonlocal forces beside the SCF loop.

        Called once the atoms of a structure are in place: a host thread
        samples the projector gradients of these atoms and reduces them to
        the sectors of this process, while the devices solve the SCF loop;
        the forces of the structure then take them
        (``PARSEC_CUPY_FORCE_PREFETCH``, default ``on``).  Nothing is put on a
        device before the forces, so the memory of the SCF loop is unchanged.
        """

        if self.projector_gradient_provider is None or force_prefetch_setting() == "off":
            return
        executor = getattr(self, "_force_gradient_executor", None)
        if executor is None:
            executor = self._force_gradient_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="parsec-force-gradients"
            )
        self._prepared_force_gradients = executor.submit(self._sector_force_gradients)

    def _state_fit_bytes(self, counts: list[int]) -> dict[int, int]:
        """Bytes that the rule of the state storage counts on each device for the sectors solved here.

        A sector whose basis lies on one device counts its one array there,
        and the device counts, beside the arrays of all its sectors, the
        buffer of the largest of them
        (:func:`rayleigh_ritz.streaming_workspace_bytes`): its sectors are
        solved one after another and each gives the buffer back.  A sector
        whose basis the devices of its group are to share counts on each of
        them what the rule that shares it counts
        (:func:`distributed_state.shared_block_bytes`).  Whether they are
        to share it is asked as a CHEBFF first solve asks
        (:func:`distributed_state.shared_basis_devices`, with the device of
        the sector current); after another first solver (CHEBDAV, the input
        default) the basis lies whole on the owner and is counted there
        (:func:`_first_solve_divides_bases`; before 2026-11-19 it was counted
        as the shared blocks, too low on the owner).  In a spin-polarized loop the
        states (or this rank's columns of a basis shared by the MPI ranks of
        a group) count once per channel, since both channels' saved
        subspaces are kept; the buffers of a step count once.

        For a basis on one device the count is a lower limit of what the
        device must hold in a Ritz step and nothing else: the operators,
        the buffers of the filter graphs, the Gram matrices, the small solve
        and the CUDA context are left out, and the Ritz step with two arrays
        (``PARSEC_CUPY_STREAMING_RITZ``) is counted as the one with one.  A
        device that this count overfills cannot keep the states of its
        sectors on any route; one that it does not may still be too small
        for them (56.8 GiB were sampled where it gives 54.0).  The buffer
        is counted as the step takes it, within the limit of one array
        where no budget is set: 2 GiB for these sectors, 4 GiB before
        (:func:`rayleigh_ritz.one_array_buffer_limit`).

        For a shared basis the count is not a lower limit.  It is the count
        of the rule that shares the basis, whose workspace is that of slabs
        as wide as their budget allows
        (:func:`distributed_state.slab_workspace`); the slabs that are cut
        can be narrower.  So is its exchange buffer, the most that a buffer
        which follows a slab can take where no chunk size is named
        (:func:`distributed_state.exchange_chunk_limit`): up to 128 MiB above
        the chunk on four devices, from 10.7 GiB of basis and all of it from
        12 GiB.  Of 10,456 electrons
        on 16 GPUs every device counted 9,945 MiB with the chunk of 1 GiB
        that it had (10,073 MiB where none is named), and devices of that
        run sampled as little as 10,005 MiB,
        426 of them the CUDA context: 366 MiB less than the count outside
        the context.  So it was, by that or less, on 61 of the 208 devices
        with shared blocks in the first runs of one series, all from 14,680
        electrons down; from 19,392 up the devices sampled 0.5 to 5.0 GiB
        more than the count and the context.  The sharing rule holds this
        count to its own share of a device, so nothing here is decided by
        it.

        The count reads the memory of no device and no state of the run, so
        two launches of one calculation count the same.

        A device also counts what other objects keep there
        (:attr:`resident_device_bytes`, the device XC evaluator of a
        functional other than CA, since 2026-10-30): 749.5 MiB at 39,368
        electrons with PBE, 90.2 MiB at 3,480, which is no part of the
        measured ratio of peak to count above (those runs were CA, whose
        evaluator runs on the host).  10,456 electrons on one device count
        0.9795 of it with PBE instead of 0.9763, spilled either way.
        """

        cp, _ = require_cupy()
        resident = self.resident_device_bytes
        states = {device_id: 0 for device_id in self.device_ids}
        buffers = dict(states)
        for representation, count in enumerate(counts):
            if self._solvers[representation] is None:
                continue
            rows = _solved_rows_of(self, representation)
            owner = self._sector_device_ids[representation]
            group = getattr(self._operators[representation], "_mpi_shared_group", None)
            divided = _first_solve_divides_bases(self, representation)
            if group is not None and not divided:
                # Only a CHEBFF first solve divides the columns among the ranks of the group (a SharedBasis); after
                # another one (CHEBDAV, the input default) every rank of it holds and filters the whole basis
                # (experimental/mpi_scf.py, whole_basis_sectors), counted whole here as on one device.
                states[owner] += rows * int(count) * np.dtype(np.float64).itemsize * self.spin_channel_count
                buffers[owner] = max(buffers[owner], streaming_workspace_bytes(rows, count))
                continue
            nested_devices = tuple(getattr(group, "local_devices", ())) if group is not None else ()
            if group is not None and len(nested_devices) > 1:
                from .mpi_shared_basis import exchange_bytes, shared_ritz_route

                # A share spread over the devices of this rank (Eigensolvers/mpi_nested_basis.py): every device
                # is a virtual rank of the group and counts what one rank of one device counts below (the block
                # route: its columns with the room of its row block, the round buffers, the m x m matrices of
                # the small solve and its helpers), its columns once per spin channel.
                share = -(-int(count) // group.size)
                route = shared_ritz_route(group.ritz_route)
                for device_id in nested_devices:
                    states[device_id] += rows * share * np.dtype(np.float64).itemsize * self.spin_channel_count
                    buffers[device_id] = max(
                        buffers[device_id],
                        4 * exchange_bytes() + 11 * int(count) ** 2 * np.dtype(np.float64).itemsize
                        if route == "block"
                        else 3 * rows * share * np.dtype(np.float64).itemsize + 3 * exchange_bytes()
                        + 2 * int(count) ** 2 * np.dtype(np.float64).itemsize,
                    )
                continue
            if group is not None:
                from .mpi_shared_basis import exchange_bytes, shared_ritz_route

                share = -(-int(count) // group.size)
                # This rank's columns of the basis of each channel of a spin-polarized loop: a rank keeps the saved
                # subspaces of both channels (their sector solvers) and solves them in turn, so the columns count
                # once per channel, the buffers of a step once (as on one device above).  Before 2026-11-18 the
                # columns of the second channel were left out here.
                channel_columns = (self.spin_channel_count - 1) * rows * share * np.dtype(np.float64).itemsize
                states[owner] += channel_columns
                route = shared_ritz_route(group.ritz_route)
                if route == "block":
                    # The block route (the default): this rank's columns in an allocation with the room of
                    # its row block (at most a round of padding, which is at most a buffer), the three
                    # buffers of a round, the summed pair and the coefficients' buffer (three m x m) and
                    # the work of the small solve on the root, the condition helper or the eigh helper
                    # (four more), and four more that CuPy's pool keeps beside them where the work arrays
                    # find no block it has freed.  Measured on 16 A100 (bulk diamond at the Gamma point,
                    # pool): 8,000 atoms 60.5 GiB of arrays at the fullest device and 68.1 GiB sampled,
                    # 69.1 GiB counted; 5,832 atoms 38.3 sampled, 38.7 counted.  Counted as the four shares
                    # of the row blocks, those 5,832 atoms counted 101.9 GB a rank and were sent to the
                    # direct allocator (35.3 GiB sampled, 1.3 % slower than the pool), their states to the
                    # host spill (which a shared basis does not take).
                    # A rank that solves several sectors of its group one after another (placed by size,
                    # experimental/mpi_scf.sector_rank_plan) keeps the columns of each and the buffers of one
                    # step, the largest: those of one sector are counted as before.
                    states[owner] += rows * share * np.dtype(np.float64).itemsize
                    buffers[owner] = max(
                        buffers[owner],
                        4 * exchange_bytes() + 11 * int(count) ** 2 * np.dtype(np.float64).itemsize,
                    )
                elif route == "rounds":
                    # The Ritz step in rounds (a periodic cell): this rank's
                    # columns and the row block of the basis, the three
                    # buffers of a round (H X, send, receive) and the summed
                    # m x m pair.  Counted as four shares, the 5,832 atoms of
                    # 9 x 9 x 9 diamond cells on 16 A100 (101 GB a rank) were
                    # sent to the direct allocator, under which the first
                    # Ritz step ran out of memory on most of the ranks; with
                    # the pool they held at most 51.6 GiB of arrays (root
                    # 61.2), where this counts 55.0 GB.
                    # (The columns of each sector of a group, the rest once: as above.)
                    states[owner] += rows * share * np.dtype(np.float64).itemsize
                    buffers[owner] = max(
                        buffers[owner],
                        rows * share * np.dtype(np.float64).itemsize
                        + 3 * exchange_bytes()
                        + 2 * int(count) ** 2 * np.dtype(np.float64).itemsize,
                    )
                else:
                    # The two row blocks: this rank's columns, H times them
                    # and the two row blocks of a Ritz step, and the two
                    # buffers of an exchange round (the columns of each sector of a group, the rest once).
                    states[owner] += rows * share * np.dtype(np.float64).itemsize
                    buffers[owner] = max(
                        buffers[owner], 3 * rows * share * np.dtype(np.float64).itemsize + 2 * exchange_bytes())
                continue
            shared = None
            if divided:
                # Another first solve (CHEBDAV) leaves the basis whole on the owner, whatever group the
                # sector has (review of 2026-11-19: it was counted as shared blocks there).
                with cp.cuda.Device(owner):
                    shared = shared_basis_devices(
                        self._operators[representation], int(count)
                    )
            if shared is None:
                # The subspaces of both channels of a spin-polarized loop.
                states[owner] += rows * int(count) * np.dtype(np.float64).itemsize * self.spin_channel_count
                buffers[owner] = max(
                    buffers[owner], streaming_workspace_bytes(rows, count)
                )
                continue
            for device_id in shared:
                states[device_id] += shared_block_bytes(rows, count, len(shared)) * self.spin_channel_count
        return {
            device_id: states[device_id] + buffers[device_id] + resident.get(device_id, 0)
            for device_id in self.device_ids
        }

    def _configure_large_problem_allocator(self, counts: list[int]) -> None:
        """Decide where the sector states are kept and which allocator serves them.

        ``PARSEC_CUPY_SECTOR_STATE_STORAGE`` (``device``, ``host`` or
        ``auto``) and ``PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR`` (``pool``,
        ``direct`` or ``auto``) name the two; a named value is taken as it
        is.  ``auto``, the default of both, keeps the states on their
        devices and the pool of CuPy unless the sectors of some device
        cannot fit it (:meth:`_state_fit_bytes` above
        ``PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION`` of the memory of the
        device, 0.974 by default): then the states are spilled to the host
        after every solve and the allocations bypass the pool, so that a
        device holds the blocks of one sector at a time.  A run whose
        sectors fit thus takes the route of ``device`` and ``pool`` without
        naming them.

        The count leaves out what else a device holds, so it is held
        against a share of the device and not all of it.  In first runs on
        A100 nodes, with the Ritz buffer of at most 4 GiB that a sector on
        one device took then, every device with a basis of its own sampled
        at least 1.026 times its count (39 devices of 15 runs, 3.2 to 75.5
        GiB counted), and from 50 GiB counted up 1.8 GiB or more above it.
        The share was 0.978 with that count: a device was taken as too
        small only where that ratio put its peak above its memory, and
        10,456 electrons on one device, 77.7 GiB counted and 0.981 of the
        device, were spilled; held against all of the device they stopped
        for memory.

        The buffer takes 2 GiB at most since
        (:func:`rayleigh_ritz.one_array_buffer_limit`), and the count with
        it.  In first runs with that buffer the peak of a device fell by
        the 2 GiB that its count fell by: the fullest device that ran,
        14,680 electrons on two, counts 73.5 GiB and sampled 75.5 and 76.3,
        1.027 times its count and more.  10,456 electrons on one device
        now count 77.4 GiB, 0.976 of the device, below the former share.
        Nothing says that they fit: the same sectors in a smaller sphere
        ran on one device at 2.5 GiB above their count (71.3 counted, 73.8
        sampled), which would be 79.9 GiB here, of 79.25.  The share is
        therefore 0.974, the reciprocal of 1.027: a device is still taken
        as too small only where the least ratio that was measured puts its
        peak above its memory, 2.06 GiB below a device of 79.25 GiB, and
        those sectors are spilled as they were.  A first run of them on an
        A100 with ``0.978`` kept their states on the device and stopped for
        memory in its first solve; with 0.974 it spilled them and
        completed.  ``0.978`` is the former
        share and ``1`` holds the count against all of the device.  A
        device of 79.25 GiB keeps the states of sectors of 32 GiB and more
        up to 75.2 GiB of them, where it kept them up to 73.5.  A shared
        basis is counted as the rule that shares it
        counts it and is held by that rule to
        ``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION`` of a device (0.85),
        so this share decides nothing for it unless that one is raised
        above it or the sharing is forced.

        The rule before this one spilled and left the pool as soon as the
        vectors of a device, the whole basis of a shared sector counted on
        its owner, reached half of its memory.  It dates from two or three
        arrays per sector.  With one, 19,392 electrons on four devices of
        79.25 GiB hold 52.0 GiB of vectors each and peaked at 58.8 GiB with
        the states on the devices; left to that rule the same run stopped
        for memory where its first eigensolve ends, as had been derived
        from the code: the download of a spill first made a second copy of
        the basis on its device, which it no longer does
        (:func:`eigval.spill_download_order`).  Naming
        ``PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION`` selects that rule, with
        the fraction it names; ``0.5`` was its default.

        Which sectors are spilled is decided above and by nothing below.
        Where they are, the host buffers of their states are planned here
        (``PARSEC_CUPY_SPILL_BUFFERS``, :class:`spill_buffers.SpillBuffers`):
        one per sector of this process, page-locked within the bound of
        :func:`spill_buffers.page_lock_bound`, which reads the memory that
        the host has available now.  No device holds more or less for it:
        an upload takes the one array that it took, and a download none.
        """

        if self._memory_allocator_evaluated:
            return
        self._memory_allocator_evaluated = True
        policy = os.environ.get(
            "PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR", "auto"
        ).strip().lower()
        if policy not in {"auto", "pool", "direct"}:
            raise ValueError(
                "PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR must be auto, pool, or direct"
            )
        threshold = float(
            os.environ.get("PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION", "0.5")
        )
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                "PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION must be in (0, 1]"
            )
        storage_policy = os.environ.get(
            "PARSEC_CUPY_SECTOR_STATE_STORAGE", "auto"
        ).strip().lower()
        if storage_policy not in {"auto", "device", "host"}:
            raise ValueError(
                "PARSEC_CUPY_SECTOR_STATE_STORAGE must be auto, device, or host"
            )
        share = float(
            os.environ.get(
                "PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION", _SECTOR_STATE_SHARE
            )
        )
        if not 0.0 < share <= 1.0:
            raise ValueError(
                "PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION must be in (0, 1]"
            )
        # Read by the download of a spill, after the first solve: a value
        # it does not know stops the run here, before that solve.  So do
        # those of its staging, which the density step reads as well.
        spill_download_order()
        staging = spill_buffer_mode()
        if self.spin_channel_count > 1:
            # The persistent host buffers are one per sector; the two
            # channels of a spin-polarized loop move their states by the
            # former calls.
            staging = "fresh"
        spill_pinned_pool()
        spill_pinned_bytes()
        # Read by the Ritz step of a sector on one device, inside the first
        # solve, and by the count below where ``auto`` asks for it.
        one_array_buffer_limit(0)

        cp, _ = require_cupy()
        persistent_bytes: dict[int, int] = {
            device_id: 0 for device_id in self.device_ids
        }
        for representation, count in enumerate(counts):
            if self._solvers[representation] is None:
                continue
            device_id = self._sector_device_ids[representation]
            persistent_bytes[device_id] += (
                _solved_rows_of(self, representation)
                * int(count)
                * np.dtype(np.float64).itemsize
                * self.spin_channel_count
            )
        totals: dict[int, int] = {}
        for device_id in self.device_ids:
            with cp.cuda.Device(device_id):
                _, total = cp.cuda.runtime.memGetInfo()
                totals[device_id] = int(total)
        # What ``auto`` of either asks: whether some device is too small
        # for the states of its sectors.  Two named values ask nothing.
        too_small = False
        self.state_fit_bytes = None
        if "auto" in (policy, storage_policy):
            if "PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION" in os.environ:
                too_small = any(
                    persistent_bytes[device_id] >= threshold * totals[device_id]
                    for device_id in self.device_ids
                )
            else:
                self.state_fit_bytes = self._state_fit_bytes(counts)
                too_small = any(
                    self.state_fit_bytes[device_id] > share * totals[device_id]
                    for device_id in self.device_ids
                )
        use_direct = policy == "direct" or (policy == "auto" and too_small)
        self._host_spill_sector_states = bool(
            storage_policy == "host" or (storage_policy == "auto" and too_small)
        )
        self.sector_state_storage = (
            "exact FP64 host spill; one active representation on CUDA"
            if self._host_spill_sector_states
            else "persistent CUDA representation states"
        )
        # The host buffers of the spilled sectors and which of them may be
        # page-locked (PARSEC_CUPY_SPILL_BUFFERS): planned here from the
        # bytes of each basis at the counts of the first solve, in the
        # order of the sectors, and taken by each sector when it is first
        # downloaded.  A sector whose operator was given a group of devices
        # is planned after the others: its basis is to be shared, which
        # takes no buffer.  Only the group is read, no device: the first
        # solve decides whether the basis is shared.  ``fresh`` plans none:
        # the staging is the former one.
        self._spill_staging = staging if self._host_spill_sector_states else None
        self._spill_buffers = None
        self._spill_seconds = {}
        if self._host_spill_sector_states and staging == "persistent":
            sizes = {
                representation: _solved_rows_of(self, representation)
                * int(count)
                * np.dtype(np.float64).itemsize
                for representation, count in enumerate(counts)
                if self._solvers[representation] is not None
            }
            grouped = [
                representation
                for representation in sizes
                if len(
                    getattr(
                        self._operators[representation],
                        "distributed_filter_devices",
                        None,
                    )
                    or ()
                )
                > 1
            ]
            self._spill_buffers = SpillBuffers(sizes, deferred=grouped)
        # PARSEC_CUPY_STREAMING_RITZ=auto: a sector whose basis lies on one
        # device keeps one array of its subspace.  The ordinary Ritz solve
        # keeps two (measured peak about twice the persistent orbitals plus
        # 3 GiB) and takes as long.  PARSEC_CUPY_STREAMING_RITZ_AUTO_FRACTION
        # above zero returns to two arrays on a device where they stay within
        # that fraction of its memory.
        crowded = float(
            os.environ.get("PARSEC_CUPY_STREAMING_RITZ_AUTO_FRACTION", "0")
        )
        if not 0.0 <= crowded <= 1.0:
            raise ValueError(
                "PARSEC_CUPY_STREAMING_RITZ_AUTO_FRACTION must be in [0, 1]"
            )
        # Only a route that holds the basis on one device reads the mark;
        # ``low_memory_ritz_sectors`` reports where it acted.
        for representation, operator in enumerate(self._operators):
            if operator is None:
                continue
            device_id = self._sector_device_ids[representation]
            operator.low_memory_ritz = bool(
                2.0 * persistent_bytes[device_id] + 3 * 1024**3
                > crowded * totals[device_id]
            )
        if not use_direct:
            self.memory_allocator_policy = (
                "cupy default pool; estimated persistent sector orbitals "
                + ",".join(
                    f"cuda:{device_id}={persistent_bytes[device_id]}B"
                    for device_id in self.device_ids
                )
            )
            return

        # Static Hamiltonian buffers allocated earlier remain valid.  Only
        # subsequent allocations bypass the caching pool, so temporary
        # ChebDav/SUBSPACE workspaces are returned to CUDA as soon as their
        # owning arrays die instead of accumulating split blocks across SCF.
        self._previous_memory_allocator = cp.cuda.get_allocator()
        for device_id in self.device_ids:
            with cp.cuda.Device(device_id):
                cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        cp.cuda.set_allocator(None)
        self.memory_allocator_policy = (
            "direct CUDA allocation for memory-bound sectors; estimated "
            "persistent sector orbitals "
            + ",".join(
                f"cuda:{device_id}={persistent_bytes[device_id]}B"
                for device_id in self.device_ids
            )
        )

    def restore_memory_allocator(self) -> None:
        """Restore the process allocator after this eigensolver is finished."""

        if self._previous_memory_allocator is None:
            return
        cp, _ = require_cupy()
        cp.cuda.set_allocator(self._previous_memory_allocator)
        self._previous_memory_allocator = None

    def _initial_sector_count(
        self,
        representation: int,
        requested_states: int,
        safety_buffer: int,
        margin: float = _WEIGHTED_SECTOR_MARGIN,
    ) -> int:
        # PARSEC initeigval: nadd + nstate/nrep (integer division).  The ceil
        # guard matters only for an unusual user choice nadd=0 and ensures the
        # union contains at least the globally requested number of states.
        # With weighted sectors (a subgroup's one-dimensional sectors) every sector holds about
        # requested / sum(weights) of the states: the sum is the count of sectors of before.
        return decomposition_first_count(
            self.decomposition, representation, _solved_rows_of(self, representation),
            self._sector_weight_array, requested_states, safety_buffer, margin)

    def _fit_sector_margins(self, requested_states: int, safety_buffer: int) -> None:
        """Cut the margin of the first counts of weighted sectors where the devices cannot hold it.

        Every process finds, for the sectors it solves, the largest share of
        the margin whose counted states (:meth:`_state_fit_bytes`) fit the
        budget of each of its devices (:func:`sector_margin_budget`); the
        counts of the run take that share.  A share of 1 leaves the counts as
        they are.  The sectors cut grow from a new start if they miss states
        (:meth:`_ensure_spectral_bracket`).
        """

        low = [
            self._initial_sector_count(representation, requested_states, safety_buffer, margin=0.0)
            for representation in range(self.representation_count)
        ]
        high = list(self._sector_counts)
        increment = max(1, int(safety_buffer))
        if self.mpi_context is None:
            fractions = {
                representation: self._margin_fraction_local(low, high, increment)
                for representation in self._owned_representations
            }
        else:
            fractions = self.mpi_context.execute(self, "sector_margin", (low, high, increment))
        counts = list(high)
        for representation, fraction in fractions.items():
            if fraction < 1.0:
                counts[representation] = low[representation] + int(
                    fraction * (high[representation] - low[representation]))
                self._margin_cut[representation] = fraction
        self._sector_counts = counts
        self.sector_margin_record = {
            str(representation): dict(fraction=float(fractions.get(representation, 1.0)),
                                      count=int(counts[representation]), full=int(high[representation]),
                                      without=int(low[representation]))
            for representation in range(self.representation_count)
        }

    def _margin_fraction_local(self, low: list[int], high: list[int], increment: int | None = None) -> float:
        """The largest share of the margin that the devices of this process hold (``largest_fitting_fraction``).

        A share below 1 is weighed after one growth of the sectors (``increment``, :func:`regrown_count`).
        """

        cp, _ = require_cupy()
        totals = {}
        for device_id in self.device_ids:
            with cp.cuda.Device(device_id):
                totals[device_id] = int(cp.cuda.runtime.memGetInfo()[1])
        return largest_fitting_fraction(
            self._state_fit_bytes, totals, sector_margin_budget(), low, high, increment=increment)

    @property
    def _sector_weight_array(self) -> np.ndarray:
        weights = getattr(self, "_sector_weights_cache", None)
        if weights is None:
            weights = np.asarray(getattr(self.decomposition, "sector_weights", None)
                                 if getattr(self.decomposition, "sector_weights", None) is not None
                                 else np.ones(self.representation_count), dtype=np.int64)
            self._sector_weights_cache = weights
        return weights

    @property
    def _weight_total(self) -> int:
        return int(np.sum(self._sector_weight_array))

    @property
    def _weighted(self) -> bool:
        return bool(np.any(self._sector_weight_array != 1))

    def _leading_states(self, representations: np.ndarray, requested: int) -> int:
        """How many of the globally sorted states hold ``requested`` states counted with their weights."""

        requested = int(requested)
        if not self._weighted or requested <= 0:
            return max(0, requested)
        cumulative = np.cumsum(self._sector_weight_array[np.asarray(representations, dtype=np.int64)])
        if cumulative.size == 0 or cumulative[-1] < requested:
            return int(cumulative.size) + 1
        return int(np.searchsorted(cumulative, requested)) + 1

    def _update_local_potential(self, full_potential) -> None:
        """Upload one shared invariant wedge field for all sector operators."""

        cp, _ = require_cupy()
        from ..SCF.symmetry_fields import SymmetryScalarField

        if isinstance(full_potential, SymmetryScalarField):
            if full_potential.reduction is self.decomposition.reduction:
                wedge = full_potential.values
            elif getattr(full_potential.reduction, "subgroup", None) is self.decomposition.reduction:
                # A field on the orbits of the full group (Symmetry/field_orbits.py): every orbit of the
                # sectors takes the value of its orbit of that group.
                wedge = full_potential.reduction.to_subgroup(full_potential.values)
            else:
                raise ValueError("local potential uses a different symmetry map")
        else:
            wedge = self.decomposition.invariant_wedge_values(full_potential)
        started = perf_counter()
        host_wedge = np.ascontiguousarray(wedge, dtype=np.float64)
        updated_buffers: set[tuple[int, int]] = set()
        for representation, (device_id, device) in enumerate(
            zip(
                self._sector_device_ids,
                self._sector_local_potentials,
                strict=True,
            )
        ):
            if device is None:
                continue
            pointer = (device_id, int(device.data.ptr))
            if pointer in updated_buffers:
                continue
            with cp.cuda.Device(device_id):
                device.set(host_wedge[self._sector_orbits[representation]])
            updated_buffers.add(pointer)
        # Sector Hamiltonians share the FP64 field above.  Their optional
        # mixed-precision Chebyshev recurrences own private FP32 shadows, so
        # refresh those shadows from the just-updated device field before any
        # sector is scheduled.  No host transfer is repeated here.
        for device_id, operator in zip(
            self._sector_device_ids, self._operators, strict=True
        ):
            if operator is None:
                continue
            recurrence = operator.mixed_precision_recurrence
            if recurrence is not None:
                with cp.cuda.Device(device_id):
                    recurrence.update_potential(
                        operator.effective_potential
                    )
        for device_id in self.device_ids:
            with cp.cuda.Device(device_id):
                synchronize()
        self.timing_stats.potential_update_seconds += perf_counter() - started

    @staticmethod
    def _global_order(
        results: list[CuPyEigvalResult],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.concatenate([result.eigenvalues for result in results])
        representations = np.concatenate(
            [
                np.full(result.eigenvalues.size, index, dtype=np.int32)
                for index, result in enumerate(results)
            ]
        )
        columns = np.concatenate(
            [
                np.arange(result.eigenvalues.size, dtype=np.int32)
                for result in results
            ]
        )
        order = np.argsort(values, kind="stable")
        return values[order], representations[order], columns[order]

    def _solve_sectors(
        self,
        settings: EigvalSettings,
        counts: list[int],
        previous_state_supplied: bool,
    ) -> tuple[list[CuPyEigvalResult], bool, list[str]]:
        sector_settings = replace(settings, safety_buffer=0)
        results: list[CuPyEigvalResult] = []
        restarted = False
        reasons: list[str] = []
        solved = self._run_sector_jobs(
            tuple(range(self.representation_count)),
            counts,
            sector_settings,
            reset=not previous_state_supplied,
        )
        for representation in range(self.representation_count):
            result = solved[representation]
            results.append(result)
            self._record_filter_precision(representation, result)
            self._record_handover(representation, result)
            restarted = restarted or result.restarted
            if result.restart_reason is not None:
                reasons.append(
                    f"representation {representation + 1}: {result.restart_reason}"
                )
        return results, restarted, reasons

    def _record_filter_precision(
        self, representation: int, result: CuPyEigvalResult
    ) -> None:
        """Count a later pass of one sector and whether it filtered in FP32.

        The record of the solve says so whichever MPI rank ran it;
        ``later_filter_precision`` reports from these counts.
        """

        if result.solver_path != "subspace":
            return
        passes = getattr(self, "_later_filter_passes", None)
        if passes is None:
            passes = self._later_filter_passes = {}
        count = passes.setdefault(representation, [0, 0])
        count[0] += 1
        count[1] += result.filter_precision == "float32"

    def _record_handover(self, representation: int, result: CuPyEigvalResult) -> None:
        """Count what the Ritz steps of one solve of one sector handed over.

        From the plain record of the solve (``handover_step``), which MPI
        brings from the rank that solved the sector.  Nothing is counted
        under ``PARSEC_CUPY_RITZ_HANDOVER=rotation``; under ``triangular`` a
        solve without such a record rotated because its sector has no
        hand-over route (a basis that MPI ranks share).
        """

        if getattr(self, "ritz_handover_policy", "rotation") == "rotation":
            return
        passes = getattr(self, "_handover_passes", None)
        if passes is None:
            passes = self._handover_passes = {}
        entry = passes.setdefault(representation, dict(
            first={}, later={}, first_conditions=[], later_condition_max=None, bands=[],
            products={}, holds=False, deferred_trims=0))
        step = getattr(result, "handover_step", None)
        if step is None:
            why = ("basis shared by MPI ranks"
                   if getattr(getattr(self, "mpi_context", None), "shared", False)
                   else "no hand-over route")
            steps = [dict(mode="rotation", note=why, condition=None, band=None, product=None)]
            path = result.solver_path
        else:
            steps, path = list(step.get("steps") or ()), step.get("path", result.solver_path)
            entry["holds"] = bool(step.get("holds", False))
        kind = "later" if path == "subspace" else "first"
        if kind == "first":
            entry["first_conditions"] = [item.get("condition") for item in steps]
        for item in steps:
            label = item["mode"] if not item.get("note") else f"{item['mode']} ({item['note']})"
            entry[kind][label] = entry[kind].get(label, 0) + 1
            condition = item.get("condition")
            if kind == "later" and condition is not None:
                previous = entry["later_condition_max"]
                entry["later_condition_max"] = condition if previous is None else max(previous, condition)
            if item.get("band") is not None:
                entry["bands"] = [list(item["band"])]
            if item.get("product") is not None:
                entry["products"][item["product"]] = entry["products"].get(item["product"], 0) + 1

    @property
    def ritz_handover(self) -> str:
        """What the Ritz steps of the sectors handed over (``PARSEC_CUPY_RITZ_HANDOVER``), for the backend details.

        ``rotation`` under that policy.  Under ``triangular`` the counts of
        the steps by what they handed over, for the first solves and the
        later passes of all sectors (also those of other MPI ranks), with
        the reasons where a step rotated; the trims that a later pass
        carried out; the products; and, of this process, the Ritz vectors
        formed for an export and the corrections of the density.  Before a
        solve ``triangular (prepared)``.
        """

        policy = getattr(self, "ritz_handover_policy", "rotation")
        if policy == "rotation":
            return "rotation"
        passes = getattr(self, "_handover_passes", None) or {}
        if not passes:
            return f"{policy} (prepared)"

        def counted(kind):
            total: dict[str, int] = {}
            for entry in passes.values():
                for label, count in entry[kind].items():
                    total[label] = total.get(label, 0) + count
            return ", ".join(f"{label} {count}" for label, count in sorted(total.items())) or "none"

        sectors = " ".join(map(str, sorted(passes)))
        parts = [f"{policy}: first solve {counted('first')}", f"later passes {counted('later')}",
                 f"sectors {sectors}"]
        trims = sum(entry["deferred_trims"] for entry in passes.values())
        if trims:
            parts.append(f"deferred trims {trims}")
        products: dict[str, int] = {}
        for entry in passes.values():
            for name, count in entry["products"].items():
                products[name] = products.get(name, 0) + count
        if products:
            parts.append("products " + ", ".join(f"{name} {count}" for name, count in sorted(products.items())))
        rotations = sum(
            solver.handover_record["ensure_rotations"]
            for solver in self._solvers if solver is not None
        )
        if rotations:
            parts.append(f"Ritz vectors formed {rotations}")
        density = getattr(self, "density_handover_record", None)
        if density and density.get("calls"):
            parts.append(
                f"density corrections |S| <= {density['largest']} in {density['calls']} sector densities, "
                f"fallbacks {density['fallbacks']}"
            )
        return "; ".join(parts)

    @property
    def ritz_handover_record(self) -> dict:
        """The record of the hand-over for timing.json: the policy, per sector what its steps handed over, and of the sectors of this process the counts of their solvers."""

        return dict(
            policy=getattr(self, "ritz_handover_policy", "rotation"),
            sectors={int(sector): dict(entry) for sector, entry in (getattr(self, "_handover_passes", None) or {}).items()},
            solvers={
                int(sector): dict(solver.handover_record)
                for sector, solver in enumerate(self._solvers)
                if solver is not None and hasattr(solver, "handover_record")
            },
        )

    def ensure_ritz_vectors(self) -> int:
        """Rotate the hand-over bases of the sectors of this process into their Ritz vectors, once.

        The one place where Ritz vectors are formed outside a pass
        (:meth:`eigval.CuPyEigvalSolver.ensure_ritz_vectors`), for the export
        of the orbitals and what reads them (``materialize_wavefunctions``:
        the archive, ``Output_All_States``, ``Energy_Refinement``).  Each
        sector on its device and stream.  Returns how many sectors were
        rotated; 0 under ``PARSEC_CUPY_RITZ_HANDOVER=rotation``.
        """

        cp, _ = require_cupy()
        rotated = 0
        for representation in self._owned_representations:
            solver = self._solvers[representation]
            if solver is None:
                continue
            with cp.cuda.Device(self._sector_device_ids[representation]):
                with self._streams[representation]:
                    rotated += bool(solver.ensure_ritz_vectors())
        return rotated

    def _run_one_sector(
        self,
        representation: int,
        count: int,
        settings: EigvalSettings,
        *,
        reset: bool,
        grow: bool = False,
        spectral_bound: Any | None = None,
    ) -> CuPyEigvalResult:
        """Run one independent solver on its assigned CUDA stream.

        With ``grow`` the reset moves the saved vectors to the host for the
        first solve to start from (:meth:`CuPyEigvalSolver.stage_growth_start`).
        """

        cp, _ = require_cupy()
        spilled = getattr(self, "_host_spill_sector_states", False)
        # The host buffer that the sector keeps, where the staging has
        # them (PARSEC_CUPY_SPILL_BUFFERS); a solver is handed none
        # otherwise and moves its states by the former calls.
        buffers = getattr(self, "_spill_buffers", None)
        staged = () if buffers is None else (buffers.get(representation),)
        # Calls and wall seconds of the two moves of this sector, under
        # either staging: [restores, their seconds, offloads, theirs].
        # Counted where the states moved: a basis that the devices of the
        # sector share never leaves them, and both calls return at once.
        moves = (
            getattr(self, "_spill_seconds", {}).setdefault(
                representation, [0, 0.0, 0, 0.0]
            )
            if spilled
            else None
        )
        with cp.cuda.Device(self._sector_device_ids[representation]):
            with self._streams[representation]:
                solver = self._solvers[representation]
                if reset:
                    held = (getattr(solver, "_state", None) is not None
                            or getattr(solver, "device_state", None) is not None)
                    if held and hasattr(solver, "allow_atomic_regrow"):
                        # A growth (_ensure_spectral_bracket) of a first solve that took the pseudo-atomic start
                        # takes it again (PARSEC_ATOMIC_START), before its state is staged or dropped
                        solver.allow_atomic_regrow(count)
                    if grow:
                        solver.stage_growth_start(count, settings)
                    else:
                        solver.reset()
                    if held and not spilled:
                        # A sector that starts again with more states (a growth from a new start,
                        # _ensure_spectral_bracket): the cached blocks of its former basis go back to the
                        # driver, where the larger basis, and the rule that shares it over the devices,
                        # find them.  A first solve resets solvers that hold nothing; states spilled to
                        # the host leave no basis in the pool (_release_sector_blocks).
                        devices = getattr(self, "device_ids", None) or (
                            self._sector_device_ids[representation],)
                        for device_id in devices:
                            with cp.cuda.Device(device_id):
                                cp.get_default_memory_pool().free_all_blocks()
                elif spilled:
                    moved = _vectors_on_host(solver)
                    started = perf_counter()
                    solver.restore_state_to_device(*staged)
                    if moved:
                        moves[0] += 1
                        moves[1] += perf_counter() - started
                result = solver.solve(
                    count,
                    settings=settings,
                    spectral_bound=spectral_bound,
                )
                if spilled:
                    moved = not _vectors_on_host(solver)
                    started = perf_counter()
                    host_state = solver.offload_state_to_host(*staged)
                    if moved and _vectors_on_host(solver):
                        moves[2] += 1
                        moves[3] += perf_counter() - started
                    assert host_state is not None
                    result = replace(
                        result,
                        vectors=host_state.subspace.vectors,
                        state=host_state,
                    )
                self._release_sector_blocks(representation)
                return result

    def _sector_vector_bytes(self) -> int:
        """Bytes of the vectors of the sectors solved here, at their counts.

        What the density step sums before it empties the pool
        (:meth:`CuPySymmetryDensityBuilder._release_large_unused_pool`): it
        is handed the vectors of these sectors and no others, each as many
        float64 columns as the solve in progress was asked for.
        """

        counts = getattr(self, "_sector_counts", None)
        if counts is None:
            return 0
        return np.dtype(np.float64).itemsize * sum(
            _solved_rows_of(self, representation)
            * int(counts[representation])
            for representation in self._owned_representations
        )

    def _release_sector_blocks(self, representation: int) -> None:
        """Return the unused pool blocks of a finished sector to its device.

        Only on the devices of ``pool_release_devices`` (see
        :func:`sector_pool_release_requested`), and only where the vectors
        of the sectors solved here together reach the bytes from which the
        density step empties the pool (:meth:`_sector_vector_bytes`).  With
        the states on their devices the blocks go back there in the same SCF
        step anyway, so that the next step takes no allocation that it did
        not take before; below that size the blocks stay through the density
        step and serve the next solve.  With the states spilled to the host
        (``PARSEC_CUPY_SECTOR_STATE_STORAGE``) the density step empties no
        device pool: there the release returns blocks that stayed cached
        before, so that the device holds the blocks of one sector at a time,
        and every sector takes its vectors and workspace from the driver
        again in each step.  So it does under the direct allocator, which a
        device too small for the states of its sectors is given together
        with the spill where both settings are ``auto``
        (:meth:`_configure_large_problem_allocator`), and where the pool has
        nothing to return.

        Called by the thread that solved the sector, with its device and
        stream current: the solve has synchronized that stream, so nothing
        queued reads a freed block, and the thread has no graph capture
        open, which returning memory to the driver would invalidate
        (:mod:`backends.cupy_capture`).  A capture that another thread has
        open on the device stays valid; for one on another device that was
        not measured, and a capture that is invalidated is recorded again
        and counted.  A block of which a part is still in use stays in the
        pool.
        """

        device_id = self._sector_device_ids[representation]
        counts = (getattr(self, "_pool_releases", None) or {}).get(device_id)
        if counts is None or (
            self._sector_vector_bytes() < _pool_release_orbital_bytes()
        ):
            return
        cp, _ = require_cupy()
        pool = cp.get_default_memory_pool()
        held = int(pool.total_bytes())
        pool.free_all_blocks(stream=self._streams[representation])
        counts[0] += 1
        # Exact while no other thread uses the pool of the device meanwhile.
        counts[1] += max(0, held - int(pool.total_bytes()))

    @property
    def sector_pool_releases(self) -> dict[int, dict[str, int]]:
        """Per device: how often a finished sector returned pool blocks, and the bytes.

        Reports what ran, so it is read after a solve; empty where no device
        releases (see :func:`sector_pool_release_requested`).
        """

        return {
            device_id: dict(releases=int(count), bytes=int(size))
            for device_id, (count, size) in (
                getattr(self, "_pool_releases", None) or {}
            ).items()
        }

    @property
    def spill_staging(self) -> dict[str, Any] | None:
        """How the sector states of this process went to the host and back.

        ``None`` where they stay on their devices.  Otherwise ``buffers``
        names the staging (``PARSEC_CUPY_SPILL_BUFFERS``), and under either
        ``restores`` and ``offloads`` count the calls that moved the states
        of a sector to its device before a solve and to the host behind
        it, with the wall seconds of those calls; a basis that the devices
        of its sector share is not moved and not counted.  With ``fresh`` the
        seconds of a restore end where ``cupy.asarray`` returns, which can
        be before its copy to the device has completed.  With
        ``persistent`` they are those of complete copies, the offloads
        hold the page-locking of each buffer once, and the record of the
        buffers is added (:attr:`spill_buffers.SpillBuffers.record`): the
        bound and where it comes from, the bytes that are page-locked and
        pageable, and the bytes that went up and down.  The uploads of the
        density step are counted by its builder.  Reports what ran, so it
        is read after a solve.
        """

        staging = getattr(self, "_spill_staging", None)
        if staging is None:
            return None
        moves = list((getattr(self, "_spill_seconds", None) or {}).values())
        record = dict(
            buffers=staging,
            restores=sum(item[0] for item in moves),
            restore_seconds=sum(item[1] for item in moves),
            offloads=sum(item[2] for item in moves),
            offload_seconds=sum(item[3] for item in moves),
        )
        buffers = getattr(self, "_spill_buffers", None)
        if buffers is not None:
            record.update(buffers.record)
        return record

    def _run_one_bound(
        self,
        representation: int,
        count: int,
        settings: EigvalSettings,
        *,
        reset: bool,
    ):
        """Prepare one sector's unchanged PARSEC Lanczos bound on its stream."""

        cp, _ = require_cupy()
        with cp.cuda.Device(self._sector_device_ids[representation]):
            with self._bound_streams[representation]:
                return self._solvers[representation].prepare_spectral_bound(
                    count,
                    settings=settings,
                    reset=reset,
                )

    def _run_sector_jobs(
        self,
        representations: tuple[int, ...],
        counts: list[int],
        settings: EigvalSettings,
        *,
        reset: bool,
        grow: bool = False,
    ) -> dict[int, CuPyEigvalResult]:
        context = getattr(self, "mpi_context", None)
        if context is None:
            return self._run_local_sector_jobs(representations, counts, settings, reset=reset, grow=grow)
        return context.execute(self, "solve", dict(
            representations=representations, counts=counts, settings=settings, reset=reset, grow=grow))

    def _run_local_sector_jobs(
        self,
        representations: tuple[int, ...],
        counts: list[int],
        settings: EigvalSettings,
        *,
        reset: bool,
        grow: bool = False,
    ) -> dict[int, CuPyEigvalResult]:
        """Submit independent sectors and merge timing after synchronization.

        With ``grow`` (and ``reset``) every sector starts its first solve
        from its saved vectors (:mod:`sector_growth`).
        """

        before = [item.as_dict() for item in self._sector_timing_stats]
        started = perf_counter()
        from_saved = {"grow": True} if grow else {}
        spectral_bounds: dict[int, Any] = {}
        if getattr(self, "_precompute_bounds", False):
            bound_started = perf_counter()
            spectral_bounds = {
                representation: self._run_one_bound(
                    representation, counts[representation], settings, reset=reset)
                for representation in representations
            }
            self.timing_stats.eigensolver_bound_prepare_wall_seconds += perf_counter() - bound_started
        elif self._bound_executor is not None and len(representations) > 1:
            bound_futures = {
                representation: self._bound_executor.submit(
                    self._run_one_bound,
                    representation,
                    counts[representation],
                    settings,
                    reset=reset,
                )
                for representation in representations
            }
            wait(bound_futures.values())
            spectral_bounds = {
                representation: bound_futures[representation].result()
                for representation in representations
            }
        if self._executor is None:
            results = {
                representation: self._run_one_sector(
                    representation,
                    counts[representation],
                    settings,
                    reset=reset,
                    **from_saved,
                    spectral_bound=spectral_bounds.get(representation),
                )
                for representation in representations
            }
        elif self._serial_per_device:
            # A shared queue of individual sectors can start a second sector
            # on a busy GPU when another GPU finishes early. One batch per
            # device bounds concurrent workspace and preserves the intended
            # sequential-on-each-device policy even with uneven sector sizes.
            def run_device_batch(device_id):
                return {
                    representation: self._run_one_sector(
                        representation, counts[representation], settings,
                        reset=reset,
                        **from_saved,
                        spectral_bound=spectral_bounds.get(representation),
                    )
                    for representation in representations
                    if self._sector_device_ids[representation] == device_id
                }

            futures = {
                device_id: self._executor.submit(run_device_batch, device_id)
                for device_id in dict.fromkeys(
                    self._sector_device_ids[index] for index in representations
                )
            }
            # Finish all in-flight CUDA work before propagating a failure;
            # callers may then safely restore allocator policy or free state.
            wait(futures.values())
            by_representation = {}
            for future in futures.values():
                by_representation.update(future.result())
            results = {index: by_representation[index] for index in representations}
        else:
            futures = {
                representation: self._executor.submit(
                    self._run_one_sector,
                    representation,
                    counts[representation],
                    settings,
                    reset=reset,
                    **from_saved,
                    spectral_bound=spectral_bounds.get(representation),
                )
                for representation in representations
            }
            wait(futures.values())
            # Dictionary insertion and retrieval follow the supplied PARSEC
            # representation order, independent of task completion order.
            results = {
                representation: futures[representation].result()
                for representation in representations
            }
        self.scheduler_batches += 1
        self.scheduler_wall_seconds += perf_counter() - started

        for sector_stats, snapshot in zip(
            self._sector_timing_stats, before, strict=True
        ):
            current = sector_stats.as_dict()
            for name, old_value in snapshot.items():
                if name == "initialization_seconds":
                    continue
                delta = current[name] - old_value
                setattr(
                    self.timing_stats,
                    name,
                    getattr(self.timing_stats, name) + delta,
                )
        return results

    def _ensure_spectral_bracket(
        self,
        results: list[CuPyEigvalResult],
        counts: list[int],
        requested_states: int,
        settings: EigvalSettings,
    ) -> tuple[list[CuPyEigvalResult], bool, list[str]]:
        """Grow sectors whose last computed value does not bracket the cutoff.

        The sectors that grew from a new start are left in
        ``_regrown_from_new_start`` for the trim of the step
        (:func:`regrown_trim_setting`).
        """

        restarted = False
        reasons: list[str] = []
        self._regrown_from_new_start = set()
        for _ in range(8):
            values, representations, _ = self._global_order(results)
            leading = self._leading_states(representations, requested_states)
            if values.size < leading:
                raise RuntimeError("symmetry sectors returned too few eigenvalues")
            cutoff = float(values[leading - 1])
            grow: list[int] = []
            # By index: a loop variable would hold the result of the last sector, and with it its basis,
            # through the growth below.
            for representation in range(len(results)):
                sector_size = sector_limit(self.decomposition, representation, counts[representation])
                if counts[representation] >= sector_size:
                    continue
                last = float(results[representation].eigenvalues[-1])
                scale = max(1.0, abs(cutoff), abs(last))
                if last <= cutoff + 1.0e-11 * scale:
                    grow.append(representation)
            if not grow:
                return results, restarted, reasons

            increment = max(1, settings.safety_buffer)
            sector_settings = replace(settings, safety_buffer=0)
            # A sector whose margin was cut for memory (_fit_sector_margins) grows by its estimated
            # deficit (bracket_deficits), at most 2 % per step, from a new start.  Where such sectors
            # fail, they grow alone in this round (PARSEC_CUPY_CUT_SECTORS_FIRST): the states they miss
            # put the cutoff too high for the others, which are tested again in the next round.
            cut = getattr(self, "_margin_cut", None) or {}
            fresh = tuple(representation for representation in grow if representation in cut)
            if fresh and cut_sectors_first_setting() == "auto":
                grow = list(fresh)
            kept = tuple(representation for representation in grow if representation not in cut)
            # Every growth is a first solve.  From random vectors it reads nothing of the basis it replaces:
            # the others give theirs back first as well (PARSEC_CUPY_SECTOR_GROWTH_RELEASE), or their devices
            # hold it beside half as many columns more.  ARPACK continues the seed of the saved state.
            release = (
                sector_growth_release_setting() == "auto"
                and settings.initial_method not in DEVICE_ITERATIVE_SOLVERS
            )
            # PARSEC_CUPY_SECTOR_WARM_GROWTH: a CHEBFF first solve starts from the vectors of the sector and new
            # random columns; they wait on the host, so that the devices hold what they hold for a random start.
            # CHEBDAV and ARPACK grow as before.
            warm = (
                sector_warm_growth_setting() == "auto"
                and settings.initial_method == "chebff"
            )
            from_saved = {"grow": True} if warm else {}
            deficits = (
                bracket_deficits(
                    [result.eigenvalues for result in results], self._sector_weight_array,
                    requested_states, fresh)
                if fresh else {}
            )
            for representation in grow:
                old_count = counts[representation]
                if representation in deficits:
                    # At most 2 % more per new start (regrown_count): the devices were too small for the
                    # full margin, and the cut count was weighed with that growth.
                    wanted = min(old_count + increment + deficits[representation],
                                 regrown_count(old_count, increment))
                else:
                    wanted = max(old_count + increment, (3 * old_count + 1) // 2)
                counts[representation] = min(
                    sector_limit(self.decomposition, representation, wanted), wanted)
                restarted = True
                reasons.append(
                    f"representation {representation + 1}: spectral bracket "
                    f"grew {old_count}->{counts[representation]}"
                    + (" from a new start" if representation in deficits else "")
                )
                # PARSEC_ATOMIC_START: a growth of a first solve from the start takes the start again, or keeps the
                # vectors of that solve, whether or not the growth resets the sector (on another MPI rank:
                # _run_one_sector)
                solvers = getattr(self, "_solvers", None) or ()
                solver = solvers[representation] if representation < len(solvers) else None
                if solver is not None and hasattr(solver, "allow_atomic_regrow"):
                    solver.allow_atomic_regrow(counts[representation])
            grown = {}
            if fresh:
                for representation in fresh:
                    results[representation] = None
                grown.update(self._run_sector_jobs(fresh, counts, sector_settings, reset=True, **from_saved))
                self._regrown_from_new_start.update(fresh)
            if kept:
                if release or warm:
                    for representation in kept:
                        results[representation] = None
                grown.update(self._run_sector_jobs(kept, counts, sector_settings, reset=release or warm, **from_saved))
            for representation in grow:
                results[representation] = grown[representation]
                self._record_filter_precision(
                    representation, grown[representation]
                )
                self._record_handover(representation, grown[representation])
        raise RuntimeError(
            "symmetry representation state allocation did not bracket the "
            "global requested eigenspectrum"
        )

    def _keeps_full_grid_states(self) -> bool:
        """Whether this is one sector of the identity that keeps the states of the full grid in every step.

        ``PARSEC_IDENTITY_SECTOR_STATES=auto`` (:func:`identity_sector_states_setting`) and a decomposition of one
        representation of the group of the identity alone (``AxisReflectionReduction.identity``: the sector of
        ``PARSEC_CUPY_SINGLE_SECTOR`` and of the shared spin fallback).
        """

        if getattr(self, "identity_sector_states", "auto") != "auto":
            return False
        decomposition = self.decomposition
        if int(getattr(decomposition, "representation_count", 0)) != 1:
            return False
        reduction = getattr(decomposition, "reduction", None)
        return reduction is not None and int(getattr(reduction, "group_order", 0)) == 1

    def _trim_sector_states_like_parsec(
        self,
        results: list[CuPyEigvalResult],
        counts: list[int],
        requested_states: int,
        safety_buffer: int,
        keep: frozenset = frozenset(),
    ) -> None:
        """Apply the port's active-state count of the sectors for the next SCF step.

        The rule is this port's own: each sector is counted among the lowest
        ``N_states-1`` globally sorted values and then admits at most
        ``safety_buffer`` (``Subspace_Buffer_Size``) further values from the
        remainder; a device view of its leading Ritz columns keeps them.
        PARSEC 1.5 does otherwise: its ``eigen_sort`` counts each
        representation among the lowest ``N_states`` values and adds none
        (``nrep_add = 0``, ``eigval.F90`` 1344-1356 and 906-931), its arrays
        never shrink (``eig_adj_size``, 1436), and it does not read
        ``Subspace_Buffer_Size``.  The sectors in ``keep`` are not trimmed in
        this step; one sector of the identity is not trimmed under
        ``PARSEC_IDENTITY_SECTOR_STATES=auto`` (:meth:`_keeps_full_grid_states`).
        """

        if safety_buffer < 1:
            return
        _, representations, _ = self._global_order(results)
        leading = self._leading_states(representations, max(0, requested_states - 1))
        base = np.bincount(
            representations[:leading],
            minlength=self.representation_count,
        )
        extra = np.zeros(self.representation_count, dtype=np.int64)
        for representation in representations[leading:]:
            index = int(representation)
            if extra[index] < safety_buffer:
                extra[index] += 1
            if np.all(extra >= safety_buffer):
                break
        desired = np.maximum(1, base + extra)
        context = getattr(self, "mpi_context", None)
        changes = []
        for representation, solver in enumerate(self._solvers):
            new_count = min(counts[representation], int(desired[representation]))
            if representation in keep:
                new_count = counts[representation]
            if new_count < counts[representation]:
                step = getattr(results[representation], "handover_step", None)
                if step is not None and step.get("holds"):
                    # The state holds a hand-over: its next pass carries the
                    # trim out (CuPyEigvalSolver.truncate_state).
                    entry = (getattr(self, "_handover_passes", None) or {}).get(representation)
                    if entry is not None:
                        entry["deferred_trims"] += 1
                # truncate_state creates only leading-column views; it does
                # not launch a kernel and is therefore device-context neutral.
                if context is None:
                    solver.truncate_state(new_count)
                else:
                    changes.append((representation, new_count))
                counts[representation] = new_count
        if context is not None and changes:
            context.execute(self, "trim", changes)

    def _fix_sector_states(
        self,
        results: list[CuPyEigvalResult],
        counts: list[int],
        requested_states: int,
    ) -> None:
        """``Fix_Number_Eigenvalues``: every sector keeps its share of ``States_Num``.

        PARSEC solves, per representation, the number of levels the restart
        file holds there and keeps it in every later solve, without the
        ``Subspace_Buffer_Size`` buffer (``restart_run.F90``,
        ``eigval.F90:679-685``).  The sectors of this solver are found by
        the first solve of the run, whose spectral bracket identifies the
        lowest ``States_Num`` levels: each sector then keeps exactly the
        levels it holds among them (at least one; PARSEC fails with a
        representation of none), ``States_Num`` vectors in all, and no
        later solve grows or trims it.
        """

        _, representations, _ = self._global_order(results)
        share = np.bincount(
            representations[: self._leading_states(representations, requested_states)],
            minlength=self.representation_count,
        )
        desired = np.maximum(1, share)
        context = getattr(self, "mpi_context", None)
        changes = []
        for representation, solver in enumerate(self._solvers):
            new_count = min(counts[representation], int(desired[representation]))
            if new_count < counts[representation]:
                step = getattr(results[representation], "handover_step", None)
                if step is not None and step.get("holds"):
                    entry = (getattr(self, "_handover_passes", None) or {}).get(representation)
                    if entry is not None:
                        entry["deferred_trims"] += 1
                if context is None:
                    solver.truncate_state(new_count)
                else:
                    changes.append((representation, new_count))
                counts[representation] = new_count
        if context is not None and changes:
            context.execute(self, "trim", changes)

    def _pack_selected_wedge_vectors(
        self,
        results: list[CuPyEigvalResult],
        selected_representations: np.ndarray,
        selected_columns: np.ndarray,
    ) -> CuPySymmetryOrbitals:
        """Retain sector views instead of allocating a dense packed wedge.

        The old representation packed every selected orbital into a
        ``wedge_size x requested_states`` array.  That duplicated all sector
        Ritz vectors solely to sum their squared magnitudes for the density.
        Keeping the already resident sector arrays and their global-column
        map removes that copy; :class:`CuPySymmetryDensityBuilder` performs
        the identical representation-wise sum.
        """

        return CuPySymmetryOrbitals(
            scaled_wedge_vectors=None,
            representations=np.ascontiguousarray(
                selected_representations, dtype=np.int32
            ),
            full_to_wedge=self.decomposition.reduction.full_to_wedge,
            # The expansion maps stay on the host until signed full-grid
            # states are materialized; see CuPySymmetryOrbitals.
            device_full_to_wedge=None,
            phases=self.decomposition.phases,
            full_size=self.decomposition.full_size,
            representation_columns=np.ascontiguousarray(
                selected_columns, dtype=np.int32
            ),
            sector_vectors=tuple(result.vectors for result in results),
            # What the columns of each sector hold where a later pass handed
            # over X L^-T; results that MPI sent carry none.
            sector_handovers=tuple(getattr(result, "handover", None) for result in results),
            # The static orbit lists and scales formed at construction are
            # handed out as they are.  Sectors solved by another MPI rank
            # have none: a rank's density command selects only its own
            # sectors, and the root's density hook reads just the selection.
            sector_orbits=self._sector_orbits,
            sector_scales=self._sector_scales,
            sector_expansions=getattr(self, "_sector_expansions", None),
            wedge_size=self.decomposition.wedge_size,
            point_group=(
                self.decomposition.reduction
                if hasattr(self.decomposition.reduction, "coset_images")
                else None
            ),
            remote_sectors=(getattr(self, "mpi_context", None) is not None
                            and self.mpi_context.size > 1),
            spin_channel=(
                int(self._active_spin_channel)
                if getattr(self, "_spin_channels", None) is not None
                else None
            ),
        )

    def __call__(
        self,
        operator: Any,
        requested_states: int,
        *,
        settings: EigvalSettings,
        state: object | None = None,
    ) -> CuPySymmetryEigvalResult:
        """Solve all sectors, globally sort them, and expand selected states."""

        if operator is not self.full_operator:
            raise ValueError("symmetry SCF received a different full Hamiltonian")
        if state is None:
            self.reset()
        elif state is not self._state:
            raise ValueError("SCF state does not belong to this symmetry eigensolver")

        requested_states = int(requested_states)
        if requested_states < 1:
            raise ValueError("requested_states must be positive")
        buffer = int(getattr(self, "fixed_state_buffer", 0) or 0)
        if buffer > int(settings.safety_buffer):
            # Fix_Number_Eigenvalues under PARSEC_FIXED_STATES_BUFFER=auto: the sectors work with the buffer of a run
            # without the keyword, which the settings of the SCF (PARSEC's nn = nec) leave out
            settings = replace(settings, safety_buffer=buffer)
        refusal = irrep_units_refusal(self.decomposition, settings)
        if refusal is not None:
            raise ValueError(refusal)
        if self._sector_counts is None:
            self._sector_counts = [
                self._initial_sector_count(
                    representation,
                    requested_states,
                    settings.safety_buffer,
                )
                for representation in range(self.representation_count)
            ]
            self._margin_cut = {}
            self.sector_margin_record = None
            if self._weighted and sector_margin_policy() == "auto":
                self._fit_sector_margins(requested_states, settings.safety_buffer)
        elif (
            self._state is not None
            and requested_states != self._state.requested_states
            and self._keeps_full_grid_states()
        ):
            # A loop that changed its count of states (PARSEC_STATES_CLOSE_MULTIPLET): the full grid starts its solver
            # again with the new count and the buffer, and one sector of the identity takes the same count, which
            # starts its solver again too (PARSEC_IDENTITY_SECTOR_STATES).
            self._sector_counts = [self._initial_sector_count(0, requested_states, settings.safety_buffer)]
        counts = self._sector_counts
        if self.mpi_context is None:
            self._configure_large_problem_allocator(counts)
        else:
            self.mpi_context.execute(self, "configure_memory", counts)

        # CuPyHamiltonianBackend.bind has already retained this exact host
        # field on the full backend.  It is invariant by construction after
        # symmetry-sector densities are used; orbit averaging removes only
        # roundoff before the wedge upload.
        full_potential = (
            np.asarray(self.full_operator.effective_potential.get(), dtype=np.float64)
            if self._local_potential_getter is None
            else self._local_potential_getter()
        )
        if self.mpi_context is None:
            self._update_local_potential(full_potential)
        else:
            self.mpi_context.update_potential(self, full_potential)

        previous = state is not None
        if previous and len(self.device_ids) > 1:
            # Two A40s otherwise exhaust VRAM on the 1625-atom example.
            # Keep the established single-device allocation/reuse pattern:
            # early release did not demonstrate a one-GPU speed benefit.
            state.release_sector_snapshots()
        if (
            not previous
            and self.mpi_context is None
            and getattr(self, "atomic_start_source", None) is not None
            and (
                getattr(settings, "initial_method", None) == "chebff"
                or (getattr(settings, "initial_method", None) == "chebdav" and getattr(self, "atomic_chebff", False))
            )
        ):
            # PARSEC_ATOMIC_START=auto: the starts of all the sectors formed first, their levels checked together
            # for an open shell (Eigensolvers/atomic_start.py); only before CHEBFF first solves, which read them, and
            # the CHEBDAV first solves that take CHEBFF from the start where it fills them
            # (PARSEC_DEFAULT_FIRST_SOLVE=auto, CuPyEigvalSolver.solve)
            from .atomic_start import gate_sector_starts

            gate_sector_starts(self, counts)
        results, restarted, reasons = self._solve_sectors(
            settings, counts, previous
        )
        # Fix_Number_Eigenvalues: the counts of the sectors stay those of the
        # first solve of the run (eigval.F90: nn = nec = mm after every solve).
        frozen = bool(getattr(self, "fixed_state_count", False)) and previous
        if frozen:
            bracket_restarted, bracket_reasons = False, []
        else:
            results, bracket_restarted, bracket_reasons = self._ensure_spectral_bracket(
                results, counts, requested_states, settings
            )
        restarted = restarted or bracket_restarted
        reasons.extend(bracket_reasons)

        values, representations, columns = self._global_order(results)
        # With weighted sectors the leading states that hold the requested ones counted with their weights.
        leading = self._leading_states(representations, requested_states)
        # (and their weights: the level that the window ends in shares what is left of it, PARSEC_WEIGHTED_STATE_COUNT)
        leading, selected_weights = self._weighted_selection(values, representations, leading, requested_states)
        selected_values = np.asarray(values[:leading], dtype=np.float64)
        selected_representations = representations[:leading]
        selected_columns = columns[:leading]
        vectors = self._pack_selected_wedge_vectors(
            results, selected_representations, selected_columns
        )

        residual_norms = None
        if all(result.residual_norms is not None for result in results):
            residual_norms = np.asarray(
                [
                    results[int(rep)].residual_norms[int(column)]
                    for rep, column in zip(
                        selected_representations,
                        selected_columns,
                        strict=True,
                    )
                ],
                dtype=np.float64,
            )

        if getattr(self, "fixed_state_count", False):
            if not frozen:
                self._fix_sector_states(results, counts, requested_states)
        elif self._keeps_full_grid_states():
            # One sector of the identity keeps the states of the full grid (PARSEC_IDENTITY_SECTOR_STATES).
            pass
        else:
            self._trim_sector_states_like_parsec(
                results,
                counts,
                requested_states,
                settings.safety_buffer,
                # Those that grew from a new start in this step keep their states (regrown_trim_setting).
                keep=(
                    frozenset(getattr(self, "_regrown_from_new_start", None) or ())
                    if not frozen and regrown_trim_setting() == "auto"
                    else frozenset()
                ),
            )
        iterative_counts = None
        if all(getattr(result, "iterative_counts", None) is not None for result in results):
            iterative_counts = (
                tuple(int(result.iterative_counts[0]) for result in results),
                tuple(int(result.iterative_counts[1]) for result in results),
            )

        solves_completed = 1 if self._state is None else self._state.solves_completed + 1
        self._state = CuPySymmetryEigvalState(
            requested_states=requested_states,
            sector_state_counts=tuple(counts),
            sector_states=(
                tuple(None for _ in self._solvers)
                if getattr(self, "_host_spill_sector_states", False)
                else tuple(None if solver is None else solver.device_state for solver in self._solvers)
            ),
            solves_completed=solves_completed,
        )
        paths = {result.solver_path for result in results}
        solver_path = paths.pop() if len(paths) == 1 else "mixed"
        return CuPySymmetryEigvalResult(
            eigenvalues=selected_values,
            vectors=vectors,
            residual_norms=residual_norms,
            state=self._state,
            solver_path=solver_path,
            restarted=restarted,
            restart_reason="; ".join(reasons) if reasons else None,
            representations=np.asarray(selected_representations, dtype=np.int32),
            representation_columns=np.asarray(selected_columns, dtype=np.int32),
            iterative_counts=iterative_counts,
            state_weights=selected_weights,
            state_partners=self._state_partners(selected_representations),
            working_eigenvalues=np.asarray(values, dtype=np.float64),
        )

    def _weighted_selection(self, values, representations, leading: int, requested_states: int):
        """``(count, weights)`` of the states that weighted sectors return (``CuPySymmetryEigvalResult.state_weights``);
        ``(leading, None)`` without weighted sectors.

        The ``leading`` lowest states of the global order hold ``requested_states`` states counted with their weights,
        the last of them possibly with more partners than are left.  Under ``PARSEC_WEIGHTED_STATE_COUNT=auto``, in a
        run of Fermi occupations of one channel, the level that the window ends in (the last state and every solved
        state within :func:`weighted_level_width` of it that can be its partner, :meth:`_level_partners`, or within
        :data:`WEIGHTED_LEVEL_EXACT`, selected or not: partners of one level that several solved states hold; a
        distinct level among them above the last state takes no state) shares the states that are left, each of its
        states by its weight: the weights add up to
        ``requested_states``, as the full grid counts its states, and stay those of the sectors below that level.  This
        includes a window whose weights add up exactly but ends inside a level (the next solved state within the
        width of the last).  The density of such a level is then that of its whole multiplet scaled, averaged over the
        full group as every density of these sectors, whatever combinations of its partners the solved states are.
        Under ``off``, with ``occup.in`` (whose entries go to whole partners) and in the spin channels, every partner
        of the last state counts, as before.
        """

        if not self._weighted:
            return leading, None
        sector_weights = np.asarray(self._sector_weight_array, dtype=np.float64)
        weights = sector_weights[np.asarray(representations[:leading], dtype=np.int64)].copy()
        if (
            not weights.size
            or weighted_state_count_setting() != "auto"
            or not getattr(self, "fermi_occupations", True)
            or getattr(self, "_spin_channels", None) is not None
        ):
            return leading, weights
        values = np.asarray(values, dtype=np.float64)
        sectors = np.asarray(representations, dtype=np.int64)
        last = float(values[leading - 1])
        width = weighted_level_width(getattr(self, "level_tolerance", None), last)
        exact = WEIGHTED_LEVEL_EXACT * max(1.0, abs(last))
        partner = self._level_partners(int(sectors[leading - 1]))

        def member(index: int) -> bool:
            gap = abs(float(values[index]) - last)
            return gap <= exact or (gap <= width and (partner is None or partner(int(sectors[index]))))

        end = leading
        while end < values.size and abs(float(values[end]) - last) <= width:
            end += 1
        above = [index for index in range(leading, end) if member(index)]
        stop = above[-1] + 1 if above else leading
        if stop == leading and float(np.sum(weights)) <= float(requested_states):
            # the window ends between levels
            return leading, weights
        start = leading - 1
        while start > 0 and abs(float(values[start - 1]) - last) <= width:
            start -= 1
        members = np.asarray([index for index in range(start, stop) if index == leading - 1 or member(index)])
        level = sector_weights[sectors[:stop]].copy()
        outside = np.ones(stop, dtype=bool)
        outside[members] = False
        # a level of another representation between the partners above the last state takes no state
        level[leading:stop][outside[leading:stop]] = 0.0
        left = float(requested_states) - float(np.sum(level[outside]))
        group = float(np.sum(level[members]))
        if not 0.0 < left < group:
            return leading, weights
        level[members] *= left / group
        return stop, level

    def _level_partners(self, sector: int):
        """Whether the states of a sector may be partners of a level of a state of ``sector`` (``None``: not known).

        States of sectors of one weight can be (two states of one sector, as the 6-fold levels of conventional bcc Na
        2x2x2; two sectors that a symmetry of the cell beyond the group of the sectors exchanges, as the 12-fold
        levels of bcc Na 4x4x4 in two sectors of weight 6, which ``sector_partner_masks`` does not flag); states of
        sectors of different weights where both hold a representation whose partners several solved states share
        (``decomposition.sector_partner_masks``, as ``occup.in`` compares partners) or where neither mask is set (a
        level that such a symmetry spreads over sectors of weights 3 and 6: the 24-fold Fermi level of bcc Na 4x4x4,
        whose window ends inside it with ``States_Num`` 66, 70 or 74 at 3000 K, converged in 9 steps; split by weight
        none converged in 150, nor did the full grid or ``off``).  Other states are distinct levels however close:
        a level of weight 1 that lies 1.75e-5 Ry above a t level of weight 3 in an Na15 cluster of Oh (whose sector
        has a mask) does not share its states (7.3e-6 Ry from the full grid at 3000 K where it did).

        A level is shared as a whole, and its density stays symmetric, only where every partner of it joins; a level
        whose partners lie in sectors of different weights, one of them with a mask that the other does not share,
        and that the eigensolver leaves more than 1e-8 Ry apart is shared in part.
        """

        decomposition = getattr(self, "decomposition", None)
        masks = getattr(decomposition, "sector_partner_masks", None)
        if masks is None:
            return None
        weights = np.asarray(self._sector_weight_array)

        def partner(other: int) -> bool:
            if int(weights[other]) == int(weights[sector]):
                return True
            if int(masks[sector]) == 0 and int(masks[other]) == 0:
                return True
            return bool(int(masks[sector]) & int(masks[other]))

        return partner

    def _state_partners(self, representations) -> tuple[int, ...] | None:
        """The partner masks of the selected states of weighted sectors (``CuPySymmetryEigvalResult.state_partners``)."""

        if not self._weighted:
            return None
        masks = getattr(self.decomposition, "sector_partner_masks", None)
        if masks is None:
            return None
        return tuple(int(masks[int(representation)]) for representation in representations)


class SectorSpinChannel:
    """One spin channel of a :class:`CuPySymmetrySCFEigensolver` (see ``for_spin_channel``).

    A callable with the interface of the solver itself for the SCF loop of
    one channel: every call first puts the channel's sector solvers, state
    and counts in place in the shared solver.
    """

    def __init__(self, solver: CuPySymmetrySCFEigensolver, index: int) -> None:
        self.solver = solver
        self.index = int(index)

    def _active(self) -> CuPySymmetrySCFEigensolver:
        self.solver._activate_spin_channel(self.index)
        return self.solver

    def __call__(self, operator, requested_states, *, settings, state=None):
        return self._active()(operator, requested_states, settings=settings, state=state)

    @property
    def state(self):
        return self.solver._channel_value(self.index, "_state")

    def reset(self) -> None:
        self._active().reset()

    def start_new_scf_loop(self):
        return self._active().start_new_scf_loop()

    def projector_force_terms(self, representations, columns, occupations) -> np.ndarray:
        return self._active().projector_force_terms(representations, columns, occupations)

    def ensure_ritz_vectors(self) -> int:
        return self._active().ensure_ritz_vectors()


__all__ = [
    "CuPySymmetryEigvalResult",
    "CuPySymmetryEigvalState",
    "CuPySymmetryOrbitals",
    "CuPySymmetrySCFEigensolver",
    "SectorSpinChannel",
    "first_sector_count",
    "sector_placement_costs",
    "selected_device_ids",
]
