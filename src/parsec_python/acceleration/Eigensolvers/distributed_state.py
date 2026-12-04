"""Sector subspace shared by several CUDA devices of one node.

The owner-centred multi-device route keeps the whole ``N x m`` Ritz basis of
a symmetry sector on one device and only lends columns to the others for
filtering.  Here no device ever holds the whole basis.  The data flow is the
orbital-parallel scheme of GPU SPARC (Sharma et al., J. Chem. Phys. 158,
204117 (2023), Sec. II), with direct device-to-device copies instead of host
staging:

* each device filters, and applies ``H`` to, its own block of columns - no
  communication;
* the filtered columns and ``H`` times them are exchanged so that each device
  holds a block of rows of every column, forms its part of ``X.T X`` and
  ``X.T H X``, and later rotates its rows;
* the small generalized eigenproblem and all of its stability audits run on
  the owner (:func:`rayleigh_ritz.solve_whitened_ritz_on_device`), or with
  ``PARSEC_CUPY_RITZ_DENSE_BACKEND=host`` on the host exactly as in the
  single-device route (:func:`rayleigh_ritz.solve_whitened_ritz`);
* the rotated rows return to column blocks for the next filter.

Applies to operators that were given a group of at least two devices.
``PARSEC_CUPY_DISTRIBUTED_STATE=auto``, the default, shares a basis whose
blocks fit the devices (see :func:`shared_basis_devices`); ``1`` shares every
one and ``0`` none.

A shared basis is filtered in FP64 and solved in its filtered form in every
pass, with QR on the owner only as the fallback after a failed stability
audit.  That holds for every cycle of the CHEBFF first solve too, as it does
for a basis on one device unless ``PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ=0``
orthonormalizes it there.  ``auto`` leaves a basis on
its owner where ``PARSEC_CUPY_GENERALIZED_RITZ`` and its work threshold
select orthonormalization for later passes; ``1`` shares it regardless.
Results differ from a single-device route that also filters in FP64 and
takes the generalized solve in every pass only by the summation order of
the Gram matrices.

A device holds one tall block in the Ritz step: the columns are re-laid as
rows inside their own block a slab at a time, ``H`` times each slab follows
it to the row layout and is projected there, and the rows are rotated in
place.  ``PARSEC_CUPY_DISTRIBUTED_STATE_BLOCKS=2`` selects the former step,
which exchanges the filtered columns as a whole into a row block of their
own, and ``3`` the one before it, which also keeps ``H`` times the columns
as a tall block (see :func:`tall_blocks_per_device`).

The block of a device holds two ranges of columns side by side: its share
of the lower and of the upper half of the columns, which later passes filter
at different degrees.  ``PARSEC_CUPY_DISTRIBUTED_STATE_LAYOUT=contiguous``
selects the former layout, one range of neighbouring columns per device (see
:func:`interleaved_layout_requested`, :class:`ColumnLayout`).  The row blocks
hold the columns in their own order either way.
"""

from __future__ import annotations

from concurrent.futures import wait
from dataclasses import dataclass
from math import gcd
import os
from threading import Lock
from time import perf_counter
from typing import Any
from weakref import ref

import numpy as np

from parsec_python.Eigensolvers.chebff import ChebFFCycle, ChebFFSettings
from parsec_python.Eigensolvers.spectral_bounds import bound_request
from parsec_python.Eigensolvers.filter_plan import later_filter_blocks
from parsec_python.Eigensolvers.subspace import SubspaceSettings, subspace_filter_bounds

from ..backends.cupy import device_stage, require_cupy
from ..backends.cupy_stencil_major import CuPyStencilMajorFiniteDifference
from .chebff import (
    DeviceChebFFResult,
    DeviceChebFFState,
    _initial_filter_lower_bound,
    _updated_filter_bounds,
)
from .chebyshev import FilterBlock, subspace_filter_blocks, uniform_filter_blocks
from .distributed_filter import DistributedFilter, _pool, block_partitions, starting_sigmas
from .irrep_projection import orthonormal_in_unit
from .lapack_random import LapackRandom
from .orthogonalize import orthonormalize_complete_subspace
from .rayleigh_ritz import (
    DeviceRayleighRitzResult,
    GeneralizedRitzStabilityError,
    _condition_policy,
    _device_overlap_condition,
    _gram_slab_width,
    _lower_triangle_product,
    _mirrored_lower,
    _overlap_policy,
    _rotate_in_place,
    _streaming_bytes,
    _symmetric_overlap,
    _whole_multiple,
    dense_solve_on_device,
    generalized_ritz_requested,
    gram_multiple,
    rayleigh_ritz,
    ritz_route_rows,
    solve_whitened_ritz,
    solve_whitened_ritz_on_device,
)
from .sector_growth import new_column_scale
from .spectral_bounds import LanczosBoundResult, lanczos_upper_bound
from .tall_product import transposed_product
from .subspace import (
    DeviceSubspaceResult,
    DeviceSubspaceState,
    _validate_state,
    filter_degree,
)
# The triangular hand-over of the Ritz step (PARSEC_CUPY_RITZ_HANDOVER).
from .handover import (
    HandoverStep, RitzHandover, first_cycle_condition_limit, handover_order, handover_slab_columns, handover_slabs,
    release_coefficients,
)
from .chebff import first_solve_modes
from .rayleigh_ritz import _triangular_in_place, solve_whitened_handover, solve_whitened_handover_on_device
from .subspace import as_ritz_state


_ALGORITHM = "distributed_generalized_cholesky_rayleigh_ritz"
# The most bytes of a slab of ``H X`` where the blocks of a shared basis fit
# a device with it (see :func:`wider_slabs_fit`); 4 GiB otherwise.
_WIDER_SLAB_BYTES = 6 << 30
# The bytes, in all rows, of the columns that a round of the Ritz step with
# one tall block brings together on four or more devices where no budget is
# set and :func:`round_bytes` names no other: a slab is an even share of
# them for every device (see :func:`slab_columns`), 1 GiB with four.
_ROUND_BYTES = 4 << 30
# What they were, 2 GiB per slab with four devices: the widest a slab of
# that step grows to meet the floor of :func:`min_slab_columns`.
_FORMER_ROUND_BYTES = 8 << 30
# The most bytes of a slab of that step on two devices where no budget is
# set and :func:`pair_slab_bytes` names no other limit: a round of 2 GiB.
_PAIR_SLAB_BYTES = 1 << 30
# What it was, rounds of 4 GiB: the widest a slab of that step on two
# devices grows to meet the floor.
_FORMER_PAIR_SLAB_BYTES = 2 << 30
# The fewest columns of a slab of that step where the limits above leave
# fewer (see :func:`min_slab_columns`).
_MIN_SLAB_COLUMNS = 32
# The columns of a slab of the overlap of a row block where neither they nor
# a count of slabs are named (see :func:`overlap_slab_width`).
_OVERLAP_SLAB_COLUMNS = 128
# The three ways to split four devices into two pairs: the partner of every
# device in each turn of an exchange that takes its copies pair by pair (see
# :func:`paired_exchange_requested`).
_PAIR_TURNS = ((1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
# The bytes of an exchange chunk where ``PARSEC_CUPY_EXCHANGE_CHUNK_BYTES``
# names none (see :func:`exchange_chunk_bytes`).
_EXCHANGE_CHUNK_BYTES = 1 << 30
# The part of that chunk by which an exchange buffer may exceed it to hold
# a block or a slab whole (see :func:`exchange_chunk_limit`): an eighth.
_EXCHANGE_CHUNK_MARGIN = 8
# What a rule counts for the estimate of a condition number beside the four
# ``m x m`` arrays of its work array: doubles per state and for any size,
# and the bytes of the cuSOLVER handle of a thread (see
# :func:`condition_helper_bytes`).
_SPECTRUM_WORK_PER_STATE = 128
_SPECTRUM_WORK_DOUBLES = 1 << 18
_CUSOLVER_HANDLE_BYTES = 64 << 20


def distributed_state_policy() -> str:
    """Return ``off``, ``on`` or ``auto`` from ``PARSEC_CUPY_DISTRIBUTED_STATE``.

    ``auto`` is the default.
    """

    value = os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE", "auto").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false", "auto"}:
        raise ValueError("PARSEC_CUPY_DISTRIBUTED_STATE must be on, off, or auto")
    if value == "auto":
        return "auto"
    return "on" if value in {"1", "on", "true"} else "off"


def keeps_column_ranges() -> bool:
    """Whether later passes filter the columns each device already holds.

    The default.  ``PARSEC_CUPY_DISTRIBUTED_STATE_RANGES=balanced`` instead
    moves columns between devices whenever the filter degrees shift the work
    split.  The high-degree half of the usual later pass costs 1.5 times the
    low-degree half, so balancing shortens the filter, but every block then
    needs 25% headroom and a moved block exists twice for as long as the
    caller holds the previous basis: about half as much memory again.
    :func:`interleaved_layout_requested` balances fixed ranges instead.
    """

    value = os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE_RANGES", "fixed").strip().lower()
    if value not in {"fixed", "balanced"}:
        raise ValueError("PARSEC_CUPY_DISTRIBUTED_STATE_RANGES must be fixed or balanced")
    return value == "fixed"


def interleaved_layout_requested() -> bool:
    """Whether every device holds columns of both halves of the basis.

    The default.  ``PARSEC_CUPY_DISTRIBUTED_STATE_LAYOUT=contiguous`` selects
    the former layout, one range of neighbouring columns per device.  A
    later pass filters the lower half of its blocks at ``degree - delta``
    and the upper half at ``degree + delta``
    (:func:`chebyshev.subspace_filter_blocks`).  With contiguous ranges half
    of the devices then filter at the higher degree only and the others wait
    for them.  Interleaved, a device holds its share of each half
    (:func:`interleaved_ranges`): all devices do the same work in every pass,
    no column moves and no block needs headroom.  The later passes of 19,392
    electrons on 16 GPUs then filtered a sector in 16.4 s instead of 19.5 and
    those of 23,768 electrons in 25.6 instead of 30.5, which took 3.0 and
    4.2 s off runs of 89.3 and 140.0 s at the same peak memory.  The layout
    is that of the trial basis and stays.

    Balanced ranges (:func:`keeps_column_ranges`) move columns between the
    devices instead, and theirs are contiguous: left unset, the layout
    follows the ranges, and ``interleaved`` named together with balanced
    ranges is an error.

    The filtered columns and the row blocks are the same in both layouts.
    What differs is the order in which a device adds up its columns of the
    density and, with one or two tall blocks, how the projection is cut into
    slabs, so the results differ by round-off.
    """

    value = os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE_LAYOUT")
    if value is None:
        return keeps_column_ranges()
    value = value.strip().lower()
    if value not in {"contiguous", "interleaved"}:
        raise ValueError("PARSEC_CUPY_DISTRIBUTED_STATE_LAYOUT must be contiguous or interleaved")
    if value == "interleaved" and not keeps_column_ranges():
        raise ValueError(
            "PARSEC_CUPY_DISTRIBUTED_STATE_LAYOUT=interleaved needs the fixed ranges of "
            "PARSEC_CUPY_DISTRIBUTED_STATE_RANGES"
        )
    return value == "interleaved"


def interleaved_ranges(blocks, devices: int):
    """Two column ranges per device: its shares of the two halves of ``blocks``.

    The lower half is what a later pass filters at its lower degree: half of
    the blocks of full width, rounded up
    (:func:`chebyshev.subspace_filter_blocks`).  Each half is cut into
    ``devices`` parts of whole blocks, as equal in number as they can be,
    and device ``k`` holds part ``k`` of both.  The top block is then the
    last one of the last device, and the leading columns of the basis are
    the leading columns of every device (see :class:`DistributedBasis`).
    Returns ``None`` where a half has fewer blocks than there are devices.
    """

    blocks = tuple(blocks)
    devices = int(devices)
    width = blocks[0].stop - blocks[0].start
    low = (sum(block.stop - block.start == width for block in blocks) + 1) // 2
    high = len(blocks) - low
    if min(low, high) < devices:
        return None
    ranges = []
    for index in range(devices):
        lower = low * index // devices, low * (index + 1) // devices
        # Rounded the other way, so that the larger parts of one half meet
        # the smaller parts of the other.
        upper = tuple(low + -(-high * part // devices) for part in (index, index + 1))
        ranges.append(tuple((blocks[first].start, blocks[last - 1].stop) for first, last in (lower, upper)))
    return tuple(ranges)


@dataclass(frozen=True)
class ColumnLayout:
    """The columns of a basis that each device of a group holds.

    ``parts[i]`` lists the column ranges of device ``i`` in ascending order,
    and its block stores them side by side in that order.  All ranges
    together cover every column once; an empty range holds nothing.  One
    range per device is the contiguous layout, and
    :func:`interleaved_ranges` gives two.

    A device may be given as its ranges or, where it has one, as that
    ``(start, stop)`` pair alone.
    """

    parts: tuple[tuple[tuple[int, int], ...], ...]

    def __post_init__(self) -> None:
        parts = []
        for part in self.parts:
            part = tuple(part)
            if len(part) == 2 and not isinstance(part[0], (tuple, list)):
                part = (part,)
            part = tuple((int(start), int(stop)) for start, stop in part)
            if any(start < 0 or stop < start for start, stop in part):
                raise ValueError("a column range must run forward from a column of the basis")
            if any(later[0] < earlier[1] for earlier, later in zip(part[:-1], part[1:])):
                raise ValueError("the column ranges of a device must ascend")
            parts.append(part)
        end = 0
        for start, stop in sorted(piece for part in parts for piece in part if piece[1] > piece[0]):
            if start != end:
                raise ValueError("the column ranges must cover every column once")
            end = stop
        object.__setattr__(self, "parts", tuple(parts))

    @property
    def widths(self) -> tuple[int, ...]:
        """Columns in the block of each device."""

        return tuple(sum(stop - start for start, stop in part) for part in self.parts)

    @property
    def columns(self) -> int:
        return sum(self.widths)

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        """The one column range of each device; an error where a device holds several."""

        if any(len(part) != 1 for part in self.parts):
            raise ValueError("a device of this layout does not hold one column range")
        return tuple(part[0] for part in self.parts)

    def spans(self, index: int, first: int = 0, last: int | None = None) -> tuple[tuple[int, int, int], ...]:
        """Where the columns ``first:last`` of the block of device ``index`` lie in the basis.

        One ``(column, offset, count)`` for each range of the device that
        they reach: ``count`` columns of the block from ``offset`` on are
        the columns of the basis from ``column`` on.  All of the block by
        default.
        """

        found, offset = [], 0
        for start, stop in self.parts[index]:
            low = max(int(first), offset)
            high = offset + stop - start
            if last is not None:
                high = min(int(last), high)
            if high > low:
                found.append((start + low - offset, low, high - low))
            offset += stop - start
        return tuple(found)

    def offset(self, index: int, column: int) -> int:
        """Where column ``column`` of the basis lies in the block of device ``index``."""

        offset = 0
        for start, stop in self.parts[index]:
            if start <= column < stop:
                return offset + column - start
            offset += stop - start
        raise ValueError("the device does not hold this column")

    def leading(self, count: int) -> "ColumnLayout":
        """The layout of the leading ``count`` columns.

        The ranges of a device ascend, so what it keeps is the leading part
        of its block.
        """

        count = int(count)
        return ColumnLayout(
            tuple(tuple((min(start, count), min(stop, count)) for start, stop in part) for part in self.parts)
        )


def _as_layout(layout) -> ColumnLayout:
    """``layout`` itself, or the layout of one column range or several per device."""

    return layout if isinstance(layout, ColumnLayout) else ColumnLayout(tuple(layout))


def column_copies_requested() -> bool:
    """Whether the copies of an exchange inside one device walk down columns.

    Packing and unpacking copy between a row range of a column block and a
    contiguous piece.  CuPy's elementwise kernel runs its fast index over the
    last axis, which in these column-major arrays goes across the columns,
    so neighbouring threads touch addresses a whole column apart.  By
    default the assignment is therefore made through the transposed views of
    both arrays, whose last axis runs down a column.
    ``PARSEC_CUPY_EXCHANGE_COLUMN_COPIES=0`` assigns the views as they are;
    the values copied are the same.
    """

    value = os.environ.get("PARSEC_CUPY_EXCHANGE_COLUMN_COPIES", "1").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_EXCHANGE_COLUMN_COPIES must be on or off")
    return value in {"1", "on", "true"}


def exchange_chunk_bytes() -> int:
    """Bytes of the one buffer through which a device exchanges its columns.

    Only the packed exchange takes the buffer, which
    ``PARSEC_CUPY_EXCHANGE_STRIDED=0`` selects; the pitched one of the
    default takes none (:func:`strided_exchange_requested`).

    ``PARSEC_CUPY_EXCHANGE_CHUNK_BYTES`` sets it; the default is 1 GiB.  The
    part of a column block that lies in the rows of the other devices is
    packed and shipped a chunk of columns at a time, so a device needs room
    for one chunk next to its tall blocks instead of for all of that part.
    A chunk is never narrower than one column.

    Where the variable is not set, the buffer may be up to an eighth larger
    than this for a block or a slab that is little wider than a chunk
    (:func:`exchange_chunk_limit`).  A value that is set is the size of
    every chunk and of the buffer as before, and ``1073741824`` the chunks
    of the code before that rule.
    """

    raw = os.environ.get("PARSEC_CUPY_EXCHANGE_CHUNK_BYTES", str(_EXCHANGE_CHUNK_BYTES)).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError("PARSEC_CUPY_EXCHANGE_CHUNK_BYTES must be an integer") from error
    if value < 1:
        raise ValueError("PARSEC_CUPY_EXCHANGE_CHUNK_BYTES must be positive")
    return value


def exchange_chunk_limit(elements: int, narrower: bool = False) -> int:
    """Elements of a chunk on the way to the rows of blocks of which ``elements`` leave their device.

    ``elements`` are those of the widest block of a conversion that lie in
    the rows of the other devices, for the device that has the fewest rows
    of its own.  Where ``PARSEC_CUPY_EXCHANGE_CHUNK_BYTES`` is set, a chunk
    has the elements of that size whatever travels, as before.  Where it
    is not, the default of 1 GiB (:func:`exchange_chunk_bytes`) is the
    chunk unless the block is wider than that by an eighth of it or less:
    then the chunk is the block, which travels whole, and the exchange
    buffer of every device has that size (:meth:`SectorDeviceGroup._capacities`).
    The buffer is therefore never more than 1,207,959,552 bytes, 128 MiB
    above the default, and takes exactly what the block needs.  A Ritz
    step sizes it for the slabs that most of its rounds send
    (:func:`followed_slabs`).  With
    ``narrower`` the result is the most that this gives any block of up to
    ``elements``, which is what a fit rule counts for slabs as wide as their
    budget allows (:func:`shared_block_bytes`).

    Why: the slab of a round of the Ritz step with one tall block
    (:func:`block_rounds`) can be just wider than a chunk.  On four
    devices a slab of the budget of 2 GiB (:func:`slab_columns`) takes up
    to 1.5 GiB outside the rows of a device, and a slab of 32 columns of a
    sector of 5,660,200 rows takes 1.012 GiB: it travelled as a chunk of
    31 columns and one of a single column.  Every chunk of four devices is
    a step of its own, a pack and three turns of copies with a wait for
    all devices behind each (:func:`paired_exchange_requested`), and the
    second one cost what the first did in waits for next to no bytes.  On
    the A100 of four nodes, with the size named so that the 32 columns
    were one chunk (1,090,000,000 bytes) against the default in one
    allocation, the way to the rows of a sector of 39,368 electrons took
    16.04 instead of 17.41 s over the 1,014 slabs of 13 passes: 1.35 ms
    per chunk step that was not taken.  The buffer of that sector is 12
    MiB larger (1,086,758,400 bytes).  A fixed chunk of 1,500,000,000
    bytes had given the same seconds and the same total energy to the last
    bit for 408 MiB more on every device, and was not kept.

    Why an eighth: what a larger buffer saves is the fixed cost of one
    step, whatever the second chunk held, and what it costs is the bytes of
    that chunk on every device for the whole run.  In the 1.35 ms of a step
    the turns of four devices move 0.11 GiB per device at the 84 GiB/s
    measured for them: a second chunk below about that size spends more of
    its step waiting than copying, and above it the step is mostly copies,
    which no buffer saves.  An eighth of the default, 0.125 GiB, is that
    size.  Both figures are those of A100 and of four devices; two devices
    are one pair and wait less, and their slabs of at most 2 GiB lie within
    a chunk but for a few bytes.

    The way back to the columns is cut by the default chunk as before
    (:meth:`SectorDeviceGroup._to_columns`), in the first part of the same
    buffer.  There a device fetches from all its peers at once with no
    step in common with the others, so a second chunk costs no wait, and
    the stage seconds of that way were higher with one chunk per slab in
    every pair of runs: 10.65 against 10.57 s for 39,368 electrons with
    the slab named as the chunk, and 5.84 against 5.56 s for 29,576 and
    4.28 against 3.91 s for 23,768 with the chunk of 1,500,000,000 bytes.
    A value that is set cuts both ways, as before.

    The bytes that travel and the order in which a row block receives them
    are the same however they are cut, so the results are the same bit for
    bit.
    """

    limit = exchange_chunk_bytes() // 8
    if "PARSEC_CUPY_EXCHANGE_CHUNK_BYTES" in os.environ:
        return limit
    elements, most = int(elements), limit + limit // _EXCHANGE_CHUNK_MARGIN
    if narrower:
        return max(limit, min(elements, most))
    return elements if limit < elements <= most else limit


def followed_slabs(away: int, widths) -> tuple[int, ...]:
    """The columns of the pieces that the exchange buffers of a Ritz step are to hold whole.

    ``widths`` lists, for every conversion to the rows that a pass of the
    step makes, the columns of its widest piece: the widest slab of each
    round and, in the step that sends them, the blocks.  ``away`` rows of
    a column lie outside the device that has the fewest of its own.
    Returned are the widths that :func:`exchange_chunk_limit` lets travel
    whole, up to an eighth wider than a chunk, if at least half of the
    conversions send one of them, and none otherwise.

    The buffer is held by every device for the whole run, and what it
    saves is a chunk step per conversion that it serves.  The rounds of a
    step are nearly all alike: whole rounds give every device the same
    slab, and what the blocks hold beyond them goes first in a round or
    two of other slabs (:func:`block_rounds`).  A buffer for those few
    would cost its bytes for next to nothing: at the default radius the
    sector of 39,368 electrons on four devices sends 25 rounds of 48
    columns, 1.44 GiB outside a device, and one of 36, 1.08 GiB, for which
    a buffer of 83 MiB more would save two of 104 chunk steps of a pass.
    Such a round goes in the chunks of the default, as before and in every
    pass (:meth:`SectorDeviceGroup._to_rows`).

    The half is a choice and no measured limit.  A round that is followed
    saves its two chunk steps of a pass, 2.7 ms on four A100, whatever its
    share of the rounds; the half only says that most conversions of a
    step use the bytes that every device holds for them.  At worst a step
    of two rounds, one of them within the eighth, takes up to 128 MiB on
    every device for those two chunk steps.
    """

    widths = [int(width) for width in widths]
    chunk = exchange_chunk_bytes() // 8
    whole = [width for width in widths if chunk < away * width == exchange_chunk_limit(away * width)]
    return tuple(sorted(set(whole))) if whole and 2 * len(whole) >= len(widths) else ()


def exchange_chunks(width: int, away: int, limit: int) -> tuple[tuple[int, int], ...]:
    """Column ranges in which a device exchanges a block of ``width`` columns.

    ``away`` rows of every column belong to other devices.  A chunk holds at
    most ``limit`` elements of them, but always at least one column.
    """

    width, away = int(width), int(away)
    if not width or not away:
        return ()
    step = max(1, int(limit) // away)
    return tuple((first, min(width, first + step)) for first in range(0, width, step))


def concurrent_exchange_requested() -> bool:
    """Whether a device receives from all of its peers at the same time.

    By default every source has a stream of its own on the receiving device
    and the copies of a chunk are issued together, so that the links between
    pairs of devices work side by side.  With
    ``PARSEC_CUPY_EXCHANGE_CONCURRENT=0`` a device queues the copies that
    arrive from the other devices on its one stream, so they run one after
    another.  The data moved is the same.  Four devices on the way to their
    rows receive a chunk that all of them send from one peer at a time
    instead, see :func:`paired_exchange_requested`.
    """

    value = os.environ.get("PARSEC_CUPY_EXCHANGE_CONCURRENT", "1").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_EXCHANGE_CONCURRENT must be on or off")
    return value in {"1", "on", "true"}


def paired_exchange_requested() -> bool:
    """Whether four devices take the copies of the way to their rows pair by pair.

    On that way all devices of a sector start to receive a chunk at the same
    moment, each from every other one (:meth:`SectorDeviceGroup._to_rows`):
    with four devices twelve copies at once.  Pieces of 0.49 GiB issued so
    on the four A100 of a node arrived at 59 GiB/s per device, and at 84
    in three turns of two pairs, both directions of a pair at once.  By
    default the copies of a chunk are therefore issued in the three turns
    of :data:`_PAIR_TURNS`.  In a turn every device receives from one
    partner, which receives from it, on the stream it computes on, and all
    devices have finished a turn before the next one begins: two more
    waits for all devices per chunk (:meth:`SectorDeviceGroup.map`).
    ``PARSEC_CUPY_EXCHANGE_PAIRS=0`` issues the twelve together as before.
    The data moved is the same.  No other piece size has been timed, and
    the turns are taken whatever the size.  For the bases of 3,480 to 7,120
    electrons on 16 GPUs, pieces of 0.05 to 0.17 GiB, the stage seconds
    leave open whether the two more waits cost more than the turns save.

    Only the way to the rows of a sector on four devices takes turns, and
    only where :func:`concurrent_exchange_requested` would have issued its
    copies together.  Of that way only the chunks that every device sends
    to every other one, the twelve copies that were timed: once a device
    has sent all its columns, the chunks that the others still have go
    together as before.  Those have not been timed in turns.  With one
    sender a turn would be a single copy where three started at once, and
    a receiver alone took three sources side by side at three times the
    rate of one.  The step with one tall block, the default, gives all
    devices equally many slabs, and in the bases of 3,480 to 39,368
    electrons on 16 GPUs every chunk has four senders, with the equal slabs
    that the turns were timed with and with the whole rounds of
    :func:`block_rounds`, which are more and whose pieces are smaller.  The
    slab of a whole round can be just wider than a chunk
    (:func:`exchange_chunk_bytes`), 32 columns against 31 for 39,368
    electrons, and then travelled as a chunk and a second one of a column,
    each in its three turns.  With those rounds the turns have run on 16
    GPUs for 3,480, 23,768 and 39,368 electrons: the way to the rows of a
    sector of 39,368 electrons took 17.4 s, against 21.6 s for equal slabs
    received at once in the same allocation and 16.5 s for equal slabs in
    turns in another (``README.md``).  Such a slab has been one chunk
    since, where no chunk size is named (:func:`exchange_chunk_limit`).
    The slabs of the step with two blocks end with their column range,
    and there up to a quarter of the bytes of such a basis travel in
    chunks of fewer senders.  Two devices are one pair already.  Sectors
    on three devices or on more than four have not been timed and keep
    their order.  Neither does the way back change.  There every device
    fetches chunk after chunk at its own pace, with no wait for the
    others, and the stage seconds of runs on 16 GPUs give its four devices
    75 to 81 GiB/s each once the cost of a round is taken out, 61 if none
    is.  Turns would bring that way three waits for all devices per chunk
    where it has none, about what they could save.  Pairs that follow each
    other without such a wait have not been timed.
    """

    value = os.environ.get("PARSEC_CUPY_EXCHANGE_PAIRS", "1").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_EXCHANGE_PAIRS must be on or off")
    return value in {"1", "on", "true"}


def strided_exchange_requested() -> bool:
    """Whether the copies between the devices of a shared basis take a row range of a column block as it lies.

    The default since 2026-10-22: every piece goes in one
    ``cudaMemcpy2DAsync`` between the devices, a line per column, of the
    rows of the piece, with the distance between the columns of each array
    as its pitch.  No pack or unpack kernel runs, no chunk is cut and no
    exchange buffer is taken: a piece is all the rows of one device of a
    column range of a block, and four devices take them in the turns of
    :func:`paired_exchange_requested`.  Every byte arrives where it did, so
    the results are those of the former exchange bit for bit.  Every
    conversion reads it, in every step of a shared basis, and the rule that
    shares a basis counts no buffer for it (:func:`shared_block_bytes`).

    ``PARSEC_CUPY_EXCHANGE_STRIDED=0`` restores the former exchange: a
    device packs the rows of its columns that belong to each other device
    into its exchange buffer with a copy kernel, the others pull each piece
    as one contiguous copy, and on the way back a device pulls the rows of
    its columns from all the others into its buffer and unpacks them with
    another kernel (:meth:`SectorDeviceGroup._to_rows`,
    :meth:`SectorDeviceGroup._to_columns`), and the rule counts the buffer.

    Measured on the four A100 of one node (2026-10-21, a probe at the slabs
    of the step, 32 to 128 columns of 2.9 to 5.7 million rows):
    a pitched copy over one link ran at 86.3 to 86.9 GiB/s against 87.0 to
    87.5 for a contiguous one of the same bytes, the three turns of four
    devices to their rows took 0.89 to 0.90 of the time of the packed
    turns with their pack (13.27 against 14.80 ms for 32 columns of
    5,660,200 rows), and the way back from all peers at once 0.92 to 0.93
    of the time of the pulls into the buffer and the unpack (17.90 against
    19.34 ms); every byte was checked.  Complete runs took it as a default
    together with ``PARSEC_CUPY_RITZ_PIPELINE=p2``: see :func:`ritz_pipeline`.
    """

    value = os.environ.get("PARSEC_CUPY_EXCHANGE_STRIDED", "1").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError("PARSEC_CUPY_EXCHANGE_STRIDED must be on or off")
    return value in {"1", "on", "true"}


_RITZ_PIPELINE_MODES = ("off", "p1", "p2")


def ritz_pipeline() -> str:
    """``off``, ``p1`` or ``p2`` from ``PARSEC_CUPY_RITZ_PIPELINE``: what the rounds of the step with one tall block run side by side.

    ``p2`` is the default since 2026-10-22, also where the variable is
    unset or empty.  ``off`` restores the former step exactly
    (:meth:`SectorDeviceGroup._ritz_one_block`): in every round each device
    applies ``H`` to its slab, moves the slab into the workspace, sends it
    and then ``H`` times it to the row layout, and projects, and every one
    of these waits for all devices; the overlap is formed after the rounds.
    Meanwhile either the multiprocessors of a device or its links wait.

    ``p1`` sends the slab on a second stream of each device, its exchange
    stream, while ``H`` is applied on the compute stream to the copy that
    has already left the block, which holds the same values with the same
    strides.  ``p2`` also forms every slab of the overlap as soon as the
    round that holds its first column has arrived, beside the sending of
    ``H`` times the slab of that round: the rows arrive from the end of the
    row block, and a slab is multiplied by the columns from its own first
    one on.  Where the overlap has no slabs (``PARSEC_CUPY_RITZ_SYRK`` on
    or off, or a basis that is one slab) ``p2`` forms it after the rounds as
    ``p1`` does.  The steps with two and three tall blocks do not read it.

    The prepare and pack kernels of a conversion are queued before the
    kernel that runs beside it, so that only the copies between the devices
    run beside a stencil or a product.  A probe of 2026-10-10 measured that
    order on four A100 for a pass of 39,368 electrons on 16 GPUs: with the pack queued
    beside a product the pack got almost no multiprocessors and the exchange
    took 3.8 times as long; with the pack first 87 % of the apply hid behind
    the exchange of the slab (0.35 s per pass).  A probe of 2026-10-21
    replayed a pass of that shape on one node: the 39
    products of the overlap took 2.03 s alone and the exchange of ``H``
    times the slabs 0.57 s; side by side, pack first, 70 % of the exchange
    hid behind the products, 0.40 s per pass, the products 2.5 % slower and
    with the same bits.  On two devices (29,576 electrons on 8 GPUs) 0.28 s
    per pass.  A pitched exchange (:func:`strided_exchange_requested`) runs
    no pack kernel at all and hid 79 % there.

    Both values give the bits of ``off``.  Every write that the other stream
    reads is behind an event of the stream that made it or behind a wait of
    the host for all devices.  The slabs of the overlap are the products of
    :func:`rayleigh_ritz._lower_triangle_product`, with the same operands,
    on the same stream, and the exchange stream calls no cuBLAS.  Nothing is
    allocated under the exchange stream: CuPy's pool keeps a free list per
    stream, and blocks taken under a second one would stay out of the reach
    of the compute stream, which returns what a step outgrows.  The stage
    seconds of the step are then device events: the host no longer waits
    for the apply, the products and the leave, so its clock would put them
    into the exchange (:attr:`SectorDeviceGroup.stage_clock`).

    Complete first calculations on A100 nodes (2026-10-22, the launch
    profile of the measured series, runs in the order ABBA), the former
    ``off`` with the packed exchange against ``p2`` with the pitched one
    (:func:`strided_exchange_requested`): the same total energies and SCF
    steps, the SCF 4.4 % shorter for 23,768 electrons and 3.6 % for 29,576
    on 8 GPUs, 6.4 % for 23,768 and 5.4 % for 39,368 on 16 GPUs (231.1
    against 218.8 s), and the fullest devices 1.0 to 1.2 GiB lower.
    """

    value = os.environ.get("PARSEC_CUPY_RITZ_PIPELINE", "p2").strip().lower() or "p2"
    if value not in _RITZ_PIPELINE_MODES:
        raise ValueError("PARSEC_CUPY_RITZ_PIPELINE must be off, p1 or p2")
    return value


# Pairs of devices (device, peer) whose access has been asked for by a
# pitched copy (:func:`_peer_access`).
_PEER_ACCESS: set = set()
_PEER_LOCK = Lock()
# What the runtime says to a second request for the access of a device to a
# peer: cudaErrorPeerAccessAlreadyEnabled.
_PEER_ACCESS_ALREADY_ENABLED = 704


def _peer_access(cp, device: int, peer: int) -> None:
    """Let ``device`` reach the memory of ``peer`` directly, once per pair and process.

    What CuPy does before it copies between two devices
    (``MemoryPointer.copy_from_device_async``), which a pitched copy does not
    pass through.  Nothing where the two are one device or have no link.
    """

    device, peer = int(device), int(peer)
    if device == peer:
        return
    # The lock is held across the enable, and a pair counts as done only once
    # access is on (or cannot be): no thread copies before it, and an error is
    # tried again by the next copy.
    with _PEER_LOCK:
        if (device, peer) in _PEER_ACCESS:
            return
        runtime = cp.cuda.runtime
        if runtime.deviceCanAccessPeer(device, peer):
            with cp.cuda.Device(device):
                try:
                    runtime.deviceEnablePeerAccess(peer)
                except runtime.CUDARuntimeError as error:
                    if getattr(error, "status", None) != _PEER_ACCESS_ALREADY_ENABLED:
                        raise
        _PEER_ACCESS.add((device, peer))


def _pitched_copy(cp, target, source, stream) -> None:
    """Copy a column-major view into another of its shape with one ``cudaMemcpy2DAsync`` on ``stream``.

    A line is a column, the rows of the view, and the pitch of each view is
    the distance between its columns, so a row range of a column block goes
    as it lies.  The two views may be on two devices.
    """

    rows, columns = map(int, target.shape)
    if tuple(map(int, source.shape)) != (rows, columns) or source.itemsize != target.itemsize:
        raise ValueError("a pitched copy joins two views of one shape and type")
    if not rows or not columns:
        return
    width = rows * int(target.itemsize)
    pitches = []
    for view in (target, source):
        if rows > 1 and int(view.strides[0]) != int(view.itemsize):
            raise ValueError("a pitched copy takes column-major views")
        pitch = int(view.strides[1]) if columns > 1 else width
        if pitch < width:
            raise ValueError("the columns of a view of a pitched copy overlap")
        pitches.append(pitch)
    cp.cuda.runtime.memcpy2DAsync(
        int(target.data.ptr),
        pitches[0],
        int(source.data.ptr),
        pitches[1],
        width,
        columns,
        cp.cuda.runtime.memcpyDefault,
        int(stream.ptr),
    )


def condition_helper_policy() -> str:
    """``auto``, ``any`` or ``off`` from ``PARSEC_CUPY_RITZ_CONDITION_HELPER``.

    The device small solve begins with the condition number of the overlap:
    a symmetric spectrum that is only compared with its limit and takes
    about as long as the factorization and the eigensolve that follow (0.09
    of 0.20 s at 2,978 states on an A100), while the other devices of the
    sector wait.  A helper, another device of the sector, estimates it
    meanwhile (:meth:`SectorDeviceGroup._condition_helper`,
    :func:`rayleigh_ritz.solve_whitened_ritz_on_device`): the audits, their
    order and their errors stay what they were and the coefficients are
    the same bit for bit.

    The helper is the first device after the owner that does not hold the
    Hartree objects of the process.  ``auto``, the default, never asks the
    device that holds them: a sector whose only other device it is
    estimates on its owner before the factorization, as every sector does
    with ``off``, the route before there were helpers.  ``any`` also asks
    that device where a sector has no other, if the rule that shares a
    basis gives it the room (below).  ``any`` was the default for a while
    (below); before it counted the room it asked that device whatever the
    room, which no value does now.  A sector on one device has no helper,
    and neither has a host solve or a run whose
    ``PARSEC_CUPY_RITZ_CONDITION`` names the host SVD.

    The sector that this is about has two devices, the second of which
    holds the Hartree objects: on 8 GPUs the second sector of the root
    rank, since the driver puts those objects on a device that owns no
    sector, the last one (``driver._select_hartree_device``).  A sector on
    three or more devices always has another one, and a device named by
    ``PARSEC_HARTREE_DEVICE`` that owns the sector is no helper of it.

    The helper takes memory that it did not take before
    (:func:`condition_helper_bytes`), which is why the Hartree device,
    taken to be the fullest of its process, was passed over at first.  On A100
    nodes it was not the fullest.  In first runs on 8 GPUs it sampled
    50,567 and 66,491 MiB for 23,768 and 29,576 electrons where the owner
    of the first sector of its rank sampled 50,679 and 67,083: an owner
    holds the work arrays of the small solve, about 15 ``m x m`` arrays
    (1.0 and 1.5 GiB above its other device), and the device with the
    Hartree objects held 0.9 GiB more than the other one that owns no
    sector.  With ``any`` named beside the default in one allocation, in
    runs that also cut the overlap into other slabs, the dense stage of
    that sector took 1.88 instead of 3.06 s and 3.02 instead of 4.88 s,
    what the three other sectors took (1.78 to 1.88 and 2.89 to 3.02 s);
    its helper sampled 304 and 448 MiB more, and the fullest device of the
    run 192 MiB more for 23,768 electrons, where the helper became it
    (50,871 MiB), and none for 29,576.  The four sectors of such a run are
    solved side by side, so the run gains what its slowest sector loses to
    the next one: by the stage seconds of those runs about 0.5 and 0.2 s of
    166.9 and 242.9 s of SCF, and at most the 1.2 and 1.9 s of the stage.

    ``any`` became the default on those stage seconds, and complete
    calculations decided against it: first runs on 8 A100 GPUs (FP64, the
    launch profile of the measured series, two of each value in
    alternation, the same total energies in every run) took 163.40 s of
    SCF on average with ``any`` and 163.51 s with ``auto`` for 23,768
    electrons (0.07 % less), and 236.16 against 235.92 s for 29,576
    electrons (0.10 % more); the fullest device peaked at 47.87 against
    47.67 GiB and at 63.52 GiB with either.  ``any`` would have stayed the
    default had it taken at least 0.4 % less SCF time in either case, so
    ``auto`` is the default again.

    The room: where ``any`` is named, the device that holds the Hartree
    objects is asked only where the blocks that the sharing rule counts on
    a device (:func:`shared_block_bytes`) and the bytes of the estimate together
    stay within the share of that device which the rule allows
    (``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION``).  So the helper never
    takes a device beyond what that rule lets a shared basis take, the rule
    shares the same bases whatever this setting says, and a basis that is
    shared by name beyond its share (``PARSEC_CUPY_DISTRIBUTED_STATE=1``)
    keeps the estimate of such a sector on its owner.  The other devices
    help as they did, without a count.  An error of the helper that is no
    failed estimate, out of memory among them, ends the step as the same
    error of the owner would: nothing falls back to the owner.
    """

    value = os.environ.get("PARSEC_CUPY_RITZ_CONDITION_HELPER", "auto").strip().lower()
    if value not in {"auto", "any", "off"}:
        raise ValueError("PARSEC_CUPY_RITZ_CONDITION_HELPER must be auto, any or off")
    return value


def condition_helper_bytes(states: int) -> int:
    """Bytes that the estimate of the condition number takes on its helper, for a rule to count.

    The helper of a sector of ``states`` columns copies the overlap and has
    cuSOLVER compute its symmetric spectrum
    (:func:`rayleigh_ritz._device_overlap_condition`).  Its copy and the
    copy that cuSOLVER overwrites, two ``m x m`` arrays, fit what its part
    of the Gram arrays has just freed.  Counted here is the rest: the work
    array of the spectrum, the byte per entry of the test that the overlap
    is finite, and the cuSOLVER handle of the thread.

    cuSOLVER sizes the work array itself.  With CUDA 12.9 on a laptop GPU
    it asked for
    172,411 doubles at 100 states, 991,131 at 442, 4,159,987 at 1,000,
    13,838,763 at 1,842, 35,885,131 at 2,978 (274 MiB), 55,381,843 at
    3,704 (423 MiB), 97,799,555 at 4,928, 257,048,963 at 8,000 and
    1,026,064,963 at 16,000: four ``m x m`` arrays and about 130 doubles
    per state.  The count takes ``4 m^2 + 128 m + 262,144`` doubles, which
    is at or above each of those and within 2 MiB of it.  The handle took
    64 MiB outside the pool at the first estimate of a thread.  Together
    348 MiB at 2,978 states and 501 MiB at 3,704, where a helper on an A100
    sampled 304 and 448 MiB more (:func:`condition_helper_policy`).

    The work array stays in the free list of the stream of the group for
    the next step, since the density step leaves the pools of a shared
    basis as they are (:func:`shared_pool_release_requested`; with
    ``PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE=1`` it is taken again in
    every SCF step): the helper holds these bytes from its first estimate
    on.
    """

    states = int(states)
    work = 4 * states * states + _SPECTRUM_WORK_PER_STATE * states + _SPECTRUM_WORK_DOUBLES
    return 8 * work + states * states + _CUSOLVER_HANDLE_BYTES


def tall_blocks_per_device() -> int:
    """Tall blocks a device of a shared basis holds in the Ritz step: 1, 2 or 3.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_BLOCKS`` selects them; 1 is the default.
    With three, ``H`` times the columns of a device is a tall block of its
    own next to the columns and the row block of the basis.  With two it
    exists a slab of columns at a time only (see
    :meth:`SectorDeviceGroup.ritz`), and a slab workspace
    (:func:`slab_workspace`) takes the place of the third block.  The
    projection is then summed slab by slab, so the results of the two differ
    by round-off.  Two blocks ran 23,768 electrons on 16 GPUs with a peak of
    55.3 GiB instead of 68.3 in 140.7 against 138.9 s, and hold on 8 GPUs a
    sector basis of 52 GiB that three blocks leave on its owner.

    With one, the row block has no memory of its own either: the columns of
    a device leave their block a slab at a time and the rows arrive in the
    memory that the slabs before have left
    (:meth:`SectorDeviceGroup._ritz_one_block`).  The same sums are again
    cut into other pieces, so the results differ by round-off.  First runs
    on A100 nodes, one block against two: 23,768 electrons on 16 GPUs peaked
    at 33.3 GiB per device in 135.5 s, against 55.3 GiB and 137.1 s with
    slabs of the full budget and 57.9 GiB and 133.9 s with equal slabs;
    19,392 electrons on 8 GPUs at 37.8 instead of 65.1 GiB in 140.9 against
    140.2 s, and on 16 at 23.8 GiB in 88.5 s (38.3 GiB and 86.4 s with two
    blocks in another allocation); 23,768 electrons ran on 8 GPUs, at 54.9
    GiB in 223.9 s, where two blocks do not fit.  That is why one block is
    the default.  Those runs used an earlier form of the step.  In its
    present form, named 1 beside the other defaults of that time, it ran
    23,768 electrons on 16 GPUs at 33.2 GiB in 114.1 and 114.4 s (two
    blocks: 57.9 GiB and 113.1 s with equal slabs, 55.2 GiB and 116.6 s with
    full ones) and 10,456 on 8 at 16.5 GiB in 45.9 s (26.4 GiB and 46.4 s),
    and also 3,480 and 14,680 electrons on 16 GPUs and 19,392 and 23,768 on
    8; no pass took a row block from the pool.  The default itself, the
    variable unset, has run since: 3,480 to 29,576 electrons on 8 GPUs and
    3,480 to 39,368 on 16 in one series of first runs, with one tall block
    in each of its 68 shared sectors and no row block from the pool
    (``README.md``).
    """

    value = os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE_BLOCKS", "1").strip()
    if value not in {"1", "2", "3"}:
        raise ValueError("PARSEC_CUPY_DISTRIBUTED_STATE_BLOCKS must be 1, 2 or 3")
    return int(value)


def equal_slabs_requested() -> bool:
    """Whether a column range is cut into slabs of ``H X`` of equal width.

    The default, and a choice of the two-block Ritz step
    (``PARSEC_CUPY_DISTRIBUTED_STATE_BLOCKS=2``) only: the step with one
    tall block, the default, cuts equal slabs of its own budget
    (:func:`slab_columns`) whatever this says.
    ``PARSEC_CUPY_DISTRIBUTED_STATE_SLABS=full`` selects the
    former cut of the two-block Ritz step: slabs of the full width of the
    budget (:func:`slab_columns`, at most 4 GiB) and what is left of the
    range as a narrower last one.  A sector of 23,768 electrons on 16 GPUs
    holds column ranges of about 372 columns and a slab of 4 GiB has 141:
    its ranges were cut into 141, 141 and 90, and with slabs of 189, which
    cut them into two, the same run took 133.1 instead of 135.8 s for 2.7
    GiB more.  Cut into equal slabs, a range has no short last one
    (:func:`projection_slabs`), a slab may take up to 6 GiB where the device
    has the room (:func:`wider_slabs_fit`), which cuts those ranges into
    two of 184 to 189 columns, and the slab workspace has the size of the
    slabs that were cut instead of that of the budget.  The projection is
    summed over other slabs, and the rows are rotated in tiles of another
    height, since a tile is as tall as a slab of the workspace lets it be:
    the results of the two cuts differ by round-off.  The step with one
    tall block cuts equal slabs either way (:func:`block_rounds`); its
    workspace and its rotation tile follow the slabs that were cut too.
    """

    value = os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE_SLABS", "equal").strip().lower()
    if value not in {"equal", "full"}:
        raise ValueError("PARSEC_CUPY_DISTRIBUTED_STATE_SLABS must be equal or full")
    return value == "equal"


def shared_pool_release_requested() -> bool:
    """Whether the density step empties the memory pools of the devices of a shared basis.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE=1`` has it empty them
    after every density, as before
    (:meth:`CuPySymmetryDensityBuilder._release_large_unused_pool`).  ``0``,
    the default, leaves them: they hold nothing that the next step does not
    take again.

    The blocks of a shared basis stay where the trial basis was created: a
    filter writes into them, the Ritz step lays the rows into them and
    returns the rotated columns in them, and a trim keeps their leading
    columns.  What a step takes beside them, the slab workspace, the
    exchange buffer and the Gram arrays, it takes on the thread of each
    device under the stream of its group, the first two in capacities that
    only grow so that the pool block of one pass serves the next
    (:meth:`SectorDeviceGroup._capacities`,
    :meth:`SectorDeviceGroup._workspace_capacity`), and gives back to the
    free list of that stream when it ends.  The filter between two Ritz
    steps takes nothing from the pool: it works in the blocks, and the
    buffers of its graphs are allocations of their own
    (:mod:`filter_graph`).  The next step therefore asks the same free
    lists for the same blocks, and a release in between returned them to
    the driver only to have them taken from it again.  The largest step of
    a shared basis is its first solve, which precedes every release: what
    it leaves in the pools was there at the peak.

    One block serves no later request: the workspace of the passes before
    where a pass needs a larger one, as a trim can bring about by moving
    the cut of the slabs.  The group returns the free blocks of its stream
    on every device before it takes the larger workspace
    (:meth:`SectorDeviceGroup._slab_workspace`), which is what the release
    after the density did for that pass.  An exchange buffer that a pass
    takes larger than the passes before is treated alike
    (:meth:`SectorDeviceGroup._exchange_buffer`).

    First runs on A100 nodes with the release switched off for the whole
    process against the default, where all sectors are shared (the limit
    ``PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES`` above every basis): the
    density stage took 0.58 instead of 1.70 s for 14,680 electrons on 16
    GPUs and 0.89 instead of 1.98 for 23,768, and on 8 GPUs 1.77 instead
    of 3.05 s for 29,576, 1.04 instead of 2.14 for 14,680 and 0.32 instead
    of 0.60 for 5,264 electrons; the later solves, which found their
    workspace in the pool, took 0.3 to 0.8 s less; the fullest device held
    2 to 48 MiB more (15.4, 28.8, 69.2, 28.0 and 6.4 GiB) and the total
    energies were the same to the last bit.  The runs on 8 GPUs cut slabs
    of 4 GiB, as the code did then: 29,576 electrons peak at 65.5 GiB and
    14,680 at 24.8 since (:func:`pair_slab_bytes`).  Emptying the pools on
    the threads of the devices (``PARSEC_CUPY_DENSITY_RELEASE``) had taken
    0.04 to 0.35 s off that stage.

    The default itself, by sector, ran there since against ``1`` in one
    allocation, with those slabs: the density stage took 0.88 instead of
    1.56 s for 14,680 electrons on 8 GPUs, 1.85 instead of 2.64 for 23,768
    and 1.68 instead of 2.70 for 29,576, and on 16 GPUs 0.80 instead of
    1.23, 1.01 instead of 1.67 and 0.99 instead of 1.89 s; the fullest
    device held 2 to 48 MiB more (67,083 MiB for 29,576 electrons on 8
    GPUs) and the total energies were the same to the last bit.

    A process that returns nothing keeps host memory as well.  It no
    longer collects after a density, so its cyclic garbage waits for the
    collector of the interpreter, and the pinned pool keeps the blocks
    through which host arrays go to a device.  In the runs above the root
    rank had a high-water mark 0.3 to 1.1 GiB higher (4.72 instead of 4.10
    GiB for 14,680 electrons on 16 GPUs, 6.96 instead of 5.99 for 29,576
    on 8) and the other ranks held 0.1 to 0.4 GiB more at the end.  On a
    workstation it was the pinned pool that held it, 17 free blocks of 50
    MiB together after a run of 864 electrons, and a collection returned
    nothing (``MULTI_GPU.md``).

    A sector on one device keeps the release.  It takes its arrays in the
    sizes of the step, with no capacity that is kept for the next
    (:func:`rayleigh_ritz._streaming_workspace`), and what its first solve
    leaves is not all taken again: with the release off 14,680 electrons
    on 4 GPUs peaked at 45.3 instead of 42.1 GiB, and 10,456 at 23.0
    either way.
    """

    name = "PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE"
    value = os.environ.get(name, "0").strip().lower()
    if value not in {"0", "1", "on", "off", "true", "false"}:
        raise ValueError(f"{name} must be on or off")
    return value in {"1", "on", "true"}


def pair_slab_bytes() -> int:
    """The most bytes of a slab of the one-block Ritz step of a sector on two devices.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES`` sets it; the default
    is 1 GiB, and ``2147483648`` the 2 GiB that it was before (see
    :func:`slab_columns`).  It limits the slab that the
    streaming budget sizes where that is not set, an eighth of the basis
    but at least 1 GiB, and nothing else: a budget that is set is the slab
    as before, and one device, three and more, and the steps with two and
    three tall blocks never read it.

    ``4294967296`` selects the former slabs, at most 4 GiB, for a basis of
    any size and in every step of a run, bit for bit: the limit is then
    that of the streaming budget itself.  It is the way back of a sector
    on two devices, beside ``PARSEC_CUPY_RITZ_GRAM_MULTIPLE=1`` since the
    rounds are cut at whole multiples of 64 columns (:func:`block_rounds`)
    and ``PARSEC_CUPY_RITZ_GRAM_SLABS=8`` since the overlap is cut into
    slabs of 128 (:func:`overlap_slab_width`).
    ``PARSEC_CUPY_STREAMING_RITZ_BYTES=4294967296``, that of four devices,
    is not: a basis below 32 GiB took an eighth of itself per slab and
    takes 4 GiB with it, also one that a trim has taken below 32 GiB after
    its first solve.
    """

    return _positive_integer("PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES", _PAIR_SLAB_BYTES)


def round_bytes() -> int:
    """The bytes of a round of the one-block Ritz step of a sector on four or more devices.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_ROUND_BYTES`` sets them; the default is
    4 GiB, a slab of 1 GiB per device with four (see :func:`slab_columns`).
    Like :func:`pair_slab_bytes` they limit the slab that the streaming
    budget sizes where that is not set, and nothing else.
    ``8589934592`` selects the slabs of 2 GiB that this step took before,
    bit for bit.
    """

    return _positive_integer("PARSEC_CUPY_DISTRIBUTED_STATE_ROUND_BYTES", _ROUND_BYTES)


def min_slab_columns() -> int:
    """The fewest columns of a slab of the one-block Ritz step where its limit leaves fewer.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_MIN_SLAB_COLUMNS`` sets them; the
    default is 32, and ``1`` leaves the slabs as the limits cut them.  The
    floor widens a slab of a sector on two or on four and more devices up
    to the width that the former limits gave (2 GiB per slab) and never
    beyond, so it costs no memory that those runs did not hold.  Every
    round of that step waits for all devices of the sector, so a narrow
    slab costs a fixed time per round: on A100 nodes slabs of 18 instead
    of 48 columns made the rounds of 29,576 electrons on 16 GPUs 2.7 times
    as many and the SCF 2.2 % longer, and slabs of 20 instead of 32
    columns those of 39,368 electrons 0.4 % longer.
    """

    return _positive_integer("PARSEC_CUPY_DISTRIBUTED_STATE_MIN_SLAB_COLUMNS", _MIN_SLAB_COLUMNS)


def _slab_floor_budget(floor: int) -> int:
    """The slab budget that keeps the equal slabs of a block ``floor`` columns wide or wider.

    :func:`block_rounds` cuts a block into as many slabs as the budget
    needs and makes them equal, so a budget of exactly ``floor`` columns
    gives slabs a little narrower than it wherever the block is no whole
    multiple of it, and whole rounds then fall to the next multiple below:
    blocks of 924 columns with a budget of 32 gave slabs of 16 and twice
    the rounds.  A budget an eighth wider, ``w = 9 f / 8``, cuts a block of
    ``b`` columns into ``ceil(b / w)`` slabs of at least ``w b / (b + w)``
    columns, which is ``f`` or more for every block of ``9 f`` columns and
    more (288 for the default).  The budget does not depend on the block,
    so a slab never widens when a trim takes columns from a sector after
    its first solve, which the fit rule counted once for that solve.
    """

    floor = int(floor)
    return floor + floor // 8


def _positive_integer(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def overlap_slab_width(columns: int) -> int | None:
    """Columns per slab of the overlap ``X.T X`` of a row block of a shared basis.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_OVERLAP_COLUMNS`` sets them; 128 is the
    default.  They are cut down to a whole multiple like every slab
    (:func:`rayleigh_ritz.gram_multiple`, which leaves 128), and a basis of
    no more columns is one slab, the full product.  ``None`` where
    ``PARSEC_CUPY_RITZ_GRAM_SLABS`` names a count of slabs: the overlap is
    then cut by that count, as it was and as a sector on one device cuts
    its own (:func:`rayleigh_ritz._gram_slab_width`).  ``8`` there is the
    former cut of every step, bit for bit.

    A slab is multiplied by the columns from its own first one onwards, so
    slabs of ``w`` of ``m`` columns form about ``(1 + w / m) / 2`` of the
    full product: what lies above the diagonal inside a slab is formed for
    nothing, and the narrower the slabs the less of it.  A count of slabs
    lets them widen with the basis.  Eight slabs of 4,928 states are 576
    columns wide and form 0.557 of the full product, slabs of 128 form
    0.513; of 2,978 states 0.553 and 0.521.  The right-hand side of such a
    product costs in steps of 64 columns, which is why a slab is a whole
    multiple, and of the multiples one ran slower.  In first runs on A100
    nodes the overlap of the row blocks, by the products of its slabs and
    the seconds it took, ran at 12.8 to 16.0 Tflop/s per device in slabs of
    64 columns (5,264 and 7,120 electrons on 8 and 16 GPUs), at 17.0 to
    17.6 in slabs of 128, 192 and 256 (10,456, 14,680 and 19,392) and at
    15.8 to 16.9 in slabs of 320, 448 and 576 (23,768, 29,576 and 39,368).
    So 128 columns: the narrowest width that ran at the rate of the best.

    Measured there with the count named so that the slabs are 128 columns
    wide, beside the eight slabs in one allocation: the overlap of a
    sector took 26.79 instead of 31.46 s for 39,368 electrons on 16 GPUs
    (27.81 s in slabs of 256), 11.04 instead of 12.18 s for 29,576 and
    6.57 instead of 7.14 s for 23,768; on 8 GPUs 22.53 instead of 25.83 s
    for 29,576 and 13.59 instead of 14.97 s for 23,768, at 16.7 to 17.3
    Tflop/s.  The total energies moved by 2e-8 to 1.6e-7 Ry: the lower
    triangle is summed from other pieces.  The rule makes these cuts, and
    the same slabs as before from 1,017 to 1,528 columns, where an eighth
    is cut to 128 as well (10,456 electrons).  Not measured: a sector of
    1,529 to 2,552 columns, whose slabs of 192 and 256 become 128 for 3 to
    5% fewer operations (14,680 and 19,392 electrons), and one below 1,017
    columns, whose slabs of 64 and fewer become 128 and form 7 to 13% more
    (3,480 to 7,120 electrons, where the overlap of a sector takes 0.04
    to 0.47 s of a run).

    The rule is that of a row block: every step of a shared basis forms
    its overlap from the complete row block of a device.  Which bases are
    shared is decided per sector and not by the number of GPUs: a process
    that drives more devices than it solves sectors gives each sector a
    group of them (:func:`shared_basis_devices`), on 8 and 16 GPUs with the
    four sectors of the measured series and on 2 and 4 as well where a
    system has fewer sectors than devices.  A sector on one device keeps
    the count.  Its overlap is the same product over all its
    rows, but its records time it together with the projection, so no run
    says what another width of the overlap gives there, and on a
    workstation GPU more slabs did not always gain
    (:func:`rayleigh_ritz.gram_multiple`).  The projection of the step
    with three tall blocks keeps the count too.
    """

    name = "PARSEC_CUPY_DISTRIBUTED_STATE_OVERLAP_COLUMNS"
    raw = os.environ.get(name, str(_OVERLAP_SLAB_COLUMNS)).strip()
    try:
        width = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if width < 1:
        raise ValueError(f"{name} must be positive")
    columns = int(columns)
    if "PARSEC_CUPY_RITZ_GRAM_SLABS" in os.environ:
        # Read here for its form, as the product reads it.
        _gram_slab_width(columns)
        return None
    return columns if width >= columns else _whole_multiple(width)


def slab_columns(rows: int, columns: int, devices: int, wide: bool = False, blocks: int = 2) -> int:
    """The most columns of one slab of ``H X`` in a Ritz step that forms it in slabs.

    A slab of all rows takes the bytes of the streaming budget
    (:func:`rayleigh_ritz._streaming_bytes` of the whole basis:
    ``PARSEC_CUPY_STREAMING_RITZ_BYTES``, or an eighth of the basis but at
    least 1 and at most 4 GiB; at most 6 GiB if ``wide``, which
    :func:`wider_slabs_fit` decides).  That was the slab of the one-array
    route too, which has taken 2 GiB at most since, by a limit that no
    step here reads (:func:`rayleigh_ritz.one_array_buffer_limit`).  A slab
    is never wider than half of an even share of the columns: a device
    holds two slabs at a time (see :func:`slab_workspace`), which then take
    no more than the tall block they replace.  The width does not depend
    on how the columns are split between the devices.

    In the step with one tall block (``blocks`` of 1) on four or more
    devices, a slab that no set budget sizes takes at most an even share
    of :func:`round_bytes` as well: 1 GiB with four devices, where it was
    an even share of 8 GiB, 2 GiB with four, until the runs at the end of
    this text.  A round of that step
    projects the slabs of all devices in one product, so the width of a
    round and not that of a slab is the width of the product, and the
    workspace is two slabs.  First runs on A100 nodes, four devices per
    sector, with the budget set to 2 GiB against the 4 GiB it was: 23,768
    electrons on 16 GPUs peaked at 30.1 instead of 33.2 GiB per device
    and their eigensolver took 94.2 s instead of the 93.1 to 93.2 s of six
    runs with 4 GiB (rounds of about 271 instead of 496 columns); 29,576
    electrons peaked at 37.9 instead of 41.3 GiB and their eigensolver
    took 137.9 instead of 140.2 s (247 instead of 463).  The smaller slabs
    thus return 3.2 and 3.4 GiB per device, cost the first run about 1%
    of its time and gain the second about 1.5%: which way the time of
    another basis moves is not known.  The cut also changes for 14,680,
    19,392 and 39,368 electrons on 16 GPUs (rounds of at most 371, 349 and
    184 columns instead of 614, 609 and 354); the bases of 10,456
    electrons and fewer are cut as before.  The default itself, the budget
    unset, has run on 16 GPUs since, 3,480 to 39,368 electrons in one
    series of first runs (``README.md``), and 19,392 electrons beside
    slabs of 4 GiB in one allocation: 65.8 against 66.0 s of SCF.  The
    rounds named here are those of a multiple of 1: the default cuts them
    further, at whole multiples of 64 columns (:func:`block_rounds`), into
    rounds of 320, 320 and 128 columns for these three.

    On two devices a slab that no set budget sizes takes at most 1 GiB as
    well (:func:`pair_slab_bytes`): rounds of 2 GiB; it took 2 GiB, rounds
    of 4 GiB, until the runs at the end of this text.  They were left at 4
    GiB at first, because rounds of about 135 columns had not run and the
    products of the two-block step of 23,768 electrons on 16 GPUs took
    17.5 s where they were 90 to 141 columns wide and 14.5 s at 184 to
    189.  First runs on A100 nodes, two
    devices per sector, with the budget set to 2 GiB against the 4 GiB it
    was: 23,768 electrons on 8 GPUs peaked at 49.7 instead of 53.5 GiB per
    device and took 181.8 instead of 179.7 s (rounds of 136 instead of 271
    columns, the Gram stage 35.5 to 36.0 instead of 33.2 to 33.4 s per
    sector); 29,576 electrons peaked at 65.5 instead of 69.2 GiB and took
    256.2 instead of 258.7 s (128 instead of 248 columns, 52.1 to 52.7
    instead of 55.1 to 55.3 s).  The smaller slabs thus return 3.8 and 3.7
    GiB per device, cost the first run 1.2% of its time and gain the
    second 1.0%: the sign differs here too.  With 3 GiB the two peaked at
    51.5 and 67.2 GiB and took 181.4 and 258.3 s.  The cut also changes
    for 14,680 and 19,392 electrons on 8 GPUs (rounds of at most 205 and
    174 columns instead of 369 and 348).  The default itself, the budget
    unset, has run on 8 GPUs since, for these two and the two above: the
    fullest device peaked at 25,373, 33,643, 50,859 and 67,031 MiB, 3.2
    to 3.8 GiB below the former slabs (``README.md``).
    The limit is the same for a basis of any size.  Up to 16 GiB a slab is
    the eighth of the basis that it was, at least 1 GiB; from there to 32
    GiB it took that eighth and now takes 2 GiB, in five to nine rounds
    instead of four or five, where no cluster has run.  The sectors of
    10,456 electrons on 8 GPUs (18.8 GiB) keep their five rounds of 132
    columns, and those of smaller clusters their cut.  A limit that began
    at 32 GiB, where a slab took the full 4 GiB, was tried first and
    dropped: a basis just below held a workspace of nearly 8 GiB and one
    just above 4, so that the few columns which a trim takes from a sector
    after its first solve could double the workspace that the fit rule
    had counted for it (:func:`shared_basis_fits` is asked once, for the
    first solve).  With one limit a slab never narrows as columns are
    added, and what the rule counts for the first solve is the most that
    any later step of the sector holds.

    Three devices keep 4 GiB at every size: no run has had them.

    Since then a slab takes 1 GiB on two and on four devices, no narrower
    than 32 columns where the limits of 2 GiB would allow that width
    (:func:`min_slab_columns`; :func:`_slab_floor_budget` makes the floor
    survive the equal cut of :func:`block_rounds`).  On first runs on A100
    nodes, the defaults against
    ``PARSEC_CUPY_DISTRIBUTED_STATE_ROUND_BYTES=8589934592`` and
    ``PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES=2147483648`` in one
    allocation (old, new, new, old), the fullest device peaked 1.0 to 2.5
    GiB lower for 10,456 to 29,576 electrons on 8 and 16 GPUs (2.7 to 12.5
    %).  The SCF took between 1.3 % less and 1.1 % more, of the size of
    the spread of repeated runs, except 29,576 electrons on 16 GPUs: 1.4 %
    more in both pairs for 0.97 GiB less (slabs of 32 columns in 29 rounds
    instead of 48 in 20).  The rounds of 39,368 electrons on 16 GPUs are
    those of before (slabs of 32 columns either way), and so are their
    peak and bits.  The total energies moved by 1e-9 to 8e-8 Ry: the
    lower triangles are summed from other slabs.  Without the floor the
    slabs of 29,576 electrons on 16 GPUs were 16 columns wide in 58 rounds,
    and that SCF took 2.3 % longer.  The two former values together give
    the slabs of before, bit for bit.

    ``PARSEC_CUPY_STREAMING_RITZ_BYTES=4294967296`` gives a sector on four
    or more devices the slabs it had, whatever the size of its basis.  It
    is the way back for those runs only, and what it gives back is this
    width: the rounds are cut from it at whole multiples of 64 columns
    (:func:`block_rounds`) unless ``PARSEC_CUPY_RITZ_GRAM_MULTIPLE=1`` is
    named beside it.  A sector on two devices has its former slabs with
    ``PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES=4294967296``
    (:func:`pair_slab_bytes`), and one on three devices or on one without
    either.  The budget is not theirs: a basis below 32 GiB took an eighth
    of itself per slab, on two or three devices and in the one-array route
    of a sector on one, and takes 4 GiB with it.  For a sector on two
    devices it gives back the slabs of the steps in which the basis holds
    32 GiB or more, as in the runs above, and no others.
    """

    rows, columns, devices = int(rows), int(columns), int(devices)
    basis = 8 * rows * columns
    if int(blocks) == 1 and (devices >= 4 or devices == 2):
        budget = former = _streaming_bytes(basis)
        if devices >= 4:
            budget = min(budget, _streaming_bytes(basis, round_bytes() // devices))
            former = min(former, _streaming_bytes(basis, _FORMER_ROUND_BYTES // devices))
        else:
            budget = min(budget, _streaming_bytes(basis, pair_slab_bytes()))
            former = min(former, _streaming_bytes(basis, _FORMER_PAIR_SLAB_BYTES))
        floor = _slab_floor_budget(min_slab_columns())
        width = max(budget // (8 * rows), min(floor, former // (8 * rows)))
    elif int(blocks) == 1:
        width = _streaming_bytes(basis) // (8 * rows)
    else:
        budget = _streaming_bytes(basis, _WIDER_SLAB_BYTES) if wide else _streaming_bytes(basis)
        width = budget // (8 * rows)
    return max(1, min(width, columns // (2 * devices)))


def slab_workspace(rows: int, columns: int, devices: int, blocks: int = 2, wide: bool = False) -> int:
    """Elements of the slab workspace of a device for slabs as wide as the budget allows.

    It holds ``H`` times a slab of the device's own columns in all rows and,
    next to it, the rows of the device of the slabs of all devices.  In the
    step with one tall block (``blocks`` of 1) that second part also holds
    the slab itself in all rows while it leaves its block, so it is never
    smaller than the first: a difference for fewer columns than devices
    only.  ``wide`` and ``blocks`` are those of :func:`slab_columns`, which
    gives the slabs of the step with one tall block a budget of their own.
    Slabs that are cut equal can be narrower than the budget allows, and
    their workspace smaller than this
    (:meth:`SectorDeviceGroup._cut_capacity`).
    """

    rows, columns, devices = int(rows), int(columns), int(devices)
    width = slab_columns(rows, columns, devices, wide, blocks)
    # No row block is taller (see SectorDeviceGroup.row_edges).
    tallest = -(-rows // devices)
    arriving = tallest * min(columns, devices * width)
    if int(blocks) == 1:
        arriving = max(arriving, rows * width)
    return rows * width + arriving


def block_rounds(widths, width: int, multiple: int = 1) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Columns of its block that each device re-lays per round of the one-block Ritz step.

    Per round, one ``(first, last)`` range of columns of its own block for
    each device, whose block has ``widths[index]`` columns.  The widest
    block is cut into slabs of at most ``width`` columns and every other
    block into as many, each into slabs as equal as they can be: all
    devices take part in every round, none is left with a short last slab,
    and the columns that a round brings together are as many as they can
    be.  A device gives its last columns first, so that its block empties
    from the end (see :meth:`SectorDeviceGroup._ritz_one_block`), and in
    every round at least the share of its columns that the rounds so far
    are of all rounds.

    That is the cut of a ``multiple`` of 1.  The projection of a round is
    one product as wide as the columns that the round brings together, and
    such a product costs as if that width were rounded up to a multiple of
    64 (:func:`rayleigh_ritz.gram_multiple`, which the step names as
    ``multiple``).  With a multiple above 1 the rounds are therefore whole
    ones as far as the blocks go: every device gives the same slab in each
    of them, the widest that makes the round a multiple, 32 or 64 columns
    each of two devices and 16, 32, 48 or 64 each of four, and as many
    such rounds as the narrowest block has slabs.  What the blocks hold
    beyond those rounds goes first, cut as above: the product of a round
    is as long as the columns that have arrived by then, so the rounds
    that are no multiple are the cheapest ones.  No slab is wider than
    the widest of the equal ones, so the workspace of the slabs that are
    cut does not grow by it, but for less than a row of a round where the
    blocks are unequal.  The sector of 29,576 electrons on two devices,
    blocks of 1,854 and 1,850 columns in slabs of at most 64, gives 62 and
    58 columns and then 28 rounds of 128 where it gave 29 rounds of 126 to
    128, and that of 23,768 electrons 22 and 12 and then 23 rounds of 128
    for 22 rounds of 134 to 136.  Equal slabs of all devices also keep a
    block as full as it was: the rows that arrive take the place of the
    columns that left (:meth:`SectorDeviceGroup._row_block_ends`).  Where
    no such slab exists, with a block or an equal slab narrower than one,
    the cut is that of a multiple of 1.

    The slab of a whole round can be little more than half of the widest
    equal one, and the rounds nearly twice as many: blocks of 1,857
    columns in slabs of at most 64 gave 30 rounds of 122 to 124 columns,
    which cost as 128, and give 1 and 1 and then 58 rounds of 64, for 3 to
    5% of the projection as the rounded widths have it and half the
    workspace.  A round more is not free: in the runs that halved the
    slabs (:func:`slab_columns`) it took 1.2 and 1.3 ms per pass on two
    devices and 6.1 to 8.3 ms on four, in the stages around the product.
    In first runs on A100 nodes against a multiple of 1 the 39 rounds of
    39,368 electrons on four devices took 5.0 s per sector more in those
    stages than its 27 and 3.2 s less in the products, the 20 rounds of
    29,576 electrons 0.5 s more for 0.8 s less, and on two devices the 24
    rounds of 23,768 electrons took 6.4 s less in the products for nothing
    more around them.
    No sector cut at half slabs has run, and no product narrower than 124
    columns was timed alone.  The group counts the seconds of the overlap
    apart (``SectorDeviceGroup.overlap_seconds``), so that a run against
    a multiple of 1 shows what the rounds gave and what they cost.
    """

    widths = tuple(int(held) for held in widths)
    multiple = int(multiple)

    def equal(held, kept, most):
        """Rounds of equal slabs of at most ``most`` of the last ``held[index]`` columns, behind the first ``kept``."""

        count = max(1, -(-max(held) // most))
        return [
            tuple((kept + size - -(-size * (step + 1) // count), kept + size - -(-size * step // count)) for size in held)
            for step in range(count)
        ]

    rounds = equal(widths, 0, max(1, int(width)))
    # The widest of the equal slabs, which the first round takes of the widest block.
    most = max(last - first for first, last in rounds[0])
    # The slabs of all devices together are a multiple where each is one of this.
    unit = multiple // gcd(multiple, len(widths))
    slab = min(most, min(widths)) // unit * unit
    if multiple <= 1 or not slab:
        return tuple(rounds)
    whole = min(widths) // slab
    rounds = equal([held - whole * slab for held in widths], whole * slab, most) if max(widths) > whole * slab else []
    rounds.extend(tuple((slab * step, slab * (step + 1)) for _held in widths) for step in reversed(range(whole)))
    return tuple(rounds)


def projection_slabs(
    layout, width: int, equal: bool | None = None, multiple: int = 1
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Column ranges of the slabs of ``H X``: per round, one range per device.

    ``layout`` gives the column ranges of the devices.  Every range is cut
    into slabs of at most ``width`` columns: as few as that takes and as
    equal as they can be, or, unless ``equal``, slabs of ``width`` columns
    and a narrower last one.  :func:`equal_slabs_requested` says which
    where the caller does not.  In every round each device takes the next
    slab of the range it has got to, one range after the other in the
    order of its block, and an empty range once none is left.  A slab ends
    with the range it lies in, so its columns are neighbours in the basis.

    Every slab is the right-hand side of a product of its own in the
    two-block step.  With a ``multiple`` above 1
    (:func:`rayleigh_ritz.gram_multiple`, which that step names) a slab of
    that many columns and more is cut down to a whole multiple, the slab
    of ``width`` columns or the widest of the equal ones, and a range ends
    with a narrower one either way: ranges of 372 columns that were cut
    into two slabs of 186 are cut into 128, 128 and 116.
    """

    layout = _as_layout(layout)
    width, multiple = max(1, int(width)), int(multiple)
    if equal is None:
        equal = equal_slabs_requested()

    def cut(start, stop):
        slab = width
        if equal:
            count = -(-(stop - start) // width)
            slab = -(-(stop - start) // count)
            if multiple <= 1 or slab < multiple:
                edges = [start + (stop - start) * index // count for index in range(count + 1)]
                return list(zip(edges[:-1], edges[1:]))
        slab = _whole_multiple(slab, multiple)
        return [(first, min(stop, first + slab)) for first in range(start, stop, slab)]

    slabs = [[slab for start, stop in part if stop > start for slab in cut(start, stop)] for part in layout.parts]
    ends = [part[-1][1] if part else 0 for part in layout.parts]
    return tuple(
        tuple(taken[step] if step < len(taken) else (end, end) for taken, end in zip(slabs, ends))
        for step in range(max(map(len, slabs)))
    )


def resident_bytes_of(operator: Any) -> dict[int, int]:
    """Bytes that other objects of the process keep on a device, by device, as the operator was told.

    The device exchange-correlation evaluator of the accelerated driver
    (``V_xc/device_xc.py``, ``planned_device_bytes``: its maps, the
    multiplicities, the core density and the fields of one evaluation) on
    the device that holds the Hartree objects, or on the current one.  The
    driver tells the sector eigensolver
    (:attr:`symmetry.CuPySymmetrySCFEigensolver.resident_device_bytes`),
    which tells every sector operator.  Empty where nothing was told: CA,
    whose evaluator runs on the host, and every functional on the host
    (``PARSEC_CUPY_XC=off``).
    """

    resident = getattr(operator, "resident_device_bytes", None)
    if not resident:
        return {}
    return {int(device): int(count) for device, count in dict(resident).items()}


def shared_basis_fits(rows: int, columns: int, devices: int, reserved: int = 0) -> bool:
    """Whether the blocks of a shared ``rows x columns`` basis fit one device.

    The rule counts what :func:`tall_blocks_per_device` says a device holds.
    With one tall block, the default, the row block lies in the column block
    (:meth:`SectorDeviceGroup._ritz_one_block`), which is given about one
    column more for it: one tall block is counted next to the slab workspace
    (:func:`slab_workspace`) and one exchange chunk (see
    :func:`exchange_chunk_bytes`), half of the basis with two devices and a
    quarter with four.  With two, the filtered columns and one row block
    are counted next to the workspace and the chunk: as much as the whole
    basis with two devices, half of it with four.  With three, a tall block
    for ``H`` times the columns is counted in place of the workspace: 1.5
    and 0.75 times the basis.
    A sector basis of 84.0 GiB counts 26.0 GiB on four devices and
    47.0 on two with one tall block, where two count 51.0 and 93.0, and four
    devices of 79.25 GiB share a basis of up to 249 GiB instead of 117
    (the counts with a chunk of 1 GiB; see below for the 0.125 GiB that a
    buffer may take beyond it where no size is named).
    Balanced ranges (see :func:`keeps_column_ranges`) add headroom and one
    more block, the new columns.  The workspace counted is that of slabs as
    wide as the budget allows (:func:`slab_columns`): 4 GiB at most, and 2
    GiB in the step with one tall block on four devices and on two.  While
    its slabs took 4 GiB that step counted 30.0 and 51.0 GiB for that
    basis and shared up to 233 GiB on four devices and 117 on two, which
    now share up to 125.  The rule is asked for the columns of a first
    solve; the passes that follow hold as many or fewer, and no budget
    cuts fewer columns into wider slabs.  The two-block step cuts wider
    ones only where the blocks fit with those too
    (:func:`wider_slabs_fit`).

    The chunk counted is the exchange buffer as the steps size it
    (:func:`exchange_chunk_limit`).  A chunk size that is named is that
    buffer.  Where none is, the buffer is 1 GiB or what a block or slab
    that is up to an eighth wider needs: the rule counts the most that
    this gives the slabs of the budget, up to 128 MiB more than before
    wherever such a slab takes more than 1 GiB outside the rows of a
    device (four devices: from a slab of 4/3 GiB, so for every basis of
    10.7 GiB and more, and all 128 MiB from a slab of 1.5 GiB, a basis of
    12 GiB; two devices: none but for a few bytes with their slabs of at
    most 2 GiB, and up to the 128 MiB where slabs of 4 GiB are named for
    them), and what the block itself needs where a step sends it whole.
    The sector of 39,368 electrons on four devices counts 61,296,642,752
    bytes, 0.7203 of a device of 85,093,777,408, where it counted
    61,162,425,024.  ``PARSEC_CUPY_EXCHANGE_CHUNK_BYTES=1073741824`` gives
    the former count.

    The pitched exchange, the default since 2026-10-22
    (:func:`strided_exchange_requested`), takes no buffer, and the rule
    counts none for it: up to 1.125 GiB less on every device.  That changes
    no decision of the measured series on A100 80 GB nodes, 3,480 to
    39,368 electrons on 8 and 16 GPUs, by the code of then: the count closest
    to the share below went from 0.760 to 0.748 of a device (29,576
    electrons on two devices), and 39,368 electrons on two, 1.363 and 1.350
    of a device, share no basis either way.  The rule of the state storage,
    which counts a shared basis by these bytes, decides alike, and the
    counts in its records are that much lower.
    ``PARSEC_CUPY_EXCHANGE_STRIDED=0`` counts the buffer again with the
    exchange that takes it.

    They fit if they take no more of the current device's memory than
    ``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION``, 0.85 by default.  The
    rest is for the operators, the filter buffers, the Gram matrices and the
    small solve: a basis with 50.9 GiB of blocks peaked at 55.3 GiB of the
    79.25 GiB of its devices.  ``reserved`` is what another object keeps on
    the fullest device of the group beside the blocks
    (:func:`resident_bytes_of`: the device XC evaluator of a GGA functional,
    749.5 MiB at 39,368 electrons, which takes the count of a sector on four
    devices from 0.6944 to 0.7037 of a device), counted with them; 0 where
    nothing is kept, the count of every calculation before 2026-10-30.

    The rule keeps no room for the fallback after a failed stability audit
    (:meth:`SectorDeviceGroup.orthonormal_ritz`), which gathers the whole
    basis on the owner next to the owner's columns: ``1 + 1/devices`` times
    the basis.  A basis can therefore be shared although that fallback could
    not run.  With two tall blocks that holds on two devices as well, where
    three always left the room: a sector basis of 52.2 GiB on two devices of
    79.25 GiB fits, and its fallback would need 78.3 GiB on the owner.  One
    tall block shares bases that no device could gather at all.
    """

    return _blocks_fit(rows, columns, devices, False, reserved)


def _auto_fraction() -> float:
    """The share of a device's memory that the blocks of a shared basis may take.

    ``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION``, 0.85 by default (see
    :func:`shared_basis_fits`).
    """

    message = "PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION must be in (0, 1]"
    try:
        fraction = float(os.environ.get("PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION", "0.85"))
    except ValueError as error:
        raise ValueError(message) from error
    if not 0.0 < fraction <= 1.0:
        raise ValueError(message)
    return fraction


def shared_block_bytes(rows: int, columns: int, devices: int, wide: bool = False) -> int:
    """Bytes that :func:`shared_basis_fits` counts on every device of a shared basis.

    The tall blocks, the exchange chunk and the slab workspace of a
    ``rows x columns`` basis on ``devices`` devices, as that rule describes
    them; ``wide`` is that of :func:`slab_workspace`.  The rule that decides
    where the states of the symmetry sectors are kept counts a shared basis
    by them (:meth:`symmetry.CuPySymmetrySCFEigensolver._state_fit_bytes`).
    """

    rows, devices = int(rows), int(devices)
    even = -(-rows * int(columns) // devices)
    fixed = keeps_column_ranges()
    tall = even if fixed else even + even // 4
    blocks = tall_blocks_per_device()
    # One chunk, or all of a block outside the device's own rows if that is
    # less.  The chunk is that of the block where the step sends it whole
    # (two and three tall blocks), and the most that any slab of the budget
    # is given where the step sends slabs (one and two): see
    # :func:`exchange_chunk_limit`.
    away, whole = rows - rows // devices, tall - tall // devices
    limit = exchange_chunk_bytes() // 8
    if blocks != 1:
        limit = exchange_chunk_limit(whole)
    if blocks != 3:
        slab = slab_columns(rows, columns, devices, wide, blocks)
        limit = max(limit, exchange_chunk_limit(away * slab, narrower=True))
    # None where the pieces go as they lie, which takes no buffer.
    chunk = 0 if strided_exchange_requested() else min(whole, max(limit, away))
    needed = 8 * ((blocks if fixed else blocks + 1) * tall + chunk)
    if blocks != 3:
        needed += 8 * slab_workspace(rows, columns, devices, blocks, wide)
    if blocks == 1:
        # The room in which a row block may end behind its column block.
        needed += 8 * devices * -(-rows // devices)
    return needed


def _blocks_fit(rows: int, columns: int, devices: int, wide: bool, reserved: int = 0) -> bool:
    """:func:`shared_basis_fits` for the slab workspace of :func:`slab_workspace` with this ``wide``."""

    cp, _ = require_cupy()
    fraction = _auto_fraction()
    needed = shared_block_bytes(rows, columns, devices, wide) + int(reserved)
    _free, total = cp.cuda.runtime.memGetInfo()
    return needed <= fraction * total


def wider_slabs_fit(rows: int, columns: int, devices: int, reserved: int = 0) -> bool:
    """Whether the two-block Ritz step of this basis may cut slabs of up to 6 GiB.

    It may if the slabs are cut equal (:func:`equal_slabs_requested`), if
    the budget is not set (``PARSEC_CUPY_STREAMING_RITZ_BYTES`` is the
    width to cut by where it is) and an eighth of the basis is more than 4
    GiB, and if the blocks fit the current device with a workspace of two
    such slabs as :func:`shared_basis_fits` counts them.  A basis that fits
    with slabs of 4 GiB only keeps those, so the rule shares the same bases
    as before.  The slabs that are then cut are as equal as they can be and
    mostly narrower: 184 to 189 columns, 5.3 GiB, for the ranges of 368 to
    378 columns of 23,768 electrons on 16 GPUs, where 6 GiB are 212.

    Every two-block step asks this, also of a basis that
    ``PARSEC_CUPY_DISTRIBUTED_STATE=1`` shares without asking whether it
    fits.  ``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION`` then decides
    nothing about the sharing but still the width of the slabs, and
    :meth:`SectorDeviceGroup._capacities` reads it where the trial basis is
    sized, so that a mistyped value stops the run there and not in the first
    Ritz step.  The rule counts against the memory of the device and knows
    no limit of the memory pool (``CUPY_GPU_MEMORY_LIMIT``): a run under
    such a limit names the former cut or sets the budget.

    The step with one tall block has no wider slabs.  A round of it brings
    the slabs of all devices together and projects them on all columns that
    have arrived, the fewer rounds the more of them, and it is chosen for
    its memory: its slabs take 4 GiB at most, and less with two devices
    and with four or more (:func:`slab_columns`).

    ``reserved`` is that of :func:`shared_basis_fits`.
    """

    if tall_blocks_per_device() != 2 or not equal_slabs_requested():
        return False
    # Nothing to decide, and no device to ask, where the wider budget cuts no wider.
    if slab_columns(rows, columns, devices, True) <= slab_columns(rows, columns, devices):
        return False
    return _blocks_fit(rows, columns, devices, True, reserved)


class DistributedBasis:
    """An ``N x m`` basis kept as one block of columns per device.

    ``blocks[i]`` lives on ``group.devices[i]`` and holds in Fortran order,
    side by side, the column ranges that ``layout`` gives the device (see
    :class:`ColumnLayout`); a block may be empty.  Without a ``layout`` the
    blocks are consecutive ranges of columns in the order of the devices.
    Only leading-column selections ``basis[:, :count]`` are supported, and
    they are views of the same device memory: the leading columns of every
    block.
    """

    ndim = 2

    def __init__(self, group: "SectorDeviceGroup", blocks, layout=None) -> None:
        blocks = tuple(blocks)
        if len(blocks) != len(group.devices):
            raise ValueError("one column block per device is required")
        rows = {int(block.shape[0]) for block in blocks}
        if len(rows) != 1 or any(block.ndim != 2 for block in blocks):
            raise ValueError("column blocks must share one row count")
        for device, block in zip(group.devices, blocks, strict=True):
            if int(block.device.id) != device or not block.flags.f_contiguous:
                raise ValueError("column blocks must be Fortran-ordered on their own device")
        widths = tuple(int(block.shape[1]) for block in blocks)
        if layout is None:
            offsets = [0]
            for width in widths:
                offsets.append(offsets[-1] + width)
            layout = ColumnLayout(tuple(zip(offsets[:-1], offsets[1:])))
        else:
            layout = _as_layout(layout)
            if layout.widths != widths:
                raise ValueError("column blocks do not have the widths of their layout")
        self.group = group
        self.blocks = blocks
        self.layout = layout
        self.shape = (rows.pop(), sum(widths))

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        """The column range of each device, where each holds one (see :attr:`layout`)."""

        return self.layout.ranges

    @property
    def nbytes(self) -> int:
        return sum(int(block.nbytes) for block in self.blocks)

    def __getitem__(self, key) -> "DistributedBasis":
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or key[0] != slice(None)
            or not isinstance(key[1], slice)
            or key[1].start not in (None, 0)
            or key[1].step not in (None, 1)
        ):
            raise IndexError("a distributed basis supports only basis[:, :count]")
        layout = self.layout.leading(len(range(self.shape[1])[key[1]]))
        return DistributedBasis(
            self.group,
            (block[:, :width] for block, width in zip(self.blocks, layout.widths, strict=False)),
            layout,
        )

    def column_array(self, columns, device: int | None = None):
        """The columns ``columns`` of the basis as one Fortran-ordered ``N x k`` array, in the order given.

        On the host where ``device`` is ``None``, else on that device.  Each
        device copies the columns it holds (:attr:`layout`); nothing else is
        allocated beside the result and those pieces.  For an export of the
        orbitals of a sector whose devices share its basis (one process with
        several GPUs, ``Eigensolvers/symmetry.CuPySymmetryOrbitals``).
        """

        cp, _ = require_cupy()
        wanted = np.asarray(columns, dtype=np.int64).ravel()
        holder = np.full(wanted.size, -1, dtype=np.int64)
        offsets = np.zeros(wanted.size, dtype=np.int64)
        for index, part in enumerate(self.layout.parts):
            base = 0
            for start, stop in part:
                inside = (wanted >= start) & (wanted < stop)
                holder[inside] = index
                offsets[inside] = base + wanted[inside] - start
                base += stop - start
        if np.any(holder < 0):
            raise IndexError("a requested column is not a column of this basis")
        # The blocks were last written on the streams of the device threads of the group.
        for owner in self.group.devices:
            cp.cuda.Device(int(owner)).synchronize()
        rows = int(self.shape[0])
        if device is None:
            out = np.empty((rows, wanted.size), dtype=np.float64, order="F")
        else:
            with cp.cuda.Device(int(device)):
                out = cp.empty((rows, wanted.size), dtype=cp.float64, order="F")
        for index, (owner, block) in enumerate(zip(self.group.devices, self.blocks, strict=True)):
            positions = np.flatnonzero(holder == index)
            if not positions.size:
                continue
            with cp.cuda.Device(int(owner)):
                piece = cp.asfortranarray(block[:, cp.asarray(offsets[positions])])
                cp.cuda.get_current_stream().synchronize()
                if device is None:
                    out[:, positions] = cp.asnumpy(piece)
                    continue
            with cp.cuda.Device(int(device)):
                if int(owner) != int(device):
                    moved = cp.empty(piece.shape, dtype=cp.float64, order="F")
                    moved.data.copy_from_device(piece.data, piece.nbytes)
                    piece = moved
                out[:, cp.asarray(positions)] = piece
                cp.cuda.get_current_stream().synchronize()
        return out

    def take(self) -> list:
        """Hand the blocks to the caller and forget them."""

        blocks, self.blocks = list(self.blocks), ()
        return blocks

    def density(self, builder, occupations: np.ndarray, volume_element: float) -> np.ndarray:
        """Sum ``builder`` over the devices for the leading ``len(occupations)`` columns."""

        weights = np.asarray(occupations, dtype=np.float64)
        if weights.ndim != 1 or weights.size > self.shape[1]:
            raise ValueError("occupations do not select leading columns of this basis")
        selected = self[:, : weights.size]

        def partial(index, device):
            block = selected.blocks[index]
            if not block.shape[1]:
                return None
            # The weights of the columns of the block, in the order in which it holds them.
            held = [weights[column : column + count] for column, _offset, count in selected.layout.spans(index)]
            return builder(block, held[0] if len(held) == 1 else np.concatenate(held), volume_element)

        total = None
        # Fixed device order keeps the host sum deterministic.
        for part in self.group.map(partial):
            if part is not None:
                total = part if total is None else total + part
        if total is None:
            raise ValueError("no occupied column was selected")
        return total

    def _held_coefficients(self, coefficients, columns, rows):
        """Per device, the rows of ``coefficients[:, columns]`` of the columns it holds: ``n x k`` arrays of the devices.

        ``rows`` is the row of ``coefficients`` of every slot (None: the
        slot itself).  The ``m x k`` selection is made on the owner, on the
        stream of its device thread, and copied to the others.
        """

        cp, _ = require_cupy()
        group = self.group
        with cp.cuda.Device(group.owner), group._stream(group.owner):
            chosen = coefficients[:, cp.asarray(columns)]
            if rows is not None:
                chosen = chosen[cp.asarray(np.asarray(rows, dtype=np.int64))]
            chosen = cp.asfortranarray(chosen)
            group._stream(group.owner).synchronize()

        def held(index, device):
            spans = self.layout.spans(index)
            if not spans:
                return None
            local = group._from_owner(cp, chosen, device)
            where = np.concatenate([np.arange(column, column + width) for column, _offset, width in spans])
            return cp.asfortranarray(local[cp.asarray(where)])

        return group.map(held)

    def ritz_columns(self, coefficients, columns, rows=None):
        """``Y = basis @ coefficients[:, columns]``: a Fortran-ordered ``N x k`` array on the owner.

        ``coefficients`` are an ``m x m`` array of the owner whose rows
        follow the columns of the basis, or those of ``rows`` (the
        eigenvectors that a hand-over keeps, :class:`handover.RitzHandover`).
        Every device multiplies the rows of the columns it holds into a
        partial product of all rows, and the owner sums the partials in
        device order.  Every array is taken on the stream of a device thread,
        whose pool holds the workspace of the Ritz step between passes, so a
        caller that asks for a few columns at a time takes no memory beside
        it.  Timed as the ``correction`` stage of the group
        (PARSEC_CUPY_RITZ_HANDOVER).
        """

        cp, _ = require_cupy()
        group = self.group
        columns = np.asarray(columns, dtype=np.int64)
        count, total_rows = int(columns.size), int(self.shape[0])
        started = perf_counter()
        try:
            local = self._held_coefficients(coefficients, columns, rows)

            def part(index, device):
                block = self.blocks[index]
                if local[index] is None or not block.shape[1] or not count:
                    return cp.zeros((count, total_rows), dtype=cp.float64)
                # (k x n)(n x N): C-ordered k x N, whose transpose is Y in F order.
                return cp.ascontiguousarray(cp.matmul(local[index].T, block.T))

            parts = group.map(part)
            with cp.cuda.Device(group.owner), group._stream(group.owner):
                total = group._sum_on_owner(parts)
        finally:
            group.seconds["correction"] += perf_counter() - started
        return total.T

    def correction_density(self, builder, coefficients, columns, weights, volume_element, rows=None):
        """The density of the Ritz vectors ``columns`` with ``weights``, a piece of rows at a time, on the host.

        As :meth:`ritz_columns`, but every device multiplies only a piece of
        its rows, at most :data:`handover.CORRECTION_BYTES` of Ritz vectors,
        into a buffer it keeps for the call; the owner sums the pieces and
        hands them to ``builder``.  The arrays are those of the streams of
        the device threads, which hold the workspace of the Ritz step
        between passes: the correction takes no memory beside the pass.
        """

        from .handover import CORRECTION_BYTES, rows_times

        cp, _ = require_cupy()
        group = self.group
        columns = np.asarray(columns, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        count, total_rows = int(columns.size), int(self.shape[0])
        density = np.zeros(total_rows, dtype=np.float64)
        if not count:
            return density
        started = perf_counter()
        try:
            local = self._held_coefficients(coefficients, columns, rows)
            tile = max(1, min(total_rows, CORRECTION_BYTES // (8 * count)))
            buffers = group.map(lambda index, device: cp.empty(tile * count, dtype=cp.float64))
            for start in range(0, total_rows, tile):
                stop = min(total_rows, start + tile)

                def part(index, device):
                    # The rows of the piece of every Ritz vector, Fortran-ordered: its transpose is C-ordered.
                    out = cp.ndarray((stop - start, count), dtype=cp.float64, memptr=buffers[index].data, order="F")
                    block = self.blocks[index]
                    if local[index] is None or not block.shape[1]:
                        out[...] = 0.0
                    else:
                        rows_times(cp, block, start, stop, local[index], out)
                    return out.T

                parts = group.map(part)
                with cp.cuda.Device(group.owner), group._stream(group.owner):
                    total = group._sum_on_owner(parts)
                    density[start:stop] = builder(total.T, weights, volume_element)
                del parts, total
        finally:
            group.seconds["correction"] += perf_counter() - started
        return density


class SectorDeviceGroup:
    """Devices, replicated operators and filter graphs serving one sector."""

    # ``handover`` is the triangular product of a Ritz hand-over with its
    # factor and the gather of its coefficients, ``correction`` the Ritz
    # vectors that its density and forces form (PARSEC_CUPY_RITZ_HANDOVER).
    STAGES = ("filter", "apply", "to_rows", "gram", "dense", "rotate", "to_columns", "repartition",
              "handover", "correction")

    def __init__(self, operator: Any, devices: tuple[int, ...]) -> None:
        worker = getattr(operator, "_distributed_filter", None)
        if worker is None or tuple(worker.devices) != tuple(devices):
            worker = DistributedFilter(operator, tuple(devices))
            operator._distributed_filter = worker
        self._worker = worker
        self._owner_ref = ref(operator)
        self.devices = tuple(int(device) for device in worker.devices)
        self.owner = int(worker.owner)
        if self.devices[0] != self.owner:
            raise ValueError("the sector owner must be the first device of its group")
        self.seconds = dict.fromkeys(self.STAGES, 0.0)
        self.passes = 0
        # Tall blocks per device of the latest Ritz step, for reports: the
        # setting is read at every step, and unset it has meant 2 and 1.
        self.tall_blocks = None
        # How that step cut the slabs of ``H X``, ``equal`` or ``full``, and
        # the columns of its widest slab, for reports: the step with one
        # tall block does not read the switch of the cut, and says
        # ``multiple`` where it cut whole rounds (:func:`block_rounds`).
        # None for a step with three tall blocks, which cuts no slab.
        # Also the most columns of the right-hand side of a product of its
        # projection: of a round with one tall block, of a slab with two.
        self.slab_cut = self.slab_columns = self.projection_columns = None
        # Row blocks that a step with one tall block could not lay into
        # the allocation of their columns, for reports.
        self.separate_row_blocks = 0
        # The layout of the basis that was filtered last, for reports.
        self.layout = None
        # The device that estimated the condition number of the overlap in
        # the latest device small solve, the owner or its helper, and the
        # seconds that helpers have spent on it beside the solve of the
        # owner, for reports.
        self.condition_device = None
        self.condition_seconds = 0.0
        # The order in which the devices issued the copies of the latest way
        # to their rows, for reports: ``pairs`` (the chunks that all four
        # send in turns, see :func:`paired_exchange_requested`),
        # ``together`` or ``queued``.
        self.to_rows_copies = None
        # The seconds of ``gram`` that the overlap took, for reports: what
        # is left of that stage is the projection, whose products are as
        # wide as the rounds of a step with one tall block and as the slabs
        # of a step with two.  The widths of the two matrices are cut apart
        # (:func:`overlap_slab_width`, :func:`block_rounds`,
        # :func:`projection_slabs`) and one setting moves both
        # (:func:`rayleigh_ritz.gram_multiple`): this says which of them a
        # change of the stage comes from.  A step with three tall blocks
        # forms both matrices in one call and counts nothing here.
        self.overlap_seconds = 0.0
        # The columns of the widest slab of the overlap of the latest Ritz
        # step, for reports: those of :func:`overlap_slab_width`, or of the
        # count of slabs where one is named.  None before the first step and
        # where the overlap has no slabs (``PARSEC_CUPY_RITZ_SYRK`` on or off).
        self.overlap_columns = None
        # What ran beside what in the rounds of the latest Ritz step, for
        # reports: ``off``, ``p1`` or ``p2`` (:func:`ritz_pipeline`); ``off``
        # for a step with two or three tall blocks, which do not read the
        # switch, and None before the first step.
        self.pipeline = None
        # The host seconds of the rounds of the steps with one tall block,
        # from the first round to the end of the overlap, summed over the
        # passes, for reports.  They are the seconds to compare between the
        # values of the switch: under ``p1`` and ``p2`` the stage seconds
        # are device time, which a stage may spend beside another.
        self.rounds_seconds = 0.0
        # How the latest Ritz step timed its stages, for reports: ``host``,
        # the waits of the host for all devices as before, or ``events``,
        # device events around every stage of a round under ``p1`` and
        # ``p2`` (summed over the rounds per device, the most of a device
        # taken).
        self.stage_clock = None
        # How the copies between the devices of the latest conversion went,
        # for reports: ``packed`` (pack kernels, buffers, contiguous copies)
        # or ``strided`` (one pitched copy per piece,
        # :func:`strided_exchange_requested`); None before the first.
        self.exchange_copies = None
        # The exchange stream of every device (:meth:`_exchange_streams`).
        self._exchange = {}
        self._tall = self._chunk = self._work = 0
        # The devices that still hold, in the free list of their stream, a
        # slab workspace that a later pass has outgrown.
        self._outgrown = set()
        # The elements of the largest exchange buffer that each device has
        # taken so far (:meth:`_exchange_buffer`).
        self._buffers = {}
        self._inbound = {}
        # Of the hand-over (PARSEC_CUPY_RITZ_HANDOVER), for reports: the Ritz
        # steps by what they handed over (with the reason where one asked
        # for a hand-over rotated), the row positions where the halves met
        # in the latest one, the columns of its widest output slab, and the
        # product that ran (:func:`rayleigh_ritz._triangular_in_place`).
        self.handover_counts = {}
        self.handover_band = None
        self.handover_slab_columns = None
        self.handover_product = None

    def count_handover(self, label: str) -> None:
        """Count one Ritz step under ``label``, what it handed over (see ``handover_counts``)."""

        self.handover_counts[label] = self.handover_counts.get(label, 0) + 1

    # ----- plumbing -----------------------------------------------------

    def _operator(self, device: int):
        if device == self.owner:
            operator = self._owner_ref()
            if operator is None:
                raise ReferenceError("sector operator has been released")
            return operator
        return self._worker.replicas[device]

    def map(self, function, streams=None, synchronize: bool = True):
        """Run ``function(index, device)`` on each device's thread and stream.

        Every stream is synchronized before this returns, so results may be
        read from any other device or stream afterwards.  The first failure
        is raised only after all devices have finished.

        ``streams`` maps a device to the stream to run under in place of its
        compute stream (the exchange streams of :meth:`_exchange_streams`).
        Without ``synchronize`` the work is only queued: whatever reads it
        later must wait for it on the device (an event) or on the host.
        """

        cp, _ = require_cupy()
        table = self._worker.streams if streams is None else streams

        def call(index, device):
            stream = table[device]
            with cp.cuda.Device(device), stream:
                value = function(index, device)
                if synchronize:
                    stream.synchronize()
                return value

        futures = [
            _pool(device).submit(call, index, device)
            for index, device in enumerate(self.devices)
        ]
        wait(futures)
        return [future.result() for future in futures]

    def _timed(self, stage: str, function):
        started = perf_counter()
        try:
            return self.map(function)
        finally:
            self.seconds[stage] += perf_counter() - started

    def _stream(self, device: int):
        return self._worker.streams[device]

    @property
    def stencil_storage(self) -> str:
        """Layout of the stencil that the devices filter with, for reports; ``mixed`` if they differ."""

        modes = {
            self._operator(device).compact_finite_difference.storage_mode for device in self.devices
        }
        return modes.pop() if len(modes) == 1 else "mixed"

    @property
    def replica_seconds(self) -> float:
        """Wall time in which the operators of the other devices were built, for reports."""

        return float(self._worker.replica_seconds)

    @property
    def exchange_buffer_bytes(self) -> int:
        """Bytes of the largest exchange buffer that a device of the group has taken, for reports.

        1,073,741,824 for a basis whose slabs travel in chunks of the
        default, more where the buffer follows a slab
        (:func:`exchange_chunk_limit`), less where a whole block is less,
        and 0 before the first Ritz step.
        """

        return 8 * max(self._buffers.values(), default=0)

    def _sum_on_owner(self, parts: list):
        """Sum one array per device into the owner's, in device order.

        The arrays of the other devices arrive by direct device copy and are
        added one after the other, which is the order of the host sum.
        ``parts[0]`` receives the result.
        """

        cp, _ = require_cupy()
        with cp.cuda.Device(self.owner):
            stream = cp.cuda.get_current_stream()
            total = parts[0]
            received = cp.empty(total.shape, dtype=cp.float64)
            for part in parts[1:]:
                if part.shape != total.shape or not part.flags.c_contiguous:
                    raise ValueError("the arrays to sum must be C-ordered and of one shape")
                received.data.copy_from_device_async(part.data, part.nbytes, stream)
                total += received
            # The sources may be released only after every copy has completed.
            stream.synchronize()
        return total

    def _from_owner(self, cp, array, device: int):
        """A Fortran-ordered array of the owner as an array of ``device``.

        Runs on the thread and stream of ``device``; the other devices copy
        device to device, the owner uses the array itself.
        """

        if device == self.owner:
            return array
        if not array.flags.f_contiguous:
            raise ValueError("only a Fortran-ordered array is copied from the owner")
        copy = cp.empty(array.shape, dtype=cp.float64, order="F")
        copy.data.copy_from_device_async(array.data, array.nbytes, self._stream(device))
        return copy

    def _inbound_streams(self, device: int) -> list:
        """Streams of ``device`` for copies arriving from each device of the group.

        Indexed like ``self.devices``, with ``None`` for the device itself.
        Created on first use, on the thread of ``device`` while it is current.
        A group that names one device several times, as the tests on one GPU
        do, gives each of those names a stream too: the device receives from
        its other names as from peers (its own name never sends to itself).
        A group of distinct devices is not changed by that.
        """

        streams = self._inbound.get(device)
        if streams is None:
            cp, _ = require_cupy()
            named = self.devices.count(device) > 1
            streams = self._inbound[device] = [
                None if other == device and not named else cp.cuda.Stream(non_blocking=True)
                for other in self.devices
            ]
        return streams

    def _exchange_streams(self) -> dict:
        """The exchange stream of every device, by device: a second stream beside its compute stream.

        Created on first use and kept for the life of the group.  Keyed by
        device like the compute streams, so a device named twice has one.
        The pipelined rounds of :meth:`_ritz_one_block` send their slabs on
        it (:func:`ritz_pipeline`); nothing is ever allocated under it.
        """

        cp, _ = require_cupy()
        for device in self.devices:
            if device not in self._exchange:
                with cp.cuda.Device(device):
                    self._exchange[device] = cp.cuda.Stream(non_blocking=True)
        return self._exchange

    def _quiesce(self) -> None:
        """Wait for the compute, exchange and inbound streams of every device.

        For a step that fails while work of several streams of a device may
        still run: nothing of it may outlive the arrays it uses.  An error
        of a wait is left to the error that is raised already.
        """

        cp, _ = require_cupy()
        for device in dict.fromkeys(self.devices):
            streams = [self._worker.streams.get(device), self._exchange.get(device)]
            streams.extend(self._inbound.get(device) or ())
            for stream in streams:
                if stream is None:
                    continue
                try:
                    with cp.cuda.Device(device):
                        stream.synchronize()
                except Exception:  # noqa: BLE001 - the error of the step is the one to raise
                    pass

    def column_ranges(self, blocks: tuple[FilterBlock, ...]) -> tuple[tuple[int, int], ...]:
        """Contiguous column range per device, balanced by filter work."""

        partitions = block_partitions(blocks, len(self.devices))
        ranges = [(blocks[first].start, blocks[last - 1].stop) for first, last in partitions]
        end = blocks[-1].stop
        ranges.extend([(end, end)] * (len(self.devices) - len(ranges)))
        return tuple(ranges)

    def column_layout(self, blocks: tuple[FilterBlock, ...]) -> ColumnLayout:
        """The layout in which a basis with these filter blocks is created.

        Two ranges per device where :func:`interleaved_layout_requested`
        says so and :func:`interleaved_ranges` has blocks of both halves for
        every device, else the contiguous ranges of :meth:`column_ranges`.
        """

        ranges = interleaved_ranges(blocks, len(self.devices)) if interleaved_layout_requested() else None
        return ColumnLayout(self.column_ranges(blocks) if ranges is None else ranges)

    def row_edges(self, rows: int) -> list[int]:
        count = len(self.devices)
        return [rows * index // count for index in range(count + 1)]

    def _capacities(self, layout, edges, sent=None) -> tuple[int, int]:
        """Element counts shared by all tall blocks and by all exchange buffers.

        A column block (all rows of some columns) and a row block (some rows
        of all columns) of the same basis differ in size.  A pool block
        released by one layout can serve the next only if it is large enough,
        so every tall block gets one capacity: the largest seen so far.  With
        balanced ranges the column split also changes between the first solve
        and later passes, so the capacity starts with 25% headroom over an
        even split (the largest later share for the usual degree ratio).

        An exchange buffer holds one chunk of the columns of its device for
        the rows of the other devices: :func:`exchange_chunk_bytes` or one
        column, whichever is more, and never more than those rows of a whole
        tall block.  Where no chunk size is named it also holds whole what
        travels on the way to the rows and is up to an eighth wider than
        that chunk (:func:`exchange_chunk_limit`).  ``sent`` names the
        columns of the pieces that it is to hold whole where they are
        within that eighth: by default the blocks of ``layout``
        themselves, as in a conversion that takes its own buffers; for a
        Ritz step that sends slabs those that most of its rounds send
        (:func:`followed_slabs`); none where the blocks are only sized, and
        none in a conversion through the buffers of such a step, which
        would else size the buffers of the next pass for a piece that the
        step does not follow.  The capacities only ever grow.

        The step with one tall block lays the row block of a device into
        the block of its columns, where it may end a little behind them
        (:meth:`_row_block_ends`): a tall block is then given the room for
        that, a row of all devices per row of the tallest row block, about
        one column.
        """

        count = len(self.devices)
        # The trial basis is sized here before anything is filtered, so the
        # switches of the exchange and of the Ritz step are read too: a
        # mistyped one stops the run now and not inside the first exchange.
        concurrent_exchange_requested()
        paired_exchange_requested()
        column_copies_requested()
        strided_exchange_requested()
        ritz_pipeline()
        condition_helper_policy()
        gram_multiple()
        overlap_slab_width(1)
        shared_pool_release_requested()
        blocks = tall_blocks_per_device()
        if blocks != 3:
            # The slab budget and the cut of those steps, for their form only.
            _streaming_bytes(0)
            if blocks == 1:
                pair_slab_bytes()
                round_bytes()
                min_slab_columns()
            if equal_slabs_requested() and blocks == 2:
                # Such a step asks wider_slabs_fit, which reads the share of
                # a device that the blocks may take: also for a basis that
                # is shared by name and was never held against the fit rule.
                _auto_fraction()
        layout = _as_layout(layout)
        widest = max(layout.widths)
        heights = [high - low for low, high in zip(edges[:-1], edges[1:])]
        rows, columns = edges[-1], layout.columns
        even = -(-rows * columns // count)
        tall = max(rows * widest, max(heights) * columns, even if keeps_column_ranges() else even + even // 4)
        away = rows - min(heights)
        # What a conversion of pieces of these widths cuts its chunks by
        # (:meth:`_to_rows`), and never less than the chunk of the way back.
        limit = exchange_chunk_bytes() // 8
        for width in (widest,) if sent is None else sent:
            limit = max(limit, exchange_chunk_limit(away * int(width)))
        chunk = min(max(away * widest, tall - tall // count), max(limit, away))
        if blocks == 1:
            tall += count * max(heights)
        self._tall = max(self._tall, tall)
        self._chunk = max(self._chunk, chunk)
        return self._tall, self._chunk

    def _exchange_buffer(self, cp, device: int, elements: int):
        """The exchange buffer of ``device``: ``elements`` of it, none where it sends nothing.

        Taken on the thread of the device, under its stream, by the step or
        the conversion that holds it to its end.  Its capacity only grows
        (:meth:`_capacities`), and it grows where a later pass sends a slab
        that the buffer is to hold whole and that of the passes before did
        not (:func:`exchange_chunk_limit`): a trim can move the cut of the
        slabs.  The smaller buffer would then stay in the free list of the
        stream for the rest of the run, as an outgrown workspace would
        (:meth:`_slab_workspace`), so a device that takes a larger buffer
        than it took before first returns the free blocks of this stream
        to the driver, unless the density step empties the pools anyway
        (:func:`shared_pool_release_requested`).
        """

        taken = self._buffers.get(device, 0)
        if elements > taken:
            if taken and not shared_pool_release_requested():
                cp.get_default_memory_pool().free_all_blocks(stream=self._stream(device))
            self._buffers[device] = elements
        return cp.empty(elements, dtype=cp.float64)

    def _slab_capacity(self, rows: int, columns: int) -> tuple[int, int]:
        """Columns of a slab of ``H X`` and elements of every slab workspace.

        For slabs of the full width of the budget: see :func:`slab_columns`
        and :func:`slab_workspace`.  Like the other capacities the
        workspace only ever grows, so that the pool block of one pass serves
        the next.
        """

        count = len(self.devices)
        return slab_columns(rows, columns, count), self._workspace_capacity(slab_workspace(rows, columns, count))

    def _cut_capacity(self, rows: int, slab: int, joined: int, blocks: int = 2) -> int:
        """Elements of every slab workspace for the slabs that a step has cut.

        ``slab`` is the widest of them and ``joined`` the most columns that
        a round brings together.  The two parts are those of
        :func:`slab_workspace`, which sizes them for the widest slabs that
        the budget allows; slabs cut equal are narrower unless a range is
        a multiple of that.  The workspace only ever grows.
        """

        arriving = -(-rows // len(self.devices)) * joined
        if blocks == 1:
            arriving = max(arriving, rows * slab)
        return self._workspace_capacity(rows * slab + arriving)

    def _workspace_capacity(self, needed: int) -> int:
        """Elements of every slab workspace: the most that a step has needed so far.

        A workspace that is needed larger leaves the one of the passes
        before in the free list of the stream of its device, where no later
        request has a use for it: every device is noted as still holding
        it (:meth:`_slab_workspace`).
        """

        if needed > self._work:
            if self._work:
                self._outgrown = set(self.devices)
            self._work = needed
        return self._work

    def _slab_workspace(self, cp, device: int, work: int):
        """The memory of the slab workspace of ``device``: ``work`` elements.

        Taken on the thread of the device, under its stream, by the step
        that holds it to its end.  The density step leaves the pools of a
        shared basis as they are (:func:`shared_pool_release_requested`),
        so a workspace that a pass has outgrown would stay in the free list
        beside the larger one for the rest of the run.  The device first
        returns the free blocks of this stream to the driver, the smaller
        workspace among them, as the release after the density did before
        every pass.  The thread has no graph capture open here, which
        returning memory would invalidate (:mod:`backends.cupy_capture`):
        it ends its captures within the filter that began them.
        """

        if device in self._outgrown:
            self._outgrown.discard(device)
            if not shared_pool_release_requested():
                cp.get_default_memory_pool().free_all_blocks(stream=self._stream(device))
        return cp.empty(work, dtype=cp.float64)

    @staticmethod
    def _room(block) -> int:
        """Elements from the first one of ``block`` to the end of its allocation."""

        pointer = block.data
        memory = getattr(pointer, "mem", None)
        if memory is None:
            return 0
        return max(0, int(memory.ptr) + int(memory.size) - int(pointer.ptr)) // 8

    @staticmethod
    def _row_block_ends(rounds, widths, heights, rows: int) -> list[int]:
        """Where the row block of each device ends in its column block, in elements.

        The step with one tall block lays the rows of a device into the
        allocation of its column block (:meth:`_ritz_one_block`).  The
        rounds of :func:`block_rounds` take the columns from the end of the
        block.  The rows of a round are stored in front of those of the
        rounds before, and those of the first round up to the end that
        this returns.  After every round the rows that have arrived must
        lie behind the columns that have not left yet, which sets the end:
        at least the size of the row block, and for every round but the
        last the columns still to go and the rows so far.

        A device gives in every round at least the share of its columns
        that the rounds so far are of all rounds.  It has then received
        that share of its rows and what the slabs of the other devices
        were rounded up by, less than a column of each.  The end therefore
        lies less than one element per device and row of the device behind
        the larger of its column block and its row block, which is the
        room that :meth:`_capacities` adds to a tall block.
        """

        columns = sum(widths)
        ends = [height * columns for height in heights]
        arrived = 0
        for taken in rounds[:-1]:
            arrived += sum(last - first for first, last in taken)
            for index, (first, _last) in enumerate(taken):
                ends[index] = max(ends[index], rows * first + heights[index] * arrived)
        return ends

    @staticmethod
    def _block(cp, shape, capacity: int):
        """Fortran-ordered array of ``shape`` backed by ``capacity`` elements."""

        rows, columns = map(int, shape)
        if not rows * columns:
            return cp.empty((rows, columns), dtype=cp.float64, order="F")
        backing = cp.empty(max(int(capacity), rows * columns), dtype=cp.float64)
        return cp.ndarray((rows, columns), dtype=cp.float64, memptr=backing.data, order="F")

    @staticmethod
    def _view(cp, backing, offset: int, shape):
        """Fortran-ordered array of ``shape`` in ``backing``, ``offset`` elements from its start."""

        rows, columns = map(int, shape)
        if not rows * columns:
            return cp.empty((rows, columns), dtype=cp.float64, order="F")
        return cp.ndarray(
            (rows, columns), dtype=cp.float64, memptr=backing.data + 8 * int(offset), order="F"
        )

    @staticmethod
    def _pieces(cp, buffer, edges, own: int, width: int) -> dict:
        """Views of the exchange buffer of device ``own`` for ``width`` columns.

        The buffer holds the rows of every other device one after another,
        each as a Fortran-ordered piece of ``width`` columns.  Returns the
        pieces by device index; devices without rows have none.
        """

        pieces, offset = {}, 0
        for other, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            if other == own or high == low:
                continue
            pieces[other] = cp.ndarray(
                (high - low, width), dtype=cp.float64, memptr=buffer.data + 8 * offset, order="F"
            )
            offset += (high - low) * width
        return pieces

    @staticmethod
    def _copy(target, source, by_column: bool) -> None:
        """Copy between two column-major views of one shape on the current device.

        ``by_column`` is what :func:`column_copies_requested` told the caller.
        """

        if by_column:
            # Transposed, the last axis of both views runs down a column.
            target.T[...] = source.T
        else:
            target[...] = source

    @staticmethod
    def _whole_block_partitions(layout, blocks):
        """Filter blocks of every column range of each device, or ``None``.

        Per device, one ``(first, last)`` pair of block indices for each
        range that holds columns, in the order of its block.  ``None``
        unless every such range consists of whole blocks of this plan.
        """

        if layout.columns != blocks[-1].stop:
            return None
        first = {block.start: index for index, block in enumerate(blocks)}
        last = {block.stop: index + 1 for index, block in enumerate(blocks)}
        partitions = []
        for part in layout.parts:
            held = [(start, stop) for start, stop in part if stop > start]
            if any(start not in first or stop not in last for start, stop in held):
                return None
            partitions.append(tuple((first[start], last[stop]) for start, stop in held))
        return partitions

    # ----- creation and layout changes ----------------------------------

    def random_basis(self, generator: LapackRandom, rows: int, layout) -> DistributedBasis:
        """Fill the column blocks with PARSEC's DLARNV stream in column order.

        Column ranges that follow each other in the basis are consecutive
        segments of the column-major stream, so drawing them one after the
        other reproduces the single-device trial basis bit for bit, whichever
        block each of them lies in.
        """

        cp, _ = require_cupy()
        from .lapack_random import device_random_requested

        on_device = device_random_requested()
        layout = _as_layout(layout)
        tall, _piece = self._capacities(layout, self.row_edges(rows), sent=())
        blocks = []
        for device, width in zip(self.devices, layout.widths, strict=True):
            with cp.cuda.Device(device):
                blocks.append(self._block(cp, (rows, width), tall))
        # In the order of the columns: a device with two ranges is visited twice.
        ranges = sorted(
            (column, index, offset, count)
            for index in range(len(self.devices))
            for column, offset, count in layout.spans(index)
        )
        for _column, index, offset, count in ranges:
            with cp.cuda.Device(self.devices[index]):
                # Whole columns of a column-major block: contiguous like the block.
                target = blocks[index][:, offset : offset + count]
                if on_device:
                    generator.device_uniform_minus_1_1(target.shape, column_major=True, out=target)
                else:
                    target.set(generator.uniform_minus_1_1((rows, count), column_major=True))
                cp.cuda.get_current_stream().synchronize()
        return DistributedBasis(self, blocks, layout)

    def fill_leading(self, basis: DistributedBasis, saved) -> None:
        """Write saved columns into the leading columns of ``basis`` and scale those behind them.

        For the first solve of a sector that grows (:mod:`sector_growth`);
        ``saved`` holds all its columns in one host array.
        """

        cp, _ = require_cupy()
        array = saved.arrays[None]
        scale = new_column_scale(int(basis.shape[0]))

        def fill(index, _device):
            block = basis.blocks[index]
            for column, offset, count in basis.layout.spans(index):
                held = max(0, min(column + count, int(saved.kept)) - column)
                if held:
                    block[:, offset : offset + held].set(np.asfortranarray(array[:, column : column + held]))
                if count > held:
                    block[:, offset + held : offset + count] *= scale

        self.map(fill)

    def repartition(self, basis: DistributedBasis, layout) -> DistributedBasis:
        """Move whole columns between devices so that ``basis.layout == layout``."""

        layout = _as_layout(layout)
        if basis.layout == layout:
            return basis
        if layout.columns != basis.shape[1]:
            raise ValueError("column ranges do not cover the basis")
        cp, _ = require_cupy()
        rows = basis.shape[0]
        old, old_blocks = basis.layout, basis.blocks
        tall, _piece = self._capacities(layout, self.row_edges(rows), sent=())

        def rebuild(index, device):
            block = self._block(cp, (rows, layout.widths[index]), tall)
            for start, offset, count in layout.spans(index):
                for other in range(len(self.devices)):
                    for begin, held, size in old.spans(other):
                        low, high = max(start, begin), min(start + count, begin + size)
                        if low >= high:
                            continue
                        source = old_blocks[other][:, held + low - begin : held + high - begin]
                        target = block[:, offset + low - start : offset + high - start]
                        if other == index:
                            target[...] = source
                        else:
                            target.data.copy_from_device_async(source.data, source.nbytes, self._stream(device))
            return block

        return DistributedBasis(self, self._timed("repartition", rebuild), layout)

    def gather(self, basis: DistributedBasis):
        """Assemble the whole basis on the owner (needs room for it there)."""

        cp, _ = require_cupy()
        layout = basis.layout
        with cp.cuda.Device(self.owner):
            stream = cp.cuda.get_current_stream()
            full = cp.empty(basis.shape, dtype=cp.float64, order="F")
            for index, (device, block) in enumerate(zip(self.devices, basis.blocks, strict=True)):
                for column, offset, count in layout.spans(index):
                    target = full[:, column : column + count]
                    source = block[:, offset : offset + count]
                    if device == self.owner:
                        target[...] = source
                    else:
                        target.data.copy_from_device_async(source.data, source.nbytes, stream)
            stream.synchronize()
        return full

    def scatter(self, full, layout) -> DistributedBasis:
        """Split an owner array into column blocks on the devices."""

        cp, _ = require_cupy()
        full = cp.asfortranarray(full)
        cp.cuda.get_current_stream().synchronize()
        rows = int(full.shape[0])
        layout = _as_layout(layout)

        def take(index, device):
            block = cp.empty((rows, layout.widths[index]), dtype=cp.float64, order="F")
            for column, offset, count in layout.spans(index):
                source = full[:, column : column + count]
                target = block[:, offset : offset + count]
                if device == self.owner:
                    target[...] = source
                else:
                    target.data.copy_from_device_async(source.data, source.nbytes, self._stream(device))
            return block

        return DistributedBasis(self, self.map(take), layout)

    def _pull(self, device: int, arriving, concurrent: bool, stream=None, pitched: bool = False) -> None:
        """Copy contiguous pieces from other devices into arrays of ``device``.

        ``arriving`` lists ``(other, target, source)``: the index of the
        device that holds ``source``, and two contiguous arrays of one size.
        Called on the thread of ``device``.  The copies are queued on its
        stream, in order with everything else that uses the targets there.
        If ``concurrent`` (see :func:`concurrent_exchange_requested`) each
        source has its own stream instead, and the copies have completed on
        return.

        ``stream`` is the stream of the device to queue on, and to wait for
        before concurrent copies: its compute stream by default, its
        exchange stream in the pipelined rounds (:func:`ritz_pipeline`).
        ``pitched`` copies two column-major views of one shape, which need
        not be contiguous, with one ``cudaMemcpy2DAsync`` each
        (:func:`strided_exchange_requested`).
        """

        stream = self._stream(device) if stream is None else stream
        if pitched:
            cp, _ = require_cupy()
            for _other, target, source in arriving:
                # Both ways, as a contiguous copy between them would have asked.
                _peer_access(cp, source.device.id, target.device.id)
                _peer_access(cp, target.device.id, source.device.id)

            def copy(target, source, on):
                _pitched_copy(cp, target, source, on)
        else:

            def copy(target, source, on):
                target.data.copy_from_device_async(source.data, source.nbytes, on)

        if not concurrent:
            for _other, target, source in arriving:
                copy(target, source, stream)
            return
        # Nothing orders the other streams behind work that still uses the
        # targets on the device's own stream, or ahead of what the caller
        # queues there next: wait on both sides of the copies.
        stream.synchronize()
        inbound = self._inbound_streams(device)
        for other, target, source in arriving:
            copy(target, source, inbound[other])
        for other, _target, _source in arriving:
            inbound[other].synchronize()

    def _to_rows(
        self,
        blocks: list,
        layout,
        edges,
        *,
        keep: bool = False,
        targets: list | None = None,
        buffers: list | None = None,
        streams: dict | None = None,
        after: list | None = None,
        between=None,
        marks: list | None = None,
    ) -> list:
        """Column blocks -> one row block of all columns per device.

        ``layout`` says which columns each block holds; a row block holds
        all columns in their own order.  The rows of a column block that
        belong to other devices are packed a chunk of its columns at a time
        into the one exchange buffer of its device, and the others copy each
        chunk out before the next is packed.  Four devices that all have a
        chunk to send copy them out in the turns of :data:`_PAIR_TURNS`,
        each from one partner per turn (:func:`paired_exchange_requested`);
        ``to_rows_copies`` says which order the switches chose.  Unless
        ``keep`` is set, ``blocks`` is emptied once all of it has been
        shipped.  ``targets`` supplies row blocks to overwrite, and
        ``buffers`` the exchange buffer of every device where the caller
        holds them over several conversions.

        A chunk is that of :func:`exchange_chunk_limit` for the widest
        block and the most rows outside a device, which is how
        :meth:`_capacities` sizes the buffers: blocks that are little wider
        than the default chunk travel whole, every device in one chunk.
        A caller that holds the buffers sized them for what most of its
        conversions send (:func:`followed_slabs`): blocks that they do not
        hold whole travel in chunks of the default.

        By default since 2026-10-22 (:func:`strided_exchange_requested`)
        nothing is packed: every device receives the rows of each block of
        another device as they lie in it, one pitched copy per column range,
        in the same turns and in one step, since no buffer limits a step.
        No buffer is taken and ``buffers`` is not read.  What the paragraphs
        above say of chunks and buffers is the packed exchange, which
        ``PARSEC_CUPY_EXCHANGE_STRIDED=0`` restores.

        For the pipelined rounds of :meth:`_ritz_one_block`: ``streams``
        maps every device to the stream that runs the conversion, its
        exchange stream, and ``after`` gives per device an event that this
        stream waits for before it reads the block.  ``between`` is called
        on the host once, after the pack of the first chunk (after the own
        rows where nothing is packed) and before any copy between devices,
        so that what it queues on the compute streams runs beside those
        copies only.  ``marks`` gives per device two events, recorded on the
        stream of the conversion at its start, behind the wait, and at its
        end.
        """

        cp, _ = require_cupy()
        count = len(self.devices)
        layout = _as_layout(layout)
        total, columns = edges[-1], layout.columns
        # A caller that holds the buffers has sized them: its conversions size none.
        tall, capacity = self._capacities(layout, edges, sent=None if buffers is None else ())
        aways = [total - (high - low) for low, high in zip(edges[:-1], edges[1:])]
        # Read once, on the calling thread, for every chunk.
        concurrent = concurrent_exchange_requested()
        paired = concurrent and count == 4 and paired_exchange_requested()
        self.to_rows_copies = "pairs" if paired else "together" if concurrent else "queued"
        by_column = column_copies_requested()
        strided = strided_exchange_requested()
        self.exchange_copies = "strided" if strided else "packed"
        if strided:
            # A device sends all of its columns in one step, where it has
            # any and another device has rows.
            chunks = [((0, width),) if width and away else () for width, away in zip(layout.widths, aways)]
        else:
            limit = exchange_chunk_limit(max(aways) * max(layout.widths))
            if buffers is not None and any(
                width * away > buffer.size for width, away, buffer in zip(layout.widths, aways, buffers)
            ):
                limit = min(limit, exchange_chunk_bytes() // 8)
            chunks = [
                exchange_chunks(width, total - (edges[index + 1] - edges[index]), limit)
                for index, width in enumerate(layout.widths)
            ]
        # The chunks that take the turns of the pairs: those that every
        # device sends to every other one, which is what was timed.  Once a
        # device has no chunk left, or where one has no rows to receive, a
        # device receives from all the others in one turn, as without pairs.
        whole = min(map(len, chunks)) if paired and all(low < high for low, high in zip(edges[:-1], edges[1:])) else 0
        if buffers is not None and not strided:
            # A buffer that the caller holds was sized for what it sends
            # (:meth:`_capacities`): a chunk never lies beyond its end.
            for index, cut in enumerate(chunks):
                widest = max((last - first for first, last in cut), default=0)
                if widest * (total - (edges[index + 1] - edges[index])) > buffers[index].size:
                    raise ValueError("an exchange buffer is smaller than a chunk of its device")
        steps = max(map(len, chunks))

        def run(function):
            # On the exchange streams where they are given, else as before.
            return self.map(function) if streams is None else self.map(function, streams=streams)

        # The last map of the conversion, which records its end where
        # ``marks`` are given: the last turn of the last step.
        final = (steps - 1, len(_PAIR_TURNS) - 1 if steps - 1 < whole else 0) if steps else None

        def prepare(index, device):
            if after is not None and after[index] is not None:
                cp.cuda.get_current_stream().wait_event(after[index])
            if marks is not None:
                marks[index][0].record(cp.cuda.get_current_stream())
            low, high = edges[index], edges[index + 1]
            target = self._block(cp, (high - low, columns), tall) if targets is None else targets[index]
            for column, offset, size in layout.spans(index):
                # The rows that stay on this device need no buffer.
                self._copy(
                    target[:, column : column + size], blocks[index][low:high, offset : offset + size], by_column
                )
            if marks is not None and final is None:
                marks[index][1].record(cp.cuda.get_current_stream())
            if strided:
                return target, None
            if buffers is not None:
                return target, buffers[index]
            return target, self._exchange_buffer(cp, device, capacity if chunks[index] else 0)

        row_blocks, held = zip(*run(prepare))

        def pack(index, step):
            if step >= len(chunks[index]):
                return {}
            first, last = chunks[index][step]
            packed = self._pieces(cp, held[index], edges, index, last - first)
            for other, piece in packed.items():
                self._copy(piece, blocks[index][edges[other] : edges[other + 1], first:last], by_column)
            return packed

        def receive(index, device, step, packed, partners, closing):
            arriving = []
            low, high = edges[index], edges[index + 1]
            for other in range(count) if partners is None else (partners[index],):
                if strided:
                    if other == index or step >= len(chunks[other]) or low == high:
                        continue
                    first, last = chunks[other][step]
                    # The rows of this device of every column range of the
                    # other one, where its block holds them.
                    for column, offset, size in layout.spans(other, first, last):
                        arriving.append(
                            (other, row_blocks[index][:, column : column + size], blocks[other][low:high, offset : offset + size])
                        )
                    continue
                piece = packed[other].get(index)
                if piece is not None:
                    first, last = chunks[other][step]
                    # A chunk that reaches into two column ranges of its
                    # device arrives as two runs of whole columns.
                    for column, offset, size in layout.spans(other, first, last):
                        arriving.append(
                            (
                                other,
                                row_blocks[index][:, column : column + size],
                                piece[:, offset - first : offset - first + size],
                            )
                        )
            # The one source of a turn needs no stream beside the device's own.
            self._pull(
                device,
                arriving,
                concurrent and partners is None,
                stream=None if streams is None else streams[device],
                pitched=strided,
            )
            if closing and marks is not None:
                marks[index][1].record(cp.cuda.get_current_stream())

        for step in range(steps):
            # A buffer is packed completely before any device reads it, and
            # read by all of them before it is packed again.
            packed = None if strided else run(lambda index, device: pack(index, step))
            if step == 0 and between is not None:
                between()
            for turn, partners in enumerate(_PAIR_TURNS if step < whole else (None,)):
                # Every device has received from its partner of a turn
                # before any device turns to the next one.
                closing = (step, turn) == final
                run(lambda index, device: receive(index, device, step, packed, partners, closing))
        if not steps and between is not None:
            between()
        # Every copy has completed.  The pieces are dropped here and not with
        # the function that received them, which the thread of a device may
        # still hold when the next conversion asks the pool for its buffer.
        # The buffers allocated here are released on return.
        packed = None
        if not keep:
            blocks.clear()
        return list(row_blocks)

    def _to_columns(
        self,
        rows: list,
        layout,
        edges,
        *,
        targets: list | None = None,
        buffers: list | None = None,
    ) -> list:
        """Row blocks of all columns -> one column block per device.

        Each device fetches the rows of the others a chunk of its columns at
        a time into its one exchange buffer and unpacks them from there.
        ``targets`` supplies column blocks of ``layout`` to overwrite, and
        ``buffers`` the exchange buffer of every device where the caller
        holds them over several conversions.

        A chunk is that of :func:`exchange_chunk_bytes` whatever the
        blocks: this way has no step that all devices take together, and
        its seconds were higher with one chunk for a slab that is little
        wider (:func:`exchange_chunk_limit`).

        By default since 2026-10-22 (:func:`strided_exchange_requested`) a
        device copies the rows of its columns from every other device
        straight into its block, one pitched copy per column range and
        device, with no buffer and no unpack kernel; the chunks and the
        buffer above are those of the packed exchange.
        """

        cp, _ = require_cupy()
        total = edges[-1]
        layout = _as_layout(layout)
        # As on the way to the rows: the buffers of a caller are sized by the caller.
        tall, capacity = self._capacities(layout, edges, sent=None if buffers is None else ())
        limit = exchange_chunk_bytes() // 8
        concurrent = concurrent_exchange_requested()
        by_column = column_copies_requested()
        strided = strided_exchange_requested()
        self.exchange_copies = "strided" if strided else "packed"

        def fetch(index, device):
            low, high = edges[index], edges[index + 1]
            block = self._block(cp, (total, layout.widths[index]), tall) if targets is None else targets[index]
            spans = layout.spans(index)
            for column, offset, size in spans:
                # The rows this device already holds.
                self._copy(block[low:high, offset : offset + size], rows[index][:, column : column + size], by_column)
            self._pull(
                device,
                [
                    (
                        other,
                        block[edges[other] : edges[other + 1], offset : offset + size],
                        rows[other][:, column : column + size],
                    )
                    for other in range(len(self.devices))
                    if other != index and edges[other] < edges[other + 1]
                    for column, offset, size in spans
                ],
                concurrent,
                pitched=True,
            )
            return block

        if strided:
            # The sources are released only after every stream has been synchronized.
            return self.map(fetch)

        def unpack(index, device):
            width = layout.widths[index]
            low, high = edges[index], edges[index + 1]
            block = self._block(cp, (total, width), tall) if targets is None else targets[index]
            chunks = exchange_chunks(width, total - (high - low), limit)
            if buffers is None:
                buffer = self._exchange_buffer(cp, device, capacity if chunks else 0)
            else:
                buffer = buffers[index]
            for column, offset, size in layout.spans(index):
                # The rows this device already holds need no buffer.
                self._copy(block[low:high, offset : offset + size], rows[index][:, column : column + size], by_column)
            for first, last in chunks:
                pieces = self._pieces(cp, buffer, edges, index, last - first)
                # A chunk that reaches into two column ranges of the device
                # is fetched as two runs of whole columns.
                spans = layout.spans(index, first, last)
                self._pull(
                    device,
                    [
                        (
                            other,
                            piece[:, offset - first : offset - first + size],
                            rows[other][:, column : column + size],
                        )
                        for other, piece in pieces.items()
                        for column, offset, size in spans
                    ],
                    concurrent,
                )
                # The pieces are unpacked after these copies and before those
                # of the next chunk, which overwrite the buffer.
                for other, piece in pieces.items():
                    self._copy(block[edges[other] : edges[other + 1], first:last], piece, by_column)
            return block, buffer

        # The buffers are released only after every stream has been synchronized.
        unpacked = self.map(unpack)
        return [block for block, _buffer in unpacked]

    # ----- the two numerical steps ---------------------------------------

    def filter(self, basis: DistributedBasis, blocks, lower, upper, reference, reset):
        """Chebyshev-filter every column block in place on its own device.

        Consumes ``basis``: its blocks receive the filtered columns.  Each
        device filters the columns it holds unless the ranges are to be
        balanced or do not consist of whole filter blocks.  A device with
        two column ranges filters both in one call, the blocks side by side
        as its own block holds them, so that its filter graphs are captured
        once for a plan like those of a device with one range.
        """

        cp, _ = require_cupy()
        partitions = self._whole_block_partitions(basis.layout, blocks) if keeps_column_ranges() else None
        if partitions is None:
            basis = self.repartition(basis, self.column_layout(blocks))
            partitions = self._whole_block_partitions(basis.layout, blocks)
        sigmas = starting_sigmas(blocks, lower, upper, reset, reference)
        owner = self._operator(self.owner)
        # A unit of irreducible representations: every device projects the columns it filtered onto them
        # (irrep_projection.project_filtered; the projector acts on the rows of each column).
        projection = getattr(owner, "irrep_projection", None)
        cp.cuda.get_current_stream().synchronize()
        potential = cp.asnumpy(owner.effective_potential)
        layout = self.layout = basis.layout
        columns = basis.take()

        def run(index, device):
            block = columns[index]
            if not partitions[index]:
                return block
            if device != self.owner:
                self._worker.replicas[device].effective_potential.set(potential, stream=self._stream(device))
            # The blocks of this device where its own block holds them, and
            # the sigma that the plan carries into each: a range does not
            # continue the recurrence of the range stored before it.
            local, starts, offset = [], [], 0
            for first, last in partitions[index]:
                shift = offset - blocks[first].start
                local.extend(FilterBlock(b.start + shift, b.stop + shift, b.degree) for b in blocks[first:last])
                starts.extend(sigmas[first:last])
                offset = local[-1].stop
            filtered = self._worker.graphs[device].apply(
                block, tuple(local), lower, upper, reference, reset, initial_sigma=starts, out=block
            )
            return filtered if projection is None else projection.apply(filtered)

        return DistributedBasis(self, self._timed("filter", run), layout)

    def _summed(self, parts: list, on_device: bool):
        """Sum the Gram pairs of the devices: on the owner, or on the host.

        ``parts[0]`` receives the result.
        """

        if on_device:
            return self._sum_on_owner(parts)
        # Summed in device order into the owner's part, which nothing else holds.
        packed = parts[0]
        for part in parts[1:]:
            packed += part
        return packed

    def _condition_helper(self, rows: int, states: int) -> int | None:
        """The device that estimates the condition number of the overlap beside the device small solve.

        For a ``rows x states`` basis.  The first device after the owner,
        which waits during that solve, that the sector operator does not
        name as ``hartree_device`` (the driver does, through the sector
        eigensolver): that one holds the Poisson and boundary arrays, and
        the estimate takes a copy of the overlap and the work arrays of its
        eigensolver there.  A sector whose only other device is that one
        asks it only where :func:`condition_helper_policy` says ``any``,
        which must be named (the default, ``auto``, never asks it), and
        :meth:`_helper_fits` gives it the room.  ``None`` leaves the
        estimate to the owner, in front of its factorization: for such a
        sector otherwise, for a sector on one device, where the policy is
        ``off``, and where the condition number is the host SVD, which
        needs no device.
        """

        policy = condition_helper_policy()
        if policy == "off" or _condition_policy(on_device=True) != "symmetric":
            return None
        others = self.devices[1:]
        busy = getattr(self._operator(self.owner), "hartree_device", None)
        free = [device for device in others if device != busy]
        if free:
            return free[0]
        if not others or policy != "any" or not self._helper_fits(others[0], rows, states):
            return None
        return others[0]

    def _helper_fits(self, helper: int, rows: int, states: int) -> bool:
        """Whether ``helper`` has the room to estimate a condition number, by the rule that shares a basis.

        The blocks that the rule counts on a device of this group for a
        ``rows x states`` basis (:func:`shared_block_bytes`, with the slabs
        that the step with two tall blocks would cut on that device) and
        the bytes of the estimate (:func:`condition_helper_bytes`) take no
        more of the memory of ``helper`` than
        ``PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION``, 0.85 by default.
        Asked of the device that holds the Hartree objects only, where
        ``any`` is named: its estimate is new, and the rule had counted no
        room for it.  Like
        the rule it reads the size of the device and nothing of its state.
        What another object keeps on ``helper`` (:func:`resident_bytes_of`,
        the device XC evaluator on the device of the Hartree objects) is
        counted with them.
        """

        cp, _ = require_cupy()
        count = len(self.devices)
        reserved = self._resident_bytes().get(int(helper), 0)
        with cp.cuda.Device(helper):
            wide = wider_slabs_fit(rows, states, count, reserved)
            _free, total = cp.cuda.runtime.memGetInfo()
        needed = shared_block_bytes(rows, states, count, wide) + condition_helper_bytes(states) + reserved
        return needed <= _auto_fraction() * total

    def _resident_bytes(self) -> dict[int, int]:
        """:func:`resident_bytes_of` the owner's operator."""

        return resident_bytes_of(self._operator(self.owner))

    def _reserved_bytes(self) -> int:
        """The most that another object keeps on one device of this group (:func:`shared_basis_fits`)."""

        resident = self._resident_bytes()
        return max((resident.get(int(device), 0) for device in self.devices), default=0)

    def _condition_beside(self, helper: int):
        """The ``condition`` of :func:`rayleigh_ritz.solve_whitened_ritz_on_device` for an estimate on ``helper``.

        Given the symmetric overlap of the owner, complete on its device,
        it starts the estimate on the thread and stream of ``helper`` and
        returns what waits for the number.  The helper copies the overlap
        device to device and estimates as the owner would
        (:func:`rayleigh_ritz._device_overlap_condition`), with the same
        host SVD of its copy near the limit, so every decision is the one
        the owner would have made.  A symmetric matrix reads the same in
        both orders, which is all the raw copy asks of its layout.  An
        error of the helper that is no failed estimate, out of memory
        among them, ends the step as the same error of the owner would:
        nothing falls back to the owner (see :func:`condition_helper_policy`
        for what the helper takes).

        The thread is the one that filters on that device and lives as
        long as the process: it comes to hold a cuSOLVER handle, and the
        end of such a thread invalidates an open graph capture
        (backends/cupy_capture.py).
        """

        cp, _ = require_cupy()
        stream = self._stream(helper)

        def estimate(overlap):
            started = perf_counter()
            try:
                with cp.cuda.Device(helper), stream:
                    copy = cp.empty(overlap.shape, dtype=cp.float64)
                    copy.data.copy_from_device_async(overlap.data, overlap.nbytes, stream)
                    return _device_overlap_condition(copy)
            finally:
                self.condition_seconds += perf_counter() - started

        def start(overlap):
            if not (overlap.flags.c_contiguous or overlap.flags.f_contiguous):
                raise ValueError("only a contiguous overlap is copied from the owner")
            return _pool(helper).submit(estimate, overlap).result

        return start

    def _small_solve(self, packed, on_device: bool, rows: int, handover: str | None = None,
                     values_condition_limit: float = 0.0):
        """Solve the small generalized problem of a summed Gram pair.

        On the owner if the pair is an array of it, else on the host.
        Returns host Ritz values, and the coefficients and the whitened
        matrix where the solve ran.  The time counts as ``dense``, also that
        of a solve that fails a stability audit.  On the owner, another
        device of the sector estimates the condition number of the overlap
        meanwhile where :meth:`_condition_helper` names one for a basis of
        ``rows`` rows.

        ``handover`` (``triangular``, ``factor`` or ``values``) solves for a
        hand-over instead (:func:`rayleigh_ritz.solve_whitened_handover_on_device`)
        and returns its :class:`rayleigh_ritz.WhitenedHandover`, with host
        Ritz values and the other arrays where the solve ran.
        """

        cp, _ = require_cupy()
        started = perf_counter()
        try:
            if on_device:
                helper = self._condition_helper(rows, int(packed.shape[-1]))
                self.condition_device = self.owner if helper is None else helper
                beside = {} if helper is None else {"condition": self._condition_beside(helper)}
                if handover is not None:
                    with cp.cuda.Device(self.owner):
                        solution = solve_whitened_handover_on_device(
                            packed[0], packed[1], mode=handover,
                            values_condition_limit=values_condition_limit, **beside)
                        eigenvalues = cp.asnumpy(solution.eigenvalues)
                        cp.cuda.get_current_stream().synchronize()
                    from dataclasses import replace

                    return replace(solution, eigenvalues=eigenvalues)
                with cp.cuda.Device(self.owner):
                    eigenvalues, coefficients, whitened = solve_whitened_ritz_on_device(packed[0], packed[1], **beside)
                    eigenvalues = cp.asnumpy(eigenvalues)
                    # Whole columns in one piece, complete before any other device copies them.
                    coefficients = cp.asfortranarray(coefficients)
                    cp.cuda.get_current_stream().synchronize()
                return eigenvalues, coefficients, whitened
            if handover is not None:
                return solve_whitened_handover(
                    packed[0], packed[1], mode=handover, values_condition_limit=values_condition_limit)
            return solve_whitened_ritz(packed[0], packed[1])
        finally:
            self.seconds["dense"] += perf_counter() - started

    def _overlap_width(self, states: int) -> int | None:
        """The slab width that a step gives :meth:`_overlap`, noted for reports.

        That of :func:`overlap_slab_width`, read once for all devices:
        ``None`` where a count of slabs is named, which the product then
        reads as it did.
        """

        width = overlap_slab_width(states)
        if _overlap_policy() != "slabs":
            self.overlap_columns = None
        else:
            self.overlap_columns = min(int(states), _gram_slab_width(states) if width is None else width)
        return width

    @staticmethod
    def _overlap(block, width: int | None):
        """The lower triangle of the overlap of a row block: in slabs of ``width`` columns, or cut by the named count."""

        return _symmetric_overlap(block) if width is None else _symmetric_overlap(block, width)

    @staticmethod
    def _overlap_by_round(states: int, width: int | None, spots) -> dict:
        """The slabs that :meth:`_overlap` forms of a row block, by the round after which each can be formed.

        ``width`` is what :meth:`_overlap_width` gave, ``spots`` the columns
        of the row block that each round fills, in the order of the rounds.
        A slab ``[a, b)`` is the product of the columns from ``a`` on with
        those of the slab (:func:`rayleigh_ritz._lower_triangle_product`),
        and the rows of a round are stored in front of those of the rounds
        before it: once the round whose spot holds column ``a`` has arrived,
        every column that the slab reads has, and none of them changes
        before the rotation.  Empty where the overlap has no slabs:
        ``PARSEC_CUPY_RITZ_SYRK`` names another form, or the basis is one
        slab, the full product.
        """

        if _overlap_policy() != "slabs":
            return {}
        cut = _gram_slab_width(states) if width is None else max(1, int(width))
        if cut >= states:
            return {}
        slabs = {}
        for first in range(0, states, cut):
            step = next(index for index, (low, high) in enumerate(spots) if low <= first < high)
            slabs.setdefault(step, []).append((first, min(states, first + cut)))
        return slabs

    def ritz_handover(self, operator: Any, filtered: DistributedBasis, *, stages: bool, handover: str,
                      halves: int | None = None, leading: int | None = None, values_condition_limit: float = 0.0):
        """:meth:`ritz` with a hand-over (``PARSEC_CUPY_RITZ_HANDOVER``); consumes ``filtered``.

        Returns host Ritz values, the basis, the whitened matrix and what the
        step handed over (:class:`handover.HandoverStep`).  ``handover`` is
        ``triangular``, ``factor`` or ``values`` (see
        :func:`rayleigh_ritz.generalized_rayleigh_ritz`).  Only the step with
        one tall block (the default) hands over; with two or three tall
        blocks the step rotates and says so.  ``halves`` is the lower half of
        the next filter's degree split (a later pass), which the factor keeps
        apart from the upper one (:func:`handover.handover_order`); None for
        a CHEBFF cycle, whose first ``leading`` columns, the first filter
        block, are to stay the first row positions or the step rotates.
        """

        blocks = tall_blocks_per_device()
        if handover == "rotation" or blocks != 1:
            eigenvalues, basis, whitened = self.ritz(operator, filtered, stages=stages)
            note = None if handover == "rotation" else f"{blocks} tall blocks"
            self.count_handover("rotation" if note is None else f"rotation ({note})")
            return eigenvalues, basis, whitened, HandoverStep(mode="rotation", note=note)
        self.tall_blocks = blocks
        self.slab_cut = self.slab_columns = self.projection_columns = None
        # As ritz: the step with one tall block says what its rounds ran.
        self.pipeline, self.stage_clock = "off", "host"
        return self._ritz_one_block(
            operator, filtered, stages=stages, handover=handover, halves=halves, leading=leading,
            values_condition_limit=values_condition_limit,
        )

    def ritz(self, operator: Any, filtered: DistributedBasis, *, stages: bool):
        """Generalized Rayleigh--Ritz of a filtered basis; consumes ``filtered``.

        Returns host Ritz values, the rotated basis and the whitened projected
        Hamiltonian.  On :class:`GeneralizedRitzStabilityError` the exception
        carries the intact filtered basis as ``error.filtered``.

        The rotated basis is written back into the column blocks of
        ``filtered``, which stay allocated as the one persistent copy.
        :meth:`_ritz_one_block` takes the step, or :meth:`_ritz_two_blocks`,
        unless :func:`tall_blocks_per_device` says three.  Each device then holds
        at most three tall blocks (the columns, ``H`` times them or its row
        block, and the basis row block) plus one exchange chunk (see
        :func:`exchange_chunk_bytes`).  No tall block is released and
        requested again within a pass; doing so had left a fourth one cached
        in the memory pool.

        With the small solve on the device (see
        :func:`rayleigh_ritz.dense_solve_on_device`) the Gram matrices never
        reach the host: the owner collects and sums the parts of the other
        devices, solves, and each device copies the coefficients from it.
        The whitened matrix is then an owner array.  The work arrays of that
        solve, a few ``m x m`` ones on the owner, come on top of the blocks
        counted above.
        """

        blocks = tall_blocks_per_device()
        self.tall_blocks = blocks
        self.slab_cut = self.slab_columns = self.projection_columns = None
        # The steps with two and three tall blocks do not read the switch of
        # the pipelined rounds and time their stages on the host.
        self.pipeline, self.stage_clock = "off", "host"
        if blocks == 1:
            return self._ritz_one_block(operator, filtered, stages=stages)
        if blocks == 2:
            return self._ritz_two_blocks(operator, filtered, stages=stages)
        cp, _ = require_cupy()
        on_device = dense_solve_on_device()
        rows, states = filtered.shape
        layout = filtered.layout
        edges = self.row_edges(rows)
        tall, _piece = self._capacities(layout, edges)
        overlap_width = self._overlap_width(states)
        columns = filtered.take()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        with stage("subspace_ritz_hamiltonian_seconds"):
            def apply(index, device):
                block = columns[index]
                target = self._block(cp, block.shape, tall)
                if block.shape[1]:
                    self._operator(device).apply_into(block, target)
                return target

            applied = self._timed("apply", apply)

        with stage("subspace_ritz_projection_seconds"):
            started = perf_counter()
            # H times the columns is moved and released before the columns get their row copy.
            row_applied = self._to_rows(applied, layout, edges)
            row_basis = self._to_rows(columns, layout, edges, keep=True)
            self.seconds["to_rows"] += perf_counter() - started

            def gram(index, device):
                overlap = self._overlap(row_basis[index], overlap_width)
                # A row block's part of X.T (H X) is not symmetric, but the
                # parts are summed entry by entry and only the lower triangle
                # of the sum is read: the lower triangle of each part suffices.
                projection = _lower_triangle_product(row_basis[index], row_applied[index])
                if on_device:
                    # Row-major whatever the order of the two products: the owner copies raw memory.
                    return cp.ascontiguousarray(cp.stack((overlap, projection)))
                return np.asarray(cp.asnumpy(cp.stack((overlap, projection))), dtype=np.float64)

            parts = self._timed("gram", gram)
            packed = self._summed(parts, on_device)
            del parts

        try:
            eigenvalues, coefficients, whitened = self._small_solve(packed, on_device, rows)
        except GeneralizedRitzStabilityError as error:
            # The row copies go before the fallback gathers the basis on the owner.
            del row_applied, row_basis
            error.filtered = DistributedBasis(self, columns, layout)
            raise
        # The Gram pair is released before the rotation.  On the device it is
        # the owner's part, allocated under the owner's stream of this group
        # like the exchange buffer: the pool carves it from the block of that
        # buffer, which the return to columns then requests whole.  The
        # coefficients and the whitened matrix outlive that return without
        # holding the block: they are allocated on the calling thread, under
        # its stream, and CuPy's pool keeps the free blocks of each stream
        # apart.
        del packed

        with stage("subspace_ritz_rotation_seconds"):
            def rotate(index, device):
                if on_device:
                    device_coefficients = self._from_owner(cp, coefficients, device)
                else:
                    device_coefficients = cp.asarray(coefficients, dtype=cp.float64)
                # (X C).T = C.T X.T written into the C-contiguous view of the
                # H X row block, which is no longer needed; no temporary.
                cp.matmul(device_coefficients.T, row_basis[index].T, out=row_applied[index].T)
                return row_applied[index]

            rotated = self._timed("rotate", rotate)
            del row_basis, row_applied
            started = perf_counter()
            blocks = self._to_columns(rotated, layout, edges, targets=columns)
            del rotated
            self.seconds["to_columns"] += perf_counter() - started
        self.passes += 1
        return eigenvalues, DistributedBasis(self, blocks, layout), whitened

    def _ritz_two_blocks(self, operator: Any, filtered: DistributedBasis, *, stages: bool):
        """:meth:`ritz` without a tall block for ``H`` times the columns.

        The filtered columns go to their row blocks first.  ``H X`` then
        exists a slab of columns at a time (:func:`slab_columns`,
        :func:`projection_slabs`): every device applies ``H`` to a slab of
        its own columns, the slabs travel to the row layout through the
        exchange buffers, and each device adds to its part of ``X.T (H X)``
        what its row block of the basis projects on the rows it received.
        After the small solve every row block is rotated in place a tile of
        rows at a time and returns to the column blocks of ``filtered``,
        which nothing has written to until then.

        A device holds two tall blocks (the columns and the row block), the
        slab workspace and one exchange chunk.  The workspace is that of
        the slabs that were cut (:meth:`_cut_capacity`): equal ones in every
        column range, up to 6 GiB wide where :func:`wider_slabs_fit` allows
        it, unless :func:`equal_slabs_requested` selects the former cut,
        whose workspace is that of the budget (:func:`slab_workspace`).  The
        workspace and the exchange buffer are taken before anything else and
        kept to the end: no smaller array of the step can then be carved
        from the pool block of either, which the next request for it would
        find split.

        All of these are in use while a slab travels: its columns are read
        in all rows, packed into the buffer and written to the row half of
        the workspace on every device.  Besides them a device takes its
        Gram pair, two ``m x m`` arrays, and the overlap product the pair is
        filled from, whose pool block then serves the copy of the
        coefficients.  The owner also takes the pair it receives and the
        work arrays of the device small solve.  For 23,768 electrons on 16
        GPUs, with tall blocks of 21.0 GiB and the former cut into slabs of
        4 GiB, a device sampled 53.0 GiB: the two blocks, 8.0 GiB of
        workspace, the chunk of 1 GiB and the 1.7 GiB of operator, filter
        buffers and CUDA context that it holds between the steps, which
        leaves 0.4 GiB for the Gram arrays and whatever else, as much as
        the step with three tall blocks leaves.  The owner sampled 1.1 GiB
        more.

        The results differ from those of three tall blocks by round-off: the
        tall products of the projection and of the rotation are cut into
        other pieces.
        """

        cp, _ = require_cupy()
        on_device = dense_solve_on_device()
        strided = strided_exchange_requested()
        rows, states = filtered.shape
        layout = filtered.layout
        widths = layout.widths
        edges = self.row_edges(rows)
        equal = equal_slabs_requested()
        if equal:
            width = slab_columns(
                rows,
                states,
                len(self.devices),
                wider_slabs_fit(rows, states, len(self.devices), self._reserved_bytes()),
            )
        else:
            width, work = self._slab_capacity(rows, states)
        rounds = projection_slabs(layout, width, equal, gram_multiple())
        # The buffers hold a chunk of the blocks, which travel first, and of
        # the slabs of every round, and whole what most of those send.
        away = rows - min(high - low for low, high in zip(edges[:-1], edges[1:]))
        sent = followed_slabs(away, [max(widths)] + [max(last - first for first, last in taken) for taken in rounds])
        _tall, chunk = self._capacities(layout, edges, sent=sent)
        self.slab_cut = "equal" if equal else "full"
        self.slab_columns = max(last - first for taken in rounds for first, last in taken)
        self.projection_columns = self.slab_columns
        # Where the slabs of a round lie side by side in the row layout.
        places = []
        for taken in rounds:
            offsets = [0]
            for first, last in taken:
                offsets.append(offsets[-1] + last - first)
            places.append(tuple(zip(offsets[:-1], offsets[1:])))
        # The widest round.
        widest = max(place[-1][1] for place in places)
        if equal:
            # The workspace of the slabs that were cut, which are narrower
            # than the budget allows unless a range is a multiple of that.
            # The rotation tile lies in its first part and is as tall as
            # the widest of them lets it be.
            width = self.slab_columns
            work = self._cut_capacity(rows, width, widest)
        overlap_width = self._overlap_width(states)
        columns = filtered.take()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        def workspace(index, device):
            height = edges[index + 1] - edges[index]
            backing = self._slab_workspace(cp, device, work)
            return (
                # H times a slab of the columns of this device, in all rows ...
                self._view(cp, backing, 0, (rows, min(width, widths[index]))),
                # ... and behind it the rows of this device of the slabs of all devices.
                self._view(cp, backing, rows * width, (height, widest)),
                # The rotation tile lies where the slab was, which is done with by then.
                self._view(cp, backing, 0, (min(height, rows * width // states), states)),
                # As the exchanges allocate it: no buffer where no column leaves the device,
                # and none where the pieces go as they lie (strided_exchange_requested).
                self._exchange_buffer(cp, device, chunk if widths[index] and rows > height and not strided else 0),
            )

        with stage("subspace_ritz_projection_seconds"):
            started = perf_counter()
            slabs, row_slabs, tiles, buffers = zip(*self.map(workspace))
            row_basis = self._to_rows(columns, layout, edges, keep=True, buffers=buffers)
            self.seconds["to_rows"] += perf_counter() - started

            def overlap(index, device):
                # The overlap of the row block and, zero so far, its part of
                # the projection.  Row-major: the owner copies raw memory.
                pair = cp.zeros((2, states, states), dtype=cp.float64)
                if row_basis[index].shape[0]:
                    pair[0] = self._overlap(row_basis[index], overlap_width)
                return pair

            before = self.seconds["gram"]
            pairs = self._timed("gram", overlap)
            self.overlap_seconds += self.seconds["gram"] - before

        def apply(index, device, step):
            first, last = rounds[step][index]
            if last > first:
                start = layout.offset(index, first)
                self._operator(device).apply_into(
                    columns[index][:, start : start + last - first], slabs[index][:, : last - first]
                )

        def project(index, device, step):
            block = row_basis[index]
            if not block.shape[0]:
                return
            for (first, last), (begin, end) in zip(rounds[step], places[step]):
                if last > first:
                    # A row block's part of X.T (H X) is not symmetric, but the
                    # parts are summed entry by entry and only the lower
                    # triangle of the sum is read: the basis columns from the
                    # first one of the slab onwards suffice.
                    pairs[index][1][first:, first:last] = block[:, first:].T @ row_slabs[index][:, begin:end]

        for step, taken in enumerate(rounds):
            with stage("subspace_ritz_hamiltonian_seconds"):
                self._timed("apply", lambda index, device: apply(index, device, step))
            with stage("subspace_ritz_projection_seconds"):
                started = perf_counter()
                self._to_rows(
                    [slab[:, : last - first] for slab, (first, last) in zip(slabs, taken)],
                    places[step],
                    edges,
                    keep=True,
                    targets=[row_slab[:, : places[step][-1][1]] for row_slab in row_slabs],
                    buffers=buffers,
                )
                self.seconds["to_rows"] += perf_counter() - started
                self._timed("gram", lambda index, device: project(index, device, step))

        with stage("subspace_ritz_projection_seconds"):
            if on_device:
                parts = pairs
            else:
                parts = self._timed(
                    "gram", lambda index, device: np.asarray(cp.asnumpy(pairs[index]), dtype=np.float64)
                )
            packed = self._summed(parts, on_device)
            del parts, pairs

        try:
            eigenvalues, coefficients, whitened = self._small_solve(packed, on_device, rows)
        except GeneralizedRitzStabilityError as error:
            # The row blocks and the workspace go before the fallback gathers
            # the basis on the owner.  The columns are as they were filtered.
            del row_basis, slabs, row_slabs, tiles, buffers
            error.filtered = DistributedBasis(self, columns, layout)
            raise
        del packed

        with stage("subspace_ritz_rotation_seconds"):
            def rotate(index, device):
                block = row_basis[index]
                if not block.shape[0]:
                    return
                if on_device:
                    device_coefficients = self._from_owner(cp, coefficients, device)
                else:
                    device_coefficients = cp.asarray(coefficients, dtype=cp.float64)
                _rotate_in_place(block, device_coefficients, tiles[index])

            self._timed("rotate", rotate)
            started = perf_counter()
            blocks = self._to_columns(row_basis, layout, edges, targets=columns, buffers=buffers)
            del row_basis
            self.seconds["to_columns"] += perf_counter() - started
        self.passes += 1
        return eigenvalues, DistributedBasis(self, blocks, layout), whitened

    def _in_basis_order(self, packed, order: np.ndarray, on_device: bool):
        """The summed Gram pair of re-laid row blocks, in the order of the basis.

        ``packed`` holds the lower triangles of the two Gram matrices of
        row blocks whose column ``p`` is column ``order[p]`` of the basis.
        The small solve reads lower triangles in the order of the basis, so
        each matrix is mirrored into its symmetric form and its rows and
        columns are put back.  The solve is then given what the row blocks
        of the other steps give it, summed from other pieces.  Returns a
        new pair where ``packed`` is: on the owner or on the host.
        """

        positions = np.empty_like(order)
        positions[order] = np.arange(order.size)
        if not on_device:
            ordered = np.empty_like(packed)
            for part in range(2):
                ordered[part] = _mirrored_lower(packed[part])[np.ix_(positions, positions)]
            return ordered
        cp, _ = require_cupy()
        with cp.cuda.Device(self.owner):
            where = cp.asarray(positions)
            ordered = cp.empty_like(packed)
            for part in range(2):
                lower = cp.tril(packed[part])
                ordered[part] = (lower + cp.tril(lower, -1).T)[where[:, None], where[None, :]]
        return ordered

    def _in_row_order(self, coefficients, order: np.ndarray, on_device: bool):
        """Coefficients that rotate row blocks whose column ``p`` is column ``order[p]`` of the basis.

        Their rows follow the columns that such a block holds, and their
        columns the Ritz vectors that it is to hold in the same places.
        Fortran-ordered where ``coefficients`` are: on the owner, complete
        before another device copies them, or on the host.
        """

        if not on_device:
            return np.asfortranarray(coefficients[np.ix_(order, order)])
        cp, _ = require_cupy()
        with cp.cuda.Device(self.owner):
            where = cp.asarray(order)
            permuted = cp.asfortranarray(coefficients[where[:, None], where[None, :]])
            cp.cuda.get_current_stream().synchronize()
        return permuted

    def _ritz_one_block(self, operator: Any, filtered: DistributedBasis, *, stages: bool, handover: str = "rotation",
                        halves: int | None = None, leading: int | None = None, values_condition_limit: float = 0.0):
        """:meth:`ritz` with the row block of a device in the memory of its columns.

        A column block and a row block of an even share of the basis have
        the same size, and the columns are needed only until ``H`` has been
        applied to them.  They are therefore re-laid as rows in place, in
        the rounds of :func:`block_rounds`.  In every round each device

        * applies ``H`` to a slab of its columns, the last ones that its
          block still holds, into the first half of the slab workspace;
        * moves that slab into the second half, which frees its place in
          the block;
        * sends the slab from there to the row layout of all devices
          through the exchange buffers, as :meth:`_to_rows` does it; the
          rows that arrive are stored in front of those of the rounds
          before, at the end of the block (:meth:`_row_block_ends`);
        * sends ``H`` times the slab the same way into the second half,
          which the slab has left by then, and projects the rows of it
          that arrive on the rows of the basis that the block holds by
          then.

        A round thus brings the columns of all devices together and its
        projection is one product as wide as they are.  The rows of this
        round and of those before it are the trailing columns of the row
        block, so the product fills a slab of the lower triangle, in the
        order in which the row block holds the columns.  The overlap is
        formed from the complete row block as in the other steps.
        :meth:`_in_basis_order` puts the summed pair into the order of the
        basis for the small solve, and :meth:`_in_row_order` the
        coefficients into that of the row blocks, which are rotated in
        place a tile of rows at a time.  The way back runs the rounds in
        reverse: each device moves the rows of a round into the second
        half of the workspace and fetches from there, on all devices, its
        columns of that round into their place in the block.

        A device holds its one tall block, the workspace of the slabs that
        were cut (:meth:`_cut_capacity`) and one exchange chunk, and beside
        them the Gram arrays of :meth:`_ritz_two_blocks`.  The whole
        allocation of a column block is the step's to use: where the block
        is the leading part of a wider one, what lies behind it is
        overwritten.
        A block whose allocation has no room for the row block, one that
        :meth:`scatter` made or an empty one, gets a row block of its own
        for the step, counted in ``separate_row_blocks``.

        The basis crosses the links as often as with two tall blocks:
        its columns to the rows, ``H`` times them, and the rows back.
        Inside a device it is copied twice more, into the workspace on
        each way.

        After a failed stability audit the rounds are run in reverse
        without the rotation, which puts every filtered column back where
        it was, bit for bit, in the memory the step has already; only then
        is the error raised.  The results differ from those of two tall
        blocks by round-off: the projection is cut into rounds instead of
        slabs of one device, and overlap and rotation meet the columns in
        another order.

        :func:`ritz_pipeline` lets the stages of a round run side by side,
        ``p2`` by default; ``off`` keeps them one after another as above.
        Under ``p1`` every device moves its slab into the workspace on its
        compute stream, sends it from there on its exchange stream
        (:meth:`_exchange_streams`) and applies ``H`` to that copy on the
        compute stream meanwhile: the rows that arrive are written over the
        slab in the block, which nothing reads any more.  Under ``p2`` each
        slab of the overlap is also formed on the compute stream as soon as
        the round whose spot holds its first column has arrived, while ``H``
        times the slab of that round is sent.  The exchange stream waits for
        the leave and for the apply of its device by events; the steps of a
        conversion wait for all devices on the host as before, and the
        compute streams once after the last round.  The pack of a
        conversion is queued before the kernel that is to run beside it.
        The values are those of ``off``, bit for bit.

        ``handover`` other than ``rotation`` (:meth:`ritz_handover`) hands
        over instead of rotating and returns what it handed over as a fourth
        value.  The pair is factorized in the order of
        :func:`handover.handover_order`: the row order, with the lower-half
        columns of the band where the halves of ``halves`` meet put first.
        ``U = L^-T`` in that order is block upper triangular in row order,
        the band one dense block, so every device multiplies its row block
        by it in output slabs of whole rounds that do not cut the band
        (:func:`handover.handover_slabs`, :func:`rayleigh_ritz._triangular_in_place`)
        in the workspace of the slabs, which the rounds no longer use.  The
        way back is that of the rotation.  ``values`` runs it without a
        product: the filtered columns return as they are.  The
        eigenvectors of ``triangular`` stay on the owner in the order of the
        factorization, with the row of every slot.  Under every value of
        :func:`ritz_pipeline` the product runs after the rounds, once every
        stream of the step has done what they queued.
        """

        cp, _ = require_cupy()
        on_device = dense_solve_on_device()
        by_column = column_copies_requested()
        # Read once for the step: what its rounds run side by side, and
        # whether its pieces travel as they lie.
        mode = ritz_pipeline()
        strided = strided_exchange_requested()
        self.pipeline = mode
        self.stage_clock = "host" if mode == "off" else "events"
        rows, states = filtered.shape
        layout = filtered.layout
        widths = layout.widths
        edges = self.row_edges(rows)
        heights = [high - low for low, high in zip(edges[:-1], edges[1:])]
        budget = slab_columns(rows, states, len(self.devices), blocks=1)
        rounds = block_rounds(widths, budget, gram_multiple())
        # The buffers hold a chunk of the slabs of every round, and whole
        # what most rounds send: only slabs travel in this step.
        sent = followed_slabs(rows - min(heights), [max(last - first for first, last in taken) for taken in rounds])
        tall, chunk = self._capacities(layout, edges, sent=sent)
        ends = self._row_block_ends(rounds, widths, heights, rows)
        # Where the slabs of a round lie side by side in the row layout,
        # which columns of a row block they are, and the column of the
        # basis in every column of a row block.
        places, spots, order = [], [], np.empty(states, dtype=np.int64)
        for taken in rounds:
            offsets = [0]
            for first, last in taken:
                offsets.append(offsets[-1] + last - first)
            places.append(tuple(zip(offsets[:-1], offsets[1:])))
            end = spots[-1][0] if spots else states
            spots.append((end - offsets[-1], end))
            for index, (first, last) in enumerate(taken):
                for column, offset, size in layout.spans(index, first, last):
                    start = spots[-1][0] + offsets[index] + offset - first
                    order[start : start + size] = np.arange(column, column + size)
        # The workspace of the slabs that were cut: equal ones, narrower
        # than the budget allows unless the widest block is a multiple of
        # that, or those of whole rounds, which are narrower still.  The
        # rotation tile lies in its first part and is as tall as the widest
        # of them lets it be.
        width = max(last - first for taken in rounds for first, last in taken)
        self.slab_cut = "equal" if rounds == block_rounds(widths, budget) else "multiple"
        self.slab_columns, self.projection_columns = width, max(place[-1][1] for place in places)
        work = self._cut_capacity(rows, width, self.projection_columns, 1)
        overlap_width = self._overlap_width(states)
        # Under p2, the slabs of the overlap by the round after which each is formed.
        early = self._overlap_by_round(states, overlap_width, spots) if mode == "p2" else {}
        columns = filtered.take()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        def workspace(index, device):
            height, block = heights[index], columns[index]
            backing = self._slab_workspace(cp, device, work)
            inside = self._room(block) >= ends[index]
            if inside:
                row_block = self._view(cp, block, ends[index] - height * states, (height, states))
            else:
                row_block = self._block(cp, (height, states), tall)
            slabs, applied, leaving, arriving, resident = [], [], [], [], []
            for taken, place, (begin, end) in zip(rounds, places, spots):
                first, last = taken[index]
                # The slab of a round where the column block holds it, ...
                slabs.append(block[:, first:last])
                # ... H times it in the first half of the workspace, ...
                applied.append(self._view(cp, backing, 0, (rows, last - first)))
                # ... the slab on its way in the second half and, in the
                # same memory, the rows of this device of all slabs of the
                # round ...
                leaving.append(self._view(cp, backing, rows * width, (rows, last - first)))
                arriving.append(self._view(cp, backing, rows * width, (height, place[-1][1])))
                # ... and those rows where the row block holds them.
                resident.append(row_block[:, begin:end])
            return (
                row_block,
                # The rotation tile lies where H times a slab was, which is done with by then.
                self._view(cp, backing, 0, (min(height, rows * width // states), states)),
                # As the exchanges allocate it: no buffer where no column leaves the device,
                # and none where the pieces go as they lie (strided_exchange_requested).
                self._exchange_buffer(cp, device, chunk if widths[index] and rows > height and not strided else 0),
                slabs, applied, leaving, arriving, resident, inside,
            )

        with stage("subspace_ritz_projection_seconds"):
            started = perf_counter()
            row_basis, tiles, buffers, slabs, applied, leaving, arriving, resident, inside = zip(*self.map(workspace))
            self.seconds["to_rows"] += perf_counter() - started
            # Zero so far: the part of every device of the projection.  Row-major: the owner copies raw memory.
            pairs = self._timed("gram", lambda index, device: cp.zeros((2, states, states), dtype=cp.float64))
        self.separate_row_blocks += len(inside) - sum(inside)

        def apply(index, device, step):
            if slabs[index][step].shape[1]:
                self._operator(device).apply_into(slabs[index][step], applied[index][step])

        def leave(index, device, step):
            if slabs[index][step].shape[1]:
                self._copy(leaving[index][step], slabs[index][step], by_column)

        def project(index, device, step):
            block = row_basis[index]
            if not block.shape[0]:
                return
            begin, end = spots[step]
            # A row block's part of X.T (H X) is not symmetric, but the
            # parts are summed entry by entry and only the lower triangle
            # of the sum is read: the columns of this round and of those
            # before it, which lie from its first one onwards, suffice.
            pairs[index][1][begin:, begin:end] = block[:, begin:].T @ arriving[index][step]

        def overlap(index, device):
            if row_basis[index].shape[0]:
                pairs[index][0] = self._overlap(row_basis[index], overlap_width)

        def lift(index, device, step):
            if resident[index][step].size:
                self._copy(arriving[index][step], resident[index][step], by_column)

        def back():
            # The rows of a round leave the block before its columns are
            # written, which may lie in their place.
            for step in reversed(range(len(rounds))):
                self.map(lambda index, device: lift(index, device, step))
                self._to_columns(
                    [views[step] for views in arriving],
                    places[step],
                    edges,
                    targets=[views[step] for views in slabs],
                    buffers=buffers,
                )

        # The order in which the summed pair is factorized: that of the basis
        # for a rotation, that of handover_order for a hand-over
        # (PARSEC_CUPY_RITZ_HANDOVER).  ``mode`` is the pipeline of the rounds.
        handing, note = handover, None
        if handing != "rotation" and handing != "values" and halves is None and leading:
            # A CHEBFF cycle: the first filter block gets a polynomial of
            # its own, so its span must stay the leading one.
            if not np.array_equal(order[: int(leading)], np.arange(min(int(leading), order.size))):
                handing, note = "rotation", "first filter block not leading in row order"
        ordering = order
        if handing != "rotation":
            hand, band = handover_order(order, halves)
            # Row position -> place in the order of the factorization.
            hpos = np.empty_like(hand)
            hpos[hand] = np.arange(hand.size)
            # The pair as the rows and columns of ``hand``: what the basis
            # order is to the rotation, the inverse of ``hpos`` is here.
            ordering = hpos

        rounds_started = perf_counter()
        if mode == "off":
            for step in range(len(rounds)):
                with stage("subspace_ritz_hamiltonian_seconds"):
                    self._timed("apply", lambda index, device: apply(index, device, step))
                with stage("subspace_ritz_projection_seconds"):
                    started = perf_counter()
                    self.map(lambda index, device: leave(index, device, step))
                    self._to_rows(
                        [views[step] for views in leaving],
                        places[step],
                        edges,
                        keep=True,
                        targets=[views[step] for views in resident],
                        buffers=buffers,
                    )
                    self._to_rows(
                        [views[step] for views in applied],
                        places[step],
                        edges,
                        keep=True,
                        targets=[views[step] for views in arriving],
                        buffers=buffers,
                    )
                    self.seconds["to_rows"] += perf_counter() - started
                    self._timed("gram", lambda index, device: project(index, device, step))

            with stage("subspace_ritz_projection_seconds"):
                before = self.seconds["gram"]
                self._timed("gram", overlap)
                self.overlap_seconds += self.seconds["gram"] - before
                self.rounds_seconds += perf_counter() - rounds_started
                if on_device:
                    parts = pairs
                else:
                    parts = self._timed(
                        "gram", lambda index, device: np.asarray(cp.asnumpy(pairs[index]), dtype=np.float64)
                    )
                packed = self._summed(parts, on_device)
                del parts, pairs
                started = perf_counter()
                packed = self._in_basis_order(packed, ordering, on_device)
                self.seconds["gram"] += perf_counter() - started
        else:
            exchange = self._exchange_streams()
            # The events of every device: waits between its two streams and the clocks of the stages.
            clocks = self.map(lambda index, device: _RoundClock(cp, len(rounds)))

            def depart(index, device, step):
                stream = cp.cuda.get_current_stream()
                start, left = clocks[index].leave[step]
                start.record(stream)
                leave(index, device, step)
                # The exchange stream sends the slab from the workspace once this has passed.
                left.record(stream)

            def apply_departed(index, device, step):
                stream = cp.cuda.get_current_stream()
                start, done = clocks[index].apply[step]
                start.record(stream)
                if slabs[index][step].shape[1]:
                    # H times the copy that has left, with the strides of the slab: the rows that
                    # arrive meanwhile are written over the slab in the block.
                    self._operator(device).apply_into(leaving[index][step], applied[index][step])
                # The exchange stream sends H times the slab once this has passed.
                done.record(stream)

            def overlap_early(index, device, step):
                stream = cp.cuda.get_current_stream()
                start, end = clocks[index].overlap[step]
                start.record(stream)
                block = row_basis[index]
                if block.shape[0]:
                    for first, last in early.get(step, ()):
                        # The product that _lower_triangle_product forms for this slab, into the pair
                        # whose zeros it would have given above the slabs.
                        pairs[index][0][first:, first:last] = transposed_product(
                            cp, block[:, first:], block[:, first:last]
                        )
                end.record(stream)

            def project_timed(index, device, step):
                stream = cp.cuda.get_current_stream()
                start, end = clocks[index].project[step]
                start.record(stream)
                project(index, device, step)
                end.record(stream)

            with stage("subspace_ritz_projection_seconds"):
                try:
                    for step in range(len(rounds)):
                        self.map(lambda index, device: depart(index, device, step), synchronize=False)
                        self._to_rows(
                            [views[step] for views in leaving],
                            places[step],
                            edges,
                            keep=True,
                            targets=[views[step] for views in resident],
                            buffers=buffers,
                            streams=exchange,
                            after=[clock.leave[step][1] for clock in clocks],
                            marks=[clock.rows[step] for clock in clocks],
                            # Behind the pack, beside the copies of the slab.
                            between=lambda: self.map(
                                lambda index, device: apply_departed(index, device, step), synchronize=False
                            ),
                        )
                        self._to_rows(
                            [views[step] for views in applied],
                            places[step],
                            edges,
                            keep=True,
                            targets=[views[step] for views in arriving],
                            buffers=buffers,
                            streams=exchange,
                            after=[clock.apply[step][1] for clock in clocks],
                            marks=[clock.applied_rows[step] for clock in clocks],
                            # Behind the pack, beside the copies of H times the slab.
                            between=(
                                lambda: self.map(
                                    lambda index, device: overlap_early(index, device, step), synchronize=False
                                )
                            )
                            if early
                            else None,
                        )
                        # The rows of H times the slab have arrived: the host waited for every copy.
                        self.map(lambda index, device: project_timed(index, device, step), synchronize=False)
                    if early:
                        # Every compute stream has done what the rounds queued on it.
                        self._timed("gram", lambda index, device: None)
                    else:
                        before = self.seconds["gram"]
                        self._timed("gram", overlap)
                        self.overlap_seconds += self.seconds["gram"] - before
                except BaseException:
                    self._quiesce()
                    raise
                self.rounds_seconds += perf_counter() - rounds_started
                # Device seconds of the stages, summed over the rounds on every device: the most of a device.
                spent = self.map(lambda index, device: clocks[index].seconds(cp, bool(early)))
                del clocks
                for name in ("apply", "to_rows", "gram"):
                    self.seconds[name] += max(seconds[name] for seconds in spent)
                self.overlap_seconds += max(seconds["overlap"] for seconds in spent)
                if on_device:
                    parts = pairs
                else:
                    parts = self._timed(
                        "gram", lambda index, device: np.asarray(cp.asnumpy(pairs[index]), dtype=np.float64)
                    )
                packed = self._summed(parts, on_device)
                del parts, pairs
                started = perf_counter()
                packed = self._in_basis_order(packed, ordering, on_device)
                self.seconds["gram"] += perf_counter() - started

        try:
            if handing == "rotation":
                eigenvalues, coefficients, whitened = self._small_solve(packed, on_device, rows)
            else:
                solution = self._small_solve(
                    packed, on_device, rows, handover=handing, values_condition_limit=values_condition_limit)
                # Held apart, so that U can go as soon as it has been applied.
                from dataclasses import replace

                factor_h, solution = solution.factor, replace(solution, factor=None)
        except GeneralizedRitzStabilityError as error:
            del packed
            started = perf_counter()
            back()
            self.seconds["to_columns"] += perf_counter() - started
            # The workspace goes before the fallback gathers the basis on
            # the owner.  The columns are as they were filtered.
            del row_basis, tiles, buffers, slabs, applied, leaving, arriving, resident
            error.filtered = DistributedBasis(self, columns, layout)
            raise
        del packed

        if handing != "rotation":
            product = None
            with stage("subspace_ritz_handover_seconds"):
                if solution.mode != "values":
                    started = perf_counter()
                    # U of the order of the factorization on row positions:
                    # row p of a row block multiplies place hpos[p].
                    factor = self._in_row_order(factor_h, hpos, on_device)
                    del factor_h
                    output_slabs = handover_slabs(spots, band, handover_slab_columns())

                    def multiply(index, device):
                        block = row_basis[index]
                        if not block.shape[0]:
                            return None
                        if on_device:
                            local = self._from_owner(cp, factor, device)
                        else:
                            local = cp.asarray(factor, dtype=cp.float64)
                        # The whole slab workspace, which no round reads
                        # any more (the tile of the rotation is its start).
                        if tiles[index].size:
                            buffer = cp.ndarray((work,), dtype=cp.float64, memptr=tiles[index].data)
                        else:
                            buffer = cp.empty(int(block.shape[0]) * max(b - a for a, b in output_slabs), dtype=cp.float64)
                        return _triangular_in_place(block, local, buffer, output_slabs)

                    ran = [item for item in self.map(multiply) if item is not None]
                    product = ran[0] if ran else None
                    del factor
                    self.handover_slab_columns = max(b - a for a, b in output_slabs)
                    self.handover_product = product
                    self.seconds["handover"] += perf_counter() - started
                else:
                    del factor_h
                started = perf_counter()
                back()
                self.seconds["to_columns"] += perf_counter() - started
            coefficients = select = None
            if solution.mode == "triangular":
                # After the way back slot j holds the column of place
                # hpos[positions[j]]: Z keeps the order of the factorization,
                # and the record the row of Z of every slot, which spares a
                # permuted copy of Z on the owner.
                positions = np.empty_like(order)
                positions[order] = np.arange(order.size)
                select = hpos[positions]
                with cp.cuda.Device(self.owner):
                    coefficients = cp.asarray(solution.eigenvectors, dtype=cp.float64)
            self.passes += 1
            self.handover_band = band
            self.count_handover(solution.mode if solution.note is None else f"{solution.mode} ({solution.note})")
            return (
                np.asarray(solution.eigenvalues, dtype=np.float64),
                DistributedBasis(self, columns, layout),
                solution.whitened,
                HandoverStep(
                    mode=solution.mode, coefficients=coefficients, condition=solution.condition,
                    note=solution.note, band=band, product=product, rows=select,
                ),
            )

        with stage("subspace_ritz_rotation_seconds"):
            started = perf_counter()
            rotation = self._in_row_order(coefficients, order, on_device)

            def rotate(index, device):
                block = row_basis[index]
                if not block.shape[0]:
                    return
                if on_device:
                    device_coefficients = self._from_owner(cp, rotation, device)
                else:
                    device_coefficients = cp.asarray(rotation, dtype=cp.float64)
                _rotate_in_place(block, device_coefficients, tiles[index])

            self.map(rotate)
            self.seconds["rotate"] += perf_counter() - started
            started = perf_counter()
            back()
            self.seconds["to_columns"] += perf_counter() - started
        self.passes += 1
        if handover != "rotation":
            # A hand-over was asked for and the step rotated (a CHEBFF cycle
            # whose first filter block is not leading in row order).
            self.count_handover(f"rotation ({note})")
            return eigenvalues, DistributedBasis(self, columns, layout), whitened, HandoverStep("rotation", note=note)
        return eigenvalues, DistributedBasis(self, columns, layout), whitened

    def orthonormal_ritz(self, operator: Any, filtered: DistributedBasis, generator):
        """Robust fallback: gather on the owner, QR, ordinary Rayleigh--Ritz."""

        cp, _ = require_cupy()
        layout = filtered.layout
        try:
            full = self.gather(filtered)
        except cp.cuda.memory.OutOfMemoryError as error:
            raise RuntimeError(
                "the filtered basis failed the generalized-Ritz stability audit and is "
                "too large to orthonormalize on one device"
            ) from error
        filtered.take()
        # A unit of irreducible representations keeps the gathered basis in their range (columns drawn for
        # dependent ones projected back, irrep_projection.orthonormal_in_unit).
        basis = orthonormal_in_unit(operator, orthonormalize_complete_subspace(full, rng=generator), generator)
        del full
        result = rayleigh_ritz(operator, basis, compute_residuals=False)
        del basis
        return (
            cp.asnumpy(result.eigenvalues),
            self.scatter(result.wavefunctions, layout),
            cp.asnumpy(result.projected_hamiltonian),
        )


class _RoundClock:
    """The events of the pipelined rounds of one device (:meth:`SectorDeviceGroup._ritz_one_block`).

    Two per stage and round, recorded before and after the stage on the
    stream that runs it: the leave, the apply, the slabs of the overlap and
    the projection on the compute stream, the two conversions to the rows on
    the exchange stream, each from behind its wait to its last copy.  The
    end of the leave is also what the exchange stream waits for before it
    sends the slab, and the end of the apply what it waits for before it
    sends ``H`` times the slab.  Twelve events per round, created with the
    step and never recorded twice.
    """

    STAGES = ("leave", "apply", "rows", "applied_rows", "overlap", "project")

    def __init__(self, cp, rounds: int) -> None:
        for name in self.STAGES:
            setattr(self, name, [(cp.cuda.Event(), cp.cuda.Event()) for _ in range(rounds)])

    def seconds(self, cp, overlap: bool) -> dict:
        """The seconds of the stages over all rounds, once every event has completed.

        ``to_rows`` holds the leave and both conversions, ``gram`` the
        projection and, where the rounds formed them (``overlap``), the
        slabs of the overlap, which ``overlap`` holds alone.
        """

        def spent(name):
            return 1e-3 * sum(float(cp.cuda.get_elapsed_time(start, end)) for start, end in getattr(self, name))

        early = spent("overlap") if overlap else 0.0
        return dict(
            apply=spent("apply"),
            to_rows=spent("leave") + spent("rows") + spent("applied_rows"),
            gram=spent("project") + early,
            overlap=early,
        )


class _NoStage:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


def _devices_can_filter(operator: Any) -> bool:
    """Whether every device of a group can filter columns of ``operator``.

    The other devices get replicas with the stencil of the owner in its
    layout, slot-major or the affine tiles it packed
    (:class:`DistributedFilter`), and all of them filter with CUDA graphs,
    which ask of an operator what :func:`filter_graph.graph_filter` does:
    the stencil-major kernels, and the fused projector kernels where there
    are projectors.
    """

    stencil = getattr(operator, "compact_finite_difference", None)
    if not isinstance(stencil, CuPyStencilMajorFiniteDifference):
        return False
    return not operator.projector_count or bool(
        operator.fused_projector_scatter and operator.custom_projector_projection is not None
    )


def shared_basis_devices(operator: Any, columns: int | None = None) -> tuple[int, ...] | None:
    """Return the devices that are to hold the basis of ``operator`` jointly.

    ``None`` leaves the basis on one device: the policy is off, or the
    operator was given no group of at least two devices.  ``auto`` also
    leaves it there if the devices cannot filter it (see
    :func:`_devices_can_filter`), if a basis of its ``columns`` states is to
    be orthonormalized (:func:`rayleigh_ritz.generalized_ritz_requested`
    declines; a shared basis is always solved in its filtered form), or if
    its blocks do not fit the current (owner) device.  The owner-centred
    route is used then, which with ``PARSEC_CUPY_STREAMING_RITZ=auto`` keeps
    a single array there.  The blocks are counted with what another object
    keeps on a device of the group (:func:`resident_bytes_of`).
    """

    policy = distributed_state_policy()
    if policy == "off":
        return None
    devices = getattr(operator, "distributed_filter_devices", None)
    if devices is None or len(devices) < 2:
        return None
    devices = tuple(int(device) for device in devices)
    if policy == "auto" and (
        not _devices_can_filter(operator)
        or (
            columns is not None
            and not (
                generalized_ritz_requested(ritz_route_rows(operator, int(operator.shape[0])), columns)
                and shared_basis_fits(
                    int(operator.shape[0]),
                    columns,
                    len(devices),
                    reserved=max(
                        (resident_bytes_of(operator).get(device, 0) for device in devices),
                        default=0,
                    ),
                )
            )
        )
    ):
        return None
    return devices


def sector_device_group(operator: Any, columns: int | None = None) -> SectorDeviceGroup | None:
    """Return the operator's device group when its basis is to be shared.

    :func:`shared_basis_devices` decides that.  An operator whose sector the
    ranks of an MPI run share (:mod:`mpi_shared_basis`) returns their group.
    """

    shared = getattr(operator, "_mpi_shared_group", None)
    if shared is not None:
        return shared
    devices = shared_basis_devices(operator, columns)
    if devices is None:
        return None
    group = getattr(operator, "_sector_device_group", None)
    if group is None or group.devices != devices:
        group = SectorDeviceGroup(operator, devices)
        operator._sector_device_group = group
    return group


def _ritz_result(cp, eigenvalues, basis, whitened) -> DeviceRayleighRitzResult:
    return DeviceRayleighRitzResult(
        eigenvalues=eigenvalues,
        wavefunctions=basis,
        applied_wavefunctions=None,
        projected_hamiltonian=cp.asarray(whitened, dtype=cp.float64),
        residual_norms=None,
        workspace=None,
        algorithm=_ALGORITHM,
    )


def run_distributed_chebff(
    operator: Any,
    wanted_states: int,
    *,
    settings: ChebFFSettings = ChebFFSettings(),
    spectral_bound: LanczosBoundResult | None = None,
    group: SectorDeviceGroup,
    handover: str = "rotation",
    start_columns: Any = None,
    atomic_start: bool = True,
) -> DeviceChebFFResult:
    """:func:`_run_distributed_chebff`, again from random vectors (``atomic_start=False``, bit for bit) where the
    devices of one process hold the basis and the check of :func:`chebff.run_chebff` refuses its atomic start."""

    from parsec_python.Eigensolvers.atomic_start import AtomicStartWorse

    from .chebff import atomic_fallback

    options = dict(settings=settings, spectral_bound=spectral_bound, group=group, handover=handover,
                   start_columns=start_columns)
    reason = None
    try:
        return _run_distributed_chebff(operator, wanted_states, atomic_start=atomic_start, **options)
    except AtomicStartWorse as error:
        reason = str(error)
    # (outside the handler: its traceback would keep the arrays of the refused start)
    atomic_fallback(operator, reason)
    return _run_distributed_chebff(operator, wanted_states, atomic_start=False, **options)


def _run_distributed_chebff(
    operator: Any,
    wanted_states: int,
    *,
    settings: ChebFFSettings = ChebFFSettings(),
    spectral_bound: LanczosBoundResult | None = None,
    group: SectorDeviceGroup,
    handover: str = "rotation",
    start_columns: Any = None,
    atomic_start: bool = True,
) -> DeviceChebFFResult:
    """CHEBFF first solve with the trial basis spread over ``group``.

    Bounds, cycle count, degrees, sigma carry and the random stream are those
    of :func:`chebff.run_chebff`.  Every cycle uses the generalized Ritz
    solve; a failed stability audit falls back to QR on the owner.
    ``handover="triangular"`` gives the cycles the modes of
    :func:`chebff.first_solve_modes` (:meth:`SectorDeviceGroup.ritz_handover`).
    ``start_columns``, for a sector that grows during the SCF
    (:mod:`sector_growth`), replaces the leading columns of the trial basis.
    ``atomic_start`` (the first solve of a solver): the operator's pseudo-atomic
    start where ``PARSEC_ATOMIC_START`` asks for one (:mod:`atomic_start`).
    """

    cp, _ = require_cupy()
    dimension = int(operator.shape[0])
    wanted_states = int(wanted_states)
    if not 1 <= wanted_states <= dimension:
        raise ValueError("wanted_states is outside the operator dimension")
    blocks = uniform_filter_blocks(wanted_states, settings.block_size, settings.polynomial_degree)
    basis_generator = LapackRandom(settings.basis_seed)
    layout = group.column_layout(blocks)
    atomic = None
    # (a growth of a first solve from the start: the start of the larger count, else the columns kept for it)
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    if atomic_start and (start_columns is None or regrow):
        # PARSEC_ATOMIC_START: the trial basis from the pseudo-atomic orbitals where they fill it
        # (Eigensolvers/atomic_start.py), without PARSEC's random stream: the devices of one process, or the MPI
        # ranks of a shared basis, one device each, which take it only where every rank has one, with the Ritz values
        # of the owner (a nested basis starts from random vectors, as before).
        from parsec_python.Eigensolvers.atomic_start import atomic_start_shared

        from .atomic_start import atomic_basis, group_atomic_start, shared_atomic_start

        if not atomic_start_shared():
            if isinstance(group, SectorDeviceGroup):
                # (auto: the start of the group where the gate decided that this sector takes one,
                # PARSEC_ATOMIC_START_DEVICE_GROUPS; None under its off, as before)
                from .group_start import gated_group_start

                atomic = gated_group_start(group, operator, wanted_states)
        elif isinstance(group, SectorDeviceGroup):
            # (its Ritz step spread over the devices of the group)
            atomic = group_atomic_start(group, operator, wanted_states)
        elif type(group).__name__ == "MPIShardGroup":
            atomic = shared_atomic_start(group, operator, wanted_states)
    if regrow and atomic is None and start_columns is None:
        from .chebff import atomic_growth_random

        atomic_growth_random(operator)
    # (a start of fewer columns than the basis: they lead the random columns, and the solve runs as from random, as
    # chebff.run_chebff does on one device; PARSEC_ATOMIC_START_DEVICE_GROUPS)
    partial = atomic if atomic is not None and getattr(atomic, "partial", False) else None
    if partial is not None:
        atomic = None
        partial_stats = getattr(operator, "timing_stats", None)
        if partial_stats is not None and hasattr(partial_stats, "atomic_start_partial"):
            partial_stats.atomic_start_partial += 1
    if atomic is not None:
        start_columns = None
        basis = atomic_basis(group, layout, dimension, atomic, settings.random_seed)
        # (the start's arrays and the chunks of its columns back to the devices before the filter allocates)
        atomic.release()
    else:
        basis = group.random_basis(basis_generator, dimension, layout)
    partial_seeded = partial is not None
    if partial is not None:
        from .group_start import write_partial_start

        write_partial_start(basis, partial, settings.random_seed)
        partial.release()
    del partial
    if start_columns is not None:
        group.fill_leading(basis, start_columns)
    stats = getattr(operator, "timing_stats", None)
    from .lapack_random import device_random_requested

    if stats is not None and device_random_requested():
        stats.initial_random_device_values += dimension * wanted_states

    if spectral_bound is None:
        rule, steps = bound_request(settings)
        bound = lanczos_upper_bound(
            operator, steps=steps, rng=np.random.default_rng(settings.random_seed), rule=rule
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

    # (the check of chebff.run_chebff where the devices of one process hold the basis; the ranks of a shared basis
    # keep their start)
    checked = filled and isinstance(group, SectorDeviceGroup)
    start_values = previous_values
    if filled:
        # The Ritz values of the atomic start, which fills the basis, set the first window as a cycle's would.
        smallest_ritz = float(atomic.values[0])
        lower_bound, upper_bound = _updated_filter_bounds(
            lower_bound, upper_bound, smallest_ritz, float(atomic.values[-1])
        )
        refusal = (atomic_start_worse(start_values, float(bound.lower_bound), lower_bound, upper_bound)
                   if checked else None)
        if refusal is not None:
            del basis, atomic
            raise AtomicStartWorse(refusal)
    del atomic
    # PARSEC_ATOMIC_START_CYCLES: fewer cycles where the atomic start fills the basis, one more of the input's while
    # its values still move (atomic_values_moving); the triangular hand-over plans its cycles ahead and keeps the
    # input's

    extendable = filled and handover == "rotation"
    filter_cycles = atomic_first_cycles(settings.filter_cycles, extendable)
    records: list[ChebFFCycle] = []
    host_eigenvalues = whitened = None
    modes = first_solve_modes(handover, filter_cycles)
    handover_cycles: list[dict] = []

    cycle_number = 0
    while cycle_number < filter_cycles:
        cycle_number += 1
        lower_in, upper_in = lower_bound, upper_bound
        asked = modes[cycle_number - 1] if cycle_number <= len(modes) else "rotation"
        step = None
        with device_stage(operator, "initial_filter_seconds"):
            filtered = group.filter(
                basis, blocks, lower_bound, upper_bound, smallest_ritz,
                settings.reset_recurrence_per_block,
            )
        basis = None
        try:
            with device_stage(operator, "initial_projection_seconds"):
                if asked == "rotation":
                    host_eigenvalues, basis, whitened = group.ritz(operator, filtered, stages=False)
                else:
                    host_eigenvalues, basis, whitened, step = group.ritz_handover(
                        operator, filtered, stages=False, handover=asked, halves=None,
                        leading=settings.block_size,
                        values_condition_limit=first_cycle_condition_limit() if asked == "values" else 0.0,
                    )
        except GeneralizedRitzStabilityError as error:
            filtered = error.filtered
        if basis is None:
            # Outside the handler: its traceback would keep the arrays of the
            # failed solve on the owner while the basis is gathered there.
            with device_stage(operator, "initial_orthogonalization_seconds"):
                host_eigenvalues, basis, whitened = group.orthonormal_ritz(
                    operator, filtered, basis_generator
                )
            step = HandoverStep("rotation", note="QR fallback")
        del filtered
        if handover != "rotation":
            if asked == "rotation" and step is None:
                group.count_handover("rotation (last cycle)")
                step = HandoverStep("rotation", note="last cycle")
            handover_cycles.append(step.summary())
        if host_eigenvalues.shape != (wanted_states,):
            raise RuntimeError("Rayleigh--Ritz changed the working state count")
        if extendable:
            if cycle_number == filter_cycles < settings.filter_cycles:
                if atomic_values_moving(previous_values, host_eigenvalues):
                    filter_cycles += 1
            previous_values = np.asarray(host_eigenvalues, dtype=np.float64).copy()
        smallest_ritz = float(host_eigenvalues[0])
        largest_ritz = float(host_eigenvalues[-1])
        lower_bound, upper_bound = _updated_filter_bounds(
            lower_bound, upper_bound, smallest_ritz, largest_ritz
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

    if checked:
        refusal = atomic_start_worse(start_values, float(bound.lower_bound), lower_bound, upper_bound,
                                     np.asarray(host_eigenvalues, dtype=np.float64))
        if refusal is not None:
            del basis, whitened
            raise AtomicStartWorse(refusal)
    eigenvalues = cp.asarray(host_eigenvalues, dtype=cp.float64)
    state = DeviceChebFFState(
        operator_dimension=dimension,
        wanted_states=wanted_states,
        eigenvalues=eigenvalues,
        vectors=basis,
        filter_lower_bound=lower_bound,
        spectral_upper_bound=upper_bound,
        smallest_ritz_value=smallest_ritz,
    )
    return DeviceChebFFResult(
        eigenvalues=eigenvalues,
        vectors=basis,
        state=state,
        lanczos_bound=bound,
        cycles=tuple(records),
        last_rayleigh_ritz=_ritz_result(cp, eigenvalues, basis, whitened),
        handover_cycles=tuple(handover_cycles),
        atomic_filled=filled or partial_seeded,
    )


def run_distributed_subspace(
    operator: Any,
    state: DeviceSubspaceState,
    *,
    settings: SubspaceSettings = SubspaceSettings(),
    compute_residuals: bool = False,
    spectral_bound: LanczosBoundResult | None = None,
    consume_state: bool = True,
    group: SectorDeviceGroup,
    handover: str = "rotation",
) -> DeviceSubspaceResult:
    """One later-SCF filter and Ritz pass on a :class:`DistributedBasis`.

    Bounds, degree adaptation and block layout are those of
    :func:`subspace.run_subspace_filter`.  The saved basis is always consumed.
    ``handover="triangular"`` hands over ``X L^-T`` with the lower half of
    the degree split kept apart (:meth:`SectorDeviceGroup.ritz_handover`);
    a pending trim of a hand-over is carried out as in
    :func:`subspace.run_subspace_filter`.
    """

    if compute_residuals:
        raise ValueError("distributed sector states do not form Ritz residuals")
    if not isinstance(state.vectors, DistributedBasis):
        raise TypeError("saved vectors are not a distributed basis")
    cp, _ = require_cupy()
    if state.handover is not None and state.handover.rotated:
        state = as_ritz_state(state)
    pending = None if state.handover is None else state.handover.pending_count
    # The filter overwrites the basis that they describe.
    release_coefficients(state.handover)
    mode = "triangular" if handover == "triangular" and pending is None else "rotation"
    _validate_state(operator, state)
    generator = np.random.default_rng(settings.random_seed + state.filters_completed)
    rule, steps = bound_request(settings)
    with device_stage(operator, "subspace_bound_seconds"):
        bound = (
            lanczos_upper_bound(operator, steps=steps, rng=generator, rule=rule)
            if spectral_bound is None
            else spectral_bound
        )
    # The lower-bound rule of subspace.run_subspace_filter (Smart_Subspace).
    lower_bound, upper_bound = subspace_filter_bounds(
        settings.lower_bound_rule,
        float(state.eigenvalues.max().item()),
        state.filter_lower_bound,
        state.first_filter,
        bound,
    )
    degree = filter_degree(settings, state, lower_bound, upper_bound)
    # PARSEC's split, or the degrees of the Ritz values (PARSEC_FILTER_DEGREE_PLAN=rate).
    blocks = later_filter_blocks(
        settings, state.eigenvalues, lower_bound, upper_bound, degree, state.working_states,
        ritz_columns=state.handover is None, first_pass=state.first_filter,
    )
    with device_stage(operator, "subspace_filter_seconds"):
        filtered = group.filter(
            state.vectors, blocks, lower_bound, upper_bound, lower_bound,
            settings.reset_recurrence_per_block,
        )
    generalized_ritz_failed = state.generalized_ritz_failed
    host_eigenvalues = basis = whitened = None
    step, note = None, None
    if not generalized_ritz_failed:
        try:
            with device_stage(operator, "subspace_ritz_seconds"):
                if mode == "rotation":
                    host_eigenvalues, basis, whitened = group.ritz(operator, filtered, stages=True)
                else:
                    # The lower half of the degree split of the next filter.
                    halves = (
                        sum(b.stop - b.start for b in blocks if b.degree == degree - settings.degree_delta)
                        if settings.degree_delta
                        else None
                    )
                    host_eigenvalues, basis, whitened, step = group.ritz_handover(
                        operator, filtered, stages=True, handover=mode, halves=halves)
        except GeneralizedRitzStabilityError as error:
            generalized_ritz_failed = True
            filtered = error.filtered
            note = "QR fallback"
    else:
        note = "QR route"
    if basis is None:
        with device_stage(operator, "subspace_orthogonalization_seconds"):
            host_eigenvalues, basis, whitened = group.orthonormal_ritz(operator, filtered, generator)
    del filtered
    if host_eigenvalues.shape != (state.working_states,):
        raise RuntimeError("Rayleigh--Ritz changed the working state count")
    eigenvalues = cp.asarray(host_eigenvalues, dtype=cp.float64)
    record = None
    if step is not None and step.mode == "triangular":
        record = RitzHandover(step.coefficients, group.owner, state.working_states, rows=step.rows)
    working = state.working_states
    if pending is not None:
        # The trim that the hand-over before deferred, on Ritz vectors.
        working = int(pending)
        eigenvalues, basis = eigenvalues[:working], basis[:, :working]
    handover_pass = None
    if handover != "rotation" or pending is not None:
        if step is None:
            note = note or ("deferred trim" if pending is not None else None)
            step = HandoverStep("rotation", note=note)
            if handover != "rotation":
                group.count_handover(f"rotation ({note})" if note else "rotation")
        handover_pass = dict(step.summary(), deferred_trim=pending)
    next_state = DeviceSubspaceState(
        operator_dimension=state.operator_dimension,
        working_states=working,
        eigenvalues=eigenvalues,
        vectors=basis,
        filter_lower_bound=lower_bound,
        first_filter=False,
        filters_completed=state.filters_completed + 1,
        ritz_workspace=None,
        generalized_ritz_failed=generalized_ritz_failed,
        handover=record,
    )
    return DeviceSubspaceResult(
        eigenvalues=eigenvalues,
        vectors=basis,
        residual_norms=None,
        state=next_state,
        lanczos_bound=bound,
        polynomial_degree_used=degree,
        filter_blocks=blocks,
        rayleigh_ritz=_ritz_result(cp, eigenvalues, basis, whitened),
        handover_pass=handover_pass,
    )


__all__ = [
    "ColumnLayout",
    "DistributedBasis",
    "SectorDeviceGroup",
    "distributed_state_policy",
    "interleaved_layout_requested",
    "interleaved_ranges",
    "exchange_chunk_bytes",
    "exchange_chunk_limit",
    "exchange_chunks",
    "followed_slabs",
    "concurrent_exchange_requested",
    "paired_exchange_requested",
    "keeps_column_ranges",
    "column_copies_requested",
    "tall_blocks_per_device",
    "condition_helper_bytes",
    "condition_helper_policy",
    "equal_slabs_requested",
    "shared_pool_release_requested",
    "pair_slab_bytes",
    "overlap_slab_width",
    "wider_slabs_fit",
    "slab_columns",
    "slab_workspace",
    "block_rounds",
    "projection_slabs",
    "resident_bytes_of",
    "shared_basis_devices",
    "shared_basis_fits",
    "shared_block_bytes",
    "run_distributed_chebff",
    "run_distributed_subspace",
    "sector_device_group",
]
