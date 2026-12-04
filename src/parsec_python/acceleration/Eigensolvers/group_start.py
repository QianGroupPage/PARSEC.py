"""The pseudo-atomic start of a sector whose basis several GPUs of one process share.

``PARSEC_ATOMIC_START_DEVICE_GROUPS``.

Under ``PARSEC_ATOMIC_START=auto`` one process forms the atomic starts of all its sectors before their first CHEBFF
solve and checks their levels together for an open shell (:func:`.atomic_start.gate_sector_starts`), each on the
first GPU of the sector's group.  Before this switch only a sector whose basis lies on one GPU took the start the gate
had formed for it: a sector whose basis the GPUs of the process share (the device pool of
``PARSEC_SECTOR_DEVICE_POOL``, or a group of several GPUs for each of fewer sectors than GPUs) dropped it and drew
PARSEC's random stream instead (on the host unless ``PARSEC_CUPY_DEVICE_RANDOM=1``), so that ``main.py`` on four GPUs
paid for the start and for the random vectors, ran every cycle of the input's first solve, and followed another SCF
path than on one GPU (the Fortran comparison inputs of the nanodiamonds, first solve of two cycles of degree 15: 41
and 24 SCF steps for C459H204 and C795H300 on four A100 against 12 and 12 on one).

``auto`` (the default): such a sector takes the start that the gate formed for it, as a sector on one GPU does
(:func:`gated_group_start`, :func:`.atomic_start.operator_atomic_start` on the first GPU of the group): the first GPU
forms the columns ``B C`` of the trial basis and copies those of the other GPUs to them
(``DeviceAtomicStart.write_into``, whose copies the events of both devices order); a start of fewer columns than the
basis leads its random columns (:func:`write_partial_start`).  The gate's open-shell test and its floor of the size
decide for these sectors as for the others, so a run takes the starts it takes on one GPU, and the trial basis is that
of one GPU; the cycles and the Ritz steps of the shared basis differ from those of one GPU by the order of their sums.
``group``: such a sector takes the start of its group where the gate decided that it takes one
(:func:`.atomic_start.group_atomic_start`, the start of ``PARSEC_ATOMIC_START=on``: a Ritz step of its own spread
over the GPUs of the group; a start of fewer pairs than the basis where that step keeps as many as the gate's).
``off``: the random start of such a sector, as before, bit for bit.
``PARSEC_ATOMIC_START=on`` keeps its own start of a shared basis (:func:`.atomic_start.group_atomic_start`, without
the gate) and ``off`` none; the MPI runner, whose ranks are not gated, is not concerned.  An unknown value is an
error at the preparation (:func:`.atomic_start.atomic_start_source`).
"""

from __future__ import annotations

import os
from typing import Any

SWITCH = "PARSEC_ATOMIC_START_DEVICE_GROUPS"
DEFAULT = "auto"
_VALUES = ("auto", "group", "off")


def device_group_start_setting() -> str:
    """``PARSEC_ATOMIC_START_DEVICE_GROUPS``: ``auto`` (default), ``group`` or ``off`` (the module text)."""

    value = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if value not in _VALUES:
        raise ValueError(f"{SWITCH} must be auto, group or off, not {value!r}")
    return value


def device_group_start_requested() -> bool:
    """Whether a sector whose basis the GPUs of one process share takes a start where the gate decided that it takes
    one (``PARSEC_ATOMIC_START=auto`` and this switch ``auto`` or ``group``)."""

    from parsec_python.Eigensolvers.atomic_start import atomic_start_setting

    return atomic_start_setting() == "auto" and device_group_start_setting() != "off"


def gated_group_start(group: Any, operator: Any, wanted: int):
    """The start of the sector of ``operator`` (the operator of the first GPU of ``group``, a
    :class:`.distributed_state.SectorDeviceGroup`) where :func:`.atomic_start.gate_sector_starts` decided that it
    takes one; ``None`` where this switch or ``PARSEC_ATOMIC_START=auto`` does not ask for it, or where the gate kept
    the random start (an open shell, a unit whose levels it could not know, no room for the start) or did not decide
    the sector (the CHEBFF fallback of a CHEBDAV first solve).

    ``auto``: the start that the gate staged for the sector, on the first GPU of the group
    (:func:`.atomic_start.operator_atomic_start`, as for a basis on one GPU: the staged start of a growth of the first
    solve too, and a start of fewer columns than ``wanted`` marked ``partial``).  ``group``: the start of
    ``PARSEC_ATOMIC_START=on`` for a basis of a group (:func:`.atomic_start.group_atomic_start`), for ``wanted``
    columns or, for a growth of the first solve, the larger count; where the functions of the sector give fewer pairs
    than ``wanted``, a start of those (``partial``) where the Ritz step of the group keeps as many pairs as the gate's
    (random vectors otherwise)."""

    if not device_group_start_requested():
        return None
    from ..backends.cupy import require_cupy

    if device_group_start_setting() == "auto":
        from .atomic_start import operator_atomic_start

        cp, _ = require_cupy()
        with cp.cuda.Device(int(group.owner)):
            return operator_atomic_start(operator, int(wanted))
    source = getattr(operator, "atomic_start", None)
    if source is None or getattr(operator, "atomic_start_blocked", False):
        return None
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    decided = getattr(source, "regrown" if regrow else "gated", None)
    if not callable(decided):
        return None
    found, staged = decided()
    if not found or staged is None:
        return None
    from .atomic_start import group_atomic_start

    wanted = int(wanted)
    held = int(getattr(staged, "count", wanted))
    if not regrow and 0 < held < wanted:
        # fewer pairs than the basis, as on one GPU (operator_atomic_start): they lead its random columns
        start = group_atomic_start(group, operator, held)
        if start is not None:
            start.partial = True
        return start
    return group_atomic_start(group, operator, wanted)


def write_partial_start(basis: Any, start: Any, seed: int) -> None:
    """Write the ``start.count`` columns of a partial start into the leading columns of ``basis`` (a
    :class:`.distributed_state.DistributedBasis` of random columns), as :func:`.chebff.run_chebff` writes them into the
    leading columns of a basis on one GPU (``DeviceAtomicStart.write_into``: from the copy of the start on the GPU of
    a block where it has one, else formed on the GPU of the start and copied)."""

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    count = int(start.count)
    for index, block in enumerate(basis.blocks):
        for column, offset, width in basis.layout.spans(index):
            held = max(0, min(column + width, count) - column)
            if held:
                start.write_into(block[:, offset : offset + held], column, seed)
        with cp.cuda.Device(int(block.device.id)):
            cp.cuda.get_current_stream().synchronize()
