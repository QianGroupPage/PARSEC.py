"""Whether one process with several GPUs solves its sectors as tasks or in the device pool.

``PARSEC_CUPY_SECTOR_POOL_MIN_GAIN``.

One process (``main.py``) places its sectors by their cost (``PARSEC_CUPY_SECTOR_PLACEMENT=size``,
:func:`.symmetry.process_sector_device_groups`): disjoint groups of GPUs, each sector whole on its GPU where there are
at least as many sectors as GPUs (the sectors as tasks), or the device pool of ``PARSEC_SECTOR_DEVICE_POOL``, every
sector spread over all the GPUs and the sectors solved one after another.  The pool divides the work evenly; it pays
for it with the exchanges and synchronizations of a shared basis in every step of every sector.  Before this switch
one process took the pool wherever it lowered the fullest GPU by more than 5 % (and the mean sector gave every GPU at
least ``PARSEC_CUPY_SECTOR_POOL_MIN_BYTES``): the four weighted sectors of a Td nanodiamond, whose first state counts
differ (476, 394, 394, 476 for C795H300), took it for a gain of 8.6 %.

The rule here, ``auto`` (the default): the sectors as tasks wherever the disjoint groups fit the memory of the GPUs
(:func:`disjoint_groups_fit`), the pool only where they do not.  The pool spreads the work evenly but pays the
exchanges of a shared basis in every step, and the gate of its first solve forms the pseudo-atomic starts of its
sectors on one GPU after another; disjoint groups form them on every GPU at once.  One process on four A100, first
solves from the pseudo-atomic start in both (in the pool the start of the group,
``PARSEC_ATOMIC_START_DEVICE_GROUPS=group``), kernel cache warm, program seconds, the pool against disjoint groups: the four Td sectors of the nanodiamonds (a gain of the pool of 8.6 %) C795H300 6.5-6.7 against
4.6 s, C1213H412 9.6 against 6.7 s; diamond at the Gamma point with five sectors (a gain of 3/8) 7^3 (91.6 MiB of
basis per GPU per sector in the pool) 7.2 against 5.75-6.0 s, 9^3 (410 MiB) 15.6-16.0 against 14.1-14.3 s, 11^3
(1361 MiB) 34.1-34.5 against 31.5-31.6 s (the later steps 1.79 against 2.05 s each, the first 14.0 against 8.8 s;
the fullest GPU 16.4 against 17.5 GiB).  A number from 0 to 1: the pool
where it saves at least that share of the fullest GPU of the disjoint groups (``1 - pooled / fullest``,
``experimental/mpi_scf._pool_gain``, as ``PARSEC_MPI_SECTOR_POOL_MIN_GAIN`` asks of a rank of the runner), or where
the disjoint groups do not fit; ``0.05`` (or less) restores the placement of before, bit for bit (the memory rule of
the pool itself asks for 5 %).  The choice changes where the bases lie and so the order of the sums of the Ritz steps
and of the density (round-off), and which first solve a sector takes; the states are those of the same sectors.
Another value is refused at the preparation.
"""

from __future__ import annotations

import os
from typing import Any

GAIN_SWITCH = "PARSEC_CUPY_SECTOR_POOL_MIN_GAIN"


def process_pool_min_gain() -> float | str:
    """``PARSEC_CUPY_SECTOR_POOL_MIN_GAIN`` (the module text): ``auto`` (default) or a number from 0 to 1."""

    raw = os.environ.get(GAIN_SWITCH, "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{GAIN_SWITCH} must be auto or a number from 0 to 1, not {raw!r}") from error
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{GAIN_SWITCH} must be auto or a number from 0 to 1, not {raw!r}")
    return value


def _device_bytes(devices) -> int | None:
    """The memory of the smallest of ``devices``, ``None`` where CUDA cannot say."""

    try:
        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        totals = []
        for device in devices:
            with cp.cuda.Device(int(device)):
                totals.append(int(cp.cuda.runtime.memGetInfo()[1]))
    except Exception:  # noqa: BLE001 - no device to ask: the pool of before
        return None
    return min(totals) if totals else None


def disjoint_groups_fit(costs, groups, devices, *, channels: int = 1, device_bytes: int | None = None) -> bool:
    """Whether the disjoint ``groups`` of the sectors (``{sector: devices}``) fit the memory of the GPUs.

    ``costs`` are those of :func:`.symmetry.sector_placement_costs` with a filter plan (rows times the first state
    count of each sector), FP64 values once per spin channel (``channels``).  A GPU holds the bases of the sectors of
    its groups (a group of several GPUs divides its sector over them) and, while a sector is solved, one more array of
    the largest of them (the filtered block of the first solve beside its basis, as
    :func:`.symmetry.units_fit_whole` counts); that must stay within the share :func:`.symmetry.sector_margin_budget`
    of the smallest GPU (``device_bytes``, else ``cudaMemGetInfo`` of each).  A lower limit of what the GPUs hold
    (operators, potentials and the Hartree solver are left out), so a run that this test fits may still need the
    pool: the margin of the counts is cut for memory there (``PARSEC_CUPY_SECTOR_MARGIN=auto``) as before.
    """

    from .symmetry import sector_margin_budget

    devices = tuple(int(device) for device in devices)
    if not devices:
        return False
    loads = {device: 0.0 for device in devices}
    largest = {device: 0.0 for device in devices}
    for sector, group in groups.items():
        group = tuple(int(device) for device in group)
        share = 8.0 * float(channels) * float(costs[int(sector)]) / len(group)
        for device in group:
            loads[device] += share
            largest[device] = max(largest[device], share)
    if device_bytes is None:
        device_bytes = _device_bytes(devices)
        if device_bytes is None:
            return False
    limit = sector_margin_budget() * float(device_bytes)
    return all(loads[device] + largest[device] <= limit for device in devices)


def keep_disjoint_groups(costs, devices, disjoint, *, channels: int = 1, device_bytes: int | None = None,
                         notes: list | None = None) -> bool:
    """Whether one process keeps the ``disjoint`` groups instead of the device pool that the memory rule chose: under
    ``auto`` wherever they fit (:func:`disjoint_groups_fit`), under a number where the pool saves less than that share
    of the fullest GPU and they fit.  ``notes`` receives the reason."""

    setting = process_pool_min_gain()
    gain = least = None
    if setting != "auto":
        from ..experimental.mpi_scf import _pool_gain

        least = float(setting)
        owned = tuple(sorted(int(sector) for sector in disjoint))
        gain = _pool_gain(owned, costs, tuple(int(device) for device in devices))
        # (a gain of exactly a quarter, three sectors on four GPUs or five, is no less than 0.25 in floating point)
        if gain >= least - 1e-9:
            return False
    fits = disjoint_groups_fit(costs, disjoint, devices, channels=channels, device_bytes=device_bytes)
    if notes is not None:
        reason = (f"{GAIN_SWITCH}=auto: the sectors as tasks where they fit" if setting == "auto" else
                  f"the device pool would save {100.0 * gain:.1f} % of the fullest GPU, below {GAIN_SWITCH} = "
                  f"{100.0 * least:g} %")
        notes.append(f"{reason}: " + ("disjoint groups" if fits else
                                       "the pool, since the disjoint groups do not fit the GPUs"))
    return fits
