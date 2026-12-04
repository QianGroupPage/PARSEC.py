"""Run a complete production SCF with persistent MPI symmetry-sector workers.

Use one MPI rank per node; --devices names CuPy indices within that rank's
Slurm-provided CUDA visibility. Rank zero alone owns SCF, Hartree and output.
The --serial-control path uses the unchanged production solver on one rank; it
keeps the solver's former routes where the launcher selects none.
A rank creates its CUDA contexts on a thread beside its static preparation;
PARSEC_OVERLAP_CUDA_CONTEXTS=0 creates them before it, as the serial control does.
The thread creates them through the CUDA driver library, outside Python's
interpreter lock; PARSEC_CUDA_CONTEXT_CREATION=runtime leaves them to CuPy's
first calls on each device, which hold the lock, as before.
No symmetry cache is read or written unless --symmetry-cache names a directory:
a run with default flags is the first calculation of its structure.
Restart_Run starts the first SCF loop from the potential of parsec.dat beside
the input, as main.py does: the root loads it once the system is prepared
(PARSEC error 371 without the file); Restart_From_Wfndat is refused, and so is
a spin-polarized restart, whose two channels main.py solves on the full grid,
except with --serial-control (since 2026-11-19; before, Restart_Run was
ignored, which PARSEC_MPI_RESTART_RUN=off keeps).
A bulk periodic cell at the Gamma point (orthorhombic, a native LDA or GGA,
unpolarized or collinear spin, or the SCF of an unpolarized hybrid since
2026-11-22: driver._mpi_periodic_hybrid) runs in the sectors of its group (about the
origin of the cell, about a symmetric site off it, with the half-cell
translations; both spin channels in its sectors, since 2026-11-21 the weighted
ones of a non-abelian point group as main.py takes them, PARSEC_ORBITAL_GROUP_MPI),
or, unpolarized, as
one sector of the identity, whose orbitals several ranks per node share, one
GPU each (scripts/run_multi_gpu_scf.sh --rank-per-gpu), or one rank per node
over all the GPUs of each with Eigensolver: chebff (PARSEC_MPI_NESTED_SHARING,
Eigensolvers/mpi_nested_basis.py; one rank per node on several nodes without
it would hold them on the first GPU of each node and is refused,
PARSEC_SINGLE_SECTOR_NODE_LAYOUT); its unpolarized forces and its
relaxations (bfgs, simple, every atom movable) on the default routines run there
too, the nonlocal terms of the sectors summed over the ranks and completed over
the full group of the sectors on the root, every rank moving the projectors of
its sectors; its molecular dynamics, manual movements and relaxations with fixed
atoms on one sector of the identity, which one rank, the ranks of
--rank-per-gpu or (nested sharing) one rank per node share, as all its forces and moves under
PARSEC_PERIODIC_SECTOR_FORCES=off (the rule of main.py); those of a spin-polarized cell or cluster on that
sector with both channels (since 2026-11-21, _spin_moves_without_group). The other periodic
calculations are refused by name (_refuse_unsupported_periodic).
LDA+U (J = 0) of a cluster and of a bulk orthorhombic cell at the Gamma point runs in the sectors of the ranks
since 2026-11-29 (PARSEC_MPI_LDAU=auto, SCF/hubbard_mpi.py: the potential matrices written into the sector operators
of every rank, the occupation matrices and the LDA+U forces summed over them; off refuses it, as before).
"""
from __future__ import annotations

import time

_MODULE_STARTED = time.perf_counter()

import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# Settings of the serial control wherever the launcher names none: the routes
# the solver took before the measured ones became its defaults. Other runs are
# compared with the control, so it must not move with them. DSYRK is required
# here, where it used to fall back to one full product. The switches of a
# shared sector basis have no entry: the tall blocks of its Ritz step, the
# bytes of the slabs of that step, the columns of the slabs of its overlap
# (PARSEC_CUPY_DISTRIBUTED_STATE_OVERLAP_COLUMNS), the device that estimates
# the condition number beside its small solve and the row count from which
# its devices read tiles. Without a sector context nothing is shared: the
# entry PARSEC_CUPY_SECTOR_PLACEMENT=cyclic below keeps the control off the
# placement of one process by size, which shares bases (since 2026-11-19). The
# slab budget (PARSEC_CUPY_STREAMING_RITZ_BYTES) is the one-array route's as
# well and is left to the launcher for that reason too.
# The ionic sums give the same fields bit for bit on one device as on all. The
# control has no sector context and so sums on one by default; the entry keeps
# its preparation what it was should that default come to take more. The
# slot-major stencil is kept likewise, whatever the sectors of a device and the
# devices of a sector: a run whose sectors pack affine tiles is
# then compared with a control that reads the stencil as before. The control
# solves symmetry sectors and records filter graphs like any run, so it also
# keeps the sector stencils reduced from the full-grid matrix, the former
# symmetry maps and one graph per block of a plan: a defect of the direct
# stencil builder, of the fast maps or of the shared graphs would otherwise be
# in both sides of a comparison. PARSEC_NATIVE_SECTOR_ASSEMBLY, which chooses
# the reduction of that matrix, stays the launcher's, and the filter stays
# FP64: its former default, the FP32 later filter, is no reference.
# The projector coefficients of the control come from the kernel with one
# CUDA block per projector and column, for the same reason: a run forms them
# with a block per projector and six columns, the same sums to the last bit.
# A control on two or three devices solves several sectors of a device one
# after another like any run: their unused pool blocks stay until the density
# step, as before.
# Where the launcher leaves the storage of the sector states or their
# allocator to the solver, the control decides by the former rule (the host
# spill and the direct allocator from half of a device in sector vectors): the
# rule that has replaced it counts one array per sector, and the control takes
# two in its Ritz step (PARSEC_CUPY_STREAMING_RITZ), so that count would keep
# on a device what the control cannot hold there. A control that spills
# downloads a basis by the former call, so that the download in the order of
# the array is not in both sides of a comparison with a run that spills.
# Such a control also stages by the former calls, a new host array for every
# download and CuPy's pinned pool for every upload
# (PARSEC_CUPY_SPILL_BUFFERS=fresh), and empties that pool after every density
# (PARSEC_CUPY_SPILL_PINNED_POOL=release), so that the host buffers of a
# spilled sector and their direct copies are not in both sides either.
# Neither is read where the launcher names both values, as the measured ones
# do. The contexts of the control are CuPy's: without the overlap they are in
# any case, and a launcher that asks a control for the overlap gets it with
# them, without a call into the driver library.
# No entry for the sphere: the radius is the input's, by its line or by the
# default rule of the parser, and with the Hartree tolerance it is the
# calculation that both sides share, as the boundary plan is. The report of
# the sphere (PARSEC_DOMAIN_REPORT) is no route of the solver and stays the
# launcher's, with the host thread that makes the estimates of its radius
# search beside the SCF (PARSEC_DOMAIN_REPORT_THREAD); its seconds after the
# SCF are recorded apart
# (result.domain.after_scf). The turns of four devices on the way to their
# rows and the slab limit of two belong to a shared basis and have no entry
# either.
# The Hartree boundary of the control is that of the run: the plan made from
# the geometry (order, atomic tail) is the physics both sides must share, and
# PARSEC_HARTREE_BOUNDARY with its tolerance and tail switches stays the
# launcher's. The kernels that evaluate it do not: an engaged plan runs on the
# symmetry wedge, once per unique exterior point, with the tail from a device
# kernel, and a control that took the same kernels would be the same Hartree
# computation bit for bit. The control keeps the full-grid kernels with the
# tail in rows, and takes the values of the tail from host threads
# (PARSEC_HARTREE_ATOMIC_TAIL_VALUES): a run evaluates them with one device
# kernel whichever builder adds them, and with that kernel the rows of the
# control would hold the values of the run. What both sides still share is
# the plan, the moments of the point charges and the exterior points that the
# native builder exports to both sets of kernels.
# A symmetry cache is outside these settings: its keys name the inputs of the
# maps and stencils and not the route that built them, so a control that reads
# an entry takes what the run that wrote it built (_serial_control_notes). No
# run reads or writes one unless --symmetry-cache names its directory.
# The control also keeps the full collection after every density and the
# wedge sums and Anderson step that allocate their own arrays, so that the
# host work of a step is not the same code on both sides of a comparison, and
# the grid builder of the reference package, for the same reason. On several
# devices it empties their pools after a density one after another, in the
# thread that built the density, as before.
# The slabs of its projection keep the widths they had: a run cuts the slabs
# of both Gram matrices at multiples of 64 columns, which sums them from other
# pieces. The overlap of the control has no slabs: it is DSYRK's
# (PARSEC_CUPY_RITZ_SYRK=on, the first setting below) unless its launcher
# names another policy. Its projection is formed with the slabs of
# PARSEC_CUPY_RITZ_GRAM_SLABS, and with those of the streaming budget where
# its launcher asks it for one array, so the control reads the multiple on
# either route. The count of those slabs stays the launcher's and eight where
# it names none: only the overlap of a shared basis has left the count.
# A control whose launcher asks it for one array keeps the buffer that such a
# sector took, an eighth of its basis within 1 and 4 GiB: a run takes 2 GiB at
# most, which cuts the projection of a basis above 16 GiB into other slabs.
# The limit is named for that and not the budget, which would give every basis
# 4 GiB.
# No entry for the release that a shared basis no longer takes after a density
# (PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE): only a sector context gives an
# operator the devices of a group, the control has none, and so no basis of it
# is shared on any number of devices. Its density step empties the pool of
# every device that holds a sector, under either value of that switch. Nor for
# the rounds of the Ritz step of a shared basis and its exchange, whose
# defaults since 2026-10-22 run them side by side with pitched copies
# (PARSEC_CUPY_RITZ_PIPELINE=off and PARSEC_CUPY_EXCHANGE_STRIDED=0 restore
# the former step): the control takes no such step.
_SERIAL_CONTROL_SETTINGS = {
    'PARSEC_CUPY_RITZ_SYRK': 'on',
    'PARSEC_CUPY_RITZ_DENSE_BACKEND': 'host',
    # The ionic fields in line and the CUDA contexts before the preparation, so
    # that a run that builds the fields on their own thread is compared with
    # fields that were not. In line the ion-ion energy is a stage of the
    # preparing thread whatever its own switch says; the entry keeps it the
    # last stage of the ionic thread where a launcher asks a control for
    # that thread.
    'PARSEC_OVERLAP_IONIC_SETUP': '0',
    'PARSEC_OVERLAP_ION_ION_SETUP': '0',
    'PARSEC_OVERLAP_CUDA_CONTEXTS': '0',
    'PARSEC_CUDA_CONTEXT_CREATION': 'runtime',
    'PARSEC_CUPY_ROTATE_COLUMN_COPY': '0',
    'PARSEC_CUPY_STREAMING_RITZ': '0',
    'PARSEC_CUPY_STREAMING_RITZ_AUTO_FRACTION': '0.8',
    'PARSEC_CUPY_SECTOR_POOL_RELEASE': '0',
    'PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION': '0.5',
    'PARSEC_CUPY_SPILL_DOWNLOAD_ORDER': 'C',
    'PARSEC_CUPY_SPILL_BUFFERS': 'fresh',
    'PARSEC_CUPY_SPILL_PINNED_POOL': 'release',
    'PARSEC_HARTREE_DEVICE': 'off',
    'PARSEC_IONIC_GPU_COUNT': '1',
    # Every grid point is summed: fields in line are in any case, and a
    # control that is asked for the ionic thread must not take the sums on
    # the symmetry wedge that a run takes there.
    'PARSEC_IONIC_SUM_GRID': 'full',
    'PARSEC_CUPY_IMPLICIT_TILE': '0',
    'PARSEC_SECTOR_STENCIL': 'csr',
    'PARSEC_SYMMETRY_FAST_MAPS': '0',
    # The maps on the thread that prepares, after the reference system, so
    # that their thread beside the projectors is not in both sides either.
    'PARSEC_OVERLAP_SYMMETRY_SETUP': '0',
    'PARSEC_CUPY_FILTER_GRAPH_REUSE': '0',
    'PARSEC_CUPY_DENSITY_COLLECTION': 'full',
    'PARSEC_CUPY_DENSITY_RELEASE': 'serial',
    'PARSEC_CUPY_RITZ_GRAM_MULTIPLE': '1',
    'PARSEC_CUPY_STREAMING_RITZ_LIMIT_BYTES': '4294967296',
    'PARSEC_SYMMETRY_SCF_BUFFERS': '0',
    'PARSEC_FAST_GRID': '0',
    'PARSEC_HARTREE_BOUNDARY_KERNEL': 'full',
    'PARSEC_HARTREE_ATOMIC_TAIL_VALUES': 'host',
    # The conjugate gradients of the Hartree solve on the host, the default
    # before 2026-11-07 (a launcher that names cupy keeps it; with the device
    # entry above off, a GPU CG would lie on the first device of the sectors).
    'PARSEC_HARTREE_LINEAR_BACKEND': 'native',
    # The host interface of the Hartree solve, the default before 2026-11-07
    # (the device-resident chain needs the GPU CG; a launcher that names auto
    # or 1 with it keeps the chain).
    'PARSEC_CUPY_RESIDENT_HARTREE': '0',
    'PARSEC_CUPY_PROJECTOR_BLOCK_COLUMNS': '1',
    # The former recurrence kernel of the filter: the pipelined one gives the
    # same bits, and a defect of it would otherwise be in both sides.
    'PARSEC_CUPY_STENCIL_KERNEL': 'former',
    # The cyclic deal of the sectors to the devices of the process, as before
    # 2026-11-19: the control has no sector context, and under the default
    # placement of one process (size) its sectors would take the device pool
    # and share their bases (Eigensolvers/symmetry.process_sector_device_groups),
    # so that a defect of the shared basis would be in both sides. With this
    # entry nothing of the control is shared.
    'PARSEC_CUPY_SECTOR_PLACEMENT': 'cyclic',
}


# Notes of the record of a periodic cell (none for a cluster, whose record is as it was).
_PERIODIC_NOTES = [
    'A periodic cell (Boundary_Conditions: bulk) at the Gamma point: the sectors of its point group about the origin '
    'of the cell (PARSEC_PERIODIC_SYMMETRY=auto, symmetry_detection of the backend details), or one sector of the '
    'identity, every grid point an orbit, whose basis the ranks share (one GPU each, --rank-per-gpu) or the GPUs of '
    'one rank. Its grid is the '
    'periodic grid of the input on every rank (checked: lattice vectors, spacing, order, shift, point counts); the '
    'root solves the periodic Hartree potential (Hartree/periodic_device.py, on its GPU) and the XC functional of '
    'the full grid, with the SCF fields in the order of the grid. result.domain and result.hartree_boundary are '
    'null: a cell has no sphere and no boundary values.',
    'Forces of a cell (Skip_Force: false, or a relaxation) on the default routines: every rank sums the nonlocal force '
    'terms of its sectors over the projectors of one atom per orbit of the group of the sectors (the forces command; '
    'the ranks compare the shape and a digest of the projector labels of their terms before the sum), and the root '
    'adds the Ewald and local terms and averages the total over the full group G of the sectors with its translations '
    '(acceleration/Forces/sector_symmetry.py), which completes the partners of the weighted sectors; result.forces.'
    'symmetry_operations counts G. A cell solved as one sector of the identity (or in the sectors of an Abelian group) '
    'sums the terms of all its sectors and has no average.',
    'Moves of a cell (relaxation, molecular dynamics): the root sends the positions to every rank (the geometry '
    'command), which checks them against the group of its sectors (Forces/sector_symmetry.check_sector_atoms) and '
    'replaces the projectors of its sectors; the root also rebuilds the fields of the cell (SCF/pbc.'
    'update_periodic_geometry). A relaxation in the sectors of a point group averages forces and positions over G; '
    'a relaxation with Move_Flag fixing atoms keeps the sectors of the subgroup that maps the fixed atoms onto fixed '
    'atoms (PARSEC_MOVE_FLAG_SUBGROUP=auto); molecular dynamics, manual movements and, under '
    'PARSEC_MOVE_FLAG_SUBGROUP=off, Move_Flag with fixed atoms run on one sector of the identity, as every '
    'forces or moving run of a cell under PARSEC_PERIODIC_SECTOR_FORCES=off (the rule of main.py: '
    'acceleration.cli.periodic_sector_forces_refusal).',
]


# The note of the diagnostic PARSEC_DEVICE_LIVE_PEAK (none without it).
_LIVE_PEAK_NOTE = (
    'per_rank[].device_live_peak (PARSEC_DEVICE_LIVE_PEAK=1) is, per device, the most bytes that the arrays of the '
    'main thread of the rank held at once from the end of the preparation to the end of the run (a CuPy memory hook: '
    'live_peak_bytes = in_use_at_entry_bytes + peak_bytes_since_entry, as the pool rounds the arrays), without the '
    'CUDA context, library workspaces and the blocks that the pool keeps after a release, which gpu_memory includes.')


def _keep_former_routes(environment):
    """Give ``environment`` the serial control's settings where it names none."""
    for name, value in _SERIAL_CONTROL_SETTINGS.items():
        environment.setdefault(name, value)


def _serial_control_notes(cache):
    """Lines for the log of a serial control: its settings, and what a symmetry cache ``cache`` does to them."""
    lines = ['Serial control routes: ' + ' '.join(
        f'{name}={os.environ.get(name)}' for name in _SERIAL_CONTROL_SETTINGS)]
    if cache is not None:
        lines.append(f'WARNING: the serial control reads the symmetry cache {cache}. An entry that another run wrote '
                     'there gives it the symmetry maps and sector stencils of that run, whatever PARSEC_SECTOR_STENCIL '
                     'and PARSEC_SYMMETRY_FAST_MAPS say here; a control without --symmetry-cache reads none and stays '
                     'independent.')
    return lines


def _placement_record(context):
    """The placement of the sectors of a configured context: the rule and the ranks of every sector."""
    from parsec_python.acceleration.experimental.mpi_scf import sector_placement_setting

    try:
        rule = sector_placement_setting()
    except ValueError as exc:
        rule = str(exc)
    return dict(rule=rule, shared=bool(getattr(context, 'shared', False)),
                divided_bases=bool(getattr(context, 'divided_bases', False)),
                rank_groups=[list(group) for group in getattr(context, 'rank_groups', ())])


def _placement_line(context):
    """The line of parsec.out that names the ranks of every sector, or ``None`` (no context, one sector)."""
    groups = tuple(getattr(context, 'rank_groups', ()) or ()) if context is not None else ()
    if len(groups) < 2:
        return None
    by_group = {}
    for sector, ranks in enumerate(groups):
        by_group.setdefault(tuple(ranks), []).append(sector)
    parts = []
    for ranks, sectors in sorted(by_group.items()):
        who = f'rank {ranks[0]}' if len(ranks) == 1 else f'ranks {ranks[0]}-{ranks[-1]}'
        parts.append(f"{who}: {' '.join(str(sector) for sector in sectors)}")
    record = _placement_record(context)
    return f"Sector placement ({record['rule']}): " + '; '.join(parts)


def _rank_devices_text(context):
    """The GPUs of every sector of this rank (``device_groups`` of a configured context), grouped."""
    by_group = {}
    for sector, devices in sorted(getattr(context, 'device_groups', {}).items()):
        by_group.setdefault(tuple(devices), []).append(int(sector))
    return '; '.join(f"sectors {' '.join(map(str, sectors))} on GPU{'s' if len(group) > 1 else ''} "
                     f"{','.join(map(str, group))}" for group, sectors in by_group.items())


def _rank_pool_lines(comm, context):
    """The lines of parsec.out that name the device-pool decision of every rank, gathered on the root.

    Collective on ``comm`` where the ranks judge the pool floor (:attr:`MPISectorContext.pool_floor`, the same on
    every rank: ``experimental/mpi_scf.runner_pool_floor_applies``): each rank whose GPUs took a decision
    (``pool_note``) gives the devices of its sectors (:func:`_rank_devices_text`) and the reason, one line
    ``Sector devices of rank r: ...`` per such rank (since 2026-11-21; before, only the root's).  The root gets the
    list (empty where no rank decided), the other ranks ``None``; ``None`` everywhere without the floor (no
    collective then).
    """
    if context is None or not getattr(context, 'pool_floor', False):
        return None
    note = getattr(context, 'pool_note', None)
    records = comm.gather(None if note is None else (_rank_devices_text(context), note), root=0)
    if records is None:
        return None
    return [f'Sector devices of rank {rank}: {record[0]}; {record[1]}'
            for rank, record in enumerate(records) if record is not None]


def _shared_first_solve_note(context, method):
    """The NOTE of a run whose ranks share sectors but whose first solve does not divide their bases, or ``None``.

    Only a CHEBFF first solve gives the ranks of a sector's group a share of
    its basis each (``mpi_shared_basis.SharedBasis``).  After another one
    (CHEBDAV, the input default where the input names no ``Eigensolver``)
    every rank of the group holds and filters the whole basis of the sector
    (``MPISectorContext.whole_basis_sectors``), so the ranks beyond the first
    of a group save neither memory nor time.  ``context`` is the configured
    sector context, ``method`` the ``Eigensolver`` of the input.  Nothing
    changes; before 2026-11-18 the run said nothing of it.
    """
    if context is None or not getattr(context, 'shared', False) or str(method).lower() == 'chebff':
        return None
    groups = [group for group in getattr(context, 'rank_groups', ()) if len(group) > 1]
    if not groups:
        return None
    sizes = sorted({len(group) for group in groups})
    return (f'NOTE: {len(groups)} sector(s) are shared by groups of '
            + '/'.join(str(size) for size in sizes)
            + f' MPI ranks, but the first solve is Eigensolver: {method} (the input default where none is named): '
            'every rank of a group then holds and filters the whole basis of its sector, so the further ranks of a '
            'group save neither memory nor time. Eigensolver: chebff divides each basis among the ranks of its '
            'group.')


def _nested_attachment(comm, context, solver):
    """The sectors whose shared bases the ranks spread over all their GPUs, as their eigensolvers attached them.

    Collective on ``comm``: called by every rank after the preparation where the configured sectors are shared
    by ranks of several GPUs each (``PARSEC_MPI_NESTED_SHARING``; :attr:`MPISectorContext.shared` and
    :attr:`~MPISectorContext.nested_sharing` are the same on every rank).  Each rank's sector eigensolver records
    the nested groups it attached (``nested_representations``; every rank of a group attaches it, whatever
    stencil its operator holds, ``filter_graph.device_filter``).  Returns the sorted sectors of all ranks,
    ``None`` where nothing is shared this way (no collective then).
    """
    if context is None or not getattr(context, 'shared', False) or not getattr(context, 'nested_sharing', False):
        return None
    records = comm.allgather(tuple(int(sector) for sector in getattr(solver, 'nested_representations', ())))
    return tuple(sorted({sector for record in records for sector in record}))


def _nested_sharing_line(context, device_count, attachment=None):
    """The line of parsec.out of ranks that share sectors over all their GPUs, or ``None``.

    Where the configured sectors are shared by groups of ranks that drive ``device_count`` GPUs each
    (``PARSEC_MPI_NESTED_SHARING``, :attr:`MPISectorContext.nested_sharing`, the same on every rank), it names
    the layout and how the orbital exchanges between nodes travel (``Eigensolvers/mpi_shared_basis.shared_transport``;
    host-staged where the MPI library has no GPU transport layer, :func:`_nested_gpu_support`, which it names).
    ``attachment`` (:func:`_nested_attachment`) names the sectors whose groups were attached that way (since
    2026-11-20; without it every shared sector of more than one rank counts).  Launches that share nothing
    (several sectors, one rank per node each) print nothing, as before.
    """
    if context is None or not getattr(context, 'shared', False) or not getattr(context, 'nested_sharing', False):
        return None
    rank_groups = [tuple(group) for group in getattr(context, 'rank_groups', ())]
    if attachment is None:
        sectors = [sector for sector, group in enumerate(rank_groups) if len(group) > 1]
    else:
        sectors = [int(sector) for sector in attachment if 0 <= int(sector) < len(rank_groups)]
    if not sectors:
        return None
    from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import shared_transport
    from parsec_python.acceleration.experimental.mpi_scf import nested_sharing_setting

    sizes = '/'.join(str(size) for size in sorted({len(rank_groups[sector]) for sector in sectors}))
    transport = 'device arrays' if shared_transport() == 'cuda' else 'host-staged arrays'
    if transport != 'device arrays' and _NESTED_TRANSPORT_NOTE:
        transport += f' ({_NESTED_TRANSPORT_NOTE})'
    return (f'Nested sharing (PARSEC_MPI_NESTED_SHARING={nested_sharing_setting()}): {len(sectors)} sector(s) '
            f'shared by groups of {sizes} rank(s), each rank spreading its share over its {int(device_count)} '
            f'GPUs; orbital exchanges between nodes as {transport}')


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _iteration_record(item):
    # The fields of the two spin channels are written for a spin-polarized run only.
    record = asdict(item)
    if not item.spin_polarized:
        for name in [name for name in record if name.startswith('spin_')]:
            del record[name]
    return record


def _jsonable(value):
    # plain numbers and lists of floats first (the iteration history of a large run holds millions of them:
    # 5.6 s of the 10.8 s of timing.json of 64,000 atoms through the general checks below); the same values
    kind = type(value)
    if kind is float:
        return value if math.isfinite(value) else None
    if value is None or kind is int or kind is str or kind is bool:
        return value
    if (kind is list or kind is tuple) and all(type(item) is float for item in value):
        return [item if math.isfinite(item) else None for item in value]
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    if hasattr(value, 'item'):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _environment():
    names = ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES',
             'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'SLURM_JOB_ID', 'SLURM_JOB_NODELIST',
             'SLURM_NNODES', 'SLURM_NTASKS', 'SLURM_PROCID', 'SLURM_LOCALID',
             'SLURM_CPUS_PER_TASK', 'MPICH_GPU_SUPPORT_ENABLED', 'MPICH_OFI_NIC_POLICY',
             'MPICH_ASYNC_PROGRESS')
    result = {key: os.environ.get(key) for key in names}
    result.update({key: value for key, value in os.environ.items() if key.startswith('PARSEC_')})
    return result


def _source_provenance():
    source = Path(__file__).resolve().parents[2]
    root = source.parents[1]
    hashes = {str(path.relative_to(root)).replace('\\', '/'): _digest(path)
              for path in sorted(source.rglob('*.py'))}
    def git(*arguments):
        try:
            return subprocess.run(['git', '-C', str(root), *arguments], capture_output=True,
                                  check=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    commit = git('rev-parse', 'HEAD')
    diff = git('diff', '--binary', 'HEAD', '--', 'src/parsec_python')
    status = git('status', '--short', '--', 'src/parsec_python')
    return dict(git_commit=None if commit is None else commit.decode().strip(),
                git_source_status=None if status is None else status.decode().strip(),
                git_tracked_source_diff_sha256=None if diff is None else hashlib.sha256(diff).hexdigest(),
                source_sha256=hashes)


def _parse_devices(text):
    try:
        devices = tuple(int(item.strip()) for item in text.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('devices must be comma-separated integer CuPy indices') from exc
    if not devices or min(devices) < 0 or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError('devices must be nonempty, distinct and nonnegative')
    return devices


def _require_visible(cp, devices):
    """Refuse a device index that the process cannot see."""
    count = cp.cuda.runtime.getDeviceCount()
    if max(devices) >= count:
        raise ValueError(f'requested devices {devices}; only {count} visible CuPy devices')


def _driver_contexts_requested():
    """PARSEC_CUDA_CONTEXT_CREATION: driver (the default) or runtime."""
    value = os.environ.get('PARSEC_CUDA_CONTEXT_CREATION', 'driver').strip().lower()
    if value not in {'driver', 'runtime'}:
        raise ValueError('PARSEC_CUDA_CONTEXT_CREATION must be driver or runtime')
    return value == 'driver'


class _DriverContexts:
    """Create primary CUDA contexts through the driver library, outside the interpreter lock.

    CuPy creates the context of a device inside its first runtime call that needs one and holds the
    interpreter lock for that call: a thread that creates contexts this way stops every other Python thread
    meanwhile, the one that prepares beside it included. ctypes releases the lock around a foreign call.
    cuDevicePrimaryCtxRetain creates the primary context of a device, which is the one the CUDA runtime and
    so CuPy use, or takes a reference to it where it exists; the CuPy calls that follow find it. The
    reference is kept for the life of the process, as the runtime keeps its own.

    The driver and the runtime number the visible devices alike. That is checked and not assumed: a context
    is created here only where the driver gives the device of an index the PCI address that CuPy reports
    for it. Where the library cannot be loaded, a call fails or the addresses differ, nothing is created
    here and CuPy creates the context as before, with its own errors. ``devices`` lists the devices whose
    context was created or found here and ``seconds`` is the time inside the driver calls.
    """

    def __init__(self, library=None):
        self.devices, self.seconds = [], 0.0
        try:
            self.library = library or ctypes.CDLL('nvcuda.dll' if os.name == 'nt' else 'libcuda.so.1')
        except OSError:
            self.library = None

    def _call(self, name, *arguments):
        """Whether the driver function ``name`` returned success."""
        started = time.perf_counter()
        try:
            return self.library is not None and getattr(self.library, name)(*arguments) == 0
        except (AttributeError, OSError):
            return False
        finally:
            self.seconds += time.perf_counter()-started

    def start(self):
        """Initialize the driver, which the first runtime call of the process would otherwise do."""
        return self._call('cuInit', ctypes.c_uint(0))

    def create(self, cp, device):
        """Create the context of ``device`` unless the driver knows another device by that index."""
        handle, context, address = ctypes.c_int(), ctypes.c_void_p(), ctypes.create_string_buffer(32)
        if not (self._call('cuDeviceGet', ctypes.byref(handle), ctypes.c_int(device))
                and self._call('cuDeviceGetPCIBusId', address, ctypes.c_int(len(address)), handle)):
            return False
        if address.value.decode('ascii', 'replace').lower() != str(cp.cuda.Device(device).pci_bus_id).lower():
            return False
        if not self._call('cuDevicePrimaryCtxRetain', ctypes.byref(context), handle):
            return False
        self.devices.append(device)
        return True


def _create_contexts(cp, devices, driver=None):
    """Create the CUDA context of every device in turn and describe the devices.

    A ``driver`` (:class:`_DriverContexts`) creates each of them first, outside the interpreter lock; the
    CuPy calls here then find it.
    """
    if driver is not None:
        driver.start()
    _require_visible(cp, devices)
    records = []
    for device in devices:
        if driver is not None:
            driver.create(cp, device)
        with cp.cuda.Device(device):
            free, total = cp.cuda.runtime.memGetInfo()
            properties = cp.cuda.runtime.getDeviceProperties(device)
            records.append(dict(index=device, pci_bus_id=cp.cuda.Device().pci_bus_id,
                                name=_jsonable(properties['name']), total_bytes=int(total),
                                initial_free_bytes=int(free)))
    return records


def _initialize_devices(devices):
    # This full-SCF protocol sends host fields only, so GPU context creation
    # need not precede MPI.Init. Keep CUDA cold-start cost in preparation.
    import cupy as cp
    records = _create_contexts(cp, devices)
    cp.cuda.Device(devices[0]).use()
    os.environ['PARSEC_CUPY_DEVICES'] = ','.join(map(str, devices))
    return cp, records


def _context_overlap_requested():
    """PARSEC_OVERLAP_CUDA_CONTEXTS: on unless 0, false, no or off."""
    return os.environ.get('PARSEC_OVERLAP_CUDA_CONTEXTS', '1').strip().lower() not in {'0', 'false', 'no', 'off'}


class _ContextCreation:
    """Create the CUDA contexts on a thread while the caller prepares host objects.

    Grid, pseudopotentials, finite differences and projectors need no device. A thread that reaches a device
    whose context is being created waits for it inside the CUDA runtime, and one that reaches a device first
    creates the context itself: the GPU ionic sums of the driver can, on their own thread. The memory
    observation the thread here takes can then include their arrays. The thread here selects devices and
    reads their memory and properties: it makes no MPI call and takes no cuBLAS or cuSOLVER handle, so its
    end leaves a graph capture valid (backends/cupy_capture.py).

    With ``through_driver`` the thread first creates each context through the CUDA driver library
    (:class:`_DriverContexts`, kept as ``driver``), which leaves the interpreter lock to the caller
    meanwhile. Without it the contexts come into being inside CuPy's calls, which hold the lock: the caller
    then runs between two devices only. A caller that selects a device through CuPy while its context is
    being created waits for it with the lock held, either way.
    """

    def __init__(self, cp, devices, through_driver=False):
        self.cp, self.devices, self.through_driver = cp, tuple(devices), bool(through_driver)
        self.records = self.sampler = self.observation = self.error = self.driver = None
        self.seconds = self.wait_seconds = 0.0
        # A thread starts with device 0 current. Any other first device is selected by the caller itself,
        # which is where the runtime may create its context. The caller then also refuses a device that the
        # process cannot see, with the words it has without the overlap, before the runtime does.
        if self.devices[0] != 0:
            _require_visible(cp, self.devices)
            cp.cuda.Device(self.devices[0]).use()
        os.environ['PARSEC_CUPY_DEVICES'] = ','.join(map(str, self.devices))
        self._thread = threading.Thread(target=self._create, name='parsec-cuda-contexts')
        self._thread.start()

    def _create(self):
        started = time.perf_counter()
        try:
            if self.through_driver:
                self.driver = _DriverContexts()
            self.records = _create_contexts(self.cp, self.devices, self.driver)
            self.seconds = time.perf_counter()-started
            # As without the overlap: nvidia-smi starts once the contexts exist, not beside their creation.
            self.sampler = _GpuMemorySampler()
            self.observation = _observe_memory(self.cp, self.devices, 'after_cuda_init_during_static_preparation')
        except BaseException as error:
            self.error = error

    def join(self):
        """Wait for the thread; return the device records or raise what stopped it."""
        started = time.perf_counter()
        self._thread.join()
        self.wait_seconds = time.perf_counter()-started
        if self.error is not None:
            raise self.error
        return self.records


def _restore_affinity(initial):
    """Give the calling thread back the CPU mask the launcher granted.

    With OMP_PROC_BIND set, the OpenMP runtime pins the initial thread to its
    first place. Python threads started later (one per symmetry sector and
    per filter device) inherit that one-core mask and then share it for host
    LAPACK and CUDA launches. OpenMP teams keep their own places.
    """
    if initial is None or set(os.sched_getaffinity(0)) == set(initial):
        return False
    os.sched_setaffinity(0, initial)
    return True


class _GpuMemorySampler:
    """Continuously sample used memory of every GPU on this node.

    The endpoint observations above miss transient peaks inside an eigensolve.
    A separate ``nvidia-smi`` process polls the driver, so sampling needs no
    CUDA call or interpreter lock in this process. Values include the CUDA
    context and blocks cached by CuPy's pool, i.e. what must fit on the card.
    """

    def __init__(self, interval_ms=200):
        import tempfile
        self.interval_ms = int(interval_ms)
        self.output = tempfile.TemporaryFile(mode='w+')
        try:
            self.process = subprocess.Popen(
                ['nvidia-smi', '--query-gpu=pci.bus_id,memory.used', '--format=csv,noheader,nounits',
                 f'--loop-ms={self.interval_ms}'],
                stdout=self.output, stderr=subprocess.DEVNULL)
        except OSError:
            self.process = None
        else:
            import atexit
            atexit.register(self.process.kill)

    def stop(self, device_records):
        """Return per-device peaks, keyed like ``device_records`` when the bus id matches."""
        if self.process is None:
            return dict(available=False)
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.output.seek(0)
        peaks, counts = {}, {}
        for line in self.output:
            bus, _, used = line.strip().rpartition(',')
            try:
                value = int(used)
            except ValueError:
                continue
            key = bus.strip().lower()[-12:]
            peaks[key] = max(peaks.get(key, 0), value)
            counts[key] = counts.get(key, 0) + 1
        self.output.close()
        selected = {str(item['index']): peaks.get(str(item['pci_bus_id']).lower()[-12:]) for item in device_records}
        return dict(available=bool(peaks), interval_ms=self.interval_ms, samples_per_device=min(counts.values(), default=0),
                    peak_used_mib_by_bus=peaks, peak_used_mib_by_selected_device=selected,
                    peak_used_mib=max(peaks.values(), default=None))


def _live_peak_requested() -> bool:
    """PARSEC_DEVICE_LIVE_PEAK: a diagnostic, off unless 1, true, yes or on."""
    return os.environ.get('PARSEC_DEVICE_LIVE_PEAK', '0').strip().lower() in {'1', 'true', 'yes', 'on'}


class _LivePeak:
    """The most bytes that the arrays of the calling thread held at once on each device (a CuPy memory hook).

    nvidia-smi sees what CuPy's pool has reserved, which keeps the blocks of freed arrays and so can lie well
    above what the arrays ever needed at once; the pool gives those blocks back to the driver before an
    allocation that would otherwise fail. This counts the bytes of the arrays themselves (as the pool rounds
    them), from their allocation to their release, in the thread that enters it (CuPy keeps hooks per thread).
    """

    def __init__(self):
        from cupy.cuda import memory_hook

        class Hook(memory_hook.MemoryHook):
            name = 'parsec_live_peak'

            def __init__(hook):
                hook.live, hook.peak = {}, {}

            def malloc_postprocess(hook, **values):
                device = int(values['device_id'])
                hook.live[device] = hook.live.get(device, 0) + int(values['mem_size'])
                hook.peak[device] = max(hook.peak.get(device, 0), hook.live[device])

            def free_postprocess(hook, **values):
                device = int(values['device_id'])
                hook.live[device] = hook.live.get(device, 0) - int(values['mem_size'])

        self.hook = Hook()

    def record(self, baseline):
        """Per device: the peak of the arrays counted here and ``baseline``, the pool bytes in use at the entry."""
        return {str(device): dict(peak_bytes_since_entry=int(peak), in_use_at_entry_bytes=int(baseline.get(device, 0)),
                                  live_peak_bytes=int(peak + baseline.get(device, 0)))
                for device, peak in sorted(self.hook.peak.items())}


def _synchronize(cp, devices):
    for device in devices:
        with cp.cuda.Device(device):
            cp.cuda.runtime.deviceSynchronize()


def _observe_memory(cp, devices, label):
    """Endpoint observations, not a claim to continuous GPU allocation peaks."""
    try:
        import resource
        scale = 1 if sys.platform == 'darwin' else 1024
        rss_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)
    except ImportError:
        rss_peak = None
    current_rss = None
    try:
        current_rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, AttributeError):
        pass
    gpu = []
    for device in devices:
        with cp.cuda.Device(device):
            free, total = cp.cuda.runtime.memGetInfo()
            pool = cp.get_default_memory_pool()
            gpu.append(dict(index=device, device_used_bytes=int(total-free),
                            default_cupy_pool_reserved_bytes=int(pool.total_bytes()),
                            default_cupy_pool_used_bytes=int(pool.used_bytes())))
    return dict(phase=label, rss_current_bytes=current_rss, process_rss_high_water_bytes=rss_peak, devices=gpu)


def _prepare_on_devices(cp, devices, prepare, memory):
    """Create the CUDA contexts and run ``prepare()``, beside each other unless switched off.

    Returns cp, what ``prepare`` returned, the device records, the memory sampler, and of the context
    creation its seconds, whether it ran beside the preparation, how long its join waited, the devices
    whose context the thread created through the driver library and the seconds inside those calls
    (PARSEC_CUDA_CONTEXT_CREATION). Without the overlap the contexts exist before ``prepare`` is called,
    as they used to, and CuPy creates them: nothing runs beside them that the interpreter lock could stop.
    """
    started = time.perf_counter()
    # Read in every run, so that a value it does not know stops a run that does not use it either.
    through_driver = _driver_contexts_requested()
    if not _context_overlap_requested():
        cp, records = _initialize_devices(devices)
        seconds = time.perf_counter()-started
        sampler = _GpuMemorySampler()
        memory.append(_observe_memory(cp, devices, 'after_cuda_init_before_static_preparation'))
        return cp, prepare(), records, sampler, dict(seconds=seconds, overlapped=False, join_wait_seconds=0.0,
                                                     driver_devices=[], driver_seconds=0.0)
    contexts = _ContextCreation(cp, devices, through_driver)
    try:
        prepared = prepare()
    finally:
        # Also after a preparation that failed: a device that cannot be used is the cause to report.
        records = contexts.join()
    memory.append(contexts.observation)
    created = contexts.driver
    return cp, prepared, records, contexts.sampler, dict(
        seconds=contexts.seconds, overlapped=True, join_wait_seconds=contexts.wait_seconds,
        driver_devices=[] if created is None else list(created.devices),
        driver_seconds=0.0 if created is None else created.seconds)


def _parsed_domain(translation):
    """Sphere radius and Hartree boundary tolerance as this rank parsed them.

    Their bit patterns, and the texts of the default rule where it chose
    them: every rank runs the rule on its own, from the input and the
    pseudopotential bytes that the ranks have just compared. A periodic cell
    has neither: its lattice vectors and the settings its grid follows from
    (spacing, order, shift, the rule of the counts and the routines), as bit
    patterns, take their place.
    """
    problem, choice = translation.problem, getattr(translation, 'domain', None)
    if problem.periodic_cell is not None:
        import numpy as np

        grid = problem.grid
        lattice = np.asarray(problem.periodic_cell.lattice_vectors, dtype=float).ravel()
        return ('periodic', tuple(float(value).hex() for value in lattice), float(grid.spacing).hex(),
                int(grid.expansion_order), tuple(float(value).hex() for value in grid.shift), str(grid.points_rule),
                bool(grid.fortran_routines), int(grid.periodicity))
    tolerance = problem.hartree.boundary_tolerance
    return (float(problem.grid.radius).hex(), None if tolerance is None else float(tolerance).hex(),
            None if choice is None else (choice.radius_text, choice.tolerance_text))


def _require_same_domain(parsed):
    """Stop unless every rank resolved the domain of the first, before any of them prepares a grid."""
    different = [rank for rank, item in enumerate(parsed) if item != parsed[0]]
    if different and parsed[0][0] == 'periodic':
        raise ValueError('the periodic cell or the settings of its grid differ across ranks: rank 0 has '
                         f'{parsed[0]}, rank {different[0]} has {parsed[different[0]]}')
    if different:
        raise ValueError('the sphere radius or the Hartree boundary tolerance differs across ranks: rank 0 has '
                         f'{parsed[0]}, rank {different[0]} has {parsed[different[0]]}; give Boundary_Sphere_Radius '
                         'and Hartree_Boundary_Tolerance in the input')


def _prepared_cell_grid(system):
    """The grid that this rank prepared of a periodic cell: point counts, step and shift as bit patterns."""
    grid = system.grid
    try:
        step = float(grid.spacing).hex()
    except AttributeError:
        # the general grid of the Fortran-derived routines (a slab, an oblique cell): one step per lattice direction
        step = tuple(float(value).hex() for value in grid.spacings)
    return (tuple(int(value) for value in grid.points_per_axis), int(grid.size), step,
            float(grid.volume_element).hex(), tuple(float(value).hex() for value in grid.shift))


def _require_same_cell_grid(prepared):
    """Stop unless every rank prepared the grid of the first (the rows of the shared basis are its points)."""
    different = [rank for rank, item in enumerate(prepared) if item != prepared[0]]
    if different:
        raise ValueError('the grid of the periodic cell differs across ranks: rank 0 has '
                         f'{prepared[0]}, rank {different[0]} has {prepared[different[0]]}')


def _periodic_sector_forces_refusal(translation, *, supercell: bool = False,
                                    moving_sectors: bool = False) -> str | None:
    """Why the forces or the moved atoms of a periodic cell take one sector of the identity, or ``None``.

    The rule of the command line (``acceleration.cli.periodic_sector_forces_refusal``, PARSEC_PERIODIC_SECTOR_FORCES),
    so that main.py and this runner solve the same runs in sectors: under ``auto`` single-point forces and
    relaxations by an optimizer (bfgs, simple) keep the sectors of the point group of the cell, with movable flags
    (Move_Flag) that fix some atoms the sectors of the subgroup that maps the fixed atoms onto fixed atoms, which the
    driver detects with them as a species of their own (PARSEC_MOVE_FLAG_SUBGROUP=auto; under off such a relaxation
    would leave the group of the first structure, whose moved atoms ``Forces.sector_symmetry.check_sector_atoms``
    refuses); molecular dynamics and manual movements use no symmetry (PARSEC). Those, and every forces or moving run
    of a cell under ``off``, take one sector of the identity, whose basis one rank solves or the ranks share (where main.py
    takes the full grid: the same numbers). A cell keeps no point group in the parser
    (``Relaxation.run.symmetry_decision`` says nothing about it), so this is decided here. ``None`` for an SCF
    alone and for a cluster.  ``moving_sectors``: the molecular dynamics or manual movements of the cell run in the
    sectors of the group its structures keep (``PARSEC_MOVING_SECTORS``, :func:`_moving_plan`), as on main.py.
    """
    if getattr(translation.problem, 'periodic_cell', None) is None:
        return None
    if not (getattr(translation, 'compute_forces', False) or getattr(translation, 'relaxation', None) is not None
            or getattr(translation, 'molecular_dynamics', None) is not None):
        return None
    from parsec_python.acceleration.cli import periodic_sector_forces_refusal
    from parsec_python.acceleration.SCF.moving_sectors import runner_fortran_fixed_atoms

    # This runner reads no wfn.dat (execute refuses Restart_From_Wfndat, _restart_rules), so the clause of the
    # command line that keeps a run seeded by stored full-grid orbitals on the full grid does not apply here.
    if getattr(translation, 'restart_from_wfndat', False):
        translation = replace(translation, restart_from_wfndat=False)
    # PARSEC_RUNNER_FORTRAN_FIXED_SECTORS=auto (since 2026-11-22): a relaxation with atoms fixed by Move_Flag on the
    # Fortran-derived routines keeps the sectors of the subgroup of the fixed atoms here, whatever their number
    # (off: refused by name, as before)
    return periodic_sector_forces_refusal(translation, supercell=supercell, moving_sectors=moving_sectors,
                                          fortran_fixed_atoms=runner_fortran_fixed_atoms(translation))


def _periodic_run_name(translation) -> str:
    """What a forces or moving run of a cell is called in a message."""
    if getattr(translation, 'molecular_dynamics', None) is not None:
        return 'molecular dynamics'
    if getattr(translation, 'relaxation', None) is not None:
        return 'a relaxation'
    return 'forces'


def _refuse_unsupported_periodic(translation, *, supercell: bool = False) -> None:
    """Refuse by name what this runner does not run of a periodic cell.

    It solves a bulk cell at the Gamma point (orthorhombic, a native LDA or
    GGA, unpolarized or collinear spin) in the sectors of its group (about
    the origin, about a symmetric site off it, with the half-cell
    translations), or as one sector of the identity whose basis the ranks
    share (driver.periodic_sector_refusal).  The SCF of an unpolarized hybrid
    of such a cell runs in its abelian sectors, whose exchange the ranks form
    as one process does (the coset blocks of the half-cell translations or,
    from 32 sectors, the full-grid block gathered on every rank, a large build
    divided among the GPUs of all ranks; PARSEC_MPI_EXCHANGE_POOL, since
    2026-11-23: before, the
    pair tiles of the sectors on every GPU of every rank), or, below their
    floor and under PARSEC_GAMMA_HYBRID_SECTORS=off, as the one sector of the
    identity on the root's first GPU (a small build of its exchange on that GPU
    alone, a larger one in tiles on every GPU of every rank)
    (driver._mpi_periodic_hybrid, SCF/hybrid_mpi.py, since 2026-11-22);
    its forces and moves stay with main.py. A spin cell
    (PARSEC_GAMMA_SPIN_SECTORS=auto, since 2026-11-19) solves both channels
    in the abelian sectors of the cell; one that has no such group is
    refused (driver.spin_cell_group_refusal: before the preparation where
    no group is looked for, after the detection otherwise); its forces and
    relaxations by an optimizer run in those sectors too where they keep
    them, and its molecular dynamics, manual movements and relaxations with
    fixed atoms as one sector of the identity of both channels that the ranks
    share (since 2026-11-21, :func:`_spin_moves_without_group`), refused on
    several ranks otherwise (PARSEC_SPIN_SECTOR_FORCES,
    :func:`_refuse_spin_ionic_steps`). The forces
    of an unpolarized cell and its relaxations (bfgs, simple) with every atom
    movable run here on the default
    routines: the ranks sum the nonlocal terms of their sectors, and the root
    completes them over the full group of the sectors
    (acceleration/Forces/sector_symmetry.py), as one process does; at every move
    each rank replaces the projectors of its sectors (the geometry command,
    driver ``move_atoms``); a relaxation with fixed atoms (Move_Flag) keeps the
    sectors of the subgroup that maps them onto fixed atoms
    (PARSEC_MOVE_FLAG_SUBGROUP=auto). Molecular dynamics, manual movements and,
    under PARSEC_MOVE_FLAG_SUBGROUP=off, relaxations with fixed atoms run on one sector of the identity
    (:func:`_periodic_solver_symmetry`), as every forces or moving run of a
    cell under PARSEC_PERIODIC_SECTOR_FORCES=off, whose basis one rank or the
    ranks of ``--rank-per-gpu`` share, or one rank on each of several nodes
    over all its GPUs where nested sharing applies (``Eigensolver: chebff``,
    PARSEC_MPI_NESTED_SHARING); otherwise one rank on each of several nodes
    would hold it on the first GPU of each node, which is refused as for a
    cluster (``execute``, and
    experimental/mpi_scf.single_sector_layout_refusal for a cell or cluster
    whose detection finds no group). The single-point forces and the
    optimizer relaxations of the Fortran-derived routines
    (Use_Fortran_Routines) run in the sectors as well under
    PARSEC_FORTRAN_SECTOR_FORCES=auto, and since 2026-11-22 their
    relaxations with atoms fixed by Move_Flag in the sectors of the subgroup of
    the fixed atoms (PARSEC_RUNNER_FORTRAN_FIXED_SECTORS=auto); their other
    forces and moving runs (a spin-polarized cell, a Restart_Run, whose
    parsec.dat this runner does not read, a relaxation with fixed atoms under
    PARSEC_RUNNER_FORTRAN_FIXED_SECTORS=off, and all of them under off),
    those of the supercell of a k-point mesh
    (``supercell``: PARSEC_KPOINT_SUPERCELL, whose atoms are copies) and the
    band calculations after an SCF of a cell stay with main.py, as do k-points
    (main.py --mpi pools them on several ranks).
    """
    problem = translation.problem
    from parsec_python.SCF.supercell_mesh import supercell_mesh_route, validate_settings as _validate_supercell_mesh

    # PARSEC_SUPERCELL_KPOINTS_MESH and _WEDGE: a value they do not know is refused in every run
    _validate_supercell_mesh()
    if problem.periodic_cell is None:
        return
    if not supercell:
        # PARSEC_SUPERCELL_KPOINTS=auto: a cell that repeats a smaller one runs as a cell with a k-point mesh
        # (SCF/supercell_mesh.py), which main.py runs; here it was the Gamma point of the supercell, silently
        found = supercell_mesh_route(translation)
        if found is not None:
            raise ValueError(f'PARSEC_SUPERCELL_KPOINTS=auto: {found.describe()}. The full-SCF runner solves the '
                             'Gamma point and no k-points: run it with parsec_python/main.py --mpi (k-point pools), '
                             'or with PARSEC_SUPERCELL_KPOINTS=off as the Gamma point of the supercell')
    from parsec_python.acceleration.driver import _mpi_periodic_hybrid, periodic_sector_refusal

    # An unpolarized hybrid at the Gamma point: its sectors or the one sector of the identity, its exchange formed as
    # in one process on the ranks (driver._mpi_periodic_hybrid, SCF/hybrid_mpi.py, PARSEC_MPI_EXCHANGE_POOL; since
    # 2026-11-22, refused before); a spin-polarized one and the kpoint value of PARSEC_GAMMA_HYBRID_SECTORS stay refused.
    hybrid = bool(getattr(problem.scf, 'is_hybrid', False))
    # (since 2026-11-28 also an oblique cell, a wire and a slab in their sectors, PARSEC_OBLIQUE_SECTORS and
    # PARSEC_SLAB_WIRE_SECTORS, under the rules of one process: unpolarized, a native LDA or GGA)
    reason = periodic_sector_refusal(problem, hybrid_sectors=hybrid and _mpi_periodic_hybrid(problem, True) is not None,
                                     ranks=True)
    if reason is not None:
        where = 'parsec_python/main.py --mpi' if 'k-point' in reason else 'parsec_python/main.py'
        raise ValueError(f'{reason} of a periodic cell is not available in the full-SCF runner, which solves a bulk '
                         'cell at the Gamma point (orthorhombic, native LDA or GGA, unpolarized or collinear spin) in '
                         'the sectors of its point group or as one sector whose '
                         f'basis the ranks share: run it with {where}')
    if problem.bands is not None or getattr(translation, 'nscf', None) is not None:
        raise ValueError('the band structure (bandstruc) and the non-self-consistent runs (nscf) of a periodic cell '
                         'are not available in the full-SCF runner: run them with parsec_python/main.py')
    moving = (getattr(translation, 'relaxation', None) is not None
              or getattr(translation, 'molecular_dynamics', None) is not None)
    if not (getattr(translation, 'compute_forces', False) or moving):
        return
    if int(getattr(problem.grid, 'periodicity', 3)) != 3:
        # (the forces of a wire or slab stay with the reference solver of main.py, in one process as well)
        raise ValueError('forces, relaxation and molecular dynamics of a wire or slab are not available in the '
                         'full-SCF runner, which runs its SCF: run them with parsec_python/main.py')
    if hybrid:
        # (the SCF of a periodic hybrid runs here; its forces, which main.py computes, have not been built on the ranks)
        raise ValueError('forces, relaxation and molecular dynamics of a periodic cell with a hybrid functional are '
                         'not available in the full-SCF runner, which runs its SCF: run them with '
                         'parsec_python/main.py')
    if bool(getattr(problem.grid, 'fortran_routines', False)):
        from parsec_python.acceleration.Forces.sector_symmetry import fortran_sector_forces_setting

        # PARSEC_FORTRAN_SECTOR_FORCES=auto: the single-point forces and the relaxations by an optimizer of those
        # routines in the sectors of the point group of the cell, as main.py takes them, and their relaxations with
        # fixed atoms in the sectors of the subgroup of those atoms (PARSEC_RUNNER_FORTRAN_FIXED_SECTORS=auto); what
        # keeps their full grid (molecular dynamics, manual movements, fixed atoms under
        # PARSEC_RUNNER_FORTRAN_FIXED_SECTORS=off, the supercell, PARSEC_PERIODIC_SECTOR_FORCES=off), a
        # spin-polarized cell (not validated here with those routines), a Restart_Run (this runner reads no
        # parsec.dat; main.py starts the SCF from it) and everything under off stays with main.py, as before. The
        # message names the reason.
        subject = ('forces, relaxation and molecular dynamics of a periodic cell on the Fortran-derived routines '
                   '(Use_Fortran_Routines) are not available in the full-SCF runner')
        if fortran_sector_forces_setting() == 'off':
            raise ValueError(f'{subject}, whose sectors take the default routines (PARSEC_FORTRAN_SECTOR_FORCES=off): '
                             'run them with parsec_python/main.py')
        if bool(getattr(problem.scf, 'spin_polarized', False)):
            raise ValueError(f'{subject} for a spin-polarized cell, which is not validated there with these routines: '
                             'run it with parsec_python/main.py')
        if getattr(translation, 'restart_run', False):
            raise ValueError(f'{subject} with Restart_Run: the runner reads no parsec.dat. Run it with '
                             'parsec_python/main.py, which starts the SCF from it')
        keeps = _periodic_sector_forces_refusal(translation, supercell=supercell)
        if keeps is not None:
            raise ValueError(f'{subject} where they keep the full grid ({_periodic_run_name(translation)}: {keeps}): '
                             'run them with parsec_python/main.py')
    if supercell:
        raise ValueError('forces, relaxation and molecular dynamics of the supercell of a k-point mesh '
                         '(PARSEC_KPOINT_SUPERCELL) are not available in the full-SCF runner: the supercell repeats '
                         'the atoms of the cell. Run them with parsec_python/main.py --mpi, whose k-point pools sum '
                         'the forces of the mesh')


def _periodic_solver_symmetry(translation, requested, symmetry, *, supercell: bool = False,
                              moving_sectors: bool = False):
    """The symmetry mode that the solver of a periodic cell is prepared with.

    ``requested`` is ``--symmetry`` (``None`` where not given) and ``symmetry`` what the rules of a cluster gave.
    The parser keeps no point group for a cell (``use_symmetry``), but the driver looks for the point group of the
    cell about its origin (PARSEC_PERIODIC_SYMMETRY) and solves its sectors, or one sector of the identity: ``auto``
    for a single point, its forces and a relaxation whose atoms all move; ``off`` (one sector of the identity) with
    point charges, Ignore_Symmetry, and for the forces and moves that the rule of the command line keeps off the
    sectors (:func:`_periodic_sector_forces_refusal`: molecular dynamics, manual movements, fixed atoms under
    PARSEC_MOVE_FLAG_SUBGROUP=off, every one under PARSEC_PERIODIC_SECTOR_FORCES=off), for which ``--symmetry on`` is refused with that reason.
    ``moving_sectors``: molecular dynamics and manual movements in the sectors of PARSEC_MOVING_SECTORS
    (:func:`_moving_plan`).
    """
    leaves = _periodic_sector_forces_refusal(translation, supercell=supercell, moving_sectors=moving_sectors)
    if requested == 'on' and leaves is not None:
        raise ValueError(f'--symmetry on cannot be used here: {_periodic_run_name(translation)} of a periodic cell '
                         f'takes one sector of the identity ({leaves})')
    # (an explicit --symmetry auto is the default it names, also with Ignore_Symmetry, which the option overrides, as
    # on the command line; until 2026-11-28 it kept a cell of the default routines in one sector of the identity)
    if leaves is None and not translation.problem.point_charges and (
            requested in ('on', 'auto') or (requested is None and not translation.ignore_symmetry)):
        return requested or 'auto'
    return 'off' if leaves is not None else symmetry


def _periodic_force_symmetry(translation, system) -> bool:
    """Whether the forces of a prepared periodic cell are symmetrized: where it is solved in sectors of a group.

    A cell solved in the weighted sectors of a point group
    (:func:`..Forces.sector_symmetry.sector_reduction`) has its nonlocal term completed and the total averaged over
    the full group of the reduction whatever the flag, which keeps a relaxation in that group; a cell in Abelian
    sectors (every level solved) has its forces and moved positions averaged over that group, so that the round-off
    of the forces on atoms the group fixes does not move them off it; one sector of the identity sums the terms of
    all its rows and has no symmetrized forces (:func:`..Forces.compute.compute_periodic_forces`): the relaxation then
    passes no operations to the forces (:func:`parsec_python.Relaxation.ionic_loop.run_relaxation`).
    The moves of either kind replace the projectors of every sector (driver ``move_atoms``; those of one sector of
    the identity too since 2026-11-18).
    """
    from parsec_python.acceleration.Forces.sector_symmetry import sector_symmetry_operations

    if translation.problem.periodic_cell is None:
        raise ValueError('not a periodic cell')
    # G of a point group, or H of Abelian sectors (every level solved, no completion): the relaxation averages the
    # forces and the moved positions over it, so that the atoms the group fixes stay on it (check_sector_atoms)
    return sector_symmetry_operations(system) is not None


def _ionic_backend_of(translation, ionic_backend, extrapolation='none', restart=None):
    """The accelerated ionic backend of the root; a periodic cell keeps its structure on the group of the cell.

    As ``acceleration.cli`` builds it for main.py: :func:`..Forces.periodic_device.with_periodic_operations`, and the
    warm start of ``Restart_Run`` (``restart``) for the first SCF loop of the forces, a relaxation or molecular
    dynamics (:func:`parsec_python.SCF.restart.with_first_warm_start`).
    """
    backend = ionic_backend(extrapolation)
    if translation.problem.periodic_cell is not None:
        from parsec_python.acceleration.Forces.periodic_device import with_periodic_operations

        backend = with_periodic_operations(backend)
    if restart is not None:
        from parsec_python.SCF.restart import with_first_warm_start

        backend = with_first_warm_start(backend, restart)
    return backend


_RESTART_SWITCH = 'PARSEC_MPI_RESTART_RUN'


def restart_run_setting():
    """``PARSEC_MPI_RESTART_RUN``: ``auto`` (default, since 2026-11-19) or ``off``.

    ``auto``: the runner takes ``Restart_Run`` as main.py does (:func:`_restart_rules`, :func:`_load_restart_start`).
    ``off``: it ignores the keyword as before, every rank starting from the atomic densities (no error 371, no
    refusal of ``Restart_From_Wfndat`` or of a spin restart), bit for bit; the header of parsec.out still names the
    restart of the input, as it did.
    """
    value = os.environ.get(_RESTART_SWITCH, 'auto').strip().lower() or 'auto'
    if value in {'0', 'false', 'no'}:
        value = 'off'
    if value not in {'auto', 'off'}:
        raise ValueError(f'{_RESTART_SWITCH} must be auto or off, not {value!r}')
    return value


def _restart_rules(translation, comm, *, serial_control=False):
    """``Restart_Run`` in this runner: what main.py decides before its preparation, on every rank alike.

    Returns the translation and the notes for parsec.out.  The root loads the stored potential of ``parsec.dat`` once
    the system is prepared (:func:`_load_restart_start`); before 2026-11-19 the runner ignored ``Restart_Run``, solved
    the SCF from the atomic densities and printed the restart header all the same.  Here, as in
    ``acceleration.cli``:

    * ``Restart_From_Wfndat`` is refused by name: main.py seeds the eigensolver of the full grid with the stored
      orbitals of ``wfn.dat`` in one process, which the sectors of the ranks do not take;
    * a missing ``parsec.dat`` beside the input stops the run with PARSEC's error 371 (the root looks, every rank
      stops);
    * a spin-polarized restart solves both channels on the full grid in main.py (``Spin_Symmetry_Sectors: off`` for
      the restart: ``parsec.dat`` may hold a state that broke the point group of the atoms, which the sectors would
      average).  A serial control does the same; the ranks of the runner do not divide the full grid of two
      channels, so there it is refused by name.

    ``PARSEC_MPI_RESTART_RUN=off`` (:func:`restart_run_setting`, read in every run) keeps the former runner, which
    ignored the keyword.
    """
    if restart_run_setting() == 'off' or not getattr(translation, 'restart_run', False):
        return translation, []
    if getattr(translation, 'restart_from_wfndat', False):
        raise ValueError('Restart_From_Wfndat is not available in the full-SCF runner: main.py seeds the eigensolver '
                         'of the full grid with the stored orbitals of wfn.dat in one process, which the sectors of '
                         'the ranks do not take. Run it with parsec_python/main.py')
    path = translation.source.parent / 'parsec.dat'
    present = path.is_file() if comm.rank == 0 else None
    if comm.size > 1:
        present = comm.bcast(present, root=0)
    if not present:
        raise ValueError(f'Restart_Run: {path} not found (PARSEC error 371)')
    scf = translation.problem.scf
    if not scf.spin_polarized:
        return translation, []
    if not serial_control:
        raise ValueError('Restart_Run of a spin-polarized calculation solves both channels on the full grid (the rule '
                         'of main.py: parsec.dat may hold a state that broke the point group of the atoms, which the '
                         'sectors would average), and the ranks of the full-SCF runner do not divide the full grid of '
                         'two channels: run it with parsec_python/main.py, or here with --serial-control')
    if scf.spin_symmetry_sector_mode != 'auto':
        return translation, []
    translation = replace(translation, problem=replace(translation.problem,
                                                       scf=replace(scf, spin_symmetry_sectors='off')))
    return translation, ['NOTE: Restart_Run of a spin-polarized calculation: both channels on the full grid '
                         '(Spin_Symmetry_Sectors: off for the restart)']


def _load_restart_start(translation, system, log):
    """The warm start of ``Restart_Run`` from ``parsec.dat`` beside the input, on the root; ``None`` without one.

    ``parsec_python.cli.load_restart_start``, which main.py calls: the stored potential (``vnew``) of the first
    eigenproblem, or the fields of the stored density where the sphere changed, and the restart lines of parsec.out.
    The warm start holds full-grid fields of the root, which alone runs the SCF loop; the workers solve its sectors
    as in any run.
    """
    if not getattr(translation, 'restart_run', False) or restart_run_setting() == 'off':
        return None
    from parsec_python.cli import load_restart_start

    return load_restart_start(translation, system, log, translation.source.parent)


def _hartree_boundary_record(system, result):
    """The Hartree boundary a run had, for whoever compares it with another run.

    The environment switches of the boundary change these values without
    changing the input, so two runs are the same calculation only where the
    order, the tolerance and the tail agree.  ``kernel`` says which builder
    evaluated them and ``atomic_tail_values`` what evaluated the tail; both
    may differ: the serial control keeps the full-grid kernels and the host
    threads.  ``None`` for a system prepared without a plan.  What these
    boundary values are estimated to leave in the energy is no part of this
    record: it is in ``result.domain``.
    """
    plan = getattr(system, 'hartree_boundary', None)
    if plan is None:
        return None
    details = dict(result.backend.details)
    return dict(multipole_order=int(plan.order), solver_lpole=int(plan.minimum_order),
                tolerance_ry=plan.tolerance, atomic_tail=bool(plan.atomic_tail),
                kernel=details.get('hartree_boundary_kernel'),
                atomic_tail_values=details.get('hartree_atomic_tail_values'))


def _stack_phases(result, scf_seconds, reported_seconds, check_seconds=0.0):
    timings = result.timings
    first = float(result.history[0].diagonalization_seconds) if result.history else 0.0
    diagonalization = float(timings.diagonalization_seconds)
    density = float(timings.occupations_density_seconds)
    hartree = float(timings.hartree_seconds + timings.initial_hartree_seconds)
    phases = dict(first_iteration_diagonalization_seconds=first,
                  subsequent_diagonalization_seconds=diagonalization-first,
                  occupations_density_seconds=density, hartree_seconds=hartree,
                  other_scf_seconds=scf_seconds-diagonalization-density-hartree,
                  hartree_boundary_check_seconds=check_seconds,
                  preparation_reporting_other_program_seconds=reported_seconds-scf_seconds-check_seconds)
    if any(not math.isfinite(value) or value < -1e-7 for value in phases.values()):
        raise ValueError(f'non-disjoint wall-time stack: {phases}')
    if not math.isclose(sum(phases.values()), reported_seconds, abs_tol=1e-7, rel_tol=1e-12):
        raise ValueError('wall-time stack does not close')
    return phases


def _input_has_hybrid(path) -> bool:
    """Whether the input names a hybrid functional (its Correlation_Type), read before MPI starts.

    The MPI library is told before its initialization whether device arrays will reach it; the input is
    parsed in full later, on every rank.  An input that cannot be read here says no.
    """
    try:
        from parsec_python.Input.parsec_input import _hybrid_label, _read_items

        values = [item.value for item in _read_items(Path(path)) if item.key == 'correlation_type']
        return bool(values) and _hybrid_label(str(values[-1]).split()[0]) is not None
    except Exception:
        return False


LAUNCH_DISTRIBUTED_FILTER = 'PARSEC_LAUNCH_DISTRIBUTED_FILTER'


def hybrid_launch_filter(hybrid: bool, environ=None):
    """``PARSEC_CUPY_DISTRIBUTED_FILTER`` of a hybrid functional launched by ``scripts/run_multi_gpu_scf.sh``; the
    NOTE where it was set to 0, else ``None``.

    The script sets ``PARSEC_CUPY_DISTRIBUTED_FILTER=1`` where it was not given and records in
    ``PARSEC_LAUNCH_DISTRIBUTED_FILTER`` the value it was given (empty where its default stands).  A filter spread
    over the GPUs of a rank does not hold the exchange operator of a hybrid (``driver._refuse_hybrid_routes`` refuses
    the value): where the 1 is the script's own, a hybrid takes 0, every sector basis on one GPU of its rank, the
    layout of every hybrid of the runner.  A 1 given to the script, or set without it, stays and is refused as
    before, and nothing changes for any other functional.  Every rank reads the same environment and input.
    """

    environ = os.environ if environ is None else environ
    if not hybrid or environ.get('PARSEC_CUPY_DISTRIBUTED_FILTER', '').strip() != '1':
        return None
    given = environ.get(LAUNCH_DISTRIBUTED_FILTER)
    if given is None or given.strip():
        return None
    environ['PARSEC_CUPY_DISTRIBUTED_FILTER'] = '0'
    return ('NOTE: the hybrid functional runs with PARSEC_CUPY_DISTRIBUTED_FILTER=0, every sector basis on one GPU of '
            'its rank: the default 1 of scripts/run_multi_gpu_scf.sh spreads the filter of a sector over the GPUs of '
            'its rank, which does not hold the exchange operator')


def _input_first_solve_is_chebff(path) -> bool:
    """Whether the input names ``Eigensolver: chebff``, read before MPI starts (as :func:`_input_has_hybrid`).

    Only a CHEBFF first solve divides a shared basis among ranks, and so only it may take nested sharing
    (``PARSEC_MPI_NESTED_SHARING``), whose exchanges pass device arrays to MPI.  An input that cannot be read
    here says no.
    """
    try:
        from parsec_python.Input.first_solve_default import raw_input_eigensolver
        from parsec_python.Input.parsec_input import _read_items

        # (an input without the line: the first solve PARSEC_DEFAULT_FIRST_SOLVE gives it, as the parse of every rank)
        return raw_input_eigensolver(_read_items(Path(path))) == 'chebff'
    except Exception:
        return False


def _nested_launch(args) -> bool:
    """Whether this launch may spread shared bases over the GPUs of each rank (``PARSEC_MPI_NESTED_SHARING``).

    Decided before MPI starts, from the launch alone (one rank per node, several of them, several GPUs per
    rank, a CHEBFF first solve, no hybrid, no serial control) and the switch, the same on every rank: the
    runner then lets MPI take device arrays (``MPICH_GPU_SUPPORT_ENABLED=1``) unless
    ``PARSEC_MPI_SHARED_TRANSPORT=host`` or the MPI library has no GPU transport layer
    (:func:`_nested_gpu_support`).  Whether a run shares any basis is known only after the symmetry is
    found; a run that shares none passes host arrays to MPI as before.
    """
    from parsec_python.acceleration.experimental.mpi_scf import nested_sharing_applies

    try:
        ranks = int(os.environ.get('SLURM_NTASKS', os.environ.get('SLURM_NPROCS', '1')).strip() or 1)
    except ValueError:
        ranks = 1
    return (not args.serial_control and _ranks_per_node_of_launch() == 1
            and nested_sharing_applies(ranks, len(args.devices), exchange=_input_has_hybrid(args.input),
                                       divided=_input_first_solve_is_chebff(args.input)))


# Why a nested launch stages its exchanges through the host (set by main() before MPI starts; None: it does not).
_NESTED_TRANSPORT_NOTE = None


def _gpu_transport_layer_loaded(maps='/proc/self/maps') -> bool:
    """Whether the GPU transport layer of Cray MPICH (``libmpi_gtl_cuda``) is mapped into this process.

    Cray MPICH aborts in ``MPI_Init`` when ``MPICH_GPU_SUPPORT_ENABLED=1`` asks for GPU support and that library
    is not linked ('GPU_SUPPORT_ENABLED is requested, but GTL library is not linked'): mpi4py built without
    ``craype-accel-nvidia80`` loaded.  The library is mapped once ``mpi4py.MPI`` is imported (a dependency of the
    extension, or ``LD_PRELOAD``), before ``MPI_Init``; ``maps`` is the map of the process (Linux).  A map that
    cannot be read says no.
    """
    try:
        with open(maps, encoding='utf-8', errors='replace') as handle:
            return any('libmpi_gtl_cuda' in line for line in handle)
    except OSError:
        return False


def _nested_gpu_support(nested, transport_setting, layer_loaded):
    """``(MPICH_GPU_SUPPORT_ENABLED of a nested launch, the note of a host-staged one)``, decided before MPI_Init.

    ``nested`` is :func:`_nested_launch`; ``transport_setting`` ``PARSEC_MPI_SHARED_TRANSPORT`` (``host`` keeps
    host staging); ``layer_loaded`` :func:`_gpu_transport_layer_loaded`.  Since 2026-11-20 a nested launch asks for
    GPU support only where the GTL library is loaded, since Cray MPICH stops in MPI_Init otherwise; its exchanges
    are host-staged then (``mpi_shared_basis.shared_transport`` reads the flag), and parsec.out names the reason.
    ``cuda`` named asks for GPU support whatever is loaded (MPI_Init then says what is missing).  ``(None, None)``
    leaves the flag as the launch set it (no nested launch, or host staging asked for).
    """
    setting = str(transport_setting).strip().lower() or 'auto'
    if not nested or setting == 'host':
        return None, None
    if layer_loaded or setting == 'cuda':
        return '1', None
    return None, ('the MPI library has no GPU transport layer: mpi4py was built without libmpi_gtl_cuda, '
                  'Cray MPICH needs craype-accel-nvidia80 loaded at its build')


def _nested_groups_note(context, solver):
    """A NOTE where the margin of sectors was cut for memory and ``PARSEC_MPI_NESTED_SHARING=groups`` would share them.

    The root's ``sector_margin_record`` (``PARSEC_CUPY_SECTOR_MARGIN=auto``) names the share of the margin that
    every sector kept; where one kept less than all and the placement by cost would give groups of nodes several
    sectors over all their GPUs (:meth:`MPISectorContext.nested_groups_hint`), the note names the three ways to
    keep the margin with what each cost diamond 22^3 on four nodes (since 2026-11-20, after review: before, it named
    ``groups`` and ``--rank-per-gpu`` alone, though ``PARSEC_CUPY_SECTOR_MARGIN=fixed`` is the fastest where the
    full margin fits).  ``None`` otherwise.  Nothing of the run depends on it.
    """
    if context is None or not callable(getattr(context, 'nested_groups_hint', None)):
        return None
    record = getattr(solver, 'sector_margin_record', None) or {}
    try:
        cut = [sector for sector, item in record.items() if float(item.get('fraction', 1.0)) < 1.0]
    except (AttributeError, TypeError, ValueError):
        return None
    if not cut or not context.nested_groups_hint():
        return None
    return (f'NOTE: the margin of {len(cut)} of the {len(record)} sectors was cut to fit the memory of their GPUs '
            '(PARSEC_CUPY_SECTOR_MARGIN=auto), which can cost SCF steps (diamond 22^3 on 4 nodes: 1044 s). Ways '
            'to keep the full margin, as measured there: PARSEC_CUPY_SECTOR_MARGIN=fixed where it fits after all '
            '(264.2 s, 76.8 GiB at the fullest GPU of 80, close to the limit), one rank per GPU '
            '(scripts/run_multi_gpu_scf.sh --rank-per-gpu: 322.9 s, 66.4 GiB), or '
            'PARSEC_MPI_NESTED_SHARING=groups, groups of nodes that share the sectors over all their GPUs '
            '(518.6 s, 74.9 GiB: their exchanges between nodes go through one network interface per rank).')


def _spin_moves_without_group(translation, *, supercell: bool = False) -> bool:
    """Whether the forces or moves of a spin-polarized run are solved as one sector of the identity of both channels.

    Under ``PARSEC_SPIN_SECTOR_FORCES=auto`` (since 2026-11-21 in this runner): the forces, relaxations and molecular
    dynamics that use no point group, solved in the full grid of both channels as one sector of the identity whose
    basis the ranks share (``prepare_single_point`` with ``spin_identity_sector``, the layout of the shared spin
    fallback, ``PARSEC_SPIN_FALLBACK_SHARED``), where main.py solves them on the full grid of the accelerated
    driver: for a cluster, molecular dynamics, manual movements, ``Move_Flag`` against its group and
    ``Ignore_Symmetry`` (:func:`parsec_python.Relaxation.run.symmetry_decision`; ``--symmetry off`` too, which
    :func:`execute` reads); for a cell, molecular dynamics, manual movements and ``Move_Flag`` fixing atoms
    (``SCF/gamma_spin._full_grid_moves``) and the forces and relaxations that its rule keeps in sectors but a run
    takes without symmetry (``Ignore_Symmetry``, ``--symmetry off``), on the default routines, not under
    ``PARSEC_PERIODIC_SECTOR_FORCES=off`` and never for the supercell of a k-point mesh (``supercell``): the rule of
    ``SCF/gamma_spin.gamma_spin_on_sector_route``, whose other cases keep the k-point driver in main.py and are
    refused here.  A hybrid functional and a meta-GGA keep one device per basis in that layout (``driver``'s
    ``SpinFallbackPlan.shareable``) and stay refused.  The input alone decides, alike on every rank; whether the run is
    prepared without a group is decided once the symmetry is (:func:`execute`).  ``False`` for a single point and
    under ``off``.
    """
    problem = translation.problem
    if not (getattr(problem.scf, 'spin_polarized', False)
            and (getattr(translation, 'compute_forces', False) or getattr(translation, 'relaxation', None) is not None
                 or getattr(translation, 'molecular_dynamics', None) is not None)):
        return False
    if getattr(problem.scf, 'is_hybrid', False) or getattr(problem.scf, 'is_meta_gga', False):
        return False
    from parsec_python.acceleration.SCF.gamma_spin import _full_grid_moves, spin_sector_forces_setting

    if spin_sector_forces_setting() == 'off':
        return False
    if getattr(problem, 'periodic_cell', None) is None:
        return True
    if supercell or (getattr(getattr(translation, 'routines', None), 'fortran', False)
                     or getattr(problem.grid, 'fortran_routines', False)):
        return False
    from parsec_python.acceleration.cli import periodic_sector_forces_setting

    if periodic_sector_forces_setting() == 'off':
        return False
    return _full_grid_moves(translation) or _periodic_sector_forces_refusal(translation, supercell=supercell) is None


def _refuse_spin_ionic_steps(translation, size: int, *, supercell: bool = False) -> None:
    """Refuse the forces, relaxations and molecular dynamics of a spin-polarized calculation that several ranks
    cannot run.

    The single point of both channels in the sectors of several ranks is validated against one process (O2 PBE and
    PBE0, O2 Hartree-Fock).  Under ``PARSEC_SPIN_SECTOR_FORCES=auto`` (the default since 2026-11-19) so are the
    nonlocal force terms of both channels summed over the ranks (the ``spin_forces`` command): the single-point forces
    and the relaxations by an optimizer of a run that keeps its sectors run here, a cluster whose structure keeps its
    point group (``symmetry_decision``: no ``Ignore_Symmetry``, manual movements or ``Move_Flag`` against the group)
    and a cell whose forces keep the sectors of its point group (:func:`_periodic_sector_forces_refusal`).  Since
    2026-11-21 molecular dynamics and the moving runs that take no sectors run as one sector of the identity of both
    channels whose basis the ranks share (:func:`_spin_moves_without_group`); refused here are those that main.py
    keeps on the k-point driver (a cell on the Fortran-derived routines, under ``PARSEC_PERIODIC_SECTOR_FORCES=off``,
    the supercell of a mesh, and what that rule takes from the sectors otherwise), and every one under ``off`` (the
    rule of before).
    """
    if not (translation.problem.scf.spin_polarized and int(size) > 1
            and (getattr(translation, 'compute_forces', False) or getattr(translation, 'relaxation', None) is not None
                 or getattr(translation, 'molecular_dynamics', None) is not None)):
        return
    from parsec_python.acceleration.SCF.gamma_spin import spin_sector_forces_setting

    if spin_sector_forces_setting() == 'off':
        raise ValueError('forces, relaxation and molecular dynamics of a spin-polarized calculation are not '
                         'available on several ranks (their force terms of both channels have not been validated '
                         'there): run them with parsec_python/main.py or with --serial-control')
    if getattr(translation, 'molecular_dynamics', None) is not None:
        reason = 'molecular dynamics uses no symmetry'
    elif getattr(translation.problem, 'periodic_cell', None) is not None:
        reason = _periodic_sector_forces_refusal(translation, supercell=supercell)
        if reason is None and (getattr(getattr(translation, 'routines', None), 'fortran', False)
                               or getattr(translation.problem.grid, 'fortran_routines', False)):
            # (the sector forces of these routines have not been validated for two spin channels)
            reason = 'the forces of the Fortran-derived routines (Use_Fortran_Routines) of a spin-polarized cell'
    else:
        from parsec_python.Relaxation.run import symmetry_decision

        keeps, note = symmetry_decision(translation)
        reason = None if keeps else (note or 'Ignore_Symmetry or manual movements: the run uses no point group')
    if reason is not None and _spin_moves_without_group(translation, supercell=supercell):
        # (one sector of the identity of both channels, shared by the ranks)
        return
    if reason is not None:
        raise ValueError(f'{_periodic_run_name(translation)} of a spin-polarized calculation on several ranks run in '
                         f'the symmetry sectors of both channels, which this one does not keep ({reason}): run it '
                         'with parsec_python/main.py or with --serial-control')


def _moving_plan(translation, symmetry_argument, *, dynamics_restart, one_sector, hybrid, serial_control,
                 supercell=False):
    """The plan of ``PARSEC_MOVING_SECTORS`` for the molecular dynamics or manual movements of this run, or ``None``.

    Since 2026-11-22 the ranks take what main.py takes (:func:`..SCF.moving_sectors.plan_moving_sectors`): the sectors
    of the group the structures keep, checked at every structure, where a structure that leaves the group is prepared
    again on every rank (:func:`_moving_tracker`, ``MPISectorContext.reprepare``) in the sectors of the group it keeps
    or as the one sector of the identity whose basis the ranks share.  So only the layouts that hold that sector take
    the plan (``one_sector``: one rank, ``--rank-per-gpu``, nested sharing); the others keep what they did before
    (molecular dynamics is refused there, manual movements too).  A hybrid functional (whose exchange the ranks
    would build again), the serial control and the supercell of a k-point mesh keep one sector of the identity, as
    before; what main.py keeps on its full grid (spinors, ``Ignore_Symmetry``, ``--symmetry off``, a small basis under
    ``auto``, ...) keeps it here, two spin channels keep it under every value of ``PARSEC_MOVING_SPIN_SECTORS`` (which
    takes them into the sectors in one process only), and ``PARSEC_MOVING_SECTORS=off`` keeps every one as before.
    The input alone decides, alike on every rank.
    """
    from parsec_python.acceleration.SCF.moving_sectors import moving_sectors_setting, plan_moving_sectors

    moving_sectors_setting()
    relaxation = getattr(translation, 'relaxation', None)
    manual_run = relaxation is not None and relaxation.method == 'manual'
    if getattr(translation, 'molecular_dynamics', None) is None and not manual_run:
        return None
    if serial_control or hybrid or supercell or not one_sector:
        return None
    if getattr(getattr(translation.problem, 'scf', None), 'spin_polarized', False):
        # Two spin channels keep what they did before on the ranks (one sector of the identity of both channels whose
        # basis the ranks share, _spin_moves_without_group): PARSEC_MOVING_SPIN_SECTORS takes them into the sectors in
        # one process only. Its value is read so that one it does not know is refused here too.
        from parsec_python.acceleration.SCF.moving_sectors import moving_spin_sectors_setting

        moving_spin_sectors_setting()
        return None
    manual = None
    if manual_run and moving_sectors_setting() != 'off':
        from parsec_python.Relaxation.run import manual_structures

        try:
            manual = manual_structures(translation, translation.source.parent)
        except (OSError, ValueError):
            # (reported where the movements read manual.dat, as before: no plan)
            return None
    plan, _reason = plan_moving_sectors(translation, dynamics_restart=dynamics_restart, manual=manual,
                                        mpi_requested=False, symmetry_argument=symmetry_argument)
    if plan is None:
        return None
    if manual_run and relaxation.max_movements > 0 and manual is None:
        return None
    if plan.periodic:
        from parsec_python.acceleration.cli import periodic_sector_forces_refusal

        # (what keeps the full grid on main.py keeps one sector of the identity here: point charges, the Fortran-derived
        # routines under their switch, PARSEC_PERIODIC_SECTOR_FORCES=off, ...)
        if periodic_sector_forces_refusal(translation, supercell=supercell, moving_sectors=True) is not None:
            return None
    return plan


def _moving_tracker(plan, translation, context, backend, cache, write):
    """The :class:`..SCF.moving_sectors.MovingSectors` of the root, whose preparations every rank makes.

    A structure that leaves the group of the sectors (or a start that does not keep it) is prepared again on the root
    after the root has told the other ranks to do the same (``MPISectorContext.reprepare`` with ``moving``: each
    applies the atoms to its own input, whose pseudopotential files it read), and the densities of the new sectors are
    summed over the ranks, as the runner set up those of the first preparation.  Without a context (one process) the
    root alone prepares.
    """
    from parsec_python.acceleration.driver import prepare_single_point
    from parsec_python.acceleration.SCF.moving_sectors import MovingSectors

    def prepare(problem, *, symmetry, constraints, fixed):
        if context is not None:
            context.reprepare(dict(moving=True, atoms=tuple(problem.atoms),
                                   recenter_geometry=bool(problem.recenter_geometry), backend=backend,
                                   symmetry=symmetry, symmetry_cache_directory=cache, symmetry_fixed_atoms=fixed,
                                   symmetry_constraints=tuple(constraints)))
        prepared = prepare_single_point(problem, backend=backend, symmetry=symmetry, symmetry_cache_directory=cache,
                                        symmetry_fixed_atoms=fixed, sector_forces=False,
                                        symmetry_constraints=tuple(constraints),
                                        **({} if context is None else {'mpi_context': context}))
        if context is not None:
            from parsec_python.acceleration.experimental.mpi_scf import MPISymmetryDensityBuilder

            prepared.orbital_density_builder = MPISymmetryDensityBuilder(
                prepared.orbital_density_builder, context, prepared.backend.symmetry_eigensolver)
        return prepared

    molecular_dynamics = getattr(translation, 'molecular_dynamics', None)
    return MovingSectors(plan, translation.problem, prepare=prepare, write=write,
                         time_step=None if molecular_dynamics is None else molecular_dynamics.time_step)


def _ranks_per_node_of_launch() -> int:
    """Ranks per node that Slurm started (``SLURM_NTASKS_PER_NODE``, e.g. ``4`` or ``4(x2)``); 1 outside Slurm."""
    raw = os.environ.get('SLURM_NTASKS_PER_NODE', '1').strip()
    try:
        return max(int(raw.split('(')[0].split(',')[0]), 1)
    except ValueError:
        return 1


def execute(args, cp, comm, MPI, initialization_seconds, initial_affinity=None):
    import numpy as np
    from parsec_python.Input import parse_parsec_input
    from parsec_python.cli import save_result_archive
    from parsec_python.acceleration.cli import (_RunLog, _fortran_sector_forces_line, _periodic_sector_forces_line,
                                                _symmetry_cache_directory)
    from parsec_python.acceleration.Output import AcceleratedTextReporter
    from parsec_python.acceleration.backends.cupy_capture import capture_statistics
    from parsec_python.acceleration.driver import (hartree_boundary_check_seconds, ionic_backend, prepare_single_point,
                                                   run_scf)
    from parsec_python.cli import relaxation_exit_code
    from parsec_python.Relaxation.run import (move_flag_subgroup_setting, relaxation_header_lines, restart_structure,
                                              run_recorded_relaxation, run_single_point_with_forces,
                                              symmetry_decision, symmetry_fixed_atoms)
    from parsec_python.acceleration.experimental.mpi_scf import MPISectorContext, MPISymmetryDensityBuilder

    affinity_restorations = int(_restore_affinity(initial_affinity))
    rank, size = comm.rank, comm.size
    if args.serial_control and size != 1:
        raise ValueError('--serial-control requires exactly one MPI rank')
    hosts = comm.allgather(socket.gethostname())
    # The ranks of this node divide the host room of the saved columns of a growing sector among them
    # (PARSEC_CUPY_SECTOR_WARM_GROWTH_HOST=node, Eigensolvers/sector_growth.host_room): each would see all of it.
    from parsec_python.acceleration.Eigensolvers.sector_growth import set_host_processes, warm_growth_host_setting

    warm_growth_host_setting()
    set_host_processes(hosts.count(socket.gethostname()))
    if _nested_launch(args):
        # Every rank looked for the GPU transport layer in its own process before MPI_Init (main); the exchanges
        # of a nested group must travel alike on every rank, so a launch whose nodes answered differently stops.
        flags = comm.allgather(os.environ.get('MPICH_GPU_SUPPORT_ENABLED', '0'))
        if len(set(flags)) != 1:
            raise RuntimeError('the ranks of this launch disagree on MPICH_GPU_SUPPORT_ENABLED '
                               f'({", ".join(f"rank {index}: {flag}" for index, flag in enumerate(flags))}): '
                               'libmpi_gtl_cuda is loaded on some nodes only; use one software environment on '
                               'every node or PARSEC_MPI_SHARED_TRANSPORT=host')
    # One rank per node divides the symmetry sectors among the nodes; several ranks per node, one GPU each,
    # share the basis of the single sector of a run without symmetry, or the sectors of a symmetric run in groups
    # of ranks that may span nodes and, after a CHEBFF first solve, solve several sectors one after another
    # (Eigensolvers/mpi_shared_basis.py, experimental/mpi_scf.sector_rank_plan; placed by size unless
    # PARSEC_SECTOR_PLACEMENT=cyclic).
    per_node = {host: hosts.count(host) for host in hosts}
    shared_ranks = size > 1 and max(per_node.values()) > 1
    if shared_ranks and len(set(per_node.values())) != 1:
        raise ValueError('several MPI ranks per node must be the same number on every node')
    if shared_ranks and (len(args.devices) != 1 or args.serial_control):
        raise ValueError('with several ranks per node every rank takes one GPU: launch with --devices 0 and '
                         'CUDA_VISIBLE_DEVICES set per rank (scripts/run_multi_gpu_scf.sh --rank-per-gpu)')

    translation = parse_parsec_input(args.input, pseudopotential_directory=args.pp_dir)
    if getattr(translation.problem.mixing, 'preconditioner', 'none') == 'ldos':
        # Mixing_Preconditioner: ldos needs a second density of the states of every solve, which the density command
        # of this runner does not give (it releases the results of the solve): an input error on every rank alike,
        # before any preparation (Mixer/ldos_preconditioner.py).
        if comm.rank == 0:
            print('Input error: Mixing_Preconditioner: ldos is not implemented on the MPI full-SCF runner (its '
                  'density builder gives one density per solve); run it in one process, or with k-points under '
                  '--mpi of the command line', file=sys.stderr, flush=True)
        return 2
    if getattr(translation.problem.mixing, 'class_rule', 'none') != 'none':
        # The class rule of a bulk cell (Mixer/metal_class.py) builds the LDOS of its checks, which the density command
        # of this runner does not give: the plain mixer here, as before the rule, and no line of the rule in the output.
        from dataclasses import replace as _replace
        _problem = translation.problem
        translation = _replace(translation, problem=_replace(_problem, mixing=_replace(_problem.mixing, class_rule='none')))
    if args.mlff is not None:
        from parsec_python.MLFF import apply_mlff_option
        translation = apply_mlff_option(translation, args.mlff)
    # PARSEC_KPOINT_SUPERCELL (auto by default: a single point whose estimated difference of the kinetic forms is
    # small; on: wherever it applies): a mesh of the time-reversal invariant k-points as the Gamma point of the
    # supercell (parsec_python/SCF/kpoint_supercell.py; the same energies with the Bloch kinetic term). The
    # decision reads the input alone: every rank takes the same one.
    from parsec_python.SCF.kpoint_supercell import (
        cell_result_view as _cell_result_view,
        energies_per_cell as _energies_per_cell,
        kpoint_supercell_setting as _supercell_setting,
        per_cell_lines as _per_cell_lines,
        trim_supercell_route as _trim_supercell_route,
        validate_settings as _validate_supercell_settings,
    )
    from parsec_python.acceleration.driver import periodic_sector_refusal as _sector_refusal
    from parsec_python.MolecularDynamics.run import (restart_structure as dynamics_restart_structure,
                                                     run_recorded_molecular_dynamics)

    _validate_supercell_settings()
    # PARSEC_KPOINT_SUPERCELL=auto: Relax_Restart, or --restart-from, and the restart of a dynamics run replace the
    # coordinates of the input on every rank alike before the route of a mesh, whose supercell is then made of the
    # atoms they give (on and off keep the order of before below; on's relaxations write the files of the supercell).
    early_restarts = None
    if _supercell_setting() == 'auto':
        _input_problem = translation.problem
        translation, _relax_restart, _restart_notes = restart_structure(
            translation, translation.source.parent,
            None if args.restart_from is None else args.restart_from.expanduser().resolve())
        translation, _dynamics_restart, _dynamics_notes = dynamics_restart_structure(translation,
                                                                                    translation.source.parent)
        early_restarts = (_relax_restart, _dynamics_restart, [*_restart_notes, *_dynamics_notes],
                          translation.problem is not _input_problem)
    _trim_route = _trim_supercell_route(translation, refusal=_sector_refusal, device='gpu')
    _mesh_problem = translation.problem
    _mesh_atoms = len(translation.problem.atoms)
    _found_supercell = (_trim_route.problem, _trim_route.repeats) if _trim_route.taken else None
    if _trim_route.note is not None and rank == 0:
        print(_trim_route.note, flush=True)
    if _found_supercell is not None:
        from dataclasses import replace as _replace

        translation = _replace(translation, problem=_found_supercell[0])
    # A bulk cell at the Gamma point runs in the sectors of its point group or as one sector of the identity shared
    # by the ranks; every other periodic
    # calculation is refused here by name, on every rank alike, before anything is prepared.
    periodic = translation.problem.periodic_cell is not None
    # PARSEC_PERIODIC_SECTOR_FORCES (acceleration.cli) and PARSEC_FORTRAN_SECTOR_FORCES, read in every run so that a
    # value they do not know is refused.
    from parsec_python.acceleration.cli import periodic_sector_forces_setting
    from parsec_python.acceleration.Forces.sector_symmetry import fortran_sector_forces_setting
    from parsec_python.acceleration.SCF.gamma_spin import spin_sector_forces_setting

    periodic_sector_forces_setting()
    fortran_sector_forces_setting()
    # (and the switches of the local forces of a cell, used after the first SCF: PARSEC_PERIODIC_LOCAL_ORBITS,
    # PARSEC_PERIODIC_LOCAL_BALLS and their siblings)
    from parsec_python.acceleration.Forces.periodic_local import validate_local_force_settings

    validate_local_force_settings()
    # (and PARSEC_SPIN_SECTOR_FORCES: _refuse_spin_ionic_steps)
    spin_sector_forces_setting()
    # PARSEC_MPI_NESTED_SHARING (experimental/mpi_scf.py), read in every run so that a value it does not know is
    # refused before anything is prepared.
    from parsec_python.acceleration.experimental.mpi_scf import nested_sharing_setting

    nested_sharing_setting()
    # PARSEC_CUPY_SECTOR_POOL_MIN_BYTES (Eigensolvers/symmetry.process_pool_min_bytes) and
    # PARSEC_MPI_SECTOR_POOL_MIN_GAIN (experimental/mpi_scf.runner_pool_min_gain, since 2026-11-22): the floor of the
    # device pool of the GPUs of a rank (MPISectorContext.pool_floor), read here so that a value they do not know is
    # refused first.
    from parsec_python.acceleration.Eigensolvers.symmetry import process_pool_min_bytes
    from parsec_python.acceleration.experimental.mpi_scf import runner_pool_min_gain

    process_pool_min_bytes()
    runner_pool_min_gain()
    _refuse_unsupported_periodic(translation, supercell=_found_supercell is not None)
    if getattr(translation, 'polarizability_field', None) is not None:
        # Refused rather than ignored: the seven field loops run in one process (main.py).
        raise ValueError('Polarizability is not available in the full-SCF runner: run it with '
                         'parsec_python/main.py, which runs its seven field loops in one process')
    if getattr(translation, 'energy_refinement', None) is not None:
        # Refused rather than ignored: the orbitals of this runner stay divided among ranks and devices.
        raise ValueError('Energy_Refinement is not available in the full-SCF runner, whose orbitals stay divided '
                         'among ranks: run the refinement with parsec_python/main.py')
    # Restart_Run: the root loads the stored potential of parsec.dat after the preparation, as main.py does
    # (_restart_rules, _load_restart_start); refused or stopped here, on every rank alike, where it cannot.
    translation, restart_rule_notes = _restart_rules(translation, comm, serial_control=args.serial_control)
    # A hybrid functional: the ranks divide the sectors, each basis on one device, and every GPU of every rank
    # solves pair densities of the exchange (SCF/hybrid_mpi.py); a rank may own no sector.
    hybrid = bool(getattr(translation.problem.scf, 'is_hybrid', False))
    # (with PARSEC_CUPY_DISTRIBUTED_FILTER=0 where the 1 is the default of the launch script, before anything reads
    # it: hybrid_launch_filter)
    launch_filter_note = hybrid_launch_filter(hybrid)
    if launch_filter_note is not None and rank == 0:
        print(launch_filter_note, flush=True)
    # A spin-polarized calculation divides the sectors of both channels (Spin_Symmetry_Sectors): single points, and
    # forces and relaxations that keep the sectors (PARSEC_SPIN_SECTOR_FORCES=auto); the driver refuses one whose
    # channels stay on the full grid.
    _refuse_spin_ionic_steps(translation, size, supercell=_found_supercell is not None)
    if early_restarts is None:
        # Relax_Restart, or --restart-from, replaces the coordinates of the input on every rank alike.
        problem_of_input = translation.problem
        translation, relax_restart, restart_notes = restart_structure(
            translation, translation.source.parent,
            None if args.restart_from is None else args.restart_from.expanduser().resolve())
    else:
        relax_restart, dynamics_restart, restart_notes, restarted = early_restarts
    # No point group for manual movements, or where the movable flags do not respect it. One rank can still
    # solve such a run as the single sector of the identity, whose basis the GPUs of its node then share.
    from parsec_python.acceleration.driver import single_sector_setting
    # A hybrid's ranks need not share a basis: the sector lies on the root's first device and the other ranks
    # solve pair densities of its exchange.
    # With one rank per node the ranks share that sector over all their GPUs where nested sharing applies
    # (PARSEC_MPI_NESTED_SHARING, a CHEBFF first solve: experimental/mpi_scf.nested_sharing_applies).
    from parsec_python.acceleration.experimental.mpi_scf import nested_sharing_applies

    first_solve_divides = str(getattr(getattr(translation.problem, 'eigensolver', None), 'method',
                                      '')).strip().lower() == 'chebff'
    node_sharing = nested_sharing_applies(size, len(args.devices), gpu_per_rank=shared_ranks, exchange=hybrid,
                                          divided=first_solve_divides)
    one_sector = (single_sector_setting() != 'off' and (size == 1 or shared_ranks or hybrid or node_sharing)
                  and not args.serial_control)
    if translation.molecular_dynamics is not None and not args.serial_control and not one_sector:
        # The ranks of this runner divide the symmetry sectors, and molecular dynamics uses no symmetry.
        raise ValueError('molecular dynamics uses no symmetry and so cannot be divided among the sectors of '
                         'one rank per node: run it with one rank (one node), or with one rank per GPU, '
                         'whose ranks share the basis of its one sector')
    if early_restarts is None:
        translation, dynamics_restart, dynamics_notes = dynamics_restart_structure(translation,
                                                                                   translation.source.parent)
        restart_notes = [*restart_notes, *dynamics_notes]
        # computed where the former code read it (relax_initial_structure below): the restarts changed the problem
        restarted = translation.problem is not problem_of_input
    restart_notes = [*restart_notes, *restart_rule_notes]
    if launch_filter_note is not None:
        restart_notes = [*restart_notes, f' {launch_filter_note}']
    if _found_supercell is not None:
        restart_notes = [*restart_notes, f' {_trim_route.note}']
    # PARSEC_MOVING_SECTORS (SCF/moving_sectors.py, since 2026-11-22 on the ranks): molecular dynamics and manual
    # movements in the sectors of the group their structures keep, checked at every structure, as main.py takes them,
    # on the layouts that hold one sector of the identity, where a structure that leaves the group goes.
    moving_plan = _moving_plan(translation, args.symmetry, dynamics_restart=dynamics_restart, one_sector=one_sector,
                               hybrid=hybrid, serial_control=args.serial_control,
                               supercell=_found_supercell is not None)
    # PARSEC_SYMMETRIZE_POSITIONS=on: the positions averaged over the group found within PARSEC_SYMMETRY_ATOM_TOLERANCE,
    # on every rank alike (off, the default: as given; a TRIM supercell is averaged as the cell it is solved as).
    from parsec_python.Forces.position_symmetry import symmetrize_input_positions

    translation, position_notes = symmetrize_input_positions(translation)
    restart_notes = [*restart_notes, *position_notes]
    # PARSEC_MOVE_FLAG_SUBGROUP, read in every run so that a value it does not know is refused on every rank alike.
    move_flag_subgroup_setting()
    # and PARSEC_RUNNER_FORTRAN_FIXED_SECTORS (with PARSEC_MOVING_SECTORS, which it reads)
    from parsec_python.acceleration.SCF.moving_sectors import moving_sectors_setting, runner_fortran_fixed_setting

    runner_fortran_fixed_setting()
    moving_sectors_setting()
    # PARSEC_BFGS_FIRST_STEP likewise: the root moves the atoms, but every rank refuses a value it does not know.
    from parsec_python.Relaxation.domove import bfgs_first_step_setting

    bfgs_first_step_setting()
    # PARSEC_STATES_CLOSE_MULTIPLET (SCF/state_extension.py) likewise.
    from parsec_python.SCF.state_extension import close_multiplet_setting

    close_multiplet_setting()
    # PARSEC_EXCHANGE_OCCUPATION_CUT (V_xc/exact_exchange.py) likewise.
    from parsec_python.V_xc.exact_exchange import exchange_occupation_cut_setting

    exchange_occupation_cut_setting()
    # PARSEC_FOCK_DIIS_TAIL (SCF/fock_diis.py) likewise: every rank's exchange service stores the window.
    from parsec_python.SCF.fock_diis import fock_diis_tail_setting

    fock_diis_tail_setting()
    # PARSEC_FOCK_DEXX_FLOOR and PARSEC_FOCK_SPIN_STABILITY (SCF/fock_stability.py) likewise: the root's Fock loop.
    from parsec_python.SCF.fock_stability import dexx_floor_setting, spin_stability_setting

    dexx_floor_setting()
    spin_stability_setting()
    # PARSEC_FERMI_GAP_ROOT (Occupations/fermi_dirac.py) likewise: every rank places the Fermi level alike.
    from parsec_python.Occupations.fermi_dirac import fermi_gap_root_setting

    fermi_gap_root_setting()
    # PARSEC_FILTER_DEGREE_STALL and PARSEC_APPROACH_CRITERION (SCF/filter_degree.py) likewise: every rank
    # lowers and restores the degree alike.
    from parsec_python.SCF.filter_degree import approach_criterion_setting, filter_degree_stall_setting

    filter_degree_stall_setting()
    approach_criterion_setting()
    # The mixer switches (Mixer/schemes.py) likewise: every rank mixes alike.
    from parsec_python.Mixer.schemes import validate_mixer_switches

    validate_mixer_switches()
    # PARSEC_FILTER_DEGREE_PLAN (Eigensolvers/filter_plan.py) likewise: every rank plans the filter degrees alike.
    from parsec_python.Eigensolvers.filter_plan import (
        filter_degree_plan_setting,
        first_solve_locking_setting,
        kpoint_filter_merge_setting,
    )

    filter_degree_plan_setting()
    first_solve_locking_setting()
    kpoint_filter_merge_setting()
    # PARSEC_SPIN_SCF_START and PARSEC_SPIN_FIRST_SOLVE (SCF/spin_polarized.py) likewise: every rank starts alike.
    from parsec_python.SCF.spin_polarized import spin_first_solve_setting, spin_scf_start_setting

    spin_scf_start_setting()
    spin_first_solve_setting()
    # PARSEC_SPIN_SRE_TEST (SCF/spin_residual.py) likewise: an unknown value is refused on every rank before the SCF.
    from parsec_python.SCF.spin_residual import spin_sre_test_setting

    spin_sre_test_setting()
    # PARSEC_GGA_NUCLEAR_GRADIENT (V_xc/nuclear_gradient.py) likewise: every rank corrects the density gradient alike.
    from parsec_python.V_xc.nuclear_gradient import forces_refusal, nuclear_gradient_setting

    nuclear_gradient_setting()
    # PARSEC_GGA_HOLE_WEIGHT (V_xc/hole_weight.py) likewise: every rank weights the same points.
    from parsec_python.V_xc.hole_weight import hole_weight_setting

    hole_weight_setting()
    # PARSEC_NONCOLLINEAR_GGA_FRAME (V_xc/noncollinear.py) likewise: every rank takes the same frame.
    from parsec_python.V_xc.noncollinear import noncollinear_gga_frame_setting

    noncollinear_gga_frame_setting()
    refusal = forces_refusal(translation)
    if refusal is not None:
        raise ValueError(refusal)
    use_symmetry, symmetry_note = symmetry_decision(translation)
    # Whether the atoms stay in the point group of the first structure, which Ignore_Symmetry does not tell.
    # The command line may overrule that keyword, but not a run that leaves the group.
    keeps_group, group_note = symmetry_decision(replace(translation, ignore_symmetry=False))
    if args.symmetry == 'on' and not keeps_group and not periodic:
        raise ValueError('--symmetry on cannot be used here: '
                         + (group_note or 'manual movements and molecular dynamics use no symmetry'))
    symmetry = (args.symmetry if args.symmetry is not None and (keeps_group or args.symmetry == 'off')
                else ('auto' if use_symmetry else 'off'))
    # Foldblock_Side_Length 2 of a cluster: the group of its domain of whole blocks on PARSEC 1.5's grid without
    # shift (PARSEC_FOLDBLOCK_SYMMETRY=auto, SCF/symmetry_off_inputs.py; off: no group, as before).  Polarizability
    # (refused above) and point charges (refused by the driver under MPI) keep their groups in main.py only.
    # (kept_group_reasons gives none for a relaxation whose Move_Flag the group of the atoms does not respect, and for
    # spinors.)
    from ..SCF.symmetry_off_inputs import (kept_group_note, kept_group_reasons, kept_group_warnings,
                                           read_settings as symmetry_off_settings)
    symmetry_off_settings()
    kept_reasons = kept_group_reasons(translation)
    if symmetry == 'off' and args.symmetry != 'off' and kept_reasons == ('foldblock',):
        symmetry = 'auto'
        restart_notes = [*restart_notes, kept_group_note(kept_reasons)]
    else:
        kept_reasons = ()
    if moving_plan is not None and not moving_plan.periodic:
        # A cluster: the sectors of the group its plan keeps (the pseudo-atoms of the state of the integrator or of
        # the structures of manual.dat go to the preparation below); the NOTE of a cell names the operations of its
        # sectors once they are found (MovingSectors.check_start).
        symmetry = 'auto'
        restart_notes = [*restart_notes, moving_plan.note()]
    # A periodic cell (a bulk cell at Gamma, the rest was refused above): the parser keeps no point group for a cell
    # (use_symmetry: its forces are not symmetrized), but the driver looks for the point group of the cell about its
    # origin (PARSEC_PERIODIC_SYMMETRY) and solves its sectors, also for forces and a relaxation, or one sector of
    # the identity.
    if periodic:
        symmetry = _periodic_solver_symmetry(translation, args.symmetry, symmetry,
                                             supercell=_found_supercell is not None,
                                             moving_sectors=moving_plan is not None)
    # Forces or moves of a cell averaged over the group of its sectors: the cell keeps its sectors below the size floor
    # of one process too (PARSEC_PERIODIC_SECTOR_FLOOR applies to an SCF alone; --serial-control), as on main.py.
    sector_forces = bool(periodic and symmetry != 'off' and (
        getattr(translation, 'compute_forces', False) or getattr(translation, 'relaxation', None) is not None
        or getattr(translation, 'molecular_dynamics', None) is not None)
        and _periodic_sector_forces_refusal(translation, supercell=_found_supercell is not None,
                                            moving_sectors=moving_plan is not None) is None)
    if moving_plan is not None:
        # The molecular dynamics and manual movements of PARSEC_MOVING_SECTORS=auto keep the floor of the sectors of an
        # SCF (their structures need no average on the full grid), which their plan checked; on keeps the sectors at
        # any size, as main.py does.
        from parsec_python.acceleration.SCF.moving_sectors import moving_sectors_setting

        sector_forces = sector_forces and moving_sectors_setting() == 'on'
    # Forces are symmetrized where the calculation itself uses the group; those of a cell are decided once it is
    # prepared (_periodic_force_symmetry).
    symmetrize_forces = keeps_group and symmetry != 'off'
    # Spin-polarized forces or moves without a point group (molecular dynamics, manual movements, Move_Flag against the
    # group, Ignore_Symmetry, --symmetry off): both channels as one sector of the identity whose basis the ranks share
    # (prepare_single_point's spin_identity_sector, the layout of the shared spin fallback), where main.py takes the
    # full grid; under PARSEC_SPIN_SECTOR_FORCES=off refused on several ranks and by the driver, as before 2026-11-21.
    spin_identity = bool(not args.serial_control and symmetry == 'off'
                         and _spin_moves_without_group(translation, supercell=_found_supercell is not None))
    if spin_identity:
        restart_notes = [*restart_notes, (
            f'NOTE: {_periodic_run_name(translation)} of this spin-polarized run uses no point group: both channels '
            'are solved as one sector of the identity whose basis '
            + ('the MPI ranks share' if size > 1 else 'the GPUs of the rank share')
            + ' (PARSEC_SPIN_SECTOR_FORCES=auto; main.py solves them on the full grid)')]
    if periodic and translation.problem.scf.spin_polarized and not args.serial_control and not spin_identity:
        # Both channels of a spin cell take the abelian sectors of its group on the ranks, never the shared sector of
        # the identity: a cell that is prepared without a detection has none. Refused here, before any preparation;
        # the driver refuses a cell whose detection finds none right after it (spin_cell_group_refusal).
        from parsec_python.acceleration.driver import spin_cell_group_refusal
        from parsec_python.acceleration.Symmetry import periodic_symmetry_setting

        if symmetry == 'off':
            reason = _periodic_sector_forces_refusal(translation, supercell=_found_supercell is not None)
            raise ValueError(spin_cell_group_refusal(
                'it is prepared without symmetry' + (f' ({symmetry_note or reason})' if symmetry_note or reason
                                                     else '')))
        if periodic_symmetry_setting() == 'off':
            raise ValueError(spin_cell_group_refusal('PARSEC_PERIODIC_SYMMETRY=off'))
    from parsec_python.acceleration.experimental.mpi_scf import (single_sector_layout_refusal,
                                                                 single_sector_node_layout_setting)

    # (read in every run, so that a value it does not know is refused)
    single_sector_node_layout_setting()
    if periodic and not args.serial_control:
        # A cell under PARSEC_PERIODIC_SYMMETRY=off is one sector of the identity: with one rank per node on several
        # nodes it would lie on the first GPU of each node (the driver refuses a cell or cluster whose detection
        # finds no group in the same way, after the detection), unless nested sharing spreads it over every GPU
        # of every node (a CHEBFF first solve, PARSEC_MPI_NESTED_SHARING other than off: nested_sharing_applies).
        from parsec_python.acceleration.Symmetry import periodic_symmetry_setting

        if periodic_symmetry_setting() == 'off':
            layout_refusal = single_sector_layout_refusal(1, size, len(args.devices), gpu_per_rank=shared_ranks,
                                                          exchange=hybrid, divided=first_solve_divides)
            if layout_refusal is not None:
                raise ValueError(layout_refusal)
    if symmetry == 'off' and not args.serial_control and not one_sector:
        # The ranks of this runner divide the symmetry sectors. A cell names why its forces or moves take one
        # sector of the identity.
        reason = symmetry_note or (_periodic_sector_forces_refusal(translation, supercell=_found_supercell is not None)
                                   if periodic else None)
        raise ValueError('this run uses no point-group symmetry'
                         + (f' ({reason})' if reason else '')
                         + ', so its sectors cannot be divided among ranks: run it with one rank (one node), '
                         'with one rank per GPU, or on one node with --serial-control')
    # As in acceleration.cli: none unless --symmetry-cache names its directory.
    cache = _symmetry_cache_directory(args)
    output = args.output_dir.resolve()
    log_path, archive_path, timing_path = output/'parsec.out', output/'parsec_python_results.npz', output/'timing.json'
    protected = {translation.source.resolve(), *(item.path.resolve() for item in translation.problem.pseudopotentials.values())}
    if any(path in protected for path in (log_path, archive_path, timing_path)):
        raise ValueError('output would overwrite physical input')
    if any(path.exists() for path in (log_path, archive_path, timing_path)):
        raise FileExistsError('use a new output directory; previous SCF artifacts are protected')
    inputs = {str(path): _digest(path) for path in sorted(protected)}
    source = _source_provenance() if rank == 0 else None
    # The contents are compared, by file name: ranks may read the same files from copies at other paths
    # (a tree unpacked on the local disk of each node).
    contents = sorted((Path(path).name, digest) for path, digest in inputs.items())
    identical_inputs = comm.allgather(contents)
    if any(item != contents for item in identical_inputs):
        raise ValueError('input or pseudopotential content differs across ranks')
    _require_same_domain(comm.allgather(_parsed_domain(translation)))
    if translation.mlff is not None:
        # Initial_Structure: mlff: the root relaxes the structure with the force field, and every rank takes it.
        from parsec_python.MLFF import relax_initial_structure, with_positions
        outcome = None
        if rank == 0:
            try:
                output.mkdir(parents=True, exist_ok=True)
                relaxed, mlff_notes = relax_initial_structure(
                    translation, output, restarted=restarted,
                    progress=None if args.quiet else print)
                outcome = ('done', np.array([atom.position for atom in relaxed.problem.atoms]), mlff_notes)
            except Exception as error:
                outcome = ('failed', f'{type(error).__name__}: {error}', [])
        outcome = comm.bcast(outcome, root=0)
        if outcome[0] == 'failed':
            raise RuntimeError(f'MLFF error: {outcome[1]}')
        translation = with_positions(translation, outcome[1])
        restart_notes = [*restart_notes, *outcome[2]]
    context = None if args.serial_control else MPISectorContext(comm, exchange=hybrid)
    if context is not None:
        # A basis that the ranks share takes the Ritz step with each rank's row block in the memory of its columns
        # (mpi_shared_basis.shared_ritz_route, block): one share of the basis per rank, where the rounds of a cell
        # held two and the row blocks of a cluster three. PARSEC_MPI_SHARED_RITZ=rounds or rows restores those.
        context.shared_ritz_route = 'block'
        # One GPU per rank: more ranks than the sectors of a symmetric run share them in groups.
        context.gpu_per_rank = shared_ranks
        # The GPUs of each rank: with one rank per node, the ranks of a group share bases over all of them
        # (PARSEC_MPI_NESTED_SHARING, Eigensolvers/mpi_nested_basis.py).
        context.node_devices = len(args.devices)
        # A CHEBFF first solve divides each shared basis among the ranks of its group, so that a group may solve
        # several sectors one after another where that balances the ranks better (PARSEC_SECTOR_PLACEMENT=size,
        # experimental/mpi_scf.sector_rank_plan); after another one every rank holds the whole bases of its group.
        context.divided_bases = str(getattr(getattr(translation.problem, 'eigensolver', None), 'method',
                                            '')).strip().lower() == 'chebff'
        # Where the start vectors are drawn on the GPU or the distributed filter runs (PARSEC_CUPY_DEVICE_RANDOM=1,
        # PARSEC_CUPY_DISTRIBUTED_FILTER=1: the launch settings) the GPUs of a rank take the device pool for its
        # sectors only where the mean sector gives each at least PARSEC_CUPY_SECTOR_POOL_MIN_BYTES of basis, the rule
        # of one process (main.py), and, since 2026-11-22, where the pool saves at least PARSEC_MPI_SECTOR_POOL_MIN_GAIN
        # of the fullest GPU of the disjoint groups; 0 together with PARSEC_MPI_SECTOR_POOL_MIN_GAIN=0.05 restores the
        # memory rule alone, as before 2026-11-21, which the code defaults of both switches keep
        # (experimental/mpi_scf.runner_pool_floor_applies, _pool_floor_groups).
        from parsec_python.acceleration.experimental.mpi_scf import runner_pool_floor_applies

        context.pool_floor = runner_pool_floor_applies()
    if context is not None and comm.size > 1:
        # An error of some ranks inside a step of a shared basis leaves the others in a collective that no
        # command of the context reaches: report it here and end the job (mpi_shared_basis.set_failure_handler).
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import set_failure_handler

        def end_the_job(group, error):
            print(f'FULL_SCF_FAILED rank={comm.rank}: in a step of the shared basis: {type(error).__name__}: {error}',
                  file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()
            comm.Abort(1)

        set_failure_handler(end_the_job)
    memory = []
    if context is not None:
        # Every rank records the memory of its devices after each forces command: the nonlocal force terms of its
        # sectors, the root's with its local terms before them (the pools keep what they reserved).
        context.command_observer = lambda command, count: memory.append(
            _observe_memory(cp, args.devices, f'{command}_{count}'))
    # As in acceleration.cli, this clock begins after imports, input parsing
    # and output-path resolution. All rank readiness/preparation waits follow.
    # The default rule of the sphere ran inside the parsing: its seconds on
    # this rank are counted. There are none for an input with a radius.
    started = time.perf_counter()-translation.domain_rule_seconds
    reporter = None
    log_manager = _RunLog(log_path if rank == 0 else None, quiet=args.quiet or rank != 0)
    with log_manager as log, ExitStack() as leaving:
        if rank == 0:
            # (A kept fold-block group: the symmetry block of PARSEC 1.5 for the input, as in acceleration.cli.)
            reporter = AcceleratedTextReporter(log.write, translation,
                                               symmetry_mode=None if kept_reasons else symmetry)
            if _found_supercell is not None and _trim_route.cell_files:
                # PARSEC_KPOINT_SUPERCELL=auto: the energy lines of the cell of the input, as the k-points give them
                reporter.reference.cells_in_report = int(np.prod(_found_supercell[1]))
            # The reporter may run a host thread beside the SCF, which its report ends: it ends here on every
            # other way out.
            leaving.callback(reporter.close)
            reporter.header()
            for warning in kept_group_warnings(translation.warnings, kept_reasons):
                log.write(f'WARNING: {warning}')
            if symmetry_note is not None:
                log.write(f'WARNING: {symmetry_note}')
            for note in restart_notes:
                log.write(note)
            if translation.relaxation is not None:
                log.write('\n'.join(relaxation_header_lines(translation)))
            if translation.output_all_states:
                log.write('BENCHMARK: Output_All_States overridden false; no full orbital materialization/archive.')
            mode = ('serial production control' if args.serial_control
                    else 'MPI symmetry sectors and the exchange of a hybrid on every GPU' if hybrid
                    else 'MPI symmetry sectors shared by groups of ranks' if shared_ranks and symmetry != 'off'
                    else 'one sector shared by the ranks' if shared_ranks else 'MPI symmetry sectors')
            # Whether ranks of several GPUs share a sector is known once the sectors are configured: the line of
            # _nested_sharing_line after the preparation says so.
            if periodic and not args.serial_control:
                mode = ('a periodic cell at the Gamma point: the sectors of its point group or one sector of the '
                        'identity' + (', shared by the ranks' if shared_ranks else ''))
            if hybrid and not args.serial_control:
                from parsec_python.acceleration.SCF.hybrid_mpi import exchange_transport
                transport = ('host-fields and ' + ('device' if exchange_transport() == 'cuda' else 'host-staged')
                             + ' exchange orbitals')
            else:
                transport = ('host-fields and ' + ('device' if os.environ.get('MPICH_GPU_SUPPORT_ENABLED') == '1'
                                                   else 'host-staged') + ' orbital exchanges'
                             if shared_ranks else 'host-fields')
            log.write(f'Full SCF mode: {mode}; '
                      f'{size} ranks on {len(set(hosts))} nodes, {size*len(args.devices)} GPUs total; '
                      f'devices/rank={args.devices}; MPI transport={transport}')
            if args.serial_control:
                for line in _serial_control_notes(cache):
                    log.write(line)
            log.write()
        readiness_started = time.perf_counter()
        comm.Barrier()
        readiness_seconds = time.perf_counter()-readiness_started
        if periodic:
            # Forces or moving atoms of a cell: its ionic fields and their forces on the device
            # (Forces/periodic_device.py), entered by every rank before it prepares, as acceleration.cli does for
            # main.py, so that the fields of the root are those of main.py. Nothing changes for an SCF alone.
            from parsec_python.acceleration.Forces.periodic_device import periodic_ionic_scope

            leaving.enter_context(periodic_ionic_scope(translation))
        preparation_started = time.perf_counter()
        options = {} if context is None else {'mpi_context': context}
        if sector_forces:
            options['sector_forces'] = True
        if spin_identity:
            options['spin_identity_sector'] = True
        fixed_atoms = symmetry_fixed_atoms(translation)
        if moving_plan is not None:
            # PARSEC_MOVING_SECTORS: the pseudo-atoms of the state or of the structures of a cluster, the operations
            # the sectors of a cell need at least, the atoms that Move_Flag fixes in molecular dynamics
            options['symmetry_constraints'] = moving_plan.constraints
            if moving_plan.minimum_order > 1:
                options['minimum_sector_order'] = moving_plan.minimum_order
            if moving_plan.fixed is not None:
                fixed_atoms = moving_plan.fixed
            if context is not None:
                # the input each rank prepares again with the atoms of a structure that leaves the group
                context.moving_problem = translation.problem
        cp, system, device_records, sampler, cuda_contexts = _prepare_on_devices(
            cp, args.devices,
            lambda: prepare_single_point(translation.problem, backend=args.backend, symmetry=symmetry,
                                         symmetry_cache_directory=cache,
                                         # the fixed atoms of a relaxation that keeps the subgroup respecting
                                         # Move_Flag, a species of their own for the detection
                                         # (PARSEC_MOVE_FLAG_SUBGROUP=auto; None otherwise), alike on every rank
                                         symmetry_fixed_atoms=fixed_atoms, **options),
            memory)
        cuda_initialization_seconds = cuda_contexts['seconds']
        system.materialize_final_wavefunctions = False
        _synchronize(cp, args.devices)
        preparation_seconds = time.perf_counter()-preparation_started
        if system.backend_info.selected != 'cupy':
            raise RuntimeError('full-SCF GPU benchmark may not silently fall back to a CPU backend')
        solver = getattr(system.backend, 'symmetry_eigensolver', None)
        if context is not None and (solver is None or not (context.owned_sectors or context.exchange)):
            raise RuntimeError('MPI full SCF requires the configured symmetry-sector eigensolver')
        # The groups that the ranks attached over all their GPUs (every rank, where sectors are shared that way).
        nested_attachment = _nested_attachment(comm, context, solver)
        # The device-pool decisions of the GPUs of every rank (every rank, where the floor is judged).
        pool_lines = _rank_pool_lines(comm, context)
        if rank == 0:
            # Ranks that share sectors after a CHEBDAV first solve each hold the whole basis: say so.
            shared_note = _shared_first_solve_note(
                context, getattr(getattr(translation.problem, 'eigensolver', None), 'method', 'chebff'))
            if shared_note is not None:
                log.write(shared_note)
            placement_line = _placement_line(context)
            if placement_line is not None:
                log.write(placement_line)
            for pool_line in pool_lines or ():
                # The device pool decisions of the GPUs of the ranks (PARSEC_CUPY_SECTOR_POOL_MIN_BYTES).
                log.write(pool_line)
            nested_line = _nested_sharing_line(context, len(args.devices), nested_attachment)
            if nested_line is not None:
                log.write(nested_line)
        if (translation.compute_forces or translation.relaxation is not None
                or translation.molecular_dynamics is not None):
            # A group that PARSEC_SYMMETRY_ATOM_TOLERANCE took beyond the 1e-6 bohr of the forces and moves in the
            # sectors: refused here, before the SCF, on every rank alike (the root decides), not by the forces after it.
            from parsec_python.acceleration.Forces.sector_symmetry import sector_force_tolerance_refusal

            tolerance_refusal = (sector_force_tolerance_refusal(
                system, moves=translation.relaxation is not None or translation.molecular_dynamics is not None)
                if rank == 0 else None)
            if comm.size > 1:
                tolerance_refusal = comm.bcast(tolerance_refusal, root=0)
            if tolerance_refusal is not None:
                raise ValueError(tolerance_refusal)
        if periodic and (translation.compute_forces or translation.relaxation is not None
                         or translation.molecular_dynamics is not None):
            # The sectors of a point group complete the forces over its full group (every rank decides alike).
            symmetrize_forces = _periodic_force_symmetry(translation, system)
        memory.append(_observe_memory(cp, args.devices, 'after_preparation'))
        ready_started = time.perf_counter()
        if periodic:
            # The rows of the shared basis are the points of this grid on every rank.
            _require_same_cell_grid(comm.allgather(_prepared_cell_grid(system)))
        placement = comm.allgather(dict(hostname=socket.gethostname(), devices=device_records))
        physical_devices = [(row['hostname'], item['pci_bus_id']) for row in placement for item in row['devices']]
        if len(set(physical_devices)) != len(physical_devices):
            raise ValueError('ranks selected duplicate GPUs')
        comm.Barrier()
        preparation_wait_seconds = time.perf_counter()-ready_started
        # Sector and filter-device threads start lazily inside the SCF loop.
        affinity_restorations += int(_restore_affinity(initial_affinity))
        if rank == 0 and affinity_restorations:
            log.write('NOTE: OpenMP binding had pinned the calling thread; its launcher CPU mask '
                      f'({len(initial_affinity)} CPUs) was restored for Python worker threads.')
        prepared_at = time.perf_counter()
        # PARSEC_DEVICE_LIVE_PEAK=1: the peak of the arrays of this thread from here to the end of the run.
        live_peak, live_baseline = (_LivePeak() if _live_peak_requested() else None), {}
        if live_peak is not None:
            for device in args.devices:
                with cp.cuda.Device(device):
                    live_baseline[device] = int(cp.get_default_memory_pool().used_bytes())
            leaving.enter_context(live_peak.hook)
        result = None
        # The rank's own density builder: the root wraps it for the MPI protocol below.
        density_builder = getattr(system, 'orbital_density_builder', None)
        if rank == 0:
            if context is not None:
                system.orbital_density_builder = MPISymmetryDensityBuilder(system.orbital_density_builder, context, solver)
            moving_tracker = None
            if moving_plan is not None:
                # The state of a restart and the structures of manual.dat against the group the ranks found; a run
                # that leaves it is prepared again on every rank (_moving_tracker).
                moving_tracker = _moving_tracker(moving_plan, translation, context, args.backend, cache, log.write)
                moving_tracker.check_start(system)
                if periodic:
                    # (a cell prepared again there has the group of its new sectors, or none)
                    symmetrize_forces = _periodic_force_symmetry(translation, system)
            reporter.setup(system)
            # Restart_Run: the stored potential of parsec.dat starts the first SCF loop, with the restart lines of
            # main.py in parsec.out (_restart_rules decided before the preparation what this runner takes).
            restart = _load_restart_start(translation, system, log)
            def iteration(item):
                reporter.iteration(item)
                # A record without an iteration number (a spin run that leaves the symmetry sectors) has none.
                label = getattr(item, 'iteration', None)
                if label is not None:
                    memory.append(_observe_memory(cp, args.devices, f'iteration_{label}'))
            scf_started = time.perf_counter()
            forces = outcome = dynamics = None
            moves = _ionic_backend_of(translation, ionic_backend, translation.potential_extrapolation, restart)
            if moving_tracker is not None:
                # PARSEC_MOVING_SECTORS: every structure checked against the group, the forces averaged over it
                moves = moving_tracker.wrap(moves)
            if periodic and symmetry != 'off' and (translation.compute_forces or translation.relaxation is not None):
                # The line of main.py for the forces of a cell in the sectors of its point group; G of a relaxation
                # is kept for its first structure by the ionic backend.
                line = _periodic_sector_forces_line(system, moves.symmetry_operations(system)
                                                    if symmetrize_forces else None)
                if line is not None:
                    log.write(line)
                line = _fortran_sector_forces_line(
                    system, translation.movable if translation.relaxation is not None else None)
                if line is not None:
                    log.write(line)
            # Diagnostic: PARSEC_PROFILE_IONIC=<file> profiles the ionic loop of the root rank (cProfile, main
            # thread only) and stores the statistics in <file>.
            profile_path = os.environ.get('PARSEC_PROFILE_IONIC', '').strip()
            profiler = None
            if profile_path and rank == 0 and (translation.molecular_dynamics is not None
                                               or translation.relaxation is not None):
                import cProfile
                profiler = cProfile.Profile()
                profiler.enable()
            try:
                if translation.molecular_dynamics is not None:
                    dynamics = run_recorded_molecular_dynamics(
                        translation, system, moves, reporter, log.write, directory=output, restart=dynamics_restart,
                        **({} if moving_tracker is None else {'after_step': moving_tracker.after_step}))
                    result, forces = dynamics.result, dynamics.forces
                elif translation.relaxation is not None:
                    # Every structure is solved by the ranks as the first one: the root moves the atoms on all of
                    # them, continues its SCF loop from the previous one and collects the forces.
                    outcome = run_recorded_relaxation(translation, system, moves, reporter, log.write,
                                                      directory=output, input_directory=translation.source.parent,
                                                      restart=relax_restart, symmetrize=symmetrize_forces)
                    result = outcome.result
                    forces = outcome.records[-1].forces
                elif translation.compute_forces:
                    result, forces = run_single_point_with_forces(
                        system, _ionic_backend_of(translation, ionic_backend, restart=restart), reporter,
                        symmetrize=symmetrize_forces)
                else:
                    result = run_scf(system, callback=iteration, **({} if restart is None else {'warm_start': restart}))
                if profiler is not None:
                    profiler.disable()
                    profiler.dump_stats(profile_path)
                _synchronize(cp, args.devices)
                scf_completed = time.perf_counter()
                # The solver of the last structure: a spin run whose guard fired holds that of its full grid
                # (PARSEC_SPIN_FALLBACK_SHARED), which the record below describes.
                last_system = (outcome.system if outcome is not None
                               else dynamics.system if dynamics is not None else system)
                solver = getattr(getattr(last_system, 'backend', None), 'symmetry_eigensolver', None) or solver
            finally:
                if context is not None:
                    context.stop_workers()
        else:
            # (the solver of a preparation made again during the loop: the shared full grid of a spin run that left
            # its sectors, PARSEC_SPIN_FALLBACK_SHARED)
            solver = context.worker_loop(solver, system.orbital_density_builder) or solver
        _synchronize(cp, args.devices)
        worker_completed_at = time.perf_counter()
        memory.append(_observe_memory(cp, args.devices, 'after_scf_or_worker_loop'))
        # This join is part of reported program time, not an excluded overhead.
        comm.Barrier()
        joined_at = time.perf_counter()
        gpu_memory = sampler.stop(device_records)
        root_report = None
        if rank == 0:
            # run_scf makes the optional check of the Hartree boundary (PARSEC_HARTREE_BOUNDARY_CHECK) before
            # it returns: its seconds are a phase of their own and no part of the SCF.
            check_seconds = hartree_boundary_check_seconds(result)
            scf_seconds = scf_completed-scf_started-check_seconds
            if forces is None:
                reporter.finish(result, scf_seconds)
            if _found_supercell is not None and getattr(getattr(result, 'energies', None), 'total', None) is not None:
                # the mesh solved as its supercell: the energy of the cell of the input closes the report
                for line in _per_cell_lines(result.energies.total, _found_supercell[1], _mesh_atoms,
                                            per_cell_report=_trim_route.cell_files):
                    log.write(line)
            reporting_completed = time.perf_counter()
            hint = _nested_groups_note(context, solver)
            if hint is not None:
                log.write(hint)
            log.write(f' Pre-SCF setup/reporting wall time [sec] : {scf_started-started:11.6f}')
            log.write(f' Post-SCF finalization/reporting [sec] : {reporting_completed-scf_completed+check_seconds:11.6f}')
            reported_seconds = time.perf_counter()-started
            log.write(f' Total accelerated Python wall time [sec] : {reported_seconds:11.2f}')
            # What the reporter kept of the sphere and of the estimates it printed: a dict, and none for a box.
            domain = reporter.domain if isinstance(reporter.domain, dict) else None
            root_report = dict(converged=bool(result.converged), iterations=int(result.iterations),
                electron_count=float(result.electron_count), energies_ry=asdict(result.energies),
                fermi_level_ry=float(result.fermi_level) if np.isfinite(result.fermi_level) else None,
                backend=asdict(result.backend),
                backend_statistics=asdict(result.backend_statistics), scf_timings=asdict(result.timings),
                iteration_history=[_iteration_record(item) for item in result.history],
                reported_program_seconds=reported_seconds, scf_seconds=scf_seconds,
                pre_scf_setup_reporting_seconds=scf_started-started,
                post_scf_finalization_reporting_seconds=reporting_completed-scf_completed+check_seconds,
                hartree_boundary_check_seconds=check_seconds,
                hartree_boundary=_hartree_boundary_record(
                    outcome.system if outcome is not None else dynamics.system if dynamics is not None else system,
                    result),
                domain=domain,
                first_iteration_diagonalization_seconds=float(result.history[0].diagonalization_seconds) if result.history else 0.0,
                wall_time_stack_seconds=_stack_phases(result, scf_seconds, reported_seconds, check_seconds))
            if _found_supercell is not None:
                # a k-point mesh solved as its supercell: under auto (cell_files) energies_ry and electron_count are
                # those of the input cell, as the energy lines of parsec.out, and the supercell's are kept here; under
                # on both stay the supercell's, as before; the iteration history is the supercell's either way
                _cells = int(np.prod(_found_supercell[1]))
                root_report['kpoint_mesh_supercell'] = dict(
                    repeats=[int(value) for value in _found_supercell[1]], cells=_cells,
                    cell_total_energy_ry=float(result.energies.total) / _cells,
                    supercell_energies_ry=asdict(result.energies),
                    supercell_electron_count=float(result.electron_count),
                    cell_files=bool(_trim_route.cell_files))
                if _trim_route.cell_files:
                    root_report['energies_ry'] = asdict(_energies_per_cell(result.energies, _cells))
                    root_report['electron_count'] = float(result.electron_count) / _cells
            # PARSEC_STANDARD_ORIENTATION: forces and positions in the frame of the input, as parsec.out has them
            orientation = getattr(translation, 'standard_orientation', None)
            if forces is not None:
                from parsec_python.Input.standard_orientation import forces_to_reference
                reported_forces = forces_to_reference(forces, orientation)
                # Forces of the last structure in Ry/bohr; for a relaxation every structure that was computed.
                root_report['forces'] = dict(total=reported_forces.total.tolist(),
                    net=reported_forces.net_force.tolist(), maximum=forces.maximum,
                    symmetry_operations=forces.symmetry_operations, seconds=forces.seconds,
                    phase_seconds=forces.phase_seconds)
            if dynamics is not None:
                root_report['molecular_dynamics'] = dict(
                    scf_failed=bool(dynamics.scf_failed),
                    steps=[dict(index=item.index, energy_ry=item.energy, maximum_force=item.maximum_force,
                                scf_iterations=item.scf_iterations, converged=item.converged, seconds=item.seconds,
                                temperature=None if item.step is None else item.step.temperature,
                                conserved_energy_ry=None if item.step is None else item.step.conserved_energy)
                           for item in dynamics.records])
            if outcome is not None:
                root_report['relaxation'] = dict(
                    method=translation.relaxation.method, minimum_force=translation.relaxation.minimum_force,
                    minimum_force_found=bool(outcome.minimum_force_found), done=bool(outcome.done),
                    movements_exhausted=bool(outcome.movements_exhausted), scf_failed=bool(outcome.scf_failed),
                    steps=[dict(step=item.step, energy_ry=item.energy, maximum_force=item.maximum_force,
                                scf_iterations=item.scf_iterations, converged=item.converged, seconds=item.seconds,
                                force_seconds=item.forces.seconds,
                                force_phase_seconds=item.forces.phase_seconds) for item in outcome.records],
                    step_timings=outcome.timings,
                    final_positions_bohr=(outcome.positions if orientation is None
                                          else orientation.to_reference(outcome.positions)).tolist())
            archive_started = time.perf_counter()
            # PARSEC_KPOINT_SUPERCELL=auto: the archive of the cell of the input (acceleration.cli does the same)
            save_result_archive(archive_path, _cell_result_view(result, _mesh_problem, _found_supercell[1])
                                if _found_supercell is not None and _trim_route.cell_files else result,
                                include_wavefunctions=False, forces=forces, relaxation=outcome, dynamics=dynamics)
            root_report['archive_write_seconds_excluded_from_reported'] = time.perf_counter()-archive_started
            root_report['archive_sha256'] = _digest(archive_path)
            log.write(f'Result archive: {archive_path}')
            log.write(f'Text log: {log_path}')

    # Wall time of each stage of the multi-device sector route, when it ran, and of the seconds of its Gram
    # stage those that the overlap took: the rest of that stage is the projection, whose products are as wide
    # as a round or a slab of the step (0 for steps with three tall blocks, which form both matrices in one
    # call). Then the column ranges that each device held in the last filter, the tall blocks a device held in
    # the last Ritz step (None before the first), how that step cut the slabs of H X (equal or full, or
    # multiple where a step with one tall block cut rounds of whole multiples of
    # PARSEC_CUPY_RITZ_GRAM_MULTIPLE columns), how many columns its widest slab had and how many the widest
    # right-hand side of a product of its projection, a round with one tall block and a slab with two (None
    # with three tall blocks, which cut none), the columns of the widest slab of its overlap (None where the
    # overlap has no slabs), and the row blocks that Ritz steps with one tall block per
    # device had to take from the pool because the block of the columns had no room for them. Also the
    # device that estimated the condition number of the overlap in the last device small solve (the owner, or
    # the device that did so beside the solve; None before the first and for host solves), and the seconds
    # that such helpers spent on it: they run beside the dense stage and are no part of the stages. And the
    # order in which the devices issued the copies between them on the last way to their rows: pairs (four
    # devices, a partner per turn for the chunks that all of them send), together or queued on the one
    # stream of each (None before the first). And what the rounds of the last step ran side by side, with the
    # clock of its stages, the host seconds of the rounds and how the pieces travelled (below).
    shared_state = []
    for sector, operator in enumerate(getattr(solver, '_operators', None) or ()):
        group = getattr(operator, '_sector_device_group', None)
        if group is not None:
            layout = getattr(group, 'layout', None)
            shared_state.append(dict(sector=sector, devices=list(group.devices), ritz_passes=group.passes,
                                     seconds=dict(group.seconds), overlap_seconds=group.overlap_seconds,
                                     tall_blocks=group.tall_blocks,
                                     slab_cut=group.slab_cut, slab_columns=group.slab_columns,
                                     projection_columns=group.projection_columns,
                                     overlap_columns=group.overlap_columns,
                                     separate_row_blocks=group.separate_row_blocks,
                                     condition_device=group.condition_device,
                                     condition_seconds=group.condition_seconds,
                                     to_rows_copies=group.to_rows_copies,
                                     column_ranges=None if layout is None else [list(map(list, part)) for part in layout.parts]))
            # The layout of the stencil that the devices filtered with, and the wall time in which the operators
            # of the devices beside the owner were built: it lies in the first solve, outside the stages.
            shared_state[-1].update(stencil_storage=group.stencil_storage, replica_seconds=group.replica_seconds)
            # The bytes of the largest exchange buffer that a device of the sector has taken: the chunk of
            # 1 GiB, or what a slab takes that is up to an eighth wider where no chunk size is named, which
            # then goes to the rows in one chunk (0 before the first step, and with the pitched exchange of the
            # default, which takes none).
            shared_state[-1].update(exchange_buffer_bytes=group.exchange_buffer_bytes)
            # What the rounds of the last Ritz step ran side by side (PARSEC_CUPY_RITZ_PIPELINE: off, p1 or p2;
            # off for a step with two or three tall blocks; None before the first step), how that step timed its
            # stages (host waits, or device events under p1 and p2), the host seconds of the rounds of all steps
            # with one tall block, the one number to compare between the values of the switch, and how the
            # pieces of the last conversion travelled (PARSEC_CUPY_EXCHANGE_STRIDED: packed or strided).
            shared_state[-1].update(pipeline=getattr(group, 'pipeline', None),
                                    stage_clock=getattr(group, 'stage_clock', None),
                                    rounds_seconds=getattr(group, 'rounds_seconds', 0.0),
                                    exchange_copies=getattr(group, 'exchange_copies', None))
            # What its Ritz steps handed over (PARSEC_CUPY_RITZ_HANDOVER; see the notes): only where a step
            # was asked for a hand-over, so that the record of a run under rotation is as it was.
            if getattr(group, 'handover_counts', None):
                shared_state[-1].update(handover_counts=dict(group.handover_counts),
                                        handover_band=getattr(group, 'handover_band', None),
                                        handover_slab_columns=getattr(group, 'handover_slab_columns', None),
                                        handover_product=getattr(group, 'handover_product', None))
    # A sector whose basis the ranks share (Eigensolvers/mpi_shared_basis.py): this rank's Ritz passes, the
    # seconds of its stages, the orbital bytes it sent in the exchanges and how they travelled, and the route of
    # its Ritz step (shared_ritz_route).
    for sector, operator in enumerate(getattr(solver, '_operators', None) or ()):
        group = getattr(operator, '_mpi_shared_group', None)
        if group is not None:
            from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import shared_ritz_route
            shared_state.append(dict(sector=sector, ranks=group.size, device=group.device,
                                     transport=group.transport, ritz_passes=group.passes,
                                     ritz_route=shared_ritz_route(group.ritz_route),
                                     separate_row_blocks=int(getattr(group, 'separate_row_blocks', 0)),
                                     seconds=dict(group.seconds), exchanged_bytes=group.exchanged_bytes))
            if getattr(group, 'local_devices', None) is not None and len(group.local_devices) > 1:
                # A share spread over the GPUs of this rank (Eigensolvers/mpi_nested_basis.py): ranks counts the
                # virtual ranks (MPI ranks times GPUs), and the bytes that left this rank for other ranks.
                shared_state[-1].update(nested=True, devices=list(group.local_devices),
                                        mpi_ranks=int(group.hub.ranks), remote_bytes=int(group.remote_bytes))
    # What became of the host thread that made the estimates of the radius search beside the SCF of the root
    # (PARSEC_DOMAIN_REPORT_THREAD): a dict, and none for a rank or a run without that thread.
    radius_thread = getattr(reporter, 'radius_thread_record', None)
    local = dict(rank=rank, hostname=socket.gethostname(), devices=device_records,
        domain_report_thread=radius_thread if isinstance(radius_thread, dict) else None,
        environment=_environment(), cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        launcher_cpu_affinity=initial_affinity, cpu_affinity_restorations=affinity_restorations,
        cupy=cp.__version__, numpy=np.__version__, mpi_library=MPI.Get_library_version().strip(),
        preparation_seconds=preparation_seconds, preparation_wait_seconds=preparation_wait_seconds,
        # Stage, thread, start and end of every stage of prepare_single_point on this rank (see the notes).
        preparation_stages=list(getattr(system, 'preparation_stages', None) or ()),
        domain_rule_seconds=translation.domain_rule_seconds,
        cuda_context_initialization_seconds_in_preparation=cuda_initialization_seconds,
        cuda_context_initialization_overlapped=cuda_contexts['overlapped'],
        cuda_context_join_wait_seconds=cuda_contexts['join_wait_seconds'],
        cuda_context_driver_devices=cuda_contexts['driver_devices'],
        cuda_context_driver_seconds=cuda_contexts['driver_seconds'],
        initial_readiness_wait_seconds=readiness_seconds, ready_after_reported_start_seconds=prepared_at-started,
        worker_or_root_active_seconds=worker_completed_at-prepared_at,
        final_join_wait_seconds=joined_at-worker_completed_at,
        initialization_before_main_imports_seconds=initialization_seconds,
        external_module_wall_seconds_through_archive=time.perf_counter()-_MODULE_STARTED,
        owned_sectors=None if context is None else context.owned_sectors,
        device_groups=None if context is None else context.device_groups,
        # How the sectors were placed (PARSEC_SECTOR_PLACEMENT) and the ranks of every sector.
        sector_placement=None if context is None else _placement_record(context),
        command_counts=None if context is None else context.command_counts,
        command_seconds=None if context is None else context.command_seconds,
        density_pool_release=getattr(density_builder, 'pool_release', None),
        backend_statistics=asdict(system.backend.statistics), memory_observations=memory,
        graph_captures=capture_statistics(),
        # Per device: releases of a finished sector's pool blocks and the bytes returned; empty where none ran.
        sector_pool_release=dict(getattr(solver, 'sector_pool_releases', None) or {}),
        gpu_memory=gpu_memory, distributed_state=shared_state,
        **({} if live_peak is None else {'device_live_peak': live_peak.record(live_baseline)}),
        single_array_ritz_sectors=list(getattr(solver, 'low_memory_ritz_sectors', ()) or ()),
        # Where the solver of the rank keeps the states of its sectors, which allocator serves them, and the
        # bytes per device that ``auto`` of either held against its share of the memory of the device
        # (PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION; None where it did not ask: both named, or the former rule
        # by PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION).
        orbital_sector_state_storage=getattr(solver, 'sector_state_storage', None),
        orbital_memory_allocator=getattr(solver, 'memory_allocator_policy', None),
        # Which recurrence kernels the stencils of the sectors of the rank launch (PARSEC_CUPY_STENCIL_KERNEL).
        orbital_sector_stencil_kernel=getattr(solver, 'stencil_kernel', None),
        # One-byte or two-byte coefficient codes of the stencils of the sectors of the rank (PARSEC_SECTOR_PALETTE_CODES).
        orbital_sector_coefficient_codes=getattr(solver, 'coefficient_codes', None),
        # What the Ritz steps of the shared sector bases of the rank ran side by side, and how their pieces
        # travelled (PARSEC_CUPY_RITZ_PIPELINE, PARSEC_CUPY_EXCHANGE_STRIDED); None where the rank shares none.
        orbital_sector_ritz_pipeline=getattr(solver, 'ritz_pipeline', None),
        orbital_sector_exchange_copies=getattr(solver, 'exchange_copies', None),
        # What the Ritz steps of the sectors handed over (PARSEC_CUPY_RITZ_HANDOVER), with the record of the
        # rank and the corrections of its densities.
        orbital_sector_ritz_handover=getattr(solver, 'ritz_handover', None),
        ritz_handover=dict(solver=getattr(solver, 'ritz_handover_record', None),
                           density=getattr(density_builder, 'handover_record', None)),
        sector_state_fit_bytes=getattr(solver, 'state_fit_bytes', None),
        # The margin of the first counts of weighted sectors, where PARSEC_CUPY_SECTOR_MARGIN=auto weighed it
        # against the devices (the root's record: share, count, counts with and without the margin).
        sector_margin=getattr(solver, 'sector_margin_record', None),
        # How sector states that the rank keeps on the host went there and back (PARSEC_CUPY_SPILL_BUFFERS);
        # None where they stay on their devices.
        spill_staging=getattr(solver, 'spill_staging', None),
        # What the rank spent on the exchange of a hybrid (SCF/hybrid_mpi.py): seconds of each command and of
        # its phases, the bytes it broadcast and summed and how they travelled; None without a hybrid.
        exchange=(None if context is None or getattr(context, 'exchange_service', None) is None
                  else context.exchange_service.record()))
    ranks = comm.gather(local, root=0)
    exit_code = None
    if rank == 0:
        exit_code = relaxation_exit_code(
            result, outcome,
            manual=translation.relaxation is not None and translation.relaxation.method == 'manual')
        payload = dict(kind='complete_scf_mpi_symmetry_sectors', schema_version=1,
            status='converged' if result.converged else 'not_converged', complete=True,
            # Nodes are hosts: several ranks per node (--rank-per-gpu) counted once each.
            serial_control=args.serial_control, ranks=size, nodes=len({row['hostname'] for row in placement}),
            gpu_count=len(physical_devices),
            mpi_transport='host-fields', symmetry_cache_directory=cache,
            parameters=vars(args), input_sha256=inputs, source_provenance=source,
            rank_topology=placement, per_rank=ranks, result=root_report,
            preparation_seconds_max_rank=max(row['preparation_seconds'] for row in ranks),
            gpu_peak_used_mib_max=max((row['gpu_memory'].get('peak_used_mib') or 0 for row in ranks), default=0) or None,
            external_module_wall_seconds_max_rank=max(row['external_module_wall_seconds_through_archive'] for row in ranks),
            notes=[
                'Actual production SCF: all occupied/requested states, all symmetry sectors and physical density/Hartree updates.',
                'One MPI rank per node. Local devices are CuPy indices inside unchanged Slurm CUDA_VISIBLE_DEVICES.',
                'symmetry_cache_directory is the directory --symmetry-cache named. null, the default, is a run without a symmetry cache: no rank read or wrote one, as in the first calculation of a structure. With a directory every rank loads or builds the stencils of all sectors and may have read what an earlier run wrote.',
                'Only root executes SCF/Hartree; workers keep sector orbitals resident. No full orbital archive/materialization.',
                'Preparation follows the role: every rank builds grid, symmetry maps, projectors and its own sectors; only root also builds ionic fields, densities, the totally symmetric Poisson operator, Hartree and XC. Per-rank preparation_seconds differ accordingly.',
                'Reported program wall matches acceleration.cli boundaries: after imports/input parsing through final reporting, before archive.',
                'result.hartree_boundary is the Hartree boundary of the run: multipole order in use, Solver_Lpole, tolerance, atomic tail, the kernels that evaluated it and what evaluated the tail (null without one). The PARSEC_HARTREE_* switches change it without changing input_sha256: a comparison of two runs is one of the same calculation only where order, tolerance and tail agree. The kernels and the evaluator of the tail may differ: a serial control has the full-grid kernels and host threads.',
                'result.domain is the sphere of the run (null for a box, and for an input with a radius under PARSEC_DOMAIN_REPORT=0, which also leaves after_scf out of every run): rule_version, radius_from (input or default rule), radius_bohr, the outermost atom and the vacuum beyond it, and, where the default rule chose the radius, boundary_sphere_radius and hartree_boundary_tolerance, the values of the two input lines that give this domain again, with set_by. wall_estimate_ry is the estimate before the SCF of the energy the sphere adds, from the free atoms: an estimate and not a bound, and meaningless with extra_electrons above zero; its parts by species and the source and charge of every free-atom density are beside it. boundary holds the estimate of the energy that the Hartree boundary values of the plan in use leave: about_ry and bound_ry, null where the plan lies outside the calibration (plan says why); the order, tolerance and tail they belong to are in result.hartree_boundary. after_scf is the estimate from the final density: status (estimated, not converged or no fit), the shell sums, energy_ry, decay_per_bohr, fit_rms and rough, and the radius and tolerance that would meet the wall share of domain_energy_tolerance_ry. The backend details hold the same under domain_*. per_rank[].domain_rule_seconds is what the default rule took in the parser of a rank, the loading of the pseudopotentials included; that of the root is inside reported_program_seconds, and all are zero for an input with a radius.',
                'per_rank[].domain_report_thread is what became of the host thread of the root that makes, while the SCF runs, the estimates of the omitted potential that the radius search of result.domain.after_scf can ask for (PARSEC_DOMAIN_REPORT_THREAD, on by default): estimates is how many it made, seconds its wall time from its start to its end, the waits for the interpreter included, and failure the text of what it raised or of what kept it from starting, null where nothing did. It is null for the other ranks and where no thread was to run: PARSEC_DOMAIN_REPORT_THREAD=0, a run without after_scf, a box, a Hartree boundary tolerance of the input or none, and the direct sum. after_scf is the same with and without the thread apart from its seconds: estimates there counts what the search asked for, read or made, and radius_seconds is short where the search read them. A thread that failed or made fewer estimates than the search asked for leaves the search to make them, in radius_seconds as before.',
                'With PARSEC_HARTREE_BOUNDARY_CHECK the check runs after the last SCF step and before run_scf returns. Its seconds are hartree_boundary_check_seconds: outside scf_seconds, inside post_scf_finalization_reporting_seconds and reported_program_seconds, and a phase of their own in the stack. Its device arrays are inside the GPU memory peak, so a run that is measured for time or memory leaves the check off.',
                'The SCF fields go through MPI as NumPy host arrays. mpi_transport names those alone: the orbital exchanges of bases that ranks share pass device arrays where per_rank[].distributed_state[].transport says cuda (MPICH_GPU_SUPPORT_ENABLED=1: --rank-per-gpu, one rank per node with nested sharing under PARSEC_MPI_NESTED_SHARING where the MPI library has its GPU transport layer, libmpi_gtl_cuda, else host-staged; a hybrid exchange; PARSEC_MPI_SHARED_TRANSPORT=host stages them through the host), otherwise MPICH_GPU_SUPPORT_ENABLED=0. CUDA context initialization is inside preparation and reported program time.',
                'Where cuda_context_initialization_overlapped is true (PARSEC_OVERLAP_CUDA_CONTEXTS, the default) a thread created the contexts beside the static preparation: cuda_context_initialization_seconds_in_preparation is the time of that thread, not a stage of preparation_seconds, and once the contexts existed it started the GPU memory sampler and took the first memory observation, during the preparation.',
                'cuda_context_driver_devices lists the devices whose context that thread created through the CUDA driver library, outside the interpreter lock (PARSEC_CUDA_CONTEXT_CREATION=driver, the default), and cuda_context_driver_seconds is its time inside those calls, a part of the thread time. A device is missing where the library could not be used or numbers the devices otherwise: CuPy then created its context with the lock held, as with PARSEC_CUDA_CONTEXT_CREATION=runtime and as without the overlap, where the list is empty.',
                'With that overlap the GPU ionic sums of the root (PARSEC_IONIC_BACKEND=cupy, on their own thread by default) can reach a device before the context thread does. The context is then created inside ionic_setup_seconds, and initial_free_bytes and the first memory observation of that device can include the arrays of the sums. PARSEC_OVERLAP_CUDA_CONTEXTS=0 gives the figures of the contexts alone.',
                'preparation_stages of a rank lists every stage of its prepare_single_point: stage, thread, start_seconds and end_seconds, counted from the entry of that function (which follows the start of preparation_seconds by the start of the context thread) and ordered by start. Threads work beside each other and a stage may lie inside another of its thread (grid, finite_difference and projectors inside reference_preparation; poisson_solver, hartree_boundary_setup_wait and resident_hartree inside hartree_solver), so the list is a timeline: its seconds must not be added up. A stage whose name ends in _wait is the wait of its thread at the join of another; the stage that ends last before the stage named preparation ends is the critical chain of the rank. The list is in this record and on the prepared system only: the backend report and the result archive do not hold it.',
                'MPI initialization/imports and provenance hashing precede reported time; external module wall is also recorded and does not include Python interpreter/package-import time before this module.',
                'All rank readiness, preparation completion and post-worker joins are inside reported program wall time.',
                'Stack uses only root sequential SCF wall timers and their remainder; concurrent GPU event totals must not be stacked.',
                'Backend eigensolver counters are rank-local sector statistics; root counters alone do not represent all GPUs, and their sum is not critical-path wall time.',
                'memory_observations are endpoint samples before/after preparation, at root iteration callbacks, on every rank after each forces command (forces_<n> and spin_forces_<n>, the n-th of that command: the pools then hold what the nonlocal force terms of the sectors of the rank reserved, on the root also its local force terms before them) and after workers stop.',
                'command_seconds is the wall time of each MPI command on a rank, from its receipt through its collective calls, waits for other ranks included. density_pool_release counts, for the density builder of the rank, the pool releases after a density, their full and young collections (PARSEC_CUPY_DENSITY_COLLECTION) and the unreachable objects those found, with the seconds of the collections, of the release of the pools and of the whole sector-wise density of the rank (sector_density_seconds, both included). release names how the pools of several devices are emptied (PARSEC_CUPY_DENSITY_RELEASE): by the threads of the devices, side by side, or serial, one after another in the thread that built the density. release_seconds are those of that thread, its wait for the device threads included, which an MPI rank spends behind the collective calls of its density command; device_release_seconds are the sum of what the device threads took, 0 where none released. shared says whether the pools of the devices of a shared sector basis are emptied as well (PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE): keep, the default, or release; shared_kept counts the densities after which they were left, and calls only those after which a pool was emptied, 0 for a rank whose sectors are all shared. sector_pool_release counts, per device, the releases of the unused pool blocks of a finished sector (PARSEC_CUPY_SECTOR_POOL_RELEASE) and the bytes that went back to the driver; it is empty where no device of the rank solves several sectors in turn, each on a stream of its own. Both follow PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES.',
                'orbital_sector_state_storage and orbital_memory_allocator of a rank are what its own solver decided at its first eigensolve (PARSEC_CUPY_SECTOR_STATE_STORAGE, PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR); result.backend holds those of the root alone. sector_state_fit_bytes gives, per device, the bytes that auto of either held against PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION (0.974) of the memory of the device: the vectors of the sectors whose basis lies on it with one buffer of the Ritz step (at most 2 GiB, or 64 columns of all rows where 2 GiB hold fewer, where neither PARSEC_CUPY_STREAMING_RITZ_BYTES nor PARSEC_CUPY_STREAMING_RITZ_LIMIT_BYTES is set; 4294967296 for the limit and 0.978 for the share give the former count and decision), or the blocks of a shared basis. For a basis on one device it is a lower limit of what the device must hold, without operators, graph buffers, small matrices and the CUDA context. For a shared basis it is what the rule that shares it counts, with a workspace for slabs as wide as their budget allows (two slabs of at most PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES for a sector on two devices): a device can hold less outside its context (366 MiB less were sampled for 10,456 electrons on 16 GPUs). It is null where no auto asked, and where auto decided by the former rule that PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION under environment names: the vectors of the sectors of a device against that fraction of its memory. A serial control names 0.5 where its launcher names none, and PARSEC_CUPY_SPILL_DOWNLOAD_ORDER=C beside it: a basis that it spills to the host is downloaded by the former call, in C order, and that of a run in the order it has.',
                'orbital_sector_stencil_kernel of a rank says which recurrence kernels the stencils of its sectors launch (PARSEC_CUPY_STENCIL_KERNEL, an unset variable included): former, pipelined with the slot count of the fast path of the generated kernel, or pipelined with the reason why its stencils hold the former kernels; result.backend holds that of the root under the same name.',
                'orbital_sector_ritz_pipeline of a rank says what the rounds of the last Ritz step of its shared sector bases ran side by side (PARSEC_CUPY_RITZ_PIPELINE, an unset variable included): p2, the default since 2026-10-22, every slab of the overlap formed as soon as its rows have arrived, beside the sending of H times the slab, and the slab of a round sent on a second stream of each device while H is applied to the copy that has left; p1, the latter alone; off, the step as before; one value where all its shared sectors agree, else each with its sectors, and null where it shares none or none has taken a step. orbital_sector_exchange_copies says how the pieces of their last conversions travelled (PARSEC_CUPY_EXCHANGE_STRIDED): strided, the default since 2026-10-22 (one pitched copy per piece, no kernel, no buffer), or packed (pack kernels, a buffer, contiguous copies between the devices, as before). result.backend holds the values of the root under the same names, the values of the switches where the root shares no basis. Every entry of distributed_state has the same of its sector as pipeline and exchange_copies, with stage_clock, how its last step timed the stages: host, the waits of the host for all devices as before, or events, device events around every stage of every round under p1 and p2, summed over the rounds per device and the most of a device taken, so that a stage that ran beside another counts all of its time; and rounds_seconds, the host seconds from the first round of each step with one tall block to the end of its overlap, summed over the passes and kept under off as well: the seconds to compare between the values. Under p1 and p2 the whole round loop is one subspace_ritz_projection_seconds of the backend statistics, and subspace_ritz_hamiltonian_seconds gets nothing from it.',
                'orbital_sector_ritz_handover of a rank says what the Ritz steps of the sectors handed over (PARSEC_CUPY_RITZ_HANDOVER, an unset variable included): rotation, or under triangular the steps of the first solves and of the later passes by mode (values, factor, triangular, rotation, with the reason where a step rotated), the trims that a later pass carried out (deferred trims), the products of the hand-over (columns or tiles) and, of the rank, the Ritz vectors formed for an export and the corrections of its densities; the root counts the steps of every sector and the deferred trims, which it decides, a worker the steps of its own sectors. ritz_handover holds the record behind it: policy, per sector the counts and the condition estimates of the first-solve cycles and the largest of the later passes, per solver of the rank its Ritz-vector rotations, deferred trims and whether a density turned the hand-over off, and the density corrections of the rank (calls, the largest number of Ritz vectors corrected, fallbacks, rotations, seconds). In distributed_state, handover_counts, handover_band, handover_slab_columns and handover_product are those of the shared sectors where a step was asked for a hand-over (absent under rotation), and seconds.handover and seconds.correction the time of their triangular products and corrections; seconds.rotate counts full rotations only, so a comparison of the two settings adds handover to rotate. backend_statistics.subspace_ritz_handover_seconds is the triangular product of every sector (of a shared one with its way back to the columns, as for the rotation).',
                'spill_staging of a rank says how sector states that it keeps on the host went there and back; it is null where they stay on their devices. buffers is the staging (PARSEC_CUPY_SPILL_BUFFERS): persistent, one host buffer per sector that lasts and direct copies both ways, or fresh, a new host array for every download and a block of CuPy\'s pinned pool for every upload, as before. restores and offloads count the calls that moved the states of a sector to its device before a solve and to the host behind it, with their wall seconds; a basis that the devices of its sector share is not moved and not counted; under fresh the seconds of a restore end where cupy.asarray returns, which can be before its copy to the device has completed. With persistent, bound_bytes is the most that the buffers page-lock and bound_from where that comes from (half of the available host memory, RLIMIT_MEMLOCK where that is less, or PARSEC_CUPY_SPILL_PINNED_BYTES); page_locked_bytes and pageable_bytes are what the buffers hold of each kind, lock_seconds the page-locking, which lies inside the first offload of each sector, lock_failures what the driver said where it refused, upload_bytes and download_bytes what went through the buffers around the solves, and sectors the buffer of each sector. The uploads of the density step are under density_pool_release: host_uploads counts the orbitals that the device builder was handed on the host, their bytes and the wall seconds of the calls (direct says whether they were copied directly), spill_pinned_pool says whether the pinned pool is emptied where sector states are on the host (PARSEC_CUPY_SPILL_PINNED_POOL: keep, the default, or release), and pinned_kept counts the densities after which it was left. A serial control names fresh and release where its launcher names neither.',
                'distributed_state lists the sectors whose basis the devices of the rank share. slab_columns is the widest slab of H X that the last Ritz step of a sector cut: in the step with one tall block and no PARSEC_CUPY_STREAMING_RITZ_BYTES set, at most PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES (1 GiB; 2147483648 gives the 2 GiB of before, 4294967296 the slabs before those) on two devices and an even share of PARSEC_CUPY_DISTRIBUTED_STATE_ROUND_BYTES (4 GiB; 8589934592 gives the 8 GiB of before) on four or more, but no narrower than PARSEC_CUPY_DISTRIBUTED_STATE_MIN_SLAB_COLUMNS columns (32; 1 leaves the slabs as the limits cut them) where the former 2 GiB per slab allow that width. slab_cut says how that step cut them. With one tall block: multiple where every device gave the same slab to a whole round, so that the round is a multiple of PARSEC_CUPY_RITZ_GRAM_MULTIPLE columns (64) and what the blocks hold beyond those rounds went first, or equal where no such slab exists and under a multiple of 1, which gives the former rounds beside the former slabs. With two: equal or full (PARSEC_CUPY_DISTRIBUTED_STATE_SLABS), a slab of that many columns and more cut down to a whole multiple either way; null with three, which cut none. projection_columns is the widest right-hand side of a product of the projection, a round with one tall block and a slab with two. overlap_seconds is the part of seconds.gram that the overlap took: what is left of gram is the projection (0 before the first step and with three tall blocks, which form both matrices in one call). overlap_columns is the widest slab of that overlap in the last step: 128 columns (PARSEC_CUPY_DISTRIBUTED_STATE_OVERLAP_COLUMNS), cut down to a whole multiple like every slab, or the whole basis where it has no more, and the columns that a count of slabs gives where PARSEC_CUPY_RITZ_GRAM_SLABS names one (8 gives the former slabs, an eighth of the columns); null before the first step and where PARSEC_CUPY_RITZ_SYRK forms the overlap without slabs. A sector on one device has no entry here: its overlap keeps the count of slabs, and the multiple cuts the slabs of its two Gram matrices, inside subspace_ritz_projection_seconds of the backend statistics. to_rows_copies is the order in which the devices issued the copies between them on the last way to their rows: pairs (four devices take a chunk that all of them send in three turns of two pairs, PARSEC_CUPY_EXCHANGE_PAIRS), together, or queued on the one stream of each (PARSEC_CUPY_EXCHANGE_CONCURRENT=0). It names the order that the switches chose, not what every chunk did, and is null before the first. exchange_buffer_bytes is the largest buffer through which a device of the sector has sent the rows of its columns to the others: a chunk of PARSEC_CUPY_EXCHANGE_CHUNK_BYTES where that is set (1073741824 for the former chunks), and where it is not 1 GiB or what a slab needs that is up to an eighth wider outside the rows of its device, which then goes to the rows in one chunk; less where a whole block is less, and 0 before the first step and where every conversion sent its pieces pitched (PARSEC_CUPY_EXCHANGE_STRIDED, the default since 2026-10-22), which takes no buffer.',
                'per_rank[].exchange is what a rank spent on the exchange of a hybrid functional (null without one; SCF/hybrid_mpi.py): seconds per exx_* command (its collective calls included) and per phase of a build of W (apply_solver_wait: the wait for the host plans of the pair solver, inside apply_plan; apply_plan: blocks, tiles and buffers; apply_replicas: the broadcast of the orbitals of the other ranks, during which the devices already solve the tiles whose orbitals are there (PARSEC_MPI_EXCHANGE_OVERLAP=1, the default; 0 broadcasts first); apply_tiles: from the start of the broadcasts to the end of the pair solves of the tiles of the rank on its devices; apply_reduce: the parts of W sent to the owners of their sectors and those received and added; apply_energy: E_x of the owned sectors and the gather on the root), the counts of the commands, transport (cuda: device arrays to MPI, host: staged through the host; PARSEC_MPI_EXCHANGE_TRANSPORT) with its chunk_bytes, transport_seconds and transport_bytes (sent and received by broadcast and by the owner sums), the pair solves of the tiles of the rank and tile_solve_seconds, the summed CUDA-event seconds of its Kronecker solves over its devices (concurrent: no wall time), and solver_setup_seconds, the build of the host plans of the pair solver on its thread.',
                'gpu_memory holds per-rank peaks from continuous nvidia-smi sampling (default every 200 ms) from CUDA initialization to the final join; it includes CUDA contexts and CuPy pool caches. A peak shorter than the interval can be missed.',
                'Process RSS high water uses OS ru_maxrss; default CuPy pool observations exclude alternate/async allocators. Device-used observations include CUDA/library allocations.',
                'Memory callback overhead is inside SCF wall time. CPU/thread resources per rank are recorded; total host CPU allocation can increase with node count.',
                'Preparation max-rank is descriptive, not added to independently maximized stages or root total.',
            ] + (_PERIODIC_NOTES if periodic else [])
              + ([] if live_peak is None else [_LIVE_PEAK_NOTE]))
        _atomic_json(timing_path, payload)
        print('FULL_SCF_CONVERGED' if result.converged else 'FULL_SCF_NOT_CONVERGED', timing_path, flush=True)
    return comm.bcast(exit_code, root=0)


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--devices', type=_parse_devices, default=(0, 1, 2, 3))
    parser.add_argument('--serial-control', action='store_true', help='one-rank unchanged production solver, without MPI sector context')
    parser.add_argument('--backend', choices=('auto', 'cupy'), default='auto')
    parser.add_argument('--symmetry', choices=('auto', 'on', 'off'))
    parser.add_argument('--pp-dir', type=Path)
    parser.add_argument('--restart-from', type=Path,
                        help='take the atom coordinates from this file: a relax_restart.dat (its BFGS state continues '
                             'a BFGS relaxation) or an .xyz file (last frame); every rank must be able to read it')
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument('--symmetry-cache', type=Path, metavar='DIRECTORY',
                       help='read and write the symmetry cache in DIRECTORY; it pays only for repeated calculations of '
                            'the same structure and grid, and every rank then loads or builds all sectors')
    cache.add_argument('--no-symmetry-cache', action='store_true', help='use no symmetry cache (the default)')
    parser.add_argument('--mlff', nargs='?', const='', default=None, metavar='MODEL',
                        help='relax the input structure with a machine-learned force field first '
                             '(Initial_Structure: mlff), on the root rank; MODEL as MLFF_Model')
    parser.add_argument('--quiet', action='store_true')
    return parser


def main(argv=None):
    global _NESTED_TRANSPORT_NOTE
    args = _build_parser().parse_args(argv)
    if os.environ.get('PARSEC_MEMORY_CENSUS'):
        # A diagnostic: count the device arrays of every thread from the start (memory_census.py).
        from parsec_python.acceleration.benchmarks import memory_census
        memory_census.install()
    # Read the launcher's mask before any OpenMP-linked import can narrow it.
    initial_affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    initialization_started = time.perf_counter()
    # There are no GPU buffers in the MPI sector protocol. Disabling the
    # GPU transport layer avoids an unused CUDA-runtime dependency and lets
    # CUDA initialize inside the same measured setup region as the CLI.
    # Several ranks per node share the basis of one sector, whose exchanges
    # pass device arrays to MPI unless PARSEC_MPI_SHARED_TRANSPORT=host.
    # The exchange of a hybrid functional moves orbitals between the ranks too, as device arrays unless
    # PARSEC_MPI_EXCHANGE_TRANSPORT=host (SCF/hybrid_mpi.py); a serial control has one rank.
    # One rank per node on several nodes shares bases over the GPUs of each rank where nested sharing applies
    # (PARSEC_MPI_NESTED_SHARING, a CHEBFF first solve): device arrays too, unless PARSEC_MPI_SHARED_TRANSPORT=host
    # or the MPI library has no GPU transport layer (decided below, once mpi4py is loaded and before MPI_Init).
    nested_launch = _nested_launch(args)
    shared_launch = _ranks_per_node_of_launch() > 1
    shared_setting = os.environ.get('PARSEC_MPI_SHARED_TRANSPORT', 'auto').strip().lower()
    exchange_launch = (not args.serial_control and _input_has_hybrid(args.input)
                       and os.environ.get('PARSEC_MPI_EXCHANGE_TRANSPORT', 'auto').strip().lower() != 'host')
    os.environ['MPICH_GPU_SUPPORT_ENABLED'] = (
        '1' if (shared_launch and shared_setting != 'host') or exchange_launch else '0')
    os.environ['PARSEC_CUPY_DEVICES'] = ','.join(map(str, args.devices))
    if args.serial_control:
        _keep_former_routes(os.environ)
    import cupy as cp
    # One compilation of a kernel that the device threads of this rank ask for at once (PARSEC_CUPY_COMPILE_ONCE).
    from parsec_python.acceleration.backends.cupy_compile import install_compile_once

    install_compile_once()
    import mpi4py
    mpi4py.rc.initialize = False
    mpi4py.rc.finalize = False
    from mpi4py import MPI
    if MPI.Is_initialized():
        raise RuntimeError('MPI was initialized before the runner configured its host-field transport')
    if os.environ['MPICH_GPU_SUPPORT_ENABLED'] != '1':
        # Cray MPICH reads the flag in MPI_Init; its GTL library, where linked, is mapped by now.
        flag, _NESTED_TRANSPORT_NOTE = _nested_gpu_support(
            nested_launch, shared_setting, nested_launch and _gpu_transport_layer_loaded())
        if flag is not None:
            os.environ['MPICH_GPU_SUPPORT_ENABLED'] = flag
    provided = MPI.Init_thread(required=MPI.THREAD_FUNNELED)
    comm = MPI.COMM_WORLD
    try:
        if provided < MPI.THREAD_FUNNELED:
            raise RuntimeError('MPI does not provide the required FUNNELED thread support')
        # one frame of a non-collinear gradient functional on every rank (V_xc/noncollinear.py frame_decision)
        from parsec_python.acceleration.V_xc.multicollinear_xc import agree_across_ranks

        agree_across_ranks(comm)
        return execute(args, cp, comm, MPI, time.perf_counter()-initialization_started, initial_affinity)
    except BaseException as error:
        print(f'FULL_SCF_FAILED rank={comm.rank}: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        traceback.print_exc()
        comm.Abort(1)
        raise
    finally:
        if not MPI.Is_finalized():
            MPI.Finalize()


if __name__ == '__main__':
    raise SystemExit(main())
