"""Checks of the k-point pools with ranks as threads (see test_kpoint_pools.py); prints ``RESULT {json}``.

    python -m parsec_python.acceleration.tests.pool_check eigensolver METHOD SIZES STEPS [EXCHANGE_BYTES]
    python -m parsec_python.acceleration.tests.pool_check scf DRIVER RANKS POOLS
    python -m parsec_python.acceleration.tests.pool_check sectors RANKS POOLS
    python -m parsec_python.acceleration.tests.pool_check guard RANKS SECTOR_POOLS PLAIN_POOLS
    python -m parsec_python.acceleration.tests.pool_check buffers RANKS [EXCHANGE_BYTES]
    python -m parsec_python.acceleration.tests.pool_check start SIZES
    python -m parsec_python.acceleration.tests.pool_check spin_orbit_projectors RANKS
    python -m parsec_python.acceleration.tests.pool_check stability RANKS POOLS [auto|off]

Run it with ``OPENBLAS_NUM_THREADS=1`` (test_kpoint_pools.py does): the package imports NumPy before
this module, so the settings below come too late for the BLAS of a ``-m`` run (:mod:`.thread_mpi`).  The
device code runs on the host (``numpy-device``).  ``eigensolver`` compares the shared-column eigensolver on each number of
ranks of ``SIZES`` (``1,2,3``) with the one-device solver over ``STEPS`` solves; ``scf`` runs the k-point
driver ``DRIVER`` of ``test_kpoint_parallel.DRIVERS`` on ``RANKS`` ranks in ``POOLS`` pools and in one
process, with one task per k-point (``PARSEC_KPOINT_SECTORS=off``); ``sectors`` the scalar SCF of the silicon cube
with the eight time-reversal invariant k-points split into the sectors of their little groups
(:mod:`..SCF.kpoint_sectors`), the same on the pools and in one process; ``guard`` the spin-polarized loop that
leaves the sectors of its k-points (the symmetry guard) and runs again on pools of another layout (:func:`check_guard`).
"""

from __future__ import annotations

import json
import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PARSEC_KPOINT_BACKEND"] = "numpy-device"
os.environ["PARSEC_KPOINT_WORKERS"] = "1"
os.environ.pop("PARSEC_MPI", None)
# the checks of the pools compare one task per k-point; ``sectors`` turns the split on for its runs
os.environ["PARSEC_KPOINT_SECTORS"] = "off"

import threading  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

from parsec_python.acceleration.Eigensolvers.chebff_columns import ColumnGroup, solve_column_eigval  # noqa: E402
from parsec_python.acceleration.Eigensolvers.chebff_spinor import solve_spinor_eigval  # noqa: E402
from parsec_python.acceleration.SCF.kpoint_pools import MPIPoolKPointSolver  # noqa: E402
from parsec_python.acceleration.tests.thread_mpi import run_ranks  # noqa: E402
from parsec_python.Eigensolvers import ChebFFSettings, EigvalSettings, SubspaceSettings  # noqa: E402

_REQUESTED = 30


def _operator(real: bool = False):
    """The Bloch operator of the fixture's k-point; ``real``: that of ``k = 0`` in real arithmetic (the real Gamma
    point, ``PARSEC_KPOINT_REAL_GAMMA``)."""
    from parsec_python.acceleration.Hamiltonian.device_bloch import DeviceBlochConverter, NumpyArrayBackend
    from parsec_python.Hamiltonian.kpoint_operator import KPointKohnShamHamiltonian
    from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture

    _PeriodicFixture.setUpClass()
    fx = _PeriodicFixture
    converter = DeviceBlochConverter(NumpyArrayBackend())
    if real:
        from parsec_python.V_ion import build_nonlocal_projectors

        gamma = np.zeros(3)
        projectors = build_nonlocal_projectors(fx.grid, fx.atoms, fx.pots, fx.specs, fx.cell.lattice_vectors, k_point=gamma)
        converter.real_gamma = True
        operator = converter.operator(KPointKohnShamHamiltonian(fx.laplacian, fx.gradient, fx.potential, projectors, gamma))
        if not operator.real_arithmetic:
            raise RuntimeError("the operator of k = 0 is not real")
        return operator
    host = KPointKohnShamHamiltonian(fx.laplacian, fx.gradient, fx.potential, fx.nonlocal_k, fx.k_point)
    return converter.operator(host)


def _settings(method: str) -> EigvalSettings:
    """``chebff`` or ``chebdav``; ``-smart`` appended: the smart SUBSPACE lower bound (Smart_Subspace)."""
    method, _, rule = method.partition("-")
    return EigvalSettings(
        safety_buffer=6,
        initial_method=method,
        chebff=ChebFFSettings(polynomial_degree=20, filter_cycles=3),
        subspace=SubspaceSettings(
            polynomial_degree=12, degree_delta=3, block_size=6, lower_bound_rule=rule or "monotone"
        ),
    )


def _solves(solve, steps: int):
    state, out = None, []
    for _ in range(steps):
        result = solve(state)
        state = result.state
        out.append((result.eigenvalues.copy(), None if result.residual_norms is None else result.residual_norms.copy()))
    return out


def check_buffers(ranks: int) -> dict:
    """The round buffers a group of the block route keeps (names and bytes) after a complex solve, then a real solve
    of ``k = 0`` (the real Gamma point beside the complex k-points of a pool), and in the other order."""

    operators = {"complex": _operator(False), "real": _operator(True)}
    settings = _settings("chebff")

    def rank(context):
        report = {}
        for order in (("complex", "real"), ("real", "complex")):
            group = ColumnGroup(context.comm, np)
            group.route = "block"
            stages = []
            for kind in order:
                solve_column_eigval(
                    operators[kind], _REQUESTED, settings=settings, group=group, state=None, xp=np, route="block"
                )
                stages.append({str(key): int(value.nbytes) for key, value in group._buffers.items()})
            report["-".join(order)] = stages
        return report

    return {"ranks": run_ranks(ranks, rank)}


def check_eigensolver(method: str, sizes: str, steps: int, real: bool = False) -> dict:
    operator = _operator(real)
    settings = _settings(method)
    converge = method.startswith("chebdav")
    reference = _solves(
        lambda state: solve_spinor_eigval(
            operator, _REQUESTED, settings=settings, state=state, xp=np, converge_first=converge
        ),
        steps,
    )
    report = {}
    for size in (int(value) for value in sizes.split(",")):
        kinds: list[str] = []

        def rank(context):
            group = ColumnGroup(context.comm, np)

            def solve(state):
                result = solve_column_eigval(
                    operator, _REQUESTED, settings=settings, group=group, state=state, xp=np, converge_first=converge
                )
                kinds.append(np.dtype(result.state.vectors.dtype).str)
                return result

            return _solves(solve, steps)

        results = run_ranks(size, rank)
        if real:
            report.setdefault("kinds", sorted(set(kinds)))
        equal = all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            for other in results[1:]
            for a, b in zip(other, results[0])
        )
        value_error = max(float(np.max(np.abs(a[0] - b[0]))) for a, b in zip(results[0], reference))
        norm_error = max(
            float(np.max(np.abs(a[1] - b[1]))) if a[1] is not None and b[1] is not None else (0.0 if a[1] is b[1] else 1.0)
            for a, b in zip(results[0], reference)
        )
        report[str(size)] = {"ranks_equal": bool(equal), "value_error": value_error, "norm_error": norm_error}
    return report


def _compare(results, reference) -> dict:
    """Every rank's numbers against those of the first rank (bit for bit) and of the one-device solver."""

    equal = all(
        all(np.array_equal(x, y) for x, y in zip(a, b)) for other in results[1:] for a, b in zip(other, results[0])
    )
    value_error = max(float(np.max(np.abs(a[0] - b[0]))) for a, b in zip(results[0], reference))
    norm_error = max(float(np.max(np.abs(a[1] - b[1]))) for a, b in zip(results[0], reference))
    cycles = [[int(a[2]) for a in results[0]], [int(b[2]) for b in reference]]
    return {"ranks_equal": bool(equal), "value_error": value_error, "norm_error": norm_error, "cycles": cycles}


def check_start(sizes: str) -> dict:
    """A first solve from the refined Ritz vectors of a smaller basis (``start``, ``PARSEC_KPOINT_SECTOR_WARM_GROWTH``)
    on the shared columns of each number of ranks of ``sizes`` (the former basis laid out over them), against the
    one-device solver from the same columns; ``moved``: how far that start moves the levels from a random start."""

    from parsec_python.acceleration.Eigensolvers.chebff_columns import ColumnLayout

    operator = _operator(False)
    settings = _settings("chebff")
    smaller = _REQUESTED - 8
    old = solve_spinor_eigval(operator, smaller, settings=settings, state=None, xp=np)
    old = solve_spinor_eigval(operator, smaller, settings=settings, state=old.state, xp=np)
    saved = np.asarray(old.state.vectors)
    width = int(saved.shape[1])

    def one(result):
        return [(result.eigenvalues.copy(), np.asarray(result.residual_norms).copy(), 0)]

    reference = one(solve_spinor_eigval(operator, _REQUESTED, settings=settings, state=None, xp=np, start=saved.copy()))
    cold = one(solve_spinor_eigval(operator, _REQUESTED, settings=settings, state=None, xp=np))
    report = {"moved": float(np.max(np.abs(reference[0][0] - cold[0][0])))}
    for size in (int(value) for value in sizes.split(",")):
        layout = ColumnLayout(width, settings.subspace.block_size, size)

        def rank(context):
            group = ColumnGroup(context.comm, np)
            local = np.ascontiguousarray(saved[:, layout.global_columns(group.rank)])
            return one(
                solve_column_eigval(
                    operator, _REQUESTED, settings=settings, group=group, state=None, xp=np, start=(layout, local)
                )
            )

        report[str(size)] = _compare(run_ranks(size, rank), reference)
    return report


_LOCAL = threading.local()


def _thread_solver(job, **options):
    return MPIPoolKPointSolver(job, context=_LOCAL.context, pools=_LOCAL.pools, **options)


def _summary(result) -> dict:
    density = getattr(result, "density", None)
    if density is None:
        density = result.density_up
    return {
        "converged": bool(result.converged),
        "iterations": int(result.iterations),
        "energy": float(result.energies.total),
        "fermi": float(result.fermi_level),
        "density": np.asarray(density, dtype=float).tolist(),
    }


def check_scf(name: str, ranks: int, pools: int) -> dict:
    from parsec_python.acceleration.tests import test_kpoint_parallel as fixtures

    driver, flags, soc = fixtures.DRIVERS[name]
    system = fixtures._system(soc=soc, criterion=1.0e-4, **flags)
    serial = _summary(driver(system, fixtures._K, fixtures._WEIGHTS))

    def rank(context):
        _LOCAL.context, _LOCAL.pools = context, pools
        return _summary(driver(system, fixtures._K, fixtures._WEIGHTS))

    with mock.patch("parsec_python.SCF.kpoints.make_kpoint_solver", _thread_solver):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def check_sectors(ranks: int, pools: int, real: bool = False) -> dict:
    """The scalar SCF of the silicon cube at the eight time-reversal invariant k-points, its k-points in the sectors
    of their little groups: the pools (tasks: the sectors) against one process.  ``real``: the floors of the real
    Gamma point and of the psi gauge at 0 (``kpoint_real``), so that the small cube takes them; the summaries count
    the real operators made (``real_operators``, over every rank of the pools)."""
    from dataclasses import replace

    from parsec_python.acceleration.Hamiltonian import device_bloch
    from parsec_python.acceleration.SCF import kpoint_real

    from parsec_python.acceleration.SCF import kpoint_sectors
    from parsec_python.acceleration.SCF.kpoint_sectors import sector_solver
    from parsec_python.acceleration.tests.test_periodic_point_group import silicon
    from parsec_python.SCF.kpoints import run_scf_kpoints
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    # "whole": one task per k-point (with kinetic=bloch: the psi gauge of the time-reversal invariant points)
    os.environ["PARSEC_KPOINT_SECTORS"] = "off" if os.environ.get("POOL_CHECK_WHOLE") else "auto"
    kpoint_sectors._MINIMUM_ENTRIES = 0  # the small cube is split all the same
    if real:
        kpoint_real._MINIMUM_ENTRIES = kpoint_real._PSI_MINIMUM_ENTRIES = 0
    made = {"real": 0}
    lock = threading.Lock()
    original = device_bloch.DeviceBlochConverter.operator

    def counted(converter, hamiltonian, **keywords):
        operator = original(converter, hamiltonian, **keywords)
        if operator.real_arithmetic:
            with lock:
                made["real"] += 1
        return operator

    device_bloch.DeviceBlochConverter.operator = counted
    if os.environ.get("POOL_CHECK_GROW"):
        # no margin and no extra states: sectors miss levels, get more states and are solved again
        kpoint_sectors._EXTRA_STATES = 0
        os.environ["PARSEC_KPOINT_SECTOR_MARGIN"] = "1.0"
    base = silicon("pbe", spacing=0.855)
    base = replace(base, scf=replace(base.scf, convergence_criterion=1.0e-7))
    system = prepare_periodic_single_point(base)
    side = float(np.asarray(base.periodic_cell.lattice_vectors)[0, 0])
    k_points = np.array([np.array(bits, dtype=float) * np.pi / side for bits in np.ndindex(2, 2, 2)])
    weights = np.full(8, 0.125)
    def counters(found) -> dict:
        detail = found.timings.detail
        names = ("tasks", "regrowths", "regrown_tasks", "rebuilds", "pairs")
        found_counters = {name: float(detail.get(f"kpoint_sector_{name}", 0.0)) for name in names}
        # the grown sectors that started from their Ritz vectors (PARSEC_KPOINT_SECTOR_WARM_GROWTH; on the pools those of
        # the pool of this rank)
        found_counters["warm_growths"] = float(detail.get("kpoint_warm_growths", 0.0))
        return found_counters

    result = run_scf_kpoints(system, k_points, weights)
    serial = dict(_summary(result), **counters(result), real_operators=made["real"])
    made["real"] = 0

    def solver(job, **options):
        found = sector_solver(job, _thread_solver, **options)
        return _thread_solver(job, **options) if found is None else found

    def rank(context):
        _LOCAL.context, _LOCAL.pools = context, pools
        found = run_scf_kpoints(system, k_points, weights)
        return dict(_summary(found), **counters(found))

    with mock.patch("parsec_python.SCF.kpoints.make_kpoint_solver", solver):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled, "pooled_real_operators": made["real"]}


def check_forces(ranks: int, pools: int, sectors: str) -> dict:
    """The nonlocal forces of the scalar k-point SCF (one atom of the silicon cube moved, Gamma and X) on pools of
    ranks against one process: the k-points whole (``sectors=off``) or in the sectors of their little groups."""
    from dataclasses import replace

    from parsec_python.acceleration.SCF import kpoint_sectors
    from parsec_python.acceleration.SCF.kpoint_sectors import sector_solver
    from parsec_python.acceleration.tests.test_periodic_point_group import silicon
    from parsec_python.SCF.kpoints import run_scf_kpoints
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    os.environ["PARSEC_KPOINT_SECTORS"] = sectors
    kpoint_sectors._MINIMUM_ENTRIES = 0
    base = silicon("pbe", spacing=0.855)
    atoms = list(base.atoms)
    atoms[0] = replace(atoms[0], position=np.asarray(atoms[0].position, dtype=float) + np.array([0.1, 0.0, 0.0]))
    base = replace(base, atoms=atoms, scf=replace(base.scf, convergence_criterion=1.0e-7))
    system = prepare_periodic_single_point(base)
    side = float(np.asarray(base.periodic_cell.lattice_vectors)[0, 0])
    k_points = np.array([np.zeros(3), np.pi / side * np.array([1.0, 0.0, 0.0])])
    weights = np.array([0.5, 0.5])

    def summary(found) -> dict:
        return dict(
            _summary(found),
            forces=np.asarray(found.nonlocal_forces, dtype=float).tolist(),
            tasks=float(found.timings.detail.get("kpoint_sector_tasks", 0.0)),
        )

    serial = summary(run_scf_kpoints(system, k_points, weights, compute_forces=True))

    def solver(job, **options):
        made = sector_solver(job, _thread_solver, **options)
        return _thread_solver(job, **options) if made is None else made

    def rank(context):
        _LOCAL.context, _LOCAL.pools = context, pools
        return summary(run_scf_kpoints(system, k_points, weights, compute_forces=True))

    with mock.patch("parsec_python.SCF.kpoints.make_kpoint_solver", solver):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def check_guard(ranks: int, sector_pools: int, plain_pools: int) -> dict:
    """The retry of the symmetry guard of the spin k-point sectors on pools of another layout, against one process.

    Two O atoms of a periodic cube (the origin and the centre, spin-polarized, 3000 K) at the Gamma point and at X:
    the loop in the sectors fails the guard after the start Hamiltonian and runs again with one task per k-point.
    The sectors are solved on ``sector_pools`` pools of one rank, pool ``j`` holding the sectors of the k-points
    ``k`` with ``k % sector_pools == j`` (each rank then caches the Bloch projectors of its own k-points, as the
    pools of one rank of a 16-rank run that holds one sector each); the retry runs on ``plain_pools`` pools, whose
    ranks build the projectors of a k-point together (the atoms dealt over them) where one of them lacks them.
    """
    import shutil
    import warnings

    from parsec_python.acceleration.SCF import kpoint_pools, kpoint_sectors
    from parsec_python.acceleration.SCF.kpoint_pools import PoolPlan
    from parsec_python.acceleration.SCF.kpoint_sectors import sector_solver
    from parsec_python.acceleration.tests import thread_mpi
    from parsec_python.acceleration.tests.test_kpoint_sector_guard import _oxygen
    from parsec_python.models import SpinSectorFallbackRecord
    from parsec_python.SCF.kpoints import run_scf_kpoints_spin_polarized
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    os.environ["PARSEC_KPOINT_SECTORS"] = "auto"
    os.environ["PARSEC_KPOINT_SECTOR_GUARD"] = "auto"
    kpoint_sectors._MINIMUM_ENTRIES = 0
    thread_mpi._TIMEOUT = 120.0  # ranks that disagree about a collective fail in minutes, not ten
    directory, problem = _oxygen("3000", body_centre=True, criterion="1.0e-5", max_iter=60)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            system = prepare_periodic_single_point(problem)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    side = float(np.asarray(problem.periodic_cell.lattice_vectors)[0, 0])
    k_points = np.array([np.zeros(3), np.pi / side * np.array([1.0, 0.0, 0.0])])
    weights = np.array([0.5, 0.5])

    def summary(found, records) -> dict:
        notes = [record for record in records if isinstance(record, SpinSectorFallbackRecord)]
        return dict(
            _summary(found),
            notes=[(note.stage, note.route) for note in notes],
            abandoned=float(found.timings.detail.get("kpoint_sector_abandoned", 0.0)),
        )

    serial_records: list = []
    serial = summary(
        run_scf_kpoints_spin_polarized(system, k_points, weights, callback=serial_records.append), serial_records
    )

    def by_kpoint(sizes, n_ranks, *arguments, **keywords):
        # the sectors of the k-points dealt by k-point over pools of one rank (planned on the root)
        items = _LOCAL.sectors._items
        assignment = tuple(
            tuple(position for position, (task, _) in enumerate(items) if task % len(k_points) % sector_pools == pool)
            for pool in range(sector_pools)
        )
        return PoolPlan(
            pools=sector_pools, sizes=(1,) * sector_pools, tasks=len(items), bytes_per_rank=0, balance=1.0,
            assignment=assignment,
        )

    def inner(job, **options):
        return MPIPoolKPointSolver(job, context=_LOCAL.context, pools=sector_pools, **options)

    def solver(job, **options):
        made = sector_solver(job, inner, **options)
        if made is None:
            return MPIPoolKPointSolver(job, context=_LOCAL.context, pools=plain_pools, **options)
        _LOCAL.sectors = made
        return made

    def rank(context):
        _LOCAL.context = context
        records: list = []
        found = run_scf_kpoints_spin_polarized(system, k_points, weights, callback=records.append)
        return summary(found, records)

    with mock.patch("parsec_python.SCF.kpoints.make_kpoint_solver", solver), mock.patch.object(
        kpoint_pools, "plan_pools_by_size", by_kpoint
    ):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def _spinor_cell(soc: bool, symmetric: bool = False, **flags):
    """Two Au atoms off the symmetric sites of the 8 bohr cube of ``test_kpoint_parallel`` (nonzero forces), with the
    spinor settings ``flags``, prepared on the tables of the file as that fixture is; ``symmetric``: the pair along z
    of an 8 x 8 x 16 bohr cell, atom 0 moved 0.05 bohr along z (C2z and the mirrors about x and y kept: the double-group
    sectors of the k-points along z)."""
    from parsec_python import (
        Atom,
        EigensolverSettings,
        HartreeSettings,
        PeriodicCell,
        PeriodicGridSettings,
        SCFSettings,
        SinglePointInput,
        SpeciesPotential,
    )
    from parsec_python.acceleration.tests import test_kpoint_parallel as fixtures
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    box = fixtures._BOX
    if symmetric:
        if os.environ.get("POOL_CHECK_PAIRS") == "1":
            # antiparallel moments about the inversion centre between the atoms: the Kramers pairs of the inversion
            # times time reversal in the sectors of the non-collinear loop
            atoms = [Atom("Au", [4.0, 4.0, 4.0], [0.0, 0.0, 1.0]), Atom("Au", [4.0, 4.0, 12.0], [0.0, 0.0, -1.0])]
        else:
            atoms = [Atom("Au", [4.0, 4.0, 4.05], [0.0, 0.0, 1.0]), Atom("Au", [4.0, 4.0, 12.0], [0.0, 0.0, 1.0])]
        lattice = np.diag([8.0, 8.0, 16.0])
    else:
        atoms = [
            Atom("Au", [0.31 * box, 0.27 * box, 0.25 * box], [0.0, 0.0, 1.0]),
            Atom("Au", [0.69 * box, 0.73 * box, 0.70 * box], [0.6, 0.0, 0.8]),
        ]
        lattice = box * np.eye(3)
    problem = SinglePointInput(
        atoms=atoms,
        pseudopotentials={
            "Au": SpeciesPotential(fixtures._AU_POTRE, 0, spin_orbit=soc, initial_spin_polarization=0.3)
        },
        grid=PeriodicGridSettings(spacing=8.0 / 13.0 if symmetric else 0.6, expansion_order=6),
        periodic_cell=PeriodicCell(lattice_vectors=lattice),
        scf=SCFSettings(
            max_iterations=120, number_of_states=32,
            convergence_criterion=float(os.environ.get("POOL_CHECK_CRITERION", "1.0e-8")), **flags
        ),
        hartree=HartreeSettings(multipole_order=4),
        eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-8),
    )
    with mock.patch.dict(os.environ, {"PARSEC_LOCAL_FILTER": "off"}):
        return prepare_periodic_single_point(problem)


def check_spinor(name: str, ranks: int, pools: int, forces: bool, sectors: bool = False) -> dict:
    """A spinor k-point driver (``soc``, ``soc_spin_polarized`` or ``noncollinear`` of ``test_kpoint_parallel.DRIVERS``)
    of two Au atoms at two k-points on ``ranks`` ranks in ``pools`` pools (``PARSEC_MPI_SPINOR_POOLS=auto``: the
    spinors on the k-point pools, the moments and with ``forces`` the nonlocal force summed over the columns of the
    ranks) against one process.  ``sectors``: the symmetric pair at Gamma and a k-point along z in the double-group
    sectors of the k-points at any size (``PARSEC_SOC_KPOINT_SECTORS=on``, ``PARSEC_SOC_SPIN_KPOINT_SECTORS=on``; the
    non-collinear loop in those of its moments, ``PARSEC_NONCOLLINEAR_KPOINT_SECTORS=on`` with the guard off), the
    sectors as the tasks of the pools."""
    from parsec_python.acceleration.Parallel import mpi
    from parsec_python.acceleration.tests import test_kpoint_parallel as fixtures

    driver, flags, soc = fixtures.DRIVERS[name]
    system = _spinor_cell(soc, symmetric=sectors, **flags)
    if sectors:
        os.environ.update(
            PARSEC_SOC_KPOINT_SECTORS="on", PARSEC_SOC_SPIN_KPOINT_SECTORS="on",
            PARSEC_NONCOLLINEAR_KPOINT_SECTORS="on", PARSEC_KPOINT_SECTOR_GUARD="off",
        )
        k_points = 2.0 * np.pi / 16.0 * np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]])
    else:
        k_points = 2.0 * np.pi / fixtures._BOX * np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.0]])
    # ("unequal": k-points of unequal weights, as a mesh reduced by its group gives them)
    weights = np.array([0.25, 0.75]) if os.environ.get("POOL_CHECK_UNEQUAL") == "1" else np.array([0.5, 0.5])
    os.environ["PARSEC_KPOINT_POOLS"] = str(pools)

    def summary(found) -> dict:
        found_forces = getattr(found, "nonlocal_forces", None)
        timings = found.timings
        detail = timings if isinstance(timings, dict) else getattr(timings, "detail", {})
        return {
            "converged": bool(found.converged),
            "iterations": int(found.iterations),
            "energy": float(found.energies.total),
            "fermi": float(found.fermi_level),
            "moments": np.asarray(found.state_moments, dtype=float).tolist(),
            "forces": None if found_forces is None else np.asarray(found_forces, dtype=float).tolist(),
            "sector_tasks": float(detail.get("eig_spinor_sector_tasks", 0.0)),
            "sector_kpoints": float(detail.get("eig_spinor_sector_kpoints", 0.0)),
        }

    fortran = os.environ.get("POOL_CHECK_FORTRAN") == "1"
    if fortran:
        # the forces of the Fortran-derived routines (Forces.spin_orbit_fortran): in one process from the spinors of
        # every k-point, on the pools from the terms the ranks sum over their columns (compute_forces "fortran")
        from parsec_python.Forces.spin_orbit_fortran import compute_spin_orbit_forces

        base_summary = summary

        def summary(found) -> dict:  # noqa: F811 - the forces of the routines in place of the nonlocal term
            values = base_summary(found)
            values["forces"] = np.asarray(compute_spin_orbit_forces(system, found).total, dtype=float).tolist()
            return values

        serial = summary(driver(system, k_points, weights, keep_wavefunctions=True))
        keywords = {"compute_forces": "fortran"}
    else:
        keywords = {"compute_forces": True} if forces else {}
        serial = summary(driver(system, k_points, weights, **keywords))
    names = []

    def context():
        return getattr(_LOCAL, "context", None)

    def rank(found_context):
        _LOCAL.context = found_context
        found = driver(system, k_points, weights, **keywords)
        return summary(found)

    from parsec_python.acceleration.SCF import kpoint_parallel

    original = kpoint_parallel._plain_solver

    def plain(job, **options):
        made = original(job, **options)
        names.append(type(made).__name__)
        return made

    # the spin-orbit pairs of a k-point built by the ranks of its pool together: (ranks of the pool, atoms of each)
    dealt = []
    builder = MPIPoolKPointSolver.spin_orbit_projector_builder

    def counted(self, *arguments, **keywords):
        built = builder(self, *arguments, **keywords)
        dealt.append(int(self.group.size))
        return built

    with (
        mock.patch.object(mpi, "context", context),
        mock.patch.object(kpoint_parallel, "_plain_solver", plain),
        mock.patch.object(MPIPoolKPointSolver, "spin_orbit_projector_builder", counted),
    ):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled, "solvers": sorted(set(names)), "pool_builds": sorted(dealt)}


def check_fortran_forces(name: str, ranks: int, pools: int, sectors: bool = False) -> dict:
    """The forces of the Fortran-derived routines (:func:`parsec_python.Forces.periodic.compute_periodic_forces`) of
    the scalar (``scalar``) or collinear spin (``spin_polarized``) k-point loop of the two Au atoms of
    :func:`_spinor_cell` at two k-points: in one process from the orbitals of every k-point
    (``keep_wavefunctions``), on ``ranks`` ranks in ``pools`` pools from the nonlocal force the ranks sum over their
    columns in the last step (``compute_forces="fortran"``, :class:`parsec_python.Forces.periodic.KPointNonlocalForceTerms`).
    ``POOL_CHECK_UNEQUAL=1``: k-points of unequal weights; ``sectors``: the k-points split into the sectors of their
    little groups (any size) in both runs."""
    from parsec_python.acceleration.SCF import kpoint_sectors
    from parsec_python.acceleration.SCF.kpoint_sectors import sector_solver
    from parsec_python.acceleration.tests import test_kpoint_parallel as fixtures
    from parsec_python.Forces.periodic import compute_periodic_forces

    driver, flags, _ = fixtures.DRIVERS[name]
    if sectors:
        os.environ["PARSEC_KPOINT_SECTORS"] = "auto"
        os.environ["PARSEC_KPOINT_SECTOR_GUARD"] = "off"
        kpoint_sectors._MINIMUM_ENTRIES = 0
    system = _spinor_cell(False, symmetric=sectors, **flags)
    if sectors:
        k_points = 2.0 * np.pi / 16.0 * np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]])
    else:
        k_points = 2.0 * np.pi / fixtures._BOX * np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.0]])
    weights = np.array([0.25, 0.75]) if os.environ.get("POOL_CHECK_UNEQUAL") == "1" else np.array([0.5, 0.5])
    os.environ["PARSEC_KPOINT_POOLS"] = str(pools)

    def summary(found) -> dict:
        forces = compute_periodic_forces(system, found)
        detail = getattr(found.timings, "detail", {}) or {}
        return dict(
            _summary(found),
            forces=np.asarray(forces.total, dtype=float).tolist(),
            nonlocal_forces=None
            if getattr(found, "nonlocal_forces", None) is None
            else np.asarray(found.nonlocal_forces, dtype=float).tolist(),
            tasks=float(detail.get("kpoint_sector_tasks", 0.0)),
        )

    serial = summary(driver(system, k_points, weights, keep_wavefunctions=True))

    def solver(job, **options):
        made = sector_solver(job, _thread_solver, **options)
        return _thread_solver(job, **options) if made is None else made

    def rank(context):
        _LOCAL.context, _LOCAL.pools = context, pools
        return summary(driver(system, k_points, weights, compute_forces="fortran"))

    with mock.patch("parsec_python.SCF.kpoints.make_kpoint_solver", solver):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def check_ldau(spin: bool, ranks: int, pools: int) -> dict:
    """The k-point SCF of the Ag cell of ``test_periodic_corrections`` with LDA+U (U = 4 eV) at Gamma and X, scalar or
    spin-polarized, on ``ranks`` ranks in ``pools`` pools against one process: the occupation matrices of the d shell
    summed by the ranks over their columns."""
    from parsec_python.acceleration.Parallel import mpi
    from parsec_python.acceleration.tests import test_periodic_corrections
    from parsec_python.acceleration.tests.test_periodic_corrections import _TWO_K, _ag
    from parsec_python.Grid import kpoint_sampling
    from parsec_python.SCF.kpoints import run_scf_kpoints, run_scf_kpoints_spin_polarized
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    extra = "Spin_Polarization: .true.\nZero_Average_Vxc: .true.\n" if spin else ""
    test_periodic_corrections.setUpModule()  # the folder of the fixture's inputs
    problem = _ag(kpoints=_TWO_K, iterations=60, extra=extra).problem
    system = prepare_periodic_single_point(problem)
    k_points, weights = kpoint_sampling(problem)
    driver = run_scf_kpoints_spin_polarized if spin else run_scf_kpoints
    os.environ["PARSEC_KPOINT_POOLS"] = str(pools)

    def summary(found) -> dict:
        hubbard = getattr(found, "hubbard", None)
        return {
            "converged": bool(found.converged),
            "iterations": int(found.iterations),
            "energy": float(found.energies.total),
            "fermi": float(found.fermi_level),
            "hubbard_energy": None if hubbard is None else float(hubbard.energy),
        }

    serial = summary(driver(system, k_points, weights))

    def context():
        return getattr(_LOCAL, "context", None)

    def rank(found_context):
        _LOCAL.context = found_context
        return summary(driver(system, k_points, weights))

    with mock.patch.object(mpi, "context", context):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def check_stability(ranks: int, pools: int, switch: str) -> dict:
    """The opt-in full-grid stability test (``PARSEC_SPIN_FULL_GRID_STABILITY=auto``) of the collinear spin k-point loop
    of the stretched H chain of ``test_kpoint_spin_stability`` at the Gamma point (its non-magnetic state is unstable
    against the antiferromagnetic one), on ``ranks`` ranks in ``pools`` pools under ``PARSEC_SPIN_STABILITY_MPI`` =
    ``switch``, against one process; and the loop without the test on the pools."""
    from parsec_python.acceleration.Parallel import mpi
    from parsec_python.acceleration.SCF import kpoint_spin_stability as kss
    from parsec_python.acceleration.tests.test_kpoint_spin_stability import _chain
    from parsec_python.SCF.kpoints import run_scf_kpoints_spin_polarized
    from parsec_python.SCF.pbc import prepare_periodic_single_point

    os.environ["PARSEC_KPOINT_POOLS"] = str(pools)
    os.environ[kss.MPI_SWITCH] = switch
    system = prepare_periodic_single_point(_chain())

    def run(test: bool) -> dict:
        notes = []

        def callback(record):
            if type(record).__name__ == "SpinSectorFallbackRecord":
                notes.append([str(record.route), str(record.reason)])

        if test:
            os.environ["PARSEC_SPIN_FULL_GRID_STABILITY"] = "auto"
        else:
            os.environ.pop("PARSEC_SPIN_FULL_GRID_STABILITY", None)
        found = run_scf_kpoints_spin_polarized(system, np.zeros((1, 3)), np.ones(1), callback=callback)
        detail = getattr(getattr(found, "timings", None), "detail", None) or {}
        return {
            "converged": bool(found.converged),
            "iterations": int(found.iterations),
            "energy": float(found.energies.total),
            "free": float(kss.result_free_energy(found, 500.0)),
            "notes": notes,
            "largest": detail.get("kpoint_spin_stability_largest"),
            "probes": detail.get("kpoint_spin_stability_probes"),
            "continuation": detail.get("kpoint_spin_continuation_iterations"),
            "moment": float(np.sum(found.density_up - found.density_down) * system.grid.volume_element),
            "absolute_moment": float(np.sum(np.abs(found.density_up - found.density_down)) * system.grid.volume_element),
        }

    serial = {"test": run(True), "plain": run(False)}

    def context():
        return getattr(_LOCAL, "context", None)

    def rank(found_context):
        _LOCAL.context = found_context
        return {"test": run(True), "plain": run(False)}

    with mock.patch.object(mpi, "context", context):
        pooled = run_ranks(ranks, rank)
    return {"serial": serial, "pooled": pooled}


def check_spin_orbit_projectors(ranks: int) -> dict:
    """The spin-orbit projector pairs of the two Au atoms of :func:`_spinor_cell` at a k-point, built with the atoms
    dealt over a pool of ``ranks`` ranks (:meth:`MPIPoolKPointSolver.spin_orbit_projector_builder`), against one
    build: the same atoms, rows and values, bit for bit."""
    from parsec_python.Eigensolvers.perturbative_soc import build_spin_orbit_projectors
    from parsec_python.SCF.kpoint_solver import KPointJob
    from parsec_python.acceleration.tests import test_kpoint_parallel as fixtures

    system = _spinor_cell(True)
    k_point = 2.0 * np.pi / fixtures._BOX * np.array([0.25, 0.25, 0.0])
    arguments = (system.grid, system.cell_atoms, system.pseudopotentials, system.input.pseudopotentials,
                 system.input.periodic_cell.lattice_vectors)
    whole = build_spin_orbit_projectors(*arguments, k_point=k_point)

    def rank(context):
        solver = MPIPoolKPointSolver(
            KPointJob(1, 4, lambda *a: None, lambda *a: None, lambda *a: None), problem_size=system.grid.size,
            context=context,
        )
        solver._pool_comm = context.comm
        solver.group = ColumnGroup(context.comm, np)
        built = solver.spin_orbit_projector_builder(*arguments, k_point=k_point)
        same = len(built) == len(whole) and all(
            a.atom_index == b.atom_index and np.array_equal(a.support_rows, b.support_rows)
            and np.array_equal(a.v_ion, b.v_ion) and np.array_equal(a.v_so, b.v_so) and tuple(a.sign) == tuple(b.sign)
            for a, b in zip(built, whole)
        )
        return {"same": bool(same), "atoms": [int(item.atom_index) for item in built]}

    return {"ranks": run_ranks(ranks, rank), "atoms": [int(item.atom_index) for item in whole]}


def check_projectors(ranks: int) -> dict:
    """The Bloch projectors built with the atoms dealt over a pool of ``ranks`` ranks against one build."""
    import scipy.sparse as sp
    from types import SimpleNamespace

    from parsec_python.SCF.kpoint_solver import KPointJob
    from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture
    from parsec_python.V_ion import build_nonlocal_projectors

    _PeriodicFixture.setUpClass()
    fx = _PeriodicFixture
    arguments = (fx.grid, fx.atoms, fx.pots, fx.specs, fx.cell.lattice_vectors)
    whole = build_nonlocal_projectors(*arguments, k_point=fx.k_point)

    def rank(context):
        solver = MPIPoolKPointSolver(
            KPointJob(1, 4, lambda *a: None, lambda *a: None, lambda *a: None), problem_size=fx.grid.size, context=context
        )
        solver._pool_comm = context.comm
        solver.group = ColumnGroup(context.comm, np)
        built = solver.projector_builder(*arguments, k_point=fx.k_point)
        difference = abs(sp.csc_matrix(built.projectors) - whole.projectors)
        return {
            "error": float(difference.max()) if difference.nnz else 0.0,
            "labels": list(built.labels) == list(whole.labels),
            "signs": bool(np.array_equal(built.signs, whole.signs)),
            # the decision of the pool to build: where the last rank lacks a k-point's projectors, and where none does
            "any": [solver.pool_any(context.rank == ranks - 1), solver.pool_any(False)],
        }

    return {"ranks": run_ranks(ranks, rank)}


def main() -> None:
    # "route=<rows|block>" anywhere: the PARSEC_KPOINT_RITZ of the run
    for argument in [a for a in sys.argv[1:] if a.startswith("route=")]:
        os.environ["PARSEC_KPOINT_RITZ"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "grow": sectors without margin (check_sectors), so that they get more states and are solved again
    if "whole" in sys.argv[1:]:
        os.environ["POOL_CHECK_WHOLE"] = "1"
        sys.argv.remove("whole")
    # "trimoff": PARSEC_KPOINT_TRIM_REAL=off (the u gauge and every sector of the time-reversal invariant points)
    if "trimoff" in sys.argv[1:]:
        os.environ["PARSEC_KPOINT_TRIM_REAL"] = "off"
        sys.argv.remove("trimoff")
    if "grow" in sys.argv[1:]:
        os.environ["POOL_CHECK_GROW"] = "1"
        sys.argv.remove("grow")
    # "locking=<off|auto|on>": the PARSEC_FIRST_SOLVE_LOCKING of the run (the converged first solves)
    for argument in [a for a in sys.argv[1:] if a.startswith("locking=")]:
        os.environ["PARSEC_FIRST_SOLVE_LOCKING"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "merge=<auto|off>": the PARSEC_KPOINT_FILTER_MERGE of the run (the later filters)
    for argument in [a for a in sys.argv[1:] if a.startswith("merge=")]:
        os.environ["PARSEC_KPOINT_FILTER_MERGE"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "warm=<auto|all|off>": the PARSEC_KPOINT_SECTOR_WARM_GROWTH of the run
    for argument in [a for a in sys.argv[1:] if a.startswith("warm=")]:
        os.environ["PARSEC_KPOINT_SECTOR_WARM_GROWTH"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "assign=<auto|cyclic>": the PARSEC_KPOINT_POOL_ASSIGN of the run (tasks of different sizes)
    for argument in [a for a in sys.argv[1:] if a.startswith("assign=")]:
        os.environ["PARSEC_KPOINT_POOL_ASSIGN"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "kinetic=<gradient|bloch|trim>": the PARSEC_KPOINT_KINETIC of the run (the Bloch form at the time-reversal
    # invariant points: the conjugate pairs of their sectors, PARSEC_KPOINT_TRIM_REAL)
    for argument in [a for a in sys.argv[1:] if a.startswith("kinetic=")]:
        os.environ["PARSEC_KPOINT_KINETIC"] = argument.split("=", 1)[1]
        sys.argv.remove(argument)
    # "real": the eigensolver of the real operator of k = 0 (the real Gamma point, PARSEC_KPOINT_REAL_GAMMA)
    real = "real" in sys.argv[1:]
    if real:
        sys.argv.remove("real")
    mode = sys.argv[1]
    if mode == "eigensolver":
        exchange = sys.argv[5] if len(sys.argv) > 5 else None
        if exchange is not None:
            os.environ["PARSEC_MPI_SHARED_EXCHANGE_BYTES"] = exchange
        payload = check_eigensolver(sys.argv[2], sys.argv[3], int(sys.argv[4]), real=real)
    elif mode == "scf":
        payload = check_scf(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "sectors":
        payload = check_sectors(int(sys.argv[2]), int(sys.argv[3]), real=real)
    elif mode == "forces":
        payload = check_forces(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif mode == "guard":
        payload = check_guard(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "ldau":
        payload = check_ldau(sys.argv[2] == "spin", int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "stability":
        payload = check_stability(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "auto")
    elif mode == "fortranforces":
        if "unequal" in sys.argv[5:]:
            os.environ["POOL_CHECK_UNEQUAL"] = "1"
        payload = check_fortran_forces(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), "sectors" in sys.argv[5:])
    elif mode == "spinor":
        if "fortran" in sys.argv[6:]:
            # the forces of the Fortran-derived routines (check_spinor)
            os.environ["POOL_CHECK_FORTRAN"] = "1"
        if "unequal" in sys.argv[6:]:
            # k-points of unequal weights (check_spinor)
            os.environ["POOL_CHECK_UNEQUAL"] = "1"
        if "pairs" in sys.argv[6:]:
            # the symmetric pair with antiparallel moments (_spinor_cell)
            os.environ["POOL_CHECK_PAIRS"] = "1"
        if "loose" in sys.argv[6:]:
            # an SCF criterion of 1e-6 Ry in place of 1e-8 (a loop that stalls between them)
            os.environ["POOL_CHECK_CRITERION"] = "1.0e-6"
        payload = check_spinor(
            sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "forces", "sectors" in sys.argv[6:]
        )
    elif mode == "projectors":
        payload = check_projectors(int(sys.argv[2]))
    elif mode == "spin_orbit_projectors":
        payload = check_spin_orbit_projectors(int(sys.argv[2]))
    elif mode == "start":
        payload = check_start(sys.argv[2])
    elif mode == "buffers":
        exchange = sys.argv[3] if len(sys.argv) > 3 else None
        if exchange is not None:
            os.environ["PARSEC_MPI_SHARED_EXCHANGE_BYTES"] = exchange
        payload = check_buffers(int(sys.argv[2]))
    else:
        raise SystemExit(f"unknown mode {mode}")
    print("RESULT " + json.dumps(payload))


if __name__ == "__main__":
    main()
