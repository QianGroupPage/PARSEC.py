"""Kernels of a calculation compiled ahead of their first launch, beside its preparation (``PARSEC_CUPY_COMPILE_AHEAD``).

With an empty CuPy kernel cache (the first run after an installation or an upgrade of CuPy, or on a node whose
``CUPY_CACHE_DIR`` is new) a calculation compiles every kernel where it first launches it, one after the other on
the thread that needs it.  NVRTC lets go of the interpreter lock while it compiles, and the compilations of raw
modules of one process run side by side (four device XC modules on four threads in 0.59 s against 1.74 s one
after the other on an A100 node).  The CUB reductions of CuPy do not: two of them on two threads took as long as
one after the other, and a compilation of CUB held back the other compilations of the process while it ran.  Their
tests of finiteness take a kernel of their own instead (:mod:`.device_checks`), and nothing here compiles CUB.

:func:`start` hands the kernels an input will need to a few background threads as soon as the input is read.
They compile the same source with the same options through the same CuPy entry as the code that launches the
kernel later, which then reads the binary from CuPy's kernel cache or waits for a compilation still running
(:mod:`.cupy_compile`, ``PARSEC_CUPY_COMPILE_ONCE``).  The binaries, and every number of the calculation, are the
ones the calculation would have compiled itself; only the time of the compilation moves.  A kernel compiled ahead
that the calculation then does not launch costs a background thread its seconds and nothing else, and a task that
fails is dropped: the calculation compiles and reports what it needs itself.

The threads load the modules on a device of the process (the first of ``PARSEC_CUPY_DEVICES``) and launch nothing,
but for the kernels of CuPy's own elementwise, indexing and reduction routines that the generalized Rayleigh-Ritz of
the k-point solver takes (:func:`..Eigensolvers.chebff_spinor.warm_generalized_ritz`), that the short Lanczos
bound and the generalized Rayleigh-Ritz of the first solve of a cluster or a Gamma cell take
(:mod:`..Eigensolvers.warm_first_solve`) and the structure-factor series of the local ionic potential of a cell
(:func:`..V_ion.periodic_local_device.warm_kernels`): CuPy compiles those only where they are launched, so those
tasks run the step once on small blocks on a stream of their own that does not wait for the default stream, and
drop the numbers.
An MPI rank that sees several devices and has not been given its own does not compile ahead (it could pick a
device another rank uses).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import os
from queue import Empty, SimpleQueue
import threading
from typing import Any, Callable

SETTING = "PARSEC_CUPY_COMPILE_AHEAD"
#: Background threads at most (each compiles one kernel at a time; NVRTC is single-threaded).
MAX_THREADS = 4
_WORLD_SIZE_VARIABLES = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "SLURM_STEP_NUM_TASKS",
    "SLURM_NTASKS",
)


def compile_ahead_setting() -> str:
    """``PARSEC_CUPY_COMPILE_AHEAD``: ``auto`` (the default) or ``off``.

    ``auto``: :func:`start` compiles the kernels an input will need on background threads beside its preparation
    (the same binaries, the same numbers); ``off``: every kernel is compiled where it is first launched, as before.
    """

    value = os.environ.get(SETTING, "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError(f"{SETTING} must be auto or off, not {value!r}")
    return value


@dataclass(frozen=True)
class Task:
    """One compilation ahead: ``key`` names it once per process, ``run(cp, device_id)`` compiles it."""

    key: tuple
    run: Callable[[Any, int], Any]


# ---------------------------------------------------------------------------
# The tasks
# ---------------------------------------------------------------------------


def _device_checks(cp, device_id: int) -> None:
    # the tests of finiteness of every route (backends/device_checks.py)
    from . import device_checks

    device_checks.kernels(cp)


def _orbital_density(cp, device_id: int) -> None:
    from ..Occupations.device_density import density_kernel

    density_kernel(cp)


def _ionic_sum(cp, device_id: int) -> None:
    from ..V_ion import cupy_ionic
    from .cupy_compile import compile_cupy_raw

    compile_cupy_raw(cupy_ionic._kernel())


def _symmetric_boundary(cp, device_id: int) -> None:
    from ..Hartree.cupy_boundary import symmetry_kernels

    symmetry_kernels(cp)


def _projectors(cp, device_id: int) -> None:
    from . import cupy_projectors

    cupy_projectors._kernels(cp)


#: The kernels a cluster builds first, in its preparation: the orbital densities, the ionic potential, the
#: multipole boundary of the Hartree potential in the symmetry wedge and the factors of the projectors.
_CLUSTER_SETUP = (
    Task(("orbital_density",), _orbital_density),
    Task(("ionic_sum",), _ionic_sum),
    Task(("symmetric_boundary",), _symmetric_boundary),
    Task(("projectors",), _projectors),
)


def _device_xc(functional: str, spin_polarized: bool) -> Callable[[Any, int], Any]:
    def run(cp, device_id: int) -> None:
        from ..V_xc import device_xc

        device_xc._kernels(cp, device_id, device_xc.kernel_names(functional, spin_polarized=spin_polarized))

    return run


def _stencil_xc(cp, device_id: int) -> None:
    # the stencils of the meta-GGA evaluator (V_xc/meta_gga_xc.py)
    from ..V_xc import device_xc

    device_xc._kernels(cp, device_id, ("xc_adjoint", "xc_gradient"))


def _hybrid_xc(scf, spin_polarized: bool) -> Callable[[Any, int], Any]:
    def run(cp, device_id: int) -> None:
        from parsec_python.SCF.hybrid import hybrid_functional_of

        from ..V_xc import device_hybrid_xc

        functional = hybrid_functional_of(scf)
        device_hybrid_xc.evaluator_kernels(
            cp, device_id, functional.semilocal, spin_polarized=spin_polarized
        )

    return run


def _isdf(cp, device_id: int) -> None:
    # the K-means of the interpolated exchange (PARSEC_FOCK_ISDF, Hamiltonian/exchange_isdf.py)
    from ..Hamiltonian.exchange_isdf import kernels

    kernels(cp)


def _isdf_requested() -> bool:
    from ..Hamiltonian.exchange_isdf import fock_isdf_setting

    try:
        return fock_isdf_setting() is not None
    except ValueError:  # (refused where the exchange is set up)
        return False


def _generalized_ritz(complex_values: bool) -> Callable[[Any, int], Any]:
    # the kernels of the generalized Rayleigh-Ritz of the k-point and spinor solver of one device
    # (Eigensolvers/chebff_spinor.py; PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES), run once on a small block
    def run(cp, device_id: int) -> None:
        from ..Eigensolvers.chebff_spinor import warm_generalized_ritz

        warm_generalized_ritz(cp, complex_values)

    return run


def _generalized_ritz_tasks(problem, scf, kpoint_solver: bool) -> list[Task]:
    """The tasks of :func:`_generalized_ritz` (the complex blocks of the k-points and spinors and the real ones of the
    Gamma point and the real sectors, on two threads) where the input takes the k-point or spinor solver of one device
    with the generalized Rayleigh-Ritz, under ``PARSEC_KPOINT_GENERALIZED_RITZ=auto`` and
    ``PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all``: a self-consistent spin-orbit or a non-collinear run, and a
    Monkhorst-Pack mesh or a k-point list where ``kpoint_solver`` says that the run keeps it (the command line asks
    once it has decided whether the mesh is solved as the Gamma point of a supercell, ``PARSEC_KPOINT_SUPERCELL``);
    else none."""

    sampled = (getattr(problem, "monkhorst_pack_dimensions", None) is not None
               or getattr(problem, "kpoints", None) is not None)
    spinors = bool(getattr(scf, "self_consistent_spin_orbit", False) or getattr(scf, "noncollinear", False))
    if not ((sampled and kpoint_solver) or spinors):
        return []
    from ..Eigensolvers.chebff_columns import generalized_ritz_on

    try:
        if not generalized_ritz_on("device"):
            return []
    except ValueError:  # (refused at the preparation)
        return []
    return [Task(("generalized_ritz", "complex"), _generalized_ritz(True)),
            Task(("generalized_ritz", "real"), _generalized_ritz(False))]


def _first_solve(steps: tuple[str, ...]) -> Callable[[Any, int], Any]:
    # the device steps of the first solve of a cluster or a Gamma cell, one after the other on one thread, in the order
    # the run takes them: the module of the pseudo-atomic start ("atomic_start", Eigensolvers/atomic_start.py, formed
    # in the preparation), the short Lanczos bound ("lanczos") and the generalized Rayleigh-Ritz step
    # ("generalized_ritz") run once on a small block (Eigensolvers/warm_first_solve.py)
    def run(cp, device_id: int) -> None:
        from ..Eigensolvers import warm_first_solve
        from ..Eigensolvers.atomic_start import _module

        for step in steps:
            if step == "atomic_start":
                _module(cp)
            else:
                getattr(warm_first_solve, f"warm_{step}")(cp)

    return run


def _periodic_local(part: str) -> Callable[[Any, int], Any]:
    # one stage of the structure-factor series, or the short-range kernel, of the local ionic potential of a cell on the
    # device (V_ion/periodic_local_device.py, PARSEC_PERIODIC_SETUP_DEVICE), run once on a small cell
    def run(cp, device_id: int) -> None:
        from ..V_ion.periodic_local_device import warm_kernels

        warm_kernels(cp, part)

    return run


def _gamma_alone(problem) -> bool:
    """Whether ``problem`` samples no k-point but the Gamma point: a cluster, a cell without a mesh or a list, a mesh of
    one unshifted point or a list of the zero vector alone."""

    import numpy as np

    dimensions = getattr(problem, "monkhorst_pack_dimensions", None)
    points = getattr(problem, "kpoints", None)
    if points is not None:
        found = np.asarray(points, dtype=np.float64)
        return found.ndim == 2 and found.shape[0] == 1 and not np.any(found[0, :3])
    if dimensions is None:
        return True
    shift = getattr(problem, "monkhorst_pack_shift", None)
    return all(int(value) == 1 for value in dimensions) and (shift is None or not np.any(np.asarray(shift, dtype=float)))


def _first_solve_tasks(problem, scf) -> list[Task]:
    """The task of the first solve of a cluster or a cell at the Gamma point alone (:func:`_gamma_alone`; a mesh solved
    as the Gamma point of a supercell is planned when the command line has taken that route), whose first solver is
    CHEBFF or CHEBDAV and whose orbitals are no spinors (:func:`_first_solve`): the module of the pseudo-atomic start
    of a CHEBFF first solve unless ``PARSEC_ATOMIC_START`` refuses it (``off``, or a spin-polarized run under
    ``auto``), the short Lanczos bound of every first solve and SUBSPACE pass, the generalized Rayleigh-Ritz step where
    ``PARSEC_CUPY_GENERALIZED_RITZ`` lets a basis take it (the cycles of the first solve and the later SUBSPACE
    passes); else none.

    One task, so that one thread compiles them: CuPy generates the source of each of these kernels on the interpreter
    lock, and three threads that did so beside the preparation of the run delayed it (A100, first runs of three
    molecules of a core-level series, three runs each: the steps on three threads 6.8, 7.5 and 12.2 s of program
    time, on one thread 6.3, 7.2 and 11.0 s, without them 8.5, 8.9 and 13.0 s).
    """

    method = str(getattr(getattr(problem, "eigensolver", None), "method", "chebff") or "chebff").strip().lower()
    spinors = bool(getattr(scf, "self_consistent_spin_orbit", False) or getattr(scf, "noncollinear", False))
    if method not in ("chebff", "chebdav") or spinors or not _gamma_alone(problem):
        return []
    steps = []
    # (CHEBDAV takes CHEBFF from the atomic start where it fills a first solve: PARSEC_DEFAULT_FIRST_SOLVE=auto)
    if method == "chebff" or bool(getattr(getattr(problem, "eigensolver", None), "atomic_first_solve", False)):
        from parsec_python.Eigensolvers.atomic_start import atomic_start_setting

        try:
            setting = atomic_start_setting()
        except ValueError:  # (refused at the preparation)
            setting = "off"
        if setting == "on" or (setting == "auto" and not bool(getattr(scf, "spin_polarized", False))):
            steps.append("atomic_start")
    steps.append("lanczos")
    from ..Eigensolvers.rayleigh_ritz import generalized_ritz_requested

    try:
        # whether any basis may take it (a work far above the threshold of the policy)
        generalized = generalized_ritz_requested(1 << 30, 1 << 12)
    except ValueError:  # (refused at the preparation)
        generalized = False
    if generalized:
        steps.append("generalized_ritz")
    return [Task(("first_solve", *steps), _first_solve(tuple(steps)))]


def _periodic_local_tasks(problem) -> list[Task]:
    """The tasks of :func:`_periodic_local` where the preparation forms the local ionic potential of the input on the
    device: a bulk orthorhombic cell (:func:`_device_cell`) of the default routines with atoms, under
    ``PARSEC_PERIODIC_SETUP_DEVICE=auto``; else none.  The short-ranged kernel always; where the device sums the series
    (``periodic_local_device.series_on_host``, for the atoms and the grid points that ``Grid_Spacing`` gives the cell)
    the module of the series (``PARSEC_PERIODIC_SERIES_KERNELS=auto``), or its three stages of CuPy kernels, one task
    each (they compile side by side; ``off``).  They are the first thing a periodic preparation compiles."""

    cell = getattr(problem, "periodic_cell", None)
    if cell is None or not _device_cell(cell) or not getattr(problem, "atoms", None):
        return []
    if bool(getattr(getattr(problem, "grid", None), "fortran_routines", False)):
        return []
    import numpy as np

    from ..V_ion.periodic_local_device import (
        MODULE_PART,
        WARM_PARTS,
        series_kernels_setting,
        series_on_host,
        setup_device_setting,
    )

    try:
        if setup_device_setting() != "auto":
            return []
        spacing = float(getattr(problem.grid, "spacing", 0.0) or 0.0)
        lengths = np.linalg.norm(np.asarray(cell.lattice_vectors, dtype=np.float64), axis=1)
        points = int(np.prod(np.ceil(lengths / spacing))) if spacing > 0.0 else 0
        on_host = series_on_host(len(problem.atoms), points)
        # (PARSEC_PERIODIC_SERIES_KERNELS=auto: the series of the device in one module)
        module = series_kernels_setting() == "auto"
    except (ValueError, TypeError, AttributeError):  # (refused or read at the preparation)
        return []
    parts = ("short_range",) if on_host else ((MODULE_PART, "short_range") if module else WARM_PARTS)
    return [Task(("periodic_local", part), _periodic_local(part)) for part in parts]


def _device_cell(cell) -> bool:
    """A bulk orthorhombic cell, the periodic grid whose functionals the device evaluates (``device_grid_supported``)."""

    import numpy as np

    if int(getattr(cell, "dimensions", 3)) != 3:
        return False
    vectors = np.asarray(getattr(cell, "lattice_vectors", np.eye(3)), dtype=np.float64)
    return bool(np.allclose(vectors, np.diag(np.diag(vectors))))


def planned_tasks(problem, *, kpoint_solver: bool = False) -> list[Task]:
    """The compilations ahead for ``problem`` (a ``SinglePointInput``), the largest and earliest needed first.

    A cell whose local ionic potential the device forms takes the kernels of that first (:func:`_periodic_local_tasks`).
    Every device run tests its arrays for finite values (:mod:`.device_checks`), and every cluster builds the
    kernels of its preparation (:data:`_CLUSTER_SETUP`).  Then the semilocal kernels of the functional where the
    device evaluates it: a hybrid's weighted components (and the functional of its start), a GGA or LDA of a
    cluster or cell, the stencils of a meta-GGA.  Then the steps of the first solve of a cluster or a Gamma cell
    (:func:`_first_solve_tasks`).  Last the generalized Rayleigh-Ritz of the k-point and spinor solver
    of one device where the input takes that solver (:func:`_generalized_ritz_tasks`; ``kpoint_solver``: the run keeps
    the k-point mesh of the input).  Only what the input says is
    read: a route the run then does not take leaves its kernels unused.
    """

    checks = Task(("device_checks",), _device_checks)
    scf = getattr(problem, "scf", None)
    if scf is None:
        return [checks]
    from ..V_xc.device_xc import device_xc_mode, device_xc_selected, periodic_device_xc_selected

    spin = bool(getattr(scf, "spin_polarized", False))
    cell = getattr(problem, "periodic_cell", None)
    periodic = cell is not None
    device_grid = not periodic or _device_cell(cell)
    xc_on_device = device_xc_mode() != "off"
    hybrid = bool(getattr(scf, "is_hybrid", False))
    libxc = bool(getattr(scf, "is_libxc", False))
    meta = bool(getattr(scf, "is_meta_gga", False))
    # (the local ionic potential of a cell is formed before anything else the preparation compiles)
    tasks: list[Task] = _periodic_local_tasks(problem) if periodic else []
    if hybrid and not libxc and xc_on_device and device_grid:
        from parsec_python.SCF.hybrid import hybrid_definition, hybrid_functional_of
        from parsec_python.V_xc.semilocal_components import ComponentSemilocal

        try:
            semilocal = hybrid_functional_of(scf).semilocal
            start_functional = hybrid_definition(scf).start_functional
        except (ValueError, KeyError):
            semilocal = start_functional = None
        if isinstance(semilocal, ComponentSemilocal):
            tasks.append(Task(("hybrid_xc", scf.xc_functional, spin, repr(scf.exact_exchange)), _hybrid_xc(scf, spin)))
        tasks.append(checks)
        if not periodic:
            tasks.extend(_CLUSTER_SETUP)
        if start_functional is not None and device_xc_selected(start_functional, spin_polarized=spin):
            tasks.append(Task(("device_xc", start_functional, spin), _device_xc(start_functional, spin)))
        if _isdf_requested():
            tasks.append(Task(("isdf",), _isdf))
        tasks.extend(_first_solve_tasks(problem, scf))
        tasks.extend(_generalized_ritz_tasks(problem, scf, kpoint_solver))
        return tasks
    tasks.append(checks)
    if not periodic:
        tasks.extend(_CLUSTER_SETUP)
    if meta and not periodic and xc_on_device:
        tasks.append(Task(("stencil_xc",), _stencil_xc))
    elif not hybrid and not libxc and not meta and device_grid:
        functional = str(scf.xc_functional)
        selected = periodic_device_xc_selected if periodic else device_xc_selected
        try:
            chosen = selected(functional, spin_polarized=spin)
        except (TypeError, ValueError):
            chosen = False
        if chosen:
            tasks.append(Task(("device_xc", functional, spin), _device_xc(functional, spin)))
    tasks.extend(_first_solve_tasks(problem, scf))
    tasks.extend(_generalized_ritz_tasks(problem, scf, kpoint_solver))
    return tasks


# ---------------------------------------------------------------------------
# The threads
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
_SUBMITTED: set = set()
_THREADS: list[threading.Thread] = []
_FAILURES: list[tuple[tuple, str]] = []
_DONE: list[tuple] = []
_STOP = threading.Event()
_ATEXIT = False


def _world_size() -> int:
    for name in _WORLD_SIZE_VARIABLES:
        try:
            value = int(os.environ.get(name, "") or 0)
        except ValueError:
            continue
        if value > 0:
            return value
    return 1


def _thread_count() -> int:
    """A quarter of the CPUs the process may use, from one to :data:`MAX_THREADS`.

    The OpenMP threads of the native kernels leave four of them free by default (``resources.RESERVED_THREADS``).
    """

    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, min(MAX_THREADS, cpus // 4))


def _device_of_process(cp, requested: int | None) -> int | None:
    """The device the threads compile on, or ``None`` where this process has none it surely uses."""

    from .cupy import cupy_device_count

    count = cupy_device_count()
    if requested is not None:
        return int(requested) if 0 <= int(requested) < count else None
    setting = os.environ.get("PARSEC_CUPY_DEVICES", "auto").strip().lower()
    if setting in {"", "auto"}:
        # the ranks of an MPI run that see several devices choose theirs later
        return 0 if count == 1 or _world_size() == 1 else None
    if setting in {"current", "off"}:
        return None
    try:
        first = int(setting.split(",")[0].strip())
    except ValueError:
        return None
    return first if 0 <= first < count else None


def _worker(queue: SimpleQueue, requested: int | None) -> None:
    try:
        from .cupy import require_cupy

        cp, _ = require_cupy()
        device_id = _device_of_process(cp, requested)
    except Exception:  # noqa: BLE001 - no usable CuPy or device: the calculation reports it itself
        return
    if device_id is None:
        return
    try:
        # The device of the thread for good (``use``): leaving a ``with`` block would set the thread back to
        # device 0, whose primary context CUDA then creates (some 400 MiB on a device the process may not use).
        cp.cuda.Device(device_id).use()
        while not _STOP.is_set():
            try:
                task = queue.get_nowait()
            except Empty:
                break
            try:
                task.run(cp, device_id)
            except Exception as error:  # noqa: BLE001 - the calculation compiles it itself
                with _LOCK:
                    _FAILURES.append((task.key, f"{type(error).__name__}: {error}"))
            else:
                with _LOCK:
                    _DONE.append(task.key)
    except Exception as error:  # noqa: BLE001
        with _LOCK:
            _FAILURES.append((("device",), f"{type(error).__name__}: {error}"))


def start(problem, *, device_id: int | None = None, threads: int | None = None, kpoint_solver: bool = False) -> bool:
    """Compile the kernels ``problem`` will need on background threads; ``True`` where threads were started.

    Nothing under ``PARSEC_CUPY_COMPILE_AHEAD=off`` (an unknown value raises ``ValueError``), and nothing for a
    kernel already handed over by an earlier call of this process.  ``device_id`` is the device to compile on
    (default: the first of ``PARSEC_CUPY_DEVICES``); ``kpoint_solver``: see :func:`planned_tasks`.  The call returns
    at once; the threads end when their tasks are done (:func:`wait`).
    """

    global _ATEXIT
    if compile_ahead_setting() == "off":
        return False
    tasks = planned_tasks(problem, kpoint_solver=kpoint_solver)
    with _LOCK:
        fresh = [task for task in tasks if task.key not in _SUBMITTED]
        _SUBMITTED.update(task.key for task in fresh)
        if not fresh:
            return False
        if not _ATEXIT:
            atexit.register(_drain)
            _ATEXIT = True
    queue: SimpleQueue = SimpleQueue()
    for task in fresh:
        queue.put(task)
    count = max(1, min(int(_thread_count() if threads is None else threads), len(fresh)))
    started = []
    for index in range(count):
        thread = threading.Thread(
            target=_worker, args=(queue, device_id), name=f"parsec-compile-ahead-{index}", daemon=True
        )
        thread.start()
        started.append(thread)
    with _LOCK:
        _THREADS.extend(started)
    return True


def wait(timeout: float | None = None) -> bool:
    """Wait for the threads of :func:`start`; ``True`` where none runs any more."""

    import time

    end = None if timeout is None else time.monotonic() + timeout
    with _LOCK:
        threads = list(_THREADS)
    for thread in threads:
        left = None if end is None else max(0.0, end - time.monotonic())
        thread.join(left)
    with _LOCK:
        _THREADS[:] = [thread for thread in _THREADS if thread.is_alive()]
        return not _THREADS


def _drain() -> None:
    # At exit: start no further task and let a compilation that runs end before CuPy is torn down.
    _STOP.set()
    wait(120.0)


def report() -> dict:
    """What was compiled ahead in this process: the keys done and the failures (with their reason)."""

    with _LOCK:
        return {"done": list(_DONE), "failures": list(_FAILURES), "running": sum(t.is_alive() for t in _THREADS)}


__all__ = ["SETTING", "Task", "compile_ahead_setting", "planned_tasks", "report", "start", "wait"]
