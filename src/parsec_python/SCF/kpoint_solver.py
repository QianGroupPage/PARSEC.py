"""Per-k-point eigenproblems of a periodic SCF, and the hook that parallelizes them.

Every SCF step of a k-point-sampled calculation diagonalizes one Bloch
Hamiltonian per k-point (per spin channel for collinear spin) and then needs
only the pooled eigenvalues (one Fermi level) and the summed density.  A
*job* describes the physics of one driver:

``make_hamiltonian(task, potentials)``
    the Bloch Hamiltonian of task ``task`` for the potentials dict;
``accumulate(task, vectors, occupations)``
    the task's contribution to the density, as a ``{name: array}`` dict;
``extras(task, vectors)`` (optional)
    a small per-task quantity computed from the final vectors.

:class:`SerialKPointSolver` is the readable definition: it solves the tasks one
after another in the calling process and keeps each task's Ritz state and
eigenvectors for the next step.  The performance counterpart, which spreads the
tasks over worker threads and GPUs, lives in
:mod:`parsec_python.acceleration.SCF.kpoint_parallel` and installs itself here
(:func:`set_parallel_backend`) when the acceleration package is imported.  The
drivers call only :func:`make_kpoint_solver` and :func:`map_tasks`, so they do
not depend on the acceleration package.  The two paths are checked against each
other in ``acceleration/tests/test_kpoint_parallel.py``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from ..Eigensolvers import EigvalSettings, solve_eigval

#: The MPI k-point pool whose ranks are making the Hamiltonian of one of its tasks together (:func:`pool_building`).
_BUILDING_POOL: ContextVar = ContextVar("parsec_kpoint_pool_building", default=None)


@contextmanager
def pool_building(pool: Any):
    """Name ``pool`` as the pool whose ranks make the Hamiltonian of a task together, every rank of it the same task
    at the same point (the solve of :class:`parsec_python.acceleration.SCF.kpoint_pools.MPIPoolKPointSolver`), for the
    drivers that build the Bloch projectors of a k-point there with the atoms dealt over its ranks
    (:func:`building_pool`)."""

    token = _BUILDING_POOL.set(pool)
    try:
        yield pool
    finally:
        _BUILDING_POOL.reset(token)


def building_pool() -> Any:
    """The pool of :func:`pool_building` that is making a Hamiltonian now, or ``None`` (one process, a solver of rows, a
    call that the ranks of a pool do not make together).  Its ``pool_any(flag)`` and ``projector_builder`` /
    ``spin_orbit_projector_builder`` are collective over the pool."""

    return _BUILDING_POOL.get()


@dataclass
class KPointJob:
    """The physics of one SCF driver."""

    n_tasks: int
    number_of_states: int
    # (filter degree) -> settings; with Dynamic_Diag_Tol also called as
    # (filter degree, tolerance).
    eigval_settings: Callable[..., EigvalSettings]
    make_hamiltonian: Callable[[int, dict], Any]
    accumulate: Callable[[int, np.ndarray, np.ndarray], dict[str, np.ndarray]]
    extras: Callable[[int, np.ndarray], Any] | None = None
    # The number of states of every task where they differ (the sectors of the k-points,
    # parsec_python.acceleration.SCF.kpoint_sectors); None: number_of_states for every task.
    states_per_task: tuple[int, ...] | None = None
    # The grid rows of every task where they differ (the sectors again); None: the whole grid for every task.
    rows_per_task: tuple[int, ...] | None = None
    # The points of the whole grid where the tasks have fewer rows (the fields of the SCF step live on it).
    grid_points: int | None = None
    # Whether ``extras`` is a sum over the states that takes any subset of them: ``extras(task, vectors, xp=...,
    # columns=...)`` with ``columns`` the indices of the columns of ``vectors`` among the states of the task (the
    # nonlocal forces of the scalar k-point SCF), so that the ranks of the MPI k-point pools each sum their columns.
    extras_by_columns: bool = False
    # What a solver that splits the k-points into the sectors of their little groups needs: a dict with the grid,
    # the atoms of the cell, the Cartesian k-points and whether the density is the only part of ``accumulate``
    # (set by the scalar k-point SCF); None: no such splitting.
    geometry: Any = None
    # The bytes that the SCF step holds on a device beside the subspaces of the tasks, by device (the sum of the
    # multicollinear frame of a non-collinear loop on the device of its XC), for the memory rules of the device
    # solvers; None: nothing counted.
    resident_device_bytes: dict | None = None
    # Whether the tasks are two-component spinors of the whole grid (twice the grid points of ``problem_size`` as
    # rows: the spin-orbit and non-collinear drivers), for the solvers of an MPI run.
    spinor: bool = False
    # Whether ``accumulate`` takes ``columns=`` (the indices of the columns of ``vectors`` among the states of the
    # task), so that the ranks of the MPI k-point pools can each sum their columns of a part that is not a function
    # of the occupations of those columns alone (the Kramers partners of the spinor sectors).
    accumulate_by_columns: bool = False


def task_states(job: "KPointJob", task: int) -> int:
    """The number of states of ``task``: ``states_per_task[task]`` where given, else ``number_of_states``."""
    if job.states_per_task is not None:
        return int(job.states_per_task[task])
    return int(job.number_of_states)


def resized_job(job: "KPointJob", counts: dict) -> "KPointJob":
    """``job`` with the numbers of states of the tasks in ``counts`` (task -> states) replaced."""
    from dataclasses import replace

    states = [task_states(job, task) for task in range(job.n_tasks)]
    for task, count in counts.items():
        states[int(task)] = int(count)
    return replace(job, states_per_task=tuple(states), number_of_states=max(states))


def task_rows(job: "KPointJob", task: int, default: int) -> int:
    """The grid rows of ``task``: ``rows_per_task[task]`` where given, else ``default`` (the whole grid)."""
    if job.rows_per_task is not None:
        return int(job.rows_per_task[task])
    return int(default)


class SerialKPointSolver:
    """Solves the tasks of a :class:`KPointJob` in order, in the calling process."""

    backend = "cpu"
    n_workers = 1

    def __init__(self, job: KPointJob, **_ignored) -> None:
        self.job = job
        self.states: dict[int, Any] = {}
        self._vectors: dict[int, np.ndarray] = {}
        self._residuals: dict[int, float] = {}
        self._values: dict[int, np.ndarray] = {}

    def solve(
        self, potentials: dict, filter_degree: int, tolerance: float | None = None, tasks=None
    ) -> list[np.ndarray]:
        """One eigenvalue array per task (task order), vectors kept in the solver.

        ``tolerance`` replaces ``Diag_Tolerance`` for this call
        (``Dynamic_Diag_Tol``); the job's ``eigval_settings`` then takes it as
        a second argument.  ``tasks`` solves those only, the others keep the
        eigenvalues of their last solve.
        """
        settings = job_eigval_settings(self.job, filter_degree, tolerance)
        wanted = range(self.job.n_tasks) if tasks is None else sorted(int(task) for task in tasks)
        for task in wanted:
            operator = self.job.make_hamiltonian(task, potentials).as_linear_operator()
            solution = solve_eigval(
                operator,
                task_states(self.job, task),
                settings=settings,
                state=self.states.get(task),
            )
            self.states[task] = solution.state
            self._vectors[task] = np.asarray(solution.vectors)
            self._residuals[task] = residual_max(solution.residual_norms)
            self._values[task] = np.asarray(solution.eigenvalues, dtype=float)
        return [self._values[task] for task in range(self.job.n_tasks)]

    def resize_tasks(self, counts: dict) -> bool:
        """New numbers of states for the tasks of ``counts`` (task -> states); their Ritz states are dropped, those
        of the other tasks kept.  ``True``: the next :meth:`solve` of those tasks takes them."""
        self.job = resized_job(self.job, counts)
        for task in counts:
            self.states.pop(int(task), None)
        return True

    def residuals(self) -> list[float]:
        """Largest eigenpair residual of each task's last solve (NaN where none was measured)."""
        return [self._residuals.get(task, float("nan")) for task in range(self.job.n_tasks)]

    def accumulate(self, occupations: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Sum of every task's density contribution for the given occupations."""
        total: dict[str, np.ndarray] = {}
        for task in range(self.job.n_tasks):
            parts = self.job.accumulate(task, self._vectors[task], occupations[task])
            for name, value in parts.items():
                if name in total:
                    total[name] = total[name] + value
                else:
                    total[name] = np.array(value, copy=True)
        return total

    def extras(self) -> list[Any]:
        return [self.job.extras(task, self._vectors[task]) for task in range(self.job.n_tasks)]

    def export_states(self) -> dict[int, Any]:
        """The Ritz state of every task, on the host: what the SCF loop of the next structure of a relaxation or
        dynamics run filters instead of solving from random vectors."""
        return dict(self.states)

    def import_states(self, states: dict[int, Any]) -> None:
        """Start the tasks from the Ritz states ``states`` (by task) of an earlier loop."""
        self.states.update(states)

    def vectors(self, task: int, columns: int | None = None) -> np.ndarray:
        """The final eigenvectors of one task (its first ``columns`` ones where given)."""
        vectors = self._vectors[task]
        return vectors if columns is None else vectors[:, : int(columns)]

    def close(self) -> None:
        pass

    def __enter__(self) -> "SerialKPointSolver":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def job_eigval_settings(
    job: KPointJob, filter_degree: int, tolerance: float | None = None
) -> EigvalSettings:
    """The eigensolver settings of one SCF step: ``Diag_Tolerance`` unless the
    step gives its own ``tolerance`` (``Dynamic_Diag_Tol``)."""
    if tolerance is None:
        return job.eigval_settings(filter_degree)
    return job.eigval_settings(filter_degree, tolerance)


DEVICE_FIRST_SOLVERS = ("chebff", "chebdav")
"""First solvers the device-resident eigensolver
(:func:`parsec_python.acceleration.Eigensolvers.chebff_spinor.solve_spinor_eigval`)
implements: CHEBFF, and CHEBDAV as CHEBFF cycles to CHEBDAV's residual test,
each followed by SUBSPACE steps."""


def device_solver_supports(settings: EigvalSettings) -> bool:
    """Whether the device-resident eigensolver carries ``settings``.

    ARPACK and DIAGLA (``Eigensolver: arpack`` / ``diagla``) are host
    eigensolvers: a device worker runs them with the host route (the device
    Hamiltonian as a linear operator), as before the device solver existed.
    The options of the PARSEC 1.5 round that the device solver does not
    carry (PARSEC 1.5's residual-driven CHEBFF, another reorthogonalization
    threshold) take the host route too.  A ``Vector_Rng_Seed`` reaches the
    device solver through ``random_seed``, the seed of its start basis.
    """
    chebff = getattr(settings, "chebff", None)
    subspace = getattr(settings, "subspace", None)
    if (
        getattr(chebff, "residual_tolerance", None) is not None
        or getattr(chebff, "reorthogonalization_threshold", 0.1) != 0.1
        or getattr(subspace, "reorthogonalization_threshold", 0.1) != 0.1
    ):
        return False
    return getattr(settings, "initial_method", "chebff") in DEVICE_FIRST_SOLVERS


def kept_vectors(solver, task: int, what: str) -> np.ndarray:
    """The final eigenvectors of ``task`` as a host array, for a driver that keeps them.

    The row-distributed MPI solver does not gather the orbitals (its
    ``vectors`` is an empty block): a driver that needs them (forces, the
    Ylm-projected DOS, Output_GW, spinor parsec.dat) stops here instead of
    computing with an empty set.
    """
    vectors = solver.vectors(task)
    host = getattr(vectors, "get", None)
    vectors = np.asarray(host() if host is not None else vectors)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise NotImplementedError(
            f"{what} needs the orbitals of the k-point eigenproblems, which the "
            "MPI-distributed k-point solver does not gather (run without --mpi)"
        )
    return vectors


def whole_orbitals(vectors, grid_size: int, what: str) -> np.ndarray:
    """``vectors`` as host orbitals of the whole grid (``grid_size`` rows, or twice that
    for spinors), for a density part that is not a sum over grid rows (the LDA+U
    occupation matrices of :mod:`parsec_python.SCF.kpoint_hubbard`)."""
    rows = int(vectors.shape[0])
    if rows not in (grid_size, 2 * grid_size):
        raise NotImplementedError(
            f"{what} needs the orbitals on every grid point; the MPI-distributed "
            "k-point solver holds a block of grid rows on each rank (run without --mpi)"
        )
    host = getattr(vectors, "get", None)
    return np.asarray(host() if host is not None else vectors)


def residual_max(norms) -> float:
    """Largest residual norm, NaN if the solver reported none."""
    if norms is None:
        return float("nan")
    norms = np.asarray(norms, dtype=float)
    return float(np.max(norms)) if norms.size else float("nan")


def split_pooled(pooled: np.ndarray, per_task: list[np.ndarray]) -> list[np.ndarray]:
    """Cut a task-major pooled array back into one block per task."""
    blocks = []
    offset = 0
    for reference in per_task:
        blocks.append(pooled[offset : offset + reference.size])
        offset += reference.size
    return blocks


_parallel_solver: Callable[..., Any] | None = None
_parallel_mapper: Callable[..., Iterator[tuple[int, Any]]] | None = None
_uses_device: Callable[[], bool] | None = None
_describe: Callable[[], list[str]] | None = None


def set_parallel_backend(
    solver: Callable[..., Any] | None,
    mapper: Callable[..., Any] | None,
    uses_device: Callable[[], bool] | None = None,
    describe: Callable[[], list[str]] | None = None,
) -> None:
    """Install (or, with ``None``, remove) the parallel solver factory and task mapper.

    ``uses_device`` tells whether the installed solver would run on a device for the current run;
    ``describe`` returns the lines of ``parsec.out`` that say what it runs on.
    """
    global _parallel_solver, _parallel_mapper, _uses_device, _describe
    _parallel_solver, _parallel_mapper, _uses_device, _describe = solver, mapper, uses_device, describe


def parallel_backend_report() -> list[str]:
    """What the k-point eigenproblems run on, for the log; the serial solver on the host if none is installed."""
    if _describe is None:
        return [
            " Execution resources (k-point eigensolver):",
            " -------------------------------------------",
            " Device            = CPU (serial solver, no parallel backend installed)",
        ]
    return list(_describe())


def parallel_backend_installed() -> bool:
    """Whether a parallel backend (the accelerated k-point solvers and task mapper) is installed."""
    return _parallel_mapper is not None


def parallel_backend_uses_device() -> bool:
    """Whether the installed parallel backend would solve the k-points on a device."""
    return _uses_device is not None and bool(_uses_device())


def make_kpoint_solver(job: KPointJob, *, problem_size: int | None = None, **options):
    """The installed parallel solver for ``job``, else the serial one.

    A solver that names the cell group of its k-point sectors (``kpoint_symmetry_detection``, the accelerated
    solvers) has that line written at once where a run prints them (:func:`start_kpoint_setup_notes`)."""
    if _parallel_solver is None:
        return SerialKPointSolver(job)
    solver = _parallel_solver(job, problem_size=problem_size, **options)
    _announce_setup(solver)
    return solver


_SETUP_NOTES: list = []
"""``[write, written texts]`` of the runs that print the notes of their k-point solvers as they are made, innermost
last (:func:`start_kpoint_setup_notes`)."""


def start_kpoint_setup_notes(write: Callable[[str], None]) -> object:
    """From now on, until :func:`stop_kpoint_setup_notes` with the returned token: every k-point solver made by
    :func:`make_kpoint_solver` that names its symmetry detection writes the line ``kpoint_symmetry_detection = ...``
    through ``write`` (``parsec.out`` and the standard output of the command line) when it is made, before its first
    solve, as the ``symmetry_detection`` line of a Gamma run is written at the set-up; each text once per run (the
    loops of a relaxation or of a Fock loop on the same structure make the same line again).  The final K-point solver
    detail block repeats it."""

    token = [write, set()]
    _SETUP_NOTES.append(token)
    return token


def stop_kpoint_setup_notes(token: object) -> None:
    """End what :func:`start_kpoint_setup_notes` started (a token no longer active is ignored)."""

    for index in range(len(_SETUP_NOTES) - 1, -1, -1):
        if _SETUP_NOTES[index] is token:
            del _SETUP_NOTES[index]
            return


def _announce_setup(solver) -> None:
    """Write the ``kpoint_symmetry_detection`` line of ``solver`` where a run prints them (:data:`_SETUP_NOTES`)."""

    if not _SETUP_NOTES:
        return
    text = getattr(solver, "kpoint_symmetry_detection", None)
    if not isinstance(text, str) or not text:
        return
    write, written = _SETUP_NOTES[-1]
    if text in written:
        return
    written.add(text)
    write(f" kpoint_symmetry_detection = {text}")


def map_tasks(
    solve_task: Callable[[int, Any], Any],
    n_tasks: int,
    *,
    problem_size: int | None = None,
    **options,
) -> Iterator[tuple[int, Any]]:
    """Yield ``(task, solve_task(task, converter))`` for every task, in completion order.

    ``converter`` is the device operator converter of the worker that runs the
    task, ``None`` on the CPU.  Serially the tasks run in order in this process.
    """
    if _parallel_mapper is None:
        for task in range(n_tasks):
            yield task, solve_task(task, None)
        return
    yield from _parallel_mapper(solve_task, n_tasks, problem_size=problem_size, **options)


__all__ = [
    "task_states",
    "DEVICE_FIRST_SOLVERS",
    "KPointJob",
    "SerialKPointSolver",
    "building_pool",
    "device_solver_supports",
    "job_eigval_settings",
    "kept_vectors",
    "make_kpoint_solver",
    "map_tasks",
    "parallel_backend_report",
    "parallel_backend_uses_device",
    "pool_building",
    "residual_max",
    "set_parallel_backend",
    "split_pooled",
    "start_kpoint_setup_notes",
    "stop_kpoint_setup_notes",
    "whole_orbitals",
]
