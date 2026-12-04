"""The stability test of the state of a non-collinear loop on the k-point wedge of its magnetic group
(``PARSEC_MAGNETIC_WEDGE_STABILITY``, opt-in).

A non-collinear loop on the wedge of the magnetic group ``G`` of its initial moments (``PARSEC_MAGNETIC_KPOINT_WEDGE``,
:mod:`parsec_python.Grid.magnetic_group`) averages its density and magnetization over ``G`` at every step, so it
converges to a self-consistent state of that symmetry, a stationary point of the free energy that need not be a
minimum: a moment held along a hard axis by the group, or moments of equivalent atoms held equal, lie above a state
that breaks ``G``.  The test is that of the k-point sectors of the loop
(:mod:`.noncollinear_stability`, :func:`.noncollinear_stability.sector_state_stability`): the largest eigenvalue of
the Jacobian ``J`` of one SCF step of the whole mesh on the perturbations ``w`` of the input ``(V, B)`` that break ``G``
(``S w = 0``, ``S`` the average over ``G``, :class:`WedgeSymmetry`), probed by Arnoldi steps; an eigenvalue above 1
means that the free energy goes down along a direction that breaks ``G``.

**The step of the whole mesh from the wedge** (:func:`coset_tasks`).  An element ``g`` (``r -> U r + c``, ``s_g = 1``
alone, ``-1`` with time reversal) maps the spinors of ``k`` at the potential ``g^-1 (V, B)`` onto those of
``s_g U k`` at ``(V, B)``, where ``(g^-1 V)(r) = V(g r)`` and ``(g^-1 B)(r) = s_g U'^T B(g r)`` (``U' = det(U) U``),
and their density and magnetization onto ``(g n)(r) = n(g^-1 r)`` and ``(g m)(r) = s_g U' m(g^-1 r)``.  The density
of the whole mesh at any ``(V, B)`` is therefore the sum over the wedge points ``k`` and one element ``g`` of each coset
of the little group of ``k`` (one per point ``s_g U k`` of its star) of ``g n_k[g^-1 (V, B)]``, each with the weight of
``k`` shared by its star, without an average over ``G``: as many eigenproblems as the whole mesh has points, each
started from the converged states of its wedge point (exact for every task at the symmetric centre, so that one
SUBSPACE step per probe is the accuracy of the step).  The pure translations of a supercell keep every k-point, so the
elements of each coset of them (:attr:`parsec_python.Grid.magnetic_group.MagneticSpaceGroup.coset_indices`) are
enough.  The cost of a test is about the probes (12 to 30) times one step of the whole mesh.

**What the run does with the verdict.**  The state of the wedge is kept, and a NOTE says what the test found: stable,
or the largest eigenvalue and that a state below it that breaks the magnetic group may exist, which a run without the
wedge (``PARSEC_MAGNETIC_KPOINT_WEDGE=off``) from a start that breaks the group (canted initial moments) can look for.

Values: ``off`` (the default: no test, as before) and ``on``.  The test runs after a converged loop of one process on
the wedge (the forces of a single point and the structures of a relaxation included); without spin-orbit coupling the
rotations of the moments (eigenvalue 1, no change of the energy) are left out, as in the test of the sectors.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace

import numpy as np

SWITCH = "PARSEC_MAGNETIC_WEDGE_STABILITY"
#: The value of :data:`SWITCH` where none is named.
DEFAULT = "off"
_SETTINGS = ("off", "on")


def magnetic_wedge_stability_setting() -> str:
    """``PARSEC_MAGNETIC_WEDGE_STABILITY``: ``off`` (default) or ``on`` (module text); any other value is an error."""

    value = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if value not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be off or on, got {value!r}")
    return value


def _rows(grid_symmetry, operation: int, points: int) -> np.ndarray:
    """``rows[i]``: the grid point of ``g r_i`` for the operation ``operation`` of ``grid_symmetry``."""

    from parsec_python.Grid.point_group import gathered_images

    return np.asarray(gathered_images(np.arange(points, dtype=np.int64), grid_symmetry, operation), dtype=np.int64)


class WedgeSymmetry:
    """The magnetic group ``G`` of a wedge acting on ``(V, B)`` (one array: ``V`` then the three components of ``B``),
    in the form :func:`.noncollinear_stability.sector_state_stability` takes: :meth:`symmetric` the average over ``G``
    (``V`` as a scalar, ``B`` as the magnetization, :func:`parsec_python.Grid.magnetic_group.symmetrize_magnetic`),
    :meth:`breaking` the rest."""

    def __init__(self, grid_symmetry, group) -> None:
        self.grid_symmetry = grid_symmetry
        self.group = group

    @property
    def order(self) -> int:
        return int(self.group.element_count)

    def symmetric(self, combined: np.ndarray) -> np.ndarray:
        from parsec_python.Grid.magnetic_group import symmetrize_magnetic

        combined = np.asarray(combined, dtype=np.float64)
        points = combined.size // 4
        potential, field, _ = symmetrize_magnetic(
            combined[:points], combined[points:].reshape(3, points), self.grid_symmetry, self.group, 1.0
        )
        return np.concatenate([np.asarray(potential, dtype=np.float64), np.asarray(field, dtype=np.float64).reshape(-1)])

    def breaking(self, combined: np.ndarray) -> np.ndarray:
        combined = np.asarray(combined, dtype=np.float64)
        return combined - self.symmetric(combined)


def coset_tasks(group, k_points, weights, *, tolerance: float = 1.0e-8) -> list[tuple[int, int, int, float]]:
    """The tasks of one step of the whole mesh from the wedge ``k_points`` (Cartesian, ``(n, 3)``) of ``group``, with
    their ``weights``: ``(k index, operation, sign, weight)`` for every point ``s U k`` of the star of each wedge point,
    the operation one of :attr:`~parsec_python.Grid.magnetic_group.MagneticSpaceGroup.coset_indices` (sign ``s_g``; with
    :attr:`~parsec_python.Grid.magnetic_group.MagneticSpaceGroup.time_reversal` each operation alone and with time
    reversal), the weight of the wedge point shared equally by its star."""

    rotations = np.asarray(group.cartesian_rotations, dtype=np.float64).reshape(-1, 3, 3)
    elements = []
    for operation in group.coset_indices:
        if group.time_reversal:
            elements += [(operation, 1), (operation, -1)]
        else:
            elements.append((operation, int(group.signs[operation])))
    points = np.asarray(k_points, dtype=np.float64).reshape(-1, 3)
    scale = max(1.0, float(np.max(np.abs(points), initial=0.0)))
    tasks: list[tuple[int, int, int, float]] = []
    for index, point in enumerate(points):
        seen: list[np.ndarray] = []
        chosen = []
        for operation, sign in elements:
            image = float(sign) * (rotations[operation] @ point)
            if any(float(np.max(np.abs(image - other))) <= tolerance * scale for other in seen):
                continue
            seen.append(image)
            chosen.append((operation, sign))
        share = float(weights[index]) / float(len(chosen))
        tasks += [(index, operation, sign, share) for operation, sign in chosen]
    return tasks


def probe_job(job, tasks, hamiltonian_for_k, grid_symmetry, group, volume_element: float):
    """The :class:`parsec_python.SCF.kpoint_solver.KPointJob` of :func:`coset_tasks`: task ``t`` of ``(k, g, s, w)``
    solves the wedge point ``k`` at ``g^-1 (V, B)`` (the potentials of the solve carry them under ``"turned"``, made
    by :func:`turned_potentials`), and its density and magnetization, weighted by ``w``, are turned by ``g`` onto
    those of its star point (on the host)."""

    from parsec_python.SCF.noncollinear import spinor_density_and_magnetization

    turns = np.asarray(group.axial_matrices, dtype=np.float64)
    cache: dict[int, np.ndarray] = {}

    def rows(operation: int, size: int) -> np.ndarray:
        if operation not in cache:
            cache[operation] = _rows(grid_symmetry, operation, size)
        return cache[operation]

    def make_hamiltonian(task, potentials):
        k_index, operation, sign, _ = tasks[task]
        potential, field = potentials["turned"][(operation, sign)]
        return hamiltonian_for_k(k_index, potential, field)

    def accumulate(task, vectors, occupations, xp=np):
        k_index, operation, sign, weight = tasks[task]
        density, magnetization = spinor_density_and_magnetization(vectors, occupations, volume_element, weight, xp)
        density = np.asarray(density.get() if hasattr(density, "get") else density, dtype=np.float64)
        magnetization = np.asarray(
            magnetization.get() if hasattr(magnetization, "get") else magnetization, dtype=np.float64
        ).reshape(3, -1)
        moved = rows(operation, density.size)
        out_density = np.empty_like(density)
        out_density[moved] = density
        out_magnetization = np.empty_like(magnetization)
        out_magnetization[:, moved] = float(sign) * (turns[operation] @ magnetization)
        return {"density": out_density, "magnetization": out_magnetization}

    return replace(
        job,
        n_tasks=len(tasks),
        make_hamiltonian=make_hamiltonian,
        accumulate=accumulate,
        extras=None,
        geometry=None,
        states_per_task=None,
        rows_per_task=None,
        grid_points=None,
        extras_by_columns=False,
        accumulate_by_columns=False,
    )


def turned_potentials(potential, field, tasks, grid_symmetry, group) -> dict:
    """``{(operation, sign): (g^-1 V, g^-1 B)}`` for the elements of ``tasks``: ``V(g r)`` and ``s U'^T B(g r)``."""

    from parsec_python.Grid.point_group import gathered_images

    potential = np.asarray(potential, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64).reshape(3, -1)
    turns = np.asarray(group.axial_matrices, dtype=np.float64)
    found: dict = {}
    for _, operation, sign, _ in tasks:
        key = (operation, sign)
        if key in found:
            continue
        found[key] = (
            np.ascontiguousarray(gathered_images(potential, grid_symmetry, operation)),
            np.ascontiguousarray(float(sign) * (turns[operation].T @ gathered_images(field, grid_symmetry, operation))),
        )
    return found


def wedge_state_stability(
    job,
    states: dict,
    group,
    grid_symmetry,
    k_points,
    weights,
    hamiltonian_for_k,
    step_fields,
    base: np.ndarray,
    density: np.ndarray,
    *,
    electron_count: float,
    temperature_kelvin: float,
    volume_element: float,
    problem_size: int,
    filter_degree: int,
    tolerance=None,
    rotations: bool = False,
):
    """The stability test of a converged state of the wedge (module text): ``(timings, report)``.

    ``job`` is the job of the loop (its eigensolver settings and spinor layout), ``states`` the Ritz state of every
    wedge point on the whole grid (by k index), ``hamiltonian_for_k(k, V, B)`` the Hamiltonian of a wedge point,
    ``step_fields(n, m)`` the ``(V_out, B_out)`` of a density and magnetization (Hartree and exchange-correlation, no
    average), ``base`` the input ``(V, B)`` of the last step (one array), ``density`` the density of the state (the
    weight of the first direction); the levels of the tasks are occupied with ``electron_count`` at
    ``temperature_kelvin``, each with the weight of its task.  ``rotations``:
    a loop without spin-orbit coupling, whose rotations of the moments are left out."""

    from parsec_python.SCF.kpoint_solver import make_kpoint_solver, split_pooled, start_kpoint_setup_notes
    from parsec_python.SCF.kpoint_solver import stop_kpoint_setup_notes
    from parsec_python.SCF.kpoint_weights import KPointWeights

    from .noncollinear_stability import PASSES, sector_state_stability

    started = time.perf_counter()
    tasks = coset_tasks(group, k_points, weights)
    task_weights = np.asarray([task[3] for task in tasks], dtype=np.float64)
    weighting = KPointWeights(weights=task_weights, uniform=False, weight=float(task_weights[0]))
    job = probe_job(job, tasks, hamiltonian_for_k, grid_symmetry, group, volume_element)
    token = start_kpoint_setup_notes(lambda _text: None)
    try:
        solver = make_kpoint_solver(job, problem_size=problem_size)
    finally:
        stop_kpoint_setup_notes(token)
    points = np.size(density)
    probes: list[float] = []
    symmetry = WedgeSymmetry(grid_symmetry, group)
    missing = [task for task, item in enumerate(tasks) if item[0] not in states]

    with solver:
        def restart():
            solver.import_states({task: replace(states[item[0]]) for task, item in enumerate(tasks)
                                  if item[0] in states})

        def output(potential, field, passes=PASSES):
            probed = time.perf_counter()
            restart()
            turned = turned_potentials(potential, field, tasks, grid_symmetry, group)
            for _ in range(passes):
                levels = solver.solve({"V": potential, "field": field, "turned": turned}, filter_degree, tolerance)
            level_weights = np.concatenate(
                [np.full(np.asarray(block).size, task_weights[task]) for task, block in enumerate(levels)]
            )
            filled, _ = weighting.occupy(
                np.concatenate(levels), electron_count, temperature_kelvin, 1.0, level_weights
            )
            parts = solver.accumulate(split_pooled(filled, levels))
            found_potential, found_field = step_fields(parts["density"], parts["magnetization"])
            probes.append(time.perf_counter() - probed)
            return (
                np.concatenate([np.asarray(found_potential, dtype=np.float64),
                                np.asarray(found_field, dtype=np.float64).reshape(-1)]),
                np.concatenate([np.asarray(parts["density"], dtype=np.float64).reshape(-1),
                                np.asarray(parts["magnetization"], dtype=np.float64).reshape(-1)]),
            )

        if missing:
            # (a wedge point without a Ritz state on the whole grid: the tasks solved at the centre first, then kept)
            output(base[:points], base[points:].reshape(3, points), 4)
            states = {**states, **{tasks[task][0]: state for task, state in solver.export_states().items()
                                   if tasks[task][0] not in states}}
            probes.clear()
        set_up = time.perf_counter() - started
        report = sector_state_stability(output, base, symmetry, density, rotations=rotations)
    report.seconds = time.perf_counter() - started
    values = {
        "magnetic_wedge_stability_largest": float(report.largest),
        "magnetic_wedge_stability_probes": float(report.probes),
        "magnetic_wedge_stability_seconds": float(report.seconds),
        "magnetic_wedge_stability_tasks": float(len(tasks)),
        "magnetic_wedge_stability_setup_seconds": float(set_up),
        "magnetic_wedge_stability_probe_seconds": float(sum(probes)),
    }
    return values, report


def report_lines(report, tasks: int) -> tuple[str, ...]:
    """The lines of the NOTE of a test."""

    lines = [
        f"largest eigenvalue {report.largest:.4f} of the SCF response of the whole mesh to perturbations that break "
        f"the {report.order} elements of the magnetic group (unstable from {report.bound:g}; {report.probes} probes of "
        f"{report.passes} eigensolver step on {tasks} k-points, Ritz values "
        + " ".join(f"{value:.3f}" for value in report.ritz[:4])
        + (f"; {report.rotations} rotations of the moments left out" if report.rotations else "")
        + ("" if report.converged else "; not converged within the probes")
        + f"; {report.seconds:.2f} s)"
    ]
    if report.unstable:
        lines.append(
            "(the free energy goes down along a direction that breaks the magnetic group of the initial moments: a "
            "lower state may exist, which a run with PARSEC_MAGNETIC_KPOINT_WEDGE=off from initial moments that break "
            "the group can look for; the state of the wedge is kept)"
        )
    elif report.largest >= 1.0:
        lines.append(
            f"(an eigenvalue of {report.largest:.4f}, from 1 to the bound of the accuracy of the test: a lower state "
            "that breaks the magnetic group may exist)"
        )
    if not report.converged:
        lines.append("(the largest Ritz value had not converged within the probes: a lower bound)")
    return tuple(lines)


__all__ = [
    "DEFAULT",
    "SWITCH",
    "WedgeSymmetry",
    "coset_tasks",
    "magnetic_wedge_stability_setting",
    "probe_job",
    "report_lines",
    "turned_potentials",
    "wedge_state_stability",
]
