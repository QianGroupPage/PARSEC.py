"""Periodic self-consistent spin-orbit coupling with k-point sampling.

Combines :mod:`self_consistent_soc` (SOC in the Hamiltonian from the first
SCF iteration, one shared spin-unpolarized ``V_eff``, ``degeneracy=1``
spinor states) with :mod:`kpoints` (pooling every k-point's eigenvalues into
one Fermi-level bisection, k-weighted density): each SCF iteration
diagonalizes one
:class:`~parsec_python.Hamiltonian.kpoint_spinor_operator.KPointSpinorKohnShamHamiltonian`
per k-point, built from that k-point's Bloch-phase-weighted ordinary
nonlocal projectors
(:func:`~parsec_python.V_ion.ionic_potential.build_nonlocal_projectors`'s
``k_point`` argument) and spin-orbit projectors
(:func:`~parsec_python.Eigensolvers.perturbative_soc.build_spin_orbit_projectors`'s
``k_point`` argument).

As in :mod:`kpoints`, each pooled eigenvalue is one already-SOC-split
spinor state holding at most one electron, so equal weights give
``degeneracy = weight`` (not ``2*weight`` as in the non-SOC :mod:`kpoints`,
since spin is already folded into each 2-component eigenvector); unequal
weights (Fortran's irreducible wedge, a weighted list, and on the default
routines the wedge or the time-reversal pairs of a mesh,
``PARSEC_SOC_KPOINT_WEDGE``) weight every level, and its force, by its
k-point (:mod:`~parsec_python.SCF.kpoint_weights`).  With
``Symmetrize_Charge_Density`` the new densities are averaged over the space
group (``symm_scalar``) before the Hartree potential.

:func:`run_self_consistent_soc_kpoints_spin_polarized` adds collinear spin
polarization (spin along z): a diagonal ``+/-xc_delta`` Zeeman-like term in
each k-point's spinor Hamiltonian and separately mixed up/down potentials, as
in the cluster :mod:`self_consistent_soc_spin_polarized`.  The default
routines reduce its mesh to the wedge of the magnetic group of the initial
moments (``PARSEC_MAGNETIC_KPOINT_WEDGE``; the spin densities averaged over it,
an element that turns the moments over exchanging the two channels,
:func:`parsec_python.Grid.magnetic_group.symmetrize_collinear_channels`), or
keep the whole mesh; Fortran's reduced grid (an input with
``Monkhorst_Pack_Shift`` on the Fortran-derived routines) identifies ``k`` and
``-k`` here too, as ``irrbz.f90`` does for every calculation but a
non-collinear one.

Not included: non-collinear magnetism (an off-diagonal ``B_xc.sigma`` term).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .spin_residual import spin_loop_residual_metrics
from ..Eigensolvers import (
    ChebDavSettings,
    ChebFFSettings,
    EigvalSettings,
    EigvalState,
    SubspaceSettings,
    solve_eigval,
)
from ..Eigensolvers.perturbative_soc import build_spin_orbit_projectors
from ..Forces.nonlocal_force import build_periodic_projector_gradients
from ..Forces.spin_orbit import build_spin_orbit_force_operator, spinor_nonlocal_forces
from ..Energy import total_energy_no_degeneracy, total_energy_no_degeneracy_spin_polarized
from ..Grid.point_group import symmetrize_density
from ..Hamiltonian.kpoint_operator import KPointKohnShamHamiltonian
from ..Hamiltonian.kpoint_spinor_operator import KPointSpinorKohnShamHamiltonian
from .kpoint_solver import KPointJob, building_pool, kept_vectors, make_kpoint_solver, split_pooled
from .kpoint_weights import KPointWeights, validated_kpoint_weights
from .orbital_density import weighted_square_sum
from .stage_timer import StageTimer, solver_residual_max, solver_timings
from ..Mixer import make_mixer, potential_residual_metrics
from ..Mixer.schemes import mixer_note, scheme_mixer
from ..SCF.pbc import PeriodicPreparedSinglePointSystem
from .self_consistent_soc import first_iteration_degree, initial_spinor_potentials
from .filter_degree import LaterFilterDegree
from ..SCF.spin_polarized import (
    _weighted_initial_polarization,
    initchrg_spin_start,
    initchrg_start_needed,
)
from ..SCF.single_point import (
    SpinorIterationFields,
    first_diagonalization_tolerance,
    iterative_solver_fields,
    solver_option_fields,
    next_diagonalization_tolerance,
    preconditioner_neighbors,
)
from ..V_ion import build_nonlocal_projectors
from ..models import SelfConsistentSOCIteration, SelfConsistentSOCResult


def _number_of_states(system: PeriodicPreparedSinglePointSystem) -> int:
    requested = system.input.scf.number_of_states
    if requested is None:
        requested = int(np.ceil(system.electron_count)) + 6
    requested = int(requested)
    if requested + system.input.eigensolver.subspace_buffer >= 2 * system.grid.size:
        raise ValueError("the grid is too small for the requested states and eigensolver buffer")
    return requested


def _eigval_settings(
    system: PeriodicPreparedSinglePointSystem,
    filter_degree: int,
    tolerance: float | None = None,
    *,
    occupied_level: float | None = None,
) -> EigvalSettings:
    """First-solver and later-filter policy for the complex (k-point) drivers.

    ``Eigensolver: chebff`` or ``chebdav`` (the Fortran default): both have
    complex-capable arithmetic.  CHEBDAV converges the first solve to
    ``Diag_Tolerance``; CHEBFF only applies ``FF_MaxIter`` filter cycles.
    ``arpack`` (complex ``znaupd``) and ``diagla`` (``zdiagla_diag``, its
    preconditioner smoothing each spinor component on the periodic grid)
    run as in :func:`parsec_python.Eigensolvers.solve_eigval`.
    ``tolerance`` replaces ``Diag_Tolerance`` (``Dynamic_Diag_Tol``: the
    tolerance of the SCF iteration, parsec.F90:1106-1111, 1302-1311).
    ``occupied_level`` is the highest occupied level of the step before
    (``PARSEC_FILTER_DEGREE_PLAN=rate``, :mod:`parsec_python.Eigensolvers.filter_plan`).
    """
    eigensolver_settings = system.input.eigensolver
    if eigensolver_settings.method not in ("chebff", "chebdav", "arpack", "diagla"):
        raise NotImplementedError(
            f"Eigensolver={eigensolver_settings.method!r} is not supported for "
            "k-point / spin-orbit calculations; use chebff, chebdav, arpack "
            "or diagla"
        )
    if tolerance is None:
        tolerance = eigensolver_settings.tolerance
    chebff_options, chebdav_options, subspace_options = solver_option_fields(
        eigensolver_settings, tolerance, filter_degree, occupied_level
    )
    return EigvalSettings(
        **iterative_solver_fields(
            eigensolver_settings,
            tolerance,
            preconditioner_neighbors(system, eigensolver_settings),
        ),
        safety_buffer=eigensolver_settings.working_buffer,
        initial_method=eigensolver_settings.method,
        chebff=ChebFFSettings(
            polynomial_degree=eigensolver_settings.first_filter_degree,
            filter_cycles=eigensolver_settings.first_filter_cycles,
            lanczos_steps=10,
            block_size=eigensolver_settings.matvec_block_size,
            reset_recurrence_per_block=False,
            random_seed=eigensolver_settings.random_seed,
            **chebff_options,
        ),
        chebdav=(
            ChebDavSettings(
                polynomial_degree=eigensolver_settings.first_filter_degree,
                convergence_tolerance=tolerance,
                block_size=eigensolver_settings.matvec_block_size,
                workspace_window=12,
                lanczos_steps=5,
                max_outer_restarts=2,
                random_seed=eigensolver_settings.random_seed,
                **chebdav_options,
            )
            if eigensolver_settings.method == "chebdav"
            else ChebDavSettings()
        ),
        subspace=SubspaceSettings(
            polynomial_degree=filter_degree,
            degree_delta=eigensolver_settings.filter_degree_delta,
            lanczos_steps=eigensolver_settings.lanczos_steps,
            block_size=eigensolver_settings.matvec_block_size,
            reset_recurrence_per_block=False,
            random_seed=eigensolver_settings.random_seed,
            **subspace_options,
        ),
    )


def _state_sz(spinors_by_k: list[np.ndarray], xp=np) -> np.ndarray:
    """``<S_z>`` (up weight minus down weight) of every state at every k-point,
    k-major like the pooled eigenvalues.

    The weights are sums over the rows given, so a block that holds only some rows of the grid gives
    the partial sums (``xp`` is the array namespace the block lives in; the result is a host array).
    """
    moments = []
    for spinors in spinors_by_k:
        n_grid = spinors.shape[0] // 2
        count = int(spinors.shape[1])
        values = np.empty(count)
        for c0 in range(0, count, 64):
            c1 = min(c0 + 64, count)
            up, down = spinors[:n_grid, c0:c1], spinors[n_grid:, c0:c1]
            difference = (up.real * up.real + up.imag * up.imag).sum(axis=0) - (
                down.real * down.real + down.imag * down.imag
            ).sum(axis=0)
            get = getattr(difference, "get", None)
            values[c0:c1] = get() if get is not None else np.asarray(difference)
        moments.append(values)
    return np.concatenate(moments)


def _placed(values: np.ndarray, columns, states: int) -> np.ndarray:
    """``values`` of the states ``columns`` of a task placed among its ``states`` states (zeros elsewhere): the part of
    a rank of the MPI k-point pools, which the sum over the ranks completes."""

    placed = np.zeros(int(states), dtype=np.float64)
    placed[np.asarray(columns, dtype=np.int64)] = values
    return placed


class SpinorMomentExtras:
    """The ``extras`` of a spinor k-point job without forces: the ``<S_z>`` of the states of a task (:func:`_state_sz`),
    or with ``columns`` (the ranks of the MPI k-point pools, ``KPointJob.extras_by_columns``) those of the states
    ``columns`` among the ``states`` of the task, zeros elsewhere."""

    compute_forces = False

    def __init__(self, states: int) -> None:
        self.states = int(states)

    def __call__(self, task, vectors, xp=np, columns=None) -> np.ndarray:
        moments = _state_sz([vectors], xp)
        if columns is None:
            return moments
        return _placed(moments, columns, self.states)


def _validated_k_points(
    k_points: np.ndarray, weights: np.ndarray, caller: str
) -> tuple[np.ndarray, KPointWeights]:
    """The k-points and their weights (equal or not, :mod:`.kpoint_weights`)."""

    return validated_kpoint_weights(k_points, weights, caller)


def _result_weights(weighting: KPointWeights, n_kpoints: int) -> np.ndarray:
    """``k_weights`` of a result: the common weight repeated, or the weights."""

    if weighting.uniform:
        return np.full(n_kpoints, weighting.weight)
    return np.array(weighting.weights, dtype=float)


def _symmetrized(system, densities: dict[str, np.ndarray], spin: bool):
    """``Symmetrize_Charge_Density`` of a spinor driver's new densities.

    Returns the (possibly replaced) densities and the ``symm_scalar``
    reports: the density alone without spin, total/up/down with it.
    """

    group = getattr(system, "density_symmetry", None)
    if group is None:
        return densities, ()
    volume_element = system.grid.volume_element
    from ..Grid.magnetic_group import magnetic_group_of, symmetrize_collinear_channels

    magnetic = magnetic_group_of(system) if spin else None
    if magnetic is not None:
        # the wedge of the magnetic group of the moments along z (PARSEC_MAGNETIC_KPOINT_WEDGE): an element that
        # exchanges the spin channels averages the magnetization with the opposite sign
        up, down, reports = symmetrize_collinear_channels(
            densities["up"], densities["down"], group, magnetic, volume_element
        )
        return {"up": up, "down": down}, reports
    if not spin:
        density, report = symmetrize_density(densities["density"], group, volume_element)
        return {"density": density}, (report,)
    _, total_report = symmetrize_density(
        densities["up"] + densities["down"], group, volume_element
    )
    up, up_report = symmetrize_density(densities["up"], group, volume_element)
    down, down_report = symmetrize_density(densities["down"], group, volume_element)
    return {"up": up, "down": down}, (total_report, up_report, down_report)


def _k_point_operators(
    system: PeriodicPreparedSinglePointSystem, k_points: np.ndarray, pool=None
) -> list[tuple]:
    """Per-k-point Bloch-phase nonlocal and spin-orbit projectors.

    These depend only on geometry, pseudopotentials and k, not on the SCF
    density, so they are built once rather than every iteration.  ``pool``:
    the MPI k-point pool whose ranks build them together, with the atoms dealt
    over them (its ``projector_builder`` and ``spin_orbit_projector_builder``,
    collective over the pool; the matrices of one whole build); ``None``:
    built whole here.
    """
    lattice_vectors = system.input.periodic_cell.lattice_vectors
    specifications = system.input.pseudopotentials
    atoms = system.cell_atoms  # the image sums assume the atoms inside the cell (a relaxation moves them out)
    build_nonlocal = build_nonlocal_projectors if pool is None else pool.projector_builder
    build_spin_orbit = build_spin_orbit_projectors if pool is None else pool.spin_orbit_projector_builder
    operators = []
    for k_point in k_points:
        nonlocal_operator_k = build_nonlocal(
            system.grid,
            atoms,
            system.pseudopotentials,
            specifications,
            lattice_vectors,
            k_point=k_point,
        )
        soc_projectors_k = tuple(
            build_spin_orbit(
                system.grid,
                atoms,
                system.pseudopotentials,
                specifications,
                lattice_vectors,
                k_point=k_point,
            )
        )
        operators.append((nonlocal_operator_k, soc_projectors_k))
    return operators


def cached_k_point_operators(system, k_points: np.ndarray, cache: dict, index: int) -> tuple:
    """The projectors of k-point ``index`` (:func:`_k_point_operators`) from ``cache``, built where missing.

    Where the ranks of an MPI k-point pool make the Hamiltonian of the k-point together
    (:func:`.kpoint_solver.building_pool`), they decide together whether to build (one of them may lack the projectors:
    a cache that outlived another plan of pools, the solver of a stability test) and build them with the atoms dealt
    over them; elsewhere each process builds those it lacks, whole.
    """
    pool = building_pool()
    missing = index not in cache
    if pool is not None:
        missing = bool(pool.pool_any(missing))
    if missing:
        cache[index] = _k_point_operators(system, k_points[index : index + 1], pool=pool)[0]
    return cache[index]


class SpinorForceExtras:
    """The per-k-point ``extras`` of a spinor k-point job: the ``<S_z>`` of the states and, optionally, the nonlocal force.

    A k-point job keeps no orbitals but those of the first k-point, so the nonlocal force (the scalar projectors on
    both spin components and the spin-orbit term, :func:`parsec_python.Forces.spin_orbit.spinor_nonlocal_forces`) is
    accumulated from the orbitals of each k-point by a last pass after the SCF loop, once the occupations of that
    last step are known (:meth:`set_occupations`).  A device k-point solver calls this with the orbitals on its
    device; the overlaps are formed there and only the ``(atoms, 3)`` result comes back.  The occupations of a
    k-point are weighted by ``weight``, or by its own entry of ``k_weights`` where the weights differ (an irreducible
    wedge or the time-reversal pairs of a mesh, ``PARSEC_SOC_KPOINT_WEDGE``), as its density is.

    Both are sums over the states: with ``columns`` (the indices of the columns of ``vectors`` among the ``states`` of
    the k-point: a rank of the MPI k-point pools, ``KPointJob.extras_by_columns``) the moments of those states are
    placed among the ``states`` (zeros elsewhere) and the force is that of those states, so that the sum over the ranks
    gives the whole.
    """

    def __init__(
        self,
        system,
        k_points: np.ndarray,
        weight: float,
        operators_for,
        compute_forces: bool,
        k_weights: np.ndarray | None = None,
        states: int | None = None,
    ) -> None:
        self.system = system
        self.k_points = k_points
        self.weight = float(weight)
        self.k_weights = None if k_weights is None else np.asarray(k_weights, dtype=float)
        self.operators_for = operators_for
        self.compute_forces = bool(compute_forces)
        self.atom_count = len(system.atoms)
        self.final_occupations: dict[int, np.ndarray] = {}
        # the states of a k-point (the length of the moments of a task by columns)
        self.states = None if states is None else int(states)

    def set_occupations(self, occupations_by_k) -> None:
        self.final_occupations.update(enumerate(occupations_by_k))

    def __call__(self, task, vectors, xp=np, columns=None) -> np.ndarray:
        moments = _state_sz([vectors], xp)
        if columns is not None:
            if self.states is None:
                raise ValueError("the moments of a task by columns need the states of a k-point (states)")
            moments = _placed(moments, columns, self.states)
        if not self.compute_forces:
            return moments
        return np.concatenate((moments, self._force(task, vectors, xp, columns).ravel()))

    def _force(self, task, vectors, xp, columns=None) -> np.ndarray:
        system = self.system
        nonlocal_k, soc_k = self.operators_for(task)
        atoms = system.cell_atoms
        lattice_vectors = system.input.periodic_cell.lattice_vectors
        specifications = system.input.pseudopotentials
        k_point = self.k_points[task]
        gradients = build_periodic_projector_gradients(
            system.grid, atoms, system.pseudopotentials, specifications, lattice_vectors, k_point
        )
        spin_orbit = (
            build_spin_orbit_force_operator(
                system.grid, atoms, system.pseudopotentials, specifications, soc_k, lattice_vectors, k_point
            )
            if soc_k
            else None
        )
        occupations = np.asarray(self.final_occupations[task], dtype=float)
        if columns is not None:
            occupations = occupations[np.asarray(columns, dtype=np.int64)]
        return spinor_nonlocal_forces(
            nonlocal_k,
            gradients,
            spin_orbit,
            vectors,
            (self.weight if self.k_weights is None else float(self.k_weights[task])) * occupations,
            self.atom_count,
            xp=xp,
        )

    #: The force terms of the extras, each ``(atoms, 3)`` (the nonlocal force here).
    terms = 1

    def collect(self, solver) -> tuple[np.ndarray, np.ndarray | None]:
        """``(state moments of every k-point, nonlocal force or None)`` once the solver has run its last pass."""

        parts = solver.extras()
        if not self.compute_forces:
            return np.concatenate(parts), None
        width = 3 * self.terms * self.atom_count
        moments = np.concatenate([part[:-width] for part in parts])
        forces = np.sum([part[-width:] for part in parts], axis=0)
        if self.terms == 1:
            return moments, forces.reshape(self.atom_count, 3)
        return moments, forces.reshape(self.terms, self.atom_count, 3)


class FortranSpinorForceExtras(SpinorForceExtras):
    """The extras of a spinor k-point job whose forces are those of the Fortran-derived routines
    (:func:`parsec_python.Forces.spin_orbit_fortran.compute_spin_orbit_forces`): the moments of the states and the
    Kleinman-Bylander and spin-orbit terms of :func:`parsec_python.Forces.spin_orbit_fortran.kpoint_spinor_force_terms`,
    by columns where asked (the ranks of the MPI k-point pools, which gather no spinors of the k-points for those
    forces), the orbitals of a device on the host.  :meth:`collect` returns the two terms summed over the k-points,
    ``(2, atoms, 3)``."""

    terms = 2

    def _force(self, task, vectors, xp, columns=None) -> np.ndarray:
        from ..Forces.spin_orbit_fortran import kpoint_spinor_force_terms

        occupations = np.asarray(self.final_occupations[task], dtype=float)
        if columns is not None:
            occupations = occupations[np.asarray(columns, dtype=np.int64)]
        get = getattr(vectors, "get", None)
        host = np.asarray(get() if get is not None else vectors)
        weight = self.weight if self.k_weights is None else float(self.k_weights[task])
        separable, spin_orbit = kpoint_spinor_force_terms(
            self.system, np.asarray(self.k_points[task], dtype=float), weight, host, occupations
        )
        return np.concatenate((np.ravel(separable), np.ravel(spin_orbit)))


def import_subspaces(solver, warm_start) -> None:
    """Hand the eigensubspaces of a warm start (``{k-point: state}``) to a k-point solver that can take them."""

    states = None if warm_start is None else warm_start.eigensolver_state
    importer = getattr(solver, "import_states", None)
    if isinstance(states, dict) and importer is not None:
        importer(states)


def export_subspaces(solver):
    """The ``{k-point: state}`` eigensubspaces of a k-point solver, or ``None`` where it cannot export them."""

    exporter = getattr(solver, "export_states", None)
    if exporter is None:
        return None
    try:
        return exporter()
    except NotImplementedError:
        # the MPI k-point pools keep the Ritz states on their ranks: the next structure starts afresh
        return None


def _spinor_hamiltonian(
    system: PeriodicPreparedSinglePointSystem,
    k_point: np.ndarray,
    nonlocal_operator_k,
    soc_projectors_k,
    effective_potential: np.ndarray,
    xc_delta: np.ndarray | None = None,
    xc_field: np.ndarray | None = None,
) -> KPointSpinorKohnShamHamiltonian:
    scalar_hamiltonian_k = KPointKohnShamHamiltonian(
        system.negative_laplacian,
        system.gradient,
        effective_potential,
        nonlocal_operator_k,
        k_point,
    )
    return KPointSpinorKohnShamHamiltonian(
        scalar_hamiltonian_k, soc_projectors_k, xc_delta=xc_delta, xc_field=xc_field
    )


def _spinor_solver(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    number_of_states: int,
    accumulate,
    *,
    tasks: int | None = None,
    weight: float = 1.0,
    compute_forces: bool = False,
    k_weights: np.ndarray | None = None,
    geometry: dict | None = None,
    levels=None,
) -> tuple[object, SpinorForceExtras]:
    """Parallel solver of the spinor Bloch problems, one task per k-point, and its ``extras`` (see
    :class:`SpinorForceExtras`; ``k_weights`` are the weights of unequally weighted k-points for the force).
    ``geometry``: what a solver that splits the k-points into double-group sectors needs (``spinor``, the grid, the
    atoms, the k-points and their weights, the lattice and the density group; :func:`_sector_geometry`), or ``None``.
    ``levels`` (the loop's :class:`~parsec_python.SCF.filter_degree.LaterFilterDegree`) gives the settings of each
    solve the occupied level of the step before (``PARSEC_FILTER_DEGREE_PLAN``); ``None``: none.

    The Bloch-phase nonlocal and spin-orbit projectors of a k-point are built
    once, by the worker that owns it.  ``potentials`` carries ``V`` (the local
    potential) and optionally ``delta`` (collinear ``(V_up - V_down)/2``) or
    ``field`` (non-collinear ``B_xc``).
    """
    cache: dict[int, tuple] = {}

    def operators_for(task):
        # (with the atoms dealt over the ranks of the MPI k-point pool that makes the Hamiltonian of the task)
        return cached_k_point_operators(system, k_points, cache, task)

    def make_hamiltonian(task, potentials):
        nonlocal_operator_k, soc_projectors_k = operators_for(task)
        return _spinor_hamiltonian(
            system,
            k_points[task],
            nonlocal_operator_k,
            soc_projectors_k,
            potentials["V"],
            xc_delta=potentials.get("delta"),
            xc_field=potentials.get("field"),
        )

    # (compute_forces "fortran": the terms of the Fortran-derived routines, FortranSpinorForceExtras)
    extras = (FortranSpinorForceExtras if compute_forces == "fortran" else SpinorForceExtras)(
        system, k_points, weight, operators_for, bool(compute_forces), k_weights, states=number_of_states
    )
    solver = make_kpoint_solver(
        KPointJob(
            k_points.shape[0] if tasks is None else tasks,
            number_of_states,
            # Dynamic_Diag_Tol hands the tolerance of the iteration as well.
            lambda degree, tolerance=None: _eigval_settings(
                system, degree, tolerance, occupied_level=None if levels is None else levels.occupied_level
            ),
            make_hamiltonian,
            accumulate,
            extras=extras,
            geometry=geometry,
            # the moments and forces sum over the states (the MPI k-point pools, PARSEC_MPI_SPINOR_POOLS)
            extras_by_columns=True,
            spinor=True,
        ),
        problem_size=system.grid.size,
    )
    _refuse_row_forces(solver, compute_forces)
    return solver, extras


def _refuse_row_forces(solver, compute_forces: bool) -> None:
    """Stop a force run on the row-distributed MPI k-point solver (``PARSEC_MPI_SPINOR_POOLS=off``), whose extras are
    sums over blocks of rows: a product of overlaps is not."""

    if compute_forces and type(solver).__name__ == "MPIKPointSolver":
        raise NotImplementedError(
            "the nonlocal force of the row-distributed MPI k-point solver is not implemented: its extras are "
            "sums over row blocks, which does not apply to a product of overlaps (PARSEC_MPI_SPINOR_POOLS=auto "
            "solves the spinors on the MPI k-point pools, which form it)"
        )


def _sector_geometry(
    system,
    k_points: np.ndarray,
    weighting: KPointWeights,
    compute_forces: bool,
    *,
    magnetic: bool = False,
    noncollinear: bool = False,
    field: np.ndarray | None = None,
) -> dict | None:
    """What the solver of the double-group sectors of the k-points of a spin-orbit loop needs
    (``PARSEC_SOC_KPOINT_SECTORS``, :mod:`parsec_python.acceleration.SCF.kpoint_spinor_sectors`), ``None`` under
    ``off`` (the job of before) or where the accelerated package is not installed.  ``magnetic``: the loop of a
    collinear magnetization along z, which takes them under ``PARSEC_SOC_SPIN_KPOINT_SECTORS`` (``auto``: the
    operations its spin densities are averaged over alone).
    ``noncollinear``: the non-collinear loop (``PARSEC_NONCOLLINEAR_KPOINT_SECTORS``, with or without spin-orbit
    species), with the initial moment of every atom (``initial_spin_polarization`` of its species times its
    ``initial_moment``) and ``field``, the exchange-correlation field ``B_xc`` of its first eigenproblem."""

    try:
        from ..acceleration.SCF.kpoint_spinor_sectors import (
            noncollinear_kpoint_sectors_setting,
            soc_kpoint_sectors_setting,
            soc_spin_kpoint_sectors_setting,
        )
    except ImportError:
        return None
    if noncollinear:
        if noncollinear_kpoint_sectors_setting() == "off":
            return None
    elif soc_kpoint_sectors_setting() == "off":
        return None
    spin_setting = soc_spin_kpoint_sectors_setting() if magnetic else None
    if magnetic and spin_setting == "off":
        return None
    n_kpoints = int(np.asarray(k_points).reshape(-1, 3).shape[0])
    atoms = tuple(system.cell_atoms)
    density_symmetry = getattr(system, "density_symmetry", None)
    if magnetic:
        from ..Grid.magnetic_group import channel_signs, magnetic_group_of

        group = magnetic_group_of(system)
        if group is not None and np.any(channel_signs(group) < 0):
            # (the wedge of the magnetic group of an antiferromagnet: its elements that exchange the spin channels keep
            # the density, not the potential of a channel; the sectors count the others alone)
            from ..Grid.magnetic_group import element_subset
            from ..Grid.space_group import periodic_grid_symmetry

            kept = [index for index, sign in enumerate(channel_signs(group)) if sign > 0]
            density_symmetry = periodic_grid_symmetry(system.grid, element_subset(group, kept))
    geometry = {
        "spinor": True,
        "grid": system.grid,
        "atoms": atoms,
        "k_points": np.asarray(k_points, dtype=np.float64),
        "weights": np.asarray([weighting.of_k(task) for task in range(n_kpoints)], dtype=np.float64),
        "lattice": np.asarray(system.input.periodic_cell.lattice_vectors, dtype=np.float64),
        "density_symmetry": density_symmetry,
        "forces": bool(compute_forces),
        "magnetic": bool(magnetic),
        # PARSEC_SOC_SPIN_KPOINT_SECTORS=auto: the operations the spin densities are averaged over alone
        "magnetic_strict": spin_setting == "auto",
    }
    if noncollinear:
        specifications = system.input.pseudopotentials
        moments = np.zeros((len(atoms), 3), dtype=np.float64)
        for index, atom in enumerate(atoms):
            if atom.initial_moment is not None:
                polarization = float(specifications[atom.symbol].initial_spin_polarization)
                moments[index] = polarization * np.asarray(atom.initial_moment, dtype=np.float64)
        # the entries of the spin-orbit projectors of the whole grid (16 per point of the sphere of an atom), for the
        # estimate of the device memory of the sectors
        from ..V_ion.ionic_potential import _projector_support_radius

        entries = 0.0
        for atom in atoms:
            if getattr(specifications[atom.symbol], "spin_orbit", False):
                radius = float(_projector_support_radius(system.pseudopotentials[atom.symbol]))
                entries += 16.0 * (4.0 * np.pi / 3.0) * radius**3 / float(system.grid.volume_element)
        geometry.update(
            noncollinear=True,
            moments=moments,
            field=None if field is None else np.asarray(field, dtype=np.float64),
            soc_entries=entries,
        )
    return geometry


def run_self_consistent_soc_kpoints(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    weights: np.ndarray,
    *,
    callback: Callable[[SelfConsistentSOCIteration], None] | None = None,
    keep_wavefunctions: bool = False,
    initial_potential: np.ndarray | None = None,
    iteration_state_callback: Callable[[object], None] | None = None,
    compute_forces: bool = False,
    warm_start=None,
) -> SelfConsistentSOCResult:
    """Run periodic self-consistent-SOC SCF on an already-prepared system.

    ``keep_wavefunctions`` keeps the spinors of every k-point (``k_spinors``,
    for the forces).

    ``initial_potential`` (Ry) is the potential of the first eigenproblem
    (``Restart_Run`` from a spin-orbit ``parsec.dat``); ``-V_ion`` then starts
    the first Poisson solve.

    ``warm_start`` (:class:`~parsec_python.SCF.single_point.SCFWarmStart`) continues from the loop of the previous
    structure of a relaxation or dynamics run: its last mixed potential, its Hartree potential and the eigensubspace of
    every k-point (``{k-point: state}``), which the first iteration filters instead of solving from random vectors.
    A solver that cannot export its subspaces (the row-distributed MPI one) starts the eigenproblems cold.

    ``compute_forces`` also returns the nonlocal force (``result.nonlocal_forces``): the orbitals of a k-point are not
    kept, so it is accumulated from them in a last pass after the SCF loop (see :class:`SpinorForceExtras`), each
    k-point with its own weight.

    ``weights`` are equal (a whole mesh) or not (an irreducible wedge or the time-reversal pairs of a mesh,
    :mod:`.kpoint_weights`), as in :func:`~parsec_python.SCF.kpoints.run_scf_kpoints`.  At least one
    species in ``system.input.pseudopotentials`` must have
    ``SpeciesPotential.spin_orbit=True`` with a matching relativistic POTRE
    file; an all-empty SOC projector set at every k-point would just be an
    expensive way to compute the ordinary (SOC-free) k-point result already
    available more cheaply from :mod:`kpoints`.
    """
    from .single_point import refuse_hubbard_and_dispersion

    refuse_hubbard_and_dispersion(
        system, "run_self_consistent_soc_kpoints", dispersion=False
    )
    settings = system.input.scf
    k_points, weighting = _validated_k_points(
        k_points, weights, "run_self_consistent_soc_kpoints"
    )
    n_kpoints = k_points.shape[0]

    number_of_states = _number_of_states(system)
    ionic_potential = system.ionic_potential

    timer = StageTimer()
    density = system.initial_density
    if warm_start is not None:
        # Andrew Grieder's ionic loops: the structure before
        hartree_potential, input_potential = initial_spinor_potentials(system, warm_start, timer)
    elif initial_potential is None:
        with timer.stage("setup_potentials"):
            initial_hartree = system.solve_hartree(density, initial_potential=-ionic_potential)
            hartree_potential = initial_hartree.potential
            xc = system.evaluate_xc(density)
        input_potential = ionic_potential + hartree_potential + xc.potential
    else:
        # restart_run.F90: the stored potential, -V_ion starts the Poisson solve.
        hartree_potential = -np.asarray(ionic_potential, dtype=np.float64)
        input_potential = np.array(initial_potential, dtype=np.float64)

    dV = system.grid.volume_element
    n_grid = system.grid.size

    def accumulate(task, vectors, occupations, xp=np):
        # rho(r) = sum_k w_k*(1/dV)*sum_n f_nk*(|u_up,nk|**2+|u_down,nk|**2).
        weighted = weighted_square_sum(vectors, occupations, xp)
        rows = weighted.shape[0] // 2  # the rows of this block of the grid (all of it, unless distributed)
        return {
            "density": (weighting.of_k(task) / dV) * (weighted[:rows] + weighted[rows:])
        }

    # Unequal weights (the irreducible wedge or the time-reversal pairs of a mesh of non-magnetic spin-orbit coupling
    # on the default routines, PARSEC_SOC_KPOINT_WEDGE) weight the force of every k-point by its own weight, as its
    # density; the forces of a wedge are completed over its group afterwards
    # (Forces.periodic.reduced_kpoint_operations).
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    degree_schedule = LaterFilterDegree.for_loop(filter_degree, minimum_filter_degree)
    solver, extras = _spinor_solver(
        system,
        k_points,
        number_of_states,
        accumulate,
        weight=weighting.weight if weighting.uniform else 1.0,
        compute_forces=compute_forces,
        k_weights=None if weighting.uniform else weighting.weights,
        # the double-group sectors of the k-points (PARSEC_SOC_KPOINT_SECTORS; None under off: the job of before)
        geometry=_sector_geometry(system, k_points, weighting, compute_forces),
        levels=degree_schedule,
    )
    mixer = make_mixer(system.input.mixing)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)

    pooled_eigenvalues = np.empty(0)
    pooled_occupations = np.empty(0)
    fermi_level = float("nan")
    energies = None
    converged = False
    # SelfConsistentSOCResult.spinors keeps only k_points[0]'s converged
    # spinors (storing all k-points would multiply the memory); the
    # per-state <S_z> of every k-point is stored separately (state_moments).
    with solver:
        import_subspaces(solver, warm_start)
        timer.lap()  # what came before the loop (potentials, solver start-up) is not part of iteration 1
        for iteration in range(1, settings.max_iterations + 1):
            used_potential = input_potential  # what enters this eigenproblem (the mixed one replaces it below)

            with timer.stage("diagonalization"):
                eigenvalues_by_k = solver.solve(
                    {"V": input_potential},
                    first_iteration_degree(warm_start, filter_degree, iteration),
                    diagonalization_tolerance if dynamic_tolerance else None,
                )
            residual_max = solver_residual_max(solver)

            # Pool every k-point's already-SOC-split spinor eigenvalues into one
            # shared Fermi-level bisection.  degeneracy=weight (not 2*weight,
            # unlike the non-SOC kpoints.py): spin is already folded into each
            # 2-component eigenvector, so each pooled entry holds at most one
            # electron per full Brillouin-zone sum, matching
            # self_consistent_soc.py's degeneracy=1 at a single k-point.
            with timer.stage("density"):
                stacked = np.concatenate(eigenvalues_by_k)
                state_weights = (
                    None
                    if weighting.uniform
                    else weighting.state_weights(eigenvalues_by_k, range(n_kpoints))
                )
                stacked_occupations, fermi_level = weighting.occupy(
                    stacked,
                    system.electron_count,
                    settings.fermi_temperature_kelvin,
                    1.0,
                    state_weights,
                )
                pooled_eigenvalues = stacked
                pooled_occupations = stacked_occupations

                density = solver.accumulate(split_pooled(stacked_occupations, eigenvalues_by_k))[
                    "density"
                ]
                symmetrized, symmetrization = _symmetrized(system, {"density": density}, False)
                density = symmetrized["density"]

            with timer.stage("hartree"):
                hartree = system.solve_hartree(density, initial_potential=hartree_potential)
                hartree_potential = hartree.potential
            with timer.stage("xc"):
                xc = system.evaluate_xc(density)
                output_potential = ionic_potential + hartree_potential + xc.potential

            with timer.stage("mixing_energy"):
                metrics = potential_residual_metrics(
                    input_potential,
                    output_potential,
                    density,
                    system.grid.volume_element,
                    system.electron_count,
                )
                energy_occupations, band_energy_weight = weighting.band_energy_terms(
                    pooled_occupations, state_weights
                )
                energies = total_energy_no_degeneracy(
                    pooled_eigenvalues,
                    energy_occupations,
                    density,
                    input_potential,
                    ionic_potential,
                    hartree_potential,
                    xc.potential,
                    xc.total_energy,
                    system.ion_ion_energy,
                    system.grid.volume_element,
                    alpha_z_energy=system.alpha_z_energy,
                    band_energy_weight=band_energy_weight,
                )

                mixed_potential = mixer.mix(input_potential, output_potential, iteration=iteration)
            lap = timer.lap()
            selected_residual = (
                metrics.plain if settings.use_plain_residual else metrics.weighted
            )
            if dynamic_tolerance:
                # parsec.F90:1302-1311 with this loop's SRE.
                diagonalization_tolerance = next_diagonalization_tolerance(
                    system.input.eigensolver, diagonalization_tolerance, (metrics.weighted,)
                )
            if callback is not None:
                callback(
                    SelfConsistentSOCIteration(
                        iteration=iteration,
                        # PARSEC_FILTER_DEGREE_STALL: the NOTE of a restoration (once)
                        filter_degree_note=degree_schedule.take_note(),
                        weighted_residual=metrics.weighted,
                        plain_residual=metrics.plain,
                        energies=energies,
                        eigenvalues=tuple(float(value) for value in eigenvalues_by_k[0]),
                        occupations=tuple(
                            float(value) for value in stacked_occupations[: eigenvalues_by_k[0].size]
                        ),
                        fermi_level=float(fermi_level),
                        eigen_residual_max=residual_max,
                        diagonalization_seconds=lap.get("diagonalization", 0.0),
                        total_seconds=sum(lap.values()),
                        density_symmetrization=symmetrization,
                        **(
                            {"next_eigensolver_tolerance": diagonalization_tolerance}
                            if dynamic_tolerance
                            else {}
                        ),
                    )
                )
            if iteration_state_callback is not None:
                # Save_Intermediate_*: the fields of the final parsec.dat
                # (stype(2) = 2, both components with the mixed potential).
                iteration_state_callback(
                    SpinorIterationFields(
                        iteration=iteration,
                        eigenvalues=pooled_eigenvalues,
                        occupations=pooled_occupations,
                        spinors=None,
                        parsec_dat_fields={
                            "kind": 2,
                            "potentials": (mixed_potential, mixed_potential),
                            "densities": (0.5 * density, 0.5 * density),
                        },
                        k_points=k_points,
                        k_weights=_result_weights(weighting, n_kpoints),
                    )
                )
            last_input_potential = input_potential
            input_potential = mixed_potential
            # PARSEC_FILTER_DEGREE_STALL (SCF/filter_degree.py): the degree lowered near convergence, and the
            # starting degree back where the loop stalls after that
            filter_degree = degree_schedule.after_iteration(
                iteration, metrics.weighted, settings.approach_criterion, settings.degree_decrease_after
            )
            # PARSEC_FILTER_DEGREE_PLAN (Eigensolvers/filter_plan.py): the occupied level of every k-point
            degree_schedule.note_levels(pooled_eigenvalues, pooled_occupations)
            if selected_residual < settings.convergence_criterion:
                converged = True
                break

        from .single_point import dispersion_after_convergence, dispersion_wanted
        dispersion = None
        if dispersion_wanted(settings, converged):
            # efvdw.f90 after a converged loop: the TS correction of the density.
            dispersion, energies = dispersion_after_convergence(system, density, energies)
        if compute_forces:
            # the eigenvectors and occupations of the last step belong together
            extras.set_occupations(split_pooled(pooled_occupations, eigenvalues_by_k))
        state_moments, nonlocal_forces = extras.collect(solver)
        subspaces = export_subspaces(solver)
        return SelfConsistentSOCResult(
            converged=converged,
            iterations=iteration,
            atoms=system.atoms,
            electron_count=system.electron_count,
            eigenvalues=pooled_eigenvalues,
            occupations=pooled_occupations,
            spinors=solver.vectors(0),
            fermi_level=fermi_level,
            density=density,
            energies=energies,
            k_points=k_points,
            k_weights=_result_weights(weighting, n_kpoints),
            state_moments=state_moments,
            timings=solver_timings(timer, solver),
            scf_potentials={"effective_potential": output_potential},
            # The fields of the forces (parsec_python.Forces.spin_orbit).
            scf_input_potential=last_input_potential,
            scf_output_potential=output_potential,
            xc_potential=xc.potential,
            k_spinors=(
                tuple(
                    kept_vectors(solver, task, "the spin-orbit forces")
                    for task in range(n_kpoints)
                )
                if keep_wavefunctions
                else None
            ),
            dispersion=dispersion,
            # wfnsave.F90 (stype(2) = 2): the one potential of both components;
            # the k-summed density of a time-reversal pair splits evenly.
            parsec_dat_fields={
                "kind": 2,
                "potentials": (
                    np.array(input_potential, dtype=np.float64),
                    np.array(input_potential, dtype=np.float64),
                ),
                "densities": (0.5 * density, 0.5 * density),
            },
            # pot%vnew: where the next structure of an ionic loop starts.
            next_potential=input_potential,
            input_effective_potential=used_potential,
            output_effective_potential=output_potential,
            nonlocal_forces=nonlocal_forces,
            next_effective_potential=input_potential,
            hartree_potential=hartree_potential,
            eigensolver_state=subspaces,
        )


def run_self_consistent_soc_kpoints_spin_polarized(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    weights: np.ndarray,
    *,
    callback: Callable[[SelfConsistentSOCIteration], None] | None = None,
    keep_wavefunctions: bool = False,
    initial_potential: tuple[np.ndarray, np.ndarray] | None = None,
    iteration_state_callback: Callable[[object], None] | None = None,
    compute_forces: bool = False,
    warm_start=None,
) -> SelfConsistentSOCResult:
    """Periodic self-consistent SOC with collinear spin polarization.

    ``keep_wavefunctions`` keeps the spinors of every k-point (``k_spinors``,
    for the forces).  ``initial_potential``: the potentials of the two spin
    components of the first iteration (``Restart_Run`` from a spin-orbit
    ``parsec.dat``).

    ``warm_start`` continues from the loop of the previous structure of a relaxation or dynamics run, as for
    :func:`run_self_consistent_soc_kpoints`; its ``input_potential`` is the pair ``(V_up, V_down)``.

    ``compute_forces`` also returns the nonlocal force, as for :func:`run_self_consistent_soc_kpoints`.

    Needs ``SCFSettings.spin_polarized`` and
    ``SCFSettings.self_consistent_spin_orbit``.  The spin density is
    ``rho_a(r) = sum_k w_k/dV * sum_n f_nk |u_a,nk(r)|**2`` for spinor
    component ``a`` in {up, down}.  The XC potential comes from
    ``system.evaluate_xc_spin_polarized`` (LSDA or collinear PBE, with
    wraparound gradients); each k-point's Hamiltonian uses
    ``V_avg = (V_up + V_down)/2`` for both components plus
    ``+/- xc_delta`` with ``xc_delta = (V_up - V_down)/2``, and the two
    potentials are mixed together as one stacked vector, mirroring
    :func:`~parsec_python.SCF.self_consistent_soc_spin_polarized.run_self_consistent_soc_spin_polarized`.

    The weights may differ (see the module docstring; Fortran's reduced grid
    identifies ``k`` and ``-k`` here as for every calculation but a
    non-collinear one, ``irrbz.f90``).  The returned ``magnetic_moment`` is
    ``N_up - N_down`` from the converged spin densities.
    """
    from .single_point import refuse_hubbard_and_dispersion

    refuse_hubbard_and_dispersion(
        system, "run_self_consistent_soc_kpoints_spin_polarized", dispersion=False
    )
    settings = system.input.scf
    if not settings.spin_polarized:
        raise ValueError(
            "run_self_consistent_soc_kpoints_spin_polarized requires "
            "SCFSettings.spin_polarized=True"
        )
    if not settings.self_consistent_spin_orbit:
        raise ValueError(
            "run_self_consistent_soc_kpoints_spin_polarized requires "
            "SCFSettings.self_consistent_spin_orbit=True"
        )
    k_points, weighting = _validated_k_points(
        k_points, weights, "run_self_consistent_soc_kpoints_spin_polarized"
    )
    n_kpoints = k_points.shape[0]
    n_grid = system.grid.size

    number_of_states = _number_of_states(system)
    ionic_potential = system.ionic_potential

    timer = StageTimer()
    if initchrg_start_needed(system):
        # PARSEC_SPIN_START: PARSEC 1.5's per-species start (initchrg.f90), the
        # Hartree potential of the total starting density
        density_up, density_down = initchrg_spin_start(system)
        hartree_source = np.asarray(system.initial_density, dtype=np.float64)
    else:
        polarization = _weighted_initial_polarization(system)
        density_up = 0.5 * (1.0 + polarization) * system.initial_density
        density_down = 0.5 * (1.0 - polarization) * system.initial_density
        hartree_source = density_up + density_down
    if initial_potential is None and warm_start is None:
        with timer.stage("setup_potentials"):
            initial_hartree = system.solve_hartree(
                hartree_source, initial_potential=-ionic_potential
            )
            hartree_potential = initial_hartree.potential
            xc = system.evaluate_xc_spin_polarized(density_up, density_down)
        input_potential_up = ionic_potential + hartree_potential + xc.potential_up
        input_potential_down = ionic_potential + hartree_potential + xc.potential_down
    else:
        if warm_start is not None:
            # Andrew Grieder's ionic loops: the structure before
            hartree_potential = np.array(warm_start.hartree_potential, dtype=np.float64)
            input_potential_up, input_potential_down = (
                np.array(potential, dtype=np.float64) for potential in warm_start.input_potential
            )
        else:
            # Restart_Run from a spin-orbit parsec.dat: vold(:,1:2) of the file.
            hartree_potential = -np.asarray(ionic_potential, dtype=np.float64)
            input_potential_up = np.array(initial_potential[0], dtype=np.float64)
            input_potential_down = np.array(initial_potential[1], dtype=np.float64)

    dV = system.grid.volume_element

    def accumulate(task, vectors, occupations, xp=np):
        weighted = weighted_square_sum(vectors, occupations, xp)
        rows = weighted.shape[0] // 2
        weight_k = weighting.of_k(task)
        return {
            "up": (weight_k / dV) * weighted[:rows],
            "down": (weight_k / dV) * weighted[rows:],
        }

    if compute_forces and compute_forces != "fortran" and not weighting.uniform:
        raise NotImplementedError(
            "the nonlocal force of a spinor k-point run accumulated in the SCF step (compute_forces, Andrew "
            "Grieder's ionic loops) needs equal k-point weights"
        )
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    degree_schedule = LaterFilterDegree.for_loop(filter_degree, minimum_filter_degree)
    solver, extras = _spinor_solver(
        system,
        k_points,
        number_of_states,
        accumulate,
        weight=weighting.weight if weighting.uniform else 1.0,
        # (the terms of the Fortran-derived routines weight every k-point by its own weight, as its density)
        **({"k_weights": weighting.weights} if compute_forces == "fortran" and not weighting.uniform else {}),
        compute_forces=compute_forces,
        # the sectors about z of the magnetization (PARSEC_SOC_SPIN_KPOINT_SECTORS; None: the job of before)
        geometry=_sector_geometry(system, k_points, weighting, compute_forces, magnetic=True),
        levels=degree_schedule,
    )
    mixer = scheme_mixer(make_mixer(system.input.mixing), channels=2)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)

    pooled_eigenvalues = np.empty(0)
    pooled_occupations = np.empty(0)
    fermi_level = float("nan")
    energies = None
    converged = False
    density_up_out = density_up
    density_down_out = density_down

    with solver:
        import_subspaces(solver, warm_start)
        timer.lap()  # what came before the loop (potentials, solver start-up) is not part of iteration 1
        for iteration in range(1, settings.max_iterations + 1):
            effective_potential_avg = 0.5 * (input_potential_up + input_potential_down)
            xc_delta = 0.5 * (input_potential_up - input_potential_down)

            with timer.stage("diagonalization"):
                eigenvalues_by_k = solver.solve(
                    {"V": effective_potential_avg, "delta": xc_delta},
                    filter_degree,
                    diagonalization_tolerance if dynamic_tolerance else None,
                )
            residual_max = solver_residual_max(solver)

            # One Fermi level over every (k, spinor-state) eigenvalue; each holds
            # at most one electron per full-BZ sum, so degeneracy = weight.
            with timer.stage("density"):
                stacked = np.concatenate(eigenvalues_by_k)
                state_weights = (
                    None
                    if weighting.uniform
                    else weighting.state_weights(eigenvalues_by_k, range(n_kpoints))
                )
                stacked_occupations, fermi_level = weighting.occupy(
                    stacked,
                    system.electron_count,
                    settings.fermi_temperature_kelvin,
                    1.0,
                    state_weights,
                )
                pooled_eigenvalues = stacked
                pooled_occupations = stacked_occupations

                parts = solver.accumulate(split_pooled(stacked_occupations, eigenvalues_by_k))
                parts, symmetrization = _symmetrized(system, parts, True)
                density_up_out = parts["up"]
                density_down_out = parts["down"]
                density = density_up_out + density_down_out

            with timer.stage("hartree"):
                hartree = system.solve_hartree(density, initial_potential=hartree_potential)
                hartree_potential = hartree.potential
            with timer.stage("xc"):
                xc = system.evaluate_xc_spin_polarized(density_up_out, density_down_out)
                output_potential_up = ionic_potential + hartree_potential + xc.potential_up
                output_potential_down = ionic_potential + hartree_potential + xc.potential_down

            input_combined = np.concatenate([input_potential_up, input_potential_down])
            output_combined = np.concatenate([output_potential_up, output_potential_down])
            density_combined = np.concatenate([density_up_out, density_down_out])
            with timer.stage("mixing_energy"):
                metrics = spin_loop_residual_metrics(
                    input_combined,
                    output_combined,
                    density_combined,
                    system.grid.volume_element,
                    system.electron_count,
                )
                energy_occupations, band_energy_weight = weighting.band_energy_terms(
                    pooled_occupations, state_weights
                )
                energies = total_energy_no_degeneracy_spin_polarized(
                    pooled_eigenvalues,
                    energy_occupations,
                    density_up_out,
                    density_down_out,
                    input_potential_up,
                    input_potential_down,
                    ionic_potential,
                    hartree_potential,
                    xc.potential_up,
                    xc.potential_down,
                    xc.total_energy,
                    system.ion_ion_energy,
                    system.grid.volume_element,
                    alpha_z_energy=system.alpha_z_energy,
                    band_energy_weight=band_energy_weight,
                )

                mixed_combined = mixer.mix(input_combined, output_combined, iteration=iteration)
            lap = timer.lap()
            selected_residual = (
                metrics.plain if settings.use_plain_residual else metrics.weighted
            )
            if dynamic_tolerance:
                # parsec.F90:1302-1311 with this loop's SRE.
                diagonalization_tolerance = next_diagonalization_tolerance(
                    system.input.eigensolver, diagonalization_tolerance, metrics.tolerance_residuals
                )
            if callback is not None:
                callback(
                    SelfConsistentSOCIteration(
                        iteration=iteration,
                        # PARSEC_FILTER_DEGREE_STALL: the NOTE of a restoration (once)
                        filter_degree_note=degree_schedule.take_note() + mixer_note(mixer),
                        weighted_residual=metrics.weighted,
                        plain_residual=metrics.plain,
                        energies=energies,
                        eigenvalues=tuple(float(value) for value in eigenvalues_by_k[0]),
                        occupations=tuple(
                            float(value) for value in stacked_occupations[: eigenvalues_by_k[0].size]
                        ),
                        fermi_level=float(fermi_level),
                        eigen_residual_max=residual_max,
                        diagonalization_seconds=lap.get("diagonalization", 0.0),
                        total_seconds=sum(lap.values()),
                        density_symmetrization=symmetrization,
                        **(
                            {"next_eigensolver_tolerance": diagonalization_tolerance}
                            if dynamic_tolerance
                            else {}
                        ),
                    )
                )
            if iteration_state_callback is not None:
                iteration_state_callback(
                    SpinorIterationFields(
                        iteration=iteration,
                        eigenvalues=pooled_eigenvalues,
                        occupations=pooled_occupations,
                        spinors=None,
                        parsec_dat_fields={
                            "kind": 2,
                            "potentials": (mixed_combined[:n_grid], mixed_combined[n_grid:]),
                            "densities": (density_up_out, density_down_out),
                        },
                        k_points=k_points,
                        k_weights=_result_weights(weighting, n_kpoints),
                    )
                )
            last_input_potential = 0.5 * (input_potential_up + input_potential_down)
            input_potential_up = mixed_combined[:n_grid]
            input_potential_down = mixed_combined[n_grid:]
            # PARSEC_FILTER_DEGREE_STALL (SCF/filter_degree.py): the degree lowered near convergence, and the
            # starting degree back where the loop stalls after that
            filter_degree = degree_schedule.after_iteration(
                iteration, metrics.weighted, settings.approach_criterion, settings.degree_decrease_after
            )
            # PARSEC_FILTER_DEGREE_PLAN (Eigensolvers/filter_plan.py): the occupied level of every k-point
            degree_schedule.note_levels(pooled_eigenvalues, pooled_occupations)
            if selected_residual < settings.convergence_criterion:
                converged = True
                break

        from .single_point import dispersion_after_convergence, dispersion_wanted
        dispersion = None
        if dispersion_wanted(settings, converged):
            # efvdw.f90 after a converged loop: the TS correction of the density.
            dispersion, energies = dispersion_after_convergence(system, density_up_out + density_down_out, energies)
        if compute_forces:
            extras.set_occupations(split_pooled(pooled_occupations, eigenvalues_by_k))
        state_moments, nonlocal_forces = extras.collect(solver)
        subspaces = export_subspaces(solver)
        return SelfConsistentSOCResult(
            converged=converged,
            iterations=iteration,
            atoms=system.atoms,
            electron_count=system.electron_count,
            eigenvalues=pooled_eigenvalues,
            occupations=pooled_occupations,
            spinors=solver.vectors(0),
            fermi_level=fermi_level,
            density=density_up_out + density_down_out,
            energies=energies,
            magnetic_moment=float(
                system.grid.volume_element * np.sum(density_up_out - density_down_out)
            ),
            k_points=k_points,
            k_weights=_result_weights(weighting, n_kpoints),
            state_moments=state_moments,
            timings=solver_timings(timer, solver),
            scf_potentials={
                "effective_potential": 0.5 * (output_potential_up + output_potential_down),
                "xc_delta": 0.5 * (output_potential_up - output_potential_down),
            },
            # The channel averages the forces read (forcloc.f90 with nspin = 2).
            scf_input_potential=last_input_potential,
            scf_output_potential=0.5 * (output_potential_up + output_potential_down),
            xc_potential=0.5 * (xc.potential_up + xc.potential_down),
            k_spinors=(
                tuple(
                    kept_vectors(solver, task, "the spin-orbit forces")
                    for task in range(n_kpoints)
                )
                if keep_wavefunctions
                else None
            ),
            dispersion=dispersion,
            parsec_dat_fields={
                "kind": 2,
                "potentials": (
                    np.array(input_potential_up, dtype=np.float64),
                    np.array(input_potential_down, dtype=np.float64),
                ),
                "densities": (density_up_out, density_down_out),
            },
            # pot%vnew(:,1:2): where the next structure of an ionic loop starts.
            next_potential=(input_potential_up, input_potential_down),
            input_effective_potential=effective_potential_avg,
            output_effective_potential=0.5 * (output_potential_up + output_potential_down),
            nonlocal_forces=nonlocal_forces,
            next_effective_potential=(input_potential_up, input_potential_down),
            hartree_potential=hartree_potential,
            eigensolver_state=subspaces,
        )


__all__ = [
    "run_self_consistent_soc_kpoints",
    "run_self_consistent_soc_kpoints_spin_polarized",
]
