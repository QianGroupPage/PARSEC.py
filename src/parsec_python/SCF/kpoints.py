"""K-point-sampled periodic PARSEC-style SCF (real, spin-unpolarized).

The spin-unpolarized, non-SOC counterpart to :mod:`pbc` (Gamma-point-only)
for a Brillouin-zone sample built by
:func:`~parsec_python.Grid.kpoints.monkhorst_pack_grid`.  Each SCF iteration
diagonalizes one complex
:class:`~parsec_python.Hamiltonian.kpoint_operator.KPointKohnShamHamiltonian`
per k-point (built with that k-point's Bloch-phase-weighted nonlocal
projectors,
:func:`~parsec_python.V_ion.ionic_potential.build_nonlocal_projectors`'s
``k_point`` argument), pools every k-point's eigenvalues into *one* shared
Fermi-level bisection, and builds the density as the k-weighted sum of each
k-point's own density,

``rho(r) = sum_k w_k * (2/dV) * sum_n f_nk * |u_nk(r)|**2``.

Equal k-point weights (an unreduced uniform Monkhorst-Pack grid, see
:func:`~parsec_python.Grid.kpoints.monkhorst_pack_grid`) pool every level
into the scalar-``degeneracy``
:func:`~parsec_python.Occupations.fermi_dirac.fermi_occupations`
(``degeneracy = 2*weight``) and give ``Energy.total_energy`` the same
``band_energy_weight``, as this module always did.  Unequal weights
(Fortran's irreducible wedge,
:func:`~parsec_python.Grid.kpoints.irreducible_monkhorst_pack`, or a weighted
``Kpoint_List``) weight every level by its k-point (``flevel.f90``,
``newrho.F90``, ``totnrg.f90``; :mod:`~parsec_python.SCF.kpoint_weights`).

With ``Symmetrize_Charge_Density`` the prepared system carries the
space-group permutations of its grid (``density_symmetry``) and every new
density is averaged over them before the Hartree potential (``parsec.F90``
lines 1223-1232), which the density of an irreducible wedge needs.

Spin-orbit coupling lives in :mod:`~parsec_python.SCF.kpoints_soc`.
:func:`run_scf_kpoints_spin_polarized` adds collinear spin polarization
without spin-orbit: one Hamiltonian per (k-point, spin channel) -- sharing
each k-point's Bloch-phase nonlocal projectors, differing only in the spin
potential -- with every (k, spin) eigenvalue pooled into a single Fermi level.
"""

from __future__ import annotations

import time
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
from ..Energy import total_energy, total_energy_no_degeneracy_spin_polarized
from ..Occupations import fixed_occupations, spin_fixed_occupations
from ..Grid.point_group import symmetrize_density
from ..Hartree.variational import electrostatic_hartree
from ..Hamiltonian.kpoint_operator import KPointExchangeHamiltonian, KPointKohnShamHamiltonian
from ..Laplacian.finite_difference import bloch_laplacian_or_none
from ..Mixer import make_mixer, potential_residual_metrics, preconditioned_mixer
from ..Mixer.schemes import mixer_note, scheme_mixer
from ..Mixer.ldos_preconditioner import refresh_ldos
from ..SCF.pbc import PeriodicPreparedSinglePointSystem
from ..SCF.spin_polarized import (
    _number_of_states_per_channel,
    _weighted_initial_polarization,
    initchrg_spin_start,
    initchrg_start_needed,
    spin_start_setting,
)
from ..Forces.nonlocal_force import bloch_projector_gradients, build_periodic_projector_gradients, nonlocal_forces
from ..V_ion import build_nonlocal_projectors
from .kpoint_hubbard import KPointHubbard, SectorHubbardPart, kpoint_backend
from .single_point import (
    LEVEL_PASSES,
    IterationChannelFields,
    SCFIterationFields,
    dispersion_after_convergence,
    dispersion_wanted,
    first_diagonalization_tolerance,
    hubbard_iteration_record,
    loop_criterion,
    next_diagonalization_tolerance,
    warm_start_mixer,
)
from .kpoint_solver import (
    KPointJob,
    kept_vectors,
    make_kpoint_solver,
    split_pooled,
    whole_orbitals,
)
from .kpoint_weights import validated_kpoint_weights
from .meta_gga_periodic import bloch_orbital_fields, kpoint_meta_gga_loop, symmetrized_gradient, symmetrized_tau
from .kpoints_soc import _eigval_settings
from .orbital_density import weighted_square_sum
from .stage_timer import StageTimer, solver_residual_max
from .filter_degree import LaterFilterDegree, approach_criterion_setting, approach_factor
from ..models import (
    RunTimings,
    SCFIteration,
    SinglePointResult,
    SpinPolarizedSCFIteration,
    SpinPolarizedSinglePointResult,
)


def level_tolerance_of(warm_start) -> float | None:
    """The tolerance of the refined levels a warm start asks for (``None`` without)."""
    return getattr(warm_start, "level_tolerance", None)


def _sectors_take_levels(warm_start) -> bool:
    """Whether a loop may take the sectors of its k-points as far as its refined levels go: a loop without them, or
    one with them under ``PARSEC_KPOINT_SECTOR_LEVELS=auto`` (the default since 2026-11-19; the switch is read only for
    such a loop, the last inner loop of the Fock loop of a hybrid)."""

    if level_tolerance_of(warm_start) is None:
        return True
    from ..acceleration.SCF.kpoint_sectors import sector_levels_setting

    return sector_levels_setting() == "auto"


def _sectors_take_hubbard(hubbard, *, spin: bool) -> bool:
    """Whether a loop with LDA+U (``hubbard`` not ``None``) may take the sectors of its k-points
    (``PARSEC_KPOINT_SECTOR_LDAU``: ``on``, the default, unpolarized loops, ``spin`` collinear-spin loops too); a loop without
    LDA+U may (the switch is read only for a loop with it)."""

    if hubbard is None:
        return True
    from ..acceleration.SCF.kpoint_sectors import kpoint_sector_ldau_setting

    value = kpoint_sector_ldau_setting()
    return value == "spin" or (value == "on" and not spin)


def _sectors_take_meta(meta) -> bool:
    """Whether a meta-GGA loop (``meta`` not ``None``) may take the sectors of its k-points
    (``PARSEC_KPOINT_SECTOR_META_GGA``, ``auto`` by default: the orbital term and ``tau`` reduced to the sectors); a loop
    of another functional may (the switch is read only for a meta-GGA)."""

    if meta is None:
        return True
    from ..acceleration.Hamiltonian.sector_bloch_meta_gga import kpoint_sector_meta_gga_setting

    return kpoint_sector_meta_gga_setting() == "auto"


def _fock_loops_guarded() -> bool:
    """``PARSEC_KPOINT_SECTOR_GUARD_FOCK=auto`` (the default since 2026-11-19): the inner loops of the Fock loop of a
    spin-polarized hybrid in the sectors of its k-points run tests 2 and 3 of the guard at their end."""

    from ..acceleration.SCF.kpoint_sectors import sector_guard_fock_setting

    return sector_guard_fock_setting() == "auto"
class _ProjectorColumns:
    """The columns of some atoms of a nonlocal projector operator (what the force contractions read of it)."""

    def __init__(self, projectors, labels, signs) -> None:
        self.projectors = projectors
        self.labels = labels
        self.signs = signs


def _number_of_states(system: PeriodicPreparedSinglePointSystem) -> int:
    requested = system.input.scf.number_of_states
    if requested is None:
        requested = int(np.ceil(0.5 * system.electron_count)) + 6
    requested = int(requested)
    if requested + system.input.eigensolver.subspace_buffer >= system.grid.size:
        raise ValueError("the grid is too small for the requested states and eigensolver buffer")
    return requested


def _run_timings(system, timer: StageTimer, solver, started: float, levels: dict | None = None) -> RunTimings:
    """Stage table of a k-point SCF: the driver's stages plus what the solver measured inside.

    ``levels``: the level passes of a loop with ``level_tolerance`` (``level_passes``, ``level_seconds``,
    ``level_change``), added to the detail.
    """
    seconds = timer.seconds
    detail = {"solver_setup": seconds.get("solver_setup", 0.0)}
    if levels:
        detail.update({name: float(value) for name, value in levels.items()})
    workers = getattr(solver, "n_workers", None)
    if workers is not None:
        detail["workers"] = float(workers)
    stats = getattr(solver, "stats", None)
    if stats is not None:
        for name, value in stats().items():
            detail[name] = float(value)
    # the cell group of the k-point sectors and its tolerance, or why there are none (the accelerated solvers,
    # acceleration/SCF/kpoint_parallel.make_solver): parsec.out at every Output_Level, as the symmetry_detection of
    # the Gamma route
    notes = {}
    detection = getattr(solver, "kpoint_symmetry_detection", None)
    if isinstance(detection, str) and detection:
        notes["kpoint_symmetry_detection"] = detection
    return RunTimings(
        preparation=system.timings,
        initial_hartree_seconds=seconds.get("initial_hartree", 0.0),
        initial_xc_seconds=seconds.get("initial_xc", 0.0),
        diagonalization_seconds=seconds.get("diagonalization", 0.0),
        occupations_density_seconds=seconds.get("density", 0.0),
        hartree_seconds=seconds.get("hartree", 0.0),
        xc_seconds=seconds.get("xc", 0.0),
        mixing_energy_seconds=seconds.get("mixing_energy", 0.0),
        total_seconds=time.perf_counter() - started,
        detail=detail,
        notes=notes,
    )


def _needs_projectors(projector_cache: dict, k_index: int, solver) -> bool:
    """Whether the Bloch projectors of k-point ``k_index`` are built now.

    Where they are missing from ``projector_cache``; on the MPI k-point pools where they are missing on some rank of
    the pool (``solver.pool_any``), as the pool builds them together (``solver.projector_builder`` is collective
    over it) and a cache that outlived an earlier plan of pools (the retry of the symmetry guard, a new inner solver
    of the sectors after a regrowth, the next loop of a hybrid) holds different k-points on its ranks.
    """

    missing = k_index not in projector_cache
    pool_any = getattr(solver, "pool_any", None)
    return missing if pool_any is None else bool(pool_any(missing))


def _check_fixed_occupations(settings, n_kpoints: int) -> None:
    """Refuse the occupations of ``occup.in`` (a negative ``Fermi_Temp``) with more than one k-point.

    ``occup.in`` lists one occupation per state in order of energy; with one
    k-point (the Gamma point as a 1x1x1 mesh) the loops give them as the
    cluster and Gamma-point loops do, with several there is no such order.
    """

    if settings.fixed_occupations is not None and n_kpoints != 1:
        raise NotImplementedError(
            "the occupations of occup.in (a negative Fermi_Temp) are defined for one k-point; "
            f"this k-point loop has {n_kpoints}"
        )


def _refined_levels(solver, potentials: dict, filter_degree: int, tolerance, eigenvalues_by_task, level_tolerance: float):
    """More solves of every task with the same potentials, until no level moves by more than ``level_tolerance`` (Ry).

    The k-point counterpart of :func:`parsec_python.SCF.single_point.refine_levels` (``LEVEL_PASSES`` at most).
    Returns the eigenvalues by task and ``{"level_passes", "level_seconds", "level_change"}``.
    """

    started = time.perf_counter()
    previous = [np.asarray(values, dtype=np.float64) for values in eigenvalues_by_task]
    passes = 0
    change = float("inf")
    while passes < LEVEL_PASSES:
        current = [np.asarray(values, dtype=np.float64) for values in solver.solve(potentials, filter_degree, tolerance)]
        passes += 1
        change = max(
            (
                float(np.max(np.abs(new - old), initial=0.0)) if new.shape == old.shape else float("inf")
                for new, old in zip(current, previous)
            ),
            default=0.0,
        )
        previous = current
        if change < level_tolerance:
            break
    return previous, {
        "level_passes": float(passes),
        "level_seconds": float(time.perf_counter() - started),
        "level_change": float(change),
    }


def run_scf_kpoints(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    weights: np.ndarray,
    *,
    callback: Callable[[SCFIteration], None] | None = None,
    initial_potential: np.ndarray | None = None,
    keep_wavefunctions: bool = False,
    iteration_state_callback: Callable[[SCFIterationFields], None] | None = None,
    compute_forces: bool = False,
    warm_start=None,
    convergence_criterion: float | None = None,
    exchange_term=None,
    mixer_factory: Callable | None = None,
    keep_states: bool = False,
    keep_vectors: Callable | None = None,
    backend: str | None = None,
    projector_cache: dict | None = None,
    meta_gga_start=None,
) -> SinglePointResult:
    """Run k-point-sampled periodic SCF on an already-prepared system.

    ``weights`` are the normalized k-point weights, equal or not (see the
    module docstring).  ``initial_potential`` is
    the local potential of the first iteration (Ry; ``Restart_Run``, see
    :mod:`parsec_python.SCF.restart`, or the warm start of an ionic step)
    in place of the one of the initial density.  ``keep_wavefunctions``
    returns the final Bloch factors of every k-point and the input potential
    of the last iteration (``k_wavefunctions``, ``scf_input_potential``), which
    the Ylm-projected DOS and the forces of
    :mod:`parsec_python.Forces.periodic` need; nothing else changes.
    ``iteration_state_callback`` receives the fields of every finished
    iteration (``Save_Intermediate_Charge_Density`` /
    ``Save_Intermediate_Eigenvalues``, parsec.F90:1381-1402: PARSEC writes
    ``parsec.dat`` and ``eigen.dat`` after every SCF iteration); it observes
    only.

    ``warm_start`` (:class:`~parsec_python.SCF.single_point.SCFWarmStart`) continues from the loop of the previous
    structure of a relaxation or a dynamics run: its input potential, the starting vector of the first Poisson solve and,
    with the atomic extrapolation, the Hartree and exchange-correlation potentials of the guessed density.  The k-point
    eigenproblems start cold (the saved eigensubspaces of the previous structure are not carried over).
    ``convergence_criterion`` replaces the ``Convergence_Criterion`` of the input for this loop (Ry).

    ``compute_forces`` also returns the nonlocal force (``result.nonlocal_forces``): the eigenvectors of a k-point
    run are not kept, so after the last SCF step each k-point's contribution
    ``4 w_k sum_n f_nk sum_q s_q Re[conj(<beta_q|u_nk>) <grad beta_q|u_nk>]`` is computed from them and summed.
    (``warm_start``, ``convergence_criterion`` and ``compute_forces`` are Andrew Grieder's ionic loops;
    ``initial_potential`` and ``keep_wavefunctions`` those of the Fortran-derived routines.)  ``compute_forces="fortran"``
    sums instead the nonlocal force of the Fortran-derived routines
    (:class:`parsec_python.Forces.periodic.KPointNonlocalForceTerms`), which their forces take where the result keeps
    no orbitals, and keeps the input potential of the last step (``scf_input_potential``): their ionic loops on the
    MPI k-point pools, which gather no orbitals.

    The inner loops of the Fock loop of a hybrid functional
    (:mod:`parsec_python.SCF.hybrid_periodic`) add: ``exchange_term``, the fixed
    exact-exchange operator of the loop (``exchange_term.operator(0, k)`` joins the
    Hamiltonian of k-point ``k``, :class:`~parsec_python.Hamiltonian.kpoint_operator.KPointExchangeHamiltonian`;
    ``exchange_term.task_cross`` gives each k-point's share of ``E_x(P, P0)`` where its orbitals are, and
    ``exchange_term.energies_from_cross`` the energies of the iteration); the warm start of
    :class:`~parsec_python.SCF.single_point.SCFWarmStart` with ``eigensolver_state`` (the Ritz states by k-point,
    imported into the solver), ``mixer``, ``relative_criterion`` and ``level_tolerance`` (one more iteration on the
    same ``V_in`` after convergence, its eigenproblems solved until no level moves by more than that);
    ``mixer_factory`` (the mixer of a loop without a carried one); ``keep_states`` (the Ritz states of the last
    iteration in ``result.eigensolver_state``); ``keep_vectors(solver, task)`` (what ``k_wavefunctions`` holds,
    host copies by default); ``backend`` (the k-point backend, :func:`~parsec_python.SCF.kpoint_solver.make_kpoint_solver`,
    ``"cpu"`` for the host exchange operator; ``None`` the default); ``projector_cache`` (a dict by k-point
    index that keeps the Bloch-phase projectors for the next loop of the same structure).  Without them the loop is the one above.

    A meta-GGA (``SCFSettings.is_meta_gga``) runs the loop of :mod:`parsec_python.SCF.meta_gga`: the k-point sum
    ``tau = sum_k w_k (1/h^3) sum_n f_nk |(G + ik) u_nk|^2`` is formed where the orbitals are (one more field of the
    job's ``accumulate``), each Bloch Hamiltonian holds ``(G + ik)^H diag(vtau_in) (G + ik)``, and ``(V, vtau)`` are
    mixed together; ``meta_gga_start`` (an object with ``kinetic_potential`` and, in the orbital form of the density
    gradient, ``gradient_flux``, such as the :class:`~parsec_python.SCF.single_point.SCFWarmStart` of a move) holds the
    ``vtau`` and ``W`` that go with ``initial_potential`` (the ionic loop of the Fortran-derived routines;
    ``warm_start`` otherwise).
    """
    settings = system.input.scf
    weights = np.asarray(weights, dtype=float)
    k_points, weighting = validated_kpoint_weights(k_points, weights, "run_scf_kpoints")
    n_kpoints = k_points.shape[0]
    _check_fixed_occupations(settings, n_kpoints)
    density_symmetry = getattr(system, "density_symmetry", None)
    # LDA+U with Bloch projectors (SCF/kpoint_hubbard.py); None without it.
    hubbard = KPointHubbard.for_system(system, k_points)
    # A meta-GGA: tau of the Bloch factors, vtau in every Hamiltonian (SCF/meta_gga_periodic.py).
    meta = kpoint_meta_gga_loop(
        system, channels=1, warm_start=warm_start if meta_gga_start is None else meta_gga_start
    )

    number_of_states = _number_of_states(system)
    ionic_potential = system.ionic_potential
    lattice_vectors = system.input.periodic_cell.lattice_vectors
    cell_atoms = system.cell_atoms  # the atoms folded into the cell: the image sums assume them inside
    criterion = settings.convergence_criterion if convergence_criterion is None else float(convergence_criterion)

    started = time.perf_counter()
    timer = StageTimer()
    density = system.initial_density
    if initial_potential is None and warm_start is None:
        with timer.stage("initial_hartree"):
            initial_hartree = system.solve_hartree(density, initial_potential=-ionic_potential)
        hartree_potential = initial_hartree.potential
        with timer.stage("initial_xc"):
            xc = system.evaluate_xc(density) if meta is None else meta.start_xc(density)
        input_potential = ionic_potential + hartree_potential + xc.potential
    elif warm_start is None:
        # restart_run.F90: the stored potential, no Hartree or XC evaluation
        # before the first eigenproblem; -V_ion starts the first Poisson solve.
        hartree_potential = -np.asarray(ionic_potential, dtype=np.float64)
        input_potential = np.array(initial_potential, dtype=np.float64)
        if input_potential.shape != np.shape(ionic_potential):
            raise ValueError("initial_potential must hold one value per grid point")
    else:
        # the structure before the move supplies the first input potential and the starting vector of the first
        # Poisson solve; no density is needed before the first eigensolve
        hartree_potential = np.array(warm_start.hartree_potential, dtype=np.float64)
        input_potential = np.array(warm_start.input_potential, dtype=np.float64)
        if warm_start.density_guess is not None:
            # atomic extrapolation: the Hartree and exchange-correlation potentials of the guessed density replace
            # those of the last output density
            guess = np.array(warm_start.density_guess, dtype=np.float64)
            with timer.stage("initial_hartree"):
                hartree_potential = system.solve_hartree(guess, initial_potential=hartree_potential).potential
            with timer.stage("initial_xc"):
                moved_xc = system.evaluate_xc(guess)
            input_potential = (
                input_potential
                + (hartree_potential + moved_xc.potential)
                - np.array(warm_start.hxc_reference, dtype=np.float64)
            )

    # Bloch-phase projectors depend only on geometry and k: built once per k-point
    # (in the worker that owns it) and reused by every SCF step; a caller's
    # ``projector_cache`` (by k-point index) keeps them for its next loops of the
    # same structure (the loops of a hybrid's Fock loop).
    projector_cache: dict[int, object] = {} if projector_cache is None else projector_cache
    # sum_c k_c G_c of each k-point, built where the task is solved and only if read (not by a device kernel)
    k_gradients: dict[int, dict] = {}
    # the Bloch Laplacian of each k-point under PARSEC_KPOINT_KINETIC=bloch (Laplacian.finite_difference)
    bloch_laplacians: dict[int, object] = {}
    # the k-point solver, once made: the MPI k-point pools build a k-point's projectors with the atoms dealt
    # over the ranks of the pool (solver.projector_builder, the same matrix)
    owner: dict = {}

    def make_hamiltonian(task, potentials):
        if _needs_projectors(projector_cache, task, owner.get("solver")):
            projector_cache[task] = getattr(owner.get("solver"), "projector_builder", build_nonlocal_projectors)(
                system.grid,
                cell_atoms,
                system.pseudopotentials,
                system.input.pseudopotentials,
                lattice_vectors,
                k_point=k_points[task],
                periodic_dimensions=system.input.periodic_cell.dimensions,
            )
        base = KPointKohnShamHamiltonian(
            system.negative_laplacian,
            system.gradient,
            potentials["V"],
            projector_cache[task],
            k_points[task],
            kinetic_potential=potentials.get("vtau"),
            gradient_flux=potentials.get("gradient_flux"),
            k_gradient_cache=k_gradients.setdefault(task, {}),
            # PARSEC_KPOINT_KINETIC=bloch: the Bloch block of the finite-difference Laplacian
            bloch_laplacian=bloch_laplacian_or_none(
                system.grid, k_points[task], bloch_laplacians, task, meta_gga=potentials.get("vtau") is not None
            ),
        )
        if exchange_term is not None:
            # A hybrid functional: a_x V_ACE of this k-point (built where the worker solves it).
            operator = exchange_term.operator(0, task)
            return base if operator is None else KPointExchangeHamiltonian(base, operator)
        if hubbard is None:
            return base
        return hubbard.hamiltonian(base, task, potentials.get("hubbard"))

    def density_part(task, vectors, occupations, xp=np):
        # rho(r) = sum_k w_k*(2/dV)*sum_n f_nk*|u_nk(r)|**2.  u_nk is complex
        # even though the resulting density is real.
        return {
            "density": (weighting.of_k(task) * 2.0 / system.grid.volume_element)
            * weighted_square_sum(vectors, occupations, xp)
        }

    def accumulate(task, vectors, occupations, xp=np):
        parts = density_part(task, vectors, occupations, xp)
        if exchange_term is not None:
            # (s/2) w_k sum_n f_nk <u_nk|V_ACE|u_nk>: this k-point's share of E_x(P, P0).
            parts["exchange_cross"] = exchange_term.task_cross(
                0, task, vectors, occupations, weighting.of_k(task), xp
            )
        if meta is not None:
            # w_k (1/h^3) sum_n f_nk |(G + ik) u_nk|^2 (and g of the orbital form), where the orbitals are.
            fields = bloch_orbital_fields(
                system, k_points[task], vectors, occupations, weighting.of_k(task), 2.0, xp,
                with_gradient=meta.orbital_gradient,
            )
            parts["tau"] = fields["tau"]
            if meta.orbital_gradient:
                parts["tau_gradient"] = fields["gradient"]
        if hubbard is not None:
            # calcden.f90z with the Bloch phases: w_k sum_n f_nk <phi|u><u|phi>,
            # where the worker keeps the orbitals (xp).
            parts["hubbard"] = hubbard.occupation(
                task, vectors, occupations, weighting.of_k(task), xp=xp
            )
        return parts

    # Occupations of the last SCF step by k-point, set before the force pass (the job's ``extras`` sees only vectors).
    final_occupations: dict[int, np.ndarray] = {}
    # What one force pass computes once per k-point (the projector gradients, and their device matrices by device):
    # the solvers may call the force of a k-point for several blocks of its states (the ranks of an MPI pool, the
    # sectors of the k-point).  Cleared after the pass.
    force_cache: dict = {}

    def nonlocal_force_parts(task, atoms=None):
        """``(operator, gradients, weight, occupations, atom count)`` of the nonlocal force of task ``task``: the
        projectors and their gradients of the atoms ``atoms`` (every atom where None), the weight of its k-point and the
        occupations of its states (those of the last SCF step).  The worker processes of the k-point sectors
        (acceleration/SCF/kpoint_processes.py) form the forces of their orbitals from them, as
        :func:`kpoint_nonlocal_force` does."""

        # ``atoms``: the forces of these atoms only (the others zero), from their projectors and gradients alone: the
        # representative atoms of the orbits of the little group of a k-point in sectors (kpoint_sectors.py, which
        # turns them onto the other atoms of their orbits); None: every atom
        if task not in projector_cache:
            make_hamiltonian(task, {"V": ionic_potential})
        chosen = None if atoms is None else tuple(int(atom) for atom in atoms)
        gradients = force_cache.get(("gradients", task, chosen))
        if gradients is None:
            if chosen is None:
                # (on the confined grid of a wire or slab: the images of its periodic directions, as the projectors)
                gradients = bloch_projector_gradients(
                    system.grid,
                    cell_atoms,
                    system.pseudopotentials,
                    system.input.pseudopotentials,
                    lattice_vectors,
                    k_points[task],
                )
            else:
                # the columns of those atoms of the whole build, bit for bit (a bulk cell: the sectors take no other)
                gradients = build_periodic_projector_gradients(
                    system.grid,
                    cell_atoms,
                    system.pseudopotentials,
                    system.input.pseudopotentials,
                    lattice_vectors,
                    k_points[task],
                    atom_indices=chosen,
                )
            force_cache[("gradients", task, chosen)] = gradients
        operator = projector_cache[task]
        if chosen is not None:
            found = force_cache.get(("operator", task, chosen))
            if found is None:
                wanted = set(chosen)
                kept = np.fromiter(
                    (index for index, label in enumerate(operator.labels) if int(label[0]) in wanted), dtype=np.int64
                )
                found = force_cache[("operator", task, chosen)] = _ProjectorColumns(
                    projectors=operator.projectors.tocsc()[:, kept],
                    labels=tuple(operator.labels[int(index)] for index in kept),
                    signs=np.asarray(operator.signs)[kept],
                )
            operator = found
        return operator, gradients, weighting.of_k(task), final_occupations[task], len(cell_atoms)

    def kpoint_nonlocal_force(task, vectors, xp=np, columns=None, atoms=None):
        operator, gradients, weight, occupations, atom_count = nonlocal_force_parts(task, atoms)
        chosen = None if atoms is None else tuple(int(atom) for atom in atoms)
        # ``columns``: the states of the task these columns are (all of them, in order, where None)
        occupations = occupations if columns is None else occupations[np.asarray(columns)]
        if xp is not np and not isinstance(vectors, np.ndarray):
            # the orbitals of a device stay there: the overlaps are formed on it (the acceleration package, which
            # supplied the device array, supplies the contraction)
            from ..acceleration.Forces.kpoint_nonlocal_device import device_nonlocal_forces, prepare_device_nonlocal

            key = ("device", task, int(vectors.device.id), chosen)
            prepared = force_cache.get(key)
            if prepared is None:
                prepared = force_cache[key] = prepare_device_nonlocal(xp, operator, gradients)
            return device_nonlocal_forces(
                xp,
                operator,
                gradients,
                vectors,
                weight * occupations,
                atom_count,
                prepared=prepared,
            )
        return nonlocal_forces(
            operator,
            gradients,
            np.asarray(vectors),
            weight * occupations,
            atom_count,
        )

    # What a solver that splits the k-points into the sectors of their little groups needs
    # (acceleration/SCF/kpoint_sectors.py): a loop without fixed occupations, with LDA+U under
    # PARSEC_KPOINT_SECTOR_LDAU=on (the default; its projectors reduced to the rows of each sector), with a meta-GGA under
    # PARSEC_KPOINT_SECTOR_META_GGA=auto (the default; its orbital term and tau reduced to the sectors,
    # acceleration/Hamiltonian/sector_bloch_meta_gga.py), and with refined levels only under
    # PARSEC_KPOINT_SECTOR_LEVELS=auto (the forces, kept orbitals and states and the exchange of a hybrid go through
    # its orbitals on the whole grid; the level passes solve the sectors, which hold the levels of the k-point).
    sector_geometry = None
    if (
        _sectors_take_hubbard(hubbard, spin=False)
        and _sectors_take_meta(meta)
        and settings.fixed_occupations is None
        and _sectors_take_levels(warm_start)
    ):
        sector_geometry = {
            "grid": system.grid,
            "atoms": tuple(cell_atoms),
            "k_points": np.asarray(k_points, dtype=np.float64),
            "weights": np.asarray([weighting.of_k(task) for task in range(n_kpoints)], dtype=np.float64),
            "lattice": np.asarray(lattice_vectors, dtype=np.float64),
            "density_symmetry": density_symmetry,
            # the sectors of the k-points and their static operators, kept for the next loops of this structure
            "cache": projector_cache,
            # the density alone (the sectors sum the exchange energy of a hybrid from its reduction to them)
            "density_part": density_part,
            "exchange_cross_scale": None
            if exchange_term is None
            else (lambda task: 0.5 * float(exchange_term.spin_weight) * weighting.of_k(task)),
            # the nonlocal force takes ``atoms=`` (those of some orbits only, turned onto the others by the sectors);
            # not that of the Fortran-derived routines (compute_forces "fortran"), which takes every atom
            "force_atoms": compute_forces != "fortran",
            # what the nonlocal force reads, for the worker processes of the sectors (kpoint_nonlocal_force)
            "force_parts": nonlocal_force_parts if compute_forces and compute_forces != "fortran" else None,
        }
        if meta is not None:
            # tau = w_k (2/2h^3) sum_n f_n |(G + ik) u_n|^2 (and g of the orbital form) of the states of a sector
            sector_geometry["meta_fields"] = lambda task: (
                weighting.of_k(task) * 0.5 * 2.0 / float(system.grid.volume_element),
                "tau",
                "tau_gradient" if meta.orbital_gradient else None,
            )
            # the first derivatives of the Bloch Hamiltonians (G of (G + ik))
            sector_geometry["meta_derivatives"] = tuple(system.gradient)
        if hubbard is not None:
            # the occupation matrices of the states of a sector, with the LDA+U projectors reduced to its rows
            sector_geometry["hubbard_part"] = SectorHubbardPart(hubbard, lambda task: ("hubbard", weighting.of_k(task)))
            sector_geometry["hubbard_projectors"] = hubbard.projectors
    # compute_forces "fortran": the nonlocal force of the Fortran-derived routines (Forces/periodic.py), summed by
    # columns on a solver that keeps no orbitals (the MPI k-point pools)
    force_terms = None
    if compute_forces == "fortran":
        from ..Forces.periodic import KPointNonlocalForceTerms

        force_terms = KPointNonlocalForceTerms(system, k_points, weights, degeneracy=2.0)
    with timer.stage("solver_setup"):
        solver = make_kpoint_solver(
            KPointJob(
                n_kpoints,
                number_of_states,
                lambda degree, tolerance=None: _eigval_settings(
                    system, degree, tolerance, occupied_level=degree_schedule.occupied_level
                ),
                make_hamiltonian,
                accumulate,
                extras=(force_terms or kpoint_nonlocal_force) if compute_forces else None,
                geometry=sector_geometry,
                extras_by_columns=bool(compute_forces),
            ),
            problem_size=system.grid.size,
            backend=kpoint_backend(system) if backend is None else backend,
        )
    owner["solver"] = solver
    if compute_forces and type(solver).__name__ == "MPIKPointSolver":
        raise NotImplementedError(
            "the nonlocal force of the row-distributed MPI k-point solver is not implemented: its extras are "
            "sums over row blocks, which does not apply to a product of overlaps"
        )
    build_mixer = mixer_factory or make_mixer
    # Mixing_Preconditioner: kerker wraps the mixer (Mixer.preconditioner).
    mixer = warm_start_mixer(
        warm_start,
        (lambda: preconditioned_mixer(build_mixer(system.input.mixing), system))
        if meta is None
        else (lambda: meta.mixer(build_mixer, system.input.mixing)),
    )
    # A Fock loop's inner loop: the Ritz states of the loop before, by k-point.
    carried_states = getattr(warm_start, "eigensolver_state", None)
    level_tolerance = getattr(warm_start, "level_tolerance", None)
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    degree_schedule = LaterFilterDegree.for_loop(filter_degree, minimum_filter_degree)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)

    nonlocal_force = None
    pooled_eigenvalues = np.empty(0)
    pooled_occupations = np.empty(0)
    fermi_level = float("nan")
    energies = None
    converged = False
    history: list[SCFIteration] = []
    hubbard_state = None
    hubbard_occupations = None
    refining = False
    levels: dict = {}
    first_residual = None

    with solver:
        if isinstance(carried_states, dict) and carried_states:
            solver.import_states(carried_states)
        timer.lap()  # what came before the loop (potentials, solver start-up) is not part of iteration 1
        for iteration in range(1, settings.max_iterations + 1 + int(level_tolerance is not None)):
            if iteration > settings.max_iterations and not refining:
                break
            eigval_settings = _eigval_settings(system, filter_degree, occupied_level=degree_schedule.occupied_level)

            solve_potentials = {"V": input_potential}
            if meta is not None and meta.kinetic_potential(0) is not None:
                solve_potentials["vtau"] = meta.kinetic_potential(0)
                solve_potentials.update(meta.flux_keywords(0))
            if hubbard is not None:
                if iteration > 1:
                    # calcden.f90z: D from the orbitals of the iteration before.
                    hubbard_state = hubbard.terms([hubbard_occupations])
                if hubbard_state is not None:
                    solve_potentials["hubbard"] = hubbard_state.potentials[0]
            with timer.stage("diagonalization"):
                if refining:
                    # The loop converged at the iteration before: the same H[V_in] until no level moves by more
                    # than level_tolerance (SCFWarmStart.level_tolerance).
                    eigenvalues_by_k, levels = _refined_levels(
                        solver,
                        solve_potentials,
                        filter_degree,
                        diagonalization_tolerance if dynamic_tolerance else None,
                        eigenvalues_by_k,
                        float(level_tolerance),
                    )
                else:
                    eigenvalues_by_k = solver.solve(
                        solve_potentials,
                        filter_degree,
                        diagonalization_tolerance if dynamic_tolerance else None,
                    )
            residual_max = solver_residual_max(solver)

            # Pool every k-point's eigenvalues into one shared Fermi-level
            # bisection (flevel.f90): every pooled entry is one (k,n) level
            # holding up to 2*w_k electrons after summing over the full BZ
            # (degeneracy=2*weight at equal weights).
            with timer.stage("density"):
                stacked = np.concatenate(eigenvalues_by_k)
                state_weights = (
                    None
                    if weighting.uniform
                    else weighting.state_weights(eigenvalues_by_k, range(n_kpoints))
                )
                if settings.fixed_occupations is not None:
                    # occup.in at the one k-point of the loop (_check_fixed_occupations)
                    fixed = fixed_occupations(stacked, system.electron_count, settings.fixed_occupations)
                    stacked_occupations, fermi_level = np.asarray(fixed.occupations, dtype=float), fixed.fermi_level
                else:
                    stacked_occupations, fermi_level = weighting.occupy(
                        stacked,
                        system.electron_count,
                        settings.fermi_temperature_kelvin,
                        2.0,
                        state_weights,
                    )
                pooled_eigenvalues = stacked
                pooled_occupations = stacked_occupations

                accumulated = solver.accumulate(
                    split_pooled(stacked_occupations, eigenvalues_by_k)
                )
                density = accumulated["density"]
                tau = None if meta is None else symmetrized_tau(
                    accumulated["tau"], density_symmetry, system.grid.volume_element
                )
                if meta is not None and meta.orbital_gradient:
                    meta.gradients[0] = tuple(
                        symmetrized_gradient(accumulated["tau_gradient"], density_symmetry, lattice_vectors)
                    )
                if hubbard is not None:
                    hubbard_occupations = accumulated["hubbard"]
                symmetrization = ()
                if density_symmetry is not None:
                    # Symmetrize_Charge_Density: symm_scalar after newrho (on the device of a solver that
                    # offers it, the same average bit for bit: the MPI k-point pools).
                    density, report = getattr(solver, "density_symmetrizer", symmetrize_density)(
                        density, density_symmetry, system.grid.volume_element
                    )
                    symmetrization = (report,)
                if not refining:
                    # Mixing_Preconditioner: ldos (Mixer/ldos_preconditioner.py): the LDOS at the Fermi level, the
                    # density of the levels of every k-point with the LDOS weights in place of the occupations.
                    def ldos_fields(target):
                        ldos_weights = target.state_weights(stacked, fermi_level, state_weights)
                        if ldos_weights is None:
                            return [None]
                        field = solver.accumulate(split_pooled(ldos_weights, eigenvalues_by_k))["density"]
                        if density_symmetry is not None:
                            # (the levels of the irreducible k-points: the group average, as for the density)
                            field, _ = getattr(solver, "density_symmetrizer", symmetrize_density)(
                                field, density_symmetry, system.grid.volume_element
                            )
                        return [field]

                    refresh_ldos(mixer, ldos_fields)

            with timer.stage("hartree"):
                hartree = system.solve_hartree(density, initial_potential=hartree_potential)
            hartree_potential = hartree.potential
            with timer.stage("xc"):
                xc = (
                    system.evaluate_xc(density)
                    if meta is None
                    else system.evaluate_xc(density, tau=tau, **meta.gradient_keywords(0))
                )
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
                energies = total_energy(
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
                    # totnrg.f90 adds etot_plusu, zero before the first calcden.
                    **(
                        {}
                        if hubbard is None
                        else {
                            "hubbard_energy": 0.0
                            if hubbard_state is None
                            else hubbard_state.energy
                        }
                    ),
                )
                if meta is not None:
                    # The band energy holds 2 h^3 sum vtau_in tau of the orbital term.
                    energies = meta.energies(energies, (tau,), getattr(xc, "fermi_hole_clamped", 0), xc=xc)
                if exchange_term is not None:
                    # The operator's part of the band energy removed, the linearized exact exchange added.
                    energies = exchange_term.energies_from_cross(
                        energies, float(np.sum(accumulated["exchange_cross"]))
                    )

                if meta is not None:
                    mixed_potential = meta.mix(
                        mixer,
                        [input_potential],
                        [output_potential],
                        [xc.kinetic_potential],
                        iteration=iteration,
                        densities=[density],
                    )[0]
                else:
                    mixed_potential = mixer.mix(
                        input_potential, output_potential, iteration=iteration
                    )
            lap = timer.lap()
            selected_residual = (
                metrics.plain if settings.use_plain_residual else metrics.weighted
            )
            if dynamic_tolerance:
                # parsec.F90:1302-1311 after getsre.
                diagonalization_tolerance = next_diagonalization_tolerance(
                    system.input.eigensolver, diagonalization_tolerance, (metrics.weighted,)
                )
            # The per-iteration record carries only the first k-point's
            # eigenvalues; the final result pools every k-point (k-major) with
            # the k-point list, and the reporter prints them all at the end.
            first_k_count = eigenvalues_by_k[0].size
            iteration_record = SCFIteration(
                iteration=iteration,
                # PARSEC_FILTER_DEGREE_STALL: the NOTE of a restoration (once); the class checks of the mixer
                filter_degree_note=degree_schedule.take_note() + mixer_note(mixer),
                weighted_residual=metrics.weighted,
                plain_residual=metrics.plain,
                eigen_residual_max=residual_max,
                hartree_residual=hartree.residual_norm,
                energies=energies,
                eigenvalues=tuple(float(value) for value in eigenvalues_by_k[0]),
                occupations=tuple(
                    float(value) for value in pooled_occupations[:first_k_count]
                ),
                fermi_level=float(fermi_level),
                density_minimum=float(np.min(density)),
                density_maximum=float(np.max(density)),
                diagonalization_seconds=lap.get("diagonalization", 0.0),
                hartree_seconds=lap.get("hartree", 0.0),
                occupations_density_seconds=lap.get("density", 0.0),
                xc_seconds=lap.get("xc", 0.0),
                mixing_energy_seconds=lap.get("mixing_energy", 0.0),
                total_seconds=sum(lap.values()),
                density_symmetrization=symmetrization,
                **({"level_refinement": True} if refining else {}),
                **hubbard_iteration_record(hubbard_state),
                **(
                    {"next_eigensolver_tolerance": diagonalization_tolerance}
                    if dynamic_tolerance
                    else {}
                ),
            )
            history.append(iteration_record)
            if callback is not None:
                callback(iteration_record)
            if iteration_state_callback is not None:
                iteration_state_callback(
                    SCFIterationFields(
                        iteration=iteration,
                        eigenvalues=pooled_eigenvalues,
                        occupations=pooled_occupations,
                        representations=np.empty(0, dtype=np.int32),
                        wavefunctions=None,
                        density=density,
                        next_effective_potential=mixed_potential,
                        k_points=k_points,
                        k_weights=weights,
                    )
                )
            last_input_potential = input_potential
            if refining:
                converged = True
                break
            if iteration == 1:
                first_residual = selected_residual
            if level_tolerance is not None and selected_residual < loop_criterion(
                warm_start, criterion, first_residual
            ):
                # V_in stays: the next iteration solves the same Hamiltonian (level passes).
                refining = True
                continue
            input_potential = mixed_potential
            # PARSEC_FILTER_DEGREE_STALL (SCF/filter_degree.py): the degree lowered near convergence, and the
            # starting degree back where the loop stalls after that
            filter_degree = degree_schedule.after_iteration(
                iteration,
                metrics.weighted,
                (
                    # A loop criterion of the ionic loop (Relaxation_SCF_Upscale) gives
                    # the multiple of that criterion of PARSEC_APPROACH_CRITERION (SCF/filter_degree.py), unless the
                    # input writes Convergence_Criterion_Approach, which holds as in every other loop.
                    settings.approach_criterion
                    if convergence_criterion is None or settings.convergence_criterion_approach is not None
                    else approach_factor() * criterion
                ),
                settings.degree_decrease_after,
            )
            # PARSEC_FILTER_DEGREE_PLAN (Eigensolvers/filter_plan.py): the occupied level of every k-point
            degree_schedule.note_levels(pooled_eigenvalues, pooled_occupations)
            if selected_residual < (
                criterion if warm_start is None else loop_criterion(warm_start, criterion, first_residual)
            ):
                converged = True
                break
            if meta is not None:
                meta.advance()
        if compute_forces:
            # the eigenvectors and occupations of the last step belong together
            final_occupations.update(enumerate(split_pooled(pooled_occupations, eigenvalues_by_k)))
            if force_terms is not None:
                force_terms.set_occupations(split_pooled(pooled_occupations, eigenvalues_by_k))
            nonlocal_force = np.sum(solver.extras(), axis=0)
            force_cache.clear()
            if force_terms is not None:
                force_terms.clear()
        timings = _run_timings(system, timer, solver, started, levels)
        kept = (
            {
                "k_wavefunctions": tuple(
                    kept_vectors(solver, task, "the orbitals of every k-point (keep_wavefunctions)")
                    if keep_vectors is None
                    else keep_vectors(solver, task)
                    for task in range(n_kpoints)
                ),
                "scf_input_potential": last_input_potential,
            }
            if keep_wavefunctions
            # compute_forces "fortran": the input potential of the last step for the local terms, without orbitals
            else {"scf_input_potential": last_input_potential}
            if force_terms is not None
            else {}
        )
        if keep_states:
            kept["eigensolver_state"] = solver.export_states()

    dispersion = None
    if dispersion_wanted(settings, converged):
        # efvdw.f90 after a converged loop (the k-summed valence density).
        dispersion, energies = dispersion_after_convergence(system, density, energies)
    return SinglePointResult(
        converged=converged,
        iterations=iteration,
        atoms=system.atoms,
        electron_count=system.electron_count,
        grid=system.grid,
        pseudopotentials=system.pseudopotentials,
        density=density,
        core_density=system.core_density,
        ionic_potential=ionic_potential,
        hartree_potential=electrostatic_hartree(system, hartree_potential),
        xc_potential=xc.potential,
        input_effective_potential=input_potential,
        output_effective_potential=output_potential,
        next_effective_potential=mixed_potential,
        nonlocal_operator=None,
        eigenvalues=pooled_eigenvalues,
        occupations=pooled_occupations,
        wavefunctions=np.empty((system.grid.size, 0)),
        fermi_level=fermi_level,
        energies=energies,
        history=history,
        timings=timings,
        atomic_reference_correction=system.atomic_reference_correction,
        k_points=k_points,
        k_weights=weights,
        hubbard=hubbard_state,
        dispersion=dispersion,
        **kept,
        nonlocal_forces=nonlocal_force,
        **({} if meta is None else {"meta_gga": meta.record()}),
    )


class KPointSectorsAbandoned(RuntimeError):
    """A spin-polarized loop in the sectors of its k-points failed a test of their symmetry guard
    (``PARSEC_KPOINT_SECTOR_GUARD``, :meth:`parsec_python.acceleration.SCF.kpoint_sectors.SectorKPointSolver.start_spectrum_report`).

    ``stage`` names the loop (``the start Hamiltonian``, ``the SCF loop``), ``report`` what was found (a
    ``FractionalOccupations`` of :mod:`parsec_python.acceleration.SCF.spin_sectors`), ``passes`` the further solves
    of the start Hamiltonian before a report of test 1 counted, ``measured`` what the tests measured up to then
    (the ``kpoint_guard_*`` entries of ``timings.detail``, which the loop without sectors then carries).
    """

    def __init__(self, stage: str, report, passes: int = 0, *, measured: dict | None = None) -> None:
        self.stage = stage
        self.report = report
        self.passes = int(passes)
        self.measured = dict(measured or {})
        super().__init__(
            f"k-point sectors: {report.reason} after {stage} "
            f"({report.measure} = {report.largest:.3e} >= {report.tolerance:.0e}): " + "; ".join(report.lines)
        )


class KPointSectorsAbandonedInFockLoop(KPointSectorsAbandoned):
    """An inner loop of the Fock loop of a spin-polarized hybrid at the final criterion failed test 2 or 3 of the guard
    (``PARSEC_KPOINT_SECTOR_GUARD_FOCK``).

    :func:`run_scf_kpoints_spin_polarized` does not run such a loop again (its carried mixer and the Ritz states of
    the sectors have moved on): :func:`parsec_python.SCF.hybrid_periodic.run_periodic_hybrid_scf` starts the Fock
    loop again from its semilocal start with one task per k-point.
    """


# the key of a structure's projector cache that says its loops take no k-point sectors (the guard left them)
_SECTORS_ABANDONED_KEY = "kpoint_sectors_abandoned"
# the key of a structure's projector cache under which the guarded inner loops of a Fock loop leave what tests 2 and 3
# measured at their end (the last loop's values; run_periodic_hybrid_scf adds them to the timings of the result)
_FOCK_GUARD_KEY = "kpoint_guard_fock"


def run_scf_kpoints_spin_polarized(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    weights: np.ndarray,
    *,
    callback: Callable[[SpinPolarizedSCFIteration], None] | None = None,
    keep_wavefunctions: bool = False,
    initial_potentials: tuple[np.ndarray, np.ndarray] | None = None,
    iteration_state_callback: Callable[[SCFIterationFields], None] | None = None,
    warm_start=None,
    convergence_criterion: float | None = None,
    exchange_term=None,
    mixer_factory: Callable | None = None,
    keep_states: bool = False,
    keep_vectors: Callable | None = None,
    backend: str | None = None,
    projector_cache: dict | None = None,
    initial_spin_densities: tuple | None = None,
    meta_gga_start=None,
    compute_forces: bool | str = False,
) -> SpinPolarizedSinglePointResult:
    """K-point-sampled periodic collinear spin-polarized SCF (no spin-orbit): :func:`_spin_kpoint_loop`, whose
    text says what the arguments are, with the symmetry guard of the sectors of its k-points.

    Where the loop in the sectors fails a test of the guard (``PARSEC_KPOINT_SECTOR_GUARD=auto``, the default:
    a partly filled multiplet of the start Hamiltonian across the sectors of a k-point, a channel density that
    breaks the symmetry the sectors assume, a fractional occupation of such a multiplet at the end;
    :class:`KPointSectorsAbandoned`), it runs again from the same start with one task per k-point.  ``callback``
    then first receives a :class:`parsec_python.models.SpinSectorFallbackRecord` (``route`` ``kpoint``: the note
    of ``parsec.out``), the result's ``timings.detail`` holds ``kpoint_sector_abandoned`` = 1, and the later loops
    of the structure (those that share ``projector_cache``: the Fock loop of a hybrid) take no sectors either.
    Whether the sectors stay or not, ``timings.detail`` holds what the tests of the guard measured
    (``kpoint_guard_start_share``, ``kpoint_guard_density_asymmetry``, ``kpoint_guard_fractional_share``, with
    ``kpoint_guard_start_passes``, ``kpoint_guard_density_asymmetry_first`` and ``kpoint_guard_tightenings``),
    which ``parsec.out`` prints beside their tolerances.
    """

    projector_cache = {} if projector_cache is None else projector_cache
    arguments = dict(
        callback=callback,
        keep_wavefunctions=keep_wavefunctions,
        initial_potentials=initial_potentials,
        iteration_state_callback=iteration_state_callback,
        warm_start=warm_start,
        convergence_criterion=convergence_criterion,
        exchange_term=exchange_term,
        mixer_factory=mixer_factory,
        keep_states=keep_states,
        keep_vectors=keep_vectors,
        backend=backend,
        projector_cache=projector_cache,
        initial_spin_densities=initial_spin_densities,
        meta_gga_start=meta_gga_start,
        compute_forces=compute_forces,
    )
    # PARSEC_SPIN_SECTOR_STABILITY / PARSEC_SPIN_FULL_GRID_STABILITY=auto on this loop (PARSEC_SPIN_STABILITY_KPOINTS,
    # acceleration/SCF/kpoint_spin_stability.py); None under the defaults
    from ..acceleration.SCF.kpoint_spin_stability import KPointStability

    probe = KPointStability.for_loop(system, arguments, callback)

    def rerun(start, watched, watched_fields):
        # (the continuation of the tests: one task per k-point from their warm start)
        return _spin_kpoint_loop(
            system, k_points, weights, allow_sectors=False,
            **{**arguments, "warm_start": start, "callback": watched, "iteration_state_callback": watched_fields},
        )

    if projector_cache.get(_SECTORS_ABANDONED_KEY):
        result = _spin_kpoint_loop(system, k_points, weights, allow_sectors=False, stability_probe=probe, **arguments)
        return result if probe is None else probe.tested(result, rerun)
    try:
        result = _spin_kpoint_loop(system, k_points, weights, stability_probe=probe, **arguments)
        return result if probe is None else probe.tested(result, rerun)
    except KPointSectorsAbandonedInFockLoop:
        # not run again here: the Fock loop starts again from its semilocal start (run_periodic_hybrid_scf)
        raise
    except KPointSectorsAbandoned as error:
        # only the report leaves this block: the frames of the loop in the sectors, and their orbitals, go
        abandoned = (error.stage, error.report, error.passes, error.measured)
    if probe is not None:
        # (the guard's route runs as under off from here on: a report put aside earlier in the loop that then left the
        # sectors by itself, test 2 or test 3 of a loop that did not converge, is not taken a second time)
        probe.release_deferred()
    stage, report, passes, measured = abandoned
    projector_cache[_SECTORS_ABANDONED_KEY] = True
    if callback is not None:
        from ..models import SpinSectorFallbackRecord

        lines = tuple(report.lines)
        if passes:
            lines += (f"(the levels of the start Hamiltonian after {passes} further solve(s))",)
        callback(
            SpinSectorFallbackRecord(
                stage=stage,
                largest_fractional_occupation=report.largest,
                tolerance=report.tolerance,
                multiplets=lines,
                reason=report.reason,
                measure=report.measure,
                route="kpoint",
                # fractional degenerate levels of one sector under PARSEC_SPIN_GUARD_DOUBLETS=stop
                doublet=bool(getattr(report, "doublet", False)),
            )
        )
    result = _spin_kpoint_loop(system, k_points, weights, allow_sectors=False, stability_probe=probe, **arguments)
    detail = getattr(getattr(result, "timings", None), "detail", None)
    if isinstance(detail, dict):
        detail["kpoint_sector_abandoned"] = 1.0
        # what the guard measured in the sectors it left (parsec.out prints it beside the note)
        detail.update({name: float(value) for name, value in measured.items()})
    if probe is not None:
        # the guard's route tested as a loop with one task per k-point, then weighed against a continued state of the
        # test of the sectors that waits for it
        result = probe.with_candidate(probe.tested(result, rerun, guard_route=True))
    return result


def _spin_kpoint_loop(
    system: PeriodicPreparedSinglePointSystem,
    k_points: np.ndarray,
    weights: np.ndarray,
    *,
    callback: Callable[[SpinPolarizedSCFIteration], None] | None = None,
    keep_wavefunctions: bool = False,
    initial_potentials: tuple[np.ndarray, np.ndarray] | None = None,
    iteration_state_callback: Callable[[SCFIterationFields], None] | None = None,
    warm_start=None,
    convergence_criterion: float | None = None,
    exchange_term=None,
    mixer_factory: Callable | None = None,
    keep_states: bool = False,
    keep_vectors: Callable | None = None,
    backend: str | None = None,
    projector_cache: dict | None = None,
    initial_spin_densities: tuple | None = None,
    meta_gga_start=None,
    allow_sectors: bool = True,
    compute_forces: bool | str = False,
    stability_probe=None,
) -> SpinPolarizedSinglePointResult:
    """K-point-sampled periodic collinear spin-polarized SCF (no spin-orbit); ``allow_sectors=False`` keeps one
    task per k-point (the fallback of the symmetry guard, :func:`run_scf_kpoints_spin_polarized`).
    ``stability_probe`` (:class:`parsec_python.acceleration.SCF.kpoint_spin_stability.KPointStability`, the opt-in
    stability tests): tests 1 and 3 of the guard put their reports aside where it says so, and a converged loop hands
    it what its test needs; ``None`` (the default): neither.

    Needs ``SCFSettings.spin_polarized`` (LSDA or collinear PBE per
    ``xc_functional``).  Each iteration diagonalizes one real-potential
    Hamiltonian per (k-point, spin channel); a channel's orbitals hold at
    most one electron, so every pooled level carries ``degeneracy = weight``
    and one Fermi level is found over all ``2 * n_kpoints * n_states``
    eigenvalues.  The spin densities are
    ``rho_a(r) = sum_k w_k/dV * sum_n f_nk,a |u_nk,a(r)|**2`` and the two spin
    potentials are mixed as one stacked vector, as in
    :func:`~parsec_python.SCF.spin_polarized.run_scf_spin_polarized`.

    Collinear spin polarization keeps time reversal within each channel (a
    real potential), so Fortran reduces such a grid to the irreducible wedge
    as well (``irrbz.f90`` skips ``k ~ -k`` only for non-collinear
    magnetism); unequal weights weight every level by its k-point.
    ``States_Num`` is a per-channel, per-k-point count.  The returned
    eigenvalues and occupations are pooled over k-points (k-point-major
    within each spin); at equal weights each carries
    ``result.occupation_weight`` (= the k-point weight) in any sum such as
    the electron count, and ``magnetic_moment`` uses ``k_weights``.
    Wavefunctions are not retained, unless ``keep_wavefunctions``
    (``result.k_wavefunctions[spin][k]``, with the input, mixed,
    exchange-correlation and Hartree potentials of the last iteration in
    ``scf_input_potentials``, ``next_potentials``, ``xc_potentials`` and
    ``scf_hartree_potential``: what the forces of
    :mod:`parsec_python.Forces.periodic` and
    :mod:`parsec_python.Forces.wire_slab` and the next ionic step need).
    ``initial_potentials`` are the up and down potentials of the first
    iteration (the warm start of an ionic step), in place of those of the
    initial densities.  With ``Symmetrize_Charge_Density``
    both channel densities are averaged over the space group (``isp = 2, 3``
    of ``parsec.F90``; the report of the total density is ``isp = 1``).
    ``iteration_state_callback`` receives the fields of every finished
    iteration (``Save_Intermediate_Charge_Density`` /
    ``Save_Intermediate_Eigenvalues``, parsec.F90:1381-1402: PARSEC writes
    ``parsec.dat`` and ``eigen.dat`` after every SCF iteration); it observes
    only.

    The inner loops of the Fock loop of a hybrid functional
    (:mod:`parsec_python.SCF.hybrid_periodic`) add what :func:`run_scf_kpoints` takes for them: ``warm_start``
    (``input_potential`` the (up, down) pair, ``hartree_potential``, ``eigensolver_state`` by task, ``mixer``,
    ``relative_criterion``, ``level_tolerance``), ``convergence_criterion``, ``exchange_term`` (the operator of
    channel ``s`` at k-point ``k`` is ``exchange_term.operator(s, k)``), ``mixer_factory``, ``keep_states`` and
    ``keep_vectors``; the iteration records are kept in ``result.history``.  ``backend`` is that of
    :func:`run_scf_kpoints`.  ``initial_spin_densities`` (up, down) replaces the start of one polarization
    fraction of the whole cell (the Fock loop of a hybrid passes the per-species densities of the Gamma loop).

    A meta-GGA runs as in :func:`run_scf_kpoints`, with ``tau`` and ``vtau``
    per channel (one electron per state); ``meta_gga_start`` holds the two
    ``vtau`` (and ``W``) that go with ``initial_potentials`` (``warm_start``
    otherwise).

    ``compute_forces="fortran"`` (a solver that keeps no orbitals: the MPI k-point pools) sums the nonlocal force of
    the Fortran-derived routines (:class:`parsec_python.Forces.periodic.KPointNonlocalForceTerms`, both channels) from
    the orbitals of every task in the last step into ``result.nonlocal_forces`` and keeps the potentials that
    ``keep_wavefunctions`` keeps for the local terms and the next ionic step, without the orbitals;
    :func:`parsec_python.Forces.periodic.compute_periodic_forces` takes that force where the result has no
    ``k_wavefunctions``.
    """
    settings = system.input.scf
    if compute_forces not in (False, None, "fortran"):
        raise ValueError(f"compute_forces of the spin k-point loop must be False or 'fortran', not {compute_forces!r}")
    if not settings.spin_polarized:
        raise ValueError(
            "run_scf_kpoints_spin_polarized requires SCFSettings.spin_polarized=True"
        )
    weights = np.asarray(weights, dtype=float)
    k_points, weighting = validated_kpoint_weights(
        k_points, weights, "run_scf_kpoints_spin_polarized"
    )
    n_kpoints = k_points.shape[0]
    _check_fixed_occupations(settings, n_kpoints)
    weight = weighting.weight
    density_symmetry = getattr(system, "density_symmetry", None)
    n_grid = system.grid.size
    # LDA+U with Bloch projectors (SCF/kpoint_hubbard.py); None without it.
    hubbard = KPointHubbard.for_system(system, k_points)
    # A meta-GGA: tau and vtau of each channel (SCF/meta_gga_periodic.py).
    meta = kpoint_meta_gga_loop(
        system, channels=2, warm_start=warm_start if meta_gga_start is None else meta_gga_start
    )

    number_of_states = _number_of_states_per_channel(system)
    ionic_potential = system.ionic_potential
    lattice_vectors = system.input.periodic_cell.lattice_vectors
    started = time.perf_counter()
    timer = StageTimer()
    # PARSEC_SPIN_START: PARSEC 1.5's start (initchrg.f90), with the Hartree potential of the total starting density
    if initial_spin_densities is not None:
        # A caller's start (the Fock loop of a hybrid: the per-species densities of initchrg.f90 that the
        # Gamma loop of run_spin_scf starts from, SCF.pbc.with_initial_spin_densities).
        initchrg = spin_start_setting() == "initchrg"
        density_up, density_down = (np.asarray(value, dtype=np.float64) for value in initial_spin_densities)
    elif initchrg_start_needed(system):
        initchrg = True
        density_up, density_down = initchrg_spin_start(system)
    else:
        initchrg = False
        polarization = _weighted_initial_polarization(system)
        density_up = 0.5 * (1.0 + polarization) * system.initial_density
        density_down = 0.5 * (1.0 - polarization) * system.initial_density
    criterion = settings.convergence_criterion if convergence_criterion is None else float(convergence_criterion)
    if warm_start is not None:
        if getattr(warm_start, "density_guess", None) is not None:
            raise NotImplementedError("the spin-polarized k-point loop takes no extrapolated density")
        # The loop before supplies the (up, down) input potentials and the start of the first Poisson solve.
        hartree_potential = np.array(warm_start.hartree_potential, dtype=np.float64)
        input_potential_up, input_potential_down = (
            np.array(potential, dtype=np.float64) for potential in warm_start.input_potential
        )
    elif initial_potentials is None:
        with timer.stage("initial_hartree"):
            # initchrg.f90: the channels add up to twice the total starting density (see initial_spin_densities);
            # the Hartree potential is that of the total (rho(:,1)), as in run_spin_scf
            initial_hartree = system.solve_hartree(
                np.asarray(system.initial_density, dtype=np.float64) if initchrg else density_up + density_down,
                initial_potential=-ionic_potential,
            )
        hartree_potential = initial_hartree.potential
        with timer.stage("initial_xc"):
            xc = (
                system.evaluate_xc_spin_polarized(density_up, density_down)
                if meta is None
                else meta.start_spin_xc(density_up, density_down)
            )
        input_potential_up = ionic_potential + hartree_potential + xc.potential_up
        input_potential_down = ionic_potential + hartree_potential + xc.potential_down
    else:
        # As run_scf_kpoints with initial_potential: no Hartree or XC
        # evaluation before the first eigenproblem.
        hartree_potential = -np.asarray(ionic_potential, dtype=np.float64)
        input_potential_up, input_potential_down = (
            np.array(potential, dtype=np.float64) for potential in initial_potentials
        )
        if input_potential_up.shape != np.shape(ionic_potential) or (
            input_potential_down.shape != np.shape(ionic_potential)
        ):
            raise ValueError("initial_potentials must hold one value per grid point")

    # Tasks are (spin, k) pairs, task = spin*n_kpoints + k; each worker builds the
    # Bloch-phase projectors of the k-points it owns once (a caller's projector_cache, by
    # k-point index, keeps them for the next loops of the same structure).
    projector_cache: dict[int, object] = {} if projector_cache is None else projector_cache
    # sum_c k_c G_c of each k-point, shared by its two channels (built only if read)
    k_gradients: dict[int, dict] = {}
    # the Bloch Laplacian of each k-point under PARSEC_KPOINT_KINETIC=bloch (Laplacian.finite_difference)
    bloch_laplacians: dict[int, object] = {}
    owner: dict = {}  # the k-point solver, once made (see run_scf_kpoints)

    def make_hamiltonian(task, potentials):
        spin_index, k_index = divmod(task, n_kpoints)
        if _needs_projectors(projector_cache, k_index, owner.get("solver")):
            projector_cache[k_index] = getattr(owner.get("solver"), "projector_builder", build_nonlocal_projectors)(
                system.grid,
                system.atoms,
                system.pseudopotentials,
                system.input.pseudopotentials,
                lattice_vectors,
                k_point=k_points[k_index],
                periodic_dimensions=system.input.periodic_cell.dimensions,
            )
        base = KPointKohnShamHamiltonian(
            system.negative_laplacian,
            system.gradient,
            potentials["up" if spin_index == 0 else "down"],
            projector_cache[k_index],
            k_points[k_index],
            kinetic_potential=potentials.get("vtau_up" if spin_index == 0 else "vtau_down"),
            gradient_flux=potentials.get("gradient_flux_up" if spin_index == 0 else "gradient_flux_down"),
            k_gradient_cache=k_gradients.setdefault(k_index, {}),
            bloch_laplacian=bloch_laplacian_or_none(
                system.grid, k_points[k_index], bloch_laplacians, k_index,
                meta_gga=potentials.get("vtau_up" if spin_index == 0 else "vtau_down") is not None,
            ),
        )
        if exchange_term is not None:
            # A hybrid functional: a_x V_ACE of this channel and k-point.
            operator = exchange_term.operator(spin_index, k_index)
            return base if operator is None else KPointExchangeHamiltonian(base, operator)
        if hubbard is None:
            return base
        matrices = potentials.get("hubbard")
        return hubbard.hamiltonian(
            base, k_index, None if matrices is None else matrices[spin_index]
        )

    def density_part(task, vectors, occupations, xp=np):
        spin_index, k_index = divmod(task, n_kpoints)
        name = "up" if spin_index == 0 else "down"
        return {
            name: (weighting.of_k(k_index) / system.grid.volume_element) * weighted_square_sum(vectors, occupations, xp)
        }

    def accumulate(task, vectors, occupations, xp=np):
        spin_index, k_index = divmod(task, n_kpoints)
        name = "up" if spin_index == 0 else "down"
        parts = density_part(task, vectors, occupations, xp)
        if meta is not None:
            fields = bloch_orbital_fields(
                system, k_points[k_index], vectors, occupations, weighting.of_k(k_index), 1.0, xp,
                with_gradient=meta.orbital_gradient,
            )
            parts["tau_" + name] = fields["tau"]
            if meta.orbital_gradient:
                parts["tau_gradient_" + name] = fields["gradient"]
        if hubbard is not None:
            parts["hubbard_" + name] = hubbard.occupation(
                k_index, vectors, occupations, weighting.of_k(k_index), xp=xp
            )
        if exchange_term is not None:
            # (1/2) w_k sum_n f_nk <u_nk|V_ACE|u_nk> of this channel: its share of E_x(P, P0).
            parts["exchange_cross"] = exchange_term.task_cross(
                spin_index, k_index, vectors, occupations, weighting.of_k(k_index), xp
            )
        return parts

    # The sectors of the k-points (acceleration/SCF/kpoint_sectors.py), as run_scf_kpoints: both channels of a
    # k-point share its sectors (both spin densities are symmetrized over the same group).  Not with the fixed
    # occupations of occup.in, as in run_scf_kpoints: they fill the levels in order of energy, and partners of a
    # degenerate level that lie in different sectors could be filled unequally, a density the orbit means of the
    # sector Hamiltonians cannot follow.  Refined levels and a meta-GGA as in run_scf_kpoints
    # (PARSEC_KPOINT_SECTOR_LEVELS, PARSEC_KPOINT_SECTOR_META_GGA).
    sector_geometry = None
    if (
        _sectors_take_hubbard(hubbard, spin=True)
        and _sectors_take_meta(meta)
        and settings.fixed_occupations is None
        and allow_sectors
        and _sectors_take_levels(warm_start)
    ):
        sector_geometry = {
            "grid": system.grid,
            "atoms": tuple(system.atoms),
            "k_points": np.asarray(k_points, dtype=np.float64),
            "weights": np.asarray([weighting.of_k(k) for k in range(n_kpoints)], dtype=np.float64),
            "lattice": np.asarray(lattice_vectors, dtype=np.float64),
            "density_symmetry": density_symmetry,
            "cache": projector_cache,
            "density_part": density_part,
            "exchange_cross_scale": None
            if exchange_term is None
            else (lambda task: 0.5 * float(exchange_term.spin_weight) * weighting.of_k(task % n_kpoints)),
            "k_of_task": np.tile(np.arange(n_kpoints, dtype=np.int64), 2),
        }
        if meta is not None:
            # tau and g of a channel (one electron per state) of the states of a sector
            def meta_fields(task):
                spin_index, k_index = divmod(task, n_kpoints)
                name = "up" if spin_index == 0 else "down"
                return (
                    weighting.of_k(k_index) * 0.5 * 1.0 / float(system.grid.volume_element),
                    "tau_" + name,
                    ("tau_gradient_" + name) if meta.orbital_gradient else None,
                )

            sector_geometry["meta_fields"] = meta_fields
            sector_geometry["meta_derivatives"] = tuple(system.gradient)
        if hubbard is not None:
            # PARSEC_KPOINT_SECTOR_LDAU=spin: the occupation matrices of the states of a sector of either channel
            def hubbard_labels(task):
                spin_index, k_index = divmod(task, n_kpoints)
                return "hubbard_" + ("up" if spin_index == 0 else "down"), weighting.of_k(k_index)

            sector_geometry["hubbard_part"] = SectorHubbardPart(hubbard, hubbard_labels)
            sector_geometry["hubbard_projectors"] = lambda task: hubbard.projectors(task % n_kpoints)
    # compute_forces "fortran": the nonlocal force of every task from its columns in the last step (one electron per
    # state of a channel)
    force_terms = None
    if compute_forces == "fortran":
        from ..Forces.periodic import KPointNonlocalForceTerms

        force_terms = KPointNonlocalForceTerms(system, k_points, weights, degeneracy=1.0)
    with timer.stage("solver_setup"):
        job = KPointJob(
            2 * n_kpoints,
            number_of_states,
            lambda degree, tolerance=None: _eigval_settings(
                system, degree, tolerance, occupied_level=degree_schedule.occupied_level
            ),
            make_hamiltonian,
            accumulate,
            extras=force_terms,
            geometry=sector_geometry,
            extras_by_columns=force_terms is not None,
        )
        solver = make_kpoint_solver(
            job,
            problem_size=system.grid.size,
            backend=kpoint_backend(system) if backend is None else backend,
        )
    owner["solver"] = solver
    build_mixer = mixer_factory or make_mixer
    # Mixing_Preconditioner: kerker filters the charge part of the joined
    # channels' residual (Mixer.preconditioner).
    mixer = warm_start_mixer(
        warm_start,
        (lambda: scheme_mixer(preconditioned_mixer(build_mixer(system.input.mixing), system, channels=2), channels=2))
        if meta is None
        else (lambda: meta.mixer(build_mixer, system.input.mixing)),
    )
    carried_states = getattr(warm_start, "eigensolver_state", None)
    level_tolerance = getattr(warm_start, "level_tolerance", None)
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    degree_schedule = LaterFilterDegree.for_loop(filter_degree, minimum_filter_degree)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)
    # PARSEC_SPIN_CONSTRAINED_START (SCF/moment_constraint.py): the local moments held in the first iterations
    from .moment_constraint import MomentConstraint, constraint_record

    constraint = (
        None
        if initial_potentials is not None
        else MomentConstraint.for_loop(system, warm_start=warm_start, exchange_term=exchange_term)
    )

    eigenvalues_up = eigenvalues_down = np.empty(0)
    occupations_up = occupations_down = np.empty(0)
    fermi_level = float("nan")
    energies = None
    converged = False
    hubbard_state = None
    hubbard_occupations = None
    if hubbard is not None and getattr(warm_start, "hubbard_occupations", None) is not None:
        # (the continuation of a stability test: the first iteration takes the term of the occupation matrices of its
        # start, acceleration/SCF/kpoint_spin_stability.py; PARSEC 1.5's first iteration has none)
        from ..Hamiltonian.hubbard import hubbard_terms as _hubbard_terms

        hubbard_state = _hubbard_terms(
            hubbard.template, [np.asarray(item, dtype=np.float64) for item in warm_start.hubbard_occupations]
        )
    history: list = []
    refining = False
    levels: dict = {}
    first_residual = None
    by_task = None

    def occupy(by_task):
        # The levels of every task pooled by channel, their occupations (one Fermi level, or occup.in at the one
        # k-point of the loop) and the occupations of each task.
        by_spin_k = [by_task[:n_kpoints], by_task[n_kpoints:]]
        up = np.concatenate(by_spin_k[0])
        down = np.concatenate(by_spin_k[1])
        pooled = np.concatenate([up, down])
        state_weights = (
            None
            if weighting.uniform
            else weighting.state_weights(by_task, [task % n_kpoints for task in range(2 * n_kpoints)])
        )
        if settings.fixed_occupations is not None:
            # occup.in at the one k-point of the loop: each channel its own section in order of energy
            fixed = spin_fixed_occupations(
                up,
                down,
                system.electron_count,
                settings.fixed_occupations,
                settings.fixed_occupations_down,
            )
            pooled_occupations = np.concatenate([np.asarray(values, dtype=float) for values in fixed.occupations])
            fermi = fixed.fermi_level
        else:
            pooled_occupations, fermi = weighting.occupy(
                pooled,
                system.electron_count,
                settings.fermi_temperature_kelvin,
                1.0,
                state_weights,
            )
        occupied_up = pooled_occupations[: up.size]
        occupied_down = pooled_occupations[up.size :]
        by_task_occupations = split_pooled(occupied_up, by_spin_k[0]) + split_pooled(occupied_down, by_spin_k[1])
        return (
            by_spin_k, up, down, pooled, state_weights, pooled_occupations, fermi, occupied_up, occupied_down,
            by_task_occupations,
        )

    # The symmetry guard of the sectors of the k-points (PARSEC_KPOINT_SECTOR_GUARD, the analogue of the guard of
    # Spin_Symmetry_Sectors on clusters): the solver of the sectors where some of its k-points assume an invariance
    # of the potential that the density is not symmetrized over; a loop without the exchange of a hybrid, and since
    # 2026-11-19 the inner loops of the Fock loop of a hybrid too (PARSEC_KPOINT_SECTOR_GUARD_FOCK=auto: tests 2 and 3
    # at their end, deciding at the final criterion only, fock_exact).
    fock_loop = exchange_term is not None
    # an inner loop of the Fock loop at the final criterion (no relative criterion): its tests decide
    fock_exact = fock_loop and getattr(warm_start, "relative_criterion", None) is None
    guard = None
    if callable(getattr(solver, "guarded_tasks", None)) and (
        (not fock_loop and level_tolerance is None) or (fock_loop and _fock_loops_guarded())
    ):
        from ..acceleration.SCF.kpoint_sectors import sector_guard_setting

        if sector_guard_setting() == "auto" and solver.guarded_tasks():
            guard = solver
            # the constants of the guard of the cluster sectors, which these tests share
            from ..acceleration.SCF.spin_sectors import (
                DENSITY_SYMMETRY_NOISE_BOUND,
                DENSITY_SYMMETRY_TIGHTENINGS,
                DENSITY_SYMMETRY_TOLERANCE,
                START_LEVEL_CHANGE,
                START_SPECTRUM_PASSES,
            )
            from .spin_polarized import START_LEVEL_WINDOW
    # test 1 only where the loop starts from superposed atomic densities (which carry the symmetry of the atoms)
    guard_start = warm_start is None and initial_potentials is None
    criterion_scale = 1.0
    symmetry_tightenings = 0
    last_asymmetry = None
    met_criterion = False
    # The values the tests of the guard measured, written to timings.detail (and so to parsec.out) whether they pass
    # or not, so that the margin to the tolerances can be seen on large cells (2026-11-19).
    guard_values: dict[str, float] = {}

    with solver:
        if isinstance(carried_states, dict) and carried_states:
            solver.import_states(carried_states)
        timer.lap()  # what came before the loop (potentials, solver start-up) is not part of iteration 1
        for iteration in range(1, settings.max_iterations + 1 + int(level_tolerance is not None)):
            if iteration > settings.max_iterations and not refining:
                break
            eigval_settings = _eigval_settings(system, filter_degree, occupied_level=degree_schedule.occupied_level)

            solve_potentials = {"up": input_potential_up, "down": input_potential_down}
            if meta is not None and meta.kinetic_potential(0) is not None:
                solve_potentials["vtau_up"] = meta.kinetic_potential(0)
                solve_potentials["vtau_down"] = meta.kinetic_potential(1)
                for spin_index, name in enumerate(("up", "down")):
                    for key, value in meta.flux_keywords(spin_index).items():
                        solve_potentials[key + "_" + name] = value
            if hubbard is not None:
                if iteration > 1:
                    # calcden.f90z: D of both channels from the iteration before.
                    hubbard_state = hubbard.terms(hubbard_occupations)
                if hubbard_state is not None:
                    solve_potentials["hubbard"] = hubbard_state.potentials
            with timer.stage("diagonalization"):
                if refining:
                    # The loop converged at the iteration before: the same H[V_in] until the levels settle.
                    by_task, levels = _refined_levels(
                        solver,
                        solve_potentials,
                        filter_degree,
                        diagonalization_tolerance if dynamic_tolerance else None,
                        by_task,
                        float(level_tolerance),
                    )
                else:
                    by_task = solver.solve(
                        solve_potentials,
                        filter_degree,
                        diagonalization_tolerance if dynamic_tolerance else None,
                    )
            residual_max = solver_residual_max(solver)

            with timer.stage("density"):
                (
                    eigenvalues_by_spin_k, eigenvalues_up, eigenvalues_down, pooled, state_weights,
                    pooled_occupations, fermi_level, occupations_up, occupations_down, occupations_by_task,
                ) = occupy(by_task)
                if guard is not None and guard_start and iteration == 1 and not refining:
                    # Test 1 of the symmetry guard (acceleration/SCF/kpoint_sectors.py): the levels of the start
                    # Hamiltonian, which carries the symmetry of the atoms, have no partly filled multiplet across
                    # the sectors; as for the sectors of a cluster (SCF/spin_polarized.py), a report counts once
                    # the levels up to the Fermi level stopped moving, the start Hamiltonian solved again from its
                    # subspaces until then.
                    passes = 0
                    change = np.inf
                    while True:
                        report = guard.start_spectrum_report(by_task, occupations_by_task)
                        if report is None:
                            break
                        if passes and change <= START_LEVEL_CHANGE and stability_probe is not None and (
                            stability_probe.defers()
                        ):
                            # PARSEC_SPIN_SECTOR_STABILITY=auto: the report put aside, the loop goes on in the
                            # sectors and its converged state is tested (acceleration/SCF/kpoint_spin_stability.py)
                            stability_probe.deferred.append((
                                "the start Hamiltonian", report, passes,
                                {"kpoint_guard_start_share": float(report.largest),
                                 "kpoint_guard_start_passes": float(passes)},
                            ))
                            break
                        if passes and change <= START_LEVEL_CHANGE:
                            raise KPointSectorsAbandoned(
                                "the start Hamiltonian",
                                report,
                                passes,
                                measured={
                                    "kpoint_guard_start_share": float(report.largest),
                                    "kpoint_guard_start_passes": float(passes),
                                },
                            )
                        if passes >= START_SPECTRUM_PASSES:
                            break  # still moving: tests 2 and 3 decide at the end
                        previous = pooled.copy()
                        window = fermi_level + START_LEVEL_WINDOW
                        by_task = solver.solve(
                            solve_potentials,
                            filter_degree,
                            diagonalization_tolerance if dynamic_tolerance else None,
                        )
                        (
                            eigenvalues_by_spin_k, eigenvalues_up, eigenvalues_down, pooled, state_weights,
                            pooled_occupations, fermi_level, occupations_up, occupations_down, occupations_by_task,
                        ) = occupy(by_task)
                        below = previous <= window
                        change = float(np.max(np.abs(pooled[below] - previous[below]), initial=0.0))
                        passes += 1
                    # what test 1 measured on the levels it kept, also where it passed (timings.detail, parsec.out)
                    guard_values["kpoint_guard_start_share"] = guard.start_spectrum_measure(
                        by_task, occupations_by_task
                    )
                    guard_values["kpoint_guard_start_passes"] = float(passes)
                parts = solver.accumulate(occupations_by_task)
                density_up = parts.get("up", np.zeros(n_grid))
                density_down = parts.get("down", np.zeros(n_grid))
                taus = None
                if meta is not None:
                    taus = [
                        symmetrized_tau(
                            parts.get("tau_" + name, np.zeros(n_grid)), density_symmetry, system.grid.volume_element
                        )
                        for name in ("up", "down")
                    ]
                    if meta.orbital_gradient:
                        for spin_index, name in enumerate(("up", "down")):
                            meta.gradients[spin_index] = tuple(
                                symmetrized_gradient(
                                    parts.get("tau_gradient_" + name, np.zeros((3, n_grid))),
                                    density_symmetry,
                                    lattice_vectors,
                                )
                            )
                if hubbard is not None:
                    hubbard_occupations = [
                        parts.get(
                            "hubbard_" + name,
                            np.zeros((hubbard.template.atom_count, 5, 5), dtype=complex),
                        )
                        for name in ("up", "down")
                    ]
                symmetrization = ()
                if density_symmetry is not None:
                    # Symmetrize_Charge_Density: isp = 1 (total, reported), 2, 3.
                    volume_element = system.grid.volume_element
                    symmetrize = getattr(solver, "density_symmetrizer", symmetrize_density)
                    _, total_report = symmetrize(
                        density_up + density_down, density_symmetry, volume_element
                    )
                    density_up, up_report = symmetrize(
                        density_up, density_symmetry, volume_element
                    )
                    density_down, down_report = symmetrize(
                        density_down, density_symmetry, volume_element
                    )
                    symmetrization = (total_report, up_report, down_report)
                if not refining:
                    # Mixing_Preconditioner: ldos: the LDOS of each channel at the one Fermi level (run_scf_kpoints).
                    def ldos_fields(target):
                        ldos_weights = target.state_weights(pooled, fermi_level, state_weights)
                        if ldos_weights is None:
                            return [None, None]
                        by_task_weights = split_pooled(ldos_weights[: eigenvalues_up.size], eigenvalues_by_spin_k[0]) + (
                            split_pooled(ldos_weights[eigenvalues_up.size :], eigenvalues_by_spin_k[1])
                        )
                        ldos_parts = solver.accumulate(by_task_weights)
                        fields = [ldos_parts.get("up", np.zeros(n_grid)), ldos_parts.get("down", np.zeros(n_grid))]
                        if density_symmetry is not None:
                            symmetrize_ldos = getattr(solver, "density_symmetrizer", symmetrize_density)
                            fields = [
                                symmetrize_ldos(field, density_symmetry, system.grid.volume_element)[0]
                                for field in fields
                            ]
                        return fields

                    # (the channel densities: the kernel of the opt-in Stoner term, PARSEC_LDOS_STONER)
                    refresh_ldos(mixer, ldos_fields, densities=(density_up, density_down))

            with timer.stage("hartree"):
                hartree = system.solve_hartree(
                    density_up + density_down, initial_potential=hartree_potential
                )
            hartree_potential = hartree.potential
            with timer.stage("xc"):
                xc = (
                    system.evaluate_xc_spin_polarized(density_up, density_down)
                    if meta is None
                    else system.evaluate_spin_xc(
                        density_up, density_down, tau_up=taus[0], tau_down=taus[1], **meta.spin_gradient_keywords()
                    )
                )
            output_potential_up = ionic_potential + hartree_potential + xc.potential_up
            output_potential_down = ionic_potential + hartree_potential + xc.potential_down

            with timer.stage("mixing_energy"):
                input_combined = np.concatenate([input_potential_up, input_potential_down])
                output_combined = np.concatenate([output_potential_up, output_potential_down])
                density_combined = np.concatenate([density_up, density_down])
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
                    pooled,
                    energy_occupations,
                    density_up,
                    density_down,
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
                    **(
                        {}
                        if hubbard is None
                        else {
                            "hubbard_energy": 0.0
                            if hubbard_state is None
                            else hubbard_state.energy
                        }
                    ),
                )
                if meta is not None:
                    energies = meta.energies(energies, taus, getattr(xc, "fermi_hole_clamped", 0), xc=xc)
                if exchange_term is not None:
                    energies = exchange_term.energies_from_cross(
                        energies, float(np.sum(parts["exchange_cross"]))
                    )

                mixer_outputs = [output_potential_up, output_potential_down]
                if constraint is not None:
                    mixer_outputs = constraint.outputs_for_mixer(mixer_outputs, [density_up, density_down])
                if meta is not None:
                    mixed_combined = np.concatenate(
                        meta.mix(
                            mixer,
                            [input_potential_up, input_potential_down],
                            mixer_outputs,
                            xc.kinetic_potentials,
                            iteration=iteration,
                            join=np.concatenate,
                            split=lambda values: [values[:n_grid], values[n_grid:]],
                            densities=[density_up, density_down],
                        )
                    )
                else:
                    mixed_combined = mixer.mix(
                        input_combined,
                        output_combined if constraint is None else np.concatenate(mixer_outputs),
                        iteration=iteration,
                    )
            lap = timer.lap()
            selected_residual = (
                metrics.plain if settings.use_plain_residual else metrics.weighted
            )
            if dynamic_tolerance:
                # parsec.F90:1302-1311 with this loop's one joined SRE, or the per-channel ones (PARSEC_SPIN_SRE_TEST=max).
                diagonalization_tolerance = next_diagonalization_tolerance(
                    system.input.eigensolver, diagonalization_tolerance, metrics.tolerance_residuals
                )
            if callback is not None or exchange_term is not None or warm_start is not None:
                first_k = eigenvalues_by_spin_k[0][0].size
                record = SpinPolarizedSCFIteration(
                    iteration=iteration,
                    # PARSEC_FILTER_DEGREE_STALL: the NOTE of a restoration (once)
                    filter_degree_note=degree_schedule.take_note() + mixer_note(mixer),
                    weighted_residual=metrics.weighted,
                    plain_residual=metrics.plain,
                    energies=energies,
                    eigenvalues_up=tuple(
                        float(value) for value in eigenvalues_by_spin_k[0][0]
                    ),
                    eigenvalues_down=tuple(
                        float(value) for value in eigenvalues_by_spin_k[1][0]
                    ),
                    occupations_up=tuple(float(v) for v in occupations_up[:first_k]),
                    occupations_down=tuple(float(v) for v in occupations_down[:first_k]),
                    fermi_level=float(fermi_level),
                    diagonalization_seconds=lap.get("diagonalization", 0.0),
                    total_seconds=sum(lap.values()),
                    eigen_residual_max=residual_max,
                    density_symmetrization=symmetrization,
                    **hubbard_iteration_record(hubbard_state),
                    **(
                        {"next_eigensolver_tolerance": diagonalization_tolerance}
                        if dynamic_tolerance
                        else {}
                    ),
                    **({"level_refinement": True} if refining else {}),
                )
                history.append(record)
                if callback is not None:
                    callback(record)
            if iteration_state_callback is not None:
                iteration_state_callback(
                    SCFIterationFields(
                        iteration=iteration,
                        eigenvalues=pooled,
                        occupations=pooled_occupations,
                        representations=np.empty(0, dtype=np.int32),
                        wavefunctions=None,
                        density=density_up + density_down,
                        next_effective_potential=0.5
                        * (mixed_combined[:n_grid] + mixed_combined[n_grid:]),
                        spin=(
                            IterationChannelFields(
                                eigenvalues_up,
                                occupations_up,
                                density_up,
                                mixed_combined[:n_grid],
                            ),
                            IterationChannelFields(
                                eigenvalues_down,
                                occupations_down,
                                density_down,
                                mixed_combined[n_grid:],
                            ),
                        ),
                        k_points=k_points,
                        k_weights=weights,
                    )
                )
            last_inputs = (input_potential_up, input_potential_down)
            if refining:
                # As run_scf: the mixed potentials of the level iteration seed what follows.
                input_potential_up = mixed_combined[:n_grid]
                input_potential_down = mixed_combined[n_grid:]
                converged = True
                break
            if iteration == 1:
                first_residual = selected_residual
            met = selected_residual < criterion_scale * (
                settings.convergence_criterion
                if warm_start is None and convergence_criterion is None
                else loop_criterion(warm_start, criterion, first_residual)
            )
            if constraint is not None and constraint.holds():
                # (no iteration converges while the penalty on the moments is held)
                met = False
            if met and guard is not None and (fock_exact or not fock_loop):
                # Test 2 of the guard: the channel densities keep the symmetry the sectors assume.  As on a
                # cluster, noise shrinks with the residual and a broken state keeps its asymmetry: between the
                # tolerance and the noise bound the loop goes on to a criterion ten times tighter (not a looser
                # inner loop of the Fock loop, which its tests at the end only measure).
                met_criterion = True
                asymmetry = guard.density_symmetry_measure((density_up, density_down), system.grid.volume_element)
                guard_values.setdefault("kpoint_guard_density_asymmetry_first", asymmetry)
                if (
                    DENSITY_SYMMETRY_TOLERANCE <= asymmetry < DENSITY_SYMMETRY_NOISE_BOUND
                    and symmetry_tightenings < DENSITY_SYMMETRY_TIGHTENINGS
                    and (last_asymmetry is None or asymmetry <= 0.5 * last_asymmetry)
                    and iteration < settings.max_iterations
                ):
                    symmetry_tightenings += 1
                    last_asymmetry = asymmetry
                    criterion_scale *= 0.1
                    met = False
            if met and level_tolerance is not None:
                # V_in stays: the next iteration solves the same Hamiltonians (level passes).
                refining = True
                continue
            input_potential_up = mixed_combined[:n_grid]
            input_potential_down = mixed_combined[n_grid:]
            # PARSEC_FILTER_DEGREE_STALL (SCF/filter_degree.py): the degree lowered near convergence, and the
            # starting degree back where the loop stalls after that
            filter_degree = degree_schedule.after_iteration(
                iteration,
                metrics.weighted,
                (
                    # PARSEC_APPROACH_CRITERION=auto or fortran: the multiple of the criterion of this loop (that of
                    # Relaxation_SCF_Upscale, of an inner loop of a Fock loop), as the loop without spin; off keeps
                    # the multiple of the final criterion this loop took before
                    approach_factor() * criterion
                    if convergence_criterion is not None
                    and settings.convergence_criterion_approach is None
                    and approach_criterion_setting() != "off"
                    else settings.approach_criterion
                ),
                settings.degree_decrease_after,
            )
            # PARSEC_FILTER_DEGREE_PLAN (Eigensolvers/filter_plan.py): the occupied level of both channels
            degree_schedule.note_levels(pooled, pooled_occupations)
            if met:
                converged = True
                break
            if constraint is not None and constraint.after_iteration(iteration, float(metrics.weighted), mixer):
                if callback is not None:
                    callback(constraint_record(constraint))
            if meta is not None:
                meta.advance()
        # a loop that met its criterion and ran out of iterations while tightening it (test 2) has converged
        converged = converged or met_criterion
        if guard is not None:
            # Tests 2 and 3 of the guard at the end of the loop: the densities, and (Fermi-Dirac occupations) no
            # fractional occupation in a multiplet across the sectors.
            asymmetry = guard.density_symmetry_measure((density_up, density_down), system.grid.volume_element)
            guard_values["kpoint_guard_density_asymmetry"] = asymmetry
            guard_values["kpoint_guard_tightenings"] = float(symmetry_tightenings)
            report = (
                guard.density_symmetry_report((density_up, density_down), system.grid.volume_element)
                if asymmetry >= DENSITY_SYMMETRY_TOLERANCE
                else None
            )
            if settings.fixed_occupations is None:
                guard_values["kpoint_guard_fractional_share"] = guard.fractional_measure(by_task, occupations_by_task)
            if report is None and settings.fixed_occupations is None:
                report = guard.fractional_report(by_task, occupations_by_task)
                if report is not None and converged and not fock_loop and stability_probe is not None and (
                    stability_probe.defers()
                ):
                    # PARSEC_SPIN_SECTOR_STABILITY=auto: test 3 puts its report aside too (a converged loop)
                    stability_probe.deferred.append(("the SCF loop", report, 0, dict(guard_values)))
                    report = None
            if report is None and settings.fixed_occupations is None and not fock_loop:
                # Fractional degenerate levels of one sector, which test 3 does not count (PARSEC_SPIN_GUARD_DOUBLETS,
                # as on the abelian sectors of a cluster or a Gamma cell): note keeps the result and says so, stop
                # sends the loop to one task per k-point, off does not look.
                from ..acceleration.SCF.spin_sectors import spin_guard_doublets_setting

                doublet_mode = spin_guard_doublets_setting()
                found = (
                    guard.sector_doublet_report(by_task, occupations_by_task)
                    if doublet_mode != "off"
                    else None
                )
                if found is not None and doublet_mode == "stop":
                    report = found
                elif found is not None and stability_probe is not None:
                    # (the doublet note: a reason of the stability test of the sectors)
                    stability_probe.doublet = found
                if found is not None and doublet_mode != "stop" and callback is not None:
                    from ..models import SpinSectorFallbackRecord

                    callback(
                        SpinSectorFallbackRecord(
                            stage="the SCF loop",
                            largest_fractional_occupation=found.largest,
                            tolerance=found.tolerance,
                            multiplets=tuple(found.lines),
                            reason=found.reason,
                            measure=found.measure,
                            route="kpoint_doublet",
                            doublet=True,
                        )
                    )
            if fock_loop:
                # what the tests measured at the end of this inner loop of the Fock loop (the last guarded loop's
                # values reach the result of the Fock loop: run_periodic_hybrid_scf)
                previous = projector_cache.get(_FOCK_GUARD_KEY) or {}
                projector_cache[_FOCK_GUARD_KEY] = {
                    "values": dict(guard_values),
                    "loops": int(previous.get("loops", 0)) + 1,
                    "exact": bool(fock_exact),
                    "failed": int(previous.get("failed", 0)) + int(report is not None),
                }
            if report is not None and not fock_loop:
                raise KPointSectorsAbandoned("the SCF loop", report, measured=guard_values)
            if report is not None and fock_exact:
                raise KPointSectorsAbandonedInFockLoop(
                    "an inner loop of the Fock loop at the final criterion", report, measured=guard_values
                )
        nonlocal_force = None
        if force_terms is not None:
            # the orbitals and occupations of the last step belong together
            force_terms.set_occupations(occupations_by_task)
            nonlocal_force = np.sum(solver.extras(), axis=0)
            force_terms.clear()
        timings = _run_timings(system, timer, solver, started, levels)
        if guard_values:
            timings.detail.update(guard_values)
        k_wavefunctions = (
            tuple(
                tuple(
                    kept_vectors(
                        solver,
                        spin * n_kpoints + k,
                        "the orbitals of every k-point (keep_wavefunctions)",
                    )
                    if keep_vectors is None
                    else keep_vectors(solver, spin * n_kpoints + k)
                    for k in range(n_kpoints)
                )
                for spin in range(2)
            )
            if keep_wavefunctions
            else None
        )
        states = solver.export_states() if keep_states else None
        if stability_probe is not None and converged and not fock_loop:
            # the opt-in stability tests (acceleration/SCF/kpoint_spin_stability.py): what the test of this state needs,
            # taken while the solver holds its states (after what the result reads of them)
            from types import SimpleNamespace

            stability_probe.collect(SimpleNamespace(
                system=system, solver=solver, job=job, occupy=occupy,
                # (a loop in the sectors of its k-points whose guard tests an assumed invariance)
                sectors=callable(getattr(solver, "guarded_tasks", None)) and bool(solver.guarded_tasks()),
                solver_type=type(solver).__name__,
                backend=kpoint_backend(system) if backend is None else backend,
                n_kpoints=n_kpoints, weighting=weighting, filter_degree=filter_degree,
                tolerance=diagonalization_tolerance if dynamic_tolerance else None,
                working=number_of_states + int(_eigval_settings(system, filter_degree).safety_buffer),
                inputs=last_inputs, hartree_potential=hartree_potential, by_task=by_task,
                occupations_by_task=occupations_by_task, densities=(density_up, density_down),
                fermi_level=fermi_level, energies=energies, pooled_occupations=pooled_occupations,
                state_weights=state_weights, hubbard=hubbard, hubbard_state=hubbard_state, callback=callback,
                density_symmetry=density_symmetry,
                iteration_state_callback=iteration_state_callback,
            ))
    # What the forces (Forces.periodic, Forces.wire_slab) and the next ionic
    # step read: the last iteration's input potentials (of the kept orbitals),
    # the mixed potentials, the exchange-correlation and Hartree potentials.
    kept = (
        {
            "scf_input_potentials": last_inputs,
            "next_potentials": (input_potential_up, input_potential_down),
            "xc_potentials": (xc.potential_up, xc.potential_down),
            "scf_hartree_potential": electrostatic_hartree(system, hartree_potential),
        }
        if keep_wavefunctions or force_terms is not None
        else {}
    )

    dispersion = None
    if dispersion_wanted(settings, converged):
        dispersion, energies = dispersion_after_convergence(
            system, density_up + density_down, energies
        )
    return SpinPolarizedSinglePointResult(
        converged=converged,
        iterations=iteration,
        atoms=system.atoms,
        electron_count=system.electron_count,
        eigenvalues_up=eigenvalues_up,
        eigenvalues_down=eigenvalues_down,
        occupations_up=occupations_up,
        occupations_down=occupations_down,
        wavefunctions_up=np.empty((n_grid, 0)),
        wavefunctions_down=np.empty((n_grid, 0)),
        fermi_level=fermi_level,
        density_up=density_up,
        density_down=density_down,
        energies=energies,
        occupation_weight=weight,
        k_points=k_points,
        k_weights=weights,
        timings=timings,
        scf_potentials={
            "potential_up": output_potential_up,
            "potential_down": output_potential_down,
        },
        k_wavefunctions=k_wavefunctions,
        hubbard=hubbard_state,
        dispersion=dispersion,
        **kept,
        history=history,
        eigensolver_state=states,
        **({} if meta is None else {"meta_gga": meta.record()}),
        nonlocal_forces=nonlocal_force,
    )


__all__ = ["run_scf_kpoints", "run_scf_kpoints_spin_polarized"]
