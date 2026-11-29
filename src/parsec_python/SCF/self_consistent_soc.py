"""Self-consistent spin-orbit coupling: Fortran's ``SO_from_scratch``.

Unlike :mod:`~parsec_python.Eigensolvers.perturbative_soc` (SOC added as a
one-shot small-matrix diagonalization after an ordinary scalar SCF
converges -- PARSEC's default, cheaper ``SCF_SO=false`` path), this module
puts the spin-orbit term directly in the Hamiltonian from the first SCF
iteration, using :class:`~parsec_python.Hamiltonian.spinor_operator.SpinorKohnShamHamiltonian`
as a matrix-free operator inside the same Chebyshev-filtered-subspace
eigensolver the scalar path already uses.

Both spinor components share one spin-unpolarized effective potential
``V_eff = V_ion,local + V_H[rho] + V_xc[rho]`` (the ordinary
:meth:`~parsec_python.SCF.single_point.PreparedSinglePointSystem.evaluate_xc`,
unchanged) -- this is ``SO_from_scratch`` *without* ``Non_Collinear_magnetism``,
matching the module docstring of :mod:`~parsec_python.Hamiltonian.spinor_operator`.
Combining self-consistent SOC with *collinear* spin polarization is
:mod:`~parsec_python.SCF.self_consistent_soc_spin_polarized`, a separate
driver built on the same :class:`~parsec_python.Hamiltonian.spinor_operator.SpinorKohnShamHamiltonian`
with its ``xc_delta`` field populated; fully non-collinear magnetism (a
rotating local moment / off-diagonal spin-density-matrix term) is still not
implemented.

The nonlinear map is the same shape as the scalar path,
``V_in -> eigensolver -> occupations -> rho -> (V_H,V_xc) -> V_out -> mix``,
except the eigensolver diagonalizes one ``2*n_grid``-dimensional complex
Hermitian operator instead of a real ``n_grid``-dimensional one, and each of
its ``2*n_grid``-length eigenvectors is one (already SOC-split) spinor state
holding at most one electron (``degeneracy=1``, matching
:mod:`~parsec_python.SCF.spin_polarized`'s pooled-channel convention, not
the unpolarized path's implicit factor of two).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..Eigensolvers import (
    ChebDavSettings,
    ChebFFSettings,
    EigvalSettings,
    EigvalState,
    SubspaceSettings,
    solve_eigval,
)
from ..Eigensolvers.perturbative_soc import AtomSpinOrbitProjectors
from ..Energy import total_energy_no_degeneracy
from ..Hamiltonian.spinor_operator import SpinorKohnShamHamiltonian
from ..Mixer import make_mixer, potential_residual_metrics
from ..Occupations import fermi_occupations
from ..SCF.single_point import (
    PreparedSinglePointSystem,
    first_diagonalization_tolerance,
    iterative_solver_fields,
    solver_option_fields,
    next_diagonalization_tolerance,
    preconditioner_neighbors,
    state_for_new_potential,
)
from ..models import SelfConsistentSOCIteration, SelfConsistentSOCResult
from .stage_timer import StageTimer


def spinor_density_from_orbitals(
    spinors: np.ndarray,
    occupations: np.ndarray,
    volume_element: float,
) -> np.ndarray:
    """``rho = 1/dV * sum_n f_n * (|psi_n,up|**2 + |psi_n,down|**2)``.

    ``spinors`` is ``(2*n_grid, n_states)`` complex; each column is
    Euclidean-normalized as a *whole* 2-component spinor (the up and down
    halves do not separately normalize to 1), matching the eigensolver's
    convention for :class:`SpinorKohnShamHamiltonian`.
    """
    spinors = np.asarray(spinors)
    if spinors.ndim != 2 or spinors.shape[0] % 2:
        raise ValueError("spinors must have shape (2*n_grid, n_states)")
    occupations = np.asarray(occupations, dtype=float)
    if occupations.shape != (spinors.shape[1],):
        raise ValueError("occupation count does not match the spinor columns")
    if volume_element <= 0:
        raise ValueError("volume_element must be positive")
    n_grid = spinors.shape[0] // 2
    psi_up = spinors[:n_grid, :]
    psi_down = spinors[n_grid:, :]
    weighted = (np.abs(psi_up) ** 2 + np.abs(psi_down) ** 2) * occupations[None, :]
    return np.sum(weighted, axis=1) / volume_element


_StageTimer = StageTimer


def _number_of_states(system: PreparedSinglePointSystem) -> int:
    """States requested from the ``2*n_grid``-dimensional spinor eigensolver.

    Each spinor state holds at most one electron (no spin degeneracy: spin
    is already explicit in the 2-component eigenvector), so this sizes like
    :mod:`~parsec_python.SCF.spin_polarized`'s per-channel count, not the
    unpolarized path's ``N_e/2``-orbital sizing.
    """
    requested = system.input.scf.number_of_states
    if requested is None:
        requested = int(np.ceil(system.electron_count)) + 6
    requested = int(requested)
    if requested + system.input.eigensolver.subspace_buffer >= 2 * system.grid.size:
        raise ValueError("the grid is too small for the requested states and eigensolver buffer")
    return requested


def _eigval_settings(
    system: PreparedSinglePointSystem, filter_degree: int, tolerance: float | None = None
) -> EigvalSettings:
    # ``tolerance`` replaces Diag_Tolerance (Dynamic_Diag_Tol); CHEBFF and
    # SUBSPACE use none, ARPACK and DIAGLA do.
    eigensolver_settings = system.input.eigensolver
    if tolerance is None:
        tolerance = eigensolver_settings.tolerance
    chebff_options, chebdav_options, subspace_options = solver_option_fields(
        eigensolver_settings, tolerance, filter_degree
    )
    if eigensolver_settings.method in ("arpack", "diagla"):
        # The complex ARPACK (znaupd) and zdiagla_diag paths.
        return EigvalSettings(
            **iterative_solver_fields(
                eigensolver_settings,
                tolerance,
                preconditioner_neighbors(system, eigensolver_settings),
            ),
            safety_buffer=eigensolver_settings.working_buffer,
            initial_method=eigensolver_settings.method,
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
    if eigensolver_settings.method != "chebff":
        raise NotImplementedError(
            f"Eigensolver={eigensolver_settings.method!r} is not supported for "
            "self-consistent SOC; only 'chebff' has a complex-capable trial "
            "basis and internal working arrays (CHEBDAV's are real-only)"
        )
    return EigvalSettings(
        safety_buffer=eigensolver_settings.working_buffer,
        initial_method="chebff",
        chebff=ChebFFSettings(
            polynomial_degree=eigensolver_settings.first_filter_degree,
            filter_cycles=eigensolver_settings.first_filter_cycles,
            lanczos_steps=10,
            block_size=eigensolver_settings.matvec_block_size,
            reset_recurrence_per_block=False,
            random_seed=eigensolver_settings.random_seed,
            **chebff_options,
        ),
        chebdav=ChebDavSettings(),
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


def _default_spinor_hamiltonian_builder(scalar_hamiltonian, soc_projectors):
    return SpinorKohnShamHamiltonian(
        scalar_hamiltonian.negative_laplacian,
        scalar_hamiltonian.effective_potential,
        scalar_hamiltonian.nonlocal_operator,
        soc_projectors,
    )


def initial_spinor_potentials(system, warm_start, timer):
    """``(hartree_potential, input_potential)`` of the first iteration.

    Without a warm start these are the Hartree and exchange-correlation potentials of the superposed atomic densities.
    With one (:class:`~parsec_python.SCF.single_point.SCFWarmStart`, the previous structure of a relaxation or dynamics
    run) the first input potential is the last mixed one of that structure with its ionic part exchanged, and the
    previous Hartree potential starts the first Poisson solve; no density is needed before the first eigensolve.  The
    atomic extrapolation (``density_guess``) replaces the Hartree and exchange-correlation parts by those of the
    guessed density.  Both spinor components share the potential, so this is the scalar construction of
    :func:`~parsec_python.SCF.single_point.run_scf`.
    """

    ionic_potential = system.ionic_potential
    if warm_start is None:
        with timer.stage("setup_potentials"):
            hartree_potential = system.solve_hartree(
                system.initial_density, initial_potential=-ionic_potential
            ).potential
            xc = system.evaluate_xc(system.initial_density)
        return hartree_potential, ionic_potential + hartree_potential + xc.potential
    hartree_potential = np.array(warm_start.hartree_potential, dtype=np.float64)
    input_potential = np.array(warm_start.input_potential, dtype=np.float64)
    if warm_start.density_guess is not None:
        guess = np.array(warm_start.density_guess, dtype=np.float64)
        with timer.stage("setup_potentials"):
            hartree_potential = system.solve_hartree(guess, initial_potential=hartree_potential).potential
            moved_xc = system.evaluate_xc(guess)
        input_potential = (
            input_potential
            + (hartree_potential + moved_xc.potential)
            - np.array(warm_start.hxc_reference, dtype=np.float64)
        )
    return hartree_potential, input_potential


def first_iteration_degree(warm_start, filter_degree: int, iteration: int) -> int:
    """The filter degree of an iteration: a warm start with an extrapolated potential filters harder at first."""

    first = getattr(warm_start, "first_iteration_degree", None) if iteration == 1 else None
    return filter_degree if first is None else max(filter_degree, int(first))


def run_self_consistent_soc(
    system: PreparedSinglePointSystem,
    soc_projectors: tuple[AtomSpinOrbitProjectors, ...],
    *,
    callback: Callable[[SelfConsistentSOCIteration], None] | None = None,
    eigenproblem_solver: Callable[..., object] | None = None,
    spinor_hamiltonian_builder: Callable[..., object] | None = None,
    orbital_density_builder: Callable[..., np.ndarray] | None = None,
    mixer_factory: Callable[..., object] | None = None,
    total_energy_evaluator: Callable[..., object] | None = None,
    initial_potential: np.ndarray | None = None,
    iteration_state_callback: Callable[[object], None] | None = None,
    initial_eigensolver_state: object | None = None,
    synchronize: Callable[[], None] | None = None,
    to_host: Callable[[object], np.ndarray] | None = None,
    warm_start=None,
    keep_eigensolver_state: bool = False,
) -> SelfConsistentSOCResult:
    """Run self-consistent-SOC PARSEC-style potential mixing.

    ``warm_start`` (:class:`~parsec_python.SCF.single_point.SCFWarmStart`) continues from the loop of the previous
    structure of a relaxation or dynamics run: its last mixed potential, its Hartree potential and its eigensubspace,
    which the first iteration filters instead of solving the eigenproblem from random vectors.

    ``soc_projectors`` is
    :func:`~parsec_python.Eigensolvers.perturbative_soc.build_spin_orbit_projectors`'s
    output for ``system``'s atoms/pseudopotentials/specifications; an empty
    tuple degenerates this to an (expensive, real-eigenvalue-pair-doubled)
    ordinary scalar calculation, which is not a useful way to invoke this
    function but is not rejected -- the physics is well-defined either way.

    Requires ``system.input.scf.xc_functional`` supported by
    :meth:`~parsec_python.SCF.single_point.PreparedSinglePointSystem.evaluate_xc`
    (``'ca'`` or ``'pbe'``) and ``system.input.eigensolver.method == 'chebff'``.

    The five keyword-only callables mirror
    :func:`~parsec_python.SCF.single_point.run_scf`'s accelerated-backend
    injection points (all default to this module's/the reference's own
    behavior, so CPU callers see no change): ``eigenproblem_solver`` replaces
    :func:`~parsec_python.Eigensolvers.eigval.solve_eigval` (same
    ``(operator, requested_states, *, settings, state=None)`` call
    signature); ``spinor_hamiltonian_builder`` replaces the construction of
    :class:`~parsec_python.Hamiltonian.spinor_operator.SpinorKohnShamHamiltonian`
    from ``(scalar_hamiltonian, soc_projectors)`` -- an accelerated backend
    whose bound Hamiltonian does not expose raw
    ``negative_laplacian``/``nonlocal_operator`` attributes supplies its own
    complex spinor operator here instead; ``orbital_density_builder``
    replaces :func:`spinor_density_from_orbitals`; ``mixer_factory`` replaces
    :func:`~parsec_python.Mixer.make_mixer`, the mixer of ``Mixing_Method``
    (called as ``mixer_factory(system.input.mixing)``); ``total_energy_evaluator``
    replaces :func:`~parsec_python.Energy.total_energy_no_degeneracy`.

    ``initial_potential`` (Ry) is the potential of the first eigenproblem in
    place of the one of the initial density (``Restart_Run`` from a spin-orbit
    ``parsec.dat``, :mod:`parsec_python.SCF.restart`, or the warm start of an
    ionic step): no Hartree or XC evaluation before it, ``-V_ion`` starts the
    first Poisson solve.  ``initial_eigensolver_state`` is the subspace of a
    loop before (``result.eigensolver_state``), filtered again as the first
    SUBSPACE call of a new loop (``solver%firstfilt`` of ``parsec.F90``, see
    :func:`parsec_python.SCF.single_point.state_for_new_potential`); without
    it the first eigenproblem starts from random vectors.
    ``iteration_state_callback`` receives a
    :class:`parsec_python.SCF.single_point.SpinorIterationFields` after every
    iteration (``Save_Intermediate_*``, parsec.F90:1381-1402).

    ``synchronize`` is a device barrier called around every timed stage, and
    ``to_host`` converts the final spinors if the eigensolver keeps them on a
    device; the intermediate spinors then never leave it (``orbital_density_builder``
    reads them where they are), unless ``iteration_state_callback`` asks for
    them.  The seconds per stage are returned in ``result.timings``.  A
    device run keeps no ``eigensolver_state`` in its result (its subspace
    would hold device memory) unless ``keep_eigensolver_state``, which the
    loops of an ionic run ask for.

    Called without any of those callables, the loop asks
    :func:`~parsec_python.SCF.spinor_device.spinor_device_hooks` whether the
    acceleration package runs this calculation on a device, and takes them from it.
    """
    from .single_point import refuse_hubbard_and_dispersion
    from .spinor_device import spinor_device_hooks

    refuse_hubbard_and_dispersion(system, "run_self_consistent_soc", dispersion=False)
    if (
        eigenproblem_solver is None
        and spinor_hamiltonian_builder is None
        and orbital_density_builder is None
        and to_host is None
    ):
        hooks = spinor_device_hooks(system)
        if hooks is not None:
            eigenproblem_solver = hooks.eigenproblem_solver
            spinor_hamiltonian_builder = hooks.spinor_hamiltonian_builder
            orbital_density_builder = hooks.orbital_density_builder
            synchronize = hooks.synchronize if synchronize is None else synchronize
            to_host = hooks.to_host
            keep_eigensolver_state = keep_eigensolver_state or hooks.keep_eigensolver_state
    settings = system.input.scf
    timer = _StageTimer(synchronize)
    number_of_states = _number_of_states(system)
    ionic_potential = system.ionic_potential
    solve_eigenproblem = (
        solve_eigval if eigenproblem_solver is None else eigenproblem_solver
    )
    build_spinor_hamiltonian = (
        _default_spinor_hamiltonian_builder
        if spinor_hamiltonian_builder is None
        else spinor_hamiltonian_builder
    )
    build_orbital_density = (
        spinor_density_from_orbitals
        if orbital_density_builder is None
        else orbital_density_builder
    )
    build_mixer = make_mixer if mixer_factory is None else mixer_factory
    evaluate_total_energy = (
        total_energy_no_degeneracy
        if total_energy_evaluator is None
        else total_energy_evaluator
    )

    if warm_start is not None:
        # Andrew Grieder's ionic loops: the structure before
        hartree_potential, input_potential = initial_spinor_potentials(system, warm_start, timer)
    elif initial_potential is None:
        with timer.stage("setup_potentials"):
            initial_hartree = system.solve_hartree(
                system.initial_density, initial_potential=-ionic_potential
            )
            hartree_potential = initial_hartree.potential
            xc = system.evaluate_xc(system.initial_density)
            input_potential = ionic_potential + hartree_potential + xc.potential
    else:
        # restart_run.F90: the stored potential, -V_ion starts the Poisson solve.
        hartree_potential = -np.asarray(ionic_potential, dtype=np.float64)
        input_potential = np.array(initial_potential, dtype=np.float64)

    eigval_state: EigvalState | None = (
        state_for_new_potential(initial_eigensolver_state)
        if warm_start is None
        else warm_start.eigensolver_state
    )
    mixer = build_mixer(system.input.mixing)
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)

    eigenvalues = np.empty(0)
    occupations = np.empty(0)
    spinors = np.empty((2 * system.grid.size, 0), dtype=complex)
    fermi_level = float("nan")
    density = system.initial_density
    energies = None
    converged = False

    used_potential = input_potential
    for iteration in range(1, settings.max_iterations + 1):
        eigval_settings = _eigval_settings(
            system,
            first_iteration_degree(warm_start, filter_degree, iteration),
            diagonalization_tolerance if dynamic_tolerance else None,
        )
        used_potential = input_potential  # what enters this eigenproblem (the mixed one replaces it below)

        with timer.stage("hamiltonian"):
            scalar_hamiltonian = system.hamiltonian(input_potential)
            hamiltonian = build_spinor_hamiltonian(scalar_hamiltonian, soc_projectors)
            # getattr's default argument is evaluated eagerly, so
            # getattr(hamiltonian, "as_eigensolver_operator", hamiltonian.as_linear_operator)
            # would raise AttributeError on any hamiltonian lacking
            # as_linear_operator even when it has as_eigensolver_operator (as
            # the device spinor operators do, by design).  Branch explicitly instead.
            if hasattr(hamiltonian, "as_eigensolver_operator"):
                operator = hamiltonian.as_eigensolver_operator()
            else:
                operator = hamiltonian.as_linear_operator()
        # the previous iteration's orbitals are not needed again: free them before the
        # eigensolver allocates the next ones
        spinors = None
        with timer.stage("diagonalization"):
            solution = solve_eigenproblem(
                operator,
                number_of_states,
                settings=eigval_settings,
                state=eigval_state,
            )
        timer.add_counters("eig_", getattr(solution, "stats", None))
        eigval_state = solution.state
        eigenvalues = np.asarray(solution.eigenvalues, dtype=float)
        spinors = solution.vectors if to_host is not None else np.asarray(solution.vectors)

        occupation_result = fermi_occupations(
            eigenvalues,
            system.electron_count,
            settings.fermi_temperature_kelvin,
            degeneracy=1.0,
        )
        occupations = occupation_result.occupations
        fermi_level = occupation_result.fermi_level

        with timer.stage("density"):
            density = build_orbital_density(
                spinors, occupations, system.grid.volume_element
            )
            symmetrization = ()
            if getattr(system, "density_symmetry", None) is not None:
                # Symmetrize_Charge_Density: symm_scalar after newrho.
                from .kpoints_soc import _symmetrized

                symmetrized, symmetrization = _symmetrized(
                    system, {"density": density}, False
                )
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

            energies = evaluate_total_energy(
                eigenvalues,
                occupations,
                density,
                input_potential,
                ionic_potential,
                hartree_potential,
                xc.potential,
                xc.total_energy,
                system.ion_ion_energy,
                system.grid.volume_element,
                alpha_z_energy=system.alpha_z_energy,
            )

            mixed_potential = mixer.mix(input_potential, output_potential, iteration=iteration)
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
                    weighted_residual=metrics.weighted,
                    plain_residual=metrics.plain,
                    energies=energies,
                    eigenvalues=tuple(float(value) for value in eigenvalues),
                    occupations=tuple(float(value) for value in occupations),
                    fermi_level=float(fermi_level),
                    density_symmetrization=symmetrization,
                    **(
                        {"next_eigensolver_tolerance": diagonalization_tolerance}
                        if dynamic_tolerance
                        else {}
                    ),
                )
            )
        if (
            iteration > settings.degree_decrease_after
            and metrics.weighted < settings.approach_criterion
            and filter_degree > minimum_filter_degree
        ):
            filter_degree -= 1
        if iteration_state_callback is not None:
            from .single_point import SpinorIterationFields

            # The files of the iteration hold host spinors (a device run downloads them).
            host_spinors = spinors if to_host is None else np.asarray(to_host(spinors))
            iteration_state_callback(
                SpinorIterationFields(
                    iteration=iteration,
                    eigenvalues=eigenvalues,
                    occupations=occupations,
                    spinors=host_spinors,
                    parsec_dat_fields=_parsec_dat_fields(
                        mixed_potential, host_spinors, occupations, system.grid.volume_element
                    ),
                )
            )
        last_input_potential = input_potential
        input_potential = mixed_potential
        if selected_residual < settings.convergence_criterion:
            converged = True
            break

    from .single_point import dispersion_after_convergence, dispersion_wanted
    dispersion = None
    if dispersion_wanted(settings, converged):
        # efvdw.f90 after a converged loop: the TS correction of the density.
        dispersion, energies = dispersion_after_convergence(system, density, energies)
    if to_host is not None:
        with timer.stage("final_download"):
            spinors = np.asarray(to_host(spinors))
    return SelfConsistentSOCResult(
        converged=converged,
        iterations=iteration,
        atoms=system.atoms,
        electron_count=system.electron_count,
        eigenvalues=eigenvalues,
        occupations=occupations,
        spinors=spinors,
        fermi_level=fermi_level,
        density=density,
        energies=energies,
        timings=dict(timer.seconds),
        # The fields of the forces (parsec_python.Forces.spin_orbit).
        scf_input_potential=last_input_potential,
        scf_output_potential=output_potential,
        xc_potential=xc.potential,
        dispersion=dispersion,
        parsec_dat_fields=_parsec_dat_fields(
            input_potential, spinors, occupations, system.grid.volume_element
        ),
        # pot%vnew and the spinors: where the next structure of an ionic loop
        # starts.
        next_potential=input_potential,
        eigensolver_state=eigval_state if to_host is None or keep_eigensolver_state else None,
        input_effective_potential=used_potential,
        output_effective_potential=output_potential,
        next_effective_potential=input_potential,
        hartree_potential=hartree_potential,
    )


def _parsec_dat_fields(potential, spinors, occupations, volume_element) -> dict:
    """``vnew(:,1:2)`` and ``rho(:,2:3)`` of ``wfnsave.F90`` (``stype(2) = 2``).

    The isolated spin-orbit loop has one potential for both components; the
    densities are those of the up and down components of the spinors.
    """

    from .self_consistent_soc_spin_polarized import spinor_spin_densities

    if not isinstance(spinors, np.ndarray) or not isinstance(potential, np.ndarray):
        # An accelerated caller may keep its spinors on a device; parsec.dat
        # then says that the result keeps no fields (the run is not changed).
        return None
    potential = np.asarray(potential, dtype=np.float64)
    up, down = spinor_spin_densities(spinors, occupations, volume_element)
    return {"kind": 2, "potentials": (potential, potential.copy()), "densities": (up, down)}


__all__ = [
    "first_iteration_degree",
    "initial_spinor_potentials",
    "run_self_consistent_soc",
    "spinor_density_from_orbitals",
]
