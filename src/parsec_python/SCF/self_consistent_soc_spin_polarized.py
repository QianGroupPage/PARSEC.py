"""Self-consistent spin-orbit coupling combined with collinear spin
polarization (Fortran's ``SO_from_scratch``/``SCF_SO`` together with
``Spin_Polarization``).

Fortran's own input parser requires ``Spin_Polarization=true`` whenever any
species has ``SO_PSP=true``, even under ``SCF_SO`` (``usrinputfile.F90``:
``if (p_pot%is_so) ... if (nspin==1) ... ierr=151``) -- there is no Fortran
input that runs self-consistent SOC without collinear spin machinery
alongside it. :mod:`~parsec_python.SCF.self_consistent_soc` (this module's
prerequisite) implements the simpler spin-unpolarized case anyway, since a
system with zero net moment converges to the same physics either way (see
``examples/0d_AuH/reduced_self_consistent_soc``); this module adds the
piece needed for a system with nonzero net moment.

Physically, one extra term is needed relative to
:mod:`self_consistent_soc`: the exchange-correlation potential built from
the *spinor-projected* spin density (``rho_up(r) = sum_n f_n |psi_up,n(r)|^2``,
``rho_down(r)`` likewise) is no longer spin-independent.
the spin-polarized XC functional (LSDA, or collinear PBE via
:meth:`~parsec_python.SCF.single_point.PreparedSinglePointSystem.evaluate_xc_spin_polarized`)
splits it into
``V_xc,avg = (V_xc,up + V_xc,down)/2`` (added to the ordinary spin-unpolarized
effective potential shared by both spinor channels, exactly as in
:mod:`self_consistent_soc`) and ``V_xc,delta = (V_xc,up - V_xc,down)/2`` (a
new diagonal collinear Zeeman-like term, ``+V_xc,delta`` on the up channel
and ``-V_xc,delta`` on the down channel --
:class:`~parsec_python.Hamiltonian.spinor_operator.SpinorKohnShamHamiltonian`'s
``xc_delta`` field). The spin-orbit L.S term itself
(:mod:`~parsec_python.Eigensolvers.perturbative_soc`'s projectors, applied via
``apply_lzsz``/``apply_lsxy``) is unchanged.

This is still not full non-collinear magnetism (Fortran's
``Non_Collinear_magnetism`` flag): the local moment is always aligned along
z (the spinor's own up/down projection axis), never a rotating vector field,
and there is no off-diagonal spin-density-matrix term. Periodic (k-point)
self-consistent SOC combined with spin polarization is also not
implemented -- see :mod:`~parsec_python.SCF.kpoints_soc`'s module docstring.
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
from ..Energy import total_energy_no_degeneracy_spin_polarized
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
from ..SCF.spin_polarized import _weighted_initial_polarization
from ..models import SelfConsistentSOCIteration, SelfConsistentSOCResult


def spinor_spin_densities(
    spinors: np.ndarray,
    occupations: np.ndarray,
    volume_element: float,
) -> tuple[np.ndarray, np.ndarray]:
    """``(rho_up, rho_down)`` from stacked spinor eigenvectors.

    Unlike :func:`~parsec_python.SCF.self_consistent_soc.spinor_density_from_orbitals`
    (which returns only the summed total density), each spinor component's
    own projected density is kept separate -- the input to
    the spin-polarized XC functional.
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
    density_up = (np.abs(psi_up) ** 2) @ occupations / volume_element
    density_down = (np.abs(psi_down) ** 2) @ occupations / volume_element
    return density_up, density_down


def _number_of_states(system: PreparedSinglePointSystem) -> int:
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


def run_self_consistent_soc_spin_polarized(
    system: PreparedSinglePointSystem,
    soc_projectors: tuple[AtomSpinOrbitProjectors, ...],
    *,
    callback: Callable[[SelfConsistentSOCIteration], None] | None = None,
    initial_potential: tuple[np.ndarray, np.ndarray] | None = None,
    iteration_state_callback: Callable[[object], None] | None = None,
    initial_eigensolver_state: object | None = None,
    warm_start=None,
    eigenproblem_solver: Callable[..., object] | None = None,
    spinor_hamiltonian_builder: Callable[..., object] | None = None,
    spin_density_builder: Callable[..., tuple] | None = None,
    to_host: Callable[[object], np.ndarray] | None = None,
    keep_eigensolver_state: bool = False,
) -> SelfConsistentSOCResult:
    """Run self-consistent SOC combined with collinear spin polarization.

    ``eigenproblem_solver``, ``spinor_hamiltonian_builder`` (called with ``xc_delta=``), ``spin_density_builder``
    (``(spinors, occupations, volume_element) -> (rho_up, rho_down)``) and ``to_host`` are the
    device pieces of :func:`~parsec_python.SCF.self_consistent_soc.run_self_consistent_soc`; without any of them the
    loop asks :func:`~parsec_python.SCF.spinor_device.spinor_device_hooks` for them.  The orbitals stay on the device
    through the iterations and come to the host once at the end (every iteration for
    ``iteration_state_callback``); ``keep_eigensolver_state`` keeps the device subspace in the result.

    ``warm_start`` (:class:`~parsec_python.SCF.single_point.SCFWarmStart`, whose ``input_potential`` is the pair
    ``(V_up, V_down)``) continues from the loop of the previous structure of a relaxation or dynamics run: its mixed
    potentials, Hartree potential and eigensubspace.

    Requires ``system.input.scf.spin_polarized`` and
    ``system.input.scf.self_consistent_spin_orbit`` both set, and
    ``xc_functional`` either ``'ca'`` (LSDA) or ``'pbe'`` (collinear
    spin-polarized PBE with the spinor-projected spin densities).
    ``initial_potential`` are the up and down potentials of the first
    iteration (``Restart_Run`` from a spin-orbit ``parsec.dat``, or the warm
    start of an ionic step), ``initial_eigensolver_state`` the subspace of a
    loop before, as in
    :func:`parsec_python.SCF.self_consistent_soc.run_self_consistent_soc`.
    ``iteration_state_callback`` receives a
    :class:`parsec_python.SCF.single_point.SpinorIterationFields` after every
    iteration (``Save_Intermediate_*``, parsec.F90:1381-1402).
    """
    from .single_point import refuse_hubbard_and_dispersion
    from .spinor_device import spinor_device_hooks

    refuse_hubbard_and_dispersion(
        system, "run_self_consistent_soc_spin_polarized", dispersion=False
    )
    if (
        eigenproblem_solver is None
        and spinor_hamiltonian_builder is None
        and spin_density_builder is None
        and to_host is None
    ):
        hooks = spinor_device_hooks(system)
        if hooks is not None:
            eigenproblem_solver = hooks.eigenproblem_solver
            spinor_hamiltonian_builder = hooks.spinor_hamiltonian_builder
            spin_density_builder = hooks.spin_density_builder
            to_host = hooks.to_host
            keep_eigensolver_state = keep_eigensolver_state or hooks.keep_eigensolver_state
    solve_eigenproblem = solve_eigval if eigenproblem_solver is None else eigenproblem_solver
    build_spin_densities = spinor_spin_densities if spin_density_builder is None else spin_density_builder
    settings = system.input.scf
    if not settings.spin_polarized:
        raise ValueError(
            "run_self_consistent_soc_spin_polarized requires "
            "SCFSettings.spin_polarized=True"
        )
    if not settings.self_consistent_spin_orbit:
        raise ValueError(
            "run_self_consistent_soc_spin_polarized requires "
            "SCFSettings.self_consistent_spin_orbit=True"
        )

    number_of_states = _number_of_states(system)
    ionic_potential = system.ionic_potential
    n_grid = system.grid.size

    polarization = _weighted_initial_polarization(system)
    density_up = 0.5 * (1.0 + polarization) * system.initial_density
    density_down = 0.5 * (1.0 - polarization) * system.initial_density

    if initial_potential is None and warm_start is None:
        initial_hartree = system.solve_hartree(
            density_up + density_down, initial_potential=-ionic_potential
        )
        hartree_potential = initial_hartree.potential
        xc = system.evaluate_xc_spin_polarized(density_up, density_down)
        input_potential_up = ionic_potential + hartree_potential + xc.potential_up
        input_potential_down = ionic_potential + hartree_potential + xc.potential_down
    elif warm_start is not None:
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

    eigval_state: EigvalState | None = (
        state_for_new_potential(initial_eigensolver_state)
        if warm_start is None
        else warm_start.eigensolver_state
    )
    mixer = make_mixer(system.input.mixing)
    filter_degree = system.input.eigensolver.filter_degree
    minimum_filter_degree = max(10, system.input.eigensolver.filter_degree_delta + 1)
    # Dynamic_Diag_Tol: 0.1 for the first iteration (parsec.F90:1106-1111).
    dynamic_tolerance = system.input.eigensolver.dynamic_tolerance
    diagonalization_tolerance = first_diagonalization_tolerance(system.input.eigensolver)

    eigenvalues = np.empty(0)
    occupations = np.empty(0)
    spinors = np.empty((2 * n_grid, 0), dtype=complex)
    fermi_level = float("nan")
    density_up_out = density_up
    density_down_out = density_down
    energies = None
    converged = False

    for iteration in range(1, settings.max_iterations + 1):
        eigval_settings = _eigval_settings(
            system,
            filter_degree,
            diagonalization_tolerance if dynamic_tolerance else None,
        )

        effective_potential_avg = 0.5 * (input_potential_up + input_potential_down)  # what enters this eigenproblem
        xc_delta = 0.5 * (input_potential_up - input_potential_down)

        scalar_hamiltonian = system.hamiltonian(effective_potential_avg)
        if spinor_hamiltonian_builder is None:
            hamiltonian = SpinorKohnShamHamiltonian(
                scalar_hamiltonian.negative_laplacian,
                scalar_hamiltonian.effective_potential,
                scalar_hamiltonian.nonlocal_operator,
                soc_projectors,
                xc_delta=xc_delta,
            )
        else:
            hamiltonian = spinor_hamiltonian_builder(scalar_hamiltonian, soc_projectors, xc_delta=xc_delta)
        operator = (
            hamiltonian.as_eigensolver_operator()
            if hasattr(hamiltonian, "as_eigensolver_operator")
            else hamiltonian.as_linear_operator()
        )
        spinors = None  # the orbitals of the iteration before are not needed again
        solution = solve_eigenproblem(
            operator,
            number_of_states,
            settings=eigval_settings,
            state=eigval_state,
        )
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

        density_up_out, density_down_out = build_spin_densities(
            spinors, occupations, system.grid.volume_element
        )
        symmetrization = ()
        if getattr(system, "density_symmetry", None) is not None:
            # Symmetrize_Charge_Density: isp = 1 (reported), 2 and 3.
            from .kpoints_soc import _symmetrized

            symmetrized, symmetrization = _symmetrized(
                system, {"up": density_up_out, "down": density_down_out}, True
            )
            density_up_out, density_down_out = symmetrized["up"], symmetrized["down"]
        density = density_up_out + density_down_out

        hartree = system.solve_hartree(density, initial_potential=hartree_potential)
        hartree_potential = hartree.potential
        xc = system.evaluate_xc_spin_polarized(density_up_out, density_down_out)
        output_potential_up = ionic_potential + hartree_potential + xc.potential_up
        output_potential_down = ionic_potential + hartree_potential + xc.potential_down

        input_combined = np.concatenate([input_potential_up, input_potential_down])
        output_combined = np.concatenate([output_potential_up, output_potential_down])
        density_combined = np.concatenate([density_up_out, density_down_out])
        metrics = potential_residual_metrics(
            input_combined,
            output_combined,
            density_combined,
            system.grid.volume_element,
            system.electron_count,
        )

        energies = total_energy_no_degeneracy_spin_polarized(
            eigenvalues,
            occupations,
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
        )

        mixed_combined = mixer.mix(input_combined, output_combined, iteration=iteration)
        last_input_potential = 0.5 * (input_potential_up + input_potential_down)
        input_potential_up = mixed_combined[:n_grid]
        input_potential_down = mixed_combined[n_grid:]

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
        if iteration_state_callback is not None:
            from .single_point import SpinorIterationFields

            iteration_state_callback(
                SpinorIterationFields(
                    iteration=iteration,
                    eigenvalues=eigenvalues,
                    occupations=occupations,
                    spinors=spinors if to_host is None else np.asarray(to_host(spinors)),
                    parsec_dat_fields={
                        "kind": 2,
                        "potentials": (
                            np.array(input_potential_up, dtype=np.float64),
                            np.array(input_potential_down, dtype=np.float64),
                        ),
                        "densities": (density_up_out, density_down_out),
                    },
                )
            )
        if (
            iteration > settings.degree_decrease_after
            and metrics.weighted < settings.approach_criterion
            and filter_degree > minimum_filter_degree
        ):
            filter_degree -= 1
        if selected_residual < settings.convergence_criterion:
            converged = True
            break

    from .single_point import dispersion_after_convergence, dispersion_wanted
    dispersion = None
    if dispersion_wanted(settings, converged):
        # efvdw.f90 after a converged loop: the TS correction of the density.
        dispersion, energies = dispersion_after_convergence(system, density_up_out + density_down_out, energies)
    if to_host is not None:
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
        density=density_up_out + density_down_out,
        energies=energies,
        magnetic_moment=float(
            system.grid.volume_element * np.sum(density_up_out - density_down_out)
        ),
        # The channel averages the forces read (forcloc.f90 with nspin = 2).
        scf_input_potential=last_input_potential,
        scf_output_potential=0.5 * (output_potential_up + output_potential_down),
        xc_potential=0.5 * (xc.potential_up + xc.potential_down),
        dispersion=dispersion,
        parsec_dat_fields={
            "kind": 2,
            "potentials": (
                np.array(input_potential_up, dtype=np.float64),
                np.array(input_potential_down, dtype=np.float64),
            ),
            "densities": (density_up_out, density_down_out),
        },
        # pot%vnew(:,1:2) and the spinors: where the next structure of an
        # ionic loop starts.
        next_potential=(input_potential_up, input_potential_down),
        input_effective_potential=effective_potential_avg,
        output_effective_potential=0.5 * (output_potential_up + output_potential_down),
        next_effective_potential=(input_potential_up, input_potential_down),
        hartree_potential=hartree_potential,
        eigensolver_state=eigval_state if to_host is None or keep_eigensolver_state else None,
    )


__all__ = ["run_self_consistent_soc_spin_polarized", "spinor_spin_densities"]
