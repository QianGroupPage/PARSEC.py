"""SCF composition that swaps only the Hamiltonian execution backend."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from parsec_python.SCF.single_point import (
    PreparedSinglePointSystem,
    run_scf as run_reference_scf,
)
from parsec_python.models import SCFIteration

from ..backends.base import BoundHamiltonian, HamiltonianBackend
from ..models import AcceleratedSinglePointResult, BackendInfo


@dataclass
class AcceleratedPreparedSinglePointSystem:
    """Reference static physics plus a cached accelerated H-application backend.

    Attribute access delegates to ``reference``.  The reference SCF driver is
    deliberately reused unchanged; its only behavioral substitution is that
    ``hamiltonian(V_eff)`` returns a backend-bound operator.
    """

    reference: PreparedSinglePointSystem
    backend: HamiltonianBackend
    backend_info: BackendInfo
    eigenproblem_solver: Callable[..., object] | None = None
    hartree_solver: Callable[..., object] | None = None
    # PARSEC_HARTREE_VARIATIONAL: the parsec_python.Hartree.variational.VariationalHartree
    # of ``hartree_solver``, whose atomic tail the forces then differentiate;
    # ``None`` where the potential is that of the Poisson solve (the field of
    # ``reference`` is not read).
    hartree_variational: object | None = None
    orbital_density_builder: Callable[..., object] | None = None
    xc_evaluator: Callable[..., object] | None = None
    # ``evaluate_spin_xc`` of the loop of two spin channels; ``None`` keeps
    # the reference functional.
    spin_xc_evaluator: Callable[..., object] | None = None
    mixer_factory: Callable[..., object] | None = None
    residual_metrics_evaluator: Callable[..., object] | None = None
    total_energy_evaluator: Callable[..., object] | None = None
    scalar_field_adapter: object | None = None
    materialize_final_wavefunctions: bool = True
    # ``max |C_L|`` of the atomic tail the substituted Hartree solver adds.
    boundary_tail_maximum: float | None = None
    # Ionic steps.  ``geometry_updater(system, atoms)`` rebuilds what the
    # execution objects shared by this system hold for the atom positions
    # and returns the system of the moved atoms; ``projector_gradients()``
    # returns the gradients of the present projectors for the forces.  Both
    # are ``None`` where the preparation does not support moving atoms.
    geometry_updater: Callable[..., object] | None = None
    projector_gradients: Callable[[], object] | None = None
    # The point group the moved atoms must keep: the reduction the
    # preparation detected, which ``geometry_updater`` checks every new
    # structure against (``Forces.local_device.sector_atom_images`` for a
    # cluster, ``Forces.sector_symmetry.check_sector_atoms`` for a cell in
    # sectors).  A cluster keeps it where its orbitals take the full grid,
    # so it can differ from the reduction of the symmetry sectors; read by
    # ``Forces.sector_symmetry.sector_force_tolerance_refusal``.  ``None``
    # without a group.
    move_symmetry_reduction: object | None = None
    # Stage, thread, start and end of every stage of the preparation, in
    # seconds from its entry and in the order of the starts.  Stages of
    # different threads overlap: a timeline, not a sum.
    preparation_stages: tuple = ()
    # LDA+U on the devices (Hamiltonian.hubbard_device.DeviceHubbard): the
    # term in the device Hamiltonians and the occupation matrices formed
    # where the orbitals are.  ``None`` without LDA+U and on the CPU
    # backends, which add the host term to the bound Hamiltonian.
    hubbard_device: object | None = None
    # ``dispersion_device(system, density)``: the TS correction with its
    # grid sums on a device (Energy.dispersion_device); ``None`` takes the
    # reference correction on the host.
    dispersion_device: Callable[..., object] | None = None
    # FDET of PARSEC 1.5: the grid operations of the non-additive kinetic
    # terms on a device (acceleration.Embedding.device_kinetic); ``None``
    # evaluates them on the host (and without FDET).
    kinetic_operators: object | None = None
    # A hybrid functional: its exact exchange in the device Hamiltonians and
    # the device pieces of the Fock loop (.hybrid.DeviceExchange); ``None``
    # without a hybrid.
    exchange_device: object | None = None
    # Spin_Symmetry_Sectors: how a spin-polarized loop in the symmetry
    # sectors goes back to the full grid when its occupations are
    # fractional (driver._SpinSectorFallback); ``None`` everywhere else.
    spin_sector_fallback: object | None = None
    # PARSEC_PERIODIC_SPIN_SECTOR_FLOOR: a spin-polarized cell that the floor keeps on the full grid (the run says so
    # where it ends with a partly filled pair of degenerate levels, driver._say_floor_doublet).
    spin_floor_full_grid: bool = False
    # PARSEC_SPIN_FLIP_SYMMETRY=auto: the operation that carries the up channel
    # onto the down channel (.spin_flip.SpinFlipOperation); the spin loop then
    # solves the up channel alone.  ``None`` everywhere else.
    spin_flip: object | None = None
    # A meta-GGA: its orbital term in the device Hamiltonians and tau where
    # the orbitals are (Hamiltonian.meta_gga_device.DeviceMetaGGA); ``None``
    # without a meta-GGA and on the CPU backends, which add the host term.
    meta_gga_device: object | None = None

    def __getattr__(self, name: str):
        return getattr(self.reference, name)

    @property
    def hartree_boundary_tail_maximum(self) -> float | None:
        if self.boundary_tail_maximum is not None:
            return self.boundary_tail_maximum
        return getattr(self.reference, "hartree_boundary_tail_maximum", None)

    @property
    def density_symmetry(self):
        """The point group of ``Symmetrize_Charge_Density``, for this SCF's fields.

        The group of the reference system where the SCF loop keeps full-grid
        densities; its average over the orbits of the symmetry sectors where
        the loop keeps one value per orbit (:mod:`.density_symmetry`).
        ``None`` without the option.
        """

        group = getattr(self.reference, "density_symmetry", None)
        if group is None or self.scalar_field_adapter is None:
            return group
        from .density_symmetry import wedge_density_symmetry

        return wedge_density_symmetry(group, self.scalar_field_adapter.reduction)

    def hamiltonian(
        self, effective_potential, hubbard=None, exchange=None, kinetic_potential=None, gradient_flux=None
    ) -> BoundHamiltonian:
        """Bind ``V_eff``; ``hubbard`` is the LDA+U term of the channel (``plusu.f90z``).

        The reference loop passes it from the second iteration on, where
        the system has LDA+U atoms.  The device Hamiltonians hold the term
        (``hubbard_device`` writes its coefficients, zero for ``None``); the
        CPU backends add it to the bound host Hamiltonian.  ``exchange`` is
        ``a_x V_ACE`` of the channel of a hybrid's inner loop, which
        ``exchange_device`` writes into the device Hamiltonians (``None``
        removes it: the semilocal loops of the same devices).
        ``kinetic_potential`` is ``vtau`` of a meta-GGA's channel, which
        ``meta_gga_device`` writes into the device Hamiltonians (``None``
        removes the term); the CPU backends add the host term.
        ``gradient_flux`` is ``W`` of the orbital form of the density gradient
        (three Cartesian components in the layout of ``vtau``, see
        :class:`~parsec_python.acceleration.Hamiltonian.meta_gga_device.OrbitVectorFields`).
        """

        if self.meta_gga_device is not None:
            self.meta_gga_device.bind(kinetic_potential, gradient_flux)
        if self.exchange_device is not None:
            self.exchange_device.bind(exchange)
        elif exchange is not None:
            raise NotImplementedError(
                "this accelerated system holds no exact-exchange operator in its Hamiltonians"
            )
        if getattr(self.exchange_device, "full_grid_term", None) is not None:
            # (a hybrid on the full grid of a CPU backend: its term beside the bound host Hamiltonian, SCF/host_hybrid.py)
            from .host_hybrid import host_exchange_hamiltonian

            return host_exchange_hamiltonian(
                self._bound_hamiltonian(effective_potential, hubbard, kinetic_potential, gradient_flux),
                self.exchange_device,
            )
        return self._bound_hamiltonian(effective_potential, hubbard, kinetic_potential, gradient_flux)

    def _bound_hamiltonian(self, effective_potential, hubbard, kinetic_potential, gradient_flux) -> BoundHamiltonian:
        device = self.hubbard_device
        if device is not None:
            return device.hamiltonian(self.backend, effective_potential, hubbard)
        bound = self.backend.bind(effective_potential)
        if kinetic_potential is not None and self.meta_gga_device is None:
            if hubbard is not None:
                raise NotImplementedError("LDA+U is not implemented with a meta-GGA")
            from parsec_python.V_xc.meta_gga import KineticPotentialOperator, grid_gradient

            from ..Hamiltonian.meta_gga_device import HostKineticHamiltonian

            scalar = self.scalar_field_adapter
            values = kinetic_potential if scalar is None else scalar.to_full(kinetic_potential)
            flux = None
            if gradient_flux is not None:
                flux = self._full_vector_field(gradient_flux)
            return HostKineticHamiltonian(
                bound,
                KineticPotentialOperator(grid_gradient(self.reference.grid), values, gradient_flux=flux),
            )
        if gradient_flux is not None and kinetic_potential is None:
            raise ValueError("W of the orbital form comes with vtau")
        if hubbard is None:
            return bound
        from ..Hamiltonian.hubbard_device import HostHubbardHamiltonian

        return HostHubbardHamiltonian(bound, hubbard)

    def solve_hartree(self, *args, **kwargs):
        if self.hartree_solver is not None:
            return self.hartree_solver(*args, **kwargs)
        return self.reference.solve_hartree(*args, **kwargs)

    def evaluate_xc(self, *args, **kwargs):
        if self.xc_evaluator is not None:
            return self.xc_evaluator(*args, **kwargs)
        return self.reference.evaluate_xc(*args, **kwargs)

    def evaluate_spin_xc(self, *args, **kwargs):
        if self.spin_xc_evaluator is not None:
            return self.spin_xc_evaluator(*args, **kwargs)
        return self.reference.evaluate_spin_xc(*args, **kwargs)

    def kinetic_energy_density(self, wavefunctions, occupations, degeneracy: float = 2.0, gradient: bool = False):
        """``tau`` of the eigensolver's orbitals where they are (a meta-GGA), in the layout of the SCF's fields.

        With ``gradient`` also the orbital form of the density gradient,
        ``(tau, (g_x, g_y, g_z))``: on orbits the Cartesian components at the
        representatives (:class:`~parsec_python.acceleration.Hamiltonian.meta_gga_device.OrbitVectorFields`).
        """

        if self.meta_gga_device is not None:
            return self.meta_gga_device.tau(wavefunctions, occupations, degeneracy, gradient=gradient)
        computed = self.reference.kinetic_energy_density(wavefunctions, occupations, degeneracy, gradient=gradient)
        tau, components = computed if gradient else (computed, None)
        scalar = self.scalar_field_adapter
        if scalar is not None:
            tau = scalar.from_full(tau)
        if not gradient:
            return tau
        if scalar is None:
            return tau, tuple(components)
        reduced = self._vector_fields().reduce(np.stack(components))
        return tau, tuple(scalar.field(np.ascontiguousarray(row)) for row in reduced)

    @property
    def evaluate_meta_gga_start_xc(self):
        """The reference system's PBE of the start density of a meta-GGA loop, in the layout of the SCF's fields.

        A periodic cell has this hook (``SCF.pbc``, with its zero-average shift); on the orbits of the sectors
        (``PARSEC_GAMMA_META_GGA_SECTORS``) the density is expanded for it and the potential reduced again, as the
        loop does for a system without the hook (``SCF.meta_gga.MetaGGALoop.start_xc``).  A system without it
        (a cluster) has no such attribute here either, and the full grid takes the hook itself.
        """

        return self._start_xc_hook("evaluate_meta_gga_start_xc", ("potential",))

    @property
    def evaluate_meta_gga_start_spin_xc(self):
        """The spin counterpart of :attr:`evaluate_meta_gga_start_xc` (both channels)."""

        return self._start_xc_hook("evaluate_meta_gga_start_spin_xc", ("potential_up", "potential_down"))

    def _start_xc_hook(self, name: str, potentials: tuple[str, ...]):
        hook = getattr(self.reference, name, None)
        if not callable(hook):
            # (raised here, __getattr__ looks in the reference, which has none either)
            raise AttributeError(name)
        scalar = self.scalar_field_adapter
        if scalar is None:
            return hook

        def evaluate(*densities):
            from dataclasses import replace

            result = hook(*(scalar.to_full(density) for density in densities))
            return replace(result, **{field: scalar.from_full(getattr(result, field)) for field in potentials})

        return evaluate

    def _vector_fields(self):
        from ..Hamiltonian.meta_gga_device import orbit_vector_fields

        return orbit_vector_fields(self.reference.grid, self.scalar_field_adapter.reduction)

    def _full_vector_field(self, components) -> np.ndarray:
        """The full-grid ``(3, n)`` Cartesian components of a vector field in the layout of the SCF's fields."""

        scalar = self.scalar_field_adapter
        if scalar is None:
            return np.stack([np.asarray(component, dtype=np.float64) for component in components])
        values = np.stack([np.asarray(scalar.wedge_values(component), dtype=np.float64) for component in components])
        return self._vector_fields().expand(values)


def run_scf(
    system: AcceleratedPreparedSinglePointSystem,
    *,
    callback: Callable[[SCFIteration], None] | None = None,
    warm_start=None,
    convergence_criterion: float | None = None,
    iteration_state_callback: Callable[..., None] | None = None,
) -> AcceleratedSinglePointResult:
    """Run the validated SCF algorithm through an accelerated H backend.

    ``warm_start`` continues from the SCF loop of the structure before an
    ionic move (:class:`parsec_python.SCF.SCFWarmStart`);
    ``convergence_criterion`` replaces the criterion of the input for this
    loop.  ``iteration_state_callback`` receives the full-grid fields of
    every iteration (``Save_Intermediate_Charge_Density``), as in the
    reference loop; its orbitals are those of the eigensolver, on the
    devices or in symmetry sectors (:mod:`.iteration_fields` brings them to
    the host).
    """
    symmetry_eigensolver = getattr(
        system.backend, "symmetry_eigensolver", None
    )
    restore_allocator = getattr(
        symmetry_eigensolver, "restore_memory_allocator", None
    )
    try:
        result = run_reference_scf(
            system,
            callback=callback,
            eigenproblem_solver=system.eigenproblem_solver,
            orbital_density_builder=system.orbital_density_builder,
            mixer_factory=system.mixer_factory,
            residual_metrics_evaluator=system.residual_metrics_evaluator,
            total_energy_evaluator=system.total_energy_evaluator,
            scalar_field_adapter=system.scalar_field_adapter,
            warm_start=warm_start,
            convergence_criterion=convergence_criterion,
            **(
                {}
                if iteration_state_callback is None
                else {"iteration_state_callback": iteration_state_callback}
            ),
        )
        return _finalize_result(system, result, symmetry_eigensolver)
    finally:
        if callable(restore_allocator):
            restore_allocator()


def materialize_wavefunctions(system, result) -> None:
    """Replace device or lazy sector orbitals of ``result`` by a host matrix.

    The CuPy SCF downloads only density vectors during nonlinear iterations;
    this downloads the orbitals once, for a caller that wants them in the
    result.  An ionic loop leaves it to the end of the last structure.
    """

    if getattr(system.backend, "symmetry_eigensolver", None) is not None and system.backend_info.selected != "cupy":
        # the sector orbitals of a CPU backend (PARSEC_CPU_SECTORS), on the host
        from ..Eigensolvers.host_sectors import materialize_host_wavefunctions

        materialize_host_wavefunctions(system, result)
    if system.backend_info.selected == "cupy":
        from time import perf_counter

        import numpy as np

        from ..backends.cupy import require_cupy, synchronize

        cp, _ = require_cupy()
        wavefunctions = result.wavefunctions
        materialize_host = getattr(wavefunctions, "to_full_host", None)
        materialize = getattr(wavefunctions, "to_full_device", None)
        if callable(materialize) or isinstance(wavefunctions, cp.ndarray):
            synchronize()
            started = perf_counter()
            # Sector bases that hold the Ritz hand-over are rotated into
            # their Ritz vectors first (PARSEC_CUPY_RITZ_HANDOVER), in the
            # memory that these orbitals view; nothing happens otherwise.
            ensure = getattr(
                getattr(system.backend, "symmetry_eigensolver", None),
                "ensure_ritz_vectors",
                None,
            )
            if callable(ensure) and getattr(wavefunctions, "sector_handovers", None):
                ensure()
            # A level shared at the end of the window (PARSEC_WEIGHTED_STATE_COUNT=auto) lists States_Num whole states;
            # parsec.dat takes every partner of its solved states instead, whose orbitals give the density of the run
            # (whole_partner_states; the listing of the result is kept).
            whole = whole_partner_states(wavefunctions)
            channels_before = getattr(result, "spin", None)
            channel_whole = (
                None
                if channels_before is None
                else tuple(whole_partner_states(channel.wavefunctions) for channel in channels_before)
            )
            if callable(materialize_host):
                result.wavefunctions = materialize_host()
            elif callable(materialize):
                wavefunctions = materialize()
                result.wavefunctions = np.asarray(cp.asnumpy(wavefunctions), dtype=np.float64)
            else:
                result.wavefunctions = np.asarray(cp.asnumpy(wavefunctions), dtype=np.float64)
            synchronize()
            channels = getattr(result, "spin", None)
            if channels is not None:
                # The channels of a spin-polarized result held the device
                # blocks: point them at their columns of the host copy.
                count = channels[0].eigenvalues.size
                host = result.wavefunctions
                result.spin = (
                    replace(channels[0], wavefunctions=host[:, :count]),
                    replace(channels[1], wavefunctions=host[:, count:]),
                )
            if whole is not None:
                result.parsec_dat_states = whole
            if channel_whole is not None and any(item is not None for item in channel_whole):
                result.parsec_dat_channel_states = channel_whole
            timing_stats = getattr(system.backend, "timing_stats", None)
            if timing_stats is not None:
                timing_stats.final_wavefunction_download_seconds += (
                    perf_counter() - started
                )


def whole_partner_states(wavefunctions):
    """``(levels, occupations, host orbitals)`` of every partner of each solved state of orbitals whose last level
    shares the states left of ``States_Num`` (``CuPySymmetryOrbitals.whole_levels``, PARSEC_WEIGHTED_STATE_COUNT=auto),
    ``None`` otherwise.

    The listing of such a result holds exactly ``States_Num`` whole states, while the density of the run holds the
    shares of every partner of the shared level; these partners are the states whose orbitals give that density
    (``parsec.dat``: ``Output.parsec_dat.result_channels``), each with its part of the occupation of its solved state
    (a share s of a state of weight w at the Fermi occupation f gives each of its w partners s f / w,
    ``SCF.single_point._whole_levels``), so that they add up to the electrons.
    """

    from dataclasses import is_dataclass

    whole = getattr(wavefunctions, "whole_levels", None)
    if whole is None or not is_dataclass(wavefunctions) or not callable(getattr(wavefunctions, "to_full_host", None)):
        return None
    levels, occupations, weights = whole
    partners = replace(
        wavefunctions, state_weights=np.asarray(weights, dtype=np.int64), state_occupations=None, whole_levels=None
    )
    return (
        np.asarray(levels, dtype=np.float64),
        np.asarray(occupations, dtype=np.float64),
        np.asarray(partners.to_full_host(), dtype=np.float64),
    )


def _final_state_counts(symmetry_eigensolver, symmetry_state) -> str:
    """The vectors kept per sector after the last solve; of both channels of a spin-polarized loop."""

    record = getattr(symmetry_eigensolver, "sector_state_counts_record", None)
    if isinstance(record, str) and getattr(symmetry_eigensolver, "spin_channel_count", 1) == 2:
        return record
    return " ".join(str(value) for value in symmetry_state.sector_state_counts)


def _finalize_result(system, result, symmetry_eigensolver):
    """Finalize output inside the allocator-restoration scope, including OOMs."""
    if system.materialize_final_wavefunctions:
        materialize_wavefunctions(system, result)
    synchronize_statistics = getattr(
        system.backend, "synchronize_statistics", None
    )
    if synchronize_statistics is not None:
        synchronize_statistics()
    symmetry_state = getattr(symmetry_eigensolver, "state", None)
    if symmetry_state is not None:
        keys = {
            "orbital_sector_final_state_counts",
            "orbital_memory_allocator",
            "orbital_sector_state_storage",
            "orbital_sector_spill_staging",
        }
        # Written at preparation from what the sectors held and from the
        # switch of the filter graphs; now from the later passes that ran
        # and from the graphs that the filters of the sectors recorded.
        # The corrections of the densities of this process, for the record
        # of the hand-over (PARSEC_CUPY_RITZ_HANDOVER).
        builder = getattr(system, "orbital_density_builder", None)
        builder = getattr(builder, "local_builder", builder)
        if hasattr(symmetry_eigensolver, "ritz_handover"):
            symmetry_eigensolver.density_handover_record = getattr(builder, "handover_record", None)
        ran = {
            "orbital_sector_later_filter_precision": getattr(
                symmetry_eigensolver, "later_filter_precision", None
            ),
            "orbital_sector_filter_graphs": getattr(
                symmetry_eigensolver, "recorded_filter_graphs", None
            ),
            # Written at preparation from the switches; now what the Ritz
            # steps of the shared sector bases of this process ran, where
            # any did.
            "orbital_sector_ritz_pipeline": getattr(
                symmetry_eigensolver, "ritz_pipeline", None
            ),
            "orbital_sector_exchange_copies": getattr(
                symmetry_eigensolver, "exchange_copies", None
            ),
            "orbital_sector_ritz_handover": getattr(
                symmetry_eigensolver, "ritz_handover", None
            ),
        }
        details = tuple(
            (item[0], ran[item[0]]) if ran.get(item[0]) is not None else item
            for item in system.backend_info.details
            if item[0] not in keys
        ) + (
            (
                "orbital_sector_final_state_counts",
                _final_state_counts(symmetry_eigensolver, symmetry_state),
            ),
            (
                "orbital_memory_allocator",
                str(symmetry_eigensolver.memory_allocator_policy),
            ),
            (
                "orbital_sector_state_storage",
                str(symmetry_eigensolver.sector_state_storage),
            ),
        )
        # Only where sector states were kept on the host in buffers of
        # their own (PARSEC_CUPY_SPILL_BUFFERS): a run that keeps them on
        # its devices, shares every basis, which takes no buffer, or stages
        # them as before, has the details it had.  The bound of the
        # page-locking follows from what the host had available when the
        # storage was decided, so it is in the record of the staging and not
        # here.  The sectors are those of this process.
        staging = getattr(symmetry_eigensolver, "spill_staging", None)
        taken = (
            [item for item in staging["sectors"].values() if item["allocations"]]
            if isinstance(staging, dict) and staging["buffers"] == "persistent"
            else []
        )
        if taken:
            details += (
                (
                    "orbital_sector_spill_staging",
                    "persistent host buffers with direct copies; "
                    f"{sum(item['page_locked'] for item in taken)} of "
                    f"{len(taken)} page-locked ({staging['page_locked_bytes']} B), "
                    f"{staging['pageable_bytes']} B pageable",
                ),
            )
        system.backend_info = replace(
            system.backend_info, details=details
        )
        system.backend.info = system.backend_info
    return AcceleratedSinglePointResult(
        result=result,
        backend=system.backend_info,
        backend_statistics=system.backend.statistics.snapshot(),
    )


__all__ = ["AcceleratedPreparedSinglePointSystem", "run_scf"]
