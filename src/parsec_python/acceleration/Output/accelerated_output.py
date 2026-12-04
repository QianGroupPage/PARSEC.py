"""PARSEC-style reporting additions for accelerated runs."""

from __future__ import annotations

from dataclasses import replace
import os
from threading import Event, Thread
from time import perf_counter
from typing import Callable

from parsec_python.Hartree import valence_point_charges
from parsec_python.Hartree.domain import (
    DOMAIN_ENERGY_TOLERANCE,
    PreparedEstimates,
    prepare_radius_search,
)
from parsec_python.Output import ParsecTextReporter

from ..backends.cupy_capture import capture_statistics
from ..models import AcceleratedSinglePointResult


# Keep execution placement and precision visible even in the short report.
# In particular, "Selected backend = cupy" alone does not distinguish the
# default hybrid from a pure-CuPy run. A run that read a symmetry cache is no
# first calculation of its structure, so the directory, or that none was
# named, is kept as well. It says nothing of what a resident worker kept in
# memory; reference_static_cache and orbital_operator_cache of the detailed
# report do. So is the recurrence kernel of the filter that the stencils were
# built with (PARSEC_CUPY_STENCIL_KERNEL), which an unset variable does not
# show, and what the Ritz steps of the sectors handed over
# (PARSEC_CUPY_RITZ_HANDOVER), and the GPUs of the sectors of one process
# with several (PARSEC_CUPY_SECTOR_PLACEMENT). Everything remains in
# backend_info; this allowlist controls text presentation only.
_SUMMARY_DETAIL_KEYS = frozenset({
    "symmetry_cache_directory",
    "finite_difference_builder",
    "hartree_backend",
    "hartree_boundary",
    "native_openmp_max_threads",
    "gpu_later_subspace_filter_precision",
    "orbital_sector_later_filter_precision",
    "gpu_stencil_kernel",
    "orbital_sector_stencil_kernel",
    "orbital_sector_ritz_handover",
    "orbital_sector_placement",
    "orbital_symmetry",
    "hartree_symmetry",
})


def domain_details(domain) -> tuple[tuple[str, str], ...]:
    """Entries of the backend details for the record of a sphere domain.

    ``domain`` is the record the reference reporter keeps: radius, vacuum
    and what set them, the estimates before the SCF of what the wall and the
    boundary values add, and the estimate from the final density.  A batch
    table reads them from the details of a result like those of the Hartree
    boundary.  No entries for a box, nor before the set-up was reported.
    """

    if not isinstance(domain, dict) or "radius_bohr" not in domain:
        return ()

    def energy(value):
        return "none" if value is None else f"{value:.6e} Ry"

    boundary = domain.get("boundary", {})
    after = domain.get("after_scf", {})
    details = (
        (
            "domain_radius",
            f"{domain['radius_bohr']:.6f} bohr "
            f"({domain['boundary_sphere_radius'] or 'input'}; set by "
            f"{domain['set_by']})",
        ),
        (
            "domain_vacuum",
            f"{domain['vacuum_angstrom']:.3f} ang beyond the outermost atom "
            f"({domain['outermost_atom']})",
        ),
        (
            "domain_energy_tolerance",
            f"{domain['domain_energy_tolerance_ry']:.6e} Ry",
        ),
        ("domain_wall_estimate", energy(domain.get("wall_estimate_ry"))),
        (
            "domain_boundary_energy",
            f"about {energy(boundary.get('about_ry'))}, calibrated bound "
            f"{energy(boundary.get('bound_ry'))} ({boundary.get('plan')})",
        ),
    )
    if after.get("status") == "estimated":
        details += (
            (
                "domain_wall_after_scf",
                f"{energy(after['energy_ry'])}, decay constant "
                f"{after['decay_per_bohr']:.3f} /bohr"
                + (", rough" if after["rough"] else ""),
            ),
            (
                "domain_radius_for_wall_share",
                # No radius where none could be given: the record says why.
                str(after.get("radius_set_by", "none"))
                if after["boundary_sphere_radius"] is None
                else " ".join(
                    part
                    for part in (after["radius_limit"], after["boundary_sphere_radius"])
                    if part
                )
                + (
                    ""
                    if after["hartree_boundary_tolerance"] is None
                    else " with Hartree_Boundary_Tolerance "
                    + after["hartree_boundary_tolerance"]
                )
                # What held the radius where the density did not.
                + (
                    ""
                    if after.get("radius_set_by", "density").startswith("density")
                    else f" (set by {after['radius_set_by']})"
                ),
            ),
        )
    elif after:
        details += (("domain_wall_after_scf", f"none ({after['status']})"),)
    return details


def domain_report_thread_requested() -> bool:
    """Whether the radius search of the block after the SCF is prepared beside the SCF.

    ``PARSEC_DOMAIN_REPORT_THREAD`` is on by default.  The block "Density at
    the sphere" names the radius that would meet the wall share and, for
    that, asks at which radius the largest multipole order meets the
    tolerance of the rule: estimates of the omitted potential at candidate
    radii, which depend on the geometry alone and took 0.13 to 0.24 s each
    for 14,680 to 39,368 electrons on the host of an A100 node, 1.2 s after
    the SCF of the largest, which asked for five.  With the switch on a
    host thread makes them while the SCF runs
    (:class:`RadiusEstimatesThread`) and the block reads them; ``0`` makes
    them after the SCF, as before.  The lines of the block and its record
    are the same either way, apart from the seconds of the radius.
    """

    return os.environ.get("PARSEC_DOMAIN_REPORT_THREAD", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


class RadiusEstimatesThread:
    """A host thread that makes, beside the SCF, the estimates of the radius search after it.

    The thread calls
    :func:`~parsec_python.Hartree.domain.prepare_radius_search` for the
    sphere and the atoms of a prepared system and nothing else: NumPy on
    host arrays of its own, no call on a device, no array of the solver.  It
    ends by itself once every start of the search has been tried, usually
    within the first SCF step, and :meth:`stop` ends it before that: the
    estimate it is making is finished, no other is begun, and the thread is
    joined.  What it kept is then ``estimates``; whatever it raised is kept
    in ``failure`` and stops nothing, since the search after the SCF makes
    for itself every estimate it does not find.
    """

    def __init__(self, system, translation) -> None:
        settings = system.grid.settings
        self.estimates = PreparedEstimates(
            *valence_point_charges(
                system.atoms, system.pseudopotentials, system.electron_count
            )
        )
        self.failure: str | None = None
        self.seconds = 0.0
        self._ended = Event()
        self._arguments = (float(settings.radius), float(system.electron_count))
        self._options = dict(
            spacing=settings.spacing,
            shift=tuple(settings.shift),
            stencil_half_width=settings.stencil_half_width,
            budget=float(
                getattr(translation, "domain_energy_tolerance", DOMAIN_ENERGY_TOLERANCE)
            ),
            proceed=lambda: not self._ended.is_set(),
        )
        self._thread = Thread(
            target=self._work, name="parsec-domain-radius", daemon=True
        )
        self._thread.start()

    def _work(self) -> None:
        started = perf_counter()
        try:
            prepare_radius_search(self.estimates, *self._arguments, **self._options)
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
        self.seconds = perf_counter() - started

    def stop(self) -> PreparedEstimates:
        """End the thread, wait for it and return the estimates it made."""

        self._ended.set()
        self._thread.join()
        return self.estimates


class AcceleratedTextReporter:
    """Delegate physical reporting and append backend provenance/timings.

    For a sphere whose block after the SCF may search a radius, a host
    thread makes the estimates of that search while the SCF runs
    (:class:`RadiusEstimatesThread`, ``PARSEC_DOMAIN_REPORT_THREAD``).
    :meth:`setup` starts it and :meth:`finish` ends it; a caller whose
    calculation does not reach :meth:`finish` calls :meth:`close`.

    ``radius_thread_record`` says what became of that thread once it has
    ended: the ``estimates`` it made, the ``seconds`` it worked, and its
    ``failure``, the text of what it raised or of what kept it from
    starting, ``None`` where nothing did.  It is ``None`` for a
    calculation that was to have no thread.  The record is no part of the
    block or of ``domain``, which are the same with and without the thread;
    the MPI runner writes it into the entry of the root in ``timing.json``.
    """

    def __init__(
        self,
        write: Callable[[str], None],
        translation,
        *,
        symmetry_mode: str | None = None,
    ) -> None:
        self.write = write
        report_translation = (
            translation
            if symmetry_mode is None
            else replace(
                translation, ignore_symmetry=(symmetry_mode == "off")
            )
        )
        self.reference = ParsecTextReporter(write, report_translation)
        self.output_level = report_translation.output_level
        # The counts are of the process; a reporter is made for one
        # calculation, before its preparation, and reports what was added
        # since.
        self._captures_before = capture_statistics()
        self._prepared_filter_precision = "float64"
        self._prepared_filter_graphs = None
        self._radius_thread: RadiusEstimatesThread | None = None
        self.radius_thread_record: dict | None = None

    @property
    def domain(self) -> dict | None:
        """The record of the sphere domain the reference reporter keeps."""

        return self.reference.domain

    def header(self) -> None:
        self.reference.header()

    def _start_radius_estimates(self, system) -> None:
        """Start the thread of the radius search where the block after the SCF can ask for estimates.

        It can for a sphere whose tolerance of the Hartree boundary is the
        rule's: a tolerance of the input, a tolerance that is off and the
        direct Coulomb sum ask for none, and neither does a run without the
        block (``PARSEC_DOMAIN_REPORT=0``).  Only a calculation on the CuPy
        backend gets the thread: its SCF leaves the cores of the host idle,
        while the host backends work on them.  The thread is part of a
        report: nothing that goes wrong in starting it stops the
        calculation, and ``radius_thread_record`` keeps what did.
        """

        reference = self.reference
        if not reference._domain_report or not domain_report_thread_requested():
            return
        try:
            hartree = reference.problem.hartree
            if (
                system.backend_info.selected != "cupy"
                or system.grid.settings.domain_shape != "sphere"
                or hartree.boundary_method == "direct"
                or hartree.boundary_tolerance is None
                or getattr(reference.translation, "boundary_tolerance_from", "default")
                == "input"
            ):
                return
            self._radius_thread = RadiusEstimatesThread(system, reference.translation)
        except Exception as error:
            self._radius_thread = None
            self.radius_thread_record = dict(
                estimates=0,
                seconds=0.0,
                failure=f"not started: {type(error).__name__}: {error}",
            )

    def close(self) -> None:
        """End the thread of the radius search, if it runs, and keep what it made for the report.

        :meth:`finish` calls this before it reports.  A caller calls it on
        every way out of a calculation that :meth:`setup` was called for, so
        that no thread of the reporter outlives it; a second call does
        nothing.  What the thread made, how long it worked and what it
        raised, if anything, are then in ``radius_thread_record``.
        """

        thread, self._radius_thread = self._radius_thread, None
        if thread is not None:
            self.reference.prepared_estimates = thread.stop()
            self.radius_thread_record = dict(
                estimates=len(thread.estimates),
                seconds=float(thread.seconds),
                failure=thread.failure,
            )

    def setup(self, system) -> None:
        self.reference.setup(system)
        self._start_radius_estimates(system)
        info = system.backend_info
        details = dict(info.details)
        self._prepared_filter_precision = details.get(
            "orbital_sector_later_filter_precision", "float64"
        )
        self._prepared_filter_graphs = details.get("orbital_sector_filter_graphs")
        lines = [
            " Acceleration backend:",
            " ---------------------",
            f" Requested backend = {info.requested}",
            f" Selected backend  = {info.selected}",
            f" Numeric dtype     = {info.dtype}",
            f" Device            = {info.device}",
        ]
        detailed = self.output_level >= 2
        if detailed:
            lines.append(f" Implementation    = {info.implementation}")
        if details.get("orbital_symmetry", "").startswith("CuPy real"):
            lines.insert(
                0,
                " The reference setup above describes the constructed full "
                "grid.  The GPU orbital solve is decomposed into the exact "
                "symmetry representations reported below.\n",
            )
        elif details.get("hartree_symmetry") not in {None, "full grid"}:
            lines.insert(
                0,
                " The full-grid statement above applies to orbitals; "
                "Hartree uses the proven symmetry wedge reported below.\n",
            )
        if details.get("ionic_setup", "").startswith("overlapped"):
            # Their rows above are thread times; the wall time is that of
            # the preparation that left them out.
            lines.insert(
                0,
                " The local ionic, density and ion-ion setups above ran on a "
                "thread beside the symmetry and sector setup and are not "
                "part of the preparation wall time.  Thread [sec] = "
                f"{details['ionic_setup_seconds']}, wait at its join [sec] = "
                f"{details['ionic_setup_wait_seconds']}.\n",
            )
        # Weighted sectors of a larger subgroup (Symmetry/orbital_groups.py), of a cluster or of a cell (whose group
        # may hold translations: "exact group of"): the symmetry block of the reference above lists PARSEC's Abelian
        # subgroup, the orbitals use the group this line names.
        detection = str(details.get("symmetry_detection", ""))
        weighted = detection.startswith(("exact point group", "exact group of"))
        if weighted:
            lines.insert(
                0,
                " The symmetry block above lists PARSEC's Abelian subgroup; the "
                "orbitals use the weighted sectors that symmetry_detection "
                "names below.\n",
            )
        for key, value in info.details:
            if key == "symmetry_full_grid_note":
                # What of a cluster with a point group runs on the full grid for want of the native extension
                # (driver._cluster_full_grid_notes): at every output level.
                lines.append(f" NOTE: {value}")
                continue
            if key == "spin_flip_symmetry":
                # PARSEC_SPIN_FLIP_SYMMETRY=auto (driver._spin_flip_route): whether the down channel is taken as the
                # image of the up channel, a constraint of the state, at every output level.
                lines.append(f" NOTE: PARSEC_SPIN_FLIP_SYMMETRY={value}")
                continue
            # symmetry_detection, the group the orbitals use (or why they use none), at every output level since
            # 2026-11-19: before, Output_Level 1 named only the weighted sectors of a point group without
            # translations, so the group of a cell with translations, an abelian group and a group lost or reduced
            # (a defect off the origin, the palette ladder) went unseen.
            if detailed or key in _SUMMARY_DETAIL_KEYS or key == "symmetry_detection":
                lines.append(f" {key} = {value}")
        if not detailed:
            lines.append(" Detailed backend settings: set Output_Level: 2")
        for reason in info.fallback_reasons:
            lines.append(f" Backend fallback  = {reason}")
        lines.append(
            " Backend initialization [sec] = "
            f"{system.backend.statistics.initialization_seconds:12.6f}"
        )
        lines.append("")
        self.write("\n".join(lines))

    def iteration(self, step) -> None:
        self.reference.iteration(step)

    def finish(
        self,
        result: AcceleratedSinglePointResult,
        elapsed_seconds: float,
        *,
        forces=None,
    ) -> None:
        self.close()
        self.reference.finish(result, elapsed_seconds, forces=forces)
        # What the reference reporter estimated of the sphere joins the
        # details of the result, where the archive and the timing files
        # keep it beside the Hartree boundary.
        added = domain_details(self.domain)
        if added:
            result.backend = replace(
                result.backend, details=result.backend.details + added
            )
        stats = result.backend_statistics
        average = (
            stats.apply_seconds / stats.applications
            if stats.applications
            else 0.0
        )
        lines = [
            "",
            " Accelerated Hamiltonian statistics:",
            " -----------------------------------",
            f" Backend = {result.backend.selected}",
            f" H applications = {stats.applications:12d}",
            f" Orbital vectors applied = {stats.vectors_applied:12d}",
            f" Total H application time [sec] = {stats.apply_seconds:12.6f}",
            f" Average H application [sec] = {average:12.6f}",
            f" Local-potential updates = {stats.local_updates:12d}",
            f" Local update time [sec] = {stats.local_update_seconds:12.6f}",
        ]
        if stats.applications and not stats.apply_seconds:
            lines.append(
                " Per-H device timing = disabled (would synchronize every recurrence)"
            )
        if stats.eigensolver_first_calls:
            lines.extend(
                [
                    f" GPU initial-eigensolver calls = {stats.eigensolver_first_calls:12d}",
                    (
                        " GPU initial-eigensolver synchronized time [sec] = "
                        f"{stats.eigensolver_first_seconds:12.6f}"
                    ),
                ]
            )
        if getattr(stats, "atomic_start_solves", 0):
            # PARSEC_ATOMIC_START: the first solves that started from the pseudo-atomic orbitals
            lines.append(
                f" GPU initial-eigensolver atomic starts = {stats.atomic_start_solves:12d}"
                f" (orbitals {stats.atomic_start_build_seconds:.6f} s, Ritz step {stats.atomic_start_seconds:.6f} s)"
            )
        if getattr(stats, "atomic_start_fallbacks", 0):
            # PARSEC_ATOMIC_START: first solves whose start the check after its Ritz step refused (atomic_start_worse)
            lines.append(
                f" GPU initial-eigensolver atomic starts refused for the random start = {stats.atomic_start_fallbacks:12d}"
            )
        if getattr(stats, "atomic_start_partial", 0):
            # PARSEC_ATOMIC_START: starts of fewer columns than their basis, leading its random columns
            lines.append(
                " GPU initial-eigensolver atomic starts of part of their basis (random columns beside) = "
                f"{stats.atomic_start_partial:12d}"
            )
        if getattr(stats, "atomic_start_growth_random", 0):
            # PARSEC_ATOMIC_START: growths of a first solve from the start that started from random vectors
            lines.append(
                " GPU initial-eigensolver grown sectors without their atomic start (random vectors) = "
                f"{stats.atomic_start_growth_random:12d}"
            )
        if getattr(stats, "chebdav_completion_probes", 0) or getattr(stats, "chebdav_completion_injections", 0):
            # PARSEC_CHEBDAV_COMPLETION: random blocks injected where degenerate groups locked, and first solves
            # probed for members of degenerate levels
            lines.append(
                " GPU initial-eigensolver CHEBDAV completion probes = "
                f"{stats.chebdav_completion_probes:12d} (levels added {stats.chebdav_completion_levels}), "
                f"injected blocks = {getattr(stats, 'chebdav_completion_injections', 0)}"
            )
        if getattr(stats, "atomic_start_refusal", ""):
            # PARSEC_ATOMIC_START=auto kept the random start (an open shell at the Fermi level)
            lines.append(f" GPU initial-eigensolver atomic start not taken: {stats.atomic_start_refusal}")
        if (
            stats.initial_bound_seconds
            or stats.initial_filter_seconds
            or stats.initial_orthogonalization_seconds
            or stats.initial_projection_seconds
            or stats.initial_rotation_seconds
            or stats.initial_residual_seconds
            or stats.initial_cleanup_seconds
        ):
            lines.extend(
                [
                    " GPU initial-eigensolver asynchronous stage profile [sec]:",
                    f"   spectral bound       = {stats.initial_bound_seconds:12.6f}",
                    f"   Chebyshev filtering  = {stats.initial_filter_seconds:12.6f}",
                    f"   orthogonalization    = {stats.initial_orthogonalization_seconds:12.6f}",
                    f"   projection/small eig = {stats.initial_projection_seconds:12.6f}",
                    f"   Ritz rotations       = {stats.initial_rotation_seconds:12.6f}",
                    f"   residual/locking     = {stats.initial_residual_seconds:12.6f}",
                    f"   final cleanup        = {stats.initial_cleanup_seconds:12.6f}",
                    (
                        "   block-orth audits    = "
                        f"{stats.initial_block_orth_calls:6d} calls, "
                        f"{stats.initial_block_orth_fallbacks:6d} fallbacks"
                    ),
                ]
            )
        if stats.eigensolver_subspace_calls:
            lines.extend(
                [
                    f" GPU SUBSPACE calls = {stats.eigensolver_subspace_calls:12d}",
                    (
                        " GPU SUBSPACE synchronized time [sec] = "
                        f"{stats.eigensolver_subspace_seconds:12.6f}"
                    ),
                ]
            )
        if (
            stats.subspace_bound_seconds
            or stats.subspace_filter_seconds
            or stats.subspace_orthogonalization_seconds
            or stats.subspace_ritz_seconds
        ):
            lines.extend(
                [
                    " GPU SUBSPACE asynchronous stage profile [sec]:",
                    f"   spectral bound       = {stats.subspace_bound_seconds:12.6f}",
                    f"   Chebyshev filtering  = {stats.subspace_filter_seconds:12.6f}",
                    f"   orthogonalization    = {stats.subspace_orthogonalization_seconds:12.6f}",
                    f"   Rayleigh--Ritz       = {stats.subspace_ritz_seconds:12.6f}",
                    f"     H applied basis    = {stats.subspace_ritz_hamiltonian_seconds:12.6f}",
                    f"     overlap/projection = {stats.subspace_ritz_projection_seconds:12.6f}",
                    f"     Ritz rotation      = {stats.subspace_ritz_rotation_seconds:12.6f}",
                ]
            )
            # Only where a hand-over ran (PARSEC_CUPY_RITZ_HANDOVER): its
            # triangular products, beside the full rotations above.
            handover_seconds = getattr(stats, "subspace_ritz_handover_seconds", 0.0)
            if handover_seconds:
                lines.append(f"     Ritz hand-over     = {handover_seconds:12.6f}")
        if stats.eigensolver_scheduler_batches:
            lines.extend(
                [
                    (
                        " GPU representation scheduler batches = "
                        f"{stats.eigensolver_scheduler_batches:12d}"
                    ),
                    (
                        " GPU representation scheduler wall time [sec] = "
                        f"{stats.eigensolver_scheduler_wall_seconds:12.6f}"
                    ),
                ]
            )
        captures = capture_statistics()
        repetitions = captures["repetitions"] - self._captures_before["repetitions"]
        if repetitions:
            # Lines only where a capture was invalidated and recorded again
            # during this calculation; they are of this process, so of one
            # rank in an MPI run (timing.json has every rank).
            lines.extend(
                [
                    f" CUDA graph capture repetitions (this process) = {repetitions:12d}",
                    (
                        " CUDA graphs captured (this process) = "
                        f"{captures['captures'] - self._captures_before['captures']:12d}"
                    ),
                ]
            )
        boundary_check = dict(result.backend.details)
        if "hartree_boundary_check_max" in boundary_check:
            # The maximum of a sample unless every point was taken.
            lines.extend(
                [
                    " Hartree boundary check: max |V_B - direct sum| = "
                    f"{boundary_check['hartree_boundary_check_max']} over "
                    f"{boundary_check['hartree_boundary_check_sample']}",
                    " Hartree boundary check: rms over them "
                    f"{boundary_check['hartree_boundary_check_rms']}; PARSEC's "
                    "boundary on them "
                    f"{boundary_check['hartree_boundary_check_legacy_max']}; "
                    f"{boundary_check['hartree_boundary_check_seconds']} s after "
                    "the SCF, outside its wall time",
                ]
            )
        final_sector_counts = dict(result.backend.details).get(
            "orbital_sector_final_state_counts"
        )
        if final_sector_counts is not None:
            lines.append(
                " Final active states by representation = "
                f"{final_sector_counts}"
            )
        filter_precision = dict(result.backend.details).get(
            "orbital_sector_later_filter_precision", "float64"
        )
        if (
            filter_precision != "float64"
            or self._prepared_filter_precision != "float64"
        ):
            # Only where the FP32 filter was asked for: the setup above said
            # what was prepared, this is what the later passes ran in.
            lines.append(
                f" Later filter precision as run = {filter_precision}"
            )
        filter_graphs = dict(result.backend.details).get(
            "orbital_sector_filter_graphs"
        )
        if self.output_level >= 2 and filter_graphs != self._prepared_filter_graphs:
            # Only where the detailed setup above named the route of the
            # switch and the sector filters recorded otherwise, or nothing.
            lines.append(f" Sector filter graphs as recorded = {filter_graphs}")
        if stats.eigensolver_download_seconds:
            lines.append(
                " Requested-eigenpair download [sec] = "
                f"{stats.eigensolver_download_seconds:12.6f}"
            )
        if stats.density_calls:
            lines.extend(
                [
                    f" GPU density builds = {stats.density_calls:12d}",
                    (
                        " GPU density build/download [sec] = "
                        f"{stats.density_seconds:12.6f}"
                    ),
                ]
            )
        if stats.final_wavefunction_download_seconds:
            lines.append(
                " Final wavefunction download [sec] = "
                f"{stats.final_wavefunction_download_seconds:12.6f}"
            )
        if stats.hartree_solve_calls:
            lines.extend(
                [
                    f" Accelerated Hartree solves = {stats.hartree_solve_calls:12d}",
                    (
                        " Accelerated Hartree total [sec] = "
                        f"{stats.hartree_total_seconds:12.6f}"
                    ),
                ]
            )
            if stats.hartree_rhs_seconds:
                lines.append(
                    " Hartree boundary/RHS [sec] = "
                    f"{stats.hartree_rhs_seconds:12.6f}"
                )
            if stats.hartree_linear_solve_seconds:
                lines.append(
                    " Hartree linear solve [sec] = "
                    f"{stats.hartree_linear_solve_seconds:12.6f}"
                )
            if stats.hartree_upload_seconds or stats.hartree_download_seconds:
                lines.extend(
                    [
                        f" Hartree upload [sec] = {stats.hartree_upload_seconds:12.6f}",
                        f" Hartree download [sec] = {stats.hartree_download_seconds:12.6f}",
                    ]
                )
        if stats.warmup_seconds:
            lines.append(f" Backend warmup time [sec] = {stats.warmup_seconds:12.6f}")
        if stats.host_to_device_seconds or stats.device_to_host_seconds:
            lines.extend(
                [
                    f" Host-to-device time [sec] = {stats.host_to_device_seconds:12.6f}",
                    f" Device kernel time [sec] = {stats.device_seconds:12.6f}",
                    f" Device-to-host time [sec] = {stats.device_to_host_seconds:12.6f}",
                ]
            )
        for name, value in sorted(stats.component_profile_seconds.items()):
            lines.append(f" Profile {name} [sec] = {value:12.6f}")
        self.write("\n".join(lines))


__all__ = [
    "AcceleratedTextReporter",
    "RadiusEstimatesThread",
    "domain_report_thread_requested",
]
