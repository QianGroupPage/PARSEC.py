"""The a-posteriori check of the k-point wedge of an oblique mesh on the Fortran-derived routines
(``PARSEC_FORTRAN_MESH_WEDGE=check``, opt-in).

**The error.**  On Fortran's general grid of an oblique cell only the subgroup ``S`` of the space group ``G`` that
keeps the grid's finite-difference operators (:func:`parsec_python.Grid.kpoints.stencil_preserving_operations`)
commutes with the discrete Hamiltonian ``H``; write ``H = H_G + D`` with ``H_G`` the average of ``H`` over ``G``.  The
whole mesh at its shortest images (ties shared) is invariant under ``G``, so the first-order terms ``Tr[P_k D_k]``
cancel over each star; the wedge of ``S`` (the exact wedge) is that whole mesh.  The wedge of ``G`` evaluates each
star at one representative, which leaves (A) the first-order term ``sum_k0 w_k0 Tr[P_k0 D_k0]``, the level shifts of
the dropped images weighted by the occupations, of the same form for a gapped and a metallic state, and it averages
the density over ``G``, which forbids (B) the relaxation of the state in the directions that break ``G`` (second
order in ``D``).  ``D`` grows with the hardness of the occupied states against the grid: on A100 at order 12 (4x4x4 to
6x6x6, the wedge of ``G`` at the shortest images minus the exact one) wurtzite ZnO -7.2e-4 to -9.4e-4 Ry and zinc-blende
ZnO -2.3e-4 to -3.2e-4 (gapped, Zn 3d) against fcc Al +3.3e-7 to -1.0e-6, bcc Na -1.6e-5 to -2.3e-5 and hcp Mg -1.2e-5 to
-1.3e-5 (metals, sp) and Si -1.1e-5 to -1.5e-5, diamond +6.1e-5 to +7.9e-5 (gapped, sp): the gap does not decide it.
(B), measured as the energy the exact state loses with its density averaged over ``G``, is at most 3.2e-6 Ry for every
unpolarized state, gapped or metallic, and 5.5e-6 (Ni), 5.6e-5 (Fe) and 4.9e-4 Ry (hcp Co) for the magnetic metals,
whose partly filled d states carry a moment.

**The check.**  Under ``check`` a single point whose mesh takes the exact wedge starts on the wedge of ``G`` (the
shortest representatives, the images of a point of the zone boundary with equal shares, the density averaged over
``G``: ``PARSEC_FORTRAN_MESH_WEDGE=group``).  At its convergence the loop of the exact wedge starts from the potential
reached (the mixed potential of the last iteration) and solves all of its k-points once: the change of the free
energy ``F = E - TS`` of that step (the energy of the step is that of the output density at the input potential,
correct to second order in their difference) is (A) and part of (B); on the panel it gives the error to 1.5e-7 Ry for
every unpolarized state and to 3 to 36 % for the magnetic metals.  Where it is at most the convergence criterion of the
input (taken in Ry), the state of the wedge of ``G`` is kept; otherwise the loop of the exact wedge goes on from there
to convergence and its state is the result.  A spin-polarized state that is metallic (a state partly filled beyond
:data:`CLASS_TOLERANCE`, :mod:`parsec_python.Occupations.electronic_class`) at the first iteration takes the exact
wedge from the start, and one that is metallic at convergence continues on it: the check does not see (B), and the
continuation of a magnetic metal from the state of the wedge of ``G`` may take more steps than a fresh start.
The step and its continuation run without ``Dynamic_Diag_Tol``, as ``Restart_Run`` does (``parsec.F90``): a first
solve at tolerance 0.1 from a converged potential does not measure the change (Si 4x4x4: +1.2e-2 Ry against the true
-1.5e-5).  A kept state is the last one the output and ``Save_Intermediate_*`` hold: the step is reported only where
the exact wedge continues.  The run prints the numbers of the check and the class of the state.

Taken by the single points of the scalar and collinear-spin k-point loops (one process and the MPI k-point pools:
every rank takes the same decision from the same reduced energies), without ``Restart_Run``.  Forces, relaxations,
molecular dynamics, meta-GGAs, LDA+U, ``occup.in`` and the other drivers take the exact wedge.  Nothing here prints;
``write`` gets the lines.  Units Ry.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from ..Occupations.electronic_class import KELVIN_RY, result_class


@dataclass(frozen=True)
class CheapWedge:
    """The wedge of the whole space group that a mesh of ``PARSEC_FORTRAN_MESH_WEDGE=check`` starts on
    (``SinglePointInput.kpoint_cheap_wedge``; the input itself holds the exact wedge).

    ``space_group`` the space group ``G``, ``force_space_group`` and ``symmetrize_density`` the values of the input
    before the exact wedge replaced them, ``kpoints`` the number of k-points of that wedge."""

    space_group: object
    force_space_group: object
    symmetrize_density: bool
    kpoints: int


def cheap_input(problem):
    """The input of the wedge of the whole space group of ``problem`` (whose ``kpoint_cheap_wedge`` is a
    :class:`CheapWedge`): its group, its force group and its density average, without the deferred wedge."""

    cheap = problem.kpoint_cheap_wedge
    return replace(
        problem,
        space_group=cheap.space_group,
        force_space_group=cheap.force_space_group,
        scf=replace(problem.scf, symmetrize_density=bool(cheap.symmetrize_density)),
        kpoint_cheap_wedge=None,
    )


def cheap_system(system):
    """The prepared ``system`` of the exact wedge on the wedge of the whole space group: the same grid, potentials and
    projectors, its input and density average those of :func:`cheap_input`."""

    from ..Grid.space_group import identity_space_group, periodic_grid_symmetry

    problem = cheap_input(system.input)
    symmetry = None
    if problem.scf.symmetrize_density:
        symmetry = periodic_grid_symmetry(system.grid, problem.space_group or identity_space_group())
    return replace(system, input=problem, density_symmetry=symmetry)


def wedge_check_applies(system, *, restart=None) -> bool:
    """Whether a single point of ``system`` starts on the wedge of the whole space group and checks it."""

    from ..Grid.kpoints import fortran_mesh_wedge_setting

    return (
        getattr(system.input, "kpoint_cheap_wedge", None) is not None
        and restart is None
        and fortran_mesh_wedge_setting() == "check"
    )


def free_energy(total: float, occupations, k_weights, *, kelvin: float, electrons_per_state: float) -> float:
    """``E - TS`` of the pooled occupations (per spin orbital, k-major) of a k-point loop."""

    if not kelvin > 0.0:
        return float(total)
    weights = np.asarray(k_weights, dtype=np.float64).reshape(-1)
    entropy = 0.0
    for values in occupations:
        f = np.asarray(values, dtype=np.float64).reshape(-1)
        if not f.size:
            continue
        each = np.repeat(weights, f.size // weights.size)
        clipped = np.clip(f, 1.0e-300, 1.0 - 1.0e-16)
        terms = clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped)
        terms = np.where((f <= 0.0) | (f >= 1.0), 0.0, terms)
        entropy += float(np.dot(each, terms))
    return float(total) + float(electrons_per_state) * KELVIN_RY * float(kelvin) * entropy


def _result_free_energy(result, kelvin: float) -> float:
    if hasattr(result, "occupations_up"):
        return free_energy(result.energies.total, [result.occupations_up, result.occupations_down], result.k_weights,
                           kelvin=kelvin, electrons_per_state=1.0)
    return free_energy(result.energies.total, [result.occupations], result.k_weights, kelvin=kelvin,
                       electrons_per_state=2.0)


class _Kept(Exception):
    """Ends the loop of the exact wedge after its first iteration: the state of the cheap wedge is kept."""


class _Metallic(Exception):
    """Ends the loop of the wedge of every operation after its first iteration: a magnetic metallic state."""

    def __init__(self, klass) -> None:
        super().__init__(klass.describe())
        self.klass = klass


#: A state is metallic for the check where a state is partly filled beyond this fraction (``min(f, 1 - f)``, a level
#: within 6.9 kT of the Fermi level); a smeared insulator's tails (``f (1 - f) < 1e-3``) hold no response.
CLASS_TOLERANCE = 1.0e-3


def _fields_class(fields, kelvin: float, spin: bool):
    from ..Occupations.electronic_class import electronic_class

    if fields.spin is not None:
        occupations = [channel.occupations for channel in fields.spin]
        levels = [channel.eigenvalues for channel in fields.spin]
    else:
        occupations, levels = [fields.occupations], [fields.eigenvalues]
    return electronic_class(occupations, levels, fields.k_weights, tolerance=CLASS_TOLERANCE, kelvin=kelvin,
                            electrons_per_state=1.0 if spin else 2.0)


@dataclass
class WedgeCheck:
    """What the check measured (``values``: the ``kpoint_wedge_check_*`` entries of ``timings.detail``)."""

    kept: bool = False
    free_change: float = float("nan")
    residual: float = float("nan")
    criterion: float = float("nan")
    cheap_kpoints: int = 0
    exact_kpoints: int = 0
    cheap_iterations: int = 0
    cheap_seconds: float = 0.0
    step_seconds: float = 0.0
    continued_iterations: int = 0
    line: str = ""

    def values(self) -> dict:
        return {
            "kpoint_wedge_check_kept": float(self.kept),
            "kpoint_wedge_check_free_change_ry": float(self.free_change),
            "kpoint_wedge_check_residual": float(self.residual),
            "kpoint_wedge_check_cheap_kpoints": float(self.cheap_kpoints),
            "kpoint_wedge_check_exact_kpoints": float(self.exact_kpoints),
            "kpoint_wedge_check_cheap_iterations": float(self.cheap_iterations),
            "kpoint_wedge_check_cheap_seconds": float(self.cheap_seconds),
            "kpoint_wedge_check_step_seconds": float(self.step_seconds),
            "kpoint_wedge_check_continued_iterations": float(self.continued_iterations),
        }


def _add_detail(result, values: dict) -> None:
    timings = getattr(result, "timings", None)
    detail = getattr(timings, "detail", None)
    if isinstance(detail, dict):
        detail.update(values)


def run_checked_wedge(loop, system, k_points, k_weights, *, spin: bool, callback=None, iteration_state_callback=None,
                      write=None, **keywords):
    """``(result, system)``: the single point of ``loop`` (:func:`parsec_python.SCF.kpoints.run_scf_kpoints` or
    :func:`parsec_python.SCF.kpoints.run_scf_kpoints_spin_polarized`) on the exact wedge ``(k_points, k_weights)`` of
    ``system``, through the check of the module text where :func:`wedge_check_applies`; ``system`` the prepared
    system of the state returned (that of the wedge of the whole space group where its state is kept).
    ``keywords`` go to both loops."""

    from ..Grid.kpoints import kpoint_sampling

    def say(line: str) -> None:
        if write is not None:
            write(line)

    settings = system.input.scf
    kelvin = float(settings.fermi_temperature_kelvin)
    criterion = float(settings.convergence_criterion)
    cheap = cheap_system(system)
    cheap_points, cheap_weights = kpoint_sampling(cheap.input)
    check = WedgeCheck(criterion=criterion, cheap_kpoints=int(len(cheap_weights)), exact_kpoints=int(len(k_weights)))
    last: dict = {}

    def cheap_fields(fields):
        if iteration_state_callback is not None:
            iteration_state_callback(fields)
        last["fields"] = fields
        if spin and int(fields.iteration) == 1:
            # a magnetic metal: the relaxation of the modes that break the group, which the check does not see, and
            # the continuation from the wedge's state (erratic for magnetic metals) are not worth it
            found = _fields_class(fields, kelvin, spin)
            if not found.gapped:
                raise _Metallic(found)

    say(
        f" Monkhorst_Pack_Grid: the single point starts on the wedge of all {_order(cheap.input.space_group)} "
        f"operations of the space group ({check.cheap_kpoints} k-points) and checks it against the exact wedge of "
        f"the {_order(system.input.space_group)} operations that keep the finite-difference operators "
        f"({check.exact_kpoints} k-points) at its convergence (PARSEC_FORTRAN_MESH_WEDGE=auto runs the exact wedge "
        "alone)"
    )
    started = time.perf_counter()
    try:
        result = loop(cheap, cheap_points, cheap_weights, callback=callback, iteration_state_callback=cheap_fields,
                      **keywords)
    except _Metallic as metallic:
        check.cheap_seconds = time.perf_counter() - started
        check.line = (
            " Monkhorst_Pack_Grid: the spin-polarized state of the first iteration on the wedge of every operation is "
            f"{metallic.klass.describe()}: the exact wedge from the start, as for every magnetic metal"
        )
        say(check.line)
        exact = loop(system, k_points, k_weights, callback=callback, iteration_state_callback=iteration_state_callback,
                     **keywords)
        _add_detail(exact, {**check.values(), "kpoint_wedge_check_metallic_start": 1.0})
        return exact, system
    check.cheap_seconds = time.perf_counter() - started
    check.cheap_iterations = int(result.iterations)
    fields = last.get("fields")
    free_cheap = _result_free_energy(result, kelvin)
    klass = result_class(result, kelvin=kelvin, tolerance=CLASS_TOLERANCE)
    magnetic_metal = bool(spin and not klass.gapped)
    if fields is None:
        # (no iteration ran: nothing to start the exact wedge from)
        return loop(system, k_points, k_weights, callback=callback, iteration_state_callback=iteration_state_callback,
                    **keywords), system
    if spin:
        start = {"initial_potentials": tuple(
            np.array(channel.next_effective_potential, dtype=np.float64) for channel in fields.spin
        )}
    else:
        start = {"initial_potential": np.array(fields.next_effective_potential, dtype=np.float64)}
    seen: dict = {}

    def exact_callback(record):
        if int(record.iteration) == 1:
            # the step: reported (and handed to Save_Intermediate_*) only where the exact wedge continues, so that a
            # kept state is the last one the output and eigen.dat hold
            seen["record"] = record
        elif callback is not None:
            callback(record)

    def exact_fields(fields):
        record = seen.pop("record", None)
        if record is None:
            if iteration_state_callback is not None:
                iteration_state_callback(fields)
            return
        check.step_seconds = time.perf_counter() - step_started
        occupations = (
            [channel.occupations for channel in fields.spin] if fields.spin is not None else [fields.occupations]
        )
        free_step = free_energy(record.energies.total, occupations, fields.k_weights, kelvin=kelvin,
                                electrons_per_state=1.0 if spin else 2.0)
        check.free_change = float(free_step - free_cheap)
        check.residual = float(record.plain_residual if settings.use_plain_residual else record.weighted_residual)
        if result.converged and abs(check.free_change) <= criterion and not magnetic_metal:
            check.kept = True
            raise _Kept()
        if callback is not None:
            callback(record)
        if iteration_state_callback is not None:
            iteration_state_callback(fields)

    # Dynamic_Diag_Tol off for the step and its continuation, as for Restart_Run (parsec.F90): the first solve of a
    # loop that starts from a converged potential at tolerance 0.1 would not measure the change of the energy
    # (Si 4x4x4 +1.2e-2 Ry against the true -1.5e-5)
    stepping = system
    if bool(getattr(getattr(system.input, "eigensolver", None), "dynamic_tolerance", False)):
        stepping = replace(
            system, input=replace(system.input, eigensolver=replace(system.input.eigensolver, dynamic_tolerance=False))
        )
    step_started = time.perf_counter()
    try:
        exact = loop(stepping, k_points, k_weights, callback=exact_callback, iteration_state_callback=exact_fields,
                     **start, **keywords)
    except _Kept:
        exact = None
    numbers = (
        f"the free energy moves by {check.free_change:.3e} Ry against the criterion {criterion:.1e}, the residual of "
        f"that state on it is {check.residual:.3e} (class of the state: {klass.describe()})"
    )
    if exact is None:
        check.line = (
            f" Monkhorst_Pack_Grid: the exact wedge's step from the converged state of the wedge of every operation "
            f"({check.cheap_iterations} iterations): {numbers}; the state of the wedge of every operation is kept"
        )
        say(check.line)
        _add_detail(result, check.values())
        return result, cheap
    check.continued_iterations = int(exact.iterations)
    why = (
        "the state of the wedge of every operation did not converge"
        if not result.converged
        else numbers + ("; a magnetic metal continues on the exact wedge" if magnetic_metal else "")
    )
    check.line = (
        f" Monkhorst_Pack_Grid: the exact wedge's step from the state of the wedge of every operation "
        f"({check.cheap_iterations} iterations): {why}; the exact wedge continued from it "
        f"({check.continued_iterations} iterations) and gives the result"
    )
    say(check.line)
    _add_detail(exact, check.values())
    return exact, system


def _order(group) -> int:
    return 1 if group is None else int(group.order)


__all__ = [
    "CheapWedge",
    "WedgeCheck",
    "cheap_input",
    "cheap_system",
    "free_energy",
    "run_checked_wedge",
    "wedge_check_applies",
]
