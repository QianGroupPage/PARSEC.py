"""The stability test of the converged state of a collinear spin run on the full grid
(``PARSEC_SPIN_FULL_GRID_STABILITY``).

A collinear spin loop on the full grid keeps every symmetry of its start to the rounding: from a start whose two
channels have the symmetry of the atoms (one polarization per species, the antiparallel labels of an
antiferromagnet) its iterations stay in the fields of that symmetry, and a self-consistent state of it can be a saddle
point of the free energy that a broken-symmetry state lies below.  The guard of the symmetry sectors sends a run with a
partly filled level of the start Hamiltonian to the full grid from the atomic densities, which then converges to such a
state; so does a cell below the floor of the sectors, a cluster without them, and a cell under
``PARSEC_PERIODIC_SYMMETRY=off``.  Measured (A100, 2026-11-28, criterion 1e-6 Ry): rock-salt NiO8 with the labels of
AFM-I at +-0.5 (h 0.22 bohr, 300 K, PBE) ends on the full grid 239 mRy above the state of a +-0.2 start, with the same
order of the moments; bcc Fe2 in its cubic cell at the Gamma point (a 5.42 bohr, h 0.22, PBE, 100 K, one start
polarization 0.3) ends, depending on the mixing and the start, in one of two parallel states 86 and 142 mRy above the
antiparallel one.

Under ``auto`` the converged state of such a loop (:func:`trigger`) is tested as
:mod:`.sector_stability` tests the state of the sectors, but against every perturbation of the two channel potentials
(:class:`FullSpace`), on the prepared system itself: ``J`` the Jacobian of one SCF step of both channels
(:class:`.sector_stability.FullGridSpinStep`) at the input of the last iteration, and the state is unstable where an
eigenvalue of ``J`` lies above :data:`.sector_stability.BOUND` (the Hessian of the free energy at a self-consistent
state has the inertia of ``1 - K chi_0``: Herbst and Levitt, J. Comput. Phys. 459, 111127 (2022)).  An unstable state
is followed as there: the free energy of one SCF step along the top Ritz vector and at its flip patterns
(:func:`.sector_stability.flip_pattern`), and, where one point lies ``GAIN`` below the state, the loop continues from
the lowest point (stopped by ``ContinuationWatch``).  A stable state whose largest eigenvalue is at least :data:`SOFT`
(a soft mode) gets the flip patterns of its top Ritz vectors as candidate starts (:func:`soft_mode_candidates`), with
the same continuation where one lies ``GAIN`` below it: a lower state of another basin (the parallel bcc Fe2 state
above: 0.994, a pattern 13.8 mRy below at one step, whose continuation reaches the energy of the antiparallel state but
stalls at a residual of 3e-5 to 4e-4 Ry, so the parallel state is kept at 1e-6).  A converged continuation whose free
energy lies :data:`.sector_stability.CONTINUATION_MARGIN` below the state replaces it; otherwise the state is kept with
its eigensolver states as the loop left them (the probes work on states of their own).  So the result is never above the result of
``off`` and never unconverged where that converged.  A loop that did not converge is not tested: its last iterate is
unstable where the loop stalls (fcc Ni4 at 1000 K 1.67, rock-salt CoO8 and FeO8 AFM-I 2.3 and 1.7), but the
continuation from it stalls too, and the Fe atom's last iterate is stable (0.96; A100, 2026-11-28, criteria 2e-4 and
1e-6: no lower converged state in six such loops, 11 to 70 s more each).

With LDA+U (``PARSEC_SPIN_STABILITY_LDAU=auto``, :mod:`.sector_stability`) the occupation matrices of both channels
join the input of the steps and count among the perturbations, and an unstable state is followed with them.  The
collinear spin k-point loops take this test as well (:mod:`.kpoint_spin_stability`, ``PARSEC_SPIN_STABILITY_KPOINTS``).

``off`` (the default): no test, bit for bit as before.  The driver side is :func:`tested_full_grid_result`, called by
``acceleration.driver.run_scf`` (a spin run without the sectors) and by ``_SpinSectorFallback.run`` (the full grid that
a guard of the sectors sent the run to).

Units Ry, bohr.  Nothing here prints or opens files.
"""

from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np

SWITCH = "PARSEC_SPIN_FULL_GRID_STABILITY"
_SETTINGS = ("auto", "off")
#: The value of :data:`SWITCH` where none is named.
DEFAULT = "off"
#: The largest eigenvalue of the response of a stable state from which the flip patterns of its top Ritz vectors are
#: tried as candidate starts (:func:`soft_mode_candidates`).
SOFT = 0.9


def spin_full_grid_stability_setting() -> str:
    """``PARSEC_SPIN_FULL_GRID_STABILITY``: ``auto`` tests the converged state of a collinear spin run on the full grid
    of the accelerated driver where :func:`trigger` names a reason, and continues from an unstable state (this
    module); ``off`` (the default) runs as before, bit for bit.  Another value is an error before the SCF."""

    text = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be auto or off, not {text!r}")
    # (PARSEC_SPIN_STABILITY_LDAU and PARSEC_SPIN_STABILITY_KPOINTS: whether the tests take LDA+U runs and the k-point
    # loops, read with it)
    from .kpoint_spin_stability import spin_stability_kpoints_setting
    from .sector_stability import spin_stability_ldau_setting

    spin_stability_ldau_setting()
    spin_stability_kpoints_setting()
    return text


class FullSpace:
    """Every perturbation of the two channel potentials (the layout of :class:`.sector_stability.OrbitSymmetry`, one
    array of both channels): the centre is the state itself and the whole response counts.  With LDA+U the
    occupation matrices of both channels follow the potentials in the same array, and count as well (``orbit``: the
    space of the potentials, this one)."""

    def __init__(self, size: int, channels: int = 2) -> None:
        self.size = int(size)
        self.channels = int(channels)
        self.orbits = self.size
        self.generators = 0
        self.orbit = self

    def symmetric(self, combined: np.ndarray) -> np.ndarray:
        return np.array(combined, dtype=np.float64, copy=True).reshape(-1)

    def breaking(self, combined: np.ndarray) -> np.ndarray:
        return np.array(combined, dtype=np.float64, copy=True).reshape(-1)


def _world_size() -> int:
    """The ranks of an MPI run of this process (1 where mpi4py was not imported)."""

    module = sys.modules.get("mpi4py.MPI")
    if module is None:
        return 1
    try:
        return int(module.COMM_WORLD.Get_size())
    except Exception:  # pragma: no cover - an MPI library that does not answer
        return 1


def _replicated_mpi_run(system) -> bool:
    """Whether every rank of this MPI run solves the whole calculation alike (``--mpi`` of the command line, whose
    accelerated driver is replicated: a cluster, a Gamma cell under ``PARSEC_MPI_GAMMA_SPIN=on``), so that each tests
    its state as one process does, with no collective call (``PARSEC_SPIN_STABILITY_MPI=auto``; ``off`` declines, as
    before).  Not the MPI full-SCF runner, whose ranks divide the sectors of the run (its sector eigensolver names
    the MPI context)."""

    from ..Parallel import mpi
    from .kpoint_spin_stability import spin_stability_mpi_setting

    if spin_stability_mpi_setting() != "auto" or not mpi.requested():
        return False
    for owner in (getattr(system, "backend", None), getattr(system, "eigenproblem_solver", None)):
        for candidate in (owner, getattr(owner, "symmetry_eigensolver", None)):
            if getattr(candidate, "mpi_context", None) is not None:
                return False
    return True


def refusal(system, warm_start) -> str | None:
    """Why the converged state of this full-grid run is not tested under ``auto``, ``None`` where it is: the first
    structure of a collinear spin run of a semilocal functional with Fermi-Dirac occupations on the CuPy backend of one
    process (no MPI ranks, or every rank of ``--mpi`` alike under ``PARSEC_SPIN_STABILITY_MPI=auto``:
    :func:`_replicated_mpi_run`), with the CHEBFF or CHEBDAV eigensolver, without TS, a hybrid, a meta-GGA or the route of
    ``PARSEC_SPIN_FLIP_SYMMETRY=auto``; with LDA+U where the device Hamiltonians hold its term, under
    ``PARSEC_SPIN_STABILITY_LDAU=auto`` (the default; ``off`` declines LDA+U, as before)."""

    if warm_start is not None:
        return "a later structure of the run, or a run that continues another"
    if _world_size() > 1 and not _replicated_mpi_run(system):
        return "the ranks of an MPI run"
    from .sector_stability import spin_stability_ldau_setting
    from .spin_flip import spin_flip_from_start

    reference = getattr(system, "reference", system)
    scf = reference.input.scf
    hubbard = getattr(system, "hubbard_device", None) is not None or getattr(reference, "hubbard", None) is not None
    for flag, text in (
        (not getattr(scf, "spin_polarized", False), "a run without spin polarization"),
        (scf.is_hybrid, "a hybrid functional"),
        (scf.is_meta_gga, "a meta-GGA"),
        (scf.fixed_occupations is not None, "the occupations of occup.in"),
        (getattr(scf, "van_der_waals", False), "Van_Der_Waals"),
        (getattr(system, "exchange_device", None) is not None, "an exact-exchange operator"),
        (getattr(system, "meta_gga_device", None) is not None, "a meta-GGA"),
        (hubbard and spin_stability_ldau_setting() != "auto", "LDA+U"),
        (hubbard and getattr(system, "hubbard_device", None) is None, "LDA+U without the term on the devices"),
        (getattr(system, "scalar_field_adapter", None) is not None, "a loop in symmetry sectors"),
        (spin_flip_from_start(system), "the route of PARSEC_SPIN_FLIP_SYMMETRY=auto"),
    ):
        if flag:
            return text
    if getattr(getattr(system, "backend_info", None), "selected", None) != "cupy":
        return "a backend other than CuPy"
    if reference.input.eigensolver.method not in ("chebff", "chebdav"):
        return f"Eigensolver: {reference.input.eigensolver.method}"
    for_channel = getattr(getattr(system, "eigenproblem_solver", None), "for_spin_channel", None)
    if not callable(for_channel):
        return "an eigensolver without a solver per spin channel"
    return None


def trigger(system, result, guard_route: bool = False) -> str | None:
    """Why the converged state of ``result`` is tested (``None``: it is not): the species start with polarizations of
    opposite sign (an antiferromagnetic or broken-symmetry start, which the loop keeps the symmetry of), a guard of the
    symmetry sectors sent the run to the full grid (a partly filled level of a symmetric start), or the state ends with
    a partly filled pair of degenerate levels (:func:`.spin_sectors.partly_filled_doublets`)."""

    from parsec_python.SCF.spin_polarized import opposite_spin_starts

    from .spin_sectors import partly_filled_doublets

    if opposite_spin_starts(system):
        return "start polarizations of opposite sign"
    if guard_route:
        return "a guard of the symmetry sectors sent the run to the full grid"
    channels = getattr(result, "spin", None)
    if channels is not None and partly_filled_doublets(channels) is not None:
        return "a partly filled pair of degenerate levels at the end"
    return None


def labelled_moments_of(system, result) -> tuple[str, bool]:
    """:func:`.sector_stability.labelled_moments` of a spin ``result`` on the grid of ``system``."""

    from .sector_stability import labelled_moments

    reference = getattr(system, "reference", system)
    atoms = tuple(reference.atoms)
    species = reference.input.pseudopotentials
    starts = [float(getattr(species.get(atom.symbol), "initial_spin_polarization", 0.0) or 0.0) for atom in atoms]
    lattice = getattr(getattr(reference.input, "periodic_cell", None), "lattice_vectors", None)
    return labelled_moments(
        reference.grid.coordinates,
        [atom.position for atom in atoms],
        [atom.symbol for atom in atoms],
        starts,
        [channel.density for channel in result.spin],
        reference.grid.volume_element,
        lattice,
    )


def _channel_solvers(system):
    for_channel = system.eigenproblem_solver.for_spin_channel
    return [for_channel(spin) for spin in range(2)]


#: The attributes of a persistent eigensolver (``Eigensolvers.eigval.CuPyEigvalSolver``) besides its state that its
#: solves change: put back with the state where the state of the loop is kept.
_SOLVER_ATTRIBUTES = ("settings", "_growth_start", "_growth_solves", "_handover_disabled")
#: The mark of a run that left the spin-flip route (``SCF.spin_polarized.SPIN_FLIP_LEFT``), and a placeholder for an
#: attribute that was not there.
_SPIN_FLIP_LEFT = "spin_flip_left"
_MISSING = object()
#: The chronological predictor of the Poisson solves (the two last right-hand sides and solutions of a cluster's
#: Hartree solver, ``Hartree/native_poisson.py``, ``Hartree/cupy_resident.py``, ``Hartree/variational.py``): the solves
#: of the probes extend it, and the first solves of a next structure start from it.
_HARTREE_ATTRIBUTES = (
    "history", "_previous_rhs", "_previous_previous_rhs", "_previous_solution", "_previous_previous_solution",
    "chronological_prediction_calls", "last_chronological_alpha",
)


def _hartree_holders(system) -> list:
    """The objects of the Hartree solver of ``system`` (and those it holds, of this package) that keep a predictor."""

    found = []
    seen = set()

    def visit(item, depth):
        if item is None or id(item) in seen or depth > 5:
            return
        if callable(item) and getattr(item, "__closure__", None):
            # (a solve written as a closure: the solvers it holds)
            seen.add(id(item))
            for cell in item.__closure__:
                try:
                    visit(cell.cell_contents, depth + 1)
                except ValueError:  # an empty cell
                    pass
            return
        if not hasattr(item, "__dict__") or not type(item).__module__.startswith("parsec_python"):
            return
        seen.add(id(item))
        fields = vars(item)
        if any(name in fields for name in _HARTREE_ATTRIBUTES):
            found.append(item)
        for value in fields.values():
            visit(value, depth + 1)

    visit(getattr(system, "hartree_solver", None), 0)
    return found


def _host_copy(state):
    """A host copy of a device eigensolver state: the vectors in their order and the eigenvalues; the Rayleigh-Ritz
    workspace (``ritz_workspace``) is dropped (as the offload of ``Eigensolvers.eigval`` drops it), so that the device
    holds nothing of the state during the test."""

    from dataclasses import replace

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    return replace(state, subspace=replace(
        state.subspace, vectors=cp.asnumpy(state.subspace.vectors),
        eigenvalues=np.asarray(cp.asnumpy(state.subspace.eigenvalues)), ritz_workspace=None,
    ))


def _device_copy(state):
    from dataclasses import replace

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    vectors = state.subspace.vectors
    return replace(state, subspace=replace(
        state.subspace,
        vectors=cp.asarray(vectors, dtype=cp.float64, order="F" if np.isfortran(vectors) else "C"),
        eigenvalues=cp.asarray(state.subspace.eigenvalues, dtype=cp.float64),
    ))


class _StateSnapshot:
    """What the eigensolvers of both channels hold before the test, put back where the state of the loop is kept: the
    device state objects themselves (the result names the same objects; the probes and a continuation solve from
    states of their own and never write into these) and the attributes of :data:`_SOLVER_ATTRIBUTES`, so that the
    forces, the outputs and the warm start of a next structure read and continue exactly what the loop left.  No copy is
    made: the device holds these states during the test as it holds the result's.  A state that the result does not
    name (the down channel's of a loop that took the spin-flip route late, solved last before the switch) is kept on the
    host instead, so that the device does not hold it beside the probes.  The predictor of the Hartree solves
    (:data:`_HARTREE_ATTRIBUTES`) is put back too, and so are the mark of a continuation that left the spin-flip route
    and the backend detail that says so (a later structure then takes the route as under ``off``)."""

    def __init__(self, system, result) -> None:
        states = getattr(result, "eigensolver_state", None)
        self.result_states = None if states is None else tuple(states)
        # (a continuation that leaves the spin-flip route marks the system and its backend detail for the rest of the
        # run, SCF.spin_polarized.leave_spin_flip: put back where the state of the loop is kept)
        fields = vars(system) if hasattr(system, "__dict__") else {}
        self.flip_left = fields.get(_SPIN_FLIP_LEFT, _MISSING)
        self.backend_info = getattr(system, "backend_info", None)
        backend = getattr(system, "backend", None)
        self.backend_object_info = getattr(backend, "info", None) if backend is not None else None
        named = {id(state) for state in (self.result_states or ()) if state is not None}
        self.solvers = []
        for channel in _channel_solvers(system):
            solver = getattr(channel, "solver", None)
            if solver is None:
                self.solvers.append(None)
                continue
            state = getattr(solver, "_state", None)
            on_host = state is not None and id(state) not in named and getattr(state, "subspace", None) is not None
            self.solvers.append((
                _host_copy(state) if on_host else state,
                on_host,
                {name: getattr(solver, name) for name in _SOLVER_ATTRIBUTES if hasattr(solver, name)},
            ))
            if on_host:
                solver._state = None
        self.hartree = []
        for holder in _hartree_holders(system):
            fields = vars(holder)
            self.hartree.append((holder, {
                # (a list the solver appends to: a copy of it, whose arrays it never writes into)
                name: (list(fields[name]) if isinstance(fields[name], list) else fields[name])
                for name in _HARTREE_ATTRIBUTES if name in fields
            }))

    def put_back(self, system, result, attach) -> None:
        for channel, saved in zip(_channel_solvers(system), self.solvers):
            solver = getattr(channel, "solver", None)
            if solver is None:
                continue
            if saved is None:
                # (the test made this solver: the loop had none)
                channel.solver = None
                continue
            state, on_host, attributes = saved
            solver._state = None
            solver._state = _device_copy(state) if on_host else state
            for name, value in attributes.items():
                setattr(solver, name, value)
        if self.result_states is not None:
            attach(result, self.result_states)
        for holder, fields in self.hartree:
            for name, value in fields.items():
                setattr(holder, name, list(value) if isinstance(value, list) else value)
        try:
            fields = vars(system)
            if self.flip_left is _MISSING:
                fields.pop(_SPIN_FLIP_LEFT, None)
            else:
                fields[_SPIN_FLIP_LEFT] = self.flip_left
            if self.backend_info is not None:
                system.backend_info = self.backend_info
            backend = getattr(system, "backend", None)
            if backend is not None and self.backend_object_info is not None:
                backend.info = self.backend_object_info
        except (AttributeError, TypeError):
            pass


def tested_full_grid_result(system, run, result, *, callback=None, warm_start=None, guard_route: bool = False,
                            attach=None, say_final=None, free_pools=None, **keywords):
    """The result of a converged collinear spin loop on the full grid of ``system`` under
    ``PARSEC_SPIN_FULL_GRID_STABILITY=auto`` (the module text); ``result`` itself under ``off``, where :func:`refusal`
    or :func:`trigger` decline, and wherever the test cannot be made.  ``run(system, callback=, warm_start=,
    **keywords)`` runs the loop of the continuation; ``attach(result, states)`` names eigensolver states of a result
    (``driver._attach_states``), ``say_final(callback, result)`` hands its last iteration to the callback again,
    ``free_pools()`` gives the device pools back."""

    if spin_full_grid_stability_setting() != "auto":
        return result
    channels = getattr(result, "spin", None)
    if channels is None or len(channels) != 2 or not bool(getattr(result, "converged", False)):
        return result
    declined = refusal(system, warm_start)
    if declined is not None:
        if warm_start is None and callback is not None:
            # (once, at the first structure of a run)
            callback(skipped_record(declined))
        return result
    why = trigger(system, result, guard_route)
    if why is None:
        return result
    from parsec_python.SCF.single_point import SCFWarmStart, _number_of_states

    from . import sector_stability as stab

    started = time.perf_counter()
    free_pools = free_pools or (lambda: None)
    reference = getattr(system, "reference", system)
    temperature = float(reference.input.scf.fermi_temperature_kelvin)
    free_kept = stab.spin_free_energy(result.energies.total, [channel.occupations for channel in channels], temperature)
    grid, atoms = reference.grid, tuple(reference.atoms)
    lattice = getattr(getattr(reference.input, "periodic_cell", None), "lattice_vectors", None)
    space = FullSpace(grid.size)
    hubbard_centre = None
    hubbard_atoms = None
    projectors = getattr(system, "hubbard", None)
    if projectors is not None:
        # LDA+U (PARSEC_SPIN_STABILITY_LDAU=auto): the occupation matrices of the input of the last iteration join the
        # input of the steps
        terms = getattr(result, "hubbard", None)
        if terms is None:
            _say(callback, "the state was not tested", f"{why}; the occupation matrices of the loop are not in its "
                 "result", "spin_full_grid_stable")
            return result
        hubbard_centre = np.asarray(terms.occupations, dtype=np.float64)
        hubbard_atoms = tuple(int(atom) for atom in projectors.atom_indices)

    orbitals = []
    for channel in channels:
        found = channel.wavefunctions
        export = getattr(found, "to_full_device", None) or getattr(found, "to_full_host", None)
        try:
            orbitals.append(export() if callable(export) else found)
        except (RuntimeError, ValueError):
            return result
        if getattr(orbitals[-1], "ndim", 0) != 2:
            return result
    try:
        snapshot = _StateSnapshot(system, result)
    except (AttributeError, TypeError, ValueError, MemoryError):
        return result

    def labels():
        partition = stab.nearest_atoms(grid.coordinates, [atom.position for atom in atoms], lattice)
        return partition, len(atoms)

    def put_back():
        snapshot.put_back(system, result, attach)
        gc.collect()
        free_pools()

    try:
        step = stab.FullGridSpinStep(system, _number_of_states(system), result.hartree_potential)
        outcome = stab.test_sector_state(
            step,
            space,
            [channel.input_effective_potential for channel in channels],
            [channel.density for channel in channels],
            orbitals,
            [channel.eigenvalues for channel in channels],
            float(result.fermi_level),
            labels,
            hubbard=hubbard_centre,
            within=False,
        )
    except (NotImplementedError, MemoryError) as error:
        del orbitals
        step = None
        put_back()
        _say(callback, "the state was not tested", f"{why}; {type(error).__name__}: {error}", "spin_full_grid_stable")
        return result
    del orbitals
    report, line = outcome.report, outcome.line
    summary = [f"(tested for {why}; the orbitals of the loop taken over in {outcome.setup:.2f} s, the test and its "
               f"line search {outcome.seconds - outcome.setup:.2f} s)", _report_text(report)]
    if line is not None:
        summary.append(line.text().replace("the state of the sectors", "the state of the loop"))
    values = {
        "spin_full_grid_stability_largest": float(report.largest),
        "spin_full_grid_stability_probes": float(report.probes),
        "spin_full_grid_stability_seconds": float(outcome.seconds),
    }

    def finish(reason, route="spin_full_grid_stable", continued_loop=False):
        nonlocal step
        step = None
        outcome.states = outcome.start = None
        put_back()
        values["spin_full_grid_stability_total_seconds"] = float(time.perf_counter() - started)
        _add_detail(result, values)
        _say(callback, reason, None, route, summary)
        if continued_loop and say_final is not None:
            # (the iterations of the loop that continued were printed last: the kept state's last one follows)
            say_final(callback, result)
        return result

    if report.centre_deviation > stab.CENTRE_LEVEL_TOLERANCE:
        return finish(f"the state of the loop is kept untested: the levels of one step at its input differ from its "
                      f"own by {report.centre_deviation:.2e} Ry")
    soft = False
    if (not report.unstable and report.largest >= SOFT and report.vector is not None
            and stab.hubbard_line_search(projectors)):
        # a soft mode of a stable state: its flip patterns as candidate starts (a lower state in another basin)
        try:
            found = soft_mode_candidates(step, report, labels, hubbard_atoms)
        except MemoryError:
            # (the candidates do not fit: the state is kept as a stable one)
            found = None
            gc.collect()
            free_pools()
        if found is not None:
            soft = True
            line, states = found
            outcome.line = line
            summary.append(_pattern_text(line))
            values.update(spin_full_grid_pattern_gain=float(line.gain), spin_full_grid_pattern_seconds=float(line.seconds))
            if line.pays:
                start = np.asarray(line.start, dtype=np.float64).reshape(-1)
                points = grid.size
                outcome.start = (start[:points].copy(), start[points:2 * points].copy())
                if hubbard_atoms is not None:
                    outcome.hubbard_start = start[2 * points:].reshape(2, -1, 5, 5).copy()
                outcome.states = states
    if not report.unstable and not outcome.continues:
        text = "the state of the loop is stable against every perturbation of the channel potentials"
        if report.largest >= 1.0:
            text += (f" (an eigenvalue of {report.largest:.4f}, from 1 to the bound of the accuracy of the test: a "
                     "lower state may exist)")
        if soft:
            text += (f"; no flip pattern of its soft modes lies {line.tolerance:g} Ry below it")
        return finish(text)
    if not outcome.continues and line is None:
        # (a J of LDA+U: no line search)
        return finish(f"the state of the loop is kept although it is unstable (largest eigenvalue {report.largest:.4f}):"
                      " with a J of LDA+U the test makes no line search (the energy of the term is not the integral of "
                      "its potential matrices)")
    if not outcome.continues:
        return finish(
            f"the state of the loop is kept: its free energy goes down by less than {line.tolerance:g} Ry along the "
            "direction of the instability and at its flip patterns, which does not pay a continuation"
        )
    # the loop from the lowest point, with the states of the step there
    step._centre = None
    try:
        held = step.adopt(outcome.states)
    except MemoryError as error:
        return finish(f"the state of the loop is kept: the start of the continuation does not fit the device "
                      f"({type(error).__name__})")
    gc.collect()
    free_pools()
    settings = reference.input.scf
    criterion = keywords.get("convergence_criterion") or settings.convergence_criterion
    watch = stab.ContinuationWatch(free_kept, criterion=criterion)

    class _Stopped(Exception):
        pass

    from parsec_python.models import SCFIteration

    def watched(record):
        if callback is not None:
            callback(record)
        if isinstance(record, SCFIteration) and record.energies is not None:
            free = stab.spin_free_energy(record.energies.total, [record.occupations], temperature)
            residual = record.plain_residual if settings.use_plain_residual else record.weighted_residual
            if watch(record.iteration, free, residual):
                raise _Stopped()

    _say(callback, ("a stable state of the loop with a soft mode, one of whose flip patterns lies below it"
                    if soft else "a state of the loop that is unstable (an eigenvalue of the SCF response above 1: the "
                    "free energy goes down along it)"), None, "spin_full_grid_unstable",
         summary + ["the loop continues from the lowest of those points; a converged state of it below the state of "
                    "the loop is kept"])
    start = SCFWarmStart(
        input_potential=outcome.start,
        hartree_potential=np.asarray(result.hartree_potential, dtype=np.float64),
        eigensolver_state=held,
        # (LDA+U: the occupation matrices of that point, the input of the first iteration)
        hubbard_occupations=outcome.hubbard_start,
    )
    del held
    outcome.states = outcome.start = outcome.hubbard_start = None
    step = None
    continued = None
    stopped = False
    try:
        continued = run(system, callback=watched, warm_start=start, **keywords)
    except _Stopped:
        stopped = True
    except MemoryError as error:
        del start
        return finish(f"the state of the loop is kept: the continuation ran out of device memory "
                      f"({type(error).__name__})", continued_loop=True)
    del start
    free_continued = None
    if continued is not None:
        free_continued = stab.spin_free_energy(
            continued.energies.total, [channel.occupations for channel in continued.spin], temperature
        )
        values["spin_full_grid_continuation_iterations"] = float(continued.iterations)
    else:
        values["spin_full_grid_continuation_iterations"] = float(watch.stopped_at or 0)
    if continued is not None and continued.converged and free_continued < free_kept - stab.CONTINUATION_MARGIN:
        before, _ = labelled_moments_of(system, result)
        after, kept = labelled_moments_of(system, continued)
        lines = [f"free energy {free_continued:.10f} Ry against {free_kept:.10f} Ry of the state of the loop",
                 f"moments of the atoms by label (bohr magnetons): the loop {before}; the continuation {after}"]
        if not kept:
            lines.append("the continued state does not keep the labelled order of the start polarizations; "
                         f"{SWITCH}=off keeps the state of the loop")
        values["spin_full_grid_continuation_gain"] = float(free_kept - free_continued)
        values["spin_full_grid_stability_total_seconds"] = float(time.perf_counter() - started)
        _add_detail(continued, values)
        _say(callback, f"the converged state of the continuation is kept, {free_kept - free_continued:.3e} Ry below "
             "the state of the loop", None, "spin_full_grid_continued", summary + lines)
        return continued
    if stopped:
        reason = (f"the state of the loop is kept: the continuation stopped after {watch.stopped_at} iterations "
                  f"({watch.reason.replace('that of the sectors', 'that of the loop')})")
    elif continued is not None and not continued.converged:
        reason = "the state of the loop is kept: the continuation did not converge"
    else:
        reason = ("the state of the loop is kept: the converged state of the continuation is not below it "
                  f"({free_continued - free_kept:+.3e} Ry)")
    del continued
    return finish(reason, route="spin_full_grid_continued", continued_loop=True)


def soft_mode_candidates(step, report, labels, hubbard_atoms=None):
    """The flip patterns (:func:`.sector_stability.combined_flip_pattern`; with LDA+U, ``hubbard_atoms`` the atoms of
    the LDA+U atoms, the occupation matrices of the two channels exchanged on the atoms turned over) of the top Ritz
    vectors of a stable state whose
    largest eigenvalue lies from :data:`SOFT` to the bound: a soft mode that moves two groups of atoms against each
    other points to a state of another basin, the moments of one group turned over.  ``(line, states)``: a
    ``LineReport`` of the free energy of one SCF step at the state (the reference) and at the lowest pattern after
    ``PATTERN_PASSES`` eigensolver steps (the Mermin free energy of its density matrix, an upper bound of the lowest
    free energy), and the states of both channels there where it lies ``GAIN`` below (else ``None``); ``None`` where
    no pattern splits the atoms."""

    from . import sector_stability as stab

    if labels is None:
        return None
    partition, atoms = labels()
    patterns = []
    points = int(step.points)
    for candidate in (report.vector, *report.others):
        found = stab.combined_flip_pattern(report.centre, candidate, partition, atoms, points, hubbard_atoms)
        if found is not None and not any(np.array_equal(found[1], other[1]) for other in patterns):
            patterns.append(found)
    if not patterns:
        return None
    started = time.perf_counter()
    step.restore()
    reference = float(step(report.centre, stab.LINE_PASSES, energy=True)[2])
    best = None
    states = None
    for start_point, flipped in patterns:
        step.restore()
        value = float(step(start_point, stab.PATTERN_PASSES, energy=True)[2])
        if best is None or value < best[0]:
            best = (value, flipped, start_point)
            states = step.states_now() if value < reference - stab.GAIN else None
    line = stab.LineReport(
        reference=reference, points=((0.0, reference),), shift=0.0, lowest=reference,
        seconds=time.perf_counter() - started, pattern=best[0], flipped=int(np.count_nonzero(best[1])),
        start=best[2], patterns=len(patterns),
    )
    return line, (states if line.pays else None)


def _pattern_text(line) -> str:
    from .sector_stability import PATTERN_PASSES

    return (
        f"of {line.patterns} flip pattern(s) of its soft modes the lowest, the local field of {line.flipped} atom(s) "
        f"turned over, {line.reference - line.pattern:+.3e} Ry below the state of the loop ({PATTERN_PASSES} "
        f"eigensolver steps; a continuation from {line.tolerance:g} Ry; {line.seconds:.2f} s)"
    )


def skipped_record(reason: str):
    """The NOTE of a spin run under ``auto`` whose state is not tested (``reason``; route ``spin_stability_skipped``,
    as ``PARSEC_SPIN_SECTOR_STABILITY`` says it)."""

    from parsec_python.models import SpinSectorFallbackRecord

    return SpinSectorFallbackRecord(
        stage="the preparation",
        largest_fractional_occupation=0.0,
        tolerance=0.0,
        reason=f"{SWITCH}=auto is not applied to this run: {reason}",
        measure="",
        route="spin_stability_skipped",
    )


def _report_text(report) -> str:
    return (
        f"largest eigenvalue {report.largest:.4f} of the SCF response to perturbations of the channel potentials "
        f"(unstable from {report.bound:g}; {report.probes} probes of {report.passes} eigensolver step(s) of both "
        "channels, Ritz values " + " ".join(f"{value:.3f}" for value in report.ritz[:4])
        + ("" if report.converged else "; not converged within the probes") + f"; {report.seconds:.2f} s)"
    )


def _add_detail(result, values: dict) -> None:
    detail = getattr(getattr(result, "timings", None), "detail", None)
    if isinstance(detail, dict):
        detail.update(values)


def _say(callback, reason, extra, route, lines=()) -> None:
    if callback is None:
        return
    from parsec_python.models import SpinSectorFallbackRecord

    callback(SpinSectorFallbackRecord(
        stage="the stability test after the SCF loop",
        largest_fractional_occupation=0.0,
        tolerance=0.0,
        multiplets=tuple(lines) + (() if extra is None else (extra,)),
        reason=reason,
        measure="",
        route=route,
    ))


__all__ = [
    "DEFAULT",
    "FullSpace",
    "SWITCH",
    "labelled_moments_of",
    "refusal",
    "skipped_record",
    "spin_full_grid_stability_setting",
    "tested_full_grid_result",
    "trigger",
]
