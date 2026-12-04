"""The stability tests of the state of a collinear spin k-point loop (``PARSEC_SPIN_STABILITY_KPOINTS``).

The collinear spin k-point loop (:func:`parsec_python.SCF.kpoints.run_scf_kpoints_spin_polarized`: a spin cell with a
k-point mesh, the 1x1x1 driver of a spin cell at the Gamma point with LDA+U or with forces, relaxations and dynamics)
keeps, as the full grid of a cluster does, every symmetry of its start to the rounding, and in the sectors of its
k-points (:mod:`.kpoint_sectors`) every operation they assume.  Its converged state can be a saddle point of the free
energy.  The opt-in tests of the accelerated driver test such a state there (:mod:`.sector_stability`,
``PARSEC_SPIN_SECTOR_STABILITY``; :mod:`.full_grid_stability`, ``PARSEC_SPIN_FULL_GRID_STABILITY``); this module
gives them the k-point loop:

* :class:`KPointSpinStep` is one SCF step of both channels of every k-point (the interface of
  :class:`.sector_stability.FullGridSpinStep` that :func:`.sector_stability.test_sector_state` reads): the levels of
  every task (k-point and channel) from ``PASSES`` eigensolver steps of a solver with one task per k-point and channel
  (:func:`parsec_python.SCF.kpoint_solver.make_kpoint_solver` of the loop's job without its sectors) from the states
  of the centre, one Fermi level over all of them, the channel densities, the Hartree and exchange-correlation
  potentials, with LDA+U the k-summed occupation matrices (``KPointHubbard.terms``), and the free energy of the density
  matrix of the step (the entropy weighted by the k-points).
* A loop without sectors (one task per k-point; the guard's route of the sectors, a cell without them) under
  ``PARSEC_SPIN_FULL_GRID_STABILITY=auto``: where its species start with polarizations of opposite sign, the guard of
  its sectors sent it there, or a k-point ends with a partly filled pair of degenerate levels, its converged state is
  tested against every perturbation of the channel potentials (:class:`.full_grid_stability.FullSpace`), with the
  flip patterns of a soft mode (:func:`.full_grid_stability.soft_mode_candidates`), as the full grid of a cluster.
* A loop in the sectors of its k-points with the symmetry guard (``PARSEC_KPOINT_SECTOR_GUARD=auto``) under
  ``PARSEC_SPIN_SECTOR_STABILITY=auto``: tests 1 and 3 of the guard put their reports aside, the loop converges in the
  sectors, and where one of them would have fired, the doublet note of ``PARSEC_SPIN_GUARD_DOUBLETS`` would be printed
  or the species start with opposite signs, its state is tested against the perturbations that break the operations
  its sectors assume (:class:`.sector_stability.OrbitSymmetry` of the rows of the guard's group,
  ``SectorKPointSolver.stability_rows``), the orbitals of the sectors on the whole grid starting the solver of the
  test (``SectorKPointSolver.vectors``, completed by seeded random columns, three passes; their levels must agree with
  those of the sectors within ``CENTRE_LEVEL_TOLERANCE``).
* An unstable state gets the line search and the flip patterns of :mod:`.sector_stability`, and where one point lies
  ``GAIN`` below it the loop with one task per k-point continues from the lowest point with the states of the step
  there (watched by ``ContinuationWatch`` on the free energy of every iteration); a converged continued state
  ``CONTINUATION_MARGIN`` below the state of the loop replaces it.  Where a guard test was put aside, the guard's route
  of ``off`` (the loop again from the start with one task per k-point) runs after the test as under ``off``, and its
  result is kept unless the continued state lies below it or that route did not converge: never above ``off``, never
  unconverged where ``off`` converged.

A loop that symmetrizes its channel densities over the group (``Symmetrize_Charge_Density``, the irreducible wedge of a
mesh) is tested with steps that symmetrize them alike, so its response and continuation hold the perturbations that
keep the group (an order of the moments the labels allow among them, the collapse of an order).  Not tested (a NOTE at
the first structure under ``auto``): a later structure of a relaxation or dynamics run, a hybrid's Fock loop, a
meta-GGA, ``occup.in`` and ``Van_Der_Waals``.  ``off``: no test on the k-point loops, bit for bit as before.

Under ``--mpi`` (``PARSEC_SPIN_STABILITY_MPI=auto``, since 2026-11-29; ``off`` declines with a NOTE, as before) the
loops of the MPI k-point pools with one task per k-point and channel are tested on every rank alike (the SCF driver is
replicated there): each rank hands its column shares of the Ritz states of its tasks, with the plan of the pools
(``kpoint_pools.RankStates``), to the solver of the test and to that of the continuation, whose pools the same job
forms alike (where they do not, the test or the continuation declines on every rank); the steps of the test are the
collective solves and density sums of the pools.  A loop in the sectors of its k-points under ``--mpi`` (whose
orbitals on the whole grid the pools do not gather) and the row-distributed spinor solver decline at the end of the
loop.

Units Ry, bohr.  Nothing here prints or opens files.
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

SWITCH = "PARSEC_SPIN_STABILITY_KPOINTS"
_SETTINGS = ("auto", "off")
#: The value of :data:`SWITCH` where none is named.
DEFAULT = "auto"
#: The seed of the random columns that complete the orbitals of the sectors to the working states of a k-point.
SEED = 20261128


def spin_stability_kpoints_setting() -> str:
    """``PARSEC_SPIN_STABILITY_KPOINTS``: ``auto`` (the default; it acts only where ``PARSEC_SPIN_SECTOR_STABILITY`` or
    ``PARSEC_SPIN_FULL_GRID_STABILITY`` is ``auto``) gives their tests the collinear spin k-point loops (this module);
    ``off`` keeps those loops untested, as before.  Another value is an error before the SCF."""

    text = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be auto or off, not {text!r}")
    spin_stability_mpi_setting()
    return text


MPI_SWITCH = "PARSEC_SPIN_STABILITY_MPI"
#: The value of :data:`MPI_SWITCH` where none is named.
MPI_DEFAULT = "auto"


def spin_stability_mpi_setting() -> str:
    """``PARSEC_SPIN_STABILITY_MPI``: ``auto`` (the default since 2026-11-29; it acts only where an opt-in spin
    stability test is ``auto``) gives those tests the runs of ``--mpi``: the collinear spin k-point loops of the MPI
    k-point pools with one task per k-point and channel, every rank testing with the column shares of its tasks
    (``kpoint_pools.RankStates``), and the full grid of a cluster that every rank of ``--mpi`` solves alike
    (:mod:`.full_grid_stability`); ``off`` declines them with a NOTE, as before.  The MPI full-SCF runner declines
    either way.  Another value is an error before the SCF."""

    text = os.environ.get(MPI_SWITCH, MPI_DEFAULT).strip().lower() or MPI_DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{MPI_SWITCH} must be auto or off, not {text!r}")
    return text


def collinear_kpoint_route(problem) -> bool:
    """Whether a spin input of a periodic cell is solved by the collinear spin k-point loop (no non-collinear
    magnetism, no self-consistent spin-orbit coupling, no species with spin-orbit coupling): the loops these tests
    take where the cell does not stay in the sectors of the Gamma point."""

    scf = problem.scf
    if getattr(problem, "periodic_cell", None) is None or not getattr(scf, "spin_polarized", False):
        return False
    if getattr(scf, "noncollinear", False) or getattr(scf, "self_consistent_spin_orbit", False):
        return False
    return not any(getattr(item, "spin_orbit", False) for item in getattr(problem, "pseudopotentials", {}).values())


def refusal(system, arguments: dict) -> str | None:
    """Why the state of this collinear spin k-point loop is not tested, ``None`` where it is (the module text)."""

    from ..Parallel import mpi

    scf = system.input.scf
    for flag, text in (
        (arguments.get("warm_start") is not None or arguments.get("initial_potentials") is not None,
         "a later structure of the run, or a run that continues another"),
        (arguments.get("exchange_term") is not None or scf.is_hybrid, "a hybrid functional"),
        (scf.is_meta_gga, "a meta-GGA"),
        (scf.fixed_occupations is not None, "the occupations of occup.in"),
        (getattr(scf, "van_der_waals", False), "Van_Der_Waals"),
        (getattr(system, "hubbard", None) is not None and _ldau_setting() != "auto", "LDA+U"),
        # (under PARSEC_SPIN_STABILITY_MPI=auto the pools test with the column shares of every rank; a loop whose
        # solver exports none, the sectors of its k-points or the rows of spinors, declines at its end; off: the NOTE of
        # before)
        (mpi.context() is not None and spin_stability_mpi_setting() == "off",
         "the MPI k-point pools (their Ritz states stay on the ranks)"),
        (system.input.eigensolver.method not in ("chebff", "chebdav"),
         f"Eigensolver: {system.input.eigensolver.method}"),
        (not float(scf.fermi_temperature_kelvin) > 0.0, "a Fermi temperature of zero"),
    ):
        if flag:
            return text
    return None


def _ldau_setting() -> str:
    from .sector_stability import spin_stability_ldau_setting

    return spin_stability_ldau_setting()


def kpoint_free_energy(total: float, occupations, state_weights, weighting, temperature: float) -> float:
    """``E - TS`` of the pooled occupations of both channels of a k-point loop (one electron per state at most), each
    level weighted by its k-point (``state_weights``, or the common weight of equal weights)."""

    from .sector_stability import KELVIN_RY

    energy = float(total)
    if not temperature > 0.0:
        return energy
    f = np.asarray(occupations, dtype=np.float64).reshape(-1)
    weights = (
        np.full(f.size, float(weighting.weight))
        if state_weights is None
        else np.asarray(state_weights, dtype=np.float64).reshape(-1)
    )
    clipped = np.clip(f, 1.0e-300, 1.0 - 1.0e-16)
    terms = clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped)
    terms = np.where((f <= 0.0) | (f >= 1.0), 0.0, terms)
    return energy + KELVIN_RY * float(temperature) * float(np.dot(weights, terms))


def result_free_energy(result, temperature: float) -> float:
    """:func:`kpoint_free_energy` of a result of the k-point loop (its pooled occupations by channel, k-point major,
    weighted by ``k_weights``)."""

    channels = [np.asarray(result.occupations_up, dtype=np.float64), np.asarray(result.occupations_down,
                                                                                 dtype=np.float64)]
    k_weights = np.asarray(result.k_weights, dtype=np.float64).reshape(-1)
    weights = np.concatenate([np.repeat(k_weights, values.size // k_weights.size) for values in channels])
    return kpoint_free_energy(result.energies.total, np.concatenate(channels), weights, None, temperature)


def _empty_like(states: dict) -> dict:
    """An empty mapping of the kind of ``states``: the rank states of the MPI k-point pools keep their plan."""

    empty = getattr(states, "empty", None)
    return empty() if callable(empty) else {}


def _export(solver) -> dict:
    """The Ritz states of ``solver``: those of the tasks of this rank where it is a solver of the MPI k-point pools
    (``export_rank_states``, with the plan of its pools), else every exported state."""

    by_rank = getattr(solver, "export_rank_states", None)
    return by_rank() if callable(by_rank) else solver.export_states()


def _host_copies(states: dict, solver) -> dict:
    """Host copies of exported Ritz states (those a host solver keeps are its own objects: copied)."""

    own = getattr(solver, "states", None)
    found = _empty_like(states)
    for task, state in states.items():
        vectors = getattr(state, "vectors", None)
        if vectors is None:
            found[task] = state
            continue
        if not isinstance(vectors, np.ndarray):
            vectors = vectors.get() if hasattr(vectors, "get") else np.asarray(vectors)
        elif isinstance(own, dict) and own.get(task) is state:
            vectors = np.array(vectors, copy=True)
        found[task] = replace(state, vectors=vectors)
    return found


def _imported(states: dict, solver) -> dict:
    """Shallow copies of ``states`` for an import (a device solver replaces the vectors of a state it takes, never
    writes into the host array); deep ones for a host solver, which filters in place."""

    from parsec_python.SCF.kpoint_solver import SerialKPointSolver

    found = _empty_like(states)
    if isinstance(solver, SerialKPointSolver):
        found.update({task: replace(state, vectors=np.array(state.vectors, copy=True)) for task, state in states.items()})
        return found
    found.update({task: replace(state) for task, state in states.items()})
    return found


def whole_states(solver, loop) -> dict:
    """The Ritz states of every task (k-point and channel) on the whole grid, on the host, for a solver with one task
    per k-point and channel: the exported states of a loop without sectors as they are; for a loop in sectors the kept
    orbitals of every k-point on the whole grid (``SectorKPointSolver.vectors``, orthonormal: the sectors are
    orthogonal) with their levels, completed by seeded random columns orthogonal to them to the working states of the
    task (their levels the highest kept one)."""

    if not callable(getattr(solver, "guarded_tasks", None)):
        return _host_copies(_export(solver), solver)
    from ..Eigensolvers.chebff_spinor import SpinorEigvalState

    rng = np.random.default_rng(SEED)
    found = {}
    for task, levels in enumerate(loop.by_task):
        vectors = np.asarray(solver.vectors(task), dtype=np.complex128)
        values = np.asarray(levels, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise NotImplementedError("the orbitals of the sectors of a k-point are not on this process")
        count = min(int(vectors.shape[1]), int(values.size))
        rows = int(vectors.shape[0])
        working = max(int(loop.working), count)
        block = np.empty((rows, working), dtype=np.complex128)
        block[:, :count] = vectors[:, :count]
        del vectors
        if working > count:
            extra = rng.standard_normal((rows, working - count)) + 1j * rng.standard_normal((rows, working - count))
            head = block[:, :count]
            for _ in range(2):
                extra -= head @ (head.conj().T @ extra)
            block[:, count:] = np.linalg.qr(extra)[0]
            del extra
        top = float(np.max(values[:count])) if count else 0.0
        found[task] = SpinorEigvalState(
            vectors=block,
            eigenvalues=np.concatenate([values[:count], np.full(working - count, top)]),
            working_states=working,
            operator_dimension=rows,
            first_filter=False,
            filter_lower_bound=None,
            filters_completed=1,
        )
    return found


class KPointSpinStep:
    """One SCF step of both channels of every k-point of a collinear spin k-point loop with ``solver`` (one task per
    k-point and channel; the module text): the interface of :class:`.sector_stability.FullGridSpinStep`."""

    def __init__(self, loop, solver, states: dict) -> None:
        self.loop = loop
        self.solver = solver
        self.system = loop.system
        self.points = int(loop.system.grid.size)
        self.kpoint_hubbard = loop.hubbard
        # (the projectors of the occupation matrices: their atoms, U and J)
        self.hubbard = None if loop.hubbard is None else loop.hubbard.template
        self.ionic_potential = np.asarray(loop.system.ionic_potential, dtype=np.float64)
        self.temperature = float(loop.system.input.scf.fermi_temperature_kelvin)
        self._whole = states
        self._centre = None
        self.last = None

    def hubbard_terms(self, combined):
        """The LDA+U terms of the occupation matrices in ``combined`` (``None`` without LDA+U)."""

        if self.hubbard is None:
            return None
        from parsec_python.Hamiltonian.hubbard import HUBBARD_ORBITALS, hubbard_terms

        matrices = np.asarray(combined, dtype=np.float64).reshape(-1)[2 * self.points:]
        matrices = matrices.reshape(2, -1, HUBBARD_ORBITALS, HUBBARD_ORBITALS)
        return hubbard_terms(self.hubbard, [matrices[0], matrices[1]])

    def hubbard_energy(self, terms, matrices) -> float:
        from .sector_stability import FullGridSpinStep

        return FullGridSpinStep.hubbard_energy(self, terms, matrices)

    def take_orbitals(self, orbitals, potentials, seed=None, terms=None) -> None:
        """The whole-grid states of the loop (:func:`whole_states`) into the solver (``orbitals`` and the rest are those
        of the full grid's step, not read)."""

        self.solver.import_states(_imported(self._whole, self.solver))
        self._whole = None

    def keep_centre(self) -> None:
        self._centre = _host_copies(_export(self.solver), self.solver)

    def restore(self) -> None:
        self.solver.import_states(_imported(self._centre, self.solver))

    def states_now(self) -> dict:
        return _host_copies(_export(self.solver), self.solver)

    def adopt(self, states):
        return states

    def __call__(self, combined, passes: int, energy: bool = False):
        """``(outputs, densities, free energy or None)`` of one step at the input ``combined`` (``V_up``, ``V_down`` and
        with LDA+U the occupation matrices of both channels); ``passes`` eigensolver steps of every task from the states
        the solver holds."""

        from parsec_python.Energy import total_energy_no_degeneracy_spin_polarized

        loop = self.loop
        points = self.points
        given = np.asarray(combined, dtype=np.float64).reshape(-1)
        up, down = given[:points], given[points:2 * points]
        potentials = {"up": up, "down": down}
        terms = self.hubbard_terms(given)
        if terms is not None:
            potentials["hubbard"] = terms.potentials
        by_task = None
        for _ in range(int(passes)):
            by_task = self.solver.solve(potentials, loop.filter_degree, loop.tolerance)
        (_, levels_up, levels_down, pooled, state_weights, pooled_occupations, fermi, occupations_up,
         occupations_down, by_task_occupations) = loop.occupy(by_task)
        parts = self.solver.accumulate(by_task_occupations)
        zeros = np.zeros(points)
        density_up = np.asarray(parts.get("up", zeros), dtype=np.float64)
        density_down = np.asarray(parts.get("down", zeros), dtype=np.float64)
        system = self.system
        symmetry = getattr(loop, "density_symmetry", None)
        if symmetry is not None:
            # Symmetrize_Charge_Density (the irreducible wedge of a mesh): both channel densities over the group, as
            # the loop averages them
            from parsec_python.Grid.point_group import symmetrize_density

            symmetrize = getattr(self.solver, "density_symmetrizer", symmetrize_density)
            density_up = np.asarray(symmetrize(density_up, symmetry, system.grid.volume_element)[0], dtype=np.float64)
            density_down = np.asarray(symmetrize(density_down, symmetry, system.grid.volume_element)[0],
                                      dtype=np.float64)
        hartree = system.solve_hartree(density_up + density_down, initial_potential=loop.hartree_potential)
        xc = system.evaluate_xc_spin_polarized(density_up, density_down)
        outputs = [self.ionic_potential + hartree.potential + xc.potential_up,
                   self.ionic_potential + hartree.potential + xc.potential_down]
        matrices = None
        if self.kpoint_hubbard is not None:
            empty = np.zeros((self.kpoint_hubbard.template.atom_count, 5, 5), dtype=complex)
            found = self.kpoint_hubbard.terms([parts.get("hubbard_up", empty), parts.get("hubbard_down", empty)])
            matrices = np.asarray(found.occupations, dtype=np.float64)
            outputs += [matrices[0].reshape(-1), matrices[1].reshape(-1)]
        free = None
        if energy:
            energy_occupations, band_energy_weight = loop.weighting.band_energy_terms(pooled_occupations, state_weights)
            extra = {}
            if matrices is not None:
                extra["hubbard_energy"] = self.hubbard_energy(terms, list(matrices))
            energies = total_energy_no_degeneracy_spin_polarized(
                pooled, energy_occupations, density_up, density_down, up, down, self.ionic_potential,
                hartree.potential, xc.potential_up, xc.potential_down, xc.total_energy, system.ion_ion_energy,
                system.grid.volume_element, alpha_z_energy=system.alpha_z_energy,
                band_energy_weight=band_energy_weight, **extra,
            )
            free = kpoint_free_energy(energies.total, pooled_occupations, state_weights, loop.weighting,
                                      self.temperature)
        self.last = ((levels_up, levels_down), (occupations_up, occupations_down), float(fermi))
        return np.concatenate(outputs), np.concatenate([density_up, density_down]), free


class KPointStability:
    """The tests of one structure's collinear spin k-point loop (the module text): made by :meth:`for_loop`, handed
    to the loop (``SCF.kpoints._spin_kpoint_loop``, ``stability_probe``), which puts the reports of tests 1 and 3 aside
    (:meth:`defers`, :attr:`deferred`) and hands what the test needs at its end (:meth:`collect`); :meth:`tested` then
    makes the test and the continuation, and :meth:`with_candidate` weighs a continued state against the guard's
    route."""

    def __init__(self, system, *, sector_test: bool, full_test: bool, callback=None) -> None:
        self.system = system
        self.sector_test = bool(sector_test)
        self.full_test = bool(full_test)
        self.callback = callback
        # (stage, report) of tests 1 and 3 of the guard, put aside; the report of the doublet note
        self.deferred: list = []
        self.doublet = None
        self.loop = None
        self.states = None
        self.candidate = None
        # set where the guard's route of off follows (the sectors are not tested again in the run)
        self.declined = False

    @classmethod
    def for_loop(cls, system, arguments: dict, callback=None) -> "KPointStability | None":
        """The tests this loop takes (``None``: none), from the switches; a run that does not take them says why
        (once)."""

        from .full_grid_stability import skipped_record, spin_full_grid_stability_setting
        from .sector_stability import spin_sector_stability_setting

        sector = spin_sector_stability_setting() == "auto"
        full = spin_full_grid_stability_setting() == "auto"
        if not (sector or full) or spin_stability_kpoints_setting() != "auto":
            return None
        declined = refusal(system, arguments)
        if declined is not None:
            if callback is not None and arguments.get("warm_start") is None and (
                arguments.get("initial_potentials") is None
            ) and arguments.get("exchange_term") is None:
                callback(replace(skipped_record(declined), reason=(
                    f"the spin stability tests ({'PARSEC_SPIN_SECTOR_STABILITY' if sector else ''}"
                    f"{', ' if sector and full else ''}{'PARSEC_SPIN_FULL_GRID_STABILITY' if full else ''}=auto) are "
                    f"not applied to this k-point loop: {declined}"
                )))
            return None
        return cls(system, sector_test=sector, full_test=full, callback=callback)

    def defers(self) -> bool:
        """Whether tests 1 and 3 of the guard of the sectors put their reports aside."""

        return self.sector_test and not self.declined

    def collect(self, loop) -> None:
        """What the converged loop hands at its end, inside its solver (``loop``: the namespace of
        ``SCF.kpoints._spin_kpoint_loop``): its whole-grid states (host) where its test is wanted."""

        if loop.sectors and not (self.sector_test and self._sector_reason(loop) is not None):
            return
        if not loop.sectors and not self.full_test:
            return
        loop.rows = None
        from .noncollinear_stability import solves_on_device

        loop.device = solves_on_device(loop.solver)
        try:
            if loop.sectors:
                # (the operations the sectors assume, as the rows of the grid: those of test 2 of the guard)
                rows = getattr(loop.solver, "stability_rows", None)
                loop.rows = rows() if callable(rows) else None
            self.states = whole_states(loop.solver, loop)
        except (NotImplementedError, MemoryError, AttributeError) as error:
            self.states = None
            loop.declined = f"{type(error).__name__}: {error}"
        self.loop = loop

    def _sector_reason(self, loop) -> str | None:
        from parsec_python.SCF.spin_polarized import opposite_spin_starts

        if self.deferred:
            test = "1" if self.deferred[0][0] == "the start Hamiltonian" else "3"
            return f"a partly filled level (test {test} of the guard, {self.deferred[0][1].reason})"
        if self.doublet is not None:
            return "a partly filled doublet within one sector"
        if opposite_spin_starts(self.system):
            return "start polarizations of opposite sign"
        return None

    def _full_reason(self, loop, guard_route: bool) -> str | None:
        from parsec_python.SCF.spin_polarized import opposite_spin_starts

        from .spin_sectors import partly_filled_doublets

        if opposite_spin_starts(self.system):
            return "start polarizations of opposite sign"
        if guard_route:
            return "a guard of the sectors of the k-points sent the loop to one task per k-point"
        channels = [SimpleNamespace(eigenvalues=np.asarray(levels, dtype=np.float64),
                                    occupations=np.asarray(filled, dtype=np.float64))
                    for levels, filled in zip(loop.by_task, loop.occupations_by_task)]
        if partly_filled_doublets(channels) is not None:
            return "a partly filled pair of degenerate levels of a k-point at the end"
        return None

    def release_deferred(self) -> None:
        """No report waits any longer, and none is put aside again: the guard's route runs as under off (its result
        is tested, if at all, as a loop with one task per k-point)."""

        self.declined = True
        self.deferred = []

    def _route_of_off(self, note: str):
        """A deferred report: the guard's route of off from here on (raised into the caller), with what the guard
        measured (the passes of test 1, the values of ``timings.detail``)."""

        from parsec_python.SCF.kpoints import KPointSectorsAbandoned

        stage, report, passes, measured = (tuple(self.deferred[0]) + (0, None))[:4]
        self.release_deferred()
        raise KPointSectorsAbandoned(stage, replace(report, lines=tuple(report.lines) + (note,)), int(passes or 0),
                                     measured=dict(measured or {}))

    def tested(self, result, rerun, *, guard_route: bool = False):
        """The result of the loop under the tests (the module text): ``result`` itself where no test applies or the
        state is kept, a converged continued state below it, or (a loop in sectors whose guard test was put aside) the
        guard's route raised as ``KPointSectorsAbandoned``.  ``rerun(start, callback, iteration_state_callback)``
        runs the loop with one task per k-point from the warm start ``start``."""

        from parsec_python.SCF.kpoint_solver import make_kpoint_solver, start_kpoint_setup_notes, stop_kpoint_setup_notes

        from .kpoint_pools import RankStatesMismatch
        from parsec_python.SCF.single_point import SCFWarmStart

        from . import full_grid_stability as fgs
        from . import sector_stability as stab

        loop, states = self.loop, self.states
        self.loop = self.states = None
        sectors = bool(loop is not None and loop.sectors)
        if loop is None or not bool(getattr(result, "converged", False)):
            if self.deferred:
                self._route_of_off("(no stability test: the loop in the sectors did not converge)")
            return result
        why = self._sector_reason(loop) if sectors else self._full_reason(loop, guard_route)
        if why is None:
            return result
        if sectors and not getattr(loop, "device", False):
            # (the orbitals of the sectors on the whole grid are subspaces of the device k-point solver: a host solver
            # of the test takes states of its own type)
            return self._decline(result, "the k-point solver of the loop solves on the host, whose test takes no "
                                 "whole-grid states from the sectors")
        if states is None:
            return self._decline(result, getattr(loop, "declined", None) or "the states of the loop are not on the host")
        system = self.system
        grid = system.grid
        temperature = float(system.input.scf.fermi_temperature_kelvin)
        free_kept = kpoint_free_energy(loop.energies.total, loop.pooled_occupations, loop.state_weights,
                                       loop.weighting, temperature)
        started = time.perf_counter()
        if sectors:
            rows = loop.rows
            if not rows:
                return self._decline(result, "the sectors of the k-points name no operation to test")
            space = stab.OrbitSymmetry(grid.size, rows)
        else:
            space = fgs.FullSpace(grid.size)
        hubbard_centre = hubbard_atoms = None
        if loop.hubbard is not None:
            if loop.hubbard_state is None:
                return self._decline(result, "the occupation matrices of the loop are not at hand")
            hubbard_centre = np.asarray(loop.hubbard_state.occupations, dtype=np.float64)
            hubbard_atoms = tuple(int(atom) for atom in loop.hubbard.template.atom_indices)
            if sectors:
                # (the matrices averaged over the group as the potentials are; FullSpace takes them as they are)
                try:
                    space = stab.CombinedSymmetry(space, stab.HubbardAverage(loop.hubbard.template, rows))
                except ValueError as error:
                    return self._decline(result, str(error))
        atoms = tuple(system.atoms)
        lattice = system.input.periodic_cell.lattice_vectors

        def labels():
            partition = stab.nearest_atoms(grid.coordinates, [atom.position for atom in atoms], lattice)
            return partition, len(atoms)

        from .kpoint_spinor_sectors import release_device_pools

        # (what the loop's solver left in the device pools goes before the solver of the test)
        release_device_pools()
        token = start_kpoint_setup_notes(lambda _text: None)  # (the line of the solver of the test is not the run's)
        try:
            # a loop in sectors: one task per k-point (its job without the sectors), in complex arithmetic at the Gamma
            # point too (the orbitals of the sectors on the whole grid are complex, which a real solve would drop); a
            # loop with one task per k-point: its own job, whose solver takes its exported states as they are (their
            # real form at Gamma, their gauge at the other time-reversal invariant points)
            probe_solver = make_kpoint_solver(
                replace(loop.job, geometry=None) if sectors else loop.job, problem_size=grid.size,
                backend=loop.backend, **({"real_gamma": False} if sectors else {}),
            )
        except (MemoryError, NotImplementedError) as error:
            return self._decline(result, f"{type(error).__name__}: {error}")
        finally:
            stop_kpoint_setup_notes(token)
        line = None
        soft = False
        pattern_states = None
        with probe_solver:
            step = KPointSpinStep(loop, probe_solver, states)
            del states
            try:
                outcome = stab.test_sector_state(
                    step, space, list(loop.inputs), list(loop.densities), None,
                    [np.concatenate([np.asarray(v, dtype=np.float64) for v in loop.by_task[:loop.n_kpoints]]),
                     np.concatenate([np.asarray(v, dtype=np.float64) for v in loop.by_task[loop.n_kpoints:]])],
                    float(loop.fermi_level), labels, hubbard=hubbard_centre, within=sectors,
                )
            except (NotImplementedError, MemoryError, AttributeError, TypeError) as error:
                # (a solver of the test that takes no such states, or a test that does not fit: the result of off)
                step = None
                gc.collect()
                return self._decline(result, f"{type(error).__name__}: {error}")
            report, line = outcome.report, outcome.line
            if (not sectors and not report.unstable and report.largest >= fgs.SOFT and report.vector is not None
                    and stab.hubbard_line_search(step.hubbard)
                    and report.centre_deviation <= stab.CENTRE_LEVEL_TOLERANCE):
                try:
                    found = fgs.soft_mode_candidates(step, report, labels, hubbard_atoms)
                except MemoryError:
                    found = None
                if found is not None:
                    soft = True
                    line, pattern_states = found
                    outcome.line = line
                    if line.pays:
                        start = np.asarray(line.start, dtype=np.float64).reshape(-1)
                        points = grid.size
                        outcome.start = (start[:points].copy(), start[points:2 * points].copy())
                        if hubbard_atoms is not None:
                            outcome.hubbard_start = start[2 * points:].reshape(2, -1, 5, 5).copy()
                        outcome.states = pattern_states
            step = None
        del probe_solver
        gc.collect()
        what = "the operations its sectors assume" if sectors else "every perturbation of the channel potentials"
        summary = [
            f"(tested for {why}; the states of the loop taken over in {outcome.setup:.2f} s, the test"
            + ("" if line is None else " and its line search") + f" {outcome.seconds - outcome.setup:.2f} s)",
            fgs._report_text(report).replace("perturbations of the channel potentials", "perturbations that break "
                                             "the operations of the sectors" if sectors else
                                             "perturbations of the channel potentials"),
        ]
        if line is not None:
            summary.append(fgs._pattern_text(line) if soft else line.text().replace("the state of the sectors",
                                                                                     "the state of the loop"))
        within = getattr(outcome, "within", None)
        if within is not None:
            summary.append(f"within the symmetry of the sectors: largest eigenvalue {within.largest:.4f} of the SCF "
                           f"response ({within.probes} probes)")
        if getattr(loop, "density_symmetry", None) is not None:
            summary.append("the loop symmetrizes its channel densities over the group (Symmetrize_Charge_Density): so "
                           "do the steps of the test and the continuation, whose response holds the perturbations that "
                           "keep the group")
        values = {
            "kpoint_spin_stability_largest": float(report.largest),
            "kpoint_spin_stability_probes": float(report.probes),
            "kpoint_spin_stability_seconds": float(outcome.seconds),
            "kpoint_spin_stability_centre_deviation": float(report.centre_deviation),
        }
        route_kept = "kpoint_stable" if sectors else "spin_full_grid_stable"
        route_moved = "kpoint_continued" if sectors else "spin_full_grid_continued"

        def finish(reason, route=route_kept):
            values["kpoint_spin_stability_total_seconds"] = float(time.perf_counter() - started)
            _add_detail(result, values)
            if self.deferred:
                self._say(f"{reason}; a guard of the sectors had fired, and its route follows as under off", route,
                          summary)
                self._route_of_off(f"(the stability test: {reason})")
            self._say(reason, route, summary)
            return result

        if report.centre_deviation > stab.CENTRE_LEVEL_TOLERANCE:
            return finish(f"the state of the loop is kept untested: the levels of one step at its input differ from its "
                          f"own by {report.centre_deviation:.2e} Ry")
        if not report.unstable and not outcome.continues:
            text = f"the state of the loop is stable against {what}"
            if report.largest >= 1.0:
                text += (f" (an eigenvalue of {report.largest:.4f}, from 1 to the bound of the accuracy of the test: a "
                         "lower state may exist)")
            if soft:
                text += f"; no flip pattern of its soft modes lies {line.tolerance:g} Ry below it"
            return finish(text)
        if not outcome.continues:
            if line is None:
                return finish(f"the state of the loop is kept although it is unstable (largest eigenvalue "
                              f"{report.largest:.4f}): with LDA+U under PARSEC_SPIN_STABILITY_LDAU=off, or with a J of "
                              "LDA+U (the energy of the term is not the integral of its potential matrices), the test "
                              "makes no line search", route=route_moved)
            return finish(f"the state of the loop is kept: its free energy goes down by less than {line.tolerance:g} Ry "
                          "along the direction of the instability and at its flip patterns", route=route_moved)
        # the loop with one task per k-point from the lowest point, with the states of the step there
        settings = system.input.scf
        watch = stab.ContinuationWatch(free_kept, criterion=settings.convergence_criterion)
        user_callback = loop.callback
        user_fields = loop.iteration_state_callback
        last = {}

        class _Stopped(Exception):
            pass

        def watched(record):
            if user_callback is not None:
                user_callback(record)
            energies = getattr(record, "energies", None)
            if energies is not None:
                last["record"] = record

        def watched_fields(fields):
            if user_fields is not None:
                user_fields(fields)
            record = last.pop("record", None)
            if record is None:
                return
            weights = np.asarray(fields.k_weights, dtype=np.float64).reshape(-1)
            pooled = np.asarray(fields.occupations, dtype=np.float64).reshape(-1)
            each = np.repeat(np.tile(weights, 2), pooled.size // (2 * weights.size))
            free = kpoint_free_energy(record.energies.total, pooled, each, None, temperature)
            residual = record.plain_residual if settings.use_plain_residual else record.weighted_residual
            if watch(record.iteration, free, residual):
                raise _Stopped()

        self._say(("a stable state of the loop with a soft mode, one of whose flip patterns lies below it" if soft else
                   f"a state of the loop that is unstable against {what} (an eigenvalue of the SCF response above 1: "
                   "the free energy goes down along it)"), route_moved,
                  summary + ["the loop with one task per k-point continues from the lowest of those points; a "
                             "converged state of it below the state of the loop is kept"])
        start = SCFWarmStart(
            input_potential=outcome.start,
            hartree_potential=np.asarray(loop.hartree_potential, dtype=np.float64),
            # (a copy of the mapping: the rank states of the MPI k-point pools keep their plan)
            eigensolver_state=(
                None if outcome.states is None
                else outcome.states.copy() if isinstance(outcome.states, dict) else dict(outcome.states)
            ),
            hubbard_occupations=outcome.hubbard_start,
        )
        outcome.states = outcome.start = outcome.hubbard_start = None
        continued = None
        stopped = False
        try:
            continued = rerun(start, watched, watched_fields)
        except _Stopped:
            stopped = True
        except MemoryError as error:
            return finish(f"the state of the loop is kept: the continuation ran out of memory ({type(error).__name__})",
                          route=route_moved)
        except RankStatesMismatch as error:
            # (the pools of the continuation's solver laid out otherwise than those of the step, under --mpi: every
            # rank alike, before its first solve; any other error of the continuation is raised, as before)
            return finish(f"the state of the loop is kept: the continuation could not take the states of the step "
                          f"({error})", route=route_moved)
        del start
        free_continued = None
        if continued is not None:
            free_continued = result_free_energy(continued, temperature)
            values["kpoint_spin_continuation_iterations"] = float(continued.iterations)
        else:
            values["kpoint_spin_continuation_iterations"] = float(watch.stopped_at or 0)
        if continued is not None and continued.converged and free_continued < free_kept - stab.CONTINUATION_MARGIN:
            before, _ = _moments(system, result)
            after, kept = _moments(system, continued)
            lines = [f"free energy {free_continued:.10f} Ry against {free_kept:.10f} Ry of the state of the loop",
                     f"moments of the atoms by label (bohr magnetons): the loop {before}; the continuation {after}"]
            if not kept:
                lines.append("the continued state does not keep the labelled order of the start polarizations")
            values["kpoint_spin_continuation_gain"] = float(free_kept - free_continued)
            values["kpoint_spin_stability_total_seconds"] = float(time.perf_counter() - started)
            _add_detail(continued, values)
            if self.deferred:
                # the result of the guard's route decides (with_candidate)
                self.candidate = dict(result=continued, free=float(free_continued), lines=tuple(lines), why=why)
                self._say(f"the loop with one task per k-point converged {free_kept - free_continued:.3e} Ry below the "
                          "state of the sectors; a guard of the sectors had fired, and its route follows as under off: "
                          "the lower converged state of the two is kept", route_moved, summary + lines)
                self._route_of_off("(the stability test: the guard's route follows the continued loop)")
            self._say(f"the converged state of the continuation is kept, {free_kept - free_continued:.3e} Ry below the "
                      "state of the loop", route_moved, summary + lines)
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
        return finish(reason, route=route_moved)

    def with_candidate(self, result):
        """The result of the guard's route (``result``, that of ``off``) against a converged continued state that waits
        for it: the lower converged one by ``CONTINUATION_MARGIN``; the candidate also where the route did not
        converge."""

        from .sector_stability import CONTINUATION_MARGIN

        candidate, self.candidate = self.candidate, None
        if candidate is None:
            return result
        temperature = float(self.system.input.scf.fermi_temperature_kelvin)
        free_off = result_free_energy(result, temperature)
        converged = bool(getattr(result, "converged", False))
        if converged and not candidate["free"] < free_off - CONTINUATION_MARGIN:
            self._say("the converged result of the guard's route is kept: the continued state is not lower",
                      "kpoint_continued", [f"free energy {free_off:.10f} Ry against {candidate['free']:.10f} Ry of the "
                                           "continued loop"])
            return result
        gain = free_off - candidate["free"]
        self._say("the converged state of the loop that continued from the sectors is kept, "
                  + (f"{gain:.3e} Ry below the converged result of the guard's route" if converged
                     else "where the guard's route did not converge"), "kpoint_continued", list(candidate["lines"]))
        return candidate["result"]

    def _decline(self, result, reason: str):
        if self.deferred:
            self._route_of_off(f"(no stability test: {reason})")
        self._say(f"the state of the loop was not tested: {reason}", "kpoint_stable", [])
        return result

    def _say(self, reason, route, lines) -> None:
        if self.callback is None:
            return
        from parsec_python.models import SpinSectorFallbackRecord

        self.callback(SpinSectorFallbackRecord(
            stage="the stability test after the SCF loop",
            largest_fractional_occupation=0.0,
            tolerance=0.0,
            multiplets=tuple(lines),
            reason=reason,
            measure="",
            route=route,
        ))


def _moments(system, result) -> tuple[str, bool]:
    from .sector_stability import labelled_moments

    atoms = tuple(system.atoms)
    species = system.input.pseudopotentials
    starts = [float(getattr(species.get(atom.symbol), "initial_spin_polarization", 0.0) or 0.0) for atom in atoms]
    return labelled_moments(
        system.grid.coordinates, [atom.position for atom in atoms], [atom.symbol for atom in atoms], starts,
        [result.density_up, result.density_down], system.grid.volume_element,
        system.input.periodic_cell.lattice_vectors,
    )


def _add_detail(result, values: dict) -> None:
    detail = getattr(getattr(result, "timings", None), "detail", None)
    if isinstance(detail, dict):
        detail.update(values)


__all__ = [
    "DEFAULT",
    "KPointSpinStep",
    "KPointStability",
    "MPI_DEFAULT",
    "MPI_SWITCH",
    "SWITCH",
    "collinear_kpoint_route",
    "kpoint_free_energy",
    "refusal",
    "result_free_energy",
    "spin_stability_kpoints_setting",
    "spin_stability_mpi_setting",
    "whole_states",
]
