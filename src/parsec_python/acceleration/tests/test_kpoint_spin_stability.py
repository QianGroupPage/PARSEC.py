"""The stability tests of the collinear spin k-point loop (``PARSEC_SPIN_STABILITY_KPOINTS``)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.SCF import kpoint_spin_stability as kss

_H_POTRE = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "H_POTRE.DAT"


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}):
            os.environ.pop(kss.SWITCH, None)
            self.assertEqual(kss.spin_stability_kpoints_setting(), "auto")
        with mock.patch.dict(os.environ, {kss.SWITCH: "OFF"}):
            self.assertEqual(kss.spin_stability_kpoints_setting(), "off")
        with mock.patch.dict(os.environ, {kss.SWITCH: "on"}):
            with self.assertRaises(ValueError):
                kss.spin_stability_kpoints_setting()

    def test_no_test_under_the_defaults(self) -> None:
        with mock.patch.dict(os.environ, {}):
            for name in ("PARSEC_SPIN_SECTOR_STABILITY", "PARSEC_SPIN_FULL_GRID_STABILITY"):
                os.environ.pop(name, None)
            self.assertIsNone(kss.KPointStability.for_loop(_system(), {}))
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FULL_GRID_STABILITY": "auto", kss.SWITCH: "off"}):
            self.assertIsNone(kss.KPointStability.for_loop(_system(), {}))
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FULL_GRID_STABILITY": "auto"}):
            probe = kss.KPointStability.for_loop(_system(), {})
            self.assertIsNotNone(probe)
            self.assertTrue(probe.full_test)
            # (the test of the sectors is not asked for: tests 1 and 3 of the guard keep their route)
            self.assertFalse(probe.defers())


def _system(**changes):
    scf = SimpleNamespace(is_hybrid=False, is_meta_gga=False, fixed_occupations=None, van_der_waals=False,
                          fermi_temperature_kelvin=500.0)
    scf.__dict__.update(changes.pop("scf", {}))
    return SimpleNamespace(input=SimpleNamespace(scf=scf, eigensolver=SimpleNamespace(method="chebff")),
                           density_symmetry=changes.pop("density_symmetry", None), hubbard=changes.pop("hubbard", None))


class RefusalTests(unittest.TestCase):
    def test_which_loops_are_tested(self) -> None:
        self.assertIsNone(kss.refusal(_system(), {}))
        self.assertIn("later structure", kss.refusal(_system(), {"initial_potentials": (1, 2)}))
        self.assertIn("later structure", kss.refusal(_system(), {"warm_start": object()}))
        self.assertIn("hybrid", kss.refusal(_system(), {"exchange_term": object()}))
        self.assertIn("meta-GGA", kss.refusal(_system(scf={"is_meta_gga": True}), {}))
        self.assertIn("occup.in", kss.refusal(_system(scf={"fixed_occupations": (1.0,)}), {}))
        # (Symmetrize_Charge_Density: tested with steps that symmetrize alike)
        self.assertIsNone(kss.refusal(_system(density_symmetry=object()), {}))
        self.assertIsNone(kss.refusal(_system(hubbard=object()), {}))
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_STABILITY_LDAU": "off"}):
            self.assertEqual(kss.refusal(_system(hubbard=object()), {}), "LDA+U")
        with mock.patch.dict(os.environ, {"PARSEC_MPI": "1"}):
            from parsec_python.acceleration.Parallel import mpi

            with mock.patch.object(mpi, "context", lambda: object()):
                # (the pools of --mpi test with the column shares of every rank, PARSEC_SPIN_STABILITY_MPI=auto;
                # off declines as before)
                os.environ.pop(kss.MPI_SWITCH, None)
                self.assertIsNone(kss.refusal(_system(), {}))
                os.environ[kss.MPI_SWITCH] = "off"
                self.assertIn("MPI", kss.refusal(_system(), {}))
                os.environ[kss.MPI_SWITCH] = "on"
                with self.assertRaises(ValueError):
                    kss.refusal(_system(), {})

    def test_a_declined_loop_says_why(self) -> None:
        notes = []
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FULL_GRID_STABILITY": "auto"}):
            self.assertIsNone(kss.KPointStability.for_loop(_system(scf={"is_meta_gga": True}), {}, notes.append))
            # (a later structure says nothing: the first did)
            self.assertIsNone(kss.KPointStability.for_loop(_system(scf={"is_meta_gga": True}),
                                                           {"initial_potentials": (1, 2)}, notes.append))
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].route, "spin_stability_skipped")
        self.assertIn("a meta-GGA", notes[0].reason)


class FreeEnergyTests(unittest.TestCase):
    def test_the_entropy_weighted_by_the_k_points(self) -> None:
        from parsec_python.acceleration.SCF.sector_stability import KELVIN_RY

        occupations = np.array([1.0, 0.5, 0.25, 0.0])
        weights = np.array([0.25, 0.25, 0.75, 0.75])
        s = 0.5 * np.log(0.5) * 2 * 0.25 + (0.25 * np.log(0.25) + 0.75 * np.log(0.75)) * 0.75
        found = kss.kpoint_free_energy(-1.0, occupations, weights, None, 300.0)
        self.assertAlmostEqual(found, -1.0 + KELVIN_RY * 300.0 * s, places=14)
        uniform = SimpleNamespace(weight=0.5)
        self.assertAlmostEqual(kss.kpoint_free_energy(-1.0, occupations, None, uniform, 300.0),
                               kss.kpoint_free_energy(-1.0, occupations, np.full(4, 0.5), None, 300.0), places=14)
        self.assertEqual(kss.kpoint_free_energy(-1.0, occupations, None, uniform, 0.0), -1.0)


class WholeStatesTests(unittest.TestCase):
    def test_the_orbitals_of_the_sectors_completed_to_the_working_states(self) -> None:
        rng = np.random.default_rng(4)
        rows, kept, working = 40, 3, 6
        blocks = [np.linalg.qr(rng.standard_normal((rows, kept)) + 1j * rng.standard_normal((rows, kept)))[0]
                  for _ in range(2)]

        class Sectors:
            def guarded_tasks(self):
                return [0, 1]

            def vectors(self, task):
                return blocks[task]

        loop = SimpleNamespace(sectors=True, working=working,
                               by_task=[np.array([-1.0, -0.5, -0.2]), np.array([-0.9, -0.4, -0.1])])
        found = kss.whole_states(Sectors(), loop)
        self.assertEqual(sorted(found), [0, 1])
        for task, state in found.items():
            self.assertEqual(state.vectors.shape, (rows, working))
            self.assertEqual(state.working_states, working)
            np.testing.assert_allclose(state.vectors[:, :kept], blocks[task])
            np.testing.assert_allclose(state.vectors.conj().T @ state.vectors, np.eye(working), atol=1e-12)
            np.testing.assert_array_equal(state.eigenvalues[:kept], loop.by_task[task])
            self.assertTrue(np.all(state.eigenvalues[kept:] == loop.by_task[task][-1]))

    def test_the_states_of_a_loop_without_sectors_are_copies(self) -> None:
        from parsec_python.SCF.kpoint_solver import SerialKPointSolver

        state = SimpleNamespace(vectors=np.ones((4, 2)))
        solver = SerialKPointSolver.__new__(SerialKPointSolver)
        solver.states = {0: state}
        import dataclasses

        @dataclasses.dataclass
        class State:
            vectors: np.ndarray

        solver.states = {0: State(np.ones((4, 2)))}
        found = kss.whole_states(solver, SimpleNamespace(sectors=False))
        self.assertIsNot(found[0].vectors, solver.states[0].vectors)
        np.testing.assert_array_equal(found[0].vectors, solver.states[0].vectors)
        # an import gives the host solver copies of its own (it filters in place)
        given = kss._imported(found, solver)
        self.assertIsNot(given[0].vectors, found[0].vectors)


class GuardRouteTests(unittest.TestCase):
    """Where a guard test of the sectors was put aside, the guard's route follows (raised as under off), and a
    converged continued state waits for its result: the lower converged one of the two is kept."""

    def _probe(self):
        from parsec_python.acceleration.SCF.spin_sectors import FractionalOccupations

        probe = kss.KPointStability(_system(), sector_test=True, full_test=False)
        report = FractionalOccupations(largest=0.5, tolerance=0.05, lines=("k-point 1",), reason="a partly filled "
                                       "multiplet", measure="w_k min(n, d - n)")
        probe.deferred.append(("the start Hamiltonian", report))
        return probe

    def test_an_unconverged_loop_takes_the_route_of_off(self) -> None:
        from parsec_python.SCF.kpoints import KPointSectorsAbandoned

        probe = self._probe()
        self.assertTrue(probe.defers())
        with self.assertRaises(KPointSectorsAbandoned) as raised:
            probe.tested(SimpleNamespace(converged=False), None)
        self.assertEqual(raised.exception.stage, "the start Hamiltonian")
        self.assertIn("did not converge", raised.exception.report.lines[-1])
        # (from here on the run goes as under off: no report is put aside again, none waits)
        self.assertFalse(probe.defers())
        self.assertEqual(probe.deferred, [])

    def test_the_lower_converged_state_is_kept(self) -> None:
        def result(total, converged=True):
            return SimpleNamespace(converged=converged, energies=SimpleNamespace(total=total),
                                   occupations_up=np.array([1.0, 0.0]), occupations_down=np.array([1.0, 0.0]),
                                   k_weights=np.ones(1))

        probe = self._probe()
        continued = result(-2.0)
        probe.candidate = dict(result=continued, free=-2.0, lines=("moments",), why="test 1")
        self.assertIs(probe.with_candidate(result(-1.0)), continued)
        route = result(-3.0)
        probe.candidate = dict(result=continued, free=-2.0, lines=("moments",), why="test 1")
        self.assertIs(probe.with_candidate(route), route)
        # an unconverged route: the converged candidate
        probe.candidate = dict(result=continued, free=-2.0, lines=("moments",), why="test 1")
        self.assertIs(probe.with_candidate(result(-3.0, converged=False)), continued)
        self.assertIs(probe.with_candidate(route), route)


class SectorExitTests(unittest.TestCase):
    def test_a_loop_that_leaves_the_sectors_by_itself_takes_the_route_of_off(self) -> None:
        """Test 1 put aside, then the loop in the sectors raises by itself at its end (test 2, or test 3 of a loop
        that did not converge): the guard's route runs as under off and its result comes back (it raised before)."""

        from parsec_python.SCF import kpoints
        from parsec_python.acceleration.SCF.spin_sectors import FractionalOccupations

        report = FractionalOccupations(largest=0.5, tolerance=0.05, lines=("k-point 1",), reason="a partly filled "
                                       "multiplet", measure="w_k min(n, d - n)")
        density = FractionalOccupations(largest=0.2, tolerance=0.01, lines=("channel 1",), reason="a channel density "
                                        "that breaks the symmetry", measure="int |rho(g r) - rho(r)|")
        route = SimpleNamespace(converged=True, timings=SimpleNamespace(detail={}))
        calls = []

        def loop(system, k_points, weights, allow_sectors=True, stability_probe=None, **arguments):
            calls.append(allow_sectors)
            if allow_sectors:
                stability_probe.deferred.append(("the start Hamiltonian", report, 2, {"kpoint_guard_start_passes": 2.0}))
                raise kpoints.KPointSectorsAbandoned("the SCF loop", density)
            return route

        notes = []
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_SECTOR_STABILITY": "auto"}),                 mock.patch.object(kpoints, "_spin_kpoint_loop", loop):
            found = kpoints.run_scf_kpoints_spin_polarized(_system(), np.zeros((1, 3)), np.ones(1),
                                                           callback=notes.append)
        self.assertIs(found, route)
        self.assertEqual(calls, [True, False])
        self.assertEqual(notes[-1].route, "kpoint")
        self.assertEqual(route.timings.detail["kpoint_sector_abandoned"], 1.0)

    def test_the_route_of_off_carries_what_the_guard_measured(self) -> None:
        from parsec_python.SCF.kpoints import KPointSectorsAbandoned

        probe = GuardRouteTests()._probe()
        stage, report = probe.deferred[0]
        probe.deferred[0] = (stage, report, 3, {"kpoint_guard_start_share": 0.5, "kpoint_guard_start_passes": 3.0})
        with self.assertRaises(KPointSectorsAbandoned) as raised:
            probe.tested(SimpleNamespace(converged=False), None)
        self.assertEqual(raised.exception.passes, 3)
        self.assertEqual(raised.exception.measured["kpoint_guard_start_share"], 0.5)

    def test_a_host_solver_declines_the_test_of_the_sectors(self) -> None:
        from parsec_python.SCF.kpoints import KPointSectorsAbandoned

        notes = []
        probe = kss.KPointStability(_system(), sector_test=True, full_test=False, callback=notes.append)
        probe.doublet = object()
        probe.loop = SimpleNamespace(sectors=True, device=False)
        probe.states = {}
        result = SimpleNamespace(converged=True)
        self.assertIs(probe.tested(result, None), result)
        self.assertIn("solves on the host", notes[-1].reason)
        probe = GuardRouteTests()._probe()
        probe.loop = SimpleNamespace(sectors=True, device=False)
        probe.states = {}
        with self.assertRaises(KPointSectorsAbandoned):
            probe.tested(result, None)

    def test_the_route_of_the_collinear_loop(self) -> None:
        def problem(**scf):
            values = dict(spin_polarized=True, noncollinear=False, self_consistent_spin_orbit=False)
            values.update(scf)
            return SimpleNamespace(periodic_cell=object(), scf=SimpleNamespace(**values),
                                   pseudopotentials={"Fe": SimpleNamespace(spin_orbit=False)})

        self.assertTrue(kss.collinear_kpoint_route(problem()))
        self.assertFalse(kss.collinear_kpoint_route(problem(noncollinear=True)))
        self.assertFalse(kss.collinear_kpoint_route(problem(self_consistent_spin_orbit=True)))
        self.assertFalse(kss.collinear_kpoint_route(problem(spin_polarized=False)))
        cluster = problem()
        cluster.periodic_cell = None
        self.assertFalse(kss.collinear_kpoint_route(cluster))
        soc = problem()
        soc.pseudopotentials = {"Au": SimpleNamespace(spin_orbit=True)}
        self.assertFalse(kss.collinear_kpoint_route(soc))


class LineSearchRuleTests(unittest.TestCase):
    def test_no_line_search_with_a_j_of_lda_u(self) -> None:
        from parsec_python.acceleration.SCF.sector_stability import hubbard_line_search

        self.assertTrue(hubbard_line_search(None))
        self.assertTrue(hubbard_line_search(SimpleNamespace(hubbard_j=np.zeros(2))))
        self.assertFalse(hubbard_line_search(SimpleNamespace(hubbard_j=np.array([0.0, 0.066]))))
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_STABILITY_LDAU": "off"}):
            self.assertFalse(hubbard_line_search(SimpleNamespace(hubbard_j=np.zeros(2))))


class StorageRuleTests(unittest.TestCase):
    def test_the_states_wait_on_the_device_only_beside_what_the_pool_needs(self) -> None:
        import sys

        from parsec_python.acceleration.SCF import noncollinear_stability as nc

        gib = 2 ** 30

        def fake(free, total, limit=0, used=0):
            pool = SimpleNamespace(free_bytes=lambda: 0, get_limit=lambda: limit, used_bytes=lambda: used)
            runtime = SimpleNamespace(memGetInfo=lambda: (free, total))
            return SimpleNamespace(cuda=SimpleNamespace(runtime=runtime), get_default_memory_pool=lambda: pool)

        with mock.patch.dict(os.environ, {nc.STORAGE_SWITCH: "auto"}):
            with mock.patch.dict(sys.modules, {"cupy": fake(70 * gib, 80 * gib)}):
                self.assertTrue(nc.states_on_device(4 * gib, 10 * gib))
                # (the pool's subspaces and the states together beyond 75 % of the device: the host)
                self.assertFalse(nc.states_on_device(4 * gib, 57 * gib))
                self.assertFalse(nc.states_on_device(30 * gib, 0))
            # CUPY_GPU_MEMORY_LIMIT of 14 GiB: the share counts from it
            with mock.patch.dict(sys.modules, {"cupy": fake(70 * gib, 80 * gib, limit=14 * gib, used=1 * gib)}):
                self.assertFalse(nc.states_on_device(4.3 * gib, 9.8 * gib))
                self.assertTrue(nc.states_on_device(1 * gib, 5 * gib))
        with mock.patch.dict(os.environ, {nc.STORAGE_SWITCH: "host"}):
            with mock.patch.dict(sys.modules, {"cupy": fake(70 * gib, 80 * gib)}):
                self.assertFalse(nc.states_on_device(1, 0))


def _chain(polarization: float = 1.0e-4, fortran_routines: bool = False):
    """Two H atoms 5 bohr apart in a 10 bohr cube (a chain of stretched H2) with opposite start polarizations of
    1e-4: the loop converges to the non-magnetic state, which is unstable against the antiferromagnetic one."""

    from parsec_python import (
        Atom, EigensolverSettings, HartreeSettings, PeriodicCell, PeriodicGridSettings, SCFSettings,
        SinglePointInput, SpeciesPotential,
    )

    box = 10.0
    return SinglePointInput(
        atoms=[Atom("H_a", [2.5, 5.0, 5.0]), Atom("H_b", [7.5, 5.0, 5.0])],
        pseudopotentials={
            "H_a": SpeciesPotential(_H_POTRE, 0, element_symbol="H", initial_spin_polarization=polarization),
            "H_b": SpeciesPotential(_H_POTRE, 0, element_symbol="H", initial_spin_polarization=-polarization),
        },
        grid=PeriodicGridSettings(spacing=0.6, expansion_order=6, fortran_routines=fortran_routines),
        periodic_cell=PeriodicCell(lattice_vectors=box * np.eye(3)),
        scf=SCFSettings(max_iterations=150, number_of_states=6, convergence_criterion=1.0e-7, spin_polarized=True,
                        fermi_temperature_kelvin=500.0),
        hartree=HartreeSettings(multipole_order=4),
        eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-8),
    )


class RouteTests(unittest.TestCase):
    """The loop with one task per k-point (the host k-point solver of this process) at the Gamma point."""

    def _run(self, environment, fortran_routines: bool = False):
        from parsec_python.SCF.kpoints import run_scf_kpoints_spin_polarized
        from parsec_python.SCF.pbc import prepare_periodic_single_point

        notes = []

        def callback(record):
            if type(record).__name__ == "SpinSectorFallbackRecord":
                notes.append(record)

        with mock.patch.dict(os.environ, environment):
            for name in ("PARSEC_SPIN_SECTOR_STABILITY", "PARSEC_SPIN_FULL_GRID_STABILITY", kss.SWITCH):
                if name not in environment:
                    os.environ.pop(name, None)
            system = prepare_periodic_single_point(_chain(fortran_routines=fortran_routines))
            result = run_scf_kpoints_spin_polarized(system, np.zeros((1, 3)), np.ones(1), callback=callback)
        return system, result, notes

    def test_the_unstable_non_magnetic_chain_is_left_for_the_antiferromagnetic_one(self) -> None:
        _, off, off_notes = self._run({})
        system, auto, notes = self._run({"PARSEC_SPIN_FULL_GRID_STABILITY": "auto"})
        _, kept, kept_notes = self._run({"PARSEC_SPIN_FULL_GRID_STABILITY": "auto", kss.SWITCH: "off"})
        self.assertTrue(off.converged and auto.converged)
        self.assertEqual(off_notes, [])
        # off and the switch's off value: the loop as before, bit for bit
        self.assertEqual(kept.energies.total, off.energies.total)
        np.testing.assert_array_equal(kept.density_up, off.density_up)
        self.assertEqual(kept_notes, [])
        free_off = kss.result_free_energy(off, 500.0)
        free_auto = kss.result_free_energy(auto, 500.0)
        self.assertLess(free_auto, free_off - 1.0e-2)
        self.assertEqual(notes[-1].route, "spin_full_grid_continued")
        self.assertIn("the converged state of the continuation is kept", notes[-1].reason)
        moments, kept_order = kss._moments(system, auto)
        self.assertTrue(kept_order, moments)
        self.assertGreater(auto.timings.detail["kpoint_spin_stability_largest"], 1.02)
        # the moments of the two atoms: opposite, as labelled
        up_minus_down = auto.density_up - auto.density_down
        self.assertAlmostEqual(float(np.sum(up_minus_down)) * system.grid.volume_element, 0.0, delta=1e-6)

    def test_a_loop_that_symmetrizes_its_densities(self) -> None:
        """Symmetrize_Charge_Density (on the Fortran-derived routines, which average over the identity of an input
        without a group): the steps symmetrize the channel densities as the loop does, and the test continues to the
        antiferromagnetic state."""

        from dataclasses import replace

        import parsec_python.acceleration.tests.test_kpoint_spin_stability as this

        original = this._chain

        def symmetrized(**keywords):
            problem = original(**keywords)
            return replace(problem, scf=replace(problem.scf, symmetrize_density=True))

        with mock.patch.object(this, "_chain", symmetrized):
            _, off, _ = self._run({}, fortran_routines=True)
            system, auto, notes = self._run({"PARSEC_SPIN_FULL_GRID_STABILITY": "auto"}, fortran_routines=True)
        self.assertIsNotNone(system.density_symmetry)
        self.assertLess(kss.result_free_energy(auto, 500.0), kss.result_free_energy(off, 500.0) - 1.0e-2)
        self.assertTrue(any("Symmetrize_Charge_Density" in line for line in notes[-1].multiplets))

    def test_the_same_on_the_fortran_derived_routines(self) -> None:
        _, off, _ = self._run({}, fortran_routines=True)
        system, auto, notes = self._run({"PARSEC_SPIN_FULL_GRID_STABILITY": "auto"}, fortran_routines=True)
        self.assertTrue(off.converged and auto.converged)
        self.assertLess(kss.result_free_energy(auto, 500.0), kss.result_free_energy(off, 500.0) - 1.0e-2)
        self.assertEqual(notes[-1].route, "spin_full_grid_continued")
        self.assertTrue(kss._moments(system, auto)[1])


class PoolTests(unittest.TestCase):
    """The test on the MPI k-point pools (ranks as threads, ``pool_check stability``) against one process: the chain
    above, every rank with the column shares of its tasks (``PARSEC_SPIN_STABILITY_MPI``)."""

    def _report(self, ranks: int, pools: int, switch: str) -> dict:
        from parsec_python.acceleration.tests.test_kpoint_pools import _check

        return _check("stability", str(ranks), str(pools), switch)

    def test_the_pools_test_and_continue_as_one_process(self) -> None:
        for ranks, pools in ((2, 1), (4, 2)):
            with self.subTest(ranks=ranks, pools=pools):
                report = self._report(ranks, pools, "auto")
                serial = report["serial"]["test"]
                self.assertEqual(serial["notes"][-1][0], "spin_full_grid_continued")
                self.assertLess(serial["free"], report["serial"]["plain"]["free"] - 1.0e-2)
                for found in report["pooled"]:
                    test = found["test"]
                    self.assertTrue(test["converged"])
                    self.assertAlmostEqual(test["energy"], serial["energy"], delta=1.0e-10)
                    self.assertEqual(test["iterations"], serial["iterations"])
                    self.assertEqual(test["probes"], serial["probes"])
                    self.assertEqual(test["continuation"], serial["continuation"])
                    self.assertAlmostEqual(test["largest"], serial["largest"], delta=1.0e-8)
                    self.assertEqual([note[0] for note in test["notes"]], [note[0] for note in serial["notes"]])
                    self.assertAlmostEqual(found["plain"]["energy"], report["serial"]["plain"]["energy"], delta=1.0e-10)
                # the replicated drivers agree bit for bit
                for found in report["pooled"][1:]:
                    self.assertEqual(found, report["pooled"][0])

    def test_rank_states_go_back_only_to_pools_of_the_same_plan(self) -> None:
        from parsec_python.acceleration.SCF.kpoint_pools import (
            MPIPoolKPointSolver, PoolPlan, RankStates, RankStatesMismatch,
        )

        import dataclasses

        @dataclasses.dataclass
        class State:
            vectors: object

        zero, two = State("zero"), State("two")
        plan = PoolPlan(pools=2, sizes=(1, 1), tasks=4, bytes_per_rank=10, balance=1.0)
        solver = MPIPoolKPointSolver.__new__(MPIPoolKPointSolver)
        solver.plan, solver.route, solver.tasks, solver.states, solver._kept = None, None, [], {}, 3
        states = RankStates({0: zero, 2: two}, plan=plan, route="rows")
        self.assertTrue(RankStates((), plan=plan, route="rows"))
        copied = kss._imported(states, solver)
        self.assertIsInstance(copied, RankStates)
        self.assertIs(copied.plan, plan)
        # before the pools are formed: kept until the first solve forms them
        solver.import_states(states)
        self.assertIs(solver._pending_states, states)
        solver.plan, solver.route, solver.tasks = plan, "rows", [0, 2]
        solver._install_rank_states(states)
        self.assertEqual(solver.states, {0: zero, 2: two})
        self.assertIsNone(solver._kept)
        self.assertEqual(dict(solver.export_rank_states()), solver.states)
        other = PoolPlan(pools=1, sizes=(2,), tasks=4, bytes_per_rank=20, balance=1.0)
        with self.assertRaises(RankStatesMismatch):
            solver.import_states(RankStates({0: "zero", 2: "two"}, plan=other, route="rows"))
        with self.assertRaises(RankStatesMismatch):
            solver.import_states(RankStates({0: "zero"}, plan=plan, route="rows"))
        with self.assertRaises(NotImplementedError):
            solver.import_states({0: "zero", 2: "two"})

    def test_off_declines_on_the_pools(self) -> None:
        report = self._report(2, 2, "off")
        for found in report["pooled"]:
            self.assertEqual(found["test"]["notes"][0][0], "spin_stability_skipped")
            # (the NOTE of before, word for word)
            self.assertTrue(found["test"]["notes"][0][1].endswith(
                "not applied to this k-point loop: the MPI k-point pools (their Ritz states stay on the ranks)"))
            # the loop of off, bit for bit
            self.assertEqual(found["test"]["energy"], found["plain"]["energy"])
            self.assertEqual(found["test"]["iterations"], found["plain"]["iterations"])


if __name__ == "__main__":
    unittest.main()
