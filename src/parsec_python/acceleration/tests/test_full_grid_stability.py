"""The stability test of the state of a collinear spin run on the full grid (``PARSEC_SPIN_FULL_GRID_STABILITY``)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.SCF import full_grid_stability as fgs


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}):
            os.environ.pop(fgs.SWITCH, None)
            self.assertEqual(fgs.spin_full_grid_stability_setting(), "off")
        with mock.patch.dict(os.environ, {fgs.SWITCH: "Auto"}):
            self.assertEqual(fgs.spin_full_grid_stability_setting(), "auto")
        with mock.patch.dict(os.environ, {fgs.SWITCH: "on"}):
            with self.assertRaises(ValueError):
                fgs.spin_full_grid_stability_setting()

    def test_off_returns_the_result_itself(self) -> None:
        result = object()
        with mock.patch.dict(os.environ, {fgs.SWITCH: "off"}):
            self.assertIs(fgs.tested_full_grid_result(None, None, result), result)


class FullSpaceTests(unittest.TestCase):
    def test_every_perturbation_counts(self) -> None:
        space = fgs.FullSpace(4)
        values = np.arange(8.0)
        np.testing.assert_array_equal(space.symmetric(values), values)
        np.testing.assert_array_equal(space.breaking(values), values)
        self.assertIsNot(space.breaking(values), values)

    def test_the_response_of_a_known_jacobian(self) -> None:
        from parsec_python.acceleration.SCF.sector_stability import response_stability

        rng = np.random.default_rng(3)
        size = 40
        basis, _ = np.linalg.qr(rng.standard_normal((size, size)))
        spectrum = np.linspace(-3.0, 0.6, size)
        spectrum[7] = 1.7
        jacobian = basis @ np.diag(spectrum) @ basis.T
        centre = rng.standard_normal(size)

        def output(probe):
            return centre + jacobian @ (probe - centre)

        from parsec_python.acceleration.SCF.sector_stability import CLEAR

        report = response_stability(output, centre, fgs.FullSpace(size // 2), rng.standard_normal(size),
                                    reference=centre)
        # (the steps stop at the first Ritz value from CLEAR, a lower bound of the largest eigenvalue)
        self.assertTrue(report.unstable)
        self.assertGreaterEqual(report.largest, CLEAR)
        self.assertLessEqual(report.largest, 1.7 + 1.0e-9)
        spectrum[7] = 0.5
        jacobian = basis @ np.diag(spectrum) @ basis.T
        report = response_stability(output, centre, fgs.FullSpace(size // 2), rng.standard_normal(size),
                                    reference=centre)
        self.assertFalse(report.unstable)
        self.assertAlmostEqual(report.largest, 0.6, delta=2.0e-2)


def _system(starts, *, method="chebdav", selected="cupy", hubbard=None, adapter=None):
    species = {f"X{index}": SimpleNamespace(initial_spin_polarization=value) for index, value in enumerate(starts)}
    atoms = tuple(SimpleNamespace(symbol=f"X{index}", position=(float(index), 0.0, 0.0)) for index in range(len(starts)))
    scf = SimpleNamespace(spin_polarized=True, is_hybrid=False, is_meta_gga=False, fixed_occupations=None,
                          van_der_waals=False)
    reference = SimpleNamespace(
        input=SimpleNamespace(scf=scf, pseudopotentials=species, eigensolver=SimpleNamespace(method=method)),
        atoms=atoms, hubbard=hubbard,
    )
    return SimpleNamespace(
        reference=reference, input=reference.input, atoms=atoms, backend_info=SimpleNamespace(selected=selected),
        eigenproblem_solver=SimpleNamespace(for_spin_channel=lambda spin: None), scalar_field_adapter=adapter,
        exchange_device=None, meta_gga_device=None, hubbard_device=None, spin_flip=None,
    )


class DecisionTests(unittest.TestCase):
    def test_which_runs_are_tested(self) -> None:
        channel = SimpleNamespace(eigenvalues=np.array([-1.0, -0.5]), occupations=np.array([1.0, 0.0]))
        result = SimpleNamespace(spin=(channel, channel))
        self.assertEqual(fgs.trigger(_system([0.5, -0.5]), result), "start polarizations of opposite sign")
        self.assertIsNone(fgs.trigger(_system([0.3, 0.3]), result))
        self.assertIn("guard", fgs.trigger(_system([0.3, 0.3]), result, guard_route=True))
        pair = SimpleNamespace(eigenvalues=np.array([-1.0, -0.5, -0.5]), occupations=np.array([1.0, 0.5, 0.5]))
        self.assertIn("degenerate", fgs.trigger(_system([0.3, 0.3]), SimpleNamespace(spin=(pair, channel))))

    def test_refusals(self) -> None:
        self.assertIsNone(fgs.refusal(_system([0.3]), None))
        self.assertIn("later structure", fgs.refusal(_system([0.3]), object()))
        # LDA+U: taken where the device Hamiltonians hold the term (PARSEC_SPIN_STABILITY_LDAU=auto, the default);
        # off declines it as before
        self.assertEqual(fgs.refusal(_system([0.3], hubbard=object()), None), "LDA+U without the term on the devices")
        with_device = _system([0.3], hubbard=object())
        with_device.hubbard_device = object()
        self.assertIsNone(fgs.refusal(with_device, None))
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_STABILITY_LDAU": "off"}):
            self.assertEqual(fgs.refusal(with_device, None), "LDA+U")
        self.assertIn("sectors", fgs.refusal(_system([0.3], adapter=object()), None))
        self.assertIn("CuPy", fgs.refusal(_system([0.3], selected="numpy"), None))
        self.assertIn("Eigensolver", fgs.refusal(_system([0.3], method="lanczos"), None))
        # the ranks of an MPI run keep the result of off
        world = SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_size=lambda: 2))
        with mock.patch.dict("sys.modules", {"mpi4py.MPI": world}):
            self.assertIn("MPI", fgs.refusal(_system([0.3]), None))
            # every rank of --mpi solving the whole run alike tests it as one process (PARSEC_SPIN_STABILITY_MPI=auto),
            # not the ranks of the full-SCF runner, whose sector eigensolver names its MPI context; off declines
            with mock.patch.dict(os.environ, {"PARSEC_MPI": "1"}):
                os.environ.pop("PARSEC_SPIN_STABILITY_MPI", None)
                self.assertIsNone(fgs.refusal(_system([0.3]), None))
                runner = _system([0.3])
                runner.backend = SimpleNamespace(symmetry_eigensolver=SimpleNamespace(mpi_context=object()))
                self.assertIn("MPI", fgs.refusal(runner, None))
                with mock.patch.dict(os.environ, {"PARSEC_SPIN_STABILITY_MPI": "off"}):
                    self.assertIn("MPI", fgs.refusal(_system([0.3]), None))


class _Holder:
    """(an object of this package that keeps a Poisson predictor, as the Hartree solvers do)"""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class SnapshotTests(unittest.TestCase):
    def test_what_the_probes_change_is_put_back(self) -> None:
        state_up, state_down = object(), object()
        solvers = [_Holder(solver=_Holder(_state=state_up, settings="loop", _growth_solves=0)),
                   _Holder(solver=_Holder(_state=state_down, settings="loop", _growth_solves=0)),
                   _Holder(solver=None)]
        resident = _Holder(history=[("b1", "x1"), ("b2", "x2")])
        native = _Holder(_previous_rhs="r", _previous_solution="s", chronological_prediction_calls=3)

        def host_solve(density):
            # (a solve written as a closure over its solver)
            return native, density

        backend = _Holder(info="before")
        system = SimpleNamespace(
            eigenproblem_solver=SimpleNamespace(for_spin_channel=lambda spin: solvers[spin]),
            hartree_solver=_Holder(inner=_Holder(chain=resident, fallback=host_solve)),
            backend_info="before",
            backend=backend,
        )
        result = SimpleNamespace(eigensolver_state=(state_up, state_down))
        snapshot = fgs._StateSnapshot(system, result)
        # (what probes and a continuation do: states, settings and counters of their own, solves that extend the
        # predictor, a solver made for a channel that had none)
        for channel in solvers[:2]:
            channel.solver._state = object()
            channel.solver.settings = "probe"
            channel.solver._growth_solves = 5
        resident.history.append(("b3", "x3"))
        resident.history = resident.history[-2:]
        native._previous_rhs, native.chronological_prediction_calls = "probe", 9
        # (a continuation that left the spin-flip route, SCF.spin_polarized.leave_spin_flip)
        system.spin_flip_left = "the continuation"
        system.backend_info = backend.info = "left"
        attached = []
        snapshot.put_back(system, result, lambda held, states: attached.append(states))
        self.assertIs(solvers[0].solver._state, state_up)
        self.assertIs(solvers[1].solver._state, state_down)
        self.assertEqual((solvers[0].solver.settings, solvers[0].solver._growth_solves), ("loop", 0))
        self.assertEqual(resident.history, [("b1", "x1"), ("b2", "x2")])
        self.assertEqual((native._previous_rhs, native.chronological_prediction_calls), ("r", 3))
        self.assertEqual(attached, [(state_up, state_down)])
        self.assertFalse(hasattr(system, "spin_flip_left"))
        self.assertEqual((system.backend_info, backend.info), ("before", "before"))

    def test_a_declined_run_says_why(self) -> None:
        channel = SimpleNamespace(eigenvalues=np.array([-1.0]), occupations=np.array([1.0]))
        result = SimpleNamespace(spin=(channel, channel), converged=True)
        notes = []
        with mock.patch.dict(os.environ, {fgs.SWITCH: "auto"}):
            self.assertIs(fgs.tested_full_grid_result(_system([0.5, -0.5], hubbard=object()), None, result,
                                                      callback=notes.append), result)
            # (a later structure of the run says nothing)
            fgs.tested_full_grid_result(_system([0.5, -0.5]), None, result, callback=notes.append, warm_start=object())
        self.assertEqual([note.route for note in notes], ["spin_stability_skipped"])
        self.assertIn("LDA+U", notes[0].reason)


def _cupy_ready() -> bool:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available

        return bool(cupy_available())
    except Exception:  # pragma: no cover
        return False


#: fcc Fe4 in its cubic cell at the Gamma point (a 6.82 bohr, h 0.22, PBE, 1000 K), one start polarization 0.3, SCF to
#: the default criterion 2e-4 Ry: the guard of the sectors sends the run to the full grid, whose converged state is
#: unstable (3.44) and 62 mRy of E - TS above the state the continuation reaches (A100, 2026-11-28, the default backend
#: on one visible device).  (bcc Fe2 with Anderson 0.1 at 1e-6 Ry, 147 iterations to its parallel state in runs of the
#: command line, stays unconverged in the process of a test: a loop that long follows the rounding.)
_IRON_INPUT = """Spin_Polarization: .true.
Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
  6.82000000 6.82000000 6.82000000
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.22
Expansion_Order: 12
States_Num: 24
Fermi_Temp: 1000.0
Max_Iter: 200
Diag_Tolerance: 1.0e-6
Mixing_Method: Anderson
Mixing_Param: 0.2
Correlation_Type: pbe
Convergence_Criterion: 2.0e-4
Atom_Types_Num: 1
Atom_Type: Fe
Local_Component: s
Initial_Spin_Polarization: 0.3
begin Atom_Coord
  0.0000000000 0.0000000000 0.0000000000
  0.0000000000 3.4100000000 3.4100000000
  3.4100000000 0.0000000000 3.4100000000
  3.4100000000 3.4100000000 0.0000000000
end Atom_Coord
"""


def _hydroxyl_input(extra: str = "", criterion: str = "1.0e-9") -> str:
    # (the H atom 2e-3 bohr from the bond length 1.83 bohr: there the continuation converges at 1e-9 Ry; at the bond
    # length its residual stalls near 3e-8, A100 2026-11-28)
    return (
        "Boundary_Sphere_Radius: 10.0\nGrid_Spacing: 0.3\nStates_Num: 12\nEigensolver: chebff\nCorrelation_Type: pbe\n"
        f"Spin_Polarization: .true.\nCalculate_Force: .true.\nConvergence_Criterion: {criterion}\nMax_Iter: 400\n"
        + extra
        + "Atom_Types_Num: 2\nAtom_Type: H\nLocal_Component: s\nInitial_Spin_Polarization: 0.3\nbegin Atom_Coord\n"
        "  0.0 0.0 -0.917\nend Atom_Coord\nAtom_Type: O\nLocal_Component: d\nInitial_Spin_Polarization: 0.3\n"
        "begin Atom_Coord\n  0.0 0.0 0.915\nend Atom_Coord\n"
    )


def _last_total_energy(log: str) -> float:
    import re

    return float(re.findall(r"Total Energy =\s+(-?[0-9.]+)", log)[-1])


def _run(directory: Path, text: str, files, environment, arguments=()):
    """The accelerated command line on ``text`` in a fresh process (the path of these loops depends on the state of the
    process, as runs of the command line take it)."""

    import subprocess
    import sys

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "parsec.in").write_text(text)
    for target, source in files:
        shutil.copyfile(source, directory / target)
    variables = dict(os.environ)
    variables.update(environment)
    variables["PYTHONPATH"] = str(Path(__file__).resolve().parents[3]) + os.pathsep + variables.get("PYTHONPATH", "")
    # (one visible device and the default backend, as these states were measured)
    variables["CUDA_VISIBLE_DEVICES"] = (variables.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    variables["OMP_NUM_THREADS"] = variables["OPENBLAS_NUM_THREADS"] = "8"
    completed = subprocess.run(
        [sys.executable, "-m", "parsec_python", "parsec.in", "--quiet", *arguments],
        cwd=directory, env=variables, capture_output=True, text=True,
    )
    log = (directory / "parsec.out").read_text(encoding="utf-8") if (directory / "parsec.out").is_file() else ""
    return completed.returncode, completed.stderr[-3000:], log


@unittest.skipUnless(_cupy_ready(), "needs a CUDA device")
class RouteTests(unittest.TestCase):
    def test_the_unstable_state_of_fcc_iron_is_left_for_a_lower_one(self) -> None:
        from parsec_python.tests.spin_reference import pseudopotential_file

        iron = pseudopotential_file("tests/data/spin_pbe_Fe_POTRE.DAT")
        runs = {}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            for label, environment in (("off", {fgs.SWITCH: "off"}), ("auto", {fgs.SWITCH: "auto"})):
                status, errors, log = _run(Path(name) / label, _IRON_INPUT, [("Fe_POTRE.DAT", iron)], environment)
                self.assertEqual(status, 0, f"{label}: {errors}\n{log[-3000:]}")
                with np.load(Path(name) / label / "parsec_python_results.npz", allow_pickle=True) as data:
                    runs[label] = (float(data["energy_total_ry"]), log)
        self.assertNotIn("spin stability test on the full grid", runs["off"][1])
        self.assertIn("spin stability test on the full grid", runs["auto"][1])
        self.assertIn("the converged state of the continuation is kept", runs["auto"][1])
        self.assertIn("moments of the atoms by label", runs["auto"][1])
        self.assertLess(runs["auto"][0], runs["off"][0] - 0.05)
        # parsec.out ends with the block of the kept state
        self.assertAlmostEqual(_last_total_energy(runs["auto"][1]), runs["auto"][0], delta=1e-7)

    def test_the_forces_of_a_continued_state_are_those_of_a_restart_from_it(self) -> None:
        """The OH radical (PBE; a partly filled pi doublet sends the sectors to the full grid at the start
        Hamiltonian): under auto the continued state is kept with the forces of its own orbitals, those of a restart
        of the full grid from its parsec.dat."""

        from parsec_python.tests.spin_reference import pseudopotential_file

        files = [("H_POTRE.DAT", pseudopotential_file("tests/data/spin_pbe_H_POTRE.DAT")),
                 ("O_POTRE.DAT", pseudopotential_file("tests/data/spin_pbe_O_POTRE.DAT"))]
        runs = {}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            # (the restart to 1e-7 Ry: from the converged state it needs a few iterations; at 1e-9 Ry its loop can drift
            # along the slow tail of this radical)
            for label, environment, extra, criterion in (
                ("auto", {fgs.SWITCH: "auto"}, "", "1.0e-9"),
                ("restart", {fgs.SWITCH: "off"}, "Restart_Run: .true.\nSpin_Symmetry_Sectors: off\n", "1.0e-7"),
            ):
                directory = Path(name) / label
                if label == "restart":
                    directory.mkdir(parents=True)
                    shutil.copyfile(Path(name) / "auto" / "parsec.dat", directory / "parsec.dat")
                status, errors, log = _run(directory, _hydroxyl_input(extra, criterion), files, environment)
                self.assertEqual(status, 0, f"{label}: {errors}\n{log[-3000:]}")
                with np.load(directory / "parsec_python_results.npz", allow_pickle=True) as data:
                    runs[label] = (float(data["energy_total_ry"]), np.asarray(data["forces_total"], float), log)
        self.assertIn("spin stability test on the full grid", runs["auto"][2])
        self.assertAlmostEqual(runs["auto"][0], runs["restart"][0], delta=1e-7)
        np.testing.assert_allclose(runs["auto"][1], runs["restart"][1], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
