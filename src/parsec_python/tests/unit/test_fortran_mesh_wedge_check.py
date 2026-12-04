"""The check of the wedge of every operation of an oblique Fortran-route mesh (``PARSEC_FORTRAN_MESH_WEDGE=check``,
:mod:`parsec_python.SCF.wedge_check`) and the electronic class of a state
(:mod:`parsec_python.Occupations.electronic_class`).

* ``auto`` (default): the exact wedge alone (the operations that keep the grid's finite-difference operators).
* ``check`` (opt-in): the input holds the exact wedge and, where the wedge of every operation has fewer k-points, that
  wedge (``kpoint_cheap_wedge``), which a single point starts on and keeps where the exact wedge's step from its state
  moves the free energy by no more than the convergence criterion; a magnetic metal takes the exact wedge.
* ``group`` (opt-in): the wedge of every operation at the shortest representatives with the shared ties, no check.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from parsec_python.Grid.kpoints import kpoint_sampling, partly_filled_states
from parsec_python.Occupations.electronic_class import electronic_class, result_class
from parsec_python.SCF import wedge_check
from parsec_python.SCF.wedge_check import CheapWedge, cheap_input, free_energy, run_checked_wedge
from parsec_python.tests.unit.test_soc_kpoint_wedge import _Directory, _text

_CHECK = {"PARSEC_FORTRAN_MESH_WEDGE": "check"}
_GROUP = {"PARSEC_FORTRAN_MESH_WEDGE": "group"}


def _coarse(extra: str = "") -> str:
    """Primitive fcc Au at 0.6 bohr (a grid too coarse for the default routines) with PARSEC 1.5's unshifted 4x4x4
    mesh: the Fortran-derived routines by default, 14 points on the exact wedge, 8 on that of every operation."""

    return _text(cell="fcc", spacing=0.6, extra=extra, so_psp=".false.").replace("Expansion_Order: 6", "Expansion_Order: 12")


class CheapWedgeInputTests(_Directory):
    def test_check_holds_the_exact_wedge_and_the_wedge_of_every_operation(self) -> None:
        translation = self.parse(_coarse(), _CHECK)
        problem = translation.problem
        self.assertEqual(int(problem.space_group.order), 12)
        cheap = problem.kpoint_cheap_wedge
        self.assertIsInstance(cheap, CheapWedge)
        self.assertEqual(int(cheap.space_group.order), 48)
        exact_points = kpoint_sampling(problem)
        cheap_problem = cheap_input(problem)
        cheap_points = kpoint_sampling(cheap_problem)
        self.assertEqual(len(cheap_points[1]), cheap.kpoints)
        self.assertLess(len(cheap_points[1]), len(exact_points[1]))
        self.assertIsNone(cheap_problem.kpoint_cheap_wedge)
        self.assertEqual(int(cheap_problem.space_group.order), 48)
        self.assertAlmostEqual(float(np.sum(cheap_points[1])), 1.0, places=14)
        # the wedge of every operation is that of PARSEC_FORTRAN_MESH_WEDGE=group
        group = self.parse(_coarse(), _GROUP).problem
        self.assertIsNone(getattr(group, "kpoint_cheap_wedge", None))
        np.testing.assert_array_equal(kpoint_sampling(group)[0], cheap_points[0])
        np.testing.assert_array_equal(kpoint_sampling(group)[1], cheap_points[1])
        self.assertEqual(bool(group.scf.symmetrize_density), bool(cheap_problem.scf.symmetrize_density))
        notes = [line for line in translation.warnings if "PARSEC_FORTRAN_MESH_WEDGE=check" in line]
        self.assertEqual(len(notes), 1, translation.warnings)

    def test_auto_is_check_without_the_wedge_of_every_operation(self) -> None:
        auto = self.parse(_coarse()).problem
        check = self.parse(_coarse(), _CHECK).problem
        self.assertIsNone(auto.kpoint_cheap_wedge)
        self.assertEqual(int(check.space_group.order), int(auto.space_group.order))
        np.testing.assert_array_equal(kpoint_sampling(check)[0], kpoint_sampling(auto)[0])
        np.testing.assert_array_equal(kpoint_sampling(check)[1], kpoint_sampling(auto)[1])

    def test_no_cheaper_wedge_where_it_holds_as_many_points(self) -> None:
        # a shifted 4x4x4 mesh of a primitive fcc cell keeps 12 operations anyway (10 points either way)
        shifted = _text(cell="fcc", shift="begin Monkhorst_Pack_Shift\n0.5 0.5 0.5\nend Monkhorst_Pack_Shift",
                        so_psp=".false.", extra="")
        self.assertIsNone(self.parse(shifted, _CHECK).problem.kpoint_cheap_wedge)
        # the routines the input asks for keep PARSEC 1.5's wedge
        self.assertIsNone(self.parse(_coarse("Use_Fortran_Routines: .true."), _CHECK).problem.kpoint_cheap_wedge)


class SettingTests(unittest.TestCase):
    def test_the_values(self) -> None:
        import os

        from parsec_python.Grid.kpoints import fortran_mesh_wedge_setting

        for value in ("auto", "check", "group", "all", "off"):
            with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_MESH_WEDGE": value.upper()}):
                self.assertEqual(fortran_mesh_wedge_setting(), value)
        with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_MESH_WEDGE": "exact"}), self.assertRaises(ValueError):
            fortran_mesh_wedge_setting()


class ElectronicClassTests(unittest.TestCase):
    def test_a_gapped_state(self) -> None:
        occupations = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        levels = np.array([-0.5, -0.2, 0.1, 0.3, -0.4, -0.25, 0.05, 0.2])
        found = electronic_class([occupations], [levels], np.array([0.25, 0.75]), kelvin=300.0, electrons_per_state=2.0)
        self.assertTrue(found.gapped)
        self.assertEqual(found.partly_filled, 0)
        self.assertAlmostEqual(found.gap, 0.05 - (-0.2), places=14)
        self.assertEqual(found.fractional_electrons, 0.0)
        self.assertIn("gapped", found.describe())

    def test_a_metallic_state_and_its_numbers(self) -> None:
        up = np.array([1.0, 0.7, 0.0, 1.0, 1.0, 0.2])
        down = np.array([1.0, 0.0, 0.0, 1.0, 1e-7, 0.0])
        weights = np.array([0.5, 0.5])
        found = electronic_class([up, down], None, weights)
        self.assertFalse(found.gapped)
        self.assertEqual(found.channels[0].partly_filled, 2)
        self.assertEqual(found.channels[1].partly_filled, 0)
        self.assertAlmostEqual(found.fractional_electrons, 0.5 * 0.3 + 0.5 * 0.2 + 0.5 * 1e-7, places=14)
        self.assertAlmostEqual(found.largest_fraction, 0.3, places=14)
        # the numbers of the deferred hybrid wedge's test, from the same helper
        self.assertEqual(partly_filled_states([up, down]), (found.partly_filled, found.largest_fraction))
        with self.assertRaises(ValueError):
            electronic_class([up], tolerance=0.6)

    def test_the_class_of_a_result(self) -> None:
        result = SimpleNamespace(occupations=np.array([1.0, 0.5, 0.0, 1.0, 0.5, 0.0]),
                                 eigenvalues=np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]), k_weights=np.array([0.5, 0.5]))
        found = result_class(result)
        self.assertEqual(found.partly_filled, 2)
        self.assertAlmostEqual(found.fractional_electrons, 2.0 * 0.5, places=14)


def _fake_result(total, occupations, weights, *, converged=True, iterations=5):
    return SimpleNamespace(
        energies=SimpleNamespace(total=float(total)), occupations=np.asarray(occupations, dtype=np.float64),
        eigenvalues=np.linspace(-1.0, 1.0, len(occupations)), k_weights=np.asarray(weights, dtype=np.float64),
        converged=converged, iterations=iterations, timings=SimpleNamespace(detail={}),
    )


class CheckTests(unittest.TestCase):
    """The decision of :func:`run_checked_wedge` on a loop that stands in for the k-point loop."""

    def run_check(self, *, step_total, residual, criterion=2.0e-4, cheap_converged=True, spin=False,
                  metallic=False):
        settings = SimpleNamespace(fermi_temperature_kelvin=0.0, convergence_criterion=criterion,
                                   use_plain_residual=False)
        system = SimpleNamespace(input=SimpleNamespace(scf=settings, space_group=SimpleNamespace(order=12)))
        cheap = SimpleNamespace(input=SimpleNamespace(scf=settings, space_group=SimpleNamespace(order=48)))
        cheap_points = (np.zeros((2, 3)), np.array([0.5, 0.5]))
        calls = []

        def channels(weights):
            # one channel per spin: two states a k-point, the second half filled in a metal
            values = np.array(([1.0, 0.5] if metallic else [1.0, 0.0]) * len(weights))
            levels = np.array([-0.5, 0.0] * len(weights))
            return values, levels

        def fields_of(weights, iteration, potential=None):
            values, levels = channels(weights)
            if spin:
                channel = SimpleNamespace(occupations=values, eigenvalues=levels, next_effective_potential=potential)
                return SimpleNamespace(iteration=iteration, k_weights=weights, spin=(channel, channel),
                                       occupations=np.concatenate([values, values]), eigenvalues=None,
                                       next_effective_potential=potential)
            return SimpleNamespace(iteration=iteration, k_weights=weights, spin=None, occupations=values,
                                   eigenvalues=levels, next_effective_potential=potential)

        def result_of(total, weights, *, converged=True, iterations=5):
            values, levels = channels(weights)
            if spin:
                return SimpleNamespace(
                    energies=SimpleNamespace(total=float(total)), occupations_up=values, occupations_down=values,
                    eigenvalues_up=levels, eigenvalues_down=levels, k_weights=np.asarray(weights), converged=converged,
                    iterations=iterations, timings=SimpleNamespace(detail={}),
                )
            return SimpleNamespace(
                energies=SimpleNamespace(total=float(total)), occupations=values, eigenvalues=levels,
                k_weights=np.asarray(weights), converged=converged, iterations=iterations,
                timings=SimpleNamespace(detail={}),
            )

        def loop(target, points, weights, *, callback=None, iteration_state_callback=None, **keywords):
            calls.append((target, len(weights), sorted(keywords)))
            if target is cheap:
                iteration_state_callback(fields_of(weights, 1, np.ones(4)))
                return result_of(-10.0, weights, converged=cheap_converged)
            record = SimpleNamespace(iteration=1, energies=SimpleNamespace(total=step_total), plain_residual=residual,
                                     weighted_residual=residual, eigen_residual_max=0.0)
            if callback is not None:
                callback(record)
            if iteration_state_callback is not None:
                iteration_state_callback(fields_of(weights, 1))
            return result_of(step_total, weights, iterations=3)

        lines = []
        with mock.patch.object(wedge_check, "cheap_system", return_value=cheap),                 mock.patch("parsec_python.Grid.kpoints.kpoint_sampling", return_value=cheap_points):
            result, used = run_checked_wedge(loop, system, np.zeros((3, 3)), np.ones(3) / 3, spin=spin,
                                             write=lines.append)
        return result, used, system, cheap, calls, lines

    def test_a_state_within_the_criterion_is_kept(self) -> None:
        # the residual of the step is reported, not tested: it does not follow the change of the energy
        for residual in (1.0e-4, 3.0e-3):
            with self.subTest(residual=residual):
                result, used, _system, cheap, calls, lines = self.run_check(step_total=-10.0 + 5.0e-5,
                                                                            residual=residual)
                self.assertIs(used, cheap)
                self.assertEqual(result.energies.total, -10.0)
                self.assertEqual([call[1] for call in calls], [2, 3])
                self.assertIn("initial_potential", calls[1][2])
                self.assertIn("is kept", lines[-1])
                self.assertEqual(result.timings.detail["kpoint_wedge_check_kept"], 1.0)
        # an unpolarized metal and a gapped spin state are checked alike
        for spin, metallic in ((False, True), (True, False)):
            with self.subTest(spin=spin, metallic=metallic):
                _result, used, _system, cheap, calls, _lines = self.run_check(
                    step_total=-10.0 + 5.0e-5, residual=1.0e-4, spin=spin, metallic=metallic
                )
                self.assertIs(used, cheap)
                if spin:
                    self.assertIn("initial_potentials", calls[1][2])

    def test_the_exact_wedge_continues_otherwise(self) -> None:
        for step_total, converged in ((-10.0 + 5.0e-4, True), (-10.0 - 3.0e-4, True), (-10.0, False)):
            with self.subTest(change=step_total + 10.0, converged=converged):
                result, used, system, _cheap, _calls, lines = self.run_check(
                    step_total=step_total, residual=1.0e-5, cheap_converged=converged
                )
                self.assertIs(used, system)
                self.assertEqual(result.energies.total, step_total)
                self.assertIn("continued", lines[-1])
                self.assertEqual(result.timings.detail["kpoint_wedge_check_kept"], 0.0)

    def test_the_step_runs_without_dynamic_diag_tol_and_reports_only_a_continuation(self) -> None:
        from dataclasses import dataclass, field

        @dataclass(frozen=True)
        class Eigensolver:
            dynamic_tolerance: bool = True

        @dataclass(frozen=True)
        class Input:
            scf: object
            space_group: object
            eigensolver: Eigensolver = field(default_factory=Eigensolver)

        @dataclass(frozen=True)
        class System:
            input: Input

        settings = SimpleNamespace(fermi_temperature_kelvin=0.0, convergence_criterion=2.0e-4,
                                   use_plain_residual=False)
        system = System(Input(settings, SimpleNamespace(order=12)))
        cheap = SimpleNamespace(input=SimpleNamespace(scf=settings, space_group=SimpleNamespace(order=48)))
        for change, kept in ((5.0e-5, True), (5.0e-4, False)):
            with self.subTest(kept=kept):
                seen, reported, stored = [], [], []

                def loop(target, points, weights, *, callback=None, iteration_state_callback=None, **keywords):
                    values = np.array([1.0, 0.0] * len(weights))
                    fields = SimpleNamespace(iteration=1, k_weights=weights, spin=None, occupations=values,
                                             eigenvalues=np.array([-0.5, 0.0] * len(weights)),
                                             next_effective_potential=np.ones(4))
                    if target is cheap:
                        iteration_state_callback(fields)
                        return SimpleNamespace(energies=SimpleNamespace(total=-10.0), occupations=values,
                                               eigenvalues=fields.eigenvalues, k_weights=np.asarray(weights),
                                               converged=True, iterations=5, timings=SimpleNamespace(detail={}))
                    seen.append(target)
                    for iteration in (1, 2):
                        record = SimpleNamespace(iteration=iteration, energies=SimpleNamespace(total=-10.0 + change),
                                                 plain_residual=1e-5, weighted_residual=1e-5, eigen_residual_max=0.0)
                        callback(record)
                        iteration_state_callback(replace(fields, iteration=iteration))
                    return SimpleNamespace(energies=SimpleNamespace(total=-10.0 + change), occupations=values,
                                           eigenvalues=fields.eigenvalues, k_weights=np.asarray(weights),
                                           converged=True, iterations=2, timings=SimpleNamespace(detail={}))

                from types import SimpleNamespace as _Namespace

                def replace(namespace, **changes):
                    return _Namespace(**{**vars(namespace), **changes})

                with mock.patch.object(wedge_check, "cheap_system", return_value=cheap),                         mock.patch("parsec_python.Grid.kpoints.kpoint_sampling",
                                   return_value=(np.zeros((2, 3)), np.array([0.5, 0.5]))):
                    _result, used = run_checked_wedge(
                        loop, system, np.zeros((3, 3)), np.ones(3) / 3, spin=False,
                        callback=lambda record: reported.append(record.iteration),
                        iteration_state_callback=lambda fields: stored.append((len(fields.k_weights), fields.iteration)),
                    )
                # the step ran on the system without Dynamic_Diag_Tol; the system of the result is the input's
                self.assertFalse(seen[0].input.eigensolver.dynamic_tolerance)
                self.assertTrue(system.input.eigensolver.dynamic_tolerance)
                if kept:
                    self.assertIs(used, cheap)
                    # the cheap state is the last one handed on: the step is neither reported nor stored
                    self.assertEqual(reported, [])
                    self.assertEqual(stored, [(2, 1)])
                else:
                    self.assertIs(used, system)
                    self.assertEqual(reported, [1, 2])
                    self.assertEqual(stored, [(2, 1), (3, 1), (3, 2)])

    def test_a_magnetic_metal_takes_the_exact_wedge_from_the_start(self) -> None:
        result, used, system, cheap, calls, lines = self.run_check(step_total=-10.0, residual=1.0e-6, spin=True,
                                                                   metallic=True)
        self.assertIs(used, system)
        # the wedge of every operation stopped after its first iteration, the exact wedge from the start
        self.assertEqual([call[0] for call in calls], [cheap, system])
        self.assertNotIn("initial_potentials", calls[1][2])
        self.assertIn("from the start", lines[-1])
        self.assertEqual(result.timings.detail["kpoint_wedge_check_metallic_start"], 1.0)

    def test_the_free_energy_of_smeared_occupations(self) -> None:
        f = np.array([1.0, 0.5, 0.0])
        expected = -1.0 + 2.0 * 6.33327186e-06 * 1000.0 * 2.0 * 0.5 * np.log(0.5)
        self.assertAlmostEqual(free_energy(-1.0, [f], [1.0], kelvin=1000.0, electrons_per_state=2.0), expected,
                               places=14)
        self.assertEqual(free_energy(-1.0, [f], [1.0], kelvin=0.0, electrons_per_state=2.0), -1.0)


if __name__ == "__main__":
    unittest.main()
