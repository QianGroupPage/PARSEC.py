"""The constrained local moments at the start of a collinear spin loop (``PARSEC_SPIN_CONSTRAINED_START``)."""

from __future__ import annotations

from dataclasses import replace
import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.SCF import moment_constraint as mc


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(mc.SWITCH, None)
            self.assertEqual(mc.spin_constrained_start_setting(), "off")
        for value in ("auto", "off", " AUTO "):
            with mock.patch.dict(os.environ, {mc.SWITCH: value}):
                self.assertEqual(mc.spin_constrained_start_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {mc.SWITCH: "on"}):
            with self.assertRaises(ValueError):
                mc.spin_constrained_start_setting()


class SphereTests(unittest.TestCase):
    def test_a_smooth_sphere_and_its_periodic_image(self) -> None:
        axis = np.arange(20) * 0.5
        coordinates = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        points, weights = mc.sphere_weights(coordinates, (0.0, 0.0, 0.0), 2.0, np.eye(3) * 10.0)
        distances = np.sqrt(np.sum((coordinates[points] - 10.0 * np.round(coordinates[points] / 10.0)) ** 2, axis=1))
        self.assertTrue(np.all(distances < 2.0))
        np.testing.assert_allclose(weights[distances <= 1.5], 1.0)
        self.assertTrue(np.all((weights > 0.0) & (weights <= 1.0)))
        # the images at the far corner of the cell count
        self.assertIn(int(np.flatnonzero(np.all(coordinates == 9.5, axis=1))[0]), points)
        # without a lattice only the sphere about the position
        alone, _ = mc.sphere_weights(coordinates, (0.0, 0.0, 0.0), 2.0)
        self.assertLess(alone.size, points.size)


def _constraint(signs, floors, size=8):
    points = [np.array([0, 1]), np.array([4, 5])]
    weights = [np.ones(2), np.ones(2)]
    return mc.MomentConstraint(points=points, weights=weights, signs=np.asarray(signs, float),
                               floors=np.asarray(floors, float), volume_element=1.0, size=size)


class PenaltyTests(unittest.TestCase):
    def test_an_atom_below_its_floor_is_pulled_to_its_sign(self) -> None:
        constraint = _constraint([1.0, -1.0], [1.0, 1.0])
        up = np.zeros(8)
        down = np.zeros(8)
        # atom 0: moment +0.4 (floor 1, sign +: 0.6 short); atom 1: moment -2 (beyond its floor: free)
        up[[0, 1]] = 0.2
        down[[4, 5]] = 1.0
        outputs = [np.zeros(8), np.zeros(8)]
        mixed = constraint.outputs_for_mixer(outputs, [up, down])
        field = mixed[0] - outputs[0]
        np.testing.assert_allclose(field[[0, 1]], -2.0 * mc.LAMBDA * 0.6)
        np.testing.assert_allclose(field[[4, 5]], 0.0)
        np.testing.assert_allclose(mixed[1], -field)
        np.testing.assert_allclose(constraint.log[-1][0], [0.4, -2.0])

    def test_release(self) -> None:
        class Mixer:
            resets = 0

            def reset(self):
                Mixer.resets += 1

        constraint = _constraint([1.0, 1.0], [0.5, 0.5])
        held = np.zeros(8)
        held[[0, 1, 4, 5]] = 1.0
        mixer = Mixer()
        for iteration in range(1, mc.MINIMUM):
            constraint.outputs_for_mixer([np.zeros(8), np.zeros(8)], [held, np.zeros(8)])
            self.assertFalse(constraint.after_iteration(iteration, 1.0e-3, mixer))
        constraint.outputs_for_mixer([np.zeros(8), np.zeros(8)], [held, np.zeros(8)])
        # (a large residual keeps it)
        self.assertFalse(constraint.after_iteration(mc.MINIMUM, 1.0, mixer))
        constraint.outputs_for_mixer([np.zeros(8), np.zeros(8)], [held, np.zeros(8)])
        self.assertTrue(constraint.after_iteration(mc.MINIMUM + 1, 1.0e-3, mixer))
        self.assertFalse(constraint.holds())
        self.assertEqual(Mixer.resets, 1)
        outputs = [np.ones(8), np.ones(8)]
        self.assertIs(constraint.outputs_for_mixer(outputs, [held, np.zeros(8)]), outputs)
        record = mc.constraint_record(constraint)
        self.assertEqual(record.route, "spin_constrained")
        self.assertIn("free from iteration", record.reason)

    def test_the_window_ends_it(self) -> None:
        constraint = _constraint([1.0, 1.0], [5.0, 5.0])
        for iteration in range(1, mc.WINDOW):
            constraint.outputs_for_mixer([np.zeros(8), np.zeros(8)], [np.zeros(8), np.zeros(8)])
            self.assertFalse(constraint.after_iteration(iteration, 1.0e-9, None))
        constraint.outputs_for_mixer([np.zeros(8), np.zeros(8)], [np.zeros(8), np.zeros(8)])
        self.assertTrue(constraint.after_iteration(mc.WINDOW, 1.0e-9, None))


class DeclineTests(unittest.TestCase):
    def test_which_loops_take_no_constraint(self) -> None:
        from types import SimpleNamespace

        from parsec_python.SCF.single_point import prepare_single_point
        from parsec_python.tests.unit.test_spin_polarized_scf import _carbon_problem

        system = prepare_single_point(_carbon_problem())
        with mock.patch.dict(os.environ, {mc.SWITCH: "auto"}):
            self.assertIsNotNone(mc.MomentConstraint.for_loop(system))
            self.assertIsNone(mc.MomentConstraint.for_loop(system, warm_start=object()))
            self.assertIsNone(mc.MomentConstraint.for_loop(system, exchange_term=object()))
            world = SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_size=lambda: 2))
            with mock.patch.dict("sys.modules", {"mpi4py.MPI": world}):
                self.assertIsNone(mc.MomentConstraint.for_loop(system))
        with mock.patch.dict(os.environ, {mc.SWITCH: "off"}):
            self.assertIsNone(mc.MomentConstraint.for_loop(system))


class LoopTests(unittest.TestCase):
    """The carbon atom of test_spin_polarized_scf (p 0.3) on both spin loops of the reference solver: off keeps the
    bits of no switch, auto holds the moment and converges to the same triplet."""

    def _run(self, runner, setting):
        from parsec_python.SCF.single_point import prepare_single_point
        from parsec_python.tests.unit.test_spin_polarized_scf import _carbon_problem

        problem = _carbon_problem()
        problem = replace(problem, scf=replace(problem.scf, convergence_criterion=1.0e-6))
        records = []
        environment = {} if setting is None else {mc.SWITCH: setting}
        with mock.patch.dict(os.environ, environment):
            if setting is None:
                os.environ.pop(mc.SWITCH, None)
            result = runner(prepare_single_point(problem), callback=records.append)
        notes = [record for record in records if getattr(record, "route", "") == "spin_constrained"]
        return result, notes

    def test_both_loops(self) -> None:
        from parsec_python.SCF.spin_polarized import run_scf_spin_polarized, run_spin_scf

        for runner in (run_scf_spin_polarized, run_spin_scf):
            plain, _ = self._run(runner, None)
            off, off_notes = self._run(runner, "off")
            auto, notes = self._run(runner, "auto")
            self.assertEqual(plain.energies.total, off.energies.total)
            self.assertEqual(plain.iterations, off.iterations)
            self.assertFalse(off_notes)
            self.assertTrue(auto.converged)
            self.assertEqual(len(notes), 1)
            self.assertAlmostEqual(auto.energies.total, plain.energies.total, delta=1.0e-6)
            # the loop converges after the release
            self.assertGreater(auto.iterations, int(notes[0].stage.split()[-1]))


class KPointLoopTests(unittest.TestCase):
    """The Au atom of test_periodic_kpoints_spin_polarized (p 0.3, CA) on the collinear k-point loop (a 2x1x1 mesh):
    off keeps the bits of no switch, auto converges to the same moment and energy."""

    def _run(self, setting):
        from parsec_python.Grid import monkhorst_pack_grid
        from parsec_python.SCF.kpoints import run_scf_kpoints_spin_polarized
        from parsec_python.SCF.pbc import prepare_periodic_single_point
        from parsec_python.tests.unit.test_periodic_kpoints_spin_polarized import _au_problem

        system = prepare_periodic_single_point(_au_problem(convergence=1.0e-5))
        k_points, weights = monkhorst_pack_grid(system.input.periodic_cell, (2, 1, 1))
        records = []
        with mock.patch.dict(os.environ, {} if setting is None else {mc.SWITCH: setting}):
            if setting is None:
                os.environ.pop(mc.SWITCH, None)
            result = run_scf_kpoints_spin_polarized(system, k_points, weights, callback=records.append)
        return result, [record for record in records if getattr(record, "route", "") == "spin_constrained"]

    def test_the_kpoint_loop(self) -> None:
        plain, _ = self._run(None)
        off, off_notes = self._run("off")
        auto, notes = self._run("auto")
        self.assertEqual(plain.energies.total, off.energies.total)
        self.assertFalse(off_notes)
        self.assertTrue(auto.converged)
        self.assertEqual(len(notes), 1)
        self.assertAlmostEqual(auto.magnetic_moment, plain.magnetic_moment, delta=1.0e-3)
        self.assertAlmostEqual(auto.energies.total, plain.energies.total, delta=1.0e-4)


if __name__ == "__main__":
    unittest.main()
