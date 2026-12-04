"""The stability test of the state of the k-point wedge of a magnetic group (``PARSEC_MAGNETIC_WEDGE_STABILITY``).

Checked on the CPU (an Au atom with spin-orbit coupling in an 8 bohr cube, 0.89 bohr, the cells of
``tests/unit/test_magnetic_kpoint_wedge.py``):

* the step of the whole mesh from the tasks of the wedge (:func:`coset_tasks`, :func:`probe_job`): the density and
  magnetization of the whole mesh at a potential and field that break the magnetic group, against the whole mesh
  itself (an atom with its moment along [111], an antiferromagnetic pair, whose group holds the translation between
  the atoms times time reversal, and a ferromagnetic pair, whose translation is held apart from its cosets);
* the verdicts: the non-magnetic state of zero initial moments (the group with time reversal) and the moment along z
  (a hard axis of the square lattice of the 3 x 3 x 1 mesh) are unstable, the moment along x is stable and lower;
* the switch.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from parsec_python.acceleration.SCF.magnetic_wedge_stability import (
    SWITCH,
    WedgeSymmetry,
    coset_tasks,
    magnetic_wedge_stability_setting,
    probe_job,
    turned_potentials,
)
from parsec_python.tests.unit import test_magnetic_kpoint_wedge as cells


class _Cell(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)
        shutil.copy(cells._AU, self.directory / "Au_POTRE.DAT")

    def problem(self, text: str, environment=None):
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.directory / "parsec.in"
        path.write_text(text, encoding="utf-8")
        with mock.patch.dict(os.environ, environment or {}):
            return parse_parsec_input(path).problem


class CosetSumTests(_Cell):
    def whole_and_coset(self, text: str, passes: int = 20):
        """The density and magnetization of the whole mesh and of the coset sum of the wedge at a potential and field
        that break the magnetic group (the start of the loop with a seeded random part), and that part's size."""

        from parsec_python.Grid.kpoints import kpoint_sampling
        from parsec_python.SCF.kpoint_solver import KPointJob, SerialKPointSolver, split_pooled
        from parsec_python.SCF.kpoint_weights import KPointWeights
        from parsec_python.SCF.kpoints_soc import _eigval_settings, _k_point_operators, _number_of_states
        from parsec_python.SCF.kpoints_soc import _spinor_hamiltonian
        from parsec_python.SCF.noncollinear import _initial_magnetization, spinor_density_and_magnetization
        from parsec_python.SCF.pbc import prepare_periodic_single_point

        wedge_problem = self.problem(text)
        whole_problem = self.problem(text, {"PARSEC_MAGNETIC_KPOINT_WEDGE": "off"})
        wedge = prepare_periodic_single_point(wedge_problem)
        whole = prepare_periodic_single_point(whole_problem)
        group = wedge_problem.space_group
        wedge_k, wedge_w = kpoint_sampling(wedge_problem)
        whole_k, whole_w = kpoint_sampling(whole_problem)
        points, element = wedge.grid.size, wedge.grid.volume_element
        xc = wedge.evaluate_xc_noncollinear(wedge.initial_density, _initial_magnetization(wedge))
        hartree = wedge.solve_hartree(wedge.initial_density, initial_potential=-wedge.ionic_potential)
        shape = wedge.initial_density / np.max(wedge.initial_density)
        rng = np.random.default_rng(3)
        potential = wedge.ionic_potential + hartree.potential + xc.potential + 0.02 * shape * rng.standard_normal(points)
        field = np.asarray(xc.field).reshape(3, points) + 0.02 * shape[None, :] * rng.standard_normal((3, points))
        states = _number_of_states(wedge)
        degree = wedge.input.eigensolver.filter_degree
        temperature = wedge.input.scf.fermi_temperature_kelvin

        def solved(system, job, weights, potentials):
            solver = SerialKPointSolver(job)
            for _ in range(passes):
                levels = solver.solve(potentials, degree)
            level_weights = np.concatenate([np.full(block.size, weights[task]) for task, block in enumerate(levels)])
            filled, _ = KPointWeights(weights=np.asarray(weights), uniform=False, weight=float(weights[0])).occupy(
                np.concatenate(levels), system.electron_count, temperature, 1.0, level_weights
            )
            parts = solver.accumulate(split_pooled(filled, levels))
            return parts["density"], parts["magnetization"]

        whole_operators = _k_point_operators(whole, whole_k)
        whole_job = KPointJob(
            len(whole_k), states, lambda degree_, tolerance=None: _eigval_settings(whole, degree_, tolerance),
            lambda task, given: _spinor_hamiltonian(whole, whole_k[task], *whole_operators[task], given["V"],
                                                    xc_field=given["field"]),
            lambda task, vectors, occupations, xp=np: dict(zip(("density", "magnetization"),
                                                                spinor_density_and_magnetization(
                                                                    vectors, occupations, element, whole_w[task], xp))),
            spinor=True,
        )
        wedge_operators = _k_point_operators(wedge, wedge_k)

        def hamiltonian(k_index, given_potential, given_field):
            return _spinor_hamiltonian(wedge, wedge_k[k_index], *wedge_operators[k_index], given_potential,
                                       xc_field=given_field)

        wedge_job = KPointJob(
            len(wedge_k), states, lambda degree_, tolerance=None: _eigval_settings(wedge, degree_, tolerance),
            lambda task, given: hamiltonian(task, given["V"], given["field"]), lambda *arguments, **keywords: {},
            spinor=True,
        )
        tasks = coset_tasks(group, wedge_k, wedge_w)
        self.assertEqual(len(tasks), len(whole_k))
        self.assertAlmostEqual(sum(task[3] for task in tasks), 1.0, places=13)
        job = probe_job(wedge_job, tasks, hamiltonian, wedge.density_symmetry, group, element)
        reference = solved(whole, whole_job, whole_w, {"V": potential, "field": field})
        found = solved(wedge, job, [task[3] for task in tasks], {
            "V": potential, "field": field,
            "turned": turned_potentials(potential, field, tasks, wedge.density_symmetry, group),
        })
        broken = WedgeSymmetry(wedge.density_symmetry, group).breaking(
            np.concatenate([reference[0], np.asarray(reference[1]).reshape(-1)])
        )
        return reference, found, float(np.max(np.abs(broken))), group

    def check(self, text: str, translations: int = 1) -> None:
        reference, found, broken, group = self.whole_and_coset(text)
        self.assertEqual(group.translation_count, translations)
        # (the output breaks the group: the test is not one of a symmetric field)
        self.assertGreater(broken, 1.0e-4)
        self.assertLess(float(np.max(np.abs(found[0] - reference[0]))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(np.asarray(found[1]) - np.asarray(reference[1])))), 1.0e-12)

    def test_an_atom_with_its_moment_along_111(self) -> None:
        self.check(cells._atom_text(moment=(1, 1, 1), mesh="3 3 1"))

    def test_an_antiferromagnetic_pair(self) -> None:
        self.check(cells._pair_text(loop="nc", mesh="1 1 3", polarization=0.5))

    def test_a_ferromagnetic_pair_with_its_translation_apart(self) -> None:
        self.check(cells._pair_text(loop="nc", mesh="1 1 3", polarization=0.5).replace("0 0 -1", "0 0 1"),
                   translations=2)


class VerdictTests(_Cell):
    def run_cli(self, text: str) -> tuple[dict, str]:
        from parsec_python.cli import main as cli_main
        from parsec_python.tests.archives import read_archive

        path = self.directory / "parsec.in"
        path.write_text(text, encoding="utf-8")
        with mock.patch.dict(os.environ, {SWITCH: "on"}):
            code = cli_main([str(path), "--quiet"])
        log = (self.directory / "parsec.out").read_text(encoding="utf-8")
        self.assertEqual(code, 0, log[-2000:])
        archive = read_archive(self.directory / "parsec_python_results.npz")
        self.assertTrue(bool(archive["converged"]))
        return {key: archive[key] for key in archive}, log

    def test_hard_and_easy_moments(self) -> None:
        # zero moments (the group with time reversal): the non-magnetic state is unstable; along z (a hard axis of the
        # square lattice of a 3 x 3 x 1 mesh) unstable; along x stable, and lower than z
        found = {}
        for name, text in (
            ("zero", cells._atom_text(criterion="1.0e-9").replace("Initial_Spin_Polarization: 0.3",
                                                                   "Initial_Spin_Polarization: 0.0")),
            ("z", cells._atom_text(criterion="1.0e-9")),
            ("x", cells._atom_text(moment=(1, 0, 0), criterion="1.0e-9")),
        ):
            with self.subTest(case=name):
                archive, log = self.run_cli(text)
                self.assertIn("NOTE: k-point wedge of the magnetic group", log)
                found[name] = (float(archive["energy_total_ry"]), log)
        self.assertIn("is unstable against perturbations that break the magnetic group", found["zero"][1])
        self.assertIn("is unstable against perturbations that break the magnetic group", found["z"][1])
        self.assertIn("is stable against perturbations that break the magnetic group", found["x"][1])
        self.assertLess(found["x"][0], found["z"][0])
        self.assertLess(found["z"][0], found["zero"][0])
        # (off, the default: no test)
        path = self.directory / "parsec.in"
        path.write_text(cells._atom_text(criterion="1.0e-9"), encoding="utf-8")
        from parsec_python.cli import main as cli_main

        self.assertEqual(cli_main([str(path), "--quiet"]), 0)
        self.assertNotIn("NOTE: k-point wedge of the magnetic group", (self.directory / "parsec.out").read_text())


class SwitchTests(unittest.TestCase):
    def test_the_switch(self) -> None:
        for value, expected in (("", "off"), (" ON ", "on"), ("off", "off")):
            with mock.patch.dict(os.environ, {SWITCH: value}):
                self.assertEqual(magnetic_wedge_stability_setting(), expected)
        with mock.patch.dict(os.environ, {SWITCH: "auto"}):
            with self.assertRaisesRegex(ValueError, "off or on"):
                magnetic_wedge_stability_setting()


if __name__ == "__main__":
    unittest.main()
