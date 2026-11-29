"""The isolated spinor loops on the device of the k-point solver (NumPy as the array backend).

``run_self_consistent_soc`` and ``run_self_consistent_soc_spin_polarized`` of ``parsec_python.SCF``, called as every
caller does (single points, relaxation, molecular dynamics), take their eigensolver, Hamiltonian and densities from the
device provider the acceleration package installs (:mod:`parsec_python.SCF.spinor_device`).  Here
``PARSEC_KPOINT_BACKEND=numpy-device`` runs the code of the GPU on the host, and the loops are compared with the
host loops.
"""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

import parsec_python.acceleration  # noqa: F401  (installs the device provider)
from parsec_python import (
    Atom,
    EigensolverSettings,
    GridSettings,
    HartreeSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)
from parsec_python.acceleration.Eigensolvers.chebff_spinor import (
    SpinorEigvalState,
    spinor_spin_densities_on_device,
)
from parsec_python.Eigensolvers.perturbative_soc import build_spin_orbit_projectors
from parsec_python.SCF import warm_start_for_moved_atoms
from parsec_python.SCF.self_consistent_soc import run_self_consistent_soc
from parsec_python.SCF.self_consistent_soc_spin_polarized import (
    run_self_consistent_soc_spin_polarized,
    spinor_spin_densities,
)
from parsec_python.SCF.single_point import prepare_single_point
from parsec_python.SCF.spinor_device import spinor_device_hooks

_AU_POTRE = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "Au_POTRE.DAT"
_HOST = {"PARSEC_KPOINT_BACKEND": "cpu"}
_DEVICE = {"PARSEC_KPOINT_BACKEND": "numpy-device"}


def _problem(**scf) -> SinglePointInput:
    settings = dict(
        max_iterations=40, number_of_states=20, convergence_criterion=1.0e-4, self_consistent_spin_orbit=True
    )
    settings.update(scf)
    return SinglePointInput(
        atoms=[Atom("Au", [0.0, 0.0, 0.0])],
        pseudopotentials={"Au": SpeciesPotential(_AU_POTRE, 0, spin_orbit=True)},
        grid=GridSettings(spacing=0.6, radius=6.0, expansion_order=6),
        scf=SCFSettings(**settings),
        hartree=HartreeSettings(multipole_order=4),
        eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-6),
    )


def _projectors(system):
    return tuple(
        build_spin_orbit_projectors(
            system.grid, system.atoms, system.pseudopotentials, system.input.pseudopotentials
        )
    )


class SpinDensityTests(unittest.TestCase):
    def test_device_spin_densities_match_the_host_formula(self) -> None:
        rng = np.random.default_rng(5)
        spinors = rng.normal(size=(2 * 40, 6)) + 1j * rng.normal(size=(2 * 40, 6))
        occupations = np.array([1.0, 1.0, 0.8, 0.3, 0.0, 0.0])
        up, down = spinor_spin_densities_on_device(np, spinors, occupations, 0.35)
        expected_up, expected_down = spinor_spin_densities(spinors, occupations, 0.35)
        np.testing.assert_allclose(up, expected_up, rtol=1e-12)
        np.testing.assert_allclose(down, expected_down, rtol=1e-12)


class ProviderTests(unittest.TestCase):
    def test_host_runs_have_no_device_hooks(self) -> None:
        system = prepare_single_point(_problem())
        with mock.patch.dict(os.environ, _HOST):
            self.assertIsNone(spinor_device_hooks(system))

    def test_the_device_runs_chebff_and_keeps_its_subspace(self) -> None:
        system = prepare_single_point(_problem())
        with mock.patch.dict(os.environ, _DEVICE):
            hooks = spinor_device_hooks(system)
        self.assertIsNotNone(hooks)
        self.assertTrue(hooks.keep_eigensolver_state)

    def test_arpack_stays_on_the_host(self) -> None:
        problem = _problem()
        problem = replace(problem, eigensolver=EigensolverSettings(method="arpack", tolerance=1.0e-6))
        system = prepare_single_point(problem)
        with mock.patch.dict(os.environ, _DEVICE):
            self.assertIsNone(spinor_device_hooks(system))


class DeviceSpinorLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runs = {}
        for name, driver, scf in (
            ("plain", run_self_consistent_soc, {}),
            ("polarized", run_self_consistent_soc_spin_polarized, {"spin_polarized": True}),
        ):
            system = prepare_single_point(_problem(**scf))
            projectors = _projectors(system)
            with mock.patch.dict(os.environ, _HOST):
                host = driver(system, projectors)
            with mock.patch.dict(os.environ, _DEVICE):
                device = driver(system, projectors)
            cls.runs[name] = (system, projectors, driver, host, device)

    def test_both_loops_converge(self) -> None:
        for name, (_, _, _, host, device) in self.runs.items():
            with self.subTest(name):
                self.assertTrue(host.converged)
                self.assertTrue(device.converged)

    def test_the_energy_and_levels_of_the_host(self) -> None:
        for name, (_, _, _, host, device) in self.runs.items():
            with self.subTest(name):
                self.assertAlmostEqual(device.energies.total, host.energies.total, delta=5.0e-5)
                np.testing.assert_allclose(device.eigenvalues[:16], host.eigenvalues[:16], atol=5.0e-4)

    def test_the_device_took_the_eigenproblems(self) -> None:
        # the spin-polarized loop times no stages: its device run is told by the subspace it keeps
        for name, (_, _, _, host, device) in self.runs.items():
            with self.subTest(name):
                self.assertNotIsInstance(host.eigensolver_state, SpinorEigvalState)
                self.assertIsInstance(device.eigensolver_state, SpinorEigvalState)

    def test_the_moment_of_the_polarized_loop(self) -> None:
        _, _, _, host, device = self.runs["polarized"]
        self.assertGreater(abs(host.magnetic_moment), 0.3)
        self.assertAlmostEqual(device.magnetic_moment, host.magnetic_moment, delta=2.0e-3)

    def test_the_orbitals_come_back_to_the_host_normalized(self) -> None:
        for name, (_, _, _, _, device) in self.runs.items():
            with self.subTest(name):
                self.assertIsInstance(device.spinors, np.ndarray)
                np.testing.assert_allclose(np.sum(np.abs(device.spinors) ** 2, axis=0), 1.0, atol=1e-8)

    def test_a_moved_structure_continues_from_the_device_subspace(self) -> None:
        for name, (system, projectors, driver, host, device) in self.runs.items():
            with self.subTest(name):
                moved_problem = replace(
                    system.input, atoms=[Atom("Au", [0.0, 0.0, 0.1])]
                )
                moved = prepare_single_point(moved_problem)
                moved_projectors = _projectors(moved)
                with mock.patch.dict(os.environ, _DEVICE):
                    cold = driver(moved, moved_projectors)
                    warm = driver(
                        moved, moved_projectors, warm_start=warm_start_for_moved_atoms(system, device, moved)
                    )
                self.assertTrue(warm.converged)
                self.assertAlmostEqual(warm.energies.total, cold.energies.total, delta=5.0e-4)
                if name == "plain":
                    # no first solve: every iteration filters the subspace of the structure before
                    self.assertEqual(cold.timings["eig_first_solves"], 1)
                    self.assertEqual(warm.timings.get("eig_first_solves", 0), 0)


if __name__ == "__main__":
    unittest.main()
