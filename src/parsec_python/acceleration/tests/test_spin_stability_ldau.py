"""LDA+U in the stability tests of the collinear spin loops (``PARSEC_SPIN_STABILITY_LDAU``): the free energy of one
step with the term, the flip patterns of the occupation matrices and the first iteration of a continuation."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.SCF import sector_stability as stab


def _projectors(atoms: int, u: float = 0.3, j: float = 0.0):
    return SimpleNamespace(
        atom_count=atoms, atom_indices=tuple(range(atoms)), hubbard_u=np.full(atoms, u), hubbard_j=np.full(atoms, j),
    )


def _matrices(rng, atoms: int):
    found = []
    for _ in range(2):
        block = rng.standard_normal((atoms, 5, 5)) * 0.2
        found.append(0.5 * np.eye(5)[None] + 0.5 * (block + np.transpose(block, (0, 2, 1))))
    return found


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}):
            os.environ.pop(stab.LDAU_SWITCH, None)
            self.assertEqual(stab.spin_stability_ldau_setting(), "auto")
        with mock.patch.dict(os.environ, {stab.LDAU_SWITCH: " OFF "}):
            self.assertEqual(stab.spin_stability_ldau_setting(), "off")
        with mock.patch.dict(os.environ, {stab.LDAU_SWITCH: "on"}):
            with self.assertRaises(ValueError):
                stab.spin_stability_ldau_setting()
            # (read with the switches of both tests, so that a bad value stops a run before the SCF)
            with self.assertRaises(ValueError):
                stab.spin_sector_stability_setting()
            from parsec_python.acceleration.SCF.full_grid_stability import spin_full_grid_stability_setting

            with self.assertRaises(ValueError):
                spin_full_grid_stability_setting()


class HubbardEnergyTests(unittest.TestCase):
    """``E_U[N_out] - Tr(D_in N_out)``: what the levels of a step leave out of the free energy of its density matrix."""

    def test_at_a_self_consistent_state_the_term_of_the_loop(self) -> None:
        from parsec_python.Hamiltonian.hubbard import hubbard_terms

        rng = np.random.default_rng(5)
        for j in (0.0, 0.05):
            projectors = _projectors(3, j=j)
            step = stab.FullGridSpinStep.__new__(stab.FullGridSpinStep)
            step.hubbard = projectors
            matrices = _matrices(rng, 3)
            terms = hubbard_terms(projectors, matrices)
            # (the loop adds etot_plusu of its input matrices to a band energy that counts Tr(D N))
            self.assertAlmostEqual(step.hubbard_energy(terms, matrices), terms.energy, places=12)

    def test_the_dudarev_energy_of_the_output(self) -> None:
        from parsec_python.Hamiltonian.hubbard import hubbard_terms

        rng = np.random.default_rng(6)
        projectors = _projectors(2, u=0.4)
        step = stab.FullGridSpinStep.__new__(stab.FullGridSpinStep)
        step.hubbard = projectors
        given, found = _matrices(rng, 2), _matrices(rng, 2)
        terms = hubbard_terms(projectors, given)
        # E_U = (U/2) sum_s sum_a Tr(N (1 - N)) with J = 0
        dudarev = sum(0.5 * 0.4 * float(np.trace(n - n @ n)) for channel in found for n in channel)
        applied = sum(float(np.sum(d * n)) for d_channel, n_channel in zip(terms.potentials, found)
                      for d, n in zip(d_channel, n_channel))
        self.assertAlmostEqual(step.hubbard_energy(terms, found), dudarev - applied, places=12)


class FlipPatternTests(unittest.TestCase):
    def test_the_matrices_of_the_turned_atoms_change_channels(self) -> None:
        points = 6
        labels = np.array([0, 0, 0, 1, 1, 1])
        # two atoms with opposite fields; the vector lowers the field of atom 1 only
        centre_pair = np.concatenate([[1.0, 1.0, 1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]])
        vector_pair = np.concatenate([[0.2, 0.2, 0.2, -1.0, -1.0, -1.0], [-0.2, -0.2, -0.2, 1.0, 1.0, 1.0]])
        rng = np.random.default_rng(7)
        matrices = np.stack(_matrices(rng, 2))
        centre = np.concatenate([centre_pair, matrices.reshape(-1)])
        vector = np.concatenate([vector_pair, np.zeros(matrices.size)])
        plain = stab.flip_pattern(centre_pair, vector_pair, labels, 2)
        found = stab.combined_flip_pattern(centre, vector, labels, 2, points, hubbard_atoms=(0, 1))
        self.assertIsNotNone(plain)
        np.testing.assert_array_equal(found[1], plain[1])
        np.testing.assert_array_equal(found[0][:2 * points], plain[0])
        turned = found[0][2 * points:].reshape(2, 2, 5, 5)
        for atom in range(2):
            if plain[1][atom]:
                np.testing.assert_array_equal(turned[0, atom], matrices[1, atom])
                np.testing.assert_array_equal(turned[1, atom], matrices[0, atom])
            else:
                np.testing.assert_array_equal(turned[:, atom], matrices[:, atom])
        # without matrices: flip_pattern itself
        again = stab.combined_flip_pattern(centre_pair, vector_pair, labels, 2, points)
        np.testing.assert_array_equal(again[0], plain[0])


class _LinearStep:
    """A stand-in of ``FullGridSpinStep`` whose step is linear, ``F(x) = c + J (x - c)``, on an input of two channel
    potentials of ``points`` points and the matrices of ``atoms`` LDA+U atoms; the free energy is that of the Hessian
    ``1 - J`` (symmetric ``J``) about ``c``."""

    def __init__(self, points, atoms, jacobian, centre):
        self.points = points
        self.hubbard = SimpleNamespace(atom_indices=tuple(range(atoms)))
        self.jacobian = jacobian
        self.c = centre
        self.levels = [np.array([-1.0, -0.5]), np.array([-1.0, -0.5])]
        self.last = (self.levels, None, 0.0)

    def hubbard_terms(self, combined):
        return None

    def take_orbitals(self, orbitals, potentials, seed=None, terms=None):
        pass

    def keep_centre(self):
        pass

    def restore(self):
        pass

    def states_now(self):
        return ("states",)

    def __call__(self, combined, passes, energy=False):
        x = np.asarray(combined, dtype=np.float64) - self.c
        free = None
        if energy:
            free = float(0.5 * x @ ((np.eye(x.size) - self.jacobian) @ x))
        return self.c + self.jacobian @ x, np.ones(2 * self.points), free


class FullSpaceTests(unittest.TestCase):
    def test_the_matrices_of_an_unstable_state_count(self) -> None:
        """On the full grid with LDA+U every perturbation counts, those of the occupation matrices too: an instability
        of the matrices alone is found, the line search follows it and the start of the continuation holds them."""

        from parsec_python.acceleration.SCF.full_grid_stability import FullSpace

        points, atoms = 6, 1
        size = 2 * points + 2 * atoms * 25
        rng = np.random.default_rng(8)
        basis, _ = np.linalg.qr(rng.standard_normal((size, size)))
        spectrum = np.linspace(-0.5, 0.5, size)
        jacobian = basis @ np.diag(spectrum) @ basis.T
        # an unstable mode within the matrices of the two channels
        mode = np.zeros(size)
        mode[2 * points:2 * points + 25] = 1.0
        mode[2 * points + 25:] = -1.0
        mode /= np.linalg.norm(mode)
        jacobian = jacobian - (mode @ jacobian @ mode) * np.outer(mode, mode) + 1.8 * np.outer(mode, mode)
        centre = np.concatenate([rng.standard_normal(2 * points), 0.4 * np.ones(2 * atoms * 25)])
        step = _LinearStep(points, atoms, jacobian, centre)
        space = FullSpace(points)
        start = np.concatenate([np.ones(2 * points), np.zeros(2 * atoms * 25)])
        self.assertTrue(np.array_equal(space.breaking(start), start))
        outcome = stab.test_sector_state(
            step, space, [centre[:points], centre[points:2 * points]], [np.ones(points), 0.5 * np.ones(points)], None,
            step.levels, 0.0, None, hubbard=centre[2 * points:].reshape(2, atoms, 5, 5), within=False,
        )
        self.assertGreater(outcome.report.probes, 0)
        self.assertTrue(outcome.report.unstable)
        self.assertIsNotNone(outcome.line)
        self.assertTrue(outcome.continues)
        self.assertEqual(outcome.hubbard_start.shape, (2, atoms, 5, 5))
        self.assertIsNone(outcome.within)


class WarmStartTests(unittest.TestCase):
    """The first iteration of a spin loop takes the term of the occupation matrices of its warm start."""

    def test_the_first_iteration_with_the_matrices_of_the_warm_start(self) -> None:
        from dataclasses import replace

        from parsec_python.Hamiltonian.hubbard import hubbard_terms
        from parsec_python.SCF.single_point import SCFWarmStart, prepare_single_point, run_scf
        from parsec_python.tests.unit.test_hubbard import HubbardSCFTest

        problem = HubbardSCFTest().problem(True)
        problem = replace(problem, scf=replace(problem.scf, max_iterations=3))
        system = prepare_single_point(problem)
        result = run_scf(system)
        start = dict(
            input_potential=(np.asarray(result.spin[0].input_effective_potential),
                             np.asarray(result.spin[1].input_effective_potential)),
            hartree_potential=np.asarray(result.hartree_potential),
        )
        plain = run_scf(system, warm_start=SCFWarmStart(**start))
        self.assertIsNone(plain.history[0].hubbard_energy)
        matrices = np.asarray(result.hubbard.occupations)
        taken = run_scf(system, warm_start=SCFWarmStart(**start, hubbard_occupations=matrices))
        expected = hubbard_terms(system.hubbard, list(matrices))
        self.assertAlmostEqual(taken.history[0].hubbard_energy, expected.energy, places=12)
        self.assertAlmostEqual(taken.history[0].energies.hubbard, expected.energy, places=12)
        self.assertNotAlmostEqual(taken.history[0].energies.total, plain.history[0].energies.total, places=6)


if __name__ == "__main__":
    unittest.main()
