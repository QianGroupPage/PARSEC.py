"""The perturbative spin-orbit correction of a periodic cell, k-point by k-point.

The ``2N x 2N`` matrix of one k-point is ``diag(eps_up, eps_down) + <psi sigma|V_SO|psi sigma'>`` between its scalar
states; its entries must equal those of the spinor operator the self-consistent k-point drivers apply
(:func:`~parsec_python.Hamiltonian.spinor_operator.apply_spin_orbit` on the projectors of that k-point), for the PARSEC
form of the potentials (``v_ion`` / ``v_so``) and for a fully relativistic UPF species, alone and together.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from parsec_python.Eigensolvers.perturbative_soc import (
    build_spin_orbit_projectors,
    perturbative_spin_orbit_correction_kpoints,
)
from parsec_python.Hamiltonian.spinor_operator import apply_spin_orbit
from parsec_python.models import Atom, SpeciesPotential
from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture
from parsec_python.tests.unit.test_upf import _upf_text
from parsec_python.V_ion import load_pseudopotentials


def _orthonormal(size: int, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(size, count)) + 1j * rng.normal(size=(size, count))
    return np.linalg.qr(raw)[0]


class PerturbativeKPointTests(_PeriodicFixture):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._directory = tempfile.TemporaryDirectory()
        path = Path(cls._directory.name) / "Xx.upf"
        path.write_text(_upf_text(spin_orbit=True, element="Xx", j_split=0.4), encoding="utf-8")
        box = float(cls.cell.lattice_vectors[0, 0])
        cls.fr_specs = {
            "Xx": SpeciesPotential(
                path, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True
            )
        }
        cls.fr_pots = load_pseudopotentials(cls.fr_specs, xc_functional="pbe")
        cls.mixed_atoms = [
            cls.atoms[0],
            Atom("Xx", [0.3 * box, 0.5 * box, 0.5 * box]),
            cls.atoms[1],
            Atom("Xx", [0.6 * box, 0.55 * box, 0.45 * box]),
        ]
        cls.mixed_pots = {**cls.pots, **cls.fr_pots}
        cls.mixed_specs = {**cls.specs, **cls.fr_specs}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _scf_result(self, k_points: np.ndarray, n_states: int) -> SimpleNamespace:
        """A stand-in for a k-point spin-polarized result: random orthonormal ``u_nk``, pooled k-major levels."""
        rng = np.random.default_rng(7)
        up = tuple(_orthonormal(self.grid.size, n_states, 10 + i) for i in range(len(k_points)))
        down = tuple(_orthonormal(self.grid.size, n_states, 50 + i) for i in range(len(k_points)))
        levels_up = np.concatenate([np.sort(rng.normal(size=n_states)) for _ in k_points])
        levels_down = np.concatenate([np.sort(rng.normal(size=n_states)) for _ in k_points])
        return SimpleNamespace(
            k_points=k_points,
            k_wavefunctions=(up, down),
            eigenvalues_up=levels_up,
            eigenvalues_down=levels_down,
        )

    def _expected(self, scf, atoms, pots, specs, index: int, n_states: int) -> np.ndarray:
        """``diag(eps) + Q^H V_SO Q`` with the spinor operator of the k-point drivers."""
        k_point = scf.k_points[index]
        projectors = build_spin_orbit_projectors(
            self.grid, atoms, pots, specs, self.cell.lattice_vectors, k_point,
            include_projector_potentials=True,
        )
        window = slice(index * n_states, (index + 1) * n_states)
        up, down = scf.k_wavefunctions[0][index], scf.k_wavefunctions[1][index]
        n_grid = self.grid.size
        basis = np.zeros((2 * n_grid, 2 * n_states), dtype=complex)
        basis[:n_grid, :n_states] = up
        basis[n_grid:, n_states:] = down
        matrix = basis.conj().T @ apply_spin_orbit(projectors, basis)
        matrix[:n_states, :n_states] += np.diag(scf.eigenvalues_up[window])
        matrix[n_states:, n_states:] += np.diag(scf.eigenvalues_down[window])
        return 0.5 * (matrix + matrix.conj().T)

    def _check(self, atoms, pots, specs) -> None:
        k_points = np.array([[0.0, 0.0, 0.0], self.k_point, [0.11, 0.2, -0.17]])
        n_states = 6
        scf = self._scf_result(k_points, n_states)
        results = perturbative_spin_orbit_correction_kpoints(
            self.grid, scf, atoms, pots, specs, self.cell.lattice_vectors
        )
        self.assertEqual(len(results), len(k_points))
        for index, result in enumerate(results):
            expected = self._expected(scf, atoms, pots, specs, index, n_states)
            levels, vectors = np.linalg.eigh(expected)
            self.assertEqual(result.eigenvalues.shape, (2 * n_states,))
            np.testing.assert_allclose(result.eigenvalues, levels, atol=1e-11)
            moment = np.sum(np.abs(vectors[:n_states]) ** 2, axis=0) - np.sum(
                np.abs(vectors[n_states:]) ** 2, axis=0
            )
            np.testing.assert_allclose(result.magnetic_moment, moment, atol=1e-8)
            # the split is a real one: the term moves the levels
            bare = np.sort(
                np.concatenate(
                    [
                        scf.eigenvalues_up[index * n_states : (index + 1) * n_states],
                        scf.eigenvalues_down[index * n_states : (index + 1) * n_states],
                    ]
                )
            )
            self.assertGreater(np.abs(result.eigenvalues - bare).max(), 1e-4)

    def test_parsec_form_species(self) -> None:
        self._check(self.atoms, self.pots, self.specs)

    def test_fully_relativistic_species(self) -> None:
        self._check(
            [self.mixed_atoms[1], self.mixed_atoms[3]], self.fr_pots, self.fr_specs
        )

    def test_both_forms_in_one_cell(self) -> None:
        self._check(self.mixed_atoms, self.mixed_pots, self.mixed_specs)

    def test_the_orbitals_of_every_k_point_are_needed(self) -> None:
        scf = self._scf_result(np.zeros((1, 3)), 4)
        scf.k_wavefunctions = None
        with self.assertRaises(ValueError):
            perturbative_spin_orbit_correction_kpoints(
                self.grid, scf, self.atoms, self.pots, self.specs, self.cell.lattice_vectors
            )


if __name__ == "__main__":
    unittest.main()
