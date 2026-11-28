"""Spin-orbit coupling of a fully relativistic UPF potential (Eigensolvers/projector_soc.py).

The operator is ``V_NL = sum s |p> Pi_lj <p|`` with the projector ``Pi_lj`` onto the angular-spin states of ``j``; the part
with ``w_j`` is the scalar operator of the reader (Pseudopotential/upf.py), the rest ``V_LS = sum s a_j |p> L.S <p|``,
``a = +-2/(2l+1)``.  Checks:

* the algebra of ``L.S`` and of ``w_j + a_j L.S`` (a projector with eigenvalues 1 and 0);
* the spinors of definite ``(j, m_j)`` built from Clebsch-Gordan coefficients of the complex harmonics of the grid are
  eigenvectors of the coefficient matrix, and the energy of such a spinor in the whole operator is
  ``sum_{k in j} s_k |<p_k|f Y>|^2`` (the ``j'`` projectors do not act): this checks the harmonics against the ladder
  operators, the signs, the weights and the coefficients together;
* the columns of the grid builder reproduce the scalar projectors of the same potential (support, radial table, spline,
  double grid, periodic images, Bloch phase);
* the perturbative correction of ``p`` and ``d`` shells splits them as ``Delta = sum_{k in j+} s B_k^2 - sum_{k in j-} s B_k^2``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from parsec_python.Eigensolvers.perturbative_soc import (
    build_spin_orbit_projectors,
    complex_spherical_harmonics,
    perturbative_spin_orbit_correction,
)
from parsec_python.Eigensolvers.projector_soc import (
    AtomProjectorSpinOrbit,
    angular_spin_matrix,
    build_projector_spin_orbit,
    spin_orbit_channels,
    spin_orbit_coefficients,
    spin_orbit_matrix,
)
from parsec_python.Grid import build_cluster_grid, build_periodic_grid
from parsec_python.models import Atom, GridSettings, PeriodicCell, PeriodicGridSettings, SpeciesPotential
from parsec_python.Pseudopotential.upf import j_weight
from parsec_python.tests.unit.test_upf import _upf_text
from parsec_python.V_ion import build_nonlocal_projectors, load_pseudopotentials
from parsec_python.V_ion.double_grid import build_double_grid_projectors


def _spinor_vector(l: int, j_upper: bool, mj: float) -> np.ndarray:
    """``|l, 1/2; j, mj>`` in the basis of :func:`angular_spin_matrix` (spin up block, then spin down; ``m = -l ... l``)."""

    width = 2 * l + 1
    vector = np.zeros(2 * width)
    up_m, down_m = mj - 0.5, mj + 0.5
    if j_upper:
        up_weight = np.sqrt((l + mj + 0.5) / (2 * l + 1))
        down_weight = np.sqrt((l - mj + 0.5) / (2 * l + 1))
    else:
        up_weight = -np.sqrt((l - mj + 0.5) / (2 * l + 1))
        down_weight = np.sqrt((l + mj + 0.5) / (2 * l + 1))
    if abs(up_m) <= l + 1e-9:
        vector[int(round(up_m + l))] = up_weight
    if abs(down_m) <= l + 1e-9:
        vector[width + int(round(down_m + l))] = down_weight
    return vector


class AngularAlgebraTests(unittest.TestCase):
    def test_ls_is_hermitian_with_the_eigenvalues_of_the_two_j(self) -> None:
        for l in (1, 2, 3):
            matrix = angular_spin_matrix(l)
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-14)
            values = np.sort(np.linalg.eigvalsh(matrix))
            expected = np.sort([-(l + 1) / 2.0] * (2 * l) + [l / 2.0] * (2 * l + 2))
            np.testing.assert_allclose(values, expected, atol=1e-12)

    def test_the_two_projectors_on_j_are_complementary(self) -> None:
        for l in (1, 2, 3):
            matrix = angular_spin_matrix(l)
            identity = np.eye(matrix.shape[0])
            upper = j_weight(l, l + 0.5) * identity + 2.0 / (2 * l + 1) * matrix
            lower = j_weight(l, l - 0.5) * identity - 2.0 / (2 * l + 1) * matrix
            for projector, rank in ((upper, 2 * l + 2), (lower, 2 * l)):
                np.testing.assert_allclose(projector @ projector, projector, atol=1e-12)
                self.assertAlmostEqual(np.trace(projector), rank, places=12)
            np.testing.assert_allclose(upper + lower, identity, atol=1e-12)
            np.testing.assert_allclose(upper @ lower, 0.0, atol=1e-12)

    def test_clebsch_gordan_spinors_are_eigenvectors_of_ls(self) -> None:
        for l in (1, 2, 3):
            matrix = angular_spin_matrix(l)
            for upper, value in ((True, l / 2.0), (False, -(l + 1) / 2.0)):
                j = l + 0.5 if upper else l - 0.5
                for mj in np.arange(-j, j + 1.0):
                    vector = _spinor_vector(l, upper, float(mj))
                    self.assertAlmostEqual(np.linalg.norm(vector), 1.0, places=12)
                    np.testing.assert_allclose(matrix @ vector, value * vector, atol=1e-12)

    def test_the_harmonics_of_the_grid_are_orthonormal_with_condon_shortley_phase(self) -> None:
        rng = np.random.default_rng(3)
        points = rng.normal(size=(40000, 3))
        for l in (1, 2, 3):
            harmonics = complex_spherical_harmonics(l, points)
            overlap = 4.0 * np.pi * (harmonics.conj().T @ harmonics) / points.shape[0]
            np.testing.assert_allclose(overlap, np.eye(2 * l + 1), atol=0.04)
            # Y_l^{-m} = (-1)^m conj(Y_l^m)
            for m in range(1, l + 1):
                np.testing.assert_allclose(
                    harmonics[:, l - m], (-1) ** m * harmonics[:, l + m].conj(), atol=1e-13
                )


class _FullyRelativisticSetup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls._directory.name) / "Xx.upf"
        cls.path.write_text(_upf_text(spin_orbit=True, element="Xx", j_split=0.4), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    @classmethod
    def specification(cls, *, spline: bool = False, spin_orbit: bool = True) -> dict[str, SpeciesPotential]:
        return {
            "Xx": SpeciesPotential(
                cls.path,
                -1,
                pseudopotential_format="upf",
                read_valence_density=True,
                use_spline=spline,
                spin_orbit=spin_orbit,
            )
        }


class ChannelTests(_FullyRelativisticSetup):
    def test_the_channels_are_the_projectors_of_both_j_with_their_coefficients(self) -> None:
        potential = load_pseudopotentials(self.specification(), xc_functional="pbe")["Xx"]
        channels = spin_orbit_channels(potential)
        self.assertTrue(potential.has_spin_orbit_channels)
        self.assertEqual([(c.angular_momentum, c.total_angular_momentum) for c in channels], [(1, 0.5), (1, 0.5), (1, 1.5), (1, 1.5), (2, 1.5), (2, 2.5)])
        for channel in channels:
            sign_of_j = 1.0 if channel.total_angular_momentum == channel.angular_momentum + 0.5 else -1.0
            self.assertAlmostEqual(channel.coefficient, sign_of_j * 2.0 / (2 * channel.angular_momentum + 1), places=14)
        # the table of a channel is the projector of its j on its own: the scalar channel without sqrt(w)
        by_key = {(c.angular_momentum, c.index): c for c in potential.kb_channels}
        for position, channel in enumerate(channels):
            scalar = [c for c in potential.kb_channels if c.angular_momentum >= 1][position]
            np.testing.assert_allclose(channel.table * np.sqrt(scalar.weight), scalar.values, rtol=1e-13)
        self.assertEqual(len(by_key), len(potential.kb_channels))

    def test_the_coefficient_matrix_is_block_diagonal_and_hermitian(self) -> None:
        potential = load_pseudopotentials(self.specification(), xc_functional="pbe")["Xx"]
        channels = spin_orbit_channels(potential)
        matrix = spin_orbit_coefficients(channels)
        count = sum(2 * c.angular_momentum + 1 for c in channels)
        self.assertEqual(matrix.shape, (2 * count, 2 * count))
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-14)
        start = 0
        expected = np.zeros_like(matrix)
        for channel in channels:
            width = 2 * channel.angular_momentum + 1
            block = channel.sign * channel.coefficient * angular_spin_matrix(channel.angular_momentum)
            for out in range(2):
                for into in range(2):
                    expected[out * count + start : out * count + start + width, into * count + start : into * count + start + width] = block[
                        out * width : (out + 1) * width, into * width : (into + 1) * width
                    ]
            start += width
        np.testing.assert_allclose(matrix, expected, atol=1e-14)

    def test_a_scalar_potential_has_no_channels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Yy.upf"
            path.write_text(_upf_text(spin_orbit=False, element="Yy"), encoding="utf-8")
            potential = load_pseudopotentials(
                {"Yy": SpeciesPotential(path, -1, pseudopotential_format="upf", read_valence_density=True)}, xc_functional="pbe"
            )["Yy"]
            self.assertEqual(spin_orbit_channels(potential), ())
            self.assertFalse(potential.has_spin_orbit_channels)


class GridTests(_FullyRelativisticSetup):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.potential = load_pseudopotentials(cls.specification(), xc_functional="pbe")["Xx"]
        cls.grid = build_cluster_grid(GridSettings(spacing=0.4, radius=6.0))
        cls.atoms = (Atom("Xx", np.array([0.2, -0.3, 0.1])),)

    def test_a_spinor_of_definite_j_has_the_energy_of_its_projectors_only(self) -> None:
        projectors = build_projector_spin_orbit(self.grid, self.atoms, {"Xx": self.potential}, self.specification())
        self.assertEqual(len(projectors), 1)
        atom = projectors[0]
        channels = spin_orbit_channels(self.potential)
        relative = self.grid.coordinates - self.atoms[0].position
        radius = np.linalg.norm(relative, axis=1)
        starts = np.cumsum([0] + [2 * c.angular_momentum + 1 for c in channels])
        for l in (1, 2):
            f = radius**l * np.exp(-0.45 * radius**2)
            harmonics = complex_spherical_harmonics(l, relative)
            members = [n for n, c in enumerate(channels) if c.angular_momentum == l]
            for upper in (True, False):
                j = l + 0.5 if upper else l - 0.5
                for mj in np.arange(-j, j + 1.0):
                    vector = _spinor_vector(l, upper, float(mj))
                    width = 2 * l + 1
                    spinor = [
                        sum(vector[s * width + m] * f * harmonics[:, m] for m in range(width)) for s in range(2)
                    ]
                    # the energy in the whole operator: scalar part (all j, weights w) + V_LS
                    scalar_energy = 0.0
                    expected = 0.0
                    for n in members:
                        overlaps = [atom.projectors[:, starts[n] : starts[n + 1]].conj().T @ s[atom.support_rows] for s in spinor]
                        weight = j_weight(l, channels[n].total_angular_momentum)
                        norm = sum(np.sum(np.abs(o) ** 2) for o in overlaps)
                        scalar_energy += channels[n].sign * weight * norm
                        if np.isclose(channels[n].total_angular_momentum, j):
                            expected += channels[n].sign * norm
                    up = np.asarray(spinor[0], dtype=complex)[:, None]
                    down = np.asarray(spinor[1], dtype=complex)[:, None]
                    energy_ls = np.sum(spin_orbit_matrix(projectors, up, down))
                    self.assertGreater(abs(expected), 1e-3)
                    self.assertAlmostEqual(scalar_energy + energy_ls, expected, delta=1e-10 * (1.0 + abs(expected)))

    def scalar_apply(self, grid, atoms, specification, vectors, lattice=None, k_point=None, order=1):
        """The scalar projectors of l >= 1 applied to ``vectors`` (``sum sign |p><p|``)."""

        potentials = {"Xx": self.potential}
        if order > 1:
            operator = build_double_grid_projectors(grid, atoms, potentials, specification, lattice, k_point, order=order)
        else:
            operator = build_nonlocal_projectors(grid, atoms, potentials, specification, lattice, k_point=k_point)
        keep = [i for i, label in enumerate(operator.labels) if label[1] >= 1]
        columns = operator.projectors.tocsc()[:, keep]
        return columns @ (operator.signs[keep][:, None] * (columns.conj().T @ vectors))

    def generated_apply(self, grid, atoms, specification, vectors, lattice=None, k_point=None):
        """The same from the columns of the spin-orbit builder: ``sum s w |phi_m><phi_m|`` over the complex harmonics."""

        total = np.zeros(vectors.shape, dtype=complex)
        projectors = build_projector_spin_orbit(grid, atoms, {"Xx": self.potential}, specification, lattice, k_point)
        channels = spin_orbit_channels(self.potential)
        for atom in projectors:
            start = 0
            block_of = atom.projectors.conj().T @ vectors[atom.support_rows]
            for channel in channels:
                width = 2 * channel.angular_momentum + 1
                weight = j_weight(channel.angular_momentum, channel.total_angular_momentum)
                total[atom.support_rows] += channel.sign * weight * (
                    atom.projectors[:, start : start + width] @ block_of[start : start + width]
                )
                start += width
        return total

    def compare(self, grid, atoms, specification, lattice=None, k_point=None, order=1) -> None:
        rng = np.random.default_rng(11)
        vectors = rng.normal(size=(grid.size, 3)) + 1j * rng.normal(size=(grid.size, 3))
        np.testing.assert_allclose(
            self.generated_apply(grid, atoms, specification, vectors, lattice, k_point),
            self.scalar_apply(grid, atoms, specification, vectors, lattice, k_point, order),
            atol=1e-10,
            rtol=1e-10,
        )

    def test_the_columns_sum_to_the_scalar_projectors_of_the_cluster(self) -> None:
        for spline in (False, True):
            specification = self.specification(spline=spline)
            with self.subTest(spline=spline):
                self.compare(self.grid, self.atoms, specification)

    def test_the_columns_sum_to_the_scalar_projectors_on_the_double_grid(self) -> None:
        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.0, double_grid_order=2))
        specification = self.specification()
        atoms = (Atom("Xx", np.array([0.2, -0.3, 0.1])),)
        self.compare(grid, atoms, specification, order=2)

    def test_the_columns_sum_to_the_scalar_projectors_of_a_periodic_cell_with_a_k_point(self) -> None:
        cell = PeriodicCell(np.diag([6.0, 6.0, 6.5]))
        grid = build_periodic_grid(cell, PeriodicGridSettings(spacing=0.5, expansion_order=6))
        atoms = (Atom("Xx", np.array([0.7, 1.1, 0.4])), Atom("Xx", np.array([3.1, 2.2, 3.7])))
        specification = self.specification()
        k_point = np.array([0.21, -0.13, 0.08])
        self.compare(grid, atoms, specification, cell.lattice_vectors, k_point)

    def test_the_old_builders_refuse_or_skip_the_species(self) -> None:
        specification = self.specification()
        with self.assertRaisesRegex(NotImplementedError, "fully relativistic UPF"):
            build_spin_orbit_projectors(self.grid, self.atoms, {"Xx": self.potential}, specification)
        self.assertEqual(
            build_spin_orbit_projectors(self.grid, self.atoms, {"Xx": self.potential}, specification, skip_projector_potentials=True),
            [],
        )
        # a species without SO_PSP gives no columns
        self.assertEqual(
            build_projector_spin_orbit(self.grid, self.atoms, {"Xx": self.potential}, self.specification(spin_orbit=False)), []
        )

    def test_the_perturbative_correction_splits_the_shells_by_the_difference_of_the_two_j(self) -> None:
        """Three p-like and five d-like states, in both spin channels: levels at ``eps +- (2l+1)/2 * ...`` with
        ``Delta = sum_{k in j+} s B_k^2 - sum_{k in j-} s B_k^2`` between the j = l+1/2 and the j = l-1/2 levels."""

        projectors = build_projector_spin_orbit(self.grid, self.atoms, {"Xx": self.potential}, self.specification())
        atom = projectors[0]
        channels = spin_orbit_channels(self.potential)
        starts = np.cumsum([0] + [2 * c.angular_momentum + 1 for c in channels])
        relative = self.grid.coordinates - self.atoms[0].position
        radius = np.linalg.norm(relative, axis=1)
        for l in (1, 2):
            f = radius**l * np.exp(-0.45 * radius**2)
            harmonics = complex_spherical_harmonics(l, relative)
            states = np.column_stack([f * harmonics[:, m] for m in range(2 * l + 1)])
            states = states / np.linalg.norm(states, axis=0)
            members = [n for n, c in enumerate(channels) if c.angular_momentum == l]
            # B_k^2 per state: the same for every m (the projector is spherical), averaged over the shell
            def sum_of(j_upper: bool) -> float:
                total = 0.0
                for n in members:
                    if (channels[n].total_angular_momentum > l) == j_upper:
                        block = atom.projectors[:, starts[n] : starts[n + 1]]
                        overlaps = block.conj().T @ states[atom.support_rows]
                        total += channels[n].sign * np.mean(np.diag(np.abs(overlaps) ** 2))
                return total
            expected = sum_of(True) - sum_of(False)
            self.assertGreater(abs(expected), 1e-4)
            width = 2 * l + 1
            result = SimpleNamespace(
                eigenvalues_up=np.zeros(width),
                eigenvalues_down=np.zeros(width),
                wavefunctions_up=states,
                wavefunctions_down=states,
            )
            soc = perturbative_spin_orbit_correction(self.grid, result, self.atoms, {"Xx": self.potential}, self.specification())
            values = np.sort(soc.eigenvalues)
            low, high = values[: 2 * l], values[2 * l :]
            # the states are not exact eigenfunctions of the cluster (cubic grid): the shells are split by a small
            # anisotropy; the means over each j carry the splitting
            self.assertAlmostEqual(np.mean(high) - np.mean(low), expected, delta=2e-2 * abs(expected) + 1e-6)
            # trace: the spin-orbit term of the whole shell vanishes
            self.assertAlmostEqual(np.sum(values), 0.0, delta=1e-8 * (1 + abs(expected)))


class SelfConsistentOperatorTests(_FullyRelativisticSetup):
    """The matrix-free ``H_SO psi`` of the spinor Hamiltonians (Hamiltonian/spinor_operator.apply_spin_orbit)."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.potential = load_pseudopotentials(cls.specification(), xc_functional="pbe")["Xx"]
        cls.grid = build_cluster_grid(GridSettings(spacing=0.4, radius=6.0))
        cls.atoms = (Atom("Xx", np.array([0.2, -0.3, 0.1])), Atom("Xx", np.array([1.9, 0.6, -0.8])))

    def projectors(self):
        return build_spin_orbit_projectors(
            self.grid, self.atoms, {"Xx": self.potential}, self.specification(), include_projector_potentials=True
        )

    def test_the_builder_includes_the_species_only_on_request(self) -> None:
        projectors = self.projectors()
        self.assertEqual([type(p) for p in projectors], [AtomProjectorSpinOrbit] * 2)
        self.assertEqual([p.atom_index for p in projectors], [0, 1])
        with self.assertRaises(NotImplementedError):
            build_spin_orbit_projectors(self.grid, self.atoms, {"Xx": self.potential}, self.specification())

    def test_the_operator_is_the_matrix_of_the_perturbative_correction(self) -> None:
        from parsec_python.Hamiltonian.spinor_operator import apply_spin_orbit

        projectors = self.projectors()
        rng = np.random.default_rng(5)
        size = self.grid.size
        states = rng.normal(size=(size, 3)) + 1j * rng.normal(size=(size, 3))
        up = np.vstack([states, np.zeros_like(states)])
        down = np.vstack([np.zeros_like(states), states])
        basis = np.hstack([up, down])
        applied = apply_spin_orbit(projectors, basis)
        matrix = basis.conj().T @ applied
        np.testing.assert_allclose(matrix, spin_orbit_matrix(projectors, states, states), atol=1e-9)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-9)
        # linear and Hermitian on arbitrary spinors
        other = rng.normal(size=(2 * size, 2)) + 1j * rng.normal(size=(2 * size, 2))
        np.testing.assert_allclose(
            other.conj().T @ apply_spin_orbit(projectors, basis[:, :2]),
            apply_spin_orbit(projectors, other).conj().T @ basis[:, :2],
            atol=1e-9,
        )

    def test_the_spinor_hamiltonian_with_the_species_is_hermitian(self) -> None:
        from scipy.sparse import identity

        from parsec_python.Hamiltonian.spinor_operator import SpinorKohnShamHamiltonian
        from parsec_python.V_ion import NonlocalProjectorOperator
        import scipy.sparse as sp

        size = self.grid.size
        scalar = NonlocalProjectorOperator(projectors=sp.csc_matrix((size, 0)), signs=np.zeros(0), labels=())
        hamiltonian = SpinorKohnShamHamiltonian(
            negative_laplacian=identity(size, format="csr"),
            effective_potential=np.linspace(-1.0, 0.5, size),
            nonlocal_operator=scalar,
            soc_projectors=tuple(self.projectors()),
        )
        rng = np.random.default_rng(8)
        a = rng.normal(size=(2 * size, 2)) + 1j * rng.normal(size=(2 * size, 2))
        b = rng.normal(size=(2 * size, 2)) + 1j * rng.normal(size=(2 * size, 2))
        np.testing.assert_allclose(a.conj().T @ hamiltonian.apply(b), (b.conj().T @ hamiltonian.apply(a)).conj().T, atol=1e-8)

    def test_the_force_builders_refuse_the_species(self) -> None:
        from parsec_python.Forces.spin_orbit import build_spin_orbit_projector_gradients

        with self.assertRaisesRegex(NotImplementedError, "spin-orbit force"):
            build_spin_orbit_projector_gradients(
                self.grid, self.atoms, {"Xx": self.potential}, self.specification(), self.projectors()
            )


class ForceTests(_FullyRelativisticSetup):
    """The spin-orbit force of fixed spinors is the derivative of their energy ``sum f <psi|V_LS|psi>``."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.potential = load_pseudopotentials(cls.specification(), xc_functional="pbe")["Xx"]

    def energy(self, grid, atoms, specification, spinors, occupations, lattice=None, k_point=None) -> float:
        from parsec_python.Hamiltonian.spinor_operator import apply_spin_orbit

        projectors = build_spin_orbit_projectors(
            grid, atoms, {"Xx": self.potential}, specification, lattice, k_point, include_projector_potentials=True
        )
        applied = apply_spin_orbit(projectors, spinors)
        return float(np.sum(occupations * np.real(np.sum(np.conj(spinors) * applied, axis=0))))

    def check(self, grid, atoms, specification, lattice=None, k_point=None, step=1.0e-3) -> None:
        from parsec_python.Forces.spin_orbit import build_spin_orbit_force_operator, spin_orbit_forces

        rng = np.random.default_rng(4)
        spinors = rng.normal(size=(2 * grid.size, 3)) + 1j * rng.normal(size=(2 * grid.size, 3))
        spinors /= np.linalg.norm(spinors, axis=0)
        occupations = np.array([1.0, 0.6, 0.2])
        projectors = build_spin_orbit_projectors(
            grid, atoms, {"Xx": self.potential}, specification, lattice, k_point, include_projector_potentials=True
        )
        operator = build_spin_orbit_force_operator(
            grid, atoms, {"Xx": self.potential}, specification, projectors, lattice, k_point
        )
        forces = spin_orbit_forces(operator, spinors, occupations, len(atoms))
        self.assertGreater(np.abs(forces).max(), 1e-4)
        for index in range(len(atoms)):
            for axis in range(3):
                shift = np.zeros(3)
                shift[axis] = step
                plus = tuple(Atom(a.symbol, a.position + (shift if i == index else 0.0)) for i, a in enumerate(atoms))
                minus = tuple(Atom(a.symbol, a.position - (shift if i == index else 0.0)) for i, a in enumerate(atoms))
                numerical = -(
                    self.energy(grid, plus, specification, spinors, occupations, lattice, k_point)
                    - self.energy(grid, minus, specification, spinors, occupations, lattice, k_point)
                ) / (2.0 * step)
                self.assertAlmostEqual(forces[index, axis], numerical, delta=2e-3 * abs(numerical) + 2e-6)

    def test_forces_of_an_isolated_cluster(self) -> None:
        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.0))
        atoms = (Atom("Xx", np.array([0.3, -0.2, 0.1])), Atom("Xx", np.array([1.8, 0.7, -0.6])))
        for spline in (False, True):
            with self.subTest(spline=spline):
                self.check(grid, atoms, self.specification(spline=spline))

    def test_forces_of_a_periodic_cell_with_a_k_point(self) -> None:
        cell = PeriodicCell(np.diag([6.0, 6.0, 6.5]))
        grid = build_periodic_grid(cell, PeriodicGridSettings(spacing=0.5, expansion_order=6))
        atoms = (Atom("Xx", np.array([0.7, 1.1, 0.4])), Atom("Xx", np.array([3.1, 2.2, 3.7])))
        self.check(grid, atoms, self.specification(spline=True), cell.lattice_vectors, np.array([0.21, -0.13, 0.08]))

    def test_forces_on_the_double_grid(self) -> None:
        # the cluster and a periodic cell with a k-point; the columns sum the fine samples of each coarse point
        atoms = (Atom("Xx", np.array([0.3, -0.2, 0.1])), Atom("Xx", np.array([1.8, 0.7, -0.6])))
        grid = build_cluster_grid(GridSettings(spacing=0.4, radius=5.0, double_grid_order=2))
        for spline in (False, True):
            with self.subTest(spline=spline):
                self.check(grid, atoms, self.specification(spline=spline))
        cell = PeriodicCell(np.diag([6.0, 6.0, 6.5]))
        grid = build_periodic_grid(cell, PeriodicGridSettings(spacing=0.5, expansion_order=6, double_grid_order=2))
        atoms = (Atom("Xx", np.array([0.7, 1.1, 0.4])), Atom("Xx", np.array([3.1, 2.2, 3.7])))
        self.check(grid, atoms, self.specification(spline=True), cell.lattice_vectors, np.array([0.21, -0.13, 0.08]))


class MixedSpeciesTests(unittest.TestCase):
    def test_a_species_without_spin_orbit_projectors_is_left_to_the_old_builder(self) -> None:
        # a scalar UPF species with SO_PSP is refused by the loader
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Xx.upf"
            path.write_text(_upf_text(spin_orbit=False, element="Xx"), encoding="utf-8")
            specification = {"Xx": SpeciesPotential(path, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True)}
            with self.assertRaisesRegex(ValueError, "does not contain spin-orbit"):
                load_pseudopotentials(specification, xc_functional="pbe")


if __name__ == "__main__":
    unittest.main()
