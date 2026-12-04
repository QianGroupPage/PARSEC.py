"""The symmetry sectors of the orbitals on the CPU backends (``PARSEC_CPU_SECTORS``, ``Eigensolvers/host_sectors.py``).

Runs on any machine (the SciPy backend, and the native one where the extension is built): small clusters in their
sectors against the full grid of ``PARSEC_CPU_SECTORS=off`` at tight criteria, energies, levels, forces, a spin
triplet, the switch and the inputs it leaves on the full grid.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from parsec_python.Input import parse_parsec_input
from parsec_python.acceleration import driver
from parsec_python.acceleration.backends.native import native_available

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"

_COMMON = """Boundary_Sphere_Radius: {radius}
Grid_Spacing: {spacing}
Coordinate_Unit: Cartesian_Bohr
Max_Iter: 300
Convergence_Criterion: 1.0e-10
Correlation_Type: ca
"""

METHANE = _COMMON + """States_Num: 8
Eigensolver: chebff
Atom_Types_Num: 2
Atom_Type: C
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.0
end Atom_Coord
Atom_Type: H
Local_Component: s
begin Atom_Coord
  1.27 1.27 1.27
  1.27 -1.27 -1.27
  -1.27 1.27 -1.27
  -1.27 -1.27 1.27
end Atom_Coord
"""

WATER = _COMMON + """States_Num: 8
Eigensolver: chebdav
Atom_Types_Num: 2
Atom_Type: O
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.05
end Atom_Coord
Atom_Type: H
Local_Component: s
begin Atom_Coord
  1.48 0.0 1.12
  -1.48 0.0 1.12
end Atom_Coord
"""

OXYGEN_TRIPLET = _COMMON + """States_Num: 12
Eigensolver: chebff
Spin_Polarization: .true.
Atom_Types_Num: 1
Atom_Type: O
Local_Component: p
begin Atom_Coord
  0.0 0.0 1.1414
  0.0 0.0 -1.1414
end Atom_Coord
"""

_POTENTIALS = {
    "C": "spin_ca_C_POTRE.DAT",
    "H": "spin_ca_H_POTRE.DAT",
    "O": "spin_ca_O_POTRE.DAT",
    "Ag": "Ag_POTRE.DAT",
}


def _backends() -> tuple[str, ...]:
    return ("scipy", "native") if native_available() else ("scipy",)


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import cpu_sectors_setting

        for value, expected in (("", "auto"), ("auto", "auto"), (" OFF ", "off"), ("off", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": value}):
                self.assertEqual(cpu_sectors_setting(), expected)
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "on"}), self.assertRaises(ValueError):
            cpu_sectors_setting()

    def test_blas_threads_of_the_sector_solves(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import (
            SECTOR_BLAS_ENTRIES,
            sector_blas_threads,
            sector_blas_threads_setting,
        )

        for value, expected in (("", "auto"), ("auto", "auto"), ("keep", "keep"), ("4", 4)):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTOR_BLAS_THREADS": value}):
                self.assertEqual(sector_blas_threads_setting(), expected)
        for value in ("0", "-2", "all"):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTOR_BLAS_THREADS": value}), self.assertRaises(ValueError):
                sector_blas_threads_setting()
        # one thread for a small sector, one more per share of the entries, at most what the library had
        self.assertEqual(sector_blas_threads(30_000, 10, "auto", 64), 1)
        self.assertEqual(sector_blas_threads(SECTOR_BLAS_ENTRIES, 3, "auto", 64), 10)
        self.assertEqual(sector_blas_threads(SECTOR_BLAS_ENTRIES, 100, "auto", 64), 64)
        self.assertEqual(sector_blas_threads(10, 1, 6, 64), 6)
        self.assertEqual(sector_blas_threads(10, 1, "keep", 48), 48)

    def test_a_cell_in_the_host_sectors_leaves_the_floors_of_the_gpu(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import host_cell_any_size

        plain = SimpleNamespace(scf=SimpleNamespace(), pseudopotentials={})
        clean = {"PARSEC_CPU_SECTORS": "auto", "PARSEC_DEVICE": "cpu"}
        with mock.patch.dict(os.environ, clean):
            for name in ("PARSEC_PERIODIC_SECTOR_FLOOR", "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"):
                os.environ.pop(name, None)
            self.assertTrue(host_cell_any_size(plain, "scipy", None))
            self.assertFalse(host_cell_any_size(plain, "scipy", object()))
            for name, value in (("PARSEC_PERIODIC_SECTOR_FLOOR", "1000"), ("PARSEC_PERIODIC_SPIN_SECTOR_FLOOR", "off"),
                                ("PARSEC_CPU_SECTORS", "off")):
                with self.subTest(name=name), mock.patch.dict(os.environ, {name: value}):
                    self.assertFalse(host_cell_any_size(plain, "scipy", None))

    def test_inputs_the_host_sectors_leave_on_the_full_grid(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import host_sector_refusal

        plain = SimpleNamespace(scf=SimpleNamespace(), pseudopotentials={})
        hubbard = {"Fe": SimpleNamespace(has_hubbard=True)}
        meta = SimpleNamespace(is_meta_gga=True)
        hybrid = SimpleNamespace(is_hybrid=True)
        clean = {"PARSEC_CPU_SECTORS": "auto", "PARSEC_CPU_LDAU_SECTORS": "auto", "PARSEC_CPU_META_GGA_SECTORS": "auto",
                 "PARSEC_CPU_HYBRID_SECTORS": "auto"}
        with mock.patch.dict(os.environ, clean):
            self.assertIsNone(host_sector_refusal(plain))
            self.assertIn("MPI", host_sector_refusal(plain, mpi_context=object()))
            # LDA+U, a meta-GGA and a hybrid take the sectors (Hamiltonian/host_sector_terms.py, SCF/host_hybrid.py),
            # not LDA+U with either
            self.assertIsNone(host_sector_refusal(SimpleNamespace(scf=meta, pseudopotentials={})))
            self.assertIsNone(host_sector_refusal(SimpleNamespace(scf=SimpleNamespace(), pseudopotentials=hubbard)))
            self.assertIsNone(host_sector_refusal(SimpleNamespace(scf=hybrid, pseudopotentials={})))
            for problem, word in (
                (SimpleNamespace(scf=hybrid, pseudopotentials={}, periodic_cell=1), "hybrid functional of a periodic cell"),
                (SimpleNamespace(scf=meta, pseudopotentials=hubbard), "LDA+U with a meta-GGA"),
                (SimpleNamespace(scf=hybrid, pseudopotentials=hubbard), "hybrid functional with LDA+U"),
                (SimpleNamespace(scf=SimpleNamespace(self_consistent_spin_orbit=True), pseudopotentials={}),
                 "spin-orbit"),
                (SimpleNamespace(scf=SimpleNamespace(noncollinear=True), pseudopotentials={}), "non-collinear"),
            ):
                with self.subTest(word=word):
                    self.assertIn(word, host_sector_refusal(problem))
        # the parity classes of the host Fock loop: checked with the others in every preparation
        with mock.patch.dict(os.environ, {**clean, "PARSEC_CPU_EXCHANGE_PARITY": "on"}), self.assertRaises(ValueError):
            host_sector_refusal(plain)
        for name, problem in (
            ("PARSEC_CPU_LDAU_SECTORS", SimpleNamespace(scf=SimpleNamespace(), pseudopotentials=hubbard)),
            ("PARSEC_CPU_META_GGA_SECTORS", SimpleNamespace(scf=meta, pseudopotentials={})),
            ("PARSEC_CPU_HYBRID_SECTORS", SimpleNamespace(scf=hybrid, pseudopotentials={})),
        ):
            with self.subTest(name=name), mock.patch.dict(os.environ, {**clean, name: "off"}):
                self.assertIn(f"{name}=off", host_sector_refusal(problem))
                self.assertIsNone(host_sector_refusal(plain))
            with self.subTest(name=name, value="on"), mock.patch.dict(os.environ, {**clean, name: "on"}):
                with self.assertRaises(ValueError):
                    host_sector_refusal(plain)
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "off"}):
            self.assertIn("PARSEC_CPU_SECTORS=off", host_sector_refusal(plain))


class HostTermTests(unittest.TestCase):
    """The terms of the host sectors (``Hamiltonian/host_sector_terms.py``) against the full-grid terms."""

    def test_row_blocks_give_the_product_to_the_bit(self) -> None:
        import scipy.sparse as sp

        from parsec_python.acceleration.Hamiltonian import host_sector_terms
        from parsec_python.acceleration.Hamiltonian.host_sector_terms import RowParts

        rng = np.random.default_rng(3)
        matrix = sp.random(900, 700, density=0.03, format="csr", random_state=rng)
        block = rng.standard_normal((700, 7))
        whole = matrix @ block
        with mock.patch.object(host_sector_terms, "PARALLEL_PRODUCT_ENTRIES", 1):
            for threads in (1, 3, 8):
                with self.subTest(threads=threads):
                    np.testing.assert_array_equal(RowParts(matrix, threads) @ block, whole)
            np.testing.assert_array_equal(RowParts(matrix, 4) @ block[:, 0], whole[:, 0])

    def test_bound_attributes_of_the_sector_and_full_grid_operators(self) -> None:
        # the operator of a sector with an orbital term carries its Gershgorin margin, the operator without it and the
        # row sums of the bound (the start vector of the targeted Lanczos bound); the full-grid operator of a host
        # Fock loop carries what the bound Hamiltonian's own operator carries
        import scipy.sparse as sp
        from scipy.sparse.linalg import LinearOperator

        from parsec_python.acceleration.Eigensolvers.host_sectors import _sector_operator
        from parsec_python.acceleration.SCF.host_hybrid import HostExchangeHamiltonian

        class Backend:
            shape = (4, 4)

            def apply(self, vectors):
                return 2.0 * np.asarray(vectors)

        class Term:
            def __init__(self, margin, start):
                self.spectral_margin = margin
                self.spectral_start_vector = start

            def apply(self, vectors):
                return np.asarray(vectors)

        start = np.arange(4, dtype=float)
        operator = _sector_operator(Backend(), [Term(3.0, start)])
        self.assertEqual(operator.spectral_margin, 3.0)
        np.testing.assert_array_equal(operator.spectral_start_vector, start)
        np.testing.assert_array_equal(operator.without_orbital_term() @ np.ones(4), 2.0 * np.ones(4))
        np.testing.assert_array_equal(operator @ np.ones(4), 3.0 * np.ones(4))
        plain = _sector_operator(Backend(), [Term(0.0, None)])
        self.assertFalse(hasattr(plain, "spectral_start_vector") or hasattr(plain, "spectral_margin"))

        class Bound:
            shape = (4, 4)

            def __init__(self, margin=None):
                self.margin = margin

            def apply(self, vectors):
                return np.asarray(vectors)

            def without_orbital_term(self):
                return Bound()

            def as_linear_operator(self):
                inner = LinearOperator(self.shape, matvec=self.apply, matmat=self.apply, dtype=float)
                if self.margin is not None:
                    inner.spectral_margin = self.margin
                    inner.spectral_start_vector = start
                return inner

        class Exchange:
            def apply(self, vectors):
                return -np.asarray(vectors)

            def as_sparse(self):
                return -sp.identity(4, format="csr")

        carried = HostExchangeHamiltonian(Bound(5.0), Exchange()).as_linear_operator()
        self.assertEqual(carried.spectral_margin, 5.0)
        np.testing.assert_array_equal(carried.spectral_start_vector, start)
        self.assertFalse(hasattr(carried.without_orbital_term(), "spectral_margin"))
        bare = HostExchangeHamiltonian(Bound(), Exchange()).as_linear_operator()
        self.assertFalse(hasattr(bare, "spectral_margin") or hasattr(bare, "spectral_start_vector"))
        np.testing.assert_array_equal(bare @ np.ones(4), np.zeros(4))

    def test_parity_classes_of_the_pair_solver(self) -> None:
        # the pair densities of a cluster in the parity classes of the Kronecker box: the potentials of the whole box to
        # round-off, for densities of one class (one octant solve each) and of none
        from parsec_python.Grid import build_cluster_grid
        from parsec_python.Hartree.kronecker import KroneckerPoisson
        from parsec_python.acceleration.SCF.host_hybrid import ParityPairPoisson, parity_pair_solver
        from parsec_python.models import GridSettings

        for shift in ((0.5, 0.5, 0.5), (0.0, 0.0, 0.0)):
            with self.subTest(shift=shift):
                grid = build_cluster_grid(GridSettings(spacing=0.6, radius=4.0, expansion_order=8, shift=shift))
                solver = KroneckerPoisson(grid, kernel="coulomb", omega=None, multipole_order=6)
                parity = parity_pair_solver(solver)
                self.assertIsInstance(parity, ParityPairPoisson)
                rng = np.random.default_rng(5)
                coordinates = np.asarray(grid.coordinates)
                envelope = np.exp(-0.3 * np.sum(coordinates**2, axis=1))
                odd = envelope * coordinates[:, 0] * coordinates[:, 2]  # odd in x and z
                mixed = envelope * (1.0 + coordinates[:, 1] + rng.standard_normal(grid.size) * 0.1)
                densities = np.column_stack([envelope, odd, mixed])
                expected = solver.solve_batch(densities)
                found = parity.solve_batch(densities)
                np.testing.assert_allclose(found, expected, rtol=0, atol=1e-11 * np.max(np.abs(expected)))
                parity.class_solves = 0
                parity.solve_batch(densities[:, :2])
                self.assertEqual(parity.class_solves, 2)  # one class each
                np.testing.assert_allclose(parity(densities[:, 1]), expected[:, 1], rtol=0,
                                           atol=1e-11 * np.max(np.abs(expected)))

    def test_kinetic_term_of_the_sectors_is_that_of_the_full_grid(self) -> None:
        # U^T H_tau U with the orbital form, Gershgorin's bound and the sums of tau and g, abelian and weighted sectors
        from parsec_python.V_xc.meta_gga import KineticPotentialOperator, grid_gradient
        from parsec_python.acceleration.Hamiltonian.host_sector_terms import HostKineticTerm
        from parsec_python.acceleration.Hamiltonian.meta_gga_device import (
            derivative_directions,
            sector_derivatives,
            target_orbit_indices,
            weighted_sectors,
        )
        from parsec_python.acceleration.tests.test_meta_gga_device import _cases, _group_fields, _weighted_cases

        cases = [(label, grid, decomposition, None) for label, grid, decomposition in _cases()]
        cases += [(label, grid, decomposition, positions) for label, grid, decomposition, positions, _ in
                  _weighted_cases()]
        rng = np.random.default_rng(11)
        for label, grid, decomposition, positions in cases[::2]:
            with self.subTest(label):
                reduction = decomposition.reduction
                rows = np.asarray(reduction.representative_rows)
                if positions is None:
                    vtau = (0.2 + rng.random(decomposition.wedge_size))[reduction.full_to_wedge]
                    full = KineticPotentialOperator(grid_gradient(grid), vtau)
                    flux = None
                else:
                    vtau, flux = _group_fields(grid, positions)
                    flux = 0.4 * flux
                    full = KineticPotentialOperator(grid_gradient(grid), vtau, gradient_flux=flux)
                directions = np.eye(3) if weighted_sectors(decomposition) else derivative_directions(reduction)[0]
                for representation, pieces in sector_derivatives(grid, decomposition).items():
                    source = decomposition.sector_orbit_indices(representation)
                    orbits = [target_orbit_indices(decomposition, piece.target) for piece in pieces]
                    term = HostKineticTerm(pieces, orbits, source_orbits=source, threads=3)
                    term.bind(vtau[rows], None if flux is None else list(directions.T @ flux[:, rows]))
                    block = rng.standard_normal((source.size, 3))
                    expanded = np.column_stack([decomposition.expand_vector(column, representation) for column in block.T])
                    expected = np.column_stack(
                        [decomposition.reduce_vector(column, representation) for column in full.apply(expanded).T]
                    )
                    np.testing.assert_allclose(term.apply(block), expected, rtol=0,
                                               atol=1e-11 * np.max(np.abs(expected)))
                    np.testing.assert_allclose(term.apply(block[:, 0]), expected[:, 0], rtol=0,
                                               atol=1e-11 * np.max(np.abs(expected)))
                    if source.size <= 400:
                        dense = term.apply(np.eye(source.size))
                        self.assertGreaterEqual(term.spectral_margin,
                                                np.max(np.abs(np.linalg.eigvalsh(0.5 * (dense + dense.T)))) - 1e-10)
                    weights = np.array([1.0, 0.4, 0.0])
                    sums = term.kinetic_sums(block, weights)
                    for piece, values in zip(pieces, sums):
                        np.testing.assert_allclose(values, ((piece.matrix @ block) ** 2) @ weights, rtol=0,
                                                   atol=1e-12 * max(1.0, float(np.max(np.abs(values)))))


#: An Ag dimer with LDA+U (U = 4 eV), its axis z: the weighted sectors of D4h (subgroup of 8), one atom moved off the
#: centre (C4v, subgroup of 4) where forces are compared.
SILVER_DIMER = """Boundary_Sphere_Radius: {radius}
Grid_Spacing: {spacing}
Coordinate_Unit: Cartesian_Bohr
Max_Iter: 300
Convergence_Criterion: 1.0e-10
Correlation_Type: ca
States_Num: 16
Fermi_Temp: 1000.0
Eigensolver: chebff
Mixing_Param: 0.2
Atom_Types_Num: 1
Atom_Type: Ag
Local_Component: s
ldaplusu_u 4.0 eV
begin Atom_Coord
  0.0 0.0 {first}
  0.0 0.0 2.45
end Atom_Coord
"""

#: Water with SCAN (the orbital form of the density gradient) in the abelian sectors of C2v.
SCAN_WATER = WATER.replace("Correlation_Type: ca", "Correlation_Type: scan")
#: Methane with SCAN in the weighted sectors of Td.
SCAN_METHANE = METHANE.replace("Correlation_Type: ca", "Correlation_Type: scan")
#: Water and the O2 triplet with PBE0 (the exchange of the reference path, its blocks in the host sectors).
_PBE0 = "Correlation_Type: pbe0\nExx_Tolerance: 1e-10 Ry"
PBE0_WATER = WATER.replace("Correlation_Type: ca", _PBE0)
PBE0_METHANE = METHANE.replace("Correlation_Type: ca", _PBE0)
PBE0_OXYGEN = OXYGEN_TRIPLET.replace("Correlation_Type: ca", _PBE0)


_SI8_CELL = """Boundary_Conditions: bulk
begin Cell_Shape
   10.26  10.26  10.26
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.45
Expansion_Order: 12
States_Num: 24
Correlation_Type: ca
Atom_Types_Num: 1
Atom_Type: Si
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.07
  0.0 5.13 5.13
  5.13 0.0 5.13
  5.13 5.13 0.0
  2.565 2.565 2.565
  2.565 7.695 7.695
  7.695 2.565 7.695
  7.695 7.695 2.565
end Atom_Coord
"""

_H_CELL = """Boundary_Conditions: bulk
begin Cell_Shape
   6.0  6.0  6.0
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.4
Expansion_Order: 8
States_Num: 4
Correlation_Type: ca
Atom_Types_Num: 1
Atom_Type: H
Local_Component: s
begin Atom_Coord
  3.0 3.0 3.0
end Atom_Coord
"""


class HostCellFloorTests(unittest.TestCase):
    """The floor of a Gamma cell in the host sectors (2^15 grid points x states, not the 2^24 of the GPU route)."""

    def _details(self, text: str, potential: str, symbol: str) -> dict:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "parsec.in"
        path.write_text(text)
        shutil.copyfile(DATA / potential, Path(directory.name) / f"{symbol}_POTRE.DAT")
        problem = parse_parsec_input(path).problem
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "auto", "PARSEC_DEVICE": "cpu"}):
            for name in ("PARSEC_PERIODIC_SECTOR_FLOOR", "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"):
                os.environ.pop(name, None)
            return dict(driver.prepare_single_point(problem, backend="scipy").backend_info.details)

    def test_si8_takes_its_sectors_and_an_h_atom_keeps_the_full_grid(self) -> None:
        # Si8 (10,648 x 24) is below the floor of the GPU route and above that of the host
        self.assertIn("CPU (host)", self._details(_SI8_CELL, "Si_POTRE.DAT", "Si")["orbital_symmetry"])
        # an H atom in a cube of 6 bohr (2,744 x 4): below the floor of the host
        details = self._details(_H_CELL, "H_POTRE.DAT", "H")
        self.assertIn("full grid", details["orbital_symmetry"])
        self.assertIn("on a CPU backend", details["symmetry_detection"])


class HostSectorSCFTests(unittest.TestCase):
    """Sectors against the full grid of the same CPU backend, SCF to 1e-10 Ry."""

    def _problem(self, template: str, symbols, *, radius=6.0, spacing=0.5, **values):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "parsec.in"
        path.write_text(template.format(radius=radius, spacing=spacing, **values))
        for symbol in symbols:
            shutil.copyfile(DATA / _POTENTIALS[symbol], Path(directory.name) / f"{symbol}_POTRE.DAT")
        return parse_parsec_input(path).problem

    def _solve(self, problem, backend: str, setting: str, *, forces: bool = False):
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": setting, "PARSEC_DEVICE": "cpu"}):
            system = driver.prepare_single_point(problem, backend=backend)
            details = dict(system.backend_info.details)
            result = driver.run_scf(system)
            force_table = driver.compute_forces(system, result) if forces else None
        return system, details, result, force_table

    def _compare(self, problem, *, forces: bool = False, sectors_expected: int = 2, stall: float | None = None) -> None:
        # (``stall``: the full grid's loop may end at its iteration limit with a weighted residual below this, the
        # energy converged: SCAN at 1e-10 Ry)
        for backend in _backends():
            with self.subTest(backend=backend):
                system, details, sectors, sector_forces = self._solve(problem, backend, "auto", forces=forces)
                self.assertIn("CPU (host)", details["orbital_symmetry"])
                solver = system.backend.symmetry_eigensolver
                self.assertGreaterEqual(solver.representation_count, sectors_expected)
                _, off_details, full, full_forces = self._solve(problem, backend, "off", forces=forces)
                self.assertIn("PARSEC_CPU_SECTORS=off", off_details["orbital_symmetry"])
                self.assertTrue(sectors.converged)
                if stall is None or full.converged:
                    self.assertTrue(full.converged)
                else:
                    self.assertLess(float(full.history[-1].weighted_residual), stall)
                self.assertAlmostEqual(sectors.energies.total, full.energies.total, delta=1.0e-8)
                occupied = np.flatnonzero(np.asarray(full.occupations) > 1.0e-6)
                np.testing.assert_allclose(
                    np.asarray(sectors.eigenvalues)[occupied], np.asarray(full.eigenvalues)[occupied],
                    rtol=0, atol=1.0e-7,
                )
                if forces:
                    self.assertGreater(float(np.abs(full_forces.total).max()), 1.0e-3)
                    np.testing.assert_allclose(sector_forces.total, full_forces.total, rtol=0, atol=1.0e-6)

    def test_methane_in_the_weighted_sectors_of_its_point_group(self) -> None:
        problem = self._problem(METHANE, ("C", "H"))
        self._compare(problem, forces=True, sectors_expected=4)

    def test_water_in_the_abelian_sectors(self) -> None:
        problem = self._problem(WATER, ("O", "H"))
        self._compare(problem, forces=True)

    def test_lda_u_in_the_weighted_sectors(self) -> None:
        # the term of each sector beside its host operator, the occupation matrices averaged over the point group
        problem = self._problem(SILVER_DIMER, ("Ag",), radius=6.0, spacing=0.7, first=-2.45)
        self._compare(problem, sectors_expected=4)
        moved = self._problem(SILVER_DIMER, ("Ag",), radius=6.0, spacing=0.7, first=-2.6)
        self._compare(moved, forces=True, sectors_expected=3)

    def test_scan_in_the_abelian_and_the_weighted_sectors(self) -> None:
        # the derivatives between the sectors on the host, the orbital form of the density gradient (SCAN)
        # (the full grid's SCAN loop of the water stalls between 1e-10 and 3e-10 Ry of weighted residual on the native
        # backend and reaches 1e-10 or not by the order of its sums, the total converged to 1e-13 Ry: A100, 2026-11-30)
        self._compare(self._problem(SCAN_WATER, ("O", "H"), radius=5.5, spacing=0.55), forces=True, stall=1.0e-8)
        self._compare(self._problem(SCAN_METHANE, ("C", "H"), radius=5.5, spacing=0.55), sectors_expected=4)

    def test_pbe0_in_the_host_sectors(self) -> None:
        # the Fock loop of a CPU backend (SCF/host_hybrid.py): sectors against its full grid (the term beside the bound
        # host Hamiltonian), unpolarized with forces and the spin triplet
        self._compare(self._problem(PBE0_WATER, ("O", "H"), radius=5.5, spacing=0.55), forces=True)
        # (Td: the abelian sectors of the host Fock loop, driver._orbital_group_refusal)
        self._compare(self._problem(PBE0_METHANE, ("C", "H"), radius=5.5, spacing=0.55), sectors_expected=4)
        system, details, _, _ = self._solve(self._problem(PBE0_METHANE, ("C", "H"), radius=5.5, spacing=0.55),
                                            "scipy", "auto")
        self.assertNotIn("weights", details["symmetry_detection"])
        problem = self._problem(PBE0_OXYGEN, ("O",), radius=5.5, spacing=0.55)
        for backend in _backends():
            with self.subTest(backend=backend):
                _, details, sectors, _ = self._solve(problem, backend, "auto")
                self.assertIn("CPU (host)", details["orbital_symmetry"])
                _, _, full, _ = self._solve(problem, backend, "off")
                self.assertTrue(sectors.converged and full.converged)
                self.assertAlmostEqual(sectors.energies.total, full.energies.total, delta=1.0e-8)

    def test_the_hybrid_of_a_cell_keeps_the_reference_solver(self) -> None:
        # a Gamma cell with PBE0 on a CPU backend: the command line keeps the reference solver, and the driver refuses
        # it as before (SCF/host_hybrid.py: its weighted sectors with translations did not converge)
        from parsec_python.acceleration.SCF.host_hybrid import cpu_hybrid_route

        text = _SI8_CELL.replace("Correlation_Type: ca", "Correlation_Type: pbe0")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "parsec.in"
        path.write_text(text)
        shutil.copyfile(DATA / "Si_POTRE.DAT", Path(directory.name) / "Si_POTRE.DAT")
        problem = parse_parsec_input(path).problem
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "auto", "PARSEC_CPU_HYBRID_SECTORS": "auto"}):
            self.assertFalse(cpu_hybrid_route(problem))
            with self.assertRaisesRegex(NotImplementedError, "CuPy backend"):
                driver.prepare_single_point(problem, backend="scipy")
            # (and where the CPU is the resolution of auto: the refusal reads the resolved backend)
            with mock.patch.dict(os.environ, {"PARSEC_DEVICE": "cpu"}):
                with self.assertRaisesRegex(NotImplementedError, "CuPy backend"):
                    driver.prepare_single_point(problem, backend="auto")

    def test_oxygen_triplet_in_spin_sectors(self) -> None:
        problem = self._problem(OXYGEN_TRIPLET, ("O",))
        for backend in _backends():
            with self.subTest(backend=backend):
                _, details, sectors, _ = self._solve(problem, backend, "auto")
                _, _, full, _ = self._solve(problem, backend, "off")
                self.assertTrue(sectors.converged and full.converged)
                self.assertAlmostEqual(sectors.energies.total, full.energies.total, delta=1.0e-8)
                up, down = sectors.spin
                self.assertAlmostEqual(
                    float(np.sum(up.occupations) - np.sum(down.occupations)), 2.0, delta=1.0e-6
                )


if __name__ == "__main__":
    unittest.main()
