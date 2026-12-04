"""The pseudo-atomic first subspace of CHEBFF (``PARSEC_ATOMIC_START``).

The switches, the orbitals on cluster and periodic grids, their reduction to symmetry sectors and the small Ritz
problem run on the host; the device block, the device Ritz step and the first solve need a CUDA device.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from parsec_python.Eigensolvers import atomic_start as atomic
from parsec_python.Eigensolvers.chebff import ChebFFSettings

_ROOT = Path(__file__).resolve().parents[4]
_BENZENE = _ROOT / "examples" / "0d_benzene" / "parsec.in"
_CARBON = _ROOT / "examples" / "3d_diamond_benchmark" / "C_POTRE.DAT"
_A = 6.740652
_CELL = """Periodic_System: .true.
Boundary_Conditions: bulk
begin Cell_Shape
  {a} 0.0 0.0
  0.0 {a} 0.0
  0.0 0.0 {a}
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: {h}
Expansion_Order: 8
Correlation_Type: pbe
States_Num: 20
Eigensolver: chebff
Atom_Types_Num: 1
Atom_Type: C
Pseudopotential_Format: martins_new
Local_Component: d
begin Atom_Coord
{atoms}end Atom_Coord
"""


def _cuda() -> bool:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            return False
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


def _clean(**environment):
    patcher = patch.dict(os.environ)

    class _Context:
        def __enter__(self):
            patcher.start()
            for name in ("PARSEC_ATOMIC_START", "PARSEC_ATOMIC_START_CYCLES", "PARSEC_ATOMIC_START_MIN_SIZE",
                         "PARSEC_FORTRAN_NUMERICS"):
                os.environ.pop(name, None)
            os.environ.update(environment)

        def __exit__(self, *exc):
            patcher.stop()

    return _Context()


def _benzene():
    from parsec_python.Input.parsec_input import parse_parsec_input
    from parsec_python.SCF.single_point import prepare_single_point

    system = prepare_single_point(parse_parsec_input(_BENZENE).problem, orbital_operators_only=True)
    return system


def _diamond_cell(folder: Path, spacing: float = 0.42):
    """An 8-atom diamond cell of the default routines in ``folder``: ``(grid, atoms, potentials, lattice)``."""

    from parsec_python.Input.parsec_input import parse_parsec_input
    from parsec_python.SCF import pbc as periodic

    basis = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    atoms = "".join(
        f"  {(b[0] + s) * _A:.10f} {(b[1] + s) * _A:.10f} {(b[2] + s) * _A:.10f}\n" for s in (0.0, 0.25) for b in basis
    )
    (folder / "parsec.in").write_text(_CELL.format(a=_A, h=spacing, atoms=atoms))
    shutil.copy(_CARBON, folder / "C_POTRE.DAT")
    problem = parse_parsec_input(folder / "parsec.in").problem
    potentials = periodic.load_pseudopotentials(problem.pseudopotentials, xc_functional=problem.scf.xc_functional)
    grid = periodic.build_periodic_grid(problem.periodic_cell, problem.grid)
    lattice = np.asarray(problem.periodic_cell.lattice_vectors)
    return grid, tuple(periodic.atoms_for_cell_builders(lattice, problem.atoms)), potentials, lattice


class SwitchTests(unittest.TestCase):
    def test_values(self):
        with _clean():
            self.assertEqual(atomic.atomic_start_setting(), "auto")
            self.assertEqual(atomic.atomic_start_cycles_setting(), 1)
        with _clean(PARSEC_ATOMIC_START=" ON "):
            self.assertEqual(atomic.atomic_start_setting(), "on")
        with _clean(PARSEC_ATOMIC_START="auto"):
            self.assertEqual(atomic.atomic_start_setting(), "auto")
            self.assertTrue(atomic.atomic_start_requested())
            self.assertFalse(atomic.atomic_start_shared())
        with _clean(PARSEC_ATOMIC_START="on"):
            self.assertTrue(atomic.atomic_start_shared())
        with _clean(PARSEC_ATOMIC_START="yes"):
            with self.assertRaises(ValueError):
                atomic.atomic_start_setting()
        for raw, value in (("input", None), ("2", 2), (" 50 ", 50)):
            with _clean(PARSEC_ATOMIC_START_CYCLES=raw):
                self.assertEqual(atomic.atomic_start_cycles_setting(), value)
        for raw in ("0", "51", "two"):
            with _clean(PARSEC_ATOMIC_START_CYCLES=raw):
                with self.assertRaises(ValueError):
                    atomic.atomic_start_cycles_setting()

    def test_fortran_numerics_keeps_the_random_start(self):
        with _clean(PARSEC_FORTRAN_NUMERICS="on"):
            self.assertEqual(atomic.atomic_start_setting(), "off")
        with _clean(PARSEC_FORTRAN_NUMERICS="on", PARSEC_ATOMIC_START="on"):
            self.assertEqual(atomic.atomic_start_setting(), "on")

    def test_cycles(self):
        with _clean():
            self.assertEqual(atomic.atomic_first_cycles(3, True), 1)
            self.assertEqual(atomic.atomic_first_cycles(3, False), 3)
        with _clean(PARSEC_ATOMIC_START_CYCLES="2"):
            self.assertEqual(atomic.atomic_first_cycles(1, True), 1)
            self.assertEqual(atomic.atomic_first_cycles(4, True), 2)
        with _clean(PARSEC_ATOMIC_START_CYCLES="input"):
            self.assertEqual(atomic.atomic_first_cycles(4, True), 4)


class OrbitalTests(unittest.TestCase):
    def test_cutoff_leaves_the_tail_share(self):
        radii = np.linspace(0.0, 40.0, 40001)
        reduced = radii * np.exp(-radii)
        radius = atomic.orbital_cutoff(radii, reduced, 1.0e-3)
        weights = reduced**2
        beyond = np.trapezoid(weights[radii >= radius], radii[radii >= radius]) / np.trapezoid(weights, radii)
        self.assertLess(beyond, 1.0e-3)
        self.assertGreater(beyond, 0.9e-3)

    def test_cluster_orbitals_match_the_dense_evaluation_and_the_sectors_the_reduction(self):
        from parsec_python.V_ion import ionic_potential as ionic
        from parsec_python.acceleration.Symmetry.axis_reflection import AxisReflectionReduction
        from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition

        system = _benzene()
        grid, atoms, potentials = system.grid, system.atoms, system.pseudopotentials
        orbitals = atomic.build_atomic_orbitals(grid, atoms, potentials)
        block = orbitals.block()
        self.assertEqual(block.shape, (grid.size, 30))  # six C (s, p) and six H (s)
        # the box of the cluster ball holds the rows of the dense scan
        channels = atomic.species_channels(potentials[atoms[0].symbol], unoccupied=False)
        rows, _, _ = atomic._cluster_ball(grid, np.asarray(atoms[0].position), channels[0].radius)
        dense, _, _ = ionic.dense_support(grid, np.asarray(atoms[0].position), channels[0].radius)
        self.assertEqual(sorted(rows.tolist()), sorted(dense.tolist()))
        # one column by hand: the p_z function of atom 0
        column = orbitals.labels.index((0, 1, 2))
        channel = [item for item in channels if item.angular_momentum == 1][0]
        relative = grid.coordinates - np.asarray(atoms[0].position)
        distance = np.linalg.norm(relative, axis=1)
        inside = distance <= channel.radius
        expected = np.zeros(grid.size)
        expected[inside] = (
            np.interp(distance[inside], channel.radii, channel.radial)
            * ionic.real_spherical_harmonics(1, relative[inside])[:, 2]
            * np.sqrt(grid.volume_element)
        )
        np.testing.assert_allclose(block[:, column].toarray().ravel(), expected, rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(np.linalg.norm(expected)), 1.0, delta=0.01)
        # sectors: U^T of every column, with the columns that vanish dropped
        reduction = AxisReflectionReduction.detect(grid, atoms)
        self.assertEqual(reduction.group_order, 8)
        decomposition = ReflectionRepresentationDecomposition.build(grid, reduction)
        total = 0
        for representation in range(decomposition.representation_count):
            sector = atomic.sector_block(orbitals, decomposition, representation).toarray()
            reduced = np.column_stack([
                decomposition.reduce_vector(block[:, index].toarray().ravel(), representation)
                for index in range(block.shape[1])
            ])
            kept = np.linalg.norm(reduced, axis=0) > atomic.VANISHING_NORM
            np.testing.assert_allclose(sector, reduced[:, kept], rtol=0, atol=1e-14)
            total += int(np.linalg.matrix_rank(sector, tol=1e-8))
        # the sectors together hold the span of the orbitals
        self.assertEqual(total, int(np.linalg.matrix_rank(block.toarray(), tol=1e-8)))

    def test_periodic_orbitals_sum_their_images(self):
        with tempfile.TemporaryDirectory() as folder:
            grid, atoms, potentials, lattice = _diamond_cell(Path(folder))
        orbitals = atomic.build_atomic_orbitals(grid, atoms, potentials, lattice_vectors=lattice)
        block = orbitals.block()
        self.assertEqual(block.shape, (grid.size, 32))
        channel = [item for item in atomic.species_channels(potentials["C"], unoccupied=False)][0]
        position = np.asarray(atoms[3].position)
        expected = np.zeros(grid.size)
        span = range(-2, 3)
        for i in span:
            for j in span:
                for k in span:
                    distance = np.linalg.norm(grid.coordinates - position - np.array([i, j, k]) @ lattice, axis=1)
                    inside = distance <= channel.radius
                    expected[inside] += np.interp(distance[inside], channel.radii, channel.radial)
        expected *= 0.28209479177387814 * np.sqrt(grid.volume_element)
        column = orbitals.labels.index((3, 0, 0))
        np.testing.assert_allclose(block[:, column].toarray().ravel(), expected, rtol=0, atol=1e-14)

    def test_canonical_ritz_solves_the_generalized_problem(self):
        rng = np.random.default_rng(3)
        basis = rng.normal(size=(40, 9))
        basis[:, 8] = basis[:, 0] + 1e-12 * rng.normal(size=40)  # a dependent column is dropped
        hamiltonian = rng.normal(size=(40, 40))
        hamiltonian = hamiltonian + hamiltonian.T
        overlap = basis.T @ basis
        projected = basis.T @ hamiltonian @ basis
        values, coefficients = atomic.canonical_ritz(overlap, projected, 5)
        expected = scipy.linalg.eigh(projected[:8, :8], overlap[:8, :8], eigvals_only=True)[:5]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(coefficients.T @ overlap @ coefficients, np.eye(5), atol=1e-10)


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class DeviceTests(unittest.TestCase):
    def test_device_block_is_the_host_block(self):
        import cupy as cp

        from parsec_python.acceleration.Eigensolvers.atomic_start import DeviceOrbitalBuilder
        from parsec_python.acceleration.Symmetry.axis_reflection import AxisReflectionReduction
        from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition

        system = _benzene()
        source = atomic.AtomicStart(system.grid, system.atoms, system.pseudopotentials, states=15)
        builder = DeviceOrbitalBuilder(source)
        self.assertTrue(builder.available, builder.reason)
        def unit(matrix):
            dense = matrix.toarray()
            return dense / np.linalg.norm(dense, axis=0)[None, :]

        host = unit(source.block())
        device = builder.block(None, None).matrix.get().toarray().T
        np.testing.assert_allclose(device, host, rtol=0, atol=1e-14)
        decomposition = ReflectionRepresentationDecomposition.build(
            system.grid, AxisReflectionReduction.detect(system.grid, system.atoms))
        for representation in range(decomposition.representation_count):
            expected = source.block(decomposition, representation)
            found = builder.block(decomposition, representation)
            if expected is None:
                self.assertIsNone(found)
                continue
            np.testing.assert_allclose(found.matrix.get().toarray().T, unit(expected), rtol=0, atol=1e-14)
        with tempfile.TemporaryDirectory() as folder:
            grid, atoms, potentials, lattice = _diamond_cell(Path(folder))
        source = atomic.AtomicStart(grid, atoms, potentials, states=20, lattice_vectors=lattice)
        builder = DeviceOrbitalBuilder(source)
        self.assertTrue(builder.available, builder.reason)
        np.testing.assert_allclose(builder.block(None, None).matrix.get().toarray().T, unit(source.block()), atol=1e-14)
        del cp

    def test_device_ritz_and_the_first_solve(self):
        import cupy as cp

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import device_atomic_start
        from parsec_python.acceleration.Eigensolvers.chebff import run_chebff

        rows = 400
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 200.0) / 60.0) ** 2)
        dense_hamiltonian = laplacian.toarray() + np.diag(potential)
        # localized functions on the chain: Gaussians every 10 points
        centres = np.arange(5, rows, 10)
        functions = np.exp(-((np.arange(rows)[:, None] - centres[None, :]) / 4.0) ** 2)
        functions[np.abs(functions) < 1e-12] = 0.0
        block = sp.csc_matrix(functions)
        operator = CuPyHamiltonian(laplacian, potential, None)
        start = device_atomic_start(operator, block, 12)
        values, _ = atomic.host_atomic_ritz(dense_hamiltonian, block, 12)
        np.testing.assert_allclose(start.values, values, rtol=0, atol=1e-10)
        exact = np.linalg.eigvalsh(dense_hamiltonian)[:12]
        self.assertTrue(np.all(start.values >= exact - 1e-10))  # Ritz values bound the levels from above
        settings = ChebFFSettings(polynomial_degree=20, filter_cycles=3)
        with _clean():
            reference = run_chebff(operator, 12, settings=settings)
        with _clean(PARSEC_ATOMIC_START="off"):
            operator.atomic_start = lambda wanted: block
            off = run_chebff(operator, 12, settings=settings)
        np.testing.assert_array_equal(cp.asnumpy(off.eigenvalues), cp.asnumpy(reference.eigenvalues))
        self.assertEqual(len(off.cycles), 3)
        # Gaussians every 10 points of a chain are a poor start (its first cycle moves the values by half their
        # spread): the input's cycles run, and they reach the levels
        with _clean(PARSEC_ATOMIC_START="on"):
            poor = run_chebff(operator, 12, settings=settings)
        self.assertEqual(len(poor.cycles), 3)
        self.assertEqual(operator.timing_stats.atomic_start_solves, 1)
        np.testing.assert_allclose(cp.asnumpy(poor.eigenvalues)[:10], exact[:10], rtol=0, atol=1e-3)
        # a good start (the levels themselves, slightly perturbed and cut to a sparse block): one cycle
        vectors = np.linalg.eigh(dense_hamiltonian)[1][:, :16]
        vectors = vectors + 1e-3 * np.random.default_rng(4).normal(size=vectors.shape)
        operator.atomic_start = lambda wanted: sp.csc_matrix(vectors)
        with _clean(PARSEC_ATOMIC_START="on"):
            good = run_chebff(operator, 12, settings=settings)
        self.assertEqual(len(good.cycles), 1)
        np.testing.assert_allclose(cp.asnumpy(good.eigenvalues)[:10], exact[:10], rtol=0, atol=1e-6)
        with _clean(PARSEC_ATOMIC_START="on", PARSEC_ATOMIC_START_CYCLES="input"):
            self.assertEqual(len(run_chebff(operator, 12, settings=settings).cycles), 3)
        # auto takes the start where the cycles take the generalized Ritz solve too: one cycle to the levels
        with _clean(PARSEC_ATOMIC_START="auto", PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ="1",
                    PARSEC_CUPY_GENERALIZED_RITZ="on"):
            generalized = run_chebff(operator, 12, settings=settings)
        self.assertEqual(len(generalized.cycles), 1)
        np.testing.assert_allclose(cp.asnumpy(generalized.eigenvalues)[:10], exact[:10], rtol=0, atol=1e-6)
        with _clean(PARSEC_ATOMIC_START="auto"):
            self.assertEqual(len(run_chebff(operator, 12, settings=settings).cycles), 1)
        operator.atomic_start = lambda wanted: block
        # too few functions for the basis: the random start as before, bit for bit
        operator.atomic_start = lambda wanted: block[:, :8]
        with _clean(PARSEC_ATOMIC_START="on"):
            partial = run_chebff(operator, 12, settings=settings)
        np.testing.assert_array_equal(cp.asnumpy(partial.eigenvalues), cp.asnumpy(reference.eigenvalues))


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class RepeatTests(unittest.TestCase):
    """The start is the same to the bit on every call (cuSPARSE's products are not: the start sums in a fixed order),
    so that a run gives the same steps in a fresh process."""

    def test_the_same_bits(self):
        import cupy as cp

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import (
            DeviceOrbitalBuilder,
            csr_times_dense,
            device_atomic_start,
        )
        from parsec_python.acceleration.Symmetry.axis_reflection import AxisReflectionReduction
        from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition

        system = _benzene()
        decomposition = ReflectionRepresentationDecomposition.build(
            system.grid, AxisReflectionReduction.detect(system.grid, system.atoms))
        source = atomic.AtomicStart(system.grid, system.atoms, system.pseudopotentials, states=15)
        builder = DeviceOrbitalBuilder(source)
        blocks = [builder.block(decomposition, 0) for _ in range(2)]
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(
                cp.asnumpy(getattr(blocks[0].matrix, name)), cp.asnumpy(getattr(blocks[1].matrix, name)))
        rows = 3000
        rng = np.random.default_rng(9)
        matrix = sp.random(rows, 40, density=0.05, random_state=rng, format="csc")
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        operator = CuPyHamiltonian(laplacian, np.zeros(rows), None)
        starts = [device_atomic_start(operator, matrix, 30) for _ in range(2)]
        np.testing.assert_array_equal(starts[0].values, starts[1].values)
        np.testing.assert_array_equal(cp.asnumpy(starts[0].columns(0, 30)), cp.asnumpy(starts[1].columns(0, 30)))
        # the kernel is the product
        import cupyx.scipy.sparse as device_sparse

        dense = rng.normal(size=(40, 7))
        product = csr_times_dense(cp, device_sparse.csr_matrix(sp.csr_matrix(matrix)), cp.asarray(dense))
        np.testing.assert_allclose(cp.asnumpy(product), matrix @ dense, rtol=0, atol=1e-13)


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class AtomicFirstSolveTests(unittest.TestCase):
    """``PARSEC_DEFAULT_FIRST_SOLVE=auto``: a CHEBDAV first solve whose operator says ``atomic_chebff`` runs CHEBFF
    from the pseudo-atomic start where the start fills it, and CHEBDAV, bit for bit, where it does not."""

    def test_chebff_from_the_start_and_chebdav_without_it(self):
        import cupy as cp

        from parsec_python.Eigensolvers.chebdav import ChebDavSettings
        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.Eigensolvers.subspace import SubspaceSettings
        from parsec_python.acceleration.Eigensolvers.eigval import CuPyEigvalSolver
        from parsec_python.acceleration.tests.test_ritz_handover import _ROUTE, _operator

        rows, states = 600, 40
        settings = EigvalSettings(
            initial_method="chebdav", safety_buffer=6,
            chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=2),
            chebdav=ChebDavSettings(polynomial_degree=20, convergence_tolerance=1e-6, block_size=6),
            subspace=SubspaceSettings(polynomial_degree=8, degree_delta=1))
        dense = cp.asnumpy(_operator(rows) @ cp.eye(rows, dtype=cp.float64, order="F"))
        values, vectors = np.linalg.eigh(0.5 * (dense + dense.T))
        start = vectors[:, :60] + 1e-3 * np.random.default_rng(6).normal(size=(rows, 60))

        def solve(source, chebff_flag):
            operator = _operator(rows)
            if source is not None:
                operator.atomic_start = source
            operator.atomic_chebff = chebff_flag
            with _clean(**_ROUTE, PARSEC_ATOMIC_START="auto"):
                solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                          compute_subspace_residuals=False)
                return solver.solve(states), operator

        started, operator = solve(lambda wanted: sp.csc_matrix(start), True)
        self.assertEqual(started.solver_path, "chebff")
        self.assertEqual(operator.timing_stats.atomic_start_solves, 1)
        np.testing.assert_allclose(np.asarray(started.eigenvalues)[:states], values[:states], rtol=0, atol=1e-4)
        # no start (or the flag off): the CHEBDAV of the settings, the same bits with the flag and without it
        plain, _ = solve(None, False)
        flagged, _ = solve(lambda wanted: None, True)
        self.assertEqual(plain.solver_path, "chebdav")
        self.assertEqual(flagged.solver_path, "chebdav")
        np.testing.assert_array_equal(np.asarray(flagged.eigenvalues), np.asarray(plain.eigenvalues))
        # a start of part of the basis (fewer functions than states): CHEBDAV, the same bits
        partial, _ = solve(lambda wanted: sp.csc_matrix(start[:, :20]), True)
        self.assertEqual(partial.solver_path, "chebdav")
        np.testing.assert_array_equal(np.asarray(partial.eigenvalues), np.asarray(plain.eigenvalues))


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class DeviceGroupTests(unittest.TestCase):
    """A basis that the devices of one process hold (one GPU named twice stands for a group of devices): the Ritz
    step spread over them gives the start of one device."""

    def test_the_group_start_is_the_start_of_one_device(self):
        import cupy as cp

        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.Eigensolvers.subspace import SubspaceSettings
        from parsec_python.acceleration.Eigensolvers.eigval import CuPyEigvalSolver
        from parsec_python.acceleration.tests.test_ritz_handover import _ROUTE, _operator

        rows, states = 600, 40
        operator = _operator(rows)
        dense = cp.asnumpy(operator @ cp.eye(rows, dtype=cp.float64, order="F"))
        values, vectors = np.linalg.eigh(0.5 * (dense + dense.T))
        start = vectors[:, :60] + 1e-3 * np.random.default_rng(6).normal(size=(rows, 60))
        operator.atomic_start = lambda wanted: sp.csc_matrix(start)
        settings = EigvalSettings(
            initial_method="chebff", safety_buffer=0, chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=3),
            subspace=SubspaceSettings(polynomial_degree=8, degree_delta=1))
        results = {}
        for devices in ((0,), (0, 0)):
            environment = dict(_ROUTE, PARSEC_CUPY_EXCHANGE_CONCURRENT="0", PARSEC_ATOMIC_START="on")
            if len(devices) > 1:
                environment["PARSEC_CUPY_DISTRIBUTED_STATE"] = "1"
            with _clean(**environment):
                operator.distributed_filter_devices = devices
                solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                          compute_subspace_residuals=False)
                result = solver.solve(states)
                results[len(devices)] = np.asarray(result.eigenvalues)
                if len(devices) > 1:
                    self.assertTrue(hasattr(result.vectors, "group"))
        # (the random share of the columns differs with their layout: one cycle reaches the levels either way)
        np.testing.assert_allclose(results[2], results[1], rtol=0, atol=1e-4)
        np.testing.assert_allclose(results[1], values[:states], rtol=0, atol=1e-4)
        np.testing.assert_allclose(results[2], values[:states], rtol=0, atol=1e-4)
        self.assertEqual(operator.timing_stats.atomic_start_solves, 2)


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class SharedBasisTests(unittest.TestCase):
    """The ranks of a shared basis (threads standing for MPI ranks, one device) form the start of their own columns
    and agree on taking it."""

    def run_ranks(self, failing: int | None):
        from concurrent.futures import ThreadPoolExecutor

        import cupy as cp

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import atomic_basis, shared_atomic_start
        from parsec_python.acceleration.Eigensolvers.chebyshev import uniform_filter_blocks
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup
        from parsec_python.acceleration.tests.test_mpi_shared_basis import _ThreadComm, _ThreadWorld

        rows, wanted, size = 300, 18, 2
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 150.0) / 40.0) ** 2)
        vectors = np.linalg.eigh(laplacian.toarray() + np.diag(potential))[1][:, :24]
        block = sp.csc_matrix(vectors + 1e-3 * np.random.default_rng(5).normal(size=vectors.shape))
        world = _ThreadWorld(size)

        def run(rank):
            with cp.cuda.Device(0):
                operator = CuPyHamiltonian(laplacian, potential, None)
                operator.atomic_start = (lambda wanted: None) if rank == failing else (lambda wanted: block)
                group = MPIShardGroup(_ThreadComm(world, rank), operator, transport="host")
                layout = group.column_layout(uniform_filter_blocks(wanted, 6, 10))
                start = shared_atomic_start(group, operator, wanted)
                if start is None:
                    return None, None, None, layout
                basis = atomic_basis(group, layout, rows, start, 7)
                return start, None, cp.asnumpy(basis.local), layout

        # (the environment set once around both threads: patch.dict entered in each thread restored a snapshot taken
        # by the other one, which left PARSEC_ATOMIC_START=on in the process)
        with _clean(PARSEC_ATOMIC_START="on"), ThreadPoolExecutor(size) as pool:
            return list(pool.map(run, range(size)))

    def test_the_ranks_fill_their_columns_and_agree(self):
        results = self.run_ranks(None)
        layout = results[0][3]
        whole = np.zeros((300, layout.columns))
        for rank, (start, _before, after, _layout) in enumerate(results):
            self.assertIsNotNone(start)
            for column, offset, count in layout.spans(rank):
                whole[:, column : column + count] = after[:, offset : offset + count]
        np.testing.assert_array_equal(results[0][0].values, results[1][0].values)
        # the columns are the Ritz vectors plus 5 % of a unit random column: nearly orthonormal
        gram = whole.T @ whole
        self.assertLess(float(np.max(np.abs(gram - np.eye(gram.shape[0])))), 0.2)

    def test_one_rank_without_a_start_keeps_every_rank_random(self):
        for start, _before, _after, _layout in self.run_ranks(1):
            self.assertIsNone(start)


class GuardTests(unittest.TestCase):
    """The guards of ``auto``: the size floor and the open shell."""

    def test_open_shell(self):
        levels = np.array([-1.0, -0.5, -0.5, -0.2, 0.1])
        self.assertFalse(atomic.open_shell(levels, 1))
        self.assertTrue(atomic.open_shell(levels, 2))  # one pair in a degenerate pair
        self.assertFalse(atomic.open_shell(levels, 3))
        self.assertFalse(atomic.open_shell(levels, 3.5))  # a half-filled level of its own
        # a level of weight 2 (a weighted sector) half filled
        self.assertTrue(atomic.open_shell(np.array([-1.0, -0.5, 0.2]), 2, weights=np.array([1, 2, 1])))
        self.assertFalse(atomic.open_shell(np.array([-1.0, -0.5, 0.2]), 3, weights=np.array([1, 2, 1])))
        # levels closer than the tolerance chain into one group
        near = np.array([-1.0, -0.5, -0.4995, -0.499, 0.3])
        self.assertTrue(atomic.open_shell(near, 2, tolerance=1.0e-3))
        self.assertFalse(atomic.open_shell(near, 2, tolerance=1.0e-4))
        # fewer levels than pairs: the boundary is not known
        self.assertTrue(atomic.open_shell(levels, 9))
        self.assertAlmostEqual(atomic.degeneracy_tolerance(300.0), 4.0 * 300.0 * atomic.KELVIN_RY)
        self.assertEqual(atomic.degeneracy_tolerance(None), atomic.DEGENERACY_MINIMUM)

    def test_size_switch(self):
        with _clean():
            self.assertEqual(atomic.atomic_start_min_size(), 10_000_000)
        with _clean(PARSEC_ATOMIC_START_MIN_SIZE="2e6"):
            self.assertEqual(atomic.atomic_start_min_size(), 2_000_000)
        for value in ("-1", "x", "1.5"):
            with _clean(PARSEC_ATOMIC_START_MIN_SIZE=value):
                with self.assertRaises(ValueError):
                    atomic.atomic_start_min_size()


class WorseTests(unittest.TestCase):
    """The check that sends a first solve from the atomic start back to the random start."""

    def test_the_check(self):
        start = np.linspace(-2.2, -0.9, 40)
        self.assertIsNone(atomic.atomic_start_worse(start, -0.85, -0.88, 166.0))
        self.assertIsNone(atomic.atomic_start_worse(start, -0.85, -0.88, 166.0, start - 0.03))
        # the cycles may raise the values a little (the random share of the columns); not by a quarter of the spread
        # (1.3 Ry here)
        self.assertIsNone(atomic.atomic_start_worse(start, -0.85, -0.88, 166.0, start + 0.3))
        self.assertIn("raised", atomic.atomic_start_worse(start, -0.85, -0.88, 166.0, start + 0.4))
        # one or two values, or a degenerate group: the spread is at least WORSE_SPREAD_FLOOR
        pair = np.array([-1.0, -1.0])
        self.assertIsNone(atomic.atomic_start_worse(pair, -0.9, -0.9, 166.0, pair + 1.0e-3))
        self.assertIn("raised", atomic.atomic_start_worse(pair, -0.9, -0.9, 166.0, pair + 1.0e-2))
        self.assertIsNone(atomic.atomic_start_worse(pair, -1.002, -0.9, 166.0))
        # a short Lanczos run from a random vector found a level far below the lowest of the start
        self.assertIn("Lanczos", atomic.atomic_start_worse(start, -2.6, -0.88, 166.0))
        self.assertIsNone(atomic.atomic_start_worse(start, -2.4, -0.88, 166.0))
        for lower, upper in ((np.nan, 166.0), (-0.88, np.inf), (170.0, 166.0)):
            self.assertIn("window", atomic.atomic_start_worse(start, -0.85, lower, upper))
        self.assertIn("start", atomic.atomic_start_worse(np.append(start[:-1], np.nan), -0.85, -0.88, 166.0))
        self.assertIn("cycles", atomic.atomic_start_worse(start, -0.85, -0.88, 166.0, np.append(start[:-1], np.inf)))


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class FallbackTests(unittest.TestCase):
    """A first solve from a start that the check refuses runs again from the random vectors of ``off``, bit for bit;
    a sector that grows in the spectral bracket of its first solve from the start takes the start again."""

    def _chain(self):
        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian

        rows = 400
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 200.0) / 60.0) ** 2)
        dense = laplacian.toarray() + np.diag(potential)
        return CuPyHamiltonian(laplacian, potential, None), np.linalg.eigh(dense)

    def _same(self, result, reference):
        import cupy as cp

        np.testing.assert_array_equal(cp.asnumpy(result.eigenvalues), cp.asnumpy(reference.eigenvalues))
        np.testing.assert_array_equal(cp.asnumpy(result.vectors), cp.asnumpy(reference.vectors))
        self.assertFalse(result.atomic_filled)

    def test_a_start_without_the_lowest_levels(self):
        from parsec_python.acceleration.Eigensolvers.chebff import run_chebff

        operator, (values, vectors) = self._chain()
        settings = ChebFFSettings(polynomial_degree=20, filter_cycles=3)
        with _clean(PARSEC_ATOMIC_START="off"):
            off = run_chebff(operator, 12, settings=settings)
        # the levels 40 to 69: a span without the lowest forty
        operator.atomic_start = lambda wanted: sp.csc_matrix(vectors[:, 40:70])
        with _clean(PARSEC_ATOMIC_START="on"):
            refused = run_chebff(operator, 12, settings=settings)
        self._same(refused, off)
        self.assertEqual(operator.timing_stats.atomic_start_fallbacks, 1)
        self.assertIn("Lanczos", operator.atomic_start_fallback)
        # a start of the lowest levels is taken
        operator.atomic_start = lambda wanted: sp.csc_matrix(vectors[:, :30])
        with _clean(PARSEC_ATOMIC_START="on"):
            taken = run_chebff(operator, 12, settings=settings)
        self.assertTrue(taken.atomic_filled)
        self.assertEqual(operator.timing_stats.atomic_start_fallbacks, 1)
        np.testing.assert_allclose(np.asarray(taken.eigenvalues.get())[:8], values[:8], rtol=0, atol=1e-6)

    def test_cycles_that_raise_the_values(self):
        from parsec_python.acceleration.Eigensolvers import chebff

        operator, (values, vectors) = self._chain()
        settings = ChebFFSettings(polynomial_degree=20, filter_cycles=3)

        def power(operator, vectors, **_options):
            # a filter that amplifies the top of the spectrum (H^20 of a spectrum from -2 to 4, the columns scaled)
            import cupy as cp

            for _ in range(20):
                vectors = operator @ vectors
                vectors = cp.asfortranarray(vectors / cp.linalg.norm(vectors, axis=0)[None, :])
            return vectors

        with patch.object(chebff, "chebff_filter", power):
            with _clean(PARSEC_ATOMIC_START="off"):
                off = chebff.run_chebff(operator, 12, settings=settings)
            operator.atomic_start = lambda wanted: sp.csc_matrix(vectors[:, :30])
            with _clean(PARSEC_ATOMIC_START="on"):
                refused = chebff.run_chebff(operator, 12, settings=settings)
        self._same(refused, off)
        self.assertIn("raised", operator.atomic_start_fallback)

    def test_a_partial_start_leads_random_columns(self):
        import cupy as cp

        from parsec_python.acceleration.Eigensolvers import atomic_start as device
        from parsec_python.acceleration.Eigensolvers import chebff

        operator, (values, vectors) = self._chain()
        settings = ChebFFSettings(polynomial_degree=20, filter_cycles=3)
        with _clean(PARSEC_ATOMIC_START="off"):
            off = chebff.run_chebff(operator, 40, settings=settings)
        start = device.device_atomic_start(operator, sp.csc_matrix(vectors[:, :24]), 24)
        start.partial = True
        with _clean(PARSEC_ATOMIC_START="on"), patch.object(device, "operator_atomic_start", lambda *_: start):
            operator.atomic_start = lambda wanted: None
            seeded = chebff.run_chebff(operator, 40, settings=settings)
        # the input's cycles from the Lanczos window, as from random vectors; the leading levels those of the start
        self.assertTrue(seeded.atomic_filled)
        self.assertEqual(len(seeded.cycles), 3)
        self.assertEqual(operator.timing_stats.atomic_start_partial, 1)
        exact = values[:20]
        np.testing.assert_allclose(cp.asnumpy(seeded.eigenvalues)[:20], exact, rtol=0, atol=1e-6)
        self.assertEqual(len(off.cycles), 3)

    def test_a_growth_of_the_first_solve_takes_the_start_again(self):
        from parsec_python.Eigensolvers.eigval import EigvalSettings
        from parsec_python.Eigensolvers.subspace import SubspaceSettings
        from parsec_python.acceleration.Eigensolvers.eigval import CuPyEigvalSolver

        operator, (values, vectors) = self._chain()
        start = vectors[:, :60] + 1e-3 * np.random.default_rng(6).normal(size=(400, 60))
        operator.atomic_start = lambda wanted: sp.csc_matrix(start)
        settings = EigvalSettings(
            initial_method="chebff", safety_buffer=0, chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=3),
            subspace=SubspaceSettings(polynomial_degree=8, degree_delta=1))
        with _clean(PARSEC_ATOMIC_START="on"):
            solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                      compute_subspace_residuals=False)
            solver.solve(20)
            self.assertEqual(operator.timing_stats.atomic_start_solves, 1)
            # the growth of the first solve: the start of the larger count
            self.assertTrue(solver.allow_atomic_regrow())
            solver.stage_growth_start(30, settings)
            grown = solver.solve(30)
            self.assertEqual(operator.timing_stats.atomic_start_solves, 2)
            self.assertFalse(operator.atomic_start_regrow)
            # (one cycle of degree 12: the top of the window to 4e-5)
            np.testing.assert_allclose(grown.eigenvalues, values[:30], rtol=0, atol=1e-4)
            np.testing.assert_allclose(grown.eigenvalues[:20], values[:20], rtol=0, atol=1e-6)
            # a growth without the permission (any later first solve) starts from random vectors, as before
            solver.stage_growth_start(36, settings)
            solver.solve(36)
            self.assertEqual(operator.timing_stats.atomic_start_solves, 2)
            # after a later pass the growth keeps the saved vectors (sector_growth), not the start
            solver.solve(36)
            self.assertFalse(solver.allow_atomic_regrow())
        with _clean(PARSEC_ATOMIC_START="off"):
            solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                      compute_subspace_residuals=False)
            solver.solve(20)
            self.assertFalse(solver.allow_atomic_regrow())

        class Source:
            # a source whose functions give 25 Ritz pairs (the memo of a sector, _SectorBlocks.usable)
            def __call__(self, wanted):
                return sp.csc_matrix(start)

            def usable(self):
                return 25

        operator.atomic_start = Source()
        with _clean(PARSEC_ATOMIC_START="on"):
            solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                      compute_subspace_residuals=False)
            solver.solve(20)
            starts = operator.timing_stats.atomic_start_solves
            # fewer pairs than the larger basis: the vectors of the first solve and random columns
            self.assertFalse(solver.allow_atomic_regrow(30))
            self.assertTrue(solver.stage_growth_start(30, settings))
            grown = solver.solve(30)
            self.assertEqual(operator.timing_stats.atomic_start_solves, starts)
            np.testing.assert_allclose(grown.eigenvalues[:16], values[:16], rtol=0, atol=1e-5)
            # a basis that the functions fill takes the start again
            solver = CuPyEigvalSolver(operator, settings=settings, retain_vectors_on_device=True,
                                      compute_subspace_residuals=False)
            solver.solve(20)
            self.assertTrue(solver.allow_atomic_regrow(24))


def _two_chains(rows: int):
    """Two equal decoupled chains (every level twice) and Gaussians on both."""

    half = rows // 2
    chain = sp.diags((-np.ones(half - 1), 2.0 * np.ones(half), -np.ones(half - 1)), (-1, 0, 1))
    laplacian = sp.block_diag((chain, chain)).tocsr()
    well = -2.0 * np.exp(-((np.arange(half) - half / 2.0) / 30.0) ** 2)
    potential = np.concatenate((well, well))
    centres = np.arange(5, half, 10)
    functions = np.exp(-((np.arange(half)[:, None] - centres[None, :]) / 4.0) ** 2)
    functions[np.abs(functions) < 1e-12] = 0.0
    block = sp.block_diag((sp.csc_matrix(functions), sp.csc_matrix(functions))).tocsc()
    return laplacian, potential, block


@unittest.skipUnless(_cuda(), "needs a CUDA device")
class DeviceGuardTests(unittest.TestCase):
    def _source(self, block, pairs, decomposition=None, representation=None, origin=None):
        import threading
        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers.atomic_start import _SectorBlocks

        class Blocks(_SectorBlocks):
            def __call__(self, wanted):
                return block

        if origin is None:
            origin = SimpleNamespace(_lock=threading.Lock(), occupied_pairs=pairs, level_tolerance=1.0e-6)
        return Blocks(origin, decomposition, representation)

    def test_mpi_runner(self):
        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers.atomic_start import attach_atomic_start

        # auto in the MPI runner: no source (the random start), the switches read all the same
        with _clean(PARSEC_ATOMIC_START="auto"):
            self.assertEqual(attach_atomic_start(SimpleNamespace(), SimpleNamespace(), None, mpi_context=object()), 0)
        with _clean(PARSEC_ATOMIC_START="auto", PARSEC_ATOMIC_START_MIN_SIZE="x"):
            with self.assertRaises(ValueError):
                attach_atomic_start(SimpleNamespace(), SimpleNamespace(), None, mpi_context=object())

    def test_projected_unit(self):
        """A unit of irreducible representations on the rows of its sector: the even functions of a mirror-symmetric
        chain (``P = (1 + R) / 2``).  The start lies in the range of ``P``, its Ritz values those of ``H`` in the span
        of ``P B``."""

        import cupy as cp

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import device_atomic_start
        from parsec_python.acceleration.Eigensolvers.irrep_projection import IrrepProjection

        rows = 400
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 0.5 * (rows - 1)) / 60.0) ** 2)
        centres = np.arange(5, rows, 10)
        functions = np.exp(-((np.arange(rows)[:, None] - centres[None, :]) / 4.0) ** 2)
        functions[np.abs(functions) < 1e-12] = 0.0
        block = sp.csc_matrix(functions)
        reverse = np.arange(rows)[::-1].copy()
        operator = CuPyHamiltonian(laplacian, potential, None)
        operator.irrep_projection = IrrepProjection(
            np.vstack((np.arange(rows), reverse)), np.full((2, rows), 0.5), representation=0)
        start = device_atomic_start(operator, block, 10)
        dense = functions / np.linalg.norm(functions, axis=0)[None, :]
        projected = 0.5 * (dense + dense[reverse])
        hamiltonian = laplacian.toarray() + np.diag(potential)
        values, _ = atomic.canonical_ritz(projected.T @ projected, projected.T @ hamiltonian @ projected, 10)
        np.testing.assert_allclose(start.values, values, rtol=0, atol=1e-10)
        columns = cp.asnumpy(start.columns(0, 10))
        np.testing.assert_allclose(columns, columns[reverse], rtol=0, atol=1e-12)
        # the even levels of the chain bound them from above
        even = np.linalg.eigh(hamiltonian)
        levels = even[0][np.abs(even[1][reverse] - even[1]).max(axis=0) < 1e-8][:10]
        self.assertTrue(np.all(start.values >= levels - 1e-10))

    def test_projected_unit_on_a_group(self):
        """The Ritz step of a projected unit spread over a group whose other device holds a replica without the
        unit's projector (as ``distributed_filter`` makes them): the values of one device, columns orthonormal."""

        import cupy as cp

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers import atomic_start as device
        from parsec_python.acceleration.Eigensolvers.irrep_projection import IrrepProjection

        rows = 400
        laplacian = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 0.5 * (rows - 1)) / 60.0) ** 2)
        centres = np.arange(5, rows, 10)
        functions = np.exp(-((np.arange(rows)[:, None] - centres[None, :]) / 4.0) ** 2)
        functions[np.abs(functions) < 1e-12] = 0.0
        block = sp.csc_matrix(functions)
        reverse = np.arange(rows)[::-1].copy()
        owner = CuPyHamiltonian(laplacian, potential, None)
        owner.irrep_projection = IrrepProjection(
            np.vstack((np.arange(rows), reverse)), np.full((2, rows), 0.5), representation=0)
        owner.atomic_start = lambda wanted: block
        replica = CuPyHamiltonian(laplacian, potential, None)

        class Group:
            # one GPU named twice; the second "device" holds the replica
            devices = [0, 0]
            owner = 0

            def __init__(self):
                self.current = owner

            def _operator(self, _device):
                return self.current

            def map(self, function):
                results = []
                for index, device_id in enumerate(self.devices):
                    self.current = owner if index == 0 else replica
                    results.append(function(index, device_id))
                    cp.cuda.get_current_stream().synchronize()
                return results

        alone = device.device_atomic_start(owner, block, 10)
        with _clean(PARSEC_ATOMIC_START="on"), patch.object(device, "_ritz_chunk_bytes", lambda *_: 1):
            # (chunks of 16 columns: the second device forms some of them)
            start = device.group_atomic_start(Group(), owner, 10)
        np.testing.assert_allclose(start.values, alone.values, rtol=0, atol=1e-10)
        columns = cp.asnumpy(start.columns(0, 10, 0))
        np.testing.assert_allclose(columns.T @ columns, np.eye(10), rtol=0, atol=1e-8)

    def test_full_grid(self):
        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import operator_atomic_start

        laplacian, potential, block = _two_chains(400)
        operator = CuPyHamiltonian(laplacian, potential, None)
        operator.atomic_start = self._source(block, 4)
        with _clean(PARSEC_ATOMIC_START="auto"):
            # 400 rows x 12 states: below the floor
            self.assertIsNone(operator_atomic_start(operator, 12))
        with _clean(PARSEC_ATOMIC_START="auto", PARSEC_ATOMIC_START_MIN_SIZE="0"):
            self.assertIsNotNone(operator_atomic_start(operator, 12))
            operator.atomic_start = self._source(block, 3)  # three pairs: one in the second degenerate pair
            self.assertIsNone(operator_atomic_start(operator, 12))
            self.assertIn("open shell", operator.timing_stats._atomic_start_refusal)
        with _clean(PARSEC_ATOMIC_START="on"):
            self.assertIsNotNone(operator_atomic_start(operator, 12))

    def test_sectors_together(self):
        import cupy as cp
        from types import SimpleNamespace

        from parsec_python.acceleration.backends.cupy import CuPyHamiltonian
        from parsec_python.acceleration.Eigensolvers.atomic_start import (
            device_atomic_start,
            gate_sector_starts,
            operator_atomic_start,
        )

        rows = 300
        chain = sp.diags((-np.ones(rows - 1), 2.0 * np.ones(rows), -np.ones(rows - 1)), (-1, 0, 1))
        potential = -2.0 * np.exp(-((np.arange(rows) - 150.0) / 30.0) ** 2)
        centres = np.arange(5, rows, 10)
        functions = np.exp(-((np.arange(rows)[:, None] - centres[None, :]) / 4.0) ** 2)
        block = sp.csc_matrix(np.where(np.abs(functions) < 1e-12, 0.0, functions))
        decomposition = SimpleNamespace(sector_size=lambda index: rows)

        def solver(pairs):
            # two sectors with the same levels (the partners of a representation that the abelian sectors split)
            operators = [CuPyHamiltonian(chain, potential, None) for _ in range(2)]
            origin = self._source(block, pairs).source  # (one source of the structure for all the sectors)
            for index, operator in enumerate(operators):
                operator.atomic_start = self._source(block, pairs, decomposition, index, origin)
            return SimpleNamespace(_operators=operators, decomposition=decomposition, _sector_device_ids=[0, 0],
                                   _streams=None, _sector_weight_array=np.ones(2)), operators

        with _clean(PARSEC_ATOMIC_START="auto", PARSEC_ATOMIC_START_MIN_SIZE="0"):
            # a sector that the gate did not decide (a first solve it does not precede): the random start under auto,
            # the start under on
            ungated, operators = solver(4)
            self.assertIsNone(operator_atomic_start(operators[0], 10))
            with _clean(PARSEC_ATOMIC_START="on"):
                self.assertIsNotNone(operator_atomic_start(operators[0], 10))
            closed, operators = solver(4)
            gate_sector_starts(closed, [10, 10])
            starts = [operator_atomic_start(operator, 10) for operator in operators]
            alone = device_atomic_start(operators[0], block, 10)
            for start in starts:
                self.assertIsNotNone(start)
                np.testing.assert_allclose(start.values, alone.values, rtol=0, atol=1e-12)
            np.testing.assert_allclose(cp.asnumpy(starts[0].columns(0, 10)), cp.asnumpy(alone.columns(0, 10)),
                                       rtol=0, atol=1e-10)
            # a growth of the first solve slices the pairs the gate staged (no new block), until a later pass
            source = operators[0].atomic_start
            self.assertEqual(source.kept_count(), source.usable())
            operators[0].atomic_start_regrow = True
            grown = operator_atomic_start(operators[0], 14)
            np.testing.assert_allclose(grown.values, device_atomic_start(operators[0], block, 14).values, rtol=0,
                                       atol=1e-12)
            source.release_kept()
            self.assertEqual(source.regrown(), (False, None))
            operators[0].atomic_start_regrow = False
            # a sector whose functions give fewer pairs than its basis, the others started: all its pairs, partial
            short, operators = solver(4)
            gate_sector_starts(short, [10, 40])
            self.assertFalse(operator_atomic_start(operators[0], 10).partial)
            partial = operator_atomic_start(operators[1], 40)
            self.assertTrue(partial.partial)
            self.assertEqual(partial.count, operators[1].atomic_start.usable())
            self.assertLess(partial.count, 40)
            # three pairs over two sectors of equal levels: the second level of both holds the Fermi level
            opened, operators = solver(3)
            gate_sector_starts(opened, [10, 10])
            self.assertTrue(all(operator_atomic_start(operator, 10) is None for operator in operators))
            self.assertIn("open shell", operators[0].timing_stats._atomic_start_refusal)
            # once per solver; a basis below the floor of every sector forms nothing
            # a unit whose levels the start cannot know (no coordinates for its block): the pairs cannot be placed
            decomposition.partner_cosets = lambda index: (0, 1) if index == 1 else None
            decomposition.partner_decomposition = lambda index: None
            unknown, operators = solver(4)
            gate_sector_starts(unknown, [10, 10])
            self.assertTrue(all(operator_atomic_start(operator, 10) is None for operator in operators))
            self.assertIn("not known", operators[0].timing_stats._atomic_start_refusal)
            del decomposition.partner_cosets, decomposition.partner_decomposition
        with _clean(PARSEC_ATOMIC_START="auto"):
            small, operators = solver(4)
            gate_sector_starts(small, [10, 10])
            self.assertNotIn("gated_starts", operators[0].atomic_start.source.__dict__)
            self.assertIsNone(operator_atomic_start(operators[0], 10))
        with _clean(PARSEC_ATOMIC_START="auto", PARSEC_ATOMIC_START_MIN_SIZE="4000"):
            # 300 x 10 below the floor beside 300 x 20 above it: the gate gives both their starts
            mixed, operators = solver(4)
            gate_sector_starts(mixed, [10, 20])
            self.assertIsNotNone(operator_atomic_start(operators[0], 10))
            self.assertIsNotNone(operator_atomic_start(operators[1], 20))


if __name__ == "__main__":
    unittest.main()
