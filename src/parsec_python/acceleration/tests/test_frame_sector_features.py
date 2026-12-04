"""Spin, libxc and LDA+U in the sectors of the frame of the grid indices and of wires and slabs.

Since 2026-11-28 a cell whose sectors are those of the frame of its grid indices (``PARSEC_OBLIQUE_SECTORS=auto``: an
oblique cell, the general grid of the Fortran-derived routines, a hexagonal slab) and a wire or slab
(``PARSEC_SLAB_WIRE_SECTORS=auto``) take collinear spin, a libxc LDA or GGA and (a bulk cell) TS and unpolarized LDA+U
where the switches of the Gamma route of an orthorhombic cell take them (``driver._frame_feature_refusal``).  The
operations of those sectors act on the grid indices (``W``); the Cartesian ones are ``S W S^-1``.  The model tests
(CPU) check what turns them: test 2 of the spin guard (``spin_sectors.atom_group_images``), the spin-flip operation
(``spin_flip.detect_spin_flip``) and the d harmonics of LDA+U (``hubbard_device``); the SCF tests (A100) the energies
of the sectors against the full grid of the same input.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import numpy as np

from parsec_python.Grid.confined import build_confined_periodic_grid, confined_lattice_vectors
from parsec_python.Grid.pbc import build_periodic_grid
from parsec_python.acceleration.SCF.spin_flip import detect_spin_flip
from parsec_python.acceleration.SCF.spin_sectors import (
    _periodic_atom_matrices,
    atom_group_images,
    guard_group_order,
)
from parsec_python.acceleration.Symmetry.oblique_frame import index_frame, needs_index_frame
from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.models import Atom, PeriodicCell, PeriodicGridSettings, SpeciesPotential

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
_ON = {"PARSEC_SLAB_WIRE_SECTORS": "auto", "PARSEC_OBLIQUE_SECTORS": "auto"}


def _bcc_cell(repeat=2, a=7.98, spacing=0.6):
    """Primitive bcc Na, ``repeat`` x ``repeat`` x ``repeat``, one atom per primitive cell."""

    primitive = np.array([[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2], [a / 2, a / 2, -a / 2]])
    atoms = []
    for i in range(repeat):
        for j in range(repeat):
            for k in range(repeat):
                atoms.append(Atom("Na", tuple(i * primitive[0] + j * primitive[1] + k * primitive[2])))
    cell = PeriodicCell(primitive * repeat)
    grid = build_periodic_grid(cell, PeriodicGridSettings(spacing=spacing, expansion_order=8))
    return grid, atoms


def _hcp_cell(a=6.06, c=9.83, spacing=0.6, labels=("H", "H")):
    """hcp, its origin at the inversion centre between the two atoms, the atoms named ``labels``."""

    vectors = np.array([[a, 0.0, 0.0], [-a / 2, a * 3**0.5 / 2, 0.0], [0.0, 0.0, c]])
    fractions = np.array([(1 / 3, 2 / 3, 1 / 4), (2 / 3, 1 / 3, 3 / 4)])
    origin = fractions.mean(axis=0) @ vectors
    atoms = [Atom(label, tuple(f @ vectors - origin)) for label, f in zip(labels, fractions)]
    grid = build_periodic_grid(PeriodicCell(vectors), PeriodicGridSettings(spacing=spacing, expansion_order=8))
    return grid, atoms


def _hexagonal_slab(a=4.648, n=2, spacing=0.4, radius=4.0):
    """A hexagonal slab of the Fortran-derived routines: graphene ``n`` x ``n``, an H atom on the C atom at the origin."""

    vectors = np.array([[a, 0.0], [-a / 2, a * 3**0.5 / 2]]) * n
    cell = PeriodicCell(confined_lattice_vectors([[*vectors[0], 0.0], [*vectors[1], 0.0]]))
    settings = PeriodicGridSettings(
        spacing=spacing, expansion_order=8, shift=(0.5, 0.5, 0.5), periodicity=2, confinement_radius=radius,
        fortran_routines=True,
    )
    grid = build_confined_periodic_grid(cell, settings)
    unit = np.array([[a, 0.0, 0.0], [-a / 2, a * 3**0.5 / 2, 0.0]])
    atoms = []
    for i in range(n):
        for j in range(n):
            shift = i * unit[0] + j * unit[1]
            atoms.append(Atom("C", tuple(shift)))
            atoms.append(Atom("C", tuple(shift + (unit[0] + 2 * unit[1]) / 3)))
    atoms.append(Atom("H", (0.0, 0.0, 2.1)))
    return grid, atoms


def _lattice_field(grid, atoms, width=1.3):
    """A field with the symmetry of the atoms: Gaussians on every atom and its lattice images (periodic axes)."""

    coordinates = np.asarray(grid.coordinates, dtype=np.float64)
    periodicity = int(getattr(grid, "periodicity", 3))
    lattice = np.asarray(grid.cell.lattice_vectors, dtype=np.float64)[:periodicity]
    shells = np.array(np.meshgrid(*[np.arange(-2, 3)] * periodicity, indexing="ij")).reshape(periodicity, -1).T
    field = np.zeros(grid.size)
    for atom in atoms:
        weight = 1.0 + 0.5 * (atom.symbol != "Na" and atom.symbol != "C")
        for image in shells @ lattice:
            difference = coordinates - (np.asarray(atom.position) + image)
            field += weight * np.exp(-np.sum(difference * difference, axis=1) / width)
    return field


class FrameGuardTests(unittest.TestCase):
    """Test 2 of the spin guard in the frame of the grid indices (``atom_group_images(frame=...)``)."""

    def assert_admissible_group(self, grid, atoms, frame, order):
        with mock.patch.dict(os.environ, _ON):
            images = atom_group_images(grid, atoms, frame=frame)
        self.assertEqual(guard_group_order(frame.frame_grid, images), order)
        admissible = {np.asarray(op, dtype=np.int8).tobytes() for op in frame.operations}
        field = _lattice_field(grid, atoms)
        for affine, rows in images:
            # every operation is one of the frame (an isometry of the cell that keeps its operators), and a field with
            # the symmetry of the atoms is invariant under it
            self.assertIn(np.rint(affine[:3, :3]).astype(np.int8).tobytes(), admissible)
            rotation = frame.cartesian(affine[:3, :3])
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
            np.testing.assert_allclose(field[rows], field, atol=1e-10)
        return images

    def test_a_bcc_cell(self) -> None:
        grid, atoms = _bcc_cell()
        self.assertTrue(needs_index_frame(grid))
        frame = index_frame(grid)
        # the 12 admissible signed permutations of the primitive bcc grid with the 8 translations of the 2^3 cell
        self.assert_admissible_group(grid, atoms, frame, 96)
        # on the oblique grid itself the Cartesian signed permutations of before acted on the grid indices as maps
        # that are no symmetry of the cell; the frame finds the operations about the origin of the cell
        self.assertIsNone(_periodic_atom_matrices(grid, atoms))
        self.assertIsNotNone(_periodic_atom_matrices(frame.frame_grid, frame.atoms(atoms), scale=frame.scale))

    def test_an_hcp_cell_with_two_labels(self) -> None:
        grid, atoms = _hcp_cell(labels=("H_a", "H_b"))
        frame = index_frame(grid)
        # the operations that keep each label: z -> -z with half the c axis, and its product with the in-plane mirror
        self.assert_admissible_group(grid, atoms, frame, 4)

    def test_a_hexagonal_slab(self) -> None:
        grid, atoms = _hexagonal_slab()
        self.assertTrue(needs_index_frame(grid))
        frame = index_frame(grid)
        # C3v about the H atom: the mirror of the frame through it (x <-> y of the grid indices), no z mirror
        images = self.assert_admissible_group(grid, atoms, frame, 2)
        self.assertEqual(np.rint(images[0][0][:3, :3]).astype(int).tolist(), [[0, -1, 0], [-1, 0, 0], [0, 0, 1]])

    def test_the_operations_about_the_origin_alone(self) -> None:
        # PARSEC_SPIN_GUARD_CELL_GROUP=off: the admissible signed permutations about the origin in the frame
        grid, atoms = _bcc_cell()
        frame = index_frame(grid)
        with mock.patch.dict(os.environ, {**_ON, "PARSEC_SPIN_GUARD_CELL_GROUP": "off"}):
            images = atom_group_images(grid, atoms, frame=frame)
        field = _lattice_field(grid, atoms)
        self.assertTrue(images)
        for matrix, rows in images:
            self.assertEqual(np.asarray(matrix).shape, (3, 3))
            np.testing.assert_allclose(field[rows], field, atol=1e-10)

    def test_a_frame_of_another_grid_is_refused(self) -> None:
        grid, atoms = _bcc_cell()
        other, _ = _bcc_cell(spacing=0.5)
        with self.assertRaises(ValueError):
            atom_group_images(grid, atoms, frame=index_frame(other))


class FrameSpinFlipTests(unittest.TestCase):
    """The spin-flip operation of two labels of opposite start polarization, found in the frame."""

    def species(self, folder):
        source = DATA / "H_POTRE.DAT"
        species = {}
        for label, polarization in (("H_a", 0.5), ("H_b", -0.5)):
            target = Path(folder) / f"{label}_POTRE.DAT"
            shutil.copy(source, target)
            species[label] = SpeciesPotential(
                path=target, local_angular_momentum=0, initial_spin_polarization=polarization
            )
        return species

    def test_the_inversion_of_an_hcp_cell(self) -> None:
        grid, atoms = _hcp_cell(labels=("H_a", "H_b"))
        frame = index_frame(grid)
        with tempfile.TemporaryDirectory() as folder:
            species = self.species(folder)
            # the Cartesian signed permutations do not map the oblique grid as they map the positions: no operation
            found, reason = detect_spin_flip(grid, atoms, species, electron_count=2.0)
            self.assertIsNone(found)
            found, reason = detect_spin_flip(grid, atoms, species, electron_count=2.0, frame=frame)
        self.assertIsNotNone(found, reason)
        rotation = frame.cartesian(found.matrix)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
        # the operation carries each atom onto the atom of the partner label (in bohr), and the forces turn Cartesian
        self.assertLess(found.atom_deviation(atoms), 1e-9)
        self.assertTrue(found.holds_for(atoms))
        moved = [Atom(atoms[0].symbol, tuple(np.asarray(atoms[0].position) + [0.01, 0.0, 0.0])), atoms[1]]
        self.assertFalse(found.holds_for(moved))
        forces = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]])
        down = found.down_forces(forces)
        np.testing.assert_allclose(down[found.atom_image[0]], rotation @ forces[0], atol=1e-12)
        # a field with the symmetry of the atoms (both labels alike) is mapped onto itself
        field = _lattice_field(grid, atoms)
        np.testing.assert_allclose(field[found.inverse_rows], field, atol=1e-10)


class FrameHubbardTests(unittest.TestCase):
    """The d harmonics of LDA+U turned by the Cartesian operations of sectors in the frame."""

    def test_the_group_average_of_a_frame(self) -> None:
        from parsec_python.acceleration.Hamiltonian.hubbard_device import sector_group_average

        grid, atoms = _bcc_cell()
        frame = index_frame(grid)
        operations = np.asarray(frame.operations, dtype=np.float64)
        reduction = SimpleNamespace(full_operations=operations, full_translations=None, index_frame=frame)
        projectors = SimpleNamespace(atom_indices=np.arange(len(atoms)))
        average = sector_group_average(projectors, reduction, atoms, grid)
        self.assertEqual(len(average.operations), len(frame.operations))
        for operation, rotation, (harmonics, image) in zip(operations, average.rotations, average.operations):
            np.testing.assert_allclose(rotation, frame.cartesian(operation), atol=1e-12)
            np.testing.assert_allclose(harmonics.T @ harmonics, np.eye(5), atol=1e-9)
            # the image of every atom under R (modulo the lattice of the cell)
            lattice = np.asarray(grid.cell.lattice_vectors, dtype=np.float64)
            for k, atom in enumerate(atoms):
                target = rotation @ np.asarray(atom.position)
                difference = np.linalg.solve(lattice.T, target - np.asarray(atoms[int(image[k])].position))
                np.testing.assert_allclose(difference, np.rint(difference), atol=1e-8)
        # a symmetric occupation matrix of every atom (the unit matrix) is its own average
        matrices = np.repeat(np.eye(5)[None], len(atoms), axis=0)
        np.testing.assert_allclose(average.occupations(matrices), matrices, atol=1e-12)


_AG_CELL = """\
Boundary_Conditions: bulk
Periodic_System: .true.
begin Cell_Shape
  0.0 3.86 3.86
  3.86 0.0 3.86
  3.86 3.86 0.0
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Grid_Spacing: 0.4
Expansion_Order: 8
States_Num: 10
Correlation_Type: ca
Coordinate_Unit: Cartesian_Bohr
Atom_Types_Num: 1
Atom_Type: Ag
Local_Component: s
ldaplusu_u 4.0 eV
begin Atom_Coord
  0.0 0.0 0.0
end Atom_Coord
"""


class FrameFeatureRouteTests(unittest.TestCase):
    """Which floors decide the sectors of LDA+U (and TS, libxc) of a cell in the frame of its grid indices."""

    def test_the_floor_of_the_cell_replaces_that_of_the_switch(self) -> None:
        from parsec_python.Input import parse_parsec_input
        from parsec_python.acceleration import driver

        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shutil.copy(DATA / "Ag_POTRE.DAT", Path(folder) / "Ag_POTRE.DAT")
            path = Path(folder) / "parsec.in"
            path.write_text(_AG_CELL, encoding="utf-8")
            problem = parse_parsec_input(path).problem
        # a primitive fcc cell (the frame of its grid indices) far below 2^26 grid points x states, the floor of
        # PARSEC_GAMMA_LDAU_SECTORS=auto: the route takes it (the floor of the cell decides in the driver)
        with mock.patch.dict(os.environ, _ON):
            self.assertIsNone(driver.periodic_sector_refusal(problem, features=True))
            self.assertTrue(driver._frame_feature_floors(problem, features=True))
            self.assertFalse(driver._frame_feature_floors(problem, features=False))
            self.assertIn("oblique", driver.periodic_sector_refusal(problem, features=False))
        with mock.patch.dict(os.environ, {**_ON, "PARSEC_GAMMA_LDAU_SECTORS": "off"}):
            self.assertIn("LDA+U", driver.periodic_sector_refusal(problem, features=True))
        with mock.patch.dict(os.environ, {"PARSEC_OBLIQUE_SECTORS": "off"}):
            # the route of before: an oblique cell keeps the full grid
            self.assertIn("oblique", driver.periodic_sector_refusal(problem, features=True))
            self.assertFalse(driver._frame_feature_floors(problem, features=True))


class FrameSpinFloorTests(unittest.TestCase):
    """The floors of a spin cell in the frame of its grid indices (``driver._cell_below_sector_floor``)."""

    def problem(self, *, oblique=True, opposite=False):
        from parsec_python.models import SCFSettings, SinglePointInput

        a = 7.98
        if oblique:
            vectors = np.array([[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2], [a / 2, a / 2, -a / 2]]) * 2
            atoms = [Atom("Na", (0.0, 0.0, 0.0)), Atom("Nb" if opposite else "Na", (a / 2, a / 2, a / 2))]
        else:
            vectors = np.diag([a, a, a])
            atoms = [Atom("Na", (0.0, 0.0, 0.0)), Atom("Nb" if opposite else "Na", (a / 2, a / 2, a / 2))]
        species = {
            "Na": SpeciesPotential(path=DATA / "Na_POTRE.DAT", local_angular_momentum=0, initial_spin_polarization=0.5),
            "Nb": SpeciesPotential(path=DATA / "Na_POTRE.DAT", local_angular_momentum=0, initial_spin_polarization=-0.5),
        }
        return SinglePointInput(
            atoms=atoms,
            pseudopotentials={label: species[label] for label in {atom.symbol for atom in atoms}},
            grid=PeriodicGridSettings(spacing=0.6, expansion_order=8),
            periodic_cell=PeriodicCell(vectors),
            scf=SCFSettings(number_of_states=8, spin_polarized=True),
        )

    def below(self, problem, *, floor, spin_floor):
        from parsec_python.acceleration import driver

        found, value, switch = driver._cell_below_sector_floor(
            problem, None, spin_polarized=True, floor=floor, spin_floor=spin_floor
        )
        return found is not None, value, switch

    def test_a_frame_cell_takes_the_floor_of_its_unpolarized_twin(self) -> None:
        with mock.patch.dict(os.environ, _ON):
            # below 2^24 grid points x states (the floor of PARSEC_PERIODIC_SECTOR_FLOOR=auto): the full grid
            self.assertEqual(self.below(self.problem(), floor=1 << 24, spin_floor=0),
                             (True, 1 << 24, "PARSEC_PERIODIC_SECTOR_FLOOR"))
            # an antiferromagnetic start keeps its sectors, as on an orthorhombic cell
            self.assertEqual(self.below(self.problem(opposite=True), floor=1 << 24, spin_floor=0)[0], False)
            # the spin floor applies to a frame cell too (before 2026-11-28 it was ignored there), the larger one wins
            self.assertEqual(self.below(self.problem(), floor=0, spin_floor=1 << 30),
                             (True, 1 << 30, "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"))
            self.assertEqual(self.below(self.problem(), floor=0, spin_floor=0)[0], False)
            # an orthorhombic cell keeps the spin floor alone (none by default), as before
            self.assertEqual(self.below(self.problem(oblique=False), floor=1 << 24, spin_floor=0)[0], False)
            self.assertEqual(self.below(self.problem(oblique=False), floor=0, spin_floor=1 << 30)[0], True)
        with mock.patch.dict(os.environ, {"PARSEC_OBLIQUE_SECTORS": "off"}):
            self.assertEqual(self.below(self.problem(), floor=1 << 24, spin_floor=0)[0], False)


_SPIN_CELL = """\
Boundary_Conditions: bulk
Periodic_System: .true.
begin Cell_Shape
{cell}
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Grid_Spacing: {spacing}
Expansion_Order: 8
States_Num: {states}
Convergence_Criterion: 1.0e-9
Diag_Tolerance: 1.0e-9
Fermi_Temp: 300.0
Correlation_Type: {xc}
Eigensolver: chebdav
Coordinate_Unit: Cartesian_Bohr
Spin_Polarization: .true.
{extra}
Atom_Types_Num: 1
Atom_Type: {symbol}
Local_Component: {local}
Initial_Spin_Polarization: {polarization}
begin Atom_Coord
{atoms}
end Atom_Coord
"""


@unittest.skipUnless(cupy_available(), "CUDA runtime is unavailable")
class FrameSpinSCFTests(unittest.TestCase):
    """Collinear spin in the sectors of the frame and of a slab against the full grid of the same input (A100)."""

    def run_both(self, text, files):
        from parsec_python.Input import parse_parsec_input
        from parsec_python.acceleration import driver

        results = {}
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for source, target in files:
                shutil.copy(DATA / source, Path(folder) / target)
            path = Path(folder) / "parsec.in"
            path.write_text(text, encoding="utf-8")
            problem = parse_parsec_input(path).problem
            for symmetry in ("off", "auto"):
                with mock.patch.dict(os.environ, {**_ON, "PARSEC_PERIODIC_SECTOR_FLOOR": "off"}):
                    system = driver.prepare_single_point(problem, backend="cupy", symmetry=symmetry)
                    results[symmetry] = (system, driver.run_scf(system))
        return results

    def assert_same(self, results):
        (_, off), (system, auto) = results["off"], results["auto"]
        self.assertTrue(off.converged and auto.converged)
        self.assertAlmostEqual(auto.energies.total, off.energies.total, delta=1.0e-8)
        for left, right in zip(off.spin, auto.spin):
            self.assertAlmostEqual(float(np.sum(left.occupations)), float(np.sum(right.occupations)), delta=1e-6)
        details = dict(auto.backend.details)
        self.assertNotIn("full grid", details["orbital_symmetry"])
        return details

    def test_an_o2_crystal_in_a_hexagonal_cell(self) -> None:
        # O2 along c in a hexagonal cell, the triplet: both channels in the sectors of the frame (D2h of the grid axes)
        a, c, d = 6.5, 8.0, 1.14
        cell = f"  {a} 0.0 0.0\n  {-a / 2} {a * 3**0.5 / 2:.10f} 0.0\n  0.0 0.0 {c}"
        text = _SPIN_CELL.format(
            cell=cell, spacing=0.3, states=8, xc="ca", extra="", symbol="O", local="p", polarization=0.3,
            atoms=f"  0.0 0.0 {d}\n  0.0 0.0 {-d}",
        )
        details = self.assert_same(self.run_both(text, [("spin_ca_O_POTRE.DAT", "O_POTRE.DAT")]))
        self.assertIn("frame of the grid indices", details["symmetry_detection"])

    def test_an_h_atom_in_a_slab(self) -> None:
        # one H atom per cell of a rectangular slab (Fortran-derived routines): one unpaired electron
        text = _SPIN_CELL.format(
            cell="  3.0 0.0\n  0.0 3.2", spacing=0.3, states=2, xc="ca", extra="Boundary_Sphere_Radius: 5.0",
            symbol="H", local="s", polarization=1.0, atoms="  0.0 0.0 0.0",
        ).replace("Boundary_Conditions: bulk\nPeriodic_System: .true.", "Boundary_Conditions: slab")
        text = text.replace("Lattice_Vector_Scale: 1.0 bohr\n", "")
        details = self.assert_same(self.run_both(text, [("H_POTRE.DAT", "H_POTRE.DAT")]))
        self.assertIn("axis-reflection", details["symmetry_detection"])


if __name__ == "__main__":
    unittest.main()
