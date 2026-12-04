"""Hybrids and meta-GGAs of oblique cells, slabs and wires in the Gamma sectors (``PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS``,
``PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS``, :mod:`parsec_python.acceleration.SCF.oblique_slab_functionals`).

The host tests check the switches, the routes and the meta-GGA terms of the sectors of the frame of an oblique cell
(the derivatives between the sectors, the vector fields at the orbit representatives and the weighted maps turn with
the Cartesian operations ``S W S^-1`` while the rows move with ``W``); the SCF tests (A100) compare the sectors with
the full grid of the same input.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np

from parsec_python.Grid.confined import build_confined_periodic_grid, confined_lattice_vectors
from parsec_python.Grid.pbc import build_periodic_grid
from parsec_python.acceleration.Hamiltonian import meta_gga_device
from parsec_python.acceleration.SCF import kpoint_sectors
from parsec_python.acceleration.SCF.oblique_slab_functionals import (
    DEFAULTS,
    HYBRID_SWITCH,
    META_GGA_SWITCH,
    oblique_slab_setting,
)
from parsec_python.acceleration.Symmetry.axis_reflection import (
    PointGroupReduction,
    SignedPermutationReduction,
    detect_point_group_reduction,
    periodic_abelian_reduction,
)
from parsec_python.acceleration.Symmetry.oblique_frame import index_frame
from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition
from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.models import (
    Atom,
    PeriodicCell,
    PeriodicGridSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)
from parsec_python.V_xc.meta_gga import grid_gradient

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
_ON = {"PARSEC_SLAB_WIRE_SECTORS": "auto", "PARSEC_OBLIQUE_SECTORS": "auto"}
_A = 10.26
_FCC = np.array([[0.0, _A / 2, _A / 2], [_A / 2, 0.0, _A / 2], [_A / 2, _A / 2, 0.0]])


def _turn(alpha=0.3, beta=0.2, gamma=0.1):
    """A rotation by Euler angles: a cell turned by it keeps no operation that is a Cartesian signed permutation."""

    cz, sz, cy, sy, cx, sx = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta), np.cos(gamma), np.sin(gamma)
    z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return z @ y @ x


def _silicon(xc="pbe0", *, fortran=False, lattice=_FCC):
    return SinglePointInput(
        atoms=[Atom("Si", (0.0, 0.0, 0.0)), Atom("Si", tuple(np.ones(3) @ lattice / 4))],
        pseudopotentials={"Si": SpeciesPotential(path=DATA / "Si_POTRE.DAT", local_angular_momentum=0)},
        grid=PeriodicGridSettings(spacing=0.6, expansion_order=8, fortran_routines=fortran),
        periodic_cell=PeriodicCell(np.asarray(lattice, dtype=float)),
        scf=SCFSettings(number_of_states=8, xc_functional=xc),
    )


def _hydrogen(periodicity, xc="pbe0"):
    vectors = [[3.0, 0.0, 0.0]] if periodicity == 1 else [[3.0, 0.0, 0.0], [0.0, 3.2, 0.0]]
    return SinglePointInput(
        atoms=[Atom("H", (0.0, 0.0, 0.7)), Atom("H", (0.0, 0.0, -0.7))],
        pseudopotentials={"H": SpeciesPotential(path=DATA / "H_POTRE.DAT", local_angular_momentum=0)},
        grid=PeriodicGridSettings(
            spacing=0.5, expansion_order=8, shift=(0.5, 0.5, 0.5), periodicity=periodicity, confinement_radius=4.0,
            fortran_routines=True,
        ),
        periodic_cell=PeriodicCell(confined_lattice_vectors(vectors)),
        scf=SCFSettings(number_of_states=2, xc_functional=xc),
    )


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        for name in (HYBRID_SWITCH, META_GGA_SWITCH):
            with self.subTest(name=name):
                self.assertEqual(DEFAULTS[name], "auto")
                for value, expected in (("", "auto"), ("Auto", "auto"), (" OFF ", "off"), ("0", "off"), ("no", "off")):
                    with mock.patch.dict(os.environ, {name: value}):
                        self.assertEqual(oblique_slab_setting(name), expected)
                with mock.patch.dict(os.environ):
                    os.environ.pop(name, None)
                    self.assertEqual(oblique_slab_setting(name), "auto")
                with mock.patch.dict(os.environ, {name: "on"}), self.assertRaisesRegex(ValueError, name):
                    oblique_slab_setting(name)

    def test_an_unknown_value_stops_the_preparation(self) -> None:
        from parsec_python.acceleration import driver

        for name in (HYBRID_SWITCH, META_GGA_SWITCH):
            with self.subTest(name=name), mock.patch.dict(os.environ, {name: "yes"}):
                with self.assertRaisesRegex(ValueError, name):
                    driver.prepare_single_point(_hydrogen(2, "ca"), backend="scipy")


class RouteTests(unittest.TestCase):
    """What the route of the sectors takes (``driver.periodic_sector_refusal`` in one process)."""

    def refusal(self, problem, *, hybrid_sectors=True, features=True, environment=None):
        from parsec_python.acceleration.driver import periodic_sector_refusal

        values = {**_ON, "PARSEC_GAMMA_META_GGA_FLOOR": "0", **(environment or {})}
        with mock.patch.dict(os.environ, values):
            return periodic_sector_refusal(problem, hybrid_sectors=hybrid_sectors, features=features)

    def test_a_hybrid_of_an_oblique_cell_and_of_a_slab(self) -> None:
        for name, problem in (("oblique", _silicon("pbe0")), ("hse06", _silicon("hse06")), ("slab", _hydrogen(2))):
            with self.subTest(name=name):
                self.assertIsNone(self.refusal(problem))
                self.assertIn("hybrid", self.refusal(problem, environment={HYBRID_SWITCH: "off"}))
                # below the floor of the Gamma hybrids (driver._gamma_hybrid_in_sectors) and on several ranks
                self.assertIn("hybrid", self.refusal(problem, hybrid_sectors=False))
                self.assertIsNotNone(self.refusal(problem, features=False))
        # a wire has no exchange kernel; Fortran's general grid keeps the reference solver; spin keeps its route
        self.assertIn("hybrid", self.refusal(_hydrogen(1)))
        self.assertIn("hybrid", self.refusal(_silicon("pbe0", fortran=True)))
        spin = _silicon("pbe0")
        self.assertIn("spin", self.refusal(replace(spin, scf=replace(spin.scf, spin_polarized=True))))

    def test_a_meta_gga(self) -> None:
        for name, problem in (
            ("oblique", _silicon("scan")),
            ("turned", _silicon("scan", lattice=_FCC @ _turn().T)),
            ("slab", _hydrogen(2, "scan")),
            ("wire", _hydrogen(1, "scan")),
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.refusal(problem, hybrid_sectors=False))
                self.assertIn("meta-GGA", self.refusal(problem, environment={META_GGA_SWITCH: "off"}))
                self.assertIn(
                    "meta-GGA", self.refusal(problem, environment={"PARSEC_GAMMA_META_GGA_SECTORS": "off"})
                )
                # the floor of the Gamma meta-GGAs (counted on the points of the cylinder or slab of a wire or slab);
                # under the auto value of PARSEC_PERIODIC_SECTOR_FLOOR too, a wire or slab takes the rule of its
                # sectors instead (driver._wire_slab_sector_shortfall)
                self.assertIn("meta-GGA", self.refusal(problem, environment={"PARSEC_GAMMA_META_GGA_FLOOR": "auto"}))
                both = {"PARSEC_GAMMA_META_GGA_FLOOR": "auto", "PARSEC_PERIODIC_SECTOR_FLOOR": "auto"}
                if int(problem.grid.periodicity) == 3:
                    self.assertIn("meta-GGA", self.refusal(problem, environment=both))
                else:
                    self.assertIsNone(self.refusal(problem, environment=both))
                    former = {**both, "PARSEC_GAMMA_META_GGA_FLOOR": "former"}
                    self.assertIn("meta-GGA", self.refusal(problem, environment=former))
                self.assertIsNotNone(self.refusal(problem, features=False))
        self.assertIn("meta-GGA", self.refusal(_silicon("scan", fortran=True)))

    def test_the_semilocal_routes_are_unchanged(self) -> None:
        for problem in (_silicon("ca"), _silicon("pbe"), _hydrogen(2, "ca"), _hydrogen(1, "pbe")):
            for value in ("auto", "off"):
                with self.subTest(xc=problem.scf.xc_functional, periodicity=problem.grid.periodicity, value=value):
                    self.assertIsNone(
                        self.refusal(problem, environment={HYBRID_SWITCH: value, META_GGA_SWITCH: value})
                    )

    def test_the_floor_of_a_slab_counts_its_points(self) -> None:
        from parsec_python.acceleration.SCF.gamma_features import basis_entries
        from parsec_python.acceleration.SCF.gamma_hybrid_route import periodic_grid_points

        problem = _hydrogen(2, "scan")
        with mock.patch.dict(os.environ, _ON):
            self.assertEqual(basis_entries(problem), periodic_grid_points(problem) * 2)
            self.assertGreater(periodic_grid_points(problem), 100)

    def test_the_rule_of_the_sectors_of_a_meta_gga_wire_or_slab(self) -> None:
        # PARSEC_PERIODIC_SECTOR_FLOOR=auto: solved sectors of META_GGA_WIRE_SLAB_SECTOR_ENTRIES grid points x states
        # (three or more) for a meta-GGA, of WIRE_SLAB_SECTOR_ENTRIES for a native LDA or GGA and under the switch's off
        from types import SimpleNamespace

        from parsec_python.acceleration import driver
        from parsec_python.acceleration.SCF.oblique_slab_functionals import META_GGA_WIRE_SLAB_SECTOR_ENTRIES

        meta, semilocal = _hydrogen(2, "scan"), _hydrogen(2, "pbe")
        floor = {**_ON, "PARSEC_PERIODIC_SECTOR_FLOOR": "auto"}

        def shortfall(case, entries, sectors, environment=None):
            with mock.patch.dict(os.environ, {**floor, **(environment or {})}):
                rows = int(np.ceil(entries * sectors / 2))  # (2 states)
                return driver._wire_slab_sector_shortfall(
                    case, SimpleNamespace(size=rows), SimpleNamespace(group_order=sectors), None
                )

        with mock.patch.dict(os.environ, floor):
            self.assertEqual(driver._cell_sector_floor(meta, 1 << 24), 3 * META_GGA_WIRE_SLAB_SECTOR_ENTRIES)
            self.assertEqual(driver._cell_sector_floor(semilocal, 1 << 24), driver.WIRE_SLAB_FLOOR_ENTRIES)
        with mock.patch.dict(os.environ, {**floor, META_GGA_SWITCH: "off"}):
            self.assertEqual(driver._cell_sector_floor(meta, 1 << 24), driver.WIRE_SLAB_FLOOR_ENTRIES)
        self.assertIsNone(shortfall(meta, META_GGA_WIRE_SLAB_SECTOR_ENTRIES, 16))
        below = shortfall(meta, 0.9 * META_GGA_WIRE_SLAB_SECTOR_ENTRIES, 16)
        self.assertIn(str(META_GGA_WIRE_SLAB_SECTOR_ENTRIES), below)
        self.assertIsNotNone(shortfall(meta, 100 * META_GGA_WIRE_SLAB_SECTOR_ENTRIES, 2))
        self.assertIsNotNone(shortfall(semilocal, META_GGA_WIRE_SLAB_SECTOR_ENTRIES, 16))
        self.assertIsNotNone(shortfall(meta, META_GGA_WIRE_SLAB_SECTOR_ENTRIES, 16, {META_GGA_SWITCH: "off"}))

    def test_an_oblique_hybrid_below_the_floor_keeps_its_full_grid_forces(self) -> None:
        from parsec_python.acceleration import driver

        with mock.patch.dict(os.environ, _ON):
            self.assertFalse(
                driver._gamma_hybrid_full_grid_forces(
                    _silicon("pbe0"), None, sector_forces=True, symmetry_mode="auto", periodic_symmetry_mode="auto"
                )
            )
            with mock.patch.object(kpoint_sectors, "_MINIMUM_ENTRIES", 0):
                self.assertTrue(driver._gamma_hybrid_in_sectors(_silicon("pbe0"), None))


def _symmetrized(reduction, values):
    full_to_wedge = np.asarray(reduction.full_to_wedge)
    sums = np.bincount(full_to_wedge, weights=values, minlength=int(reduction.wedge_size))
    counts = np.bincount(full_to_wedge, minlength=int(reduction.wedge_size))
    return (sums / counts)[full_to_wedge]


class FrameMetaGGATests(unittest.TestCase):
    """The meta-GGA terms of the sectors of the frame of an oblique cell against the full grid (host)."""

    def check(self, grid, atoms, *, weighted):
        frame = index_frame(grid)
        tolerance = frame.tolerance(1.0e-7)
        abelian = SignedPermutationReduction.detect(frame.frame_grid, frame.atoms(atoms), atom_tolerance=tolerance)
        if weighted:
            reduction = detect_point_group_reduction(
                frame.frame_grid, frame.atoms(atoms), abelian, atom_tolerance=tolerance, sector_cost=0.0
            )
            self.assertIsInstance(reduction, PointGroupReduction)
        else:
            reduction = periodic_abelian_reduction(
                frame.frame_grid, frame.atoms(atoms), abelian, atom_tolerance=tolerance
            )
        self.assertGreater(int(reduction.group_order), 1)
        object.__setattr__(reduction, "index_frame", frame)
        decomposition = ReflectionRepresentationDecomposition.build(frame.frame_grid, reduction)
        # (raises where a reduced derivative is not exact)
        derivatives = meta_gga_device.sector_derivatives(grid, decomposition)
        gradient = grid_gradient(grid).matrices
        orbits = reduction
        fields = None
        if weighted:
            from parsec_python.acceleration.Symmetry.field_orbits import field_orbit_reduction

            fields = field_orbit_reduction(reduction)
            orbits = fields if fields is not None else reduction
        rng = np.random.default_rng(20261128)
        potential = _symmetrized(orbits, rng.standard_normal(grid.size))
        # x^T U^T (sum_c G_c^T diag(v) G_c) U x of the full grid against the sum over the derivatives of the sector
        for representation, pieces in derivatives.items():
            if decomposition.sector_size(representation) == 0:
                continue
            x = rng.standard_normal(decomposition.sector_size(representation))
            full = decomposition.expand_vector(x, representation)
            exact = sum(float((matrix @ full) @ (potential * (matrix @ full))) for matrix in gradient)
            reduced = 0.0
            for piece in pieces:
                rows = meta_gga_device.target_orbit_indices(decomposition, piece.target)
                y = piece.matrix @ x
                reduced += float(y @ (potential[np.asarray(reduction.representative_rows)[rows]] * y))
            self.assertLess(abs(reduced - exact), 1.0e-10 * max(1.0, abs(exact)))
        # the gradient of an invariant field turns with the Cartesian operations: kept at the representatives
        g = np.stack([matrix @ potential for matrix in gradient])
        vectors = meta_gga_device.orbit_vector_fields(grid, reduction)
        np.testing.assert_allclose(vectors.expand(vectors.reduce(g)), g, rtol=0.0, atol=1.0e-9 * np.max(np.abs(g)))
        if weighted:
            for layout in (reduction, fields):
                if layout is None:
                    continue
                maps = meta_gga_device.WeightedOrbitMaps(grid, reduction, layout)
                averaged = maps.vector_average(g[:, np.asarray(reduction.representative_rows)])
                np.testing.assert_allclose(
                    averaged, g[:, np.asarray(layout.representative_rows)], rtol=0.0, atol=1.0e-12 * np.max(np.abs(g))
                )
                if layout is fields:
                    np.testing.assert_allclose(
                        maps.vector_to_subgroup(g[:, np.asarray(fields.representative_rows)]),
                        g[:, np.asarray(reduction.representative_rows)], rtol=0.0, atol=1.0e-12 * np.max(np.abs(g)),
                    )
        return reduction

    def test_a_turned_fcc_cell(self) -> None:
        # primitive fcc Si 2x2x2 turned by Euler angles: no operation of its frame is a Cartesian signed permutation
        turn = _turn()
        lattice = _FCC @ turn.T
        atoms = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    shift = i * lattice[0] + j * lattice[1] + k * lattice[2]
                    for sign in (1.0, -1.0):
                        atoms.append(Atom("Si", tuple(shift + sign * (turn @ (np.ones(3) * _A / 8)))))
        grid = build_periodic_grid(PeriodicCell(2.0 * lattice), PeriodicGridSettings(spacing=0.9, expansion_order=4))
        frame = index_frame(grid)
        turned = [frame.cartesian(op) for op in frame.operations]
        self.assertFalse(all(np.allclose(op, np.round(op)) for op in turned))
        self.check(grid, atoms, weighted=False)
        self.check(grid, atoms, weighted=True)

    def test_a_typed_hexagonal_cell_and_a_hexagonal_slab(self) -> None:
        # hcp Mg typed to ten decimals (S W S^-1 an isometry to about 1e-11), and a hexagonal h-BN slab
        a, c = 6.06, 9.83
        vectors = np.round(np.array([[a, 0.0, 0.0], [-a / 2, a * 3**0.5 / 2, 0.0], [0.0, 0.0, c]]), 10)
        middle = (np.array([1 / 3, 2 / 3, 1 / 4]) + np.array([2 / 3, 1 / 3, 3 / 4])) / 2
        fractions = [np.array([1 / 3, 2 / 3, 1 / 4]) - middle, np.array([2 / 3, 1 / 3, 3 / 4]) - middle]
        grid = build_periodic_grid(PeriodicCell(vectors), PeriodicGridSettings(spacing=0.7, expansion_order=4))
        self.check(grid, [Atom("Mg", tuple(f @ vectors)) for f in fractions], weighted=False)
        b = 4.73
        slab_vectors = [[b, 0.0, 0.0], [-b / 2, round(b * 3**0.5 / 2, 10), 0.0]]
        slab = build_confined_periodic_grid(
            PeriodicCell(confined_lattice_vectors(slab_vectors)),
            PeriodicGridSettings(spacing=0.5, expansion_order=4, shift=(0.5, 0.5, 0.5), periodicity=2,
                                 confinement_radius=3.0, fortran_routines=True),
        )
        nitrogen = np.array([1 / 3, 2 / 3, 0.0]) @ np.array(slab_vectors + [[0.0, 0.0, 1.0]])
        self.check(slab, [Atom("B", (0.0, 0.0, 0.0)), Atom("N", tuple(nitrogen))], weighted=False)

    def test_the_operations_of_a_box_are_unchanged(self) -> None:
        # without a frame the operations, the rows they move and the grid are those of the reduction itself
        grid = build_periodic_grid(
            PeriodicCell(np.diag([_A, _A, _A])), PeriodicGridSettings(spacing=0.9, expansion_order=4)
        )
        atoms = [Atom("Si", tuple(p)) for p in (np.array([0.0, 0.0, 0.0]), np.ones(3) * _A / 4)]
        reduction = SignedPermutationReduction.detect(grid, atoms, atom_tolerance=1.0e-7)
        self.assertIsNone(meta_gga_device.index_frame_of(reduction))
        self.assertIs(meta_gga_device.row_grid(grid, reduction), grid)
        np.testing.assert_array_equal(
            meta_gga_device.cartesian_operations(reduction), meta_gga_device.index_operations(reduction)
        )


_HEXAGONAL_SI = (
    "Boundary_Conditions: bulk\nPeriodic_System: .true.\nbegin Cell_Shape\n  7.257 0.0 0.0\n"
    "  -3.6285 6.2847463553 0.0\n  0.0 0.0 11.96\nend Cell_Shape\nLattice_Vector_Scale: 1.0 bohr\n"
    "Grid_Spacing: 0.55\nExpansion_Order: 8\nStates_Num: 12\nConvergence_Criterion: 1.0e-10\nDiag_Tolerance: 1.0e-10\n"
    "Fermi_Temp: 300.0\nCorrelation_Type: {xc}\nEigensolver: chebdav\n"
    "Coordinate_Unit: Cartesian_Bohr\n{extra}Atom_Types_Num: 1\nAtom_Type: Si\nLocal_Component: s\nbegin Atom_Coord\n"
    "  0.0 4.1898309035 {z0}\n  3.6285 2.0949154518 5.98\n  0.0 4.1898309035 4.485\n  3.6285 2.0949154518 10.465\n"
    "end Atom_Coord\n"
)
_GRAPHENE = (
    "Boundary_Conditions: slab\nPeriodic_System: .true.\nbegin Cell_Shape\n  4.648 0.0 0.0\n  -2.324 4.0252860768 0.0\n"
    "end Cell_Shape\nBoundary_Sphere_Radius: 5.0\nLattice_Vector_Scale: 1.0 bohr\nGrid_Spacing: 0.35\n"
    "Expansion_Order: 8\nStates_Num: 6\nConvergence_Criterion: 1.0e-10\nDiag_Tolerance: 1.0e-10\nFermi_Temp: 300.0\n"
    "Correlation_Type: {xc}\n{extra}Eigensolver: chebdav\nCoordinate_Unit: Cartesian_Bohr\nAtom_Types_Num: 1\n"
    "Atom_Type: C\nLocal_Component: p\nbegin Atom_Coord\n  0.0 2.6835240512 0.0\n  2.324 1.3417620256 0.0\n"
    "end Atom_Coord\n"
)
#: the Fock-loop stop of the hybrids of these inputs
_EXX = "Exx_Tolerance: 1e-10 Ry\n"
_CHAIN = (
    "Boundary_Conditions: wire\nPeriodic_System: .true.\nbegin Cell_Shape\n  4.9 0.0 0.0\nend Cell_Shape\n"
    "Boundary_Sphere_Radius: 5.0\nLattice_Vector_Scale: 1.0 bohr\nGrid_Spacing: 0.35\nExpansion_Order: 8\n"
    "States_Num: 8\nConvergence_Criterion: 1.0e-10\nDiag_Tolerance: 1.0e-10\nFermi_Temp: 300.0\nCorrelation_Type: scan\n"
    "Eigensolver: chebdav\nCoordinate_Unit: Cartesian_Bohr\nAtom_Types_Num: 1\nAtom_Type: C\nLocal_Component: p\n"
    "begin Atom_Coord\n  -1.225 0.0 0.0\n  1.225 0.0 0.0\nend Atom_Coord\n"
)


def _input(folder: Path, text: str, files) -> Path:
    for source, target in files:
        shutil.copy(DATA / source, folder / target)
    path = folder / "parsec.in"
    path.write_text(text, encoding="utf-8")
    return path


@unittest.skipUnless(cupy_available(), "CUDA runtime is unavailable")
class SectorSCFTests(unittest.TestCase):
    """The sectors of the same input against its full grid (A100; the floors off)."""

    def run_both(self, text, files, *, forces=False):
        from parsec_python.Input import parse_parsec_input
        from parsec_python.acceleration import driver
        from parsec_python.acceleration.Forces.sector_symmetry import sector_symmetry_operations

        results, computed = {}, {}
        environment = {**_ON, "PARSEC_PERIODIC_SECTOR_FLOOR": "off", "PARSEC_GAMMA_META_GGA_FLOOR": "0"}
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            problem = parse_parsec_input(_input(Path(folder), text, files)).problem
            for route in ("off", "auto"):
                values = {**environment, HYBRID_SWITCH: route, META_GGA_SWITCH: route}
                with mock.patch.dict(os.environ, values), mock.patch.object(kpoint_sectors, "_MINIMUM_ENTRIES", 0):
                    system = driver.prepare_single_point(problem, backend="cupy", sector_forces=forces)
                    results[route] = driver.run_scf(system)
                    if forces:
                        operations = sector_symmetry_operations(system)
                        self.assertEqual(operations is not None, route == "auto")
                        computed[route] = driver.compute_forces(
                            system, results[route], symmetrize=operations is not None
                        ).symmetrized
        off, auto = results["off"], results["auto"]
        self.assertTrue(off.converged and auto.converged)
        self.assertAlmostEqual(auto.energies.total, off.energies.total, delta=1.0e-8)
        details = dict(auto.backend.details)
        self.assertNotIn("full grid", details["orbital_symmetry"])
        self.assertIn("full grid", dict(off.backend.details)["orbital_symmetry"])
        if forces:
            self.assertGreater(float(np.max(np.abs(computed["off"]))), 1.0e-3)
            np.testing.assert_allclose(computed["auto"], computed["off"], rtol=0.0, atol=1.0e-7)
        return details

    def test_a_hybrid_of_a_hexagonal_cell(self) -> None:
        for xc in ("pbe0", "hse06"):
            with self.subTest(xc=xc):
                text = _HEXAGONAL_SI.format(xc=xc, extra=_EXX, z0="0.0")
                details = self.run_both(text, [("Si_POTRE.DAT", "Si_POTRE.DAT")])
                self.assertIn("frame of the grid indices", details["symmetry_detection"])

    def test_a_hybrid_of_a_hexagonal_slab(self) -> None:
        self.run_both(_GRAPHENE.format(xc="hse06", extra=_EXX), [("spin_ca_C_POTRE.DAT", "C_POTRE.DAT")])

    def test_a_meta_gga_of_a_hexagonal_cell_a_slab_and_a_wire(self) -> None:
        self.run_both(_HEXAGONAL_SI.format(xc="scan", extra="", z0="0.0"), [("Si_POTRE.DAT", "Si_POTRE.DAT")])
        self.run_both(_GRAPHENE.format(xc="scan", extra=""), [("spin_ca_C_POTRE.DAT", "C_POTRE.DAT")])
        self.run_both(_CHAIN, [("spin_ca_C_POTRE.DAT", "C_POTRE.DAT")])

    def test_a_meta_gga_of_a_turned_cell(self) -> None:
        # primitive fcc Si 2x2x2 turned off the axes (no operation of its frame a Cartesian signed permutation), in the
        # weighted sectors of its group with the half-cell translations
        turn = _turn()
        lattice = 2.0 * _FCC @ turn.T
        positions = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    shift = (i * _FCC[0] + j * _FCC[1] + k * _FCC[2]) @ turn.T
                    for offset in (np.zeros(3), np.ones(3) * _A / 4):
                        fraction = np.linalg.solve(lattice.T, shift + turn @ offset)
                        positions.append((fraction - np.floor(fraction + 1.0e-12)) @ lattice)
        # (14 decimals: an atom on a face of the cell stays inside it to the 1e-12 of the test of the default routines)
        rows = lambda values: "".join("  " + " ".join(f"{v:.14f}" for v in row) + "\n" for row in values)  # noqa: E731
        text = (
            "Boundary_Conditions: bulk\nPeriodic_System: .true.\nbegin Cell_Shape\n" + rows(lattice)
            + "end Cell_Shape\nLattice_Vector_Scale: 1.0 bohr\nGrid_Spacing: 0.6\nExpansion_Order: 8\nStates_Num: 40\n"
            "Convergence_Criterion: 1.0e-10\nDiag_Tolerance: 1.0e-10\nFermi_Temp: 300.0\nCorrelation_Type: scan\n"
            "Eigensolver: chebdav\nCoordinate_Unit: Cartesian_Bohr\nAtom_Types_Num: 1\nAtom_Type: Si\n"
            "Local_Component: s\nbegin Atom_Coord\n" + rows(positions) + "end Atom_Coord\n"
        )
        details = self.run_both(text, [("Si_POTRE.DAT", "Si_POTRE.DAT")])
        self.assertIn("frame of the grid indices", details["symmetry_detection"])

    def test_the_forces_of_a_hexagonal_cell(self) -> None:
        for xc in ("pbe0", "scan"):
            with self.subTest(xc=xc):
                extra = "Calculate_Force: .true.\n" + (_EXX if xc == "pbe0" else "")
                text = _HEXAGONAL_SI.format(xc=xc, extra=extra, z0="0.05")
                self.run_both(text, [("Si_POTRE.DAT", "Si_POTRE.DAT")], forces=True)


if __name__ == "__main__":
    unittest.main()
