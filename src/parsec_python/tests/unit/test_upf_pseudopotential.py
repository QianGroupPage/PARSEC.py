"""Norm-conserving UPF tables (``Pseudopotential.upf``) on synthetic files written at test time.

The files hold smooth analytic tables on a linear mesh, two projectors per ``(l, j)`` (one pair of opposite signs, so
that the reader splits it), a block of ``D`` with an off-diagonal element in the scalar file.  The operator the code
builds from them (the Kleinman-Bylander projectors of ``build_nonlocal_projectors`` and the spin-orbit pairs of
``build_spin_orbit_projectors``, applied as the spinor Hamiltonian does) is compared, on the support of the atom, with
the operator of the file written out directly: ``sum_p D_p |beta_p Y_lm s> P_j <beta_p Y_lm' s'|`` with
``P_(l+1/2) = (l + 1 + L.sigma)/(2l + 1)`` and ``P_(l-1/2) = (l - L.sigma)/(2l + 1)``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import erf

from parsec_python.Eigensolvers.perturbative_soc import (
    build_spin_orbit_projectors,
    complex_spherical_harmonics,
)
from parsec_python.Grid.cluster import build_cluster_grid
from parsec_python.Hamiltonian.spinor_operator import apply_spin_orbit
from parsec_python.models import Atom, GridSettings, SpeciesPotential
from parsec_python.Pseudopotential.potre import read_parsec_pseudopotential
from parsec_python.Pseudopotential.upf import (
    read_upf_header,
    read_upf_pseudopotential,
    upf_correlation_label,
)
from parsec_python.V_ion import build_nonlocal_projectors, load_pseudopotentials

_ROOT = Path(__file__).resolve().parents[4]
_AU_POTRE = _ROOT / "examples" / "0d_AuH" / "Au_POTRE.DAT"

_Z = 8.0
_RC = 1.6
_STEP = 0.01
_POINTS = 801
# (l, j, D, width of the Gaussian factor): two projectors per (l, j); the second p pair has opposite signs
_FULL = (
    (0, 0.5, 3.1, 1.0),
    (0, 0.5, -0.7, 2.5),
    (1, 0.5, -1.3, 1.2),
    (1, 1.5, -1.1, 1.1),
    (1, 0.5, 2.4, 2.0),
    (1, 1.5, -0.6, 2.2),
    (2, 1.5, -5.0, 0.9),
    (2, 2.5, -4.6, 0.95),
    (2, 1.5, 1.7, 1.8),
    (2, 2.5, 1.9, 1.7),
)
_SCALAR = ((0, None, 3.0, 1.0), (0, None, -0.8, 2.4), (1, None, -1.2, 1.1), (1, None, 2.2, 2.1), (2, None, -4.8, 0.9))
# an off-diagonal element in the block of l = 1 of the scalar file (indices 2, 3)
_SCALAR_COUPLING = 0.35


def _radii() -> np.ndarray:
    return _STEP * np.arange(_POINTS)


def _r_beta(l: int, width: float, cutoff: float = _RC) -> np.ndarray:
    r = _radii()
    values = np.where(r < cutoff, r ** (l + 1) * (cutoff - r) ** 4 * np.exp(-width * r * r), 0.0)
    return values


def _block(tag: str, values: np.ndarray, attributes: str = "") -> str:
    rows = "\n".join(" ".join(f"{value:.15E}" for value in values[i : i + 4]) for i in range(0, values.size, 4))
    return f'<{tag} type="real" size="{values.size}" columns="4"{attributes}>\n{rows}\n</{tag}>\n'


def write_upf(
    path: Path,
    *,
    fully_relativistic: bool,
    element: str = "Fe",
    functional: str = "PBE",
    cutoffs: dict[int, float] | None = None,
    local_only: bool = False,
    prefix: str = "",
) -> None:
    """A UPF v2 file of the analytic tables (``_FULL`` or ``_SCALAR``) at ``path``; ``cutoffs`` gives projector ``i``
    another cutoff radius than ``_RC``, ``local_only`` writes no projectors, ``prefix`` goes before ``<UPF``."""

    r = _radii()
    projectors = () if local_only else (_FULL if fully_relativistic else _SCALAR)
    cutoffs = cutoffs or {}
    with np.errstate(divide="ignore", invalid="ignore"):
        local = np.where(r > 0, -2.0 * _Z * erf(r / 0.8) / np.where(r > 0, r, 1.0), -4.0 * _Z / (np.sqrt(np.pi) * 0.8))
    alpha = 0.9
    rho_atom = 4.0 * np.pi * r * r * _Z * (alpha / np.pi) ** 1.5 * np.exp(-alpha * r * r)
    nlcc = 0.5 * np.exp(-4.0 * r * r)
    count = len(projectors)
    dij = np.zeros((count, count))
    for index, (_, _, value, _) in enumerate(projectors):
        dij[index, index] = value
    if not fully_relativistic and not local_only:
        dij[2, 3] = dij[3, 2] = _SCALAR_COUPLING
    text = [prefix + '<UPF version="2.0.1">\n<PP_INFO>\nsynthetic test table\n</PP_INFO>\n']
    text.append(
        f'<PP_HEADER generated="test" author="test" date="000000" comment="" element="{element}" pseudo_type="NC" '
        f'relativistic="{"full" if fully_relativistic else "scalar"}" is_ultrasoft="F" is_paw="F" is_coulomb="F" '
        f'has_so="{"T" if fully_relativistic else "F"}" has_wfc="F" has_gipaw="F" core_correction="T" '
        f'functional="{functional}" z_valence="{_Z:.2f}" total_psenergy="0.0" rho_cutoff="8.0" l_max="2" '
        f'l_local="-1" mesh_size="{_POINTS}" number_of_wfc="3" number_of_proj="{count}"/>\n'
    )
    text.append("<PP_MESH>\n" + _block("PP_R", r) + _block("PP_RAB", np.full(_POINTS, _STEP)) + "</PP_MESH>\n")
    text.append(_block("PP_LOCAL", local))
    text.append("<PP_NONLOCAL>\n")
    for index, (l, _, _, width) in enumerate(projectors):
        cutoff = cutoffs.get(index, _RC)
        last = int(np.searchsorted(r, cutoff)) + 1
        text.append(_block(
            f"PP_BETA.{index + 1}", _r_beta(l, width, cutoff),
            f' index="{index + 1}" angular_momentum="{l}" cutoff_radius_index="{last}" cutoff_radius="{r[last - 1]:.6f}"',
        ))
    if count:
        text.append(_block("PP_DIJ", dij.reshape(-1)))
    text.append("</PP_NONLOCAL>\n<PP_PSWFC>\n")
    for index, (l, label) in enumerate(((0, "4S"), (1, "4P"), (2, "3D"))):
        u = r ** (l + 1) * np.exp(-1.2 * r)
        u /= np.sqrt(np.trapezoid(u * u, r))
        text.append(_block(f"PP_CHI.{index + 1}", u, f' index="{index + 1}" label="{label}" l="{l}" occupation="2.0"'))
    text.append("</PP_PSWFC>\n" + _block("PP_NLCC", nlcc) + _block("PP_RHOATOM", rho_atom))
    if fully_relativistic:
        text.append("<PP_SPIN_ORB>\n")
        for index, (l, j, _, _) in enumerate(projectors):
            text.append(f'<PP_RELBETA.{index + 1} index="{index + 1}" lll="{l}" jjj="{j}"/>\n')
        for index, l in enumerate((0, 1, 2)):
            text.append(f'<PP_RELWFC.{index + 1} index="{index + 1}" lchi="{l}" jchi="{l + 0.5}" nn="{index + 1}"/>\n')
        text.append("</PP_SPIN_ORB>\n")
    text.append("</UPF>\n")
    path.write_text("".join(text), encoding="utf-8")


def _l_dot_sigma(l: int) -> np.ndarray:
    """``L.sigma`` in the basis ``(m, s)``, ``m = -l..l`` (Condon-Shortley), ``s = up, down``: index ``2 (m + l) + s``."""

    size = 2 * (2 * l + 1)
    matrix = np.zeros((size, size))
    for m in range(-l, l + 1):
        up, down = 2 * (m + l), 2 * (m + l) + 1
        matrix[up, up] = m
        matrix[down, down] = -m
        if m < l:  # <m+1, down| L+ sigma- |m, up>
            target = 2 * (m + 1 + l) + 1
            value = np.sqrt(l * (l + 1) - m * (m + 1))
            matrix[target, up] = value
            matrix[up, target] = value
    return matrix


class UpfReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.full = root / "full" / "Fe.upf"
        cls.scalar = root / "scalar" / "Fe.upf"
        for path, relativistic in ((cls.full, True), (cls.scalar, False)):
            path.parent.mkdir()
            write_upf(path, fully_relativistic=relativistic)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_header_and_tables(self) -> None:
        header = read_upf_header(self.full)
        self.assertTrue(header.fully_relativistic)
        self.assertEqual(header.local_channel, 3)
        self.assertEqual(upf_correlation_label("PBE"), "pb")
        self.assertEqual(upf_correlation_label("SLA PZ NOGX NOGC"), "ca")
        potential = read_upf_pseudopotential(self.full)
        r = potential.radii
        self.assertTrue(potential.on_log_mesh)
        local = -2.0 * _Z * erf(r / 0.8) / r
        self.assertLess(np.max(np.abs(potential.channel_potentials[3] - local)), 1.0e-7)
        first = potential.upf_projectors[0]
        exact = np.where(r <= _RC, r * (_RC - r) ** 4 * np.exp(-1.0 * r * r), 0.0) / r
        self.assertEqual((first.angular_momentum, first.total_angular_momentum, first.coefficient), (0, 0.5, 3.1))
        # (the spline of r beta / r reaches below the first positive radius of the file by extrapolation: 3e-7 there)
        self.assertLess(np.max(np.abs(first.table - exact)), 1.0e-6 * np.max(np.abs(exact)))
        self.assertAlmostEqual(potential.projector_support_radius, float(r[np.searchsorted(r, _RC)]), places=12)
        electrons = np.trapezoid(4.0 * np.pi * r * r * potential.valence_density, r)
        self.assertAlmostEqual(electrons, _Z, delta=1.0e-4)  # (the trapezoid on the logarithmic mesh)
        self.assertTrue(potential.has_spin_orbit_channels)
        with self.assertRaises(ValueError):
            potential.radial_projector(1, 3)

    def test_scalar_file_diagonalizes_its_block(self) -> None:
        potential = read_upf_pseudopotential(self.scalar)
        values = sorted(p.coefficient for p in potential.upf_projectors if p.angular_momentum == 1)
        expected = np.linalg.eigvalsh(np.array([[-1.2, _SCALAR_COUPLING], [_SCALAR_COUPLING, 2.2]]))
        np.testing.assert_allclose(values, expected, rtol=0.0, atol=1.0e-12)
        # the operator of the block is kept: sum_p D_p beta_p beta_p^T against the file's form
        r = potential.radii
        file_betas = [np.where(r <= _RC, r * (_RC - r) ** 4 * np.exp(-width * r * r), 0.0) for width in (1.1, 2.1)]
        block = np.array([[-1.2, _SCALAR_COUPLING], [_SCALAR_COUPLING, 2.2]])
        reference = sum(block[i, j] * np.outer(file_betas[i], file_betas[j]) for i in range(2) for j in range(2))
        built = sum(p.coefficient * np.outer(p.table, p.table) for p in potential.upf_projectors if p.angular_momentum == 1)
        inside = r < _RC - 0.05
        self.assertLess(np.max(np.abs((built - reference)[np.ix_(inside, inside)])), 1.0e-6 * np.max(np.abs(reference)))
        with self.assertRaises(ValueError):
            read_upf_pseudopotential(self.scalar, spin_orbit=True)

    def test_pairs_and_channels(self) -> None:
        potential = read_upf_pseudopotential(self.full, spin_orbit=True)
        sets = potential.spin_orbit_pair_sets(3)
        # l = 1: one pair of equal signs, the second split into two (opposite signs); l = 2: two pairs
        self.assertEqual([sorted(item) for item in sets], [[1, 2], [1, 2], [1]])
        channels = potential.separable_channels(3)
        self.assertEqual([(c.angular_momentum, c.label_offset) for c in channels],
                         [(0, 0), (0, 1), (1, 0), (1, 3), (1, 6), (2, 0), (2, 5)])
        scalar = read_upf_pseudopotential(self.full, spin_orbit=False)
        self.assertEqual(len(scalar.separable_channels(3)), 10)
        self.assertEqual(scalar.spin_orbit_pair_sets(3), ())

    def test_potre_accessors_match_the_single_channel_methods(self) -> None:
        potential = read_parsec_pseudopotential(_AU_POTRE)
        for channel in potential.separable_channels(0):
            table, sign = potential.radial_projector(channel.angular_momentum, 0)
            self.assertEqual((channel.key, channel.label_offset, channel.sign), (channel.angular_momentum, 0, sign))
            np.testing.assert_array_equal(channel.table, table)
        (pair_set,) = potential.spin_orbit_pair_sets(0)
        for angular_momentum, (ion, spin_orbit, sign) in pair_set.items():
            expected = potential.spin_orbit_projectors(angular_momentum, 0)
            np.testing.assert_array_equal(ion, expected[0])
            np.testing.assert_array_equal(spin_orbit, expected[1])
            self.assertEqual(sign, expected[2])


class UpfOperatorTests(unittest.TestCase):
    """The operator built from a UPF table against the operator of the file written out."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "Fe.upf"
        write_upf(cls.path, fully_relativistic=True)
        cls.grid = build_cluster_grid(GridSettings(spacing=0.4, radius=3.0, expansion_order=4))
        cls.atoms = [Atom("Fe", [0.13, -0.07, 0.05])]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def _load(self, spin_orbit: bool):
        specifications = {"Fe": SpeciesPotential(self.path, 3, spin_orbit=spin_orbit, pseudopotential_format="upf")}
        potentials = load_pseudopotentials(specifications, xc_functional="pbe")
        return specifications, potentials

    def _support(self, potential) -> np.ndarray:
        distance = np.linalg.norm(self.grid.coordinates - np.asarray(self.atoms[0].position), axis=1)
        return np.flatnonzero(distance <= potential.projector_support_radius)

    def _reference(self, potential, rows: np.ndarray) -> np.ndarray:
        """The file's operator on the spinor rows ``(rows up, rows down)``: shape ``(2 n, 2 n)``."""

        relative = self.grid.coordinates[rows] - np.asarray(self.atoms[0].position)
        distance = np.linalg.norm(relative, axis=1)
        sqrt_dv = np.sqrt(self.grid.volume_element)
        size = rows.size
        result = np.zeros((2 * size, 2 * size), dtype=complex)
        for index, projector in enumerate(potential.upf_projectors):
            l, j, value = projector.angular_momentum, projector.total_angular_momentum, projector.coefficient
            # the file's beta, or the projector the grid filter made (sqrt|D| beta filtered)
            filtered = potential.filtered_projectors.get(("projector", index))
            table = projector.table if filtered is None else np.asarray(filtered) / np.sqrt(abs(value))
            radial = np.interp(distance, potential.radii, table, left=table[0], right=0.0)
            harmonics = (
                np.ones((size, 1), dtype=complex) / np.sqrt(4.0 * np.pi)
                if l == 0
                else complex_spherical_harmonics(l, relative)
            )
            vectors = sqrt_dv * radial[:, None] * harmonics  # (n, 2l+1)
            phi = np.zeros((2 * size, 2 * (2 * l + 1)), dtype=complex)  # columns 2(m + l) + s
            phi[:size, 0::2] = vectors
            phi[size:, 1::2] = vectors
            l_sigma = _l_dot_sigma(l)
            identity = np.eye(2 * (2 * l + 1))
            if l == 0:
                angular = identity
            elif j > l:
                angular = ((l + 1) * identity + l_sigma) / (2 * l + 1)
            else:
                angular = (l * identity - l_sigma) / (2 * l + 1)
            result += value * phi @ angular @ phi.conj().T
        return result

    def _built(self, specifications, potentials, rows: np.ndarray) -> np.ndarray:
        nonlocal_operator = build_nonlocal_projectors(self.grid, self.atoms, potentials, specifications)
        projectors = build_spin_orbit_projectors(self.grid, self.atoms, potentials, specifications)
        size = rows.size
        grid_size = self.grid.size
        block = np.zeros((2 * grid_size, 2 * size), dtype=complex)
        block[rows, np.arange(size)] = 1.0
        block[grid_size + rows, size + np.arange(size)] = 1.0
        matrix = nonlocal_operator.projectors.toarray()
        scalar = matrix @ (nonlocal_operator.signs[:, None] * matrix.T)
        result = np.zeros((2 * size, 2 * size), dtype=complex)
        result[:size, :size] = scalar[np.ix_(rows, rows)]
        result[size:, size:] = scalar[np.ix_(rows, rows)]
        if projectors:
            applied = apply_spin_orbit(projectors, block)
            result += np.concatenate((applied[rows], applied[grid_size + rows]), axis=0)
        return result, nonlocal_operator, projectors

    def test_spin_orbit_operator_is_the_file_operator(self) -> None:
        specifications, potentials = self._load(True)
        potential = potentials["Fe"]
        rows = self._support(potential)
        reference = self._reference(potential, rows)
        built, nonlocal_operator, projectors = self._built(specifications, potentials, rows)
        self.assertEqual(len(projectors), 3)
        self.assertEqual(len(set(nonlocal_operator.labels)), len(nonlocal_operator.labels))
        scale = np.max(np.abs(reference))
        self.assertLess(np.max(np.abs(built - reference)), 1.0e-12 * scale)
        self.assertLess(np.max(np.abs(built - built.conj().T)), 1.0e-12 * scale)

    def test_scalar_operator_is_the_spin_average(self) -> None:
        _, relativistic = self._load(True)
        rows = self._support(relativistic["Fe"])
        reference = self._reference(relativistic["Fe"], rows)
        size = rows.size
        average = 0.5 * (reference[:size, :size] + reference[size:, size:])
        specifications, potentials = self._load(False)
        built, _, projectors = self._built(specifications, potentials, rows)
        self.assertEqual(projectors, [])
        self.assertLess(np.max(np.abs(built[:size, :size] - average)), 1.0e-12 * np.max(np.abs(average)))
        self.assertLess(np.max(np.abs(built[:size, size:])), 1.0e-15)


    def test_filtered_projectors_keep_the_operator_form(self) -> None:
        """Under PARSEC_LOCAL_FILTER=all every projector of the file is filtered once; the scalar channels and the
        spin-orbit pairs are made of the filtered projectors, so the operator keeps the form of the file's."""

        from parsec_python.Pseudopotential.local_filter import apply_local_filters

        for spin_orbit in (True, False):
            specifications, potentials = self._load(spin_orbit)
            filtered = apply_local_filters(potentials, specifications, self.grid)
            potential = filtered["Fe"]
            self.assertEqual(sorted(potential.filtered_projectors), [("projector", i) for i in range(10)])
            rows = self._support(potential)
            reference = self._reference(potential, rows)
            built, _, _ = self._built(specifications, filtered, rows)
            size = rows.size
            if not spin_orbit:
                reference = 0.5 * (reference[:size, :size] + reference[size:, size:])
                built = built[:size, :size]
            self.assertLess(np.max(np.abs(built - reference)), 1.0e-12 * np.max(np.abs(reference)))


class UpfPeriodicTests(unittest.TestCase):
    def test_batched_periodic_projectors_are_the_reference(self) -> None:
        """The all-atoms builder of a periodic cell (acceleration/V_ion/periodic_projectors.py) gives the reference's
        matrix, signs and labels for a UPF species (several projectors per channel)."""

        from unittest import mock

        from parsec_python.acceleration.V_ion.periodic_projectors import batched_nonlocal_projectors
        from parsec_python.Grid.pbc import build_periodic_grid
        from parsec_python.models import PeriodicCell, PeriodicGridSettings
        from parsec_python.V_ion import ionic_potential

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Fe.upf"
            write_upf(path, fully_relativistic=True)
            side = 5.42
            lattice = side * np.eye(3)
            grid = build_periodic_grid(PeriodicCell(lattice), PeriodicGridSettings(spacing=side / 14, expansion_order=6))
            atoms = [Atom("Fe", [0.1, -0.05, 0.02]), Atom("Fe", [2.71, 2.75, 2.69])]
            for spin_orbit in (False, True):
                specifications = {"Fe": SpeciesPotential(path, 3, spin_orbit=spin_orbit, pseudopotential_format="upf",
                                                         use_spline=True)}
                potentials = load_pseudopotentials(specifications, xc_functional="pbe")
                batched = batched_nonlocal_projectors(grid, atoms, potentials, specifications, lattice)
                self.assertIsNotNone(batched)
                with mock.patch.object(ionic_potential, "_projector_provider", None):
                    reference = ionic_potential.build_nonlocal_projectors(grid, atoms, potentials, specifications, lattice)
                self.assertEqual(batched.labels, reference.labels)
                np.testing.assert_array_equal(batched.signs, reference.signs)
                difference = abs(batched.projectors - reference.projectors)
                self.assertLess(difference.max() if difference.nnz else 0.0, 1.0e-14)


class UpfForceTests(unittest.TestCase):
    """The projector gradients of a UPF table against central differences of the nonlocal energy of fixed orbitals."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "Fe.upf"
        write_upf(cls.path, fully_relativistic=True)
        cls.grid = build_cluster_grid(GridSettings(spacing=0.4, radius=3.0, expansion_order=4))
        rng = np.random.default_rng(7)
        smooth = np.exp(-0.3 * np.sum(cls.grid.coordinates**2, axis=1))
        cls.orbitals = smooth[:, None] * rng.standard_normal((cls.grid.size, 3))
        spinors = rng.standard_normal((2 * cls.grid.size, 3)) + 1j * rng.standard_normal((2 * cls.grid.size, 3))
        cls.spinors = np.concatenate((smooth, smooth))[:, None] * spinors
        cls.occupations = np.array([1.0, 0.7, 0.3])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def _setup(self, spin_orbit: bool):
        specifications = {
            "Fe": SpeciesPotential(self.path, 3, spin_orbit=spin_orbit, pseudopotential_format="upf", use_spline=True)
        }
        return specifications, load_pseudopotentials(specifications, xc_functional="pbe")

    def _energies(self, specifications, potentials, position):
        atoms = [Atom("Fe", position)]
        operator = build_nonlocal_projectors(self.grid, atoms, potentials, specifications)
        matrix = operator.projectors
        overlaps = matrix.T @ self.orbitals
        scalar = 2.0 * float(np.sum(self.occupations * np.sum(operator.signs[:, None] * overlaps**2, axis=0)))
        projectors = build_spin_orbit_projectors(self.grid, atoms, potentials, specifications)
        spin_orbit = 0.0
        if projectors:
            applied = apply_spin_orbit(projectors, self.spinors)
            spin_orbit = float(np.real(np.sum(self.occupations * np.sum(np.conj(self.spinors) * applied, axis=0))))
        return scalar, spin_orbit, operator, projectors, atoms

    def test_forces_are_the_slopes(self) -> None:
        from parsec_python.Forces.nonlocal_force import build_nonlocal_projector_gradients, nonlocal_forces
        from parsec_python.Forces.spin_orbit import build_spin_orbit_force_operator, spin_orbit_forces

        position = np.array([0.13, -0.07, 0.05])
        step = 1.0e-4
        for spin_orbit in (False, True):
            specifications, potentials = self._setup(spin_orbit)
            _, _, operator, projectors, atoms = self._energies(specifications, potentials, position)
            gradients = build_nonlocal_projector_gradients(self.grid, atoms, potentials, specifications)
            scalar_force = nonlocal_forces(operator, gradients, self.orbitals, self.occupations, 1)[0]
            if spin_orbit:
                force_operator = build_spin_orbit_force_operator(self.grid, atoms, potentials, specifications, projectors)
                orbit_force = spin_orbit_forces(force_operator, self.spinors, self.occupations, 1)[0]
            for axis in range(3):
                shift = np.zeros(3)
                shift[axis] = step
                plus = self._energies(specifications, potentials, position + shift)
                minus = self._energies(specifications, potentials, position - shift)
                slope = -(plus[0] - minus[0]) / (2.0 * step)
                self.assertLess(abs(scalar_force[axis] - slope), 1.0e-6 * max(1.0, abs(slope)))
                if spin_orbit:
                    slope = -(plus[1] - minus[1]) / (2.0 * step)
                    self.assertLess(abs(orbit_force[axis] - slope), 1.0e-6 * max(1.0, abs(slope)))


class UpfRobustnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self) -> None:
        self.folder.cleanup()

    def test_mixed_block_reaches_its_furthest_member(self) -> None:
        """A block of D that couples projectors of different cutoffs gives both diagonalized projectors the larger
        cutoff, and the operator of the block is the file's out to it."""

        path = self.root / "Fe.upf"
        write_upf(path, fully_relativistic=False, cutoffs={2: 1.8, 3: 1.4})
        potential = read_upf_pseudopotential(path)
        mixed = [p for p in potential.upf_projectors if p.angular_momentum == 1]
        self.assertEqual([p.cutoff for p in mixed], [1.8, 1.8])
        self.assertGreaterEqual(potential.projector_support_radius, 1.8)
        r = potential.radii
        betas = [np.where(r <= c, r * (c - r) ** 4 * np.exp(-w * r * r), 0.0) for w, c in ((1.1, 1.8), (2.1, 1.4))]
        block = np.array([[-1.2, _SCALAR_COUPLING], [_SCALAR_COUPLING, 2.2]])
        reference = sum(block[i, j] * np.outer(betas[i], betas[j]) for i in range(2) for j in range(2))
        built = sum(p.coefficient * np.outer(p.table, p.table) for p in mixed)
        self.assertLess(np.max(np.abs(built - reference)), 1.0e-6 * np.max(np.abs(reference)))

    def test_declaration_bom_and_bad_values(self) -> None:
        path = self.root / "Fe.upf"
        write_upf(path, fully_relativistic=True, prefix='﻿<?xml version="1.0" encoding="UTF-8"?>\n')
        self.assertTrue(read_upf_header(path).fully_relativistic)
        self.assertEqual(len(read_upf_pseudopotential(path).upf_projectors), 10)
        text = path.read_text(encoding="utf-8")
        broken = self.root / "broken.upf"
        broken.write_text(text.replace(' angular_momentum="1"', "", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "angular_momentum"):
            read_upf_pseudopotential(broken)
        first = text.index("<PP_LOCAL")
        number = text.index("\n", first) + 1
        broken.write_text(text[:number] + "nan " + text[number:], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not finite"):
            read_upf_pseudopotential(broken)


class UpfWireSlabTests(unittest.TestCase):
    """The compensating Gaussians of a wire or slab (``rcore`` of ``pseudo.f90``) for a UPF species."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.path = root / "with" / "Fe.upf"
        cls.local = root / "local" / "Fe.upf"
        for path, local_only in ((cls.path, False), (cls.local, True)):
            path.parent.mkdir()
            write_upf(path, fully_relativistic=True, local_only=local_only)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_core_radius_is_that_of_the_projectors(self) -> None:
        from parsec_python.V_ion.slab import _rcore
        from parsec_python.V_ion.wire_slab import fortran_core_radius, gaussian_width

        potential = read_upf_pseudopotential(self.path)
        cutoff = float(_radii()[int(np.searchsorted(_radii(), _RC))])
        self.assertEqual(potential.channel_cutoffs, {0: cutoff, 1: cutoff, 2: cutoff})
        self.assertAlmostEqual(_rcore(potential), cutoff, places=12)
        self.assertAlmostEqual(fortran_core_radius(potential), potential.projector_support_radius, places=12)
        self.assertGreater(gaussian_width(potential), 0.5)
        # a table without projectors: the radius from which r V_loc = -2 Z (erf(r/0.8)) to 1e-3
        (radius,) = read_upf_pseudopotential(self.local).channel_cutoffs.values()
        self.assertTrue(1.8 < radius < 1.95, radius)

    def test_compensating_charge_is_neutral_on_a_wire_and_a_slab(self) -> None:
        from parsec_python.Grid.confined import build_confined_periodic_grid, confined_lattice_vectors
        from parsec_python.models import PeriodicCell, PeriodicGridSettings
        from parsec_python.V_ion.wire_slab import short_range_local_potential

        specifications = {"Fe": SpeciesPotential(self.path, 3, pseudopotential_format="upf", use_spline=True)}
        potentials = load_pseudopotentials(specifications, xc_functional="pbe")
        atoms = [Atom("Fe", [0.11, -0.07, 0.05])]
        for vectors, periodicity in (([[5.6, 0.0, 0.0]], 1), ([[5.6, 0.0, 0.0], [0.0, 5.6, 0.0]], 2)):
            cell = PeriodicCell(confined_lattice_vectors(vectors))
            settings = PeriodicGridSettings(spacing=0.35, shift=(0.5, 0.5, 0.5), expansion_order=8,
                                            periodicity=periodicity, confinement_radius=6.0)
            grid = build_confined_periodic_grid(cell, settings)
            short = short_range_local_potential(grid, atoms, potentials, specifications)
            self.assertAlmostEqual(short.grid_charge, short.nominal_charge, delta=1.0e-5 * short.nominal_charge)


class UpfInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        write_upf(self.root / "Fe.upf", fully_relativistic=True)

    def tearDown(self) -> None:
        self.folder.cleanup()

    def _input(self, extra: str = "", species_extra: str = "") -> Path:
        text = (
            "Boundary_Sphere_Radius: 5.0\nGrid_Spacing: 0.5\nExpansion_Order: 6\nStates_Num: 20\nFermi_Temp: 1000.0\n"
            "Correlation_Type: PBE\nSO_from_scratch: .true.\n" + extra
            + "Atom_Types_Num: 1\nTotal_Atom_Num: 1\nAtom_Type: Fe\nPseudopotential_Format: upf\nSO_PSP: .true.\n"
            + species_extra + "Begin atom_coord\n 0.1 0.0 0.0\nEnd atom_coord\n"
        )
        path = self.root / "parsec.in"
        path.write_text(text, encoding="utf-8")
        return path

    def test_species_of_a_upf_table(self) -> None:
        from parsec_python.Input import parse_parsec_input

        translation = parse_parsec_input(self._input())
        specification = translation.problem.pseudopotentials["Fe"]
        self.assertEqual(specification.pseudopotential_format, "upf")
        self.assertEqual(specification.local_angular_momentum, 3)
        self.assertTrue(specification.read_valence_density)
        self.assertTrue(specification.spin_orbit)

    def test_refusals(self) -> None:
        from parsec_python.Input import parse_parsec_input
        from parsec_python.Input.parsec_input import UnsupportedParsecOptionError

        # a Local_Component under the species is not read (the file holds its local potential)
        translation = parse_parsec_input(self._input(species_extra="Local_Component: s\n"))
        self.assertEqual(translation.problem.pseudopotentials["Fe"].local_angular_momentum, 3)
        with self.assertRaises(UnsupportedParsecOptionError):
            parse_parsec_input(self._input(extra="Double_Grid_Order: 2\n"))


if __name__ == "__main__":
    unittest.main()
