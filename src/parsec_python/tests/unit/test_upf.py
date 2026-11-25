"""UPF v2 reader and its conversion to the tables of PARSEC.py (Pseudopotential/upf.py).

A synthetic file with known analytic tables (two projectors per ``l`` and a non-diagonal ``D``) checks the algebra; the
PseudoDojo files are checked where the directory exists (``PARSEC_DOJO_DIR``, default
``~/Research/pseudopotentials/nc-sr-05_pbe_standard_upf``).
"""

from __future__ import annotations

import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from parsec_python.Pseudopotential.upf import (
    LOCAL_CHANNEL,
    j_weight,
    kleinman_bylander_channels,
    parsec_logarithmic_grid,
    read_upf,
    read_upf_pseudopotential,
)

_Z = 4.0
_MESH = np.arange(0, 1001) * 0.01  # 0 ... 10 bohr, the linear mesh of a PseudoDojo file
_DIJ = np.array(
    [
        [6.0, 2.0, 0.0, 0.0, 0.0],
        [2.0, -1.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, -3.0, 0.5, 0.0],
        [0.0, 0.0, 0.5, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.25],
    ]
)
_BETA_L = (0, 0, 1, 1, 2)


def _beta(index: int, l: int) -> np.ndarray:
    r = _MESH
    width = 1.1 + 0.2 * (index % 2)
    # a smooth taper to zero at the cutoff radius 2.6: a jump there would make the energy non-smooth in the position
    taper = np.where(r < 2.6, (1.0 - (r / 2.6) ** 2) ** 3, 0.0)
    return r ** (l + 1) * np.exp(-((r / width) ** 2)) * (1.0 + 0.3 * index) * taper


def _rows(values: np.ndarray) -> str:
    return "\n".join("  ".join(f"{v:.12E}" for v in values[i : i + 4]) for i in range(0, values.size, 4))


def _local() -> np.ndarray:
    from scipy.special import erf

    r = np.where(_MESH > 0, _MESH, 1.0)
    return np.where(_MESH > 0, -2.0 * _Z * erf(r / 1.6) / r, -2.0 * _Z * 2.0 / (1.6 * np.sqrt(np.pi)))


def _density() -> np.ndarray:
    r = _MESH
    shape = np.exp(-((r / 1.5) ** 2))
    rho = shape / np.trapezoid(4.0 * np.pi * r**2 * shape, r) * _Z
    return 4.0 * np.pi * r**2 * rho


def _relativistic_projectors() -> list[tuple[int, int, float]]:
    """``(source index, l, j)`` of the fully relativistic version of the synthetic file: each projector of an ``l >= 1``
    appears for both ``j`` (same radial function, same ``D``), an ``s`` projector once (``j = 1/2``)."""

    entries = []
    for source, l in enumerate(_BETA_L):
        if l == 0:
            entries.append((source, 0, 0.5))
        else:
            entries.extend([(source, l, l - 0.5), (source, l, l + 0.5)])
    return entries


def _upf_text(
    *,
    spin_orbit: bool = False,
    core: bool = True,
    dij: np.ndarray = _DIJ,
    element: str = "Xx",
    relbeta: bool = True,
    j_split: float = 0.0,
) -> str:
    size = _MESH.size
    if spin_orbit:
        entries = _relativistic_projectors()
        dij_used = np.zeros((len(entries), len(entries)))
        for a, (source_a, l_a, j_a) in enumerate(entries):
            for b, (source_b, l_b, j_b) in enumerate(entries):
                if (l_a, j_a) == (l_b, j_b):
                    # j_split: the couplings of j = l + 1/2 larger and those of j = l - 1/2 smaller by that fraction
                    # (a spin-orbit splitting; 0: both j alike, the scalar limit)
                    factor = 1.0 if l_a == 0 else (1.0 + j_split if j_a > l_a else 1.0 - j_split)
                    dij_used[a, b] = factor * dij[source_a, source_b]
    else:
        entries = [(source, l, None) for source, l in enumerate(_BETA_L)]
        dij_used = dij
    parts = [
        '<UPF version="2.0.1">',
        "<PP_INFO>\nsynthetic\n</PP_INFO>",
        f'<PP_HEADER element="{element}" pseudo_type="NC" relativistic="{"full" if spin_orbit else "scalar"}" '
        f'has_so="{"T" if spin_orbit else "F"}" '
        f'core_correction="{"T" if core else "F"}" functional="PBE" z_valence="{_Z:.2f}" mesh_size="{size}" '
        f'number_of_wfc="2" number_of_proj="{len(entries)}" />',
        f'<PP_MESH>\n<PP_R type="real" size="{size}" columns="4">\n{_rows(_MESH)}\n</PP_R>\n</PP_MESH>',
        f'<PP_LOCAL type="real" size="{size}" columns="4">\n{_rows(_local())}\n</PP_LOCAL>',
        "<PP_NONLOCAL>",
    ]
    for index, (source, l, _) in enumerate(entries, start=1):
        parts.append(
            f'<PP_BETA.{index} type="real" size="{size}" columns="4" index="{index}" angular_momentum="{l}" '
            f'cutoff_radius_index="200" cutoff_radius="2.6">\n{_rows(_beta(source, l))}\n</PP_BETA.{index}>'
        )
    count = len(entries)
    parts.append(f'<PP_DIJ type="real" size="{count * count}" columns="4">\n{_rows(dij_used.reshape(-1))}\n</PP_DIJ>')
    parts.append("</PP_NONLOCAL>")
    parts.append("<PP_PSWFC>")
    states = [(0, 0.5, 1, 2.0, 1.0)] + ([(1, 0.5, 2, 2.0, 1.0), (1, 1.5, 2, 4.0, 1.4)] if spin_orbit else [(1, None, 2, 6.0, 1.0)])
    for index, (l, _, _, occupation, scale) in enumerate(states, start=1):
        wave = scale * _MESH ** (l + 1) * np.exp(-_MESH)
        parts.append(
            f'<PP_CHI.{index} type="real" size="{size}" columns="4" label="{index}{"SP"[l]}" l="{l}" '
            f'occupation="{occupation}" pseudo_energy="-0.5">\n{_rows(wave)}\n</PP_CHI.{index}>'
        )
    parts.append("</PP_PSWFC>")
    if core:
        core_density = 0.4 * np.exp(-((_MESH / 1.0) ** 2))
        parts.append(f'<PP_NLCC type="real" size="{size}" columns="4">\n{_rows(core_density)}\n</PP_NLCC>')
    parts.append(f'<PP_RHOATOM type="real" size="{size}" columns="4">\n{_rows(_density())}\n</PP_RHOATOM>')
    if spin_orbit:
        parts.append("<PP_SPIN_ORB>")
        if relbeta:
            for index, (_, l, j) in enumerate(entries, start=1):
                parts.append(f'<PP_RELBETA.{index} index="{index}" lll="{l}" jjj="{j}"/>')
            for index, (l, j, n, _, _) in enumerate(states, start=1):
                parts.append(f'<PP_RELWFC.{index} index="{index}" lchi="{l}" jchi="{j}" nn="{n}"/>')
        parts.append("</PP_SPIN_ORB>")
    parts.append("</UPF>")
    return "\n".join(parts)


class FullyRelativisticUpfTests(unittest.TestCase):
    """A fully relativistic file (PP_SPIN_ORB, projectors of both j = l +- 1/2) read as its j-weighted scalar operator.

    The synthetic file repeats every projector of an ``l >= 1`` for both ``j`` with the same radial function and ``D``;
    since ``w+ + w- = 1`` the weighted scalar operator must be exactly that of the scalar file it was made from.
    """

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.scalar = Path(self._directory.name) / "Sr.upf"
        self.scalar.write_text(_upf_text(), encoding="utf-8")
        self.path = Path(self._directory.name) / "Xx.upf"
        self.path.write_text(_upf_text(spin_orbit=True), encoding="utf-8")

    def test_the_labels_of_projectors_and_states_are_read(self) -> None:
        upf = read_upf(self.path)
        self.assertTrue(upf.spin_orbit)
        self.assertEqual(upf.relativistic, "full")
        expected = [(source_l, j) for _, source_l, j in _relativistic_projectors()]
        self.assertEqual([(p.angular_momentum, p.total_angular_momentum) for p in upf.projectors], expected)
        self.assertEqual(
            [(w.angular_momentum, w.total_angular_momentum, w.principal_quantum_number) for w in upf.wavefunctions],
            [(0, 0.5, 1), (1, 0.5, 2), (1, 1.5, 2)],
        )

    def test_the_weights_of_the_two_j_add_up_to_one(self) -> None:
        for l in range(1, 5):
            self.assertAlmostEqual(j_weight(l, l + 0.5) + j_weight(l, l - 0.5), 1.0, places=14)
            self.assertAlmostEqual(j_weight(l, l + 0.5), (l + 1) / (2 * l + 1), places=14)
            self.assertAlmostEqual(j_weight(l, l - 0.5), l / (2 * l + 1), places=14)
        self.assertEqual(j_weight(0, 0.5), 1.0)
        for l, j in ((0, 1.5), (0, -0.5), (1, 1.0), (1, 2.5), (2, 0.5)):
            with self.assertRaises(ValueError):
                j_weight(l, j)

    def test_the_scalar_part_is_the_operator_of_the_scalar_file(self) -> None:
        """sum_{j,k} w_j s_k chi_k chi_k' = sum_k s_k chi_k chi_k' of the scalar file, for each l (the l-sums of weights are 1)."""

        grid = np.arange(1, 400, 7)
        r = _MESH[grid]

        def operator(path: Path, l: int) -> np.ndarray:
            channels = [c for c in kleinman_bylander_channels(read_upf(path)) if c.angular_momentum == l]
            return sum(c.sign * np.outer(c.values[grid] * r, c.values[grid] * r) for c in channels)

        for l in (0, 1, 2):
            np.testing.assert_allclose(operator(self.path, l), operator(self.scalar, l), rtol=1e-9, atol=1e-11)

    def test_channels_carry_j_weight_and_unweighted_projector(self) -> None:
        channels = kleinman_bylander_channels(read_upf(self.path))
        scalar = {(c.angular_momentum, c.index): c for c in kleinman_bylander_channels(read_upf(self.scalar))}
        for l, expected in ((0, 2), (1, 4), (2, 2)):
            of_l = [c for c in channels if c.angular_momentum == l]
            self.assertEqual(len(of_l), expected)
            self.assertEqual([c.index for c in of_l], list(range(expected)))
            for c in of_l:
                self.assertEqual(c.weight, j_weight(l, c.total_angular_momentum))
                # j = l - 1/2 comes first; values / sqrt(w) is the projector of that j on its own
                match = next(m for m in scalar.values() if m.angular_momentum == l and np.isclose(m.coupling, c.coupling))
                np.testing.assert_allclose(c.values / np.sqrt(c.weight), match.values, rtol=1e-11, atol=1e-14)
        self.assertEqual([c.total_angular_momentum for c in channels if c.angular_momentum == 1], [0.5, 0.5, 1.5, 1.5])

    def test_the_conversion_gives_the_scalar_tables(self) -> None:
        full = read_upf_pseudopotential(self.path)
        scalar = read_upf_pseudopotential(self.scalar)
        self.assertTrue(full.fully_relativistic)
        self.assertEqual(full.number_of_spin_orbit_channels, 0)
        self.assertTrue(full.has_spin_orbit_channels)  # SO_PSP has projectors to apply (Eigensolvers/projector_soc.py)
        self.assertFalse(scalar.has_spin_orbit_channels)
        np.testing.assert_array_equal(full.channel_potentials[LOCAL_CHANNEL], scalar.channel_potentials[LOCAL_CHANNEL])
        self.assertEqual([full.projector_count(l) for l in (0, 1, 2)], [2, 4, 2])
        self.assertEqual(full.nonlocal_channels(LOCAL_CHANNEL)[:2], [(0, 0), (0, 1)])
        self.assertEqual(sorted(full.radial_wavefunctions), [0, 1, 2])

    def test_states_of_the_two_j_are_averaged_with_their_weights(self) -> None:
        full = read_upf_pseudopotential(self.path)
        u = np.where(_MESH > 0, _MESH**2 * np.exp(-_MESH), 0.0)
        low, high = u, 1.4 * u
        weights = np.array([j_weight(1, 0.5), j_weight(1, 1.5)])
        norms = np.array([np.trapezoid(low**2, _MESH), np.trapezoid(high**2, _MESH)])
        average = (weights[0] * low + weights[1] * high) / weights.sum()
        average *= np.sqrt(np.dot(weights, norms) / np.trapezoid(average**2, _MESH))
        r = full.radii
        inside = (r > 0.05) & (r < 8.0)
        np.testing.assert_allclose(full.radial_wavefunctions[1][inside], CubicSpline(_MESH, average)(r[inside]), rtol=1e-6)
        self.assertEqual(full.channel_occupations[1], 6.0)
        self.assertEqual(full.channel_occupations[0], 2.0)

    def test_so_psp_loads_for_a_fully_relativistic_file_and_not_for_a_scalar_one(self) -> None:
        from parsec_python.V_ion import load_pseudopotentials
        from parsec_python.models import SpeciesPotential

        for spin_orbit in (False, True):
            specification = SpeciesPotential(
                self.path, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=spin_orbit
            )
            potential = load_pseudopotentials({"Xx": specification}, xc_functional="pbe")["Xx"]
            self.assertTrue(potential.fully_relativistic)
        scalar = SpeciesPotential(self.scalar, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True)
        with self.assertRaisesRegex(ValueError, "does not contain spin-orbit"):
            load_pseudopotentials({"Xx": scalar}, xc_functional="pbe")

    def test_a_projector_without_its_label_is_refused(self) -> None:
        self.path.write_text(_upf_text(spin_orbit=True, relbeta=False), encoding="utf-8")
        with self.assertRaises(ValueError):
            read_upf(self.path)

    def test_a_flag_without_the_section_is_refused(self) -> None:
        text = _upf_text(spin_orbit=True).replace("<PP_SPIN_ORB>", "<PP_OTHER>").replace("</PP_SPIN_ORB>", "</PP_OTHER>")
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaises(ValueError):
            read_upf(self.path)

    def test_a_label_that_disagrees_with_the_projector_is_refused(self) -> None:
        text = _upf_text(spin_orbit=True).replace('lll="1" jjj="0.5"', 'lll="2" jjj="1.5"', 1)
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaises(ValueError):
            read_upf(self.path)
        text = _upf_text(spin_orbit=True).replace('jjj="1.5"', 'jjj="2.5"', 1)
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaises(ValueError):
            read_upf(self.path)

    def test_a_coupling_between_the_two_j_is_refused(self) -> None:
        upf = read_upf(self.path)
        dij = upf.dij.copy()
        dij[2, 3] = dij[3, 2] = 0.3  # the p projector of j=1/2 with the one of j=3/2
        with self.assertRaises(ValueError):
            kleinman_bylander_channels(
                type(upf)(**{**upf.__dict__, "dij": dij})
            )


class SyntheticUpfTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = Path(self._directory.name) / "Xx.upf"
        self.path.write_text(_upf_text(), encoding="utf-8")

    def test_the_file_is_read_as_written(self) -> None:
        upf = read_upf(self.path)
        self.assertEqual(upf.symbol, "Xx")
        self.assertEqual(upf.z_valence, _Z)
        self.assertEqual([p.angular_momentum for p in upf.projectors], list(_BETA_L))
        np.testing.assert_allclose(upf.mesh, _MESH)
        np.testing.assert_allclose(upf.dij, _DIJ)
        np.testing.assert_allclose(upf.projectors[3].values, _beta(3, 1), rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(upf.local_potential, _local(), rtol=1e-11)
        self.assertEqual([w.angular_momentum for w in upf.wavefunctions], [0, 1])
        self.assertIsNotNone(upf.core_density)

    def test_the_separable_form_reproduces_the_coupled_operator(self) -> None:
        """sum_ij D_ij beta_i(r) beta_j(r') = sum_k sign_k chi_k(r) chi_k(r') r r' for each l (D not diagonal)."""
        upf = read_upf(self.path)
        channels = kleinman_bylander_channels(upf)
        grid = np.arange(1, 400, 7)
        r = _MESH[grid]
        for l in (0, 1, 2):
            members = [i for i, value in enumerate(_BETA_L) if value == l]
            exact = sum(
                _DIJ[i, j] * np.outer(upf.projectors[i].values[grid], upf.projectors[j].values[grid])
                for i in members
                for j in members
            )
            separable = sum(
                c.sign * np.outer(c.values[grid] * r, c.values[grid] * r) for c in channels if c.angular_momentum == l
            )
            np.testing.assert_allclose(separable, exact, rtol=1e-9, atol=1e-11)

    def test_signs_and_counts_follow_the_eigenvalues_of_each_block(self) -> None:
        channels = kleinman_bylander_channels(read_upf(self.path))
        for l, members in ((0, [0, 1]), (1, [2, 3]), (2, [4])):
            expected = np.sort(np.linalg.eigvalsh(_DIJ[np.ix_(members, members)]))
            found = np.sort([c.coupling for c in channels if c.angular_momentum == l])
            np.testing.assert_allclose(found, expected, rtol=1e-12)
            for c in channels:
                if c.angular_momentum == l:
                    self.assertEqual(c.sign, 1.0 if c.coupling > 0 else -1.0)
        self.assertEqual([c.index for c in channels if c.angular_momentum == 0], [0, 1])
        # the strongest coupling of an l is index 0
        first, second = (c for c in channels if c.angular_momentum == 0)
        self.assertGreater(abs(first.coupling), abs(second.coupling))

    def test_a_coupling_between_angular_momenta_is_refused(self) -> None:
        dij = _DIJ.copy()
        dij[1, 2] = dij[2, 1] = 0.7
        self.path.write_text(_upf_text(dij=dij), encoding="utf-8")
        with self.assertRaises(ValueError):
            kleinman_bylander_channels(read_upf(self.path))

    def test_a_scalar_file_has_no_total_angular_momentum(self) -> None:
        upf = read_upf(self.path)
        self.assertFalse(upf.spin_orbit)
        self.assertTrue(all(p.total_angular_momentum is None for p in upf.projectors))
        for channel in kleinman_bylander_channels(upf):
            self.assertIsNone(channel.total_angular_momentum)
            self.assertEqual(channel.weight, 1.0)
        self.assertFalse(read_upf_pseudopotential(self.path).fully_relativistic)

    def test_the_conversion_keeps_charge_tail_and_projectors(self) -> None:
        potential = read_upf_pseudopotential(self.path)
        r = potential.radii
        self.assertEqual(potential.ionic_charge, _Z)
        self.assertEqual(potential.local_channel, LOCAL_CHANNEL)
        self.assertEqual(sorted(potential.channel_potentials), [LOCAL_CHANNEL])
        self.assertAlmostEqual(4.0 * np.pi * np.trapezoid(r**2 * potential.valence_density, r), _Z, places=4)
        self.assertTrue(potential.has_nonlinear_core_correction)
        # the Coulomb tail beyond the range of the error function (erf(9/1.6) = 1 to 1e-15)
        np.testing.assert_allclose(r[r > 9.0] * potential.channel_potentials[LOCAL_CHANNEL][r > 9.0], -2.0 * _Z, rtol=1e-9)
        # values of the file's tables on the new grid
        reference = np.interp(r[(r > 0.05) & (r < 5.0)], _MESH, _local())
        np.testing.assert_allclose(
            potential.channel_potentials[LOCAL_CHANNEL][(r > 0.05) & (r < 5.0)], reference, rtol=2e-4, atol=1e-6
        )
        channels = {(c.angular_momentum, c.index): c for c in potential.kb_channels}
        self.assertEqual(sorted(channels), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)])
        self.assertEqual(sorted(potential.radial_wavefunctions), [0, 1, 2])
        self.assertEqual(potential.projector_count(0), 2)
        self.assertEqual(potential.nonlocal_channels(LOCAL_CHANNEL), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)])

    def test_the_local_potential_tail_is_exactly_coulomb_from_an_onset(self) -> None:
        """The file prints its tail to a few digits; the table is -2Z/r exactly from the radius after which it is so."""

        from parsec_python.acceleration.V_ion.periodic_device import coulomb_radius
        from parsec_python.V_ion.ionic_potential import warn_spline_without_coulomb_tail

        potential = read_upf_pseudopotential(self.path)
        r = potential.radii
        weighted = r * potential.channel_potentials[LOCAL_CHANNEL]
        onset = coulomb_radius(potential, LOCAL_CHANNEL)
        self.assertLess(onset, 0.8 * r[-1])
        np.testing.assert_allclose(weighted[r >= onset], -2.0 * _Z, rtol=0, atol=1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_spline_without_coulomb_tail(potential, LOCAL_CHANNEL, float(potential.interpolation_cutoff))

    def test_radial_projector_returns_table_and_sign_by_index(self) -> None:
        potential = read_upf_pseudopotential(self.path)
        table, sign = potential.radial_projector(0, LOCAL_CHANNEL, 1)
        channel = next(c for c in potential.kb_channels if (c.angular_momentum, c.index) == (0, 1))
        np.testing.assert_array_equal(table, channel.values)
        self.assertEqual(sign, channel.sign)
        with self.assertRaises(ValueError):
            potential.radial_projector(0, LOCAL_CHANNEL, 2)
        with self.assertRaises(ValueError):
            potential.radial_projector(3, LOCAL_CHANNEL)
        with self.assertRaises(ValueError):
            potential.radial_projector(0, 1)  # an l is not a local potential here

    def test_a_file_without_a_core_charge_has_none(self) -> None:
        self.path.write_text(_upf_text(core=False), encoding="utf-8")
        potential = read_upf_pseudopotential(self.path)
        self.assertFalse(potential.has_nonlinear_core_correction)
        self.assertFalse(np.any(potential.core_density))

    def test_the_logarithmic_grid_is_parsecs(self) -> None:
        radii, a, b = parsec_logarithmic_grid(10.0)
        np.testing.assert_allclose(radii, a * np.exp(b * np.arange(1, radii.size + 1)) - a)
        self.assertGreaterEqual(radii[-1], 10.0)
        self.assertLess(radii[-2], 10.0)
        # as fine as the 0.01 bohr mesh of a PseudoDojo file where the projectors live (r ~ 1 ... 2)
        spacing = np.diff(radii)[np.searchsorted(radii, 1.5)]
        self.assertLess(spacing, 0.011)


_DOJO = Path(os.environ.get("PARSEC_DOJO_DIR", "~/Research/pseudopotentials/nc-sr-05_pbe_standard_upf")).expanduser()
_DOJO_FR = Path(os.environ.get("PARSEC_DOJO_FR_DIR", "~/Research/pseudopotentials/nc-fr-04_pbe_standard")).expanduser()


@unittest.skipUnless((_DOJO / "O.upf").exists(), "PseudoDojo files are not available")
class PseudoDojoTests(unittest.TestCase):
    #: element -> (valence electrons, projectors per l, core charge present)
    EXPECTED = {
        "Li": (3.0, {0: 2, 1: 2}, False),
        "La": (11.0, {0: 2, 1: 2, 2: 2, 3: 2}, True),
        "Zr": (12.0, {0: 2, 1: 2, 2: 2}, True),
        "O": (6.0, {0: 2, 1: 2, 2: 1}, True),
    }

    def test_charge_tail_and_projectors_of_the_llzo_elements(self) -> None:
        for symbol, (charge, counts, has_core) in self.EXPECTED.items():
            with self.subTest(symbol=symbol):
                upf = read_upf(_DOJO / f"{symbol}.upf")
                potential = read_upf_pseudopotential(_DOJO / f"{symbol}.upf")
                r = potential.radii
                self.assertAlmostEqual(upf.z_valence, charge)
                self.assertAlmostEqual(np.trapezoid(upf.valence_charge, upf.mesh), charge, places=3)
                self.assertAlmostEqual(4.0 * np.pi * np.trapezoid(r**2 * potential.valence_density, r), charge, places=3)
                # the tail of the file is the Coulomb one to its printed precision
                self.assertAlmostEqual(upf.mesh[-1] * upf.local_potential[-1], -2.0 * charge, places=4)
                self.assertEqual({l: potential.projector_count(l) for l in counts}, counts)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    from parsec_python.V_ion.ionic_potential import warn_spline_without_coulomb_tail

                    warn_spline_without_coulomb_tail(potential, LOCAL_CHANNEL, float(potential.interpolation_cutoff))
                self.assertEqual(potential.has_nonlinear_core_correction, has_core)
                # the files come with a diagonal D, so no rotation: each projector keeps its own d
                self.assertLess(np.max(np.abs(upf.dij - np.diag(np.diag(upf.dij)))), 1.0e-10)

    def test_every_scalar_relativistic_dojo_file_is_read(self) -> None:
        failures = []
        for path in sorted(_DOJO.glob("*.upf")):
            try:
                potential = read_upf_pseudopotential(path)
                if not np.all(np.isfinite(potential.channel_potentials[LOCAL_CHANNEL])):
                    failures.append((path.name, "nan"))
            except Exception as error:  # noqa: BLE001 - the list names every file that fails
                failures.append((path.name, repr(error)[:80]))
        self.assertEqual(failures, [])


@unittest.skipUnless((_DOJO_FR / "Au.upf").exists(), "fully relativistic PseudoDojo files are not available")
class FullyRelativisticDojoTests(unittest.TestCase):
    #: element -> (projectors per (l, j) block, l present)
    EXPECTED = {"Ga": 2, "As": 2, "Bi": 2, "Zr": 2, "Au": 2}

    def test_projectors_weights_and_blocks(self) -> None:
        for symbol, per_block in self.EXPECTED.items():
            with self.subTest(symbol=symbol):
                upf = read_upf(_DOJO_FR / f"{symbol}.upf")
                self.assertTrue(upf.spin_orbit)
                self.assertTrue(all(p.total_angular_momentum is not None for p in upf.projectors))
                self.assertLess(np.max(np.abs(upf.dij - np.diag(np.diag(upf.dij)))), 1.0e-10)
                channels = kleinman_bylander_channels(upf)
                for l in {c.angular_momentum for c in channels}:
                    for j in {c.total_angular_momentum for c in channels if c.angular_momentum == l}:
                        block = [c for c in channels if c.angular_momentum == l and c.total_angular_momentum == j]
                        self.assertLessEqual(len(block), per_block)
                    if l > 0:
                        weights = {c.total_angular_momentum: c.weight for c in channels if c.angular_momentum == l}
                        self.assertEqual(sorted(weights), [l - 0.5, l + 0.5])
                        self.assertAlmostEqual(sum(weights.values()), 1.0, places=14)

    def test_gold_has_f_projectors_of_both_j_and_mixed_signs(self) -> None:
        channels = kleinman_bylander_channels(read_upf(_DOJO_FR / "Au.upf"))
        f = [c for c in channels if c.angular_momentum == 3]
        self.assertEqual(sorted(c.total_angular_momentum for c in f), [2.5, 3.5])
        p = {j: [c.sign for c in channels if c.angular_momentum == 1 and c.total_angular_momentum == j] for j in (0.5, 1.5)}
        self.assertNotEqual(sorted(p[0.5]), sorted(p[1.5]))  # [-, +] against [+, +]

    def test_every_fully_relativistic_dojo_file_is_read(self) -> None:
        failures = []
        for path in sorted(_DOJO_FR.glob("*.upf")):
            try:
                potential = read_upf_pseudopotential(path)
                ok = np.all(np.isfinite(potential.channel_potentials[LOCAL_CHANNEL]))
                ok = ok and all(np.all(np.isfinite(c.values)) for c in potential.kb_channels)
                if not ok:
                    failures.append((path.name, "nan"))
                charge = 4.0 * np.pi * np.trapezoid(potential.radii**2 * potential.valence_density, potential.radii)
                if abs(charge - potential.ionic_charge) > 2.0e-3:
                    failures.append((path.name, f"charge {charge}"))
            except Exception as error:  # noqa: BLE001 - the list names every file that fails
                failures.append((path.name, repr(error)[:80]))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
