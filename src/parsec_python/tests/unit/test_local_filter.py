"""The local potential Fourier-filtered to the grid (``PARSEC_LOCAL_FILTER``, ``Pseudopotential/local_filter.py``).

Checked here (CPU): the values of the switch (an unknown value is refused when the tables are read); the filtered table
keeps the components of the file's potential below the grid's cutoff, removes those that alias, is ``-2 Z/r`` to
round-off beyond its onset and does not depend on the width of the Gaussian split; every consumer of the local
potential reads it and no projector does; the grid step of the filter on cluster and oblique grids; the first-order
egg-box sum ``h^3 sum_i rho(r_i - R) V(r_i - R)`` of an atom moved over one grid step; and a prepared cluster, whose
local potential alone changes under ``on`` and which ``off`` leaves as before.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.Pseudopotential import read_parsec_pseudopotential
from parsec_python.Pseudopotential import local_filter
from parsec_python.Pseudopotential.fhipp import read_fhipp_pseudopotential
from parsec_python.Pseudopotential.local_filter import (
    LOCAL_FILTER_ENV,
    apply_local_filters,
    filter_mask,
    filter_step,
    filtered_local_table,
    local_filter_setting,
)
from parsec_python.Pseudopotential.radial_derivatives import local_potential_derivative_table
from parsec_python.V_ion.ionic_potential import (
    _coulomb_to_round_off,
    coulomb_onset_radius,
)

_DATA = Path(__file__).resolve().parents[1] / "data"


def _setting(value):
    return mock.patch.dict(os.environ, {LOCAL_FILTER_ENV: value})


def _oxygen():
    return read_parsec_pseudopotential(_DATA / "water_O_POTRE.DAT")


def _silicon():
    return read_fhipp_pseudopotential(
        _DATA / "Si_FHIPP.DAT", symbol="Si", number_of_channels=3, electrons_per_orbital=[2, 2, 0],
        core_cutoff_radius=2.0,
    )


def _radial_transform(potential, table, q, charge):
    """``4 pi int r^2 (V + 2 Z erf(2 r)/r) j0(q r) dr`` on a fine uniform mesh (the cubic spline of ``table``): the
    transform of ``V`` but for the Coulomb part, whose Gaussian-smeared rest has no components at the ``q`` here."""

    from scipy.special import erf

    from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

    r = np.arange(1, 30001) * 5.0e-4
    spline = ParsecRadialSpline.from_positive_grid(potential.radii, table, 6)
    values = np.where(r < potential.radii[-2], spline(np.minimum(r, potential.radii[-2])), -2.0 * charge / r)
    short = values + 2.0 * charge * erf(2.0 * r) / r
    return np.array([4.0 * np.pi * np.sum(5.0e-4 * r * short * np.sin(k * r) / k) for k in np.atleast_1d(q)])


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LOCAL_FILTER_ENV, None)
            self.assertEqual(local_filter_setting(), local_filter.LOCAL_FILTER_DEFAULT)
        for value in ("on", " ON ", "off", "all"):
            with _setting(value):
                self.assertEqual(local_filter_setting(), value.strip().lower())
        with _setting("auto"):
            with self.assertRaises(ValueError):
                local_filter_setting()

    def test_unknown_value_refused_when_the_tables_are_read(self) -> None:
        from parsec_python.V_ion.ionic_potential import load_pseudopotentials

        with _setting("maybe"):
            with self.assertRaises(ValueError):
                load_pseudopotentials({})

    def test_off_returns_the_tables_of_the_file(self) -> None:
        potential = _oxygen()

        class Grid:
            spacing = 0.2

        with _setting("off"):
            result = apply_local_filters({"O": potential}, {"O": mock.Mock(local_angular_momentum=1)}, Grid())
        self.assertIs(result["O"], potential)


class TableTests(unittest.TestCase):
    def test_band_limit_and_coulomb_tail(self) -> None:
        for potential, local_l in ((_oxygen(), 1), (_silicon(), 2)):
            charge = float(potential.ionic_charge)
            for step in (0.16, 0.3):
                table = filtered_local_table(potential, local_l, step, 6)
                q0 = np.pi / step
                raw = potential.channel_potentials[local_l]
                low = np.array([0.2, 0.4, 0.6]) * q0
                kept = _radial_transform(potential, table, low, charge)
                original = _radial_transform(potential, raw, low, charge)
                # F(0.6 q0) = 1 - 3e-6: the components the grid represents are kept
                np.testing.assert_allclose(kept, original, rtol=2e-5, atol=1e-6 * np.abs(original).max())
                high = np.array([2.5, 3.0]) * q0
                removed = _radial_transform(potential, table, high, charge)
                before = _radial_transform(potential, raw, high, charge)
                self.assertLess(np.abs(removed).max(), 1e-3 * np.abs(before).max() + 1e-7)
                # -2 Z/r to round-off from the onset on (the rule the periodic sums read)
                filtered = replace(potential, filtered_local_potentials={local_l: table})
                onset = coulomb_onset_radius(filtered, local_l)
                self.assertTrue(_coulomb_to_round_off(filtered, local_l))
                beyond = potential.radii > onset
                np.testing.assert_allclose(table[beyond] * potential.radii[beyond], -2.0 * charge, rtol=0, atol=1e-13)
                self.assertTrue(np.all(np.isfinite(table)))

    def test_independent_of_the_gaussian_split(self) -> None:
        potential = _oxygen()
        table = filtered_local_table(potential, 1, 0.2, 6)
        with mock.patch.object(local_filter, "SPLIT_STEPS", 5.0), mock.patch.object(local_filter, "_TABLES", {}):
            wider = filtered_local_table(potential, 1, 0.2, 6)
        np.testing.assert_allclose(wider, table, rtol=0, atol=1e-9)

    def test_mask(self) -> None:
        q0 = np.pi / 0.2
        values = filter_mask(np.array([0.0, 1.0, 1.5, 2.0]) * q0, 0.2)
        self.assertGreater(values[0], 1.0 - 1e-15)
        self.assertGreater(values[1], 1.0 - 2.1e-4)
        self.assertAlmostEqual(values[2], 0.5, places=14)
        self.assertLess(values[3], 2.1e-4)


class ConsumerTests(unittest.TestCase):
    def test_every_local_reader_takes_the_filtered_table(self) -> None:
        potential = _oxygen()
        table = filtered_local_table(potential, 1, 0.2, 6)
        filtered = replace(potential, filtered_local_potentials={1: table})
        np.testing.assert_array_equal(filtered.local_channel_potential(1), table)
        np.testing.assert_array_equal(potential.local_channel_potential(1), potential.channel_potentials[1])
        r = np.linspace(0.0, 6.0, 301)
        for keywords in ({}, {"use_spline": True, "spline_padding_width": 6}, {"direct": True}):
            self.assertGreater(
                np.abs(filtered.local_potential(r, 1, **keywords) - potential.local_potential(r, 1, **keywords)).max(),
                1e-3,
            )
        spline = filtered.local_potential_spline(1, 6)
        values = filtered.local_potential(r[1:], 1, use_spline=True, spline_padding_width=6)
        # the spline local_potential evaluates, up to its hand-over to -2 Z/r (PARSEC_SPLINE_COULOMB_TAIL=auto), which
        # follows the Coulomb onset of the filtered table, not of the file's
        cutoff = filtered.local_spline_cutoff(1)
        self.assertGreaterEqual(cutoff, coulomb_onset_radius(filtered, 1))
        self.assertGreater(coulomb_onset_radius(filtered, 1), coulomb_onset_radius(potential, 1))
        inside = r[1:] < cutoff
        self.assertTrue(np.any(inside) and np.any(~inside))
        np.testing.assert_array_equal(spline(r[1:])[inside], values[inside])
        np.testing.assert_allclose(
            values[~inside], -2.0 * potential.ionic_charge / r[1:][~inside], rtol=0.0, atol=1.0e-14
        )
        with mock.patch.dict(os.environ, {"PARSEC_SPLINE_COULOMB_TAIL": "off"}):
            fresh = replace(potential, filtered_local_potentials={1: table})
            np.testing.assert_array_equal(
                spline(r[1:]), fresh.local_potential(r[1:], 1, use_spline=True, spline_padding_width=6)
            )
        self.assertGreater(
            np.abs(
                local_potential_derivative_table(filtered, 1) - local_potential_derivative_table(potential, 1)
            ).max(),
            1e-3,
        )
        # the projectors keep V_l - V_local of the file
        for channel in potential.radial_wavefunctions:
            if channel == 1:
                continue
            np.testing.assert_array_equal(
                filtered.radial_projector(channel, 1)[0], potential.radial_projector(channel, 1)[0]
            )

    def test_filter_step(self) -> None:
        class Cluster:
            spacing = 0.25

        class Oblique:
            step_vectors = np.array([[0.3, 0.0, 0.0], [0.15, 0.26, 0.0], [0.0, 0.0, 0.35]])

        self.assertEqual(filter_step(Cluster()), 0.25)
        self.assertAlmostEqual(filter_step(Oblique()), 0.35, places=15)


class ProjectorTests(unittest.TestCase):
    def test_mask_function_filter(self) -> None:
        from scipy.special import spherical_jn

        from parsec_python.Pseudopotential.local_filter import (
            PROJECTOR_SUPPORT_FACTOR,
            filtered_projector_tables,
        )
        from parsec_python.Pseudopotential.radial_derivatives import spline_derivative
        from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

        potential = _oxygen()
        step = 0.16
        projectors, slopes, end = filtered_projector_tables(potential, 1, step, 6)
        support = potential.projector_support_radius
        self.assertAlmostEqual(end, PROJECTOR_SUPPORT_FACTOR * support, places=12)
        self.assertEqual(sorted(projectors), [0])
        filtered = projectors[0]
        raw, _ = potential.radial_projector(0, 1)
        self.assertTrue(np.all(filtered[potential.radii >= end] == 0.0))
        spline = ParsecRadialSpline.from_positive_grid(potential.radii, filtered, 6)
        for radius in (0.3, 0.8, 1.5, 1.8):
            index = int(np.searchsorted(potential.radii, radius))
            exact = float(spline_derivative(spline, np.array([potential.radii[index]]))[0])
            self.assertAlmostEqual(slopes[0][index], exact, delta=1e-4 * np.abs(slopes[0]).max())
        # the components beyond q0 = pi/h, and the overlap with the pseudo-wavefunction of the channel
        dr = 0.002
        r = dr * np.arange(1, int(end / dr) + 10)
        raw_spline = ParsecRadialSpline.from_positive_grid(potential.radii, raw, 6)
        old = np.where(r <= support, raw_spline(np.minimum(r, support)), 0.0)
        new = np.where(r < end, spline(r), 0.0)
        q0 = np.pi / step
        q = 0.02 * np.arange(1, int(4 * q0 / 0.02))
        bessel = spherical_jn(0, np.outer(q, r))
        old_q, new_q = bessel @ (r * r * old), bessel @ (r * r * new)

        def beyond(values, start):
            return np.sqrt(np.sum((values[q > start * q0] * q[q > start * q0]) ** 2))

        # the mask of the local potential: the components beyond 2 q0 go, those below q0 stay
        self.assertGreater(beyond(old_q, 2.0), 30.0 * beyond(new_q, 2.0))
        low = q < 0.8 * q0
        np.testing.assert_allclose(new_q[low], old_q[low], rtol=0, atol=1e-4 * np.abs(old_q).max())
        wave = ParsecRadialSpline.from_positive_grid(potential.radii, potential.radial_wavefunctions[0], 6)(r) / r
        self.assertLess(abs(np.sum(r * r * new * wave) / np.sum(r * r * old * wave) - 1.0), 1e-4)

    def test_a_table_shorter_than_the_filtered_support_keeps_its_tables(self) -> None:
        from types import SimpleNamespace

        from parsec_python.Pseudopotential.local_filter import filtered_projector_tables
        from parsec_python.models import SpeciesPotential

        # six radii, the last but one at the projector support: the mask function would vanish where the p projector
        # does not (its filtered table was not finite)
        potential = read_parsec_pseudopotential(_DATA / "H_POTRE.DAT")
        self.assertEqual(float(potential.radii[-2]), float(potential.projector_support_radius))
        self.assertEqual(filtered_projector_tables(potential, 0, 0.6, 2), ({}, {}, potential.projector_support_radius))
        grid = SimpleNamespace(spacing=0.6, settings=SimpleNamespace(stencil_half_width=2, double_grid_order=1))
        with _setting("all"):
            (filtered,) = apply_local_filters({"H": potential}, {"H": SpeciesPotential(_DATA / "H_POTRE.DAT", 0)},
                                              grid).values()
        # both tables of the file (the local part filtered alone is the configuration of on), and parsec.out says why
        self.assertEqual(filtered.filtered_projectors, {})
        self.assertIsNone(filtered.filtered_projector_radius)
        self.assertEqual(filtered.filtered_local_potentials, {})
        self.assertIn("ends within the support", filtered.local_filter_note)
        with _setting("on"):  # without projector filter the local table is filtered
            (local,) = apply_local_filters({"H": potential}, {"H": SpeciesPotential(_DATA / "H_POTRE.DAT", 0)},
                                           grid).values()
        self.assertTrue(np.all(np.isfinite(local.filtered_local_potentials[0])))

    def test_parsec_out_says_what_of_each_species_is_filtered(self) -> None:
        from parsec_python.Output.parsec_output import local_filter_lines

        oxygen = _oxygen()
        table = filtered_local_table(oxygen, 1, 0.3, 6)
        local = replace(oxygen, filtered_local_potentials={1: table})
        both = replace(local, filtered_projectors={0: oxygen.radial_projector(0, 1)[0]}, filtered_projector_radius=2.0)
        with _setting("off"):
            self.assertEqual(local_filter_lines(both), ())
        with _setting("all"):
            self.assertIn("local potential and projectors filtered", local_filter_lines(both)[0])
            self.assertIn("projectors as the file gives them", local_filter_lines(local)[0])
            kept = replace(oxygen, local_filter_note="why")
            lines = local_filter_lines(kept)
            self.assertIn(": none", lines[0])
            self.assertIn("why", lines[1])


def _mask(value):
    return mock.patch.dict(os.environ, {local_filter.LOCAL_FILTER_MASK_ENV: value})


class LocalMaskTests(unittest.TestCase):
    """``PARSEC_LOCAL_FILTER_MASK``: ``wide`` (the default, the tables of before) and ``narrow`` (opt-in)."""

    def setUp(self) -> None:
        patcher = mock.patch.object(local_filter, "_TABLES", type(local_filter._TABLES)())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(local_filter.LOCAL_FILTER_MASK_ENV, None)
            self.assertEqual(local_filter.local_filter_mask_setting(), "wide")
        for value in ("wide", " Narrow "):
            with _mask(value):
                self.assertEqual(local_filter.local_filter_mask_setting(), value.strip().lower())
        with _mask("tight"):
            with self.assertRaises(ValueError):
                local_filter.local_filter_mask_setting()

    def test_unknown_value_refused_when_the_tables_are_read(self) -> None:
        from parsec_python.V_ion.ionic_potential import load_pseudopotentials

        with _mask("tight"):
            with self.assertRaises(ValueError):
                load_pseudopotentials({})

    def test_wide_is_the_table_of_before(self) -> None:
        potential = _oxygen()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(local_filter.LOCAL_FILTER_MASK_ENV, None)
            unset = filtered_local_table(potential, 1, 0.3, 6)
        with _mask("wide"):
            wide = filtered_local_table(potential, 1, 0.3, 6)
        with _mask("narrow"):
            narrow = filtered_local_table(potential, 1, 0.3, 6)
        np.testing.assert_array_equal(wide, unset)
        self.assertGreater(np.max(np.abs(narrow - wide)), 1e-3)

    def test_narrow_band_and_coulomb_tail(self) -> None:
        for potential, local_l in ((_oxygen(), 1), (_silicon(), 2)):
            charge = float(potential.ionic_charge)
            for step in (0.16, 0.3):
                with _mask("narrow"):
                    table = filtered_local_table(potential, local_l, step, 6)
                q0 = np.pi / step
                raw = potential.channel_potentials[local_l]
                low = np.array([0.2, 0.4, 0.6]) * q0
                # erfc((0.6 - 1.2)/0.1)/2 = 1 - 1e-17: the components well below q0 are kept
                np.testing.assert_allclose(
                    _radial_transform(potential, table, low, charge), _radial_transform(potential, raw, low, charge),
                    rtol=2e-5, atol=1e-6 * np.abs(_radial_transform(potential, raw, low, charge)).max(),
                )
                # erfc((1.6 - 1.2)/0.1)/2 = 8e-9: the band between 1.5 q0 and 2 q0 the wide mask keeps in part goes
                high = np.array([1.6, 1.8, 2.0]) * q0
                removed = _radial_transform(potential, table, high, charge)
                before = _radial_transform(potential, raw, high, charge)
                self.assertLess(np.abs(removed).max(), 1e-3 * np.abs(before).max() + 1e-7)
                filtered = replace(potential, filtered_local_potentials={local_l: table})
                onset = coulomb_onset_radius(filtered, local_l)
                self.assertTrue(_coulomb_to_round_off(filtered, local_l))
                beyond = potential.radii > onset
                np.testing.assert_allclose(table[beyond] * potential.radii[beyond], -2.0 * charge, rtol=0, atol=1e-13)

    def test_the_projectors_keep_the_wide_mask(self) -> None:
        from parsec_python.Pseudopotential.local_filter import filtered_projector_tables

        potential = _oxygen()
        with _mask("wide"):
            wide = filtered_projector_tables(potential, 1, 0.3, 6)
        with _mask("narrow"):
            narrow = filtered_projector_tables(potential, 1, 0.3, 6)
        for channel in wide[0]:
            np.testing.assert_array_equal(narrow[0][channel], wide[0][channel])
            np.testing.assert_array_equal(narrow[1][channel], wide[1][channel])
        self.assertEqual(narrow[2], wide[2])

    def test_parsec_out_names_the_narrow_mask(self) -> None:
        from parsec_python.Output.parsec_output import local_filter_lines

        oxygen = _oxygen()
        local = replace(oxygen, filtered_local_potentials={1: filtered_local_table(oxygen, 1, 0.3, 6)})
        with _setting("all"):
            with _mask("wide"):
                self.assertNotIn("mask", local_filter_lines(local)[0])
            with _mask("narrow"):
                self.assertIn("narrow mask", local_filter_lines(local)[0])
                self.assertEqual(local_filter_lines(replace(oxygen, local_filter_note="why"))[0].count("mask"), 0)

    def test_set_up_key(self) -> None:
        import hashlib

        from parsec_python.acceleration.V_ion.setup_options import hash_pseudopotential_setup

        specification = mock.Mock(old_interpolation=False, has_fourier_filter=False)
        keys = {}
        for value in ("wide", "narrow"):
            digest = hashlib.sha256()
            with _setting("all"), _mask(value):
                hash_pseudopotential_setup(digest, specification)
            keys[value] = digest.hexdigest()
        digest = hashlib.sha256()
        with _setting("all"), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(local_filter.LOCAL_FILTER_MASK_ENV, None)
            hash_pseudopotential_setup(digest, specification)
        self.assertEqual(digest.hexdigest(), keys["wide"])
        self.assertNotEqual(keys["narrow"], keys["wide"])


def _core(value):
    return mock.patch.dict(os.environ, {local_filter.CORE_FILTER_ENV: value})


def _germanium():
    # the core-corrected CA table of the tests (pcec, 10.1 core electrons)
    return read_parsec_pseudopotential(_DATA / "Ge_POTRE.DAT")


def _core_transform(potential, table, q):
    """``4 pi int r^2 rho(r) j0(q r) dr`` on a fine uniform mesh (the cubic spline of ``table``)."""

    from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

    r = np.arange(1, 40001) * 5.0e-4
    spline = ParsecRadialSpline.from_positive_grid(potential.radii, table, 6)
    values = np.where(r < potential.radii[-2], spline(np.minimum(r, potential.radii[-2])), 0.0)
    return np.array([4.0 * np.pi * np.sum(5.0e-4 * r * values * np.sin(k * r) / k) for k in np.atleast_1d(q)])


class CoreDensityFilterTests(unittest.TestCase):
    """``PARSEC_CORE_DENSITY_FILTER``: ``auto`` (the default: the cores whose egg-box estimate exceeds the limit),
    ``on`` (every core) and ``off`` (the file's core density, the bits of before)."""

    def setUp(self) -> None:
        patcher = mock.patch.object(local_filter, "_TABLES", type(local_filter._TABLES)())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _grid(self, spacing):
        from types import SimpleNamespace

        return SimpleNamespace(spacing=spacing, settings=SimpleNamespace(stencil_half_width=6, double_grid_order=1))

    def test_values(self) -> None:
        from parsec_python.V_ion.ionic_potential import load_pseudopotentials

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(local_filter.CORE_FILTER_ENV, None)
            os.environ.pop("PARSEC_FORTRAN_NUMERICS", None)
            self.assertEqual(local_filter.core_filter_setting(), "auto")
            with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_NUMERICS": "on"}):
                self.assertEqual(local_filter.core_filter_setting(), "off")
        for value in ("on", " OFF ", "Auto"):
            with _core(value):
                self.assertEqual(local_filter.core_filter_setting(), value.strip().lower())
        with _core("all"):
            with self.assertRaises(ValueError):
                local_filter.core_filter_setting()
            with self.assertRaises(ValueError):
                load_pseudopotentials({})

    def test_egg_box_estimate_is_the_sampled_core_term(self) -> None:
        """The estimate against the core part of the sampled Slater exchange of the atom at a grid point and at the
        centre of a cell of the grid, where the core term dominates (Ge at h 0.5) and where it is small (h 0.3)."""

        from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

        potential = _germanium()
        valence = ParsecRadialSpline.from_positive_grid(potential.radii, potential.valence_density, 6)
        core = ParsecRadialSpline.from_positive_grid(potential.radii, potential.core_density, 6)
        slater = -1.5 * (3.0 / np.pi) ** (1.0 / 3.0)
        estimates = {}
        for step in (0.5, 0.3):
            n = int(8.0 / step) + 2
            axis = (np.arange(-n, n) + 0.5) * step
            grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
            sums = []
            for t in (0.0, 0.5):
                d = np.linalg.norm(grid - np.full(3, 0.5 + t) * step, axis=1)
                d = d[d < 8.0]
                v = np.maximum(valence(d), 0.0)
                c = core(d)
                sums.append(step**3 * slater * np.sum(np.maximum(v + c, 0.0) ** (4 / 3) - v ** (4 / 3)))
            sampled = abs(sums[0] - sums[1])
            estimates[step] = local_filter.core_eggbox_estimate(potential, step, 6)
            if step == 0.5:
                self.assertAlmostEqual(estimates[step] / sampled, 1.0, delta=0.15)
        self.assertGreater(estimates[0.5], local_filter.CORE_EGGBOX_LIMIT)
        self.assertLess(estimates[0.3], 0.2 * local_filter.CORE_EGGBOX_LIMIT)

    def test_band_limit_charge_and_tail(self) -> None:
        potential = _germanium()
        raw = potential.core_density
        r = potential.radii
        charge = 4.0 * np.pi * np.trapezoid(r * r * raw, r)
        for step in (0.3, 0.45):
            table, reason = local_filter.filtered_core_density(potential, step, 6)
            self.assertEqual(reason, "")
            self.assertTrue(np.all(np.isfinite(table)))
            # the charge (F(0) = 1) and the components the grid represents are kept
            self.assertAlmostEqual(4.0 * np.pi * np.trapezoid(r * r * table, r), charge, delta=1e-7 * charge)
            q0 = np.pi / step
            low = np.array([0.2, 0.4, 0.6]) * q0
            np.testing.assert_allclose(_core_transform(potential, table, low), _core_transform(potential, raw, low),
                                       rtol=1e-5, atol=1e-7 * charge)
            # F(2 q0) = 2.2e-4, F(2.5 q0) = 8e-13
            high = np.array([2.0, 2.5]) * q0
            before = np.abs(_core_transform(potential, raw, high))
            self.assertGreater(before.min(), 1e-9 * charge)
            np.testing.assert_array_less(np.abs(_core_transform(potential, table, high)), 3e-4 * before + 1e-12)
            # zero beyond its tail, inside the table; no negative lobe below the limit
            last = int(np.flatnonzero(table)[-1])
            self.assertTrue(np.all(table[last + 1 :] == 0.0))
            self.assertLess(r[last], potential.interpolation_cutoff)
            self.assertGreaterEqual(table.min(), -local_filter.CORE_NEGATIVE_FRACTION * raw.max())

    def test_sampled_core_charge_of_an_atom_moved_over_one_step(self) -> None:
        from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

        potential = _germanium()
        step = 0.4
        table, _ = local_filter.filtered_core_density(potential, step, 6)
        n = int(8.0 / step) + 2
        axis = (np.arange(-n, n) + 0.5) * step
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)

        def charges(values):
            spline = ParsecRadialSpline.from_positive_grid(potential.radii, values, 6)
            result = []
            for t in np.arange(8) / 8.0:
                d = np.linalg.norm(grid - np.array([t, 0.5 * t, 0.0]) * step, axis=1)
                inside = d < 8.0
                result.append(step**3 * np.sum(spline(d[inside])))
            return np.array(result)

        self.assertGreater(np.ptp(charges(potential.core_density)), 100.0 * np.ptp(charges(table)))

    def test_tables_that_keep_the_core_of_their_file(self) -> None:
        # a test table that ends before its core density vanishes
        short = read_parsec_pseudopotential(_DATA / "H_CORE_POTRE.DAT")
        table, reason = local_filter.filtered_core_density(short, 0.3, 6)
        self.assertIsNone(table)
        self.assertIn("does not vanish", reason)
        # a core far too sharp for the grid: the ringing of the mask goes negative
        germanium = _germanium()
        sharp = replace(germanium, core_density=50.0 * np.exp(-((germanium.radii / 0.1) ** 2)))
        table, reason = local_filter.filtered_core_density(sharp, 0.5, 6)
        self.assertIsNone(table)
        self.assertIn("coarse", reason)
        # a shallow lobe, small against the peak, is accepted (Ge at h 0.594: 3.3e-6 of the peak)
        table, reason = local_filter.filtered_core_density(germanium, 0.594, 6)
        self.assertEqual(reason, "")
        self.assertLess(table.min(), 0.0)
        self.assertGreater(table.min(), -local_filter.CORE_NEGATIVE_FRACTION * germanium.core_density.max())

    def test_the_superposition_of_filtered_cores_keeps_its_lobes(self) -> None:
        """The energy takes the core density whose slopes the forces differentiate: a superposition of filtered cores
        is not clipped at zero (the error below -0.1 stays); one of the files' cores is, as in PARSEC 1.5."""

        from parsec_python.V_ion.ionic_potential import check_core_density, filtered_cores

        values = np.array([1.0, -2.0e-6, 0.3])
        np.testing.assert_array_equal(check_core_density(values), [1.0, 0.0, 0.3])
        self.assertIs(check_core_density(values, clip=False), values)
        with self.assertRaises(ValueError):
            check_core_density(np.array([1.0, -0.2]), clip=False)
        potential = _germanium()
        self.assertFalse(filtered_cores({"Ge": potential}))
        self.assertTrue(filtered_cores({"Ge": replace(potential, core_density_filtered=True)}))

    def test_prepared_cluster_keeps_the_lobes(self) -> None:
        from parsec_python.Input.parsec_input import parse_parsec_input
        from parsec_python.SCF.single_point import prepare_single_point

        text = (
            "Boundary_Sphere_Radius: 8.0\nGrid_Spacing: 0.594\nCorrelation_Type: ca\nStates_Num: 8\n"
            "Atom_Types_Num: 1\nAtom_Type: Ge\nLocal_Component: d\nCubic_Spline: .true.\n"
            "begin Atom_Coord\n0.11 0.23 -2.37\n0.0 0.0 2.3\nend Atom_Coord\n"
        )
        prepared = {}
        for value in ("auto", "off"):
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder) / "parsec.in").write_text(text)
                (Path(folder) / "Ge_POTRE.DAT").write_bytes((_DATA / "Ge_POTRE.DAT").read_bytes())
                with _setting("all"), _core(value):
                    prepared[value] = prepare_single_point(parse_parsec_input(Path(folder) / "parsec.in").problem)
        self.assertTrue(prepared["auto"].pseudopotentials["Ge"].core_density_filtered)
        self.assertLess(float(np.min(prepared["auto"].core_density)), 0.0)
        self.assertGreaterEqual(float(np.min(prepared["off"].core_density)), 0.0)

    def test_apply(self) -> None:
        from parsec_python.models import SpeciesPotential

        potential = _germanium()
        specification = {"Ge": SpeciesPotential(_DATA / "Ge_POTRE.DAT", 2)}
        grid = self._grid(0.35)
        with _setting("all"), _core("off"):
            (off,) = apply_local_filters({"Ge": potential}, specification, grid).values()
        self.assertIs(off.core_density, potential.core_density)
        self.assertFalse(off.core_density_filtered)
        self.assertIsNone(off.core_eggbox_estimate)
        # auto: the core term of Ge is below the limit at h 0.35 (the file's core) and above it at 0.5 (filtered)
        with _setting("all"), _core("auto"):
            (fine,) = apply_local_filters({"Ge": potential}, specification, grid).values()
            (coarse,) = apply_local_filters({"Ge": potential}, specification, self._grid(0.5)).values()
        self.assertIs(fine.core_density, potential.core_density)
        self.assertFalse(fine.core_density_filtered)
        self.assertLess(fine.core_eggbox_estimate, local_filter.CORE_EGGBOX_LIMIT)
        np.testing.assert_array_equal(fine.filtered_local_potentials[2], off.filtered_local_potentials[2])
        self.assertTrue(coarse.core_density_filtered)
        self.assertGreater(coarse.core_eggbox_estimate, local_filter.CORE_EGGBOX_LIMIT)
        np.testing.assert_array_equal(coarse.core_density, local_filter.filtered_core_density(potential, 0.5, 6)[0])
        with _setting("all"), _core("on"):
            (on,) = apply_local_filters({"Ge": potential}, specification, grid).values()
        with _setting("on"), _core("on"):
            (only_local,) = apply_local_filters({"Ge": potential}, specification, grid).values()
        self.assertTrue(on.core_density_filtered)
        np.testing.assert_array_equal(on.core_density, local_filter.filtered_core_density(potential, 0.35, 6)[0])
        np.testing.assert_array_equal(only_local.core_density, on.core_density)
        # the other tables are those of the core filter off
        np.testing.assert_array_equal(on.filtered_local_potentials[2], off.filtered_local_potentials[2])
        self.assertEqual(on.local_filter_note, off.local_filter_note)
        with _setting("off"), _core("on"):
            self.assertIs(apply_local_filters({"Ge": potential}, specification, grid)["Ge"], potential)
        # a species whose input filters its core density (Core_Filter of a periodic system) keeps that
        fortran = {"Ge": SpeciesPotential(_DATA / "Ge_POTRE.DAT", 2, fourier_filter_alpha=1.0)}
        with _setting("all"), _core("on"):
            (kept,) = apply_local_filters({"Ge": potential}, fortran, grid).values()
        self.assertIs(kept.core_density, potential.core_density)
        # a species whose core stays the file's says why in parsec.out
        short = read_parsec_pseudopotential(_DATA / "H_CORE_POTRE.DAT")
        with _setting("on"), _core("on"):  # (under all its table is too short for the filtered projectors)
            (noted,) = apply_local_filters(
                {"H": short}, {"H": SpeciesPotential(_DATA / "H_CORE_POTRE.DAT", 0)}, self._grid(0.3)
            ).values()
        self.assertIs(noted.core_density, short.core_density)
        self.assertIn("does not vanish", noted.local_filter_note)

    def test_parsec_out_and_set_up_key(self) -> None:
        import hashlib

        from parsec_python.acceleration.V_ion.setup_options import hash_pseudopotential_setup
        from parsec_python.Output.parsec_output import local_filter_lines

        potential = _germanium()
        local = replace(potential, filtered_local_potentials={2: filtered_local_table(potential, 2, 0.3, 6)})
        core = replace(local, core_density=local_filter.filtered_core_density(potential, 0.3, 6)[0],
                       core_density_filtered=True, core_eggbox_estimate=2.5e-3)
        kept = replace(local, core_eggbox_estimate=3.0e-6)
        with _setting("all"):
            self.assertNotIn("core density", local_filter_lines(local)[0])  # off: the line of before
            self.assertIn("core density filtered", local_filter_lines(core)[0])
            self.assertIn("2.5e-03 Ry", local_filter_lines(core)[0])
            self.assertIn("core density as the file gives it", local_filter_lines(kept)[0])
            self.assertIn("3.0e-06 Ry", local_filter_lines(kept)[0])
        specification = mock.Mock(old_interpolation=False, has_fourier_filter=False)
        keys = {}
        for value in (None, "off", "on", "auto"):
            digest = hashlib.sha256()
            with _setting("all"), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(local_filter.CORE_FILTER_ENV, None)
                if value is not None:
                    os.environ[local_filter.CORE_FILTER_ENV] = value
                hash_pseudopotential_setup(digest, specification)
            keys[value] = digest.hexdigest()
        # auto (the default) and on change the tables, and the key; off adds nothing to it (the key of before)
        self.assertEqual(keys[None], keys["auto"])
        self.assertEqual(len({keys["off"], keys["on"], keys["auto"]}), 3)

        class Recorder:
            def __init__(self):
                self.parts = []

            def update(self, data):
                self.parts.append(bytes(data))

        for value, present in (("off", False), ("auto", True), ("on", True)):
            recorder = Recorder()
            with _setting("all"), _core(value):
                hash_pseudopotential_setup(recorder, specification)
            self.assertEqual(any(b"core-density-filter" in part for part in recorder.parts), present)


class CoarseGridNoteTests(unittest.TestCase):
    def test_the_note_fires_where_the_grid_is_coarse_for_the_species(self) -> None:
        from types import SimpleNamespace

        from parsec_python.Pseudopotential.local_filter import COARSE_NOTE_LIMIT, core_departure
        from parsec_python.models import SpeciesPotential

        hydrogen = read_parsec_pseudopotential(_DATA / "water_H_POTRE.DAT")
        departures = {h: core_departure(hydrogen, 0, filtered_local_table(hydrogen, 0, h, 6)) for h in (0.6, 0.45, 0.3)}
        self.assertGreater(departures[0.6], COARSE_NOTE_LIMIT)
        self.assertLess(departures[0.45], COARSE_NOTE_LIMIT)
        self.assertLess(departures[0.3], 0.2 * COARSE_NOTE_LIMIT)
        # an unresolvable structure at the very centre does not count (the Fe table of the tests: 5 Ry at 0.03 bohr)
        iron = read_parsec_pseudopotential(_DATA / "spin_pbe_Fe_POTRE.DAT")
        self.assertLess(core_departure(iron, 0, filtered_local_table(iron, 0, 0.16, 6)), COARSE_NOTE_LIMIT)
        specification = {"H": SpeciesPotential(_DATA / "water_H_POTRE.DAT", 0)}
        for spacing, noted in ((0.6, True), (0.3, False)):
            grid = SimpleNamespace(spacing=spacing, settings=SimpleNamespace(stencil_half_width=6, double_grid_order=1))
            with _setting("all"):
                (result,) = apply_local_filters({"H": hydrogen}, specification, grid).values()
            self.assertEqual("grid is coarse" in result.local_filter_note, noted)
            # it changes no number: the table is the filtered table either way
            np.testing.assert_array_equal(result.filtered_local_potentials[0],
                                          filtered_local_table(hydrogen, 0, spacing, 6))


class ImageReachTests(unittest.TestCase):
    def test_wire_and_slab_images_reach_the_filtered_onset(self) -> None:
        from types import SimpleNamespace

        from parsec_python.Grid.confined import ConfinedPeriodicGrid
        from parsec_python.Pseudopotential.local_filter import filtered_local_reach

        vectors = np.array([[4.73, 0.0, 0.0], [-2.365, 4.0963001599, 0.0], [0.0, 0.0, 1.0]])
        slab = SimpleNamespace(
            periodicity=2,
            cell=SimpleNamespace(lattice_vectors=vectors),
            periodic_lattice_vectors=vectors[:2],
            fractional_coordinates=lambda p: (np.atleast_2d(p) @ np.linalg.inv(vectors))[:, :2],
        )
        images = ConfinedPeriodicGrid.compensation_image_translations
        position = np.array([0.1, 0.2, 0.0])
        base = images(slab, position, 0.7)
        np.testing.assert_array_equal(images(slab, position, 0.7, 0.0), base)  # the file's table: Fortran's set
        wide = images(slab, position, 0.7, 12.0)
        self.assertGreater(len(wide), len(base))
        # every image within the reach of a point of the cell is in the set
        reach = np.linalg.norm(wide[:, :2], axis=1)
        self.assertGreaterEqual(reach.max(), 12.0)
        potential = _oxygen()
        self.assertEqual(filtered_local_reach(potential, 1), 0.0)
        filtered = replace(potential, filtered_local_potentials={1: filtered_local_table(potential, 1, 0.3, 6)})
        self.assertAlmostEqual(filtered_local_reach(filtered, 1), coulomb_onset_radius(filtered, 1))


class EggBoxTests(unittest.TestCase):
    def test_first_order_sum_over_one_step(self) -> None:
        from parsec_python.Pseudopotential.radial_spline import ParsecRadialSpline

        # (at coarser steps the atomic density sampled here has components beyond the cutoff itself)
        potential = _oxygen()
        step = 0.2
        table = filtered_local_table(potential, 1, step, 6)
        density = ParsecRadialSpline.from_positive_grid(potential.radii, potential.valence_density, 6)
        n = int(6.0 / step) + 2
        axis = (np.arange(-n, n) + 0.5) * step
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)

        def energies(values):
            spline = ParsecRadialSpline.from_positive_grid(potential.radii, values, 6)
            result = []
            for t in np.arange(8) / 8.0:
                d = np.linalg.norm(grid - np.array([t, 0.5, 0.5]) * step, axis=1)
                inside = d < 6.0
                result.append(step**3 * np.sum(density(d[inside]) * spline(d[inside])))
            return np.array(result)

        raw = energies(potential.channel_potentials[1])
        filtered = energies(table)
        self.assertGreater(np.ptp(raw), 20.0 * np.ptp(filtered))


class PreparedClusterTests(unittest.TestCase):
    _INPUT = """Boundary_Sphere_Radius: 6.0
Grid_Spacing: 0.35
Correlation_Type: ca
States_Num: 6
Atom_Types_Num: 1
Atom_Type: O
Local_Component: p
Cubic_Spline: .true.
begin Atom_Coord
0.05 0.11 0.6
0.05 0.11 -0.6
end Atom_Coord
"""

    def _prepare(self, value):
        from parsec_python.Input.parsec_input import parse_parsec_input
        from parsec_python.SCF.single_point import prepare_single_point

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "parsec.in").write_text(self._INPUT)
            (Path(folder) / "O_POTRE.DAT").write_bytes((_DATA / "water_O_POTRE.DAT").read_bytes())
            with _setting(value):
                translation = parse_parsec_input(Path(folder) / "parsec.in")
                return prepare_single_point(translation.problem)

    def test_all_filters_the_projectors_too(self) -> None:
        on = self._prepare("on")
        both = self._prepare("all")
        np.testing.assert_array_equal(both.ionic_potential, on.ionic_potential)
        oxygen = both.pseudopotentials["O"]
        self.assertIn(0, oxygen.filtered_projectors)
        self.assertGreater(oxygen.projector_support_radius, on.pseudopotentials["O"].projector_support_radius)
        self.assertGreater(both.nonlocal_operator.projectors.nnz, on.nonlocal_operator.projectors.nnz)

    def test_only_the_local_potential_changes(self) -> None:
        off = self._prepare("off")
        on = self._prepare("on")
        self.assertFalse(off.pseudopotentials["O"].filtered_local_potentials)
        self.assertIn(1, on.pseudopotentials["O"].filtered_local_potentials)
        self.assertGreater(np.abs(on.ionic_potential - off.ionic_potential).max(), 1e-3)
        np.testing.assert_array_equal(on.initial_density, off.initial_density)
        for name in ("projector_values",):
            if hasattr(off.nonlocal_operator, name):
                np.testing.assert_array_equal(getattr(on.nonlocal_operator, name), getattr(off.nonlocal_operator, name))
        np.testing.assert_array_equal(
            on.nonlocal_operator.as_sparse().toarray(), off.nonlocal_operator.as_sparse().toarray()
        )


if __name__ == "__main__":
    unittest.main()
