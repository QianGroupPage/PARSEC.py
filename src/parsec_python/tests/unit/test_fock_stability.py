"""The stop of the Fock loop: the bias of dexx and the stability test of a spin-symmetric state.

Independent references: the dense algebra of the ACE of a non-symmetric matrix for the bias of dexx; occupations
written by hand for the test of a spin-symmetric state; and the host Fock loop of an H3 chain with Hartree-Fock at
6000 K from a start without a moment, whose spin-symmetric state at the default Exx_Tolerance lies 0.22 Ry above
the doublet that the loop of the test reaches.
"""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.SCF.fock_diis import OccupiedBlock
from parsec_python.SCF.fock_stability import (
    FOCK_DEXX_FLOOR_ENV,
    FOCK_SPIN_STABILITY_ENV,
    KELVIN_RY,
    PROBE_SHARE,
    SETTLE_ITERATIONS,
    SpinStabilityTest,
    dexx_floor_setting,
    displaced_occupations,
    entropy,
    free_energy,
    operator_bias,
    spin_stability_setting,
    symmetric_state,
)
from parsec_python.SCF.hybrid import FockOperator, OrbitalSet, natural_orbital_sets
from parsec_python.V_xc.exchange_operator import ExchangeApplication, compress_exchange, exchange_band_energy
from parsec_python.models import ExchangeLoopIteration


@contextmanager
def _environment(**values):
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        for name, reader in ((FOCK_DEXX_FLOOR_ENV, dexx_floor_setting), (FOCK_SPIN_STABILITY_ENV, spin_stability_setting)):
            with self.subTest(name=name):
                with _environment(**{name: None}):
                    self.assertEqual(reader(), "auto")
                with _environment(**{name: " OFF "}):
                    self.assertEqual(reader(), "off")
                with _environment(**{name: "on"}), self.assertRaisesRegex(ValueError, name):
                    reader()


class _Engine:
    """The host pieces the bias needs: the cross energy of an operator with orbital sets."""

    @staticmethod
    def cross_energy(operator, sets):
        return operator.cross_energy([s.orbitals for s in sets], [s.occupations for s in sets])


class DexxBiasTests(unittest.TestCase):
    def test_bias_of_a_non_symmetric_matrix_is_its_second_order_term(self) -> None:
        """The ACE of the symmetric part of M = -Phi^T W: at P = P0 the estimate is -a_x w sum f_j (A^T M_s^-1 A)_jj,
        0 for a symmetric W."""

        generator = np.random.default_rng(5)
        rows, states = 40, 5
        phi, _ = np.linalg.qr(generator.standard_normal((rows, states)))
        occupations = np.array([1.0, 1.0, 0.6, 0.0, 0.0])
        kernel = generator.standard_normal((rows, rows))
        kernel = kernel @ kernel.T / rows + np.eye(rows)
        for skew in (0.0, 1.0e-3):
            with self.subTest(skew=skew):
                noise = generator.standard_normal((rows, rows))
                operator_matrix = kernel + skew * (noise - noise.T)
                applied = -(operator_matrix @ phi)
                energy = 0.5 * float(np.dot(occupations, np.einsum("ij,ij->j", phi, applied)))
                application = ExchangeApplication(applied, tuple(range(states)), (0, 1, 2), energy, 0, 0.0, 0.0)
                channel = compress_exchange(phi, application, fraction=0.25, spin_weight=1.0)
                operator = FockOperator(channels=(channel,), fraction=0.25, reference_energy=energy)
                bias = operator_bias(_Engine(), operator, [OrbitalSet(phi, occupations, 1.0)], 0.25)
                m = -(phi.T @ applied)
                a = 0.5 * (m - m.T)
                symmetric = 0.5 * (m + m.T)
                expected = -0.25 * 1.0 * float(np.dot(occupations, np.einsum("ij,ij->j", a, np.linalg.solve(symmetric, a))))
                self.assertAlmostEqual(bias, expected, delta=1.0e-14 + 1.0e-9 * abs(expected))
                if skew == 0.0:
                    self.assertLess(abs(bias), 1.0e-14)
                else:
                    self.assertLess(bias, 0.0)
                # The bias is the estimate dexx of the loop at P = P0: 2 E_x^ACE(P0, P0) - 2 E_x(P0).
                cross = 0.5 * exchange_band_energy(channel, phi, occupations, scaled=False)
                self.assertAlmostEqual(bias, 0.25 * (2.0 * cross - 2.0 * energy), delta=1.0e-15)


def _set(occupations, orbitals=None):
    occupations = np.asarray(occupations, dtype=np.float64)
    if orbitals is None:
        orbitals = np.eye(8)[:, : occupations.size]
    return OrbitalSet(orbitals, occupations, 1.0)


class _BlockEngine:
    """Host blocks of the occupied orbitals and the natural sets of a channel (the host engine's)."""

    @staticmethod
    def occupied_blocks(sets):
        return [{None: OccupiedBlock(np.array(s.orbitals[:, s.occupations > 1.0e-3]),
                                     np.array(s.occupations[s.occupations > 1.0e-3]))} for s in sets]

    @staticmethod
    def natural_sets(sets, natural):
        return natural_orbital_sets(sets, natural)


class SymmetricStateTests(unittest.TestCase):
    def test_which_states_are_tested(self) -> None:
        half = [1.0, 0.5, 0.0, 0.0]
        state = symmetric_state((_set(half), _set([1.0, 0.505, 0.0, 0.0])))
        self.assertIsNotNone(state)
        self.assertAlmostEqual(state.spread, 0.005)
        self.assertAlmostEqual(state.fractional, 0.5)
        # a magnetic state, a closed shell with integer occupations, one channel
        self.assertIsNone(symmetric_state((_set([1.0, 1.0, 0.0]), _set([1.0, 0.0, 0.0]))))
        self.assertIsNone(symmetric_state((_set([1.0, 1.0, 0.004]), _set([1.0, 1.0, 0.004]))))
        self.assertIsNone(symmetric_state((_set(half),)))

    def test_displacement_moves_a_share_of_the_partly_filled_levels(self) -> None:
        up = {None: OccupiedBlock(np.eye(4)[:, :3], np.array([1.0, 0.5, 0.2]))}
        down = {None: OccupiedBlock(np.eye(4)[:, :3], np.array([1.0, 0.5, 0.2]))}
        (moved_up, moved_down), moved = displaced_occupations([up, down])
        np.testing.assert_allclose(moved_up[None], [1.0, 0.5 + PROBE_SHARE * 0.5, 0.2 + PROBE_SHARE * 0.2])
        np.testing.assert_allclose(moved_down[None], [1.0, 0.5 - PROBE_SHARE * 0.5, 0.2 - PROBE_SHARE * 0.2])
        self.assertAlmostEqual(moved, PROBE_SHARE * 0.7)
        # nothing partly filled: nothing moves
        full = {None: OccupiedBlock(np.eye(4)[:, :2], np.array([1.0, 1.0]))}
        self.assertIsNone(displaced_occupations([full, dict(full)]))

    def test_a_clearly_decaying_displacement_is_stable_at_once(self) -> None:
        """Stable from the second step on, where the last ratio of the displaced moment is at most STEP_RATIO and its
        linear continuation at most PREDICTED_RATIO; ratios near 1 stay undecided (a slowly unstable saddle shows
        them: the H3 chain of the test data at 33000 K, 0.103 -> 0.090 -> 0.090 -> 0.092), as does a slow decay. The
        ratio of the verdict is kept for the next structure, which does not test a state found stable with a ratio up
        to CARRY_RATIO again."""

        from parsec_python.SCF.fock_stability import CARRY_RATIO, PREDICTED_RATIO, STEP_RATIO

        class Scf:
            spin_polarized = True
            fixed_occupations = None
            fermi_temperature_kelvin = 6000.0

        sets = (_set([1.0, 0.5, 0.0, 0.0]), _set([1.0, 0.5, 0.0, 0.0]))

        def moved(moment):
            return (_set([1.0, 0.5 + moment / 2.0, 0.0, 0.0]), _set([1.0, 0.5 - moment / 2.0, 0.0, 0.0]))

        def steps(*moments):
            test = SpinStabilityTest(Scf(), enabled=True)
            test.start(_BlockEngine(), sets, -2.0, 4)
            self.assertAlmostEqual(test.moments[0], 0.1)
            return test, [test.observe(moved(value), 5 + index) for index, value in enumerate(moments)]

        # a first step alone never decides, however strong the decay
        fast, verdicts = steps(0.01)
        self.assertEqual(verdicts, [None])
        # Na4 at 3000 K: 0.40, 0.42
        clear, verdicts = steps(0.040, 0.0168)
        self.assertEqual(verdicts, [None, "stable"])
        self.assertAlmostEqual(clear.ratio, 0.42)
        self.assertIn("stable against a spin transfer", clear.text)
        self.assertIn("decay ratios 0.40 and 0.42", clear.text)
        self.assertIn("went back to it from the copies", clear.text)
        # the marginal saddle: 0.87 then 1.00 and a rise -- never stable, growing at the end
        marginal, verdicts = steps(0.087, 0.087, 0.089)
        self.assertEqual(verdicts, [None, None, None])
        self.assertTrue(marginal.growing)
        self.assertIsNone(marginal.ratio)
        # a slow decay (the chain at 35000 K: 0.81, 0.94, 0.96): undecided, left to the end of the continuation
        slow, verdicts = steps(0.081, 0.0761, 0.0731)
        self.assertEqual(verdicts, [None, None, None])
        self.assertFalse(slow.growing)
        # ratios that rise towards 1 (0.66, 0.84) wait for one that levels off (0.89: continued 0.94)
        rising, verdicts = steps(0.066, 0.0554, 0.0493)
        self.assertEqual(verdicts, [None, None, "stable"])
        self.assertLessEqual(rising.ratio, STEP_RATIO)
        self.assertLessEqual(2.0 * rising.ratio - 0.0554 / 0.066, PREDICTED_RATIO)
        # the next structure of a relaxation
        carried = SpinStabilityTest(Scf(), enabled=True)
        carried.skip(CARRY_RATIO)
        self.assertTrue(carried.waiting)
        self.assertIsNone(carried.start(_BlockEngine(), sets, -2.0, 3))
        self.assertIn("not tested again", carried.text)
        self.assertIn("taken over from such a structure", carried.text)
        self.assertEqual(carried.ratio, CARRY_RATIO)
        self.assertFalse(carried.waiting)
        # a magnetic state there carries nothing on
        magnetic = SpinStabilityTest(Scf(), enabled=True)
        magnetic.skip(0.1)
        self.assertIsNone(magnetic.start(_BlockEngine(), (_set([1.0, 1.0]), _set([1.0, 0.0])), -2.0, 3))
        self.assertIsNone(magnetic.ratio)
        self.assertEqual(magnetic.text, "")

    def test_bloch_sets_and_the_results_tested(self) -> None:
        """The Bloch factors of a cell hold an occupation array per k-point and the weights of the k-points; the
        test takes one k-point (the Gamma point of a spin-polarized cell runs as a mesh of one point), no mesh."""

        from types import SimpleNamespace

        from parsec_python.SCF.fock_stability import channel_electrons, single_point

        def bloch(*rows, weights):
            return SimpleNamespace(occupations=tuple(np.asarray(row, dtype=np.float64) for row in rows),
                                   weights=np.asarray(weights, dtype=np.float64))

        gamma = (bloch([1.0, 0.5, 0.0], weights=[1.0]), bloch([1.0, 0.5, 0.0], weights=[1.0]))
        self.assertIsNotNone(symmetric_state(gamma))
        self.assertAlmostEqual(entropy(gamma), 2.0 * np.log(2.0), places=14)
        mesh = (bloch([1.0, 0.5], [1.0, 0.0], weights=[0.25, 0.75]), bloch([1.0, 0.0], [1.0, 0.0], weights=[0.25, 0.75]))
        np.testing.assert_allclose(channel_electrons(mesh), [1.125, 1.0])
        self.assertAlmostEqual(entropy(mesh), 0.25 * np.log(2.0), places=14)
        self.assertTrue(single_point(SimpleNamespace()))
        self.assertTrue(single_point(SimpleNamespace(k_points=np.zeros((1, 3)))))
        self.assertFalse(single_point(SimpleNamespace(k_points=np.zeros((2, 3)))))

    def test_meshes_of_several_k_points(self) -> None:
        """``PARSEC_FOCK_SPIN_STABILITY_MESH``: a mesh of several k-points is tested under ``auto`` (an opt-in), not
        under ``off`` (the default); the electrons the displacement moves count with the weights of the k-points (one
        block per k-point, ``weight`` the points of the mesh it stands for), one k-point and clusters as before."""

        from types import SimpleNamespace

        from parsec_python.SCF.fock_stability import (
            FOCK_SPIN_STABILITY_MESH_ENV,
            mesh_stability_setting,
            tested_result,
        )
        from parsec_python.SCF.hybrid_periodic import BlochOccupiedBlock

        mesh = SimpleNamespace(k_points=np.zeros((4, 3)))
        with _environment(**{FOCK_SPIN_STABILITY_MESH_ENV: None}):
            self.assertEqual(mesh_stability_setting(), "off")
            self.assertFalse(tested_result(mesh))
        with _environment(**{FOCK_SPIN_STABILITY_MESH_ENV: " AUTO "}):
            self.assertEqual(mesh_stability_setting(), "auto")
            self.assertTrue(tested_result(mesh))
        with _environment(**{FOCK_SPIN_STABILITY_MESH_ENV: "off"}):
            self.assertFalse(tested_result(mesh))
            self.assertTrue(tested_result(SimpleNamespace(k_points=np.zeros((1, 3)))))
            self.assertTrue(tested_result(SimpleNamespace()))
        with _environment(**{FOCK_SPIN_STABILITY_MESH_ENV: "on"}):
            with self.assertRaisesRegex(ValueError, FOCK_SPIN_STABILITY_MESH_ENV):
                mesh_stability_setting()
            # read with PARSEC_FOCK_SPIN_STABILITY, which the preparations check
            with self.assertRaisesRegex(ValueError, FOCK_SPIN_STABILITY_MESH_ENV):
                spin_stability_setting()

        def blocks(weights, rows):
            return {t: BlochOccupiedBlock(np.eye(4, dtype=complex)[:, : len(row)], np.asarray(row, dtype=float), w)
                    for t, (w, row) in enumerate(zip(weights, rows))}

        # Gamma (weight 1) and a star of 7 points: half-filled levels at both, 1/8 and 7/8 of the electrons moved
        up = blocks((1.0, 7.0), ([1.0, 0.5], [1.0, 0.5]))
        down = blocks((1.0, 7.0), ([1.0, 0.5], [1.0, 0.5]))
        (moved_up, moved_down), moved = displaced_occupations([up, down])
        self.assertAlmostEqual(moved, PROBE_SHARE * 0.5, places=14)
        np.testing.assert_allclose(moved_up[1], [1.0, 0.5 + PROBE_SHARE * 0.5])
        np.testing.assert_allclose(moved_down[1], [1.0, 0.5 - PROBE_SHARE * 0.5])
        # one k-point: the count of before
        single = blocks((1.0,), ([1.0, 0.5],))
        self.assertAlmostEqual(displaced_occupations([single, blocks((1.0,), ([1.0, 0.5],))])[1], PROBE_SHARE * 0.5)

    def test_entropy_and_free_energy(self) -> None:
        sets = (_set([1.0, 0.5, 0.0]), _set([0.25, 0.0, 0.0]))
        expected = 2.0 * np.log(2.0) - (0.25 * np.log(0.25) + 0.75 * np.log(0.75)) - np.log(2.0)
        self.assertAlmostEqual(entropy(sets), expected, places=14)
        self.assertAlmostEqual(free_energy(-1.0, sets, 6000.0), -1.0 - KELVIN_RY * 6000.0 * expected, places=14)
        self.assertEqual(free_energy(-1.0, sets, 0.0), -1.0)

    def test_start_builds_the_displaced_sets_and_the_decision(self) -> None:
        class Scf:
            spin_polarized = True
            fixed_occupations = None
            fermi_temperature_kelvin = 6000.0

        sets = (_set([1.0, 0.5, 0.0, 0.0]), _set([1.0, 0.5, 0.0, 0.0]))
        test = SpinStabilityTest(Scf(), enabled=True)
        displaced = test.start(_BlockEngine(), sets, -2.0, 4)
        self.assertTrue(test.probing)
        np.testing.assert_allclose(displaced[0].occupations[:2], [1.0, 0.55])
        np.testing.assert_allclose(displaced[1].occupations[:2], [1.0, 0.45])
        self.assertAlmostEqual(test.moments[0], 0.1)
        self.assertTrue(test.return_plain)
        magnetic = (_set([1.0, 1.0, 0.0, 0.0]), _set([1.0, 0.0, 0.0, 0.0]))
        # a growing displacement is followed to the end, where a lower state ends the test
        self.assertIsNone(test.observe((_set([1.0, 0.8, 0.0, 0.0]), _set([1.0, 0.2, 0.0, 0.0])), 5))
        self.assertIsNone(test.observe(magnetic, 6))
        self.assertTrue(test.growing)
        # a lower state whose loop stopped on an estimated exchange error of a magnitude above the tolerance (a
        # negative one passes the one-sided stop test of the loop) is not kept at once: two-sided; the continuation
        # goes on with plain steps for up to SETTLE_ITERATIONS, and goes back where the magnitude stays above
        unsettled = SpinStabilityTest(Scf(), enabled=True)
        unsettled.tolerance = 1.0e-6
        unsettled.start(_BlockEngine(), sets, -2.0, 4)
        unsettled.observe(magnetic, 5)
        self.assertEqual(unsettled.decide(magnetic, -2.2, True, 9, error=-1.3e-5), "continue")
        self.assertEqual(unsettled.settle_limit, 9 + SETTLE_ITERATIONS)
        self.assertTrue(unsettled.probing)
        self.assertEqual(unsettled.decide(magnetic, -2.2, True, 10, error=-2.0e-5), "continue")
        self.assertEqual(unsettled.settle_limit, 9 + SETTLE_ITERATIONS)
        self.assertEqual(unsettled.decide(magnetic, -2.2, True, 9 + SETTLE_ITERATIONS, error=-1.1e-5), "return")
        self.assertIn("estimated exchange error of -1.1E-05 Ry", unsettled.text)
        self.assertIn(f"first at outer iteration 9, -1.3E-05 Ry, then {SETTLE_ITERATIONS} more", unsettled.text)
        # where the magnitude goes below, the lower state is kept, and the note says how it got there
        settling = SpinStabilityTest(Scf(), enabled=True)
        settling.tolerance = 1.0e-6
        settling.start(_BlockEngine(), sets, -2.0, 4)
        settling.observe(magnetic, 5)
        self.assertEqual(settling.decide(magnetic, -2.2, True, 9, error=-1.3e-5), "continue")
        self.assertEqual(settling.decide(magnetic, -2.2, True, 12, error=3.0e-7), "keep")
        self.assertIn("unstable", settling.text)
        self.assertIn("first stopped at outer iteration 9 on an estimated exchange error of -1.3E-05 Ry", settling.text)
        test.tolerance = 1.0e-6
        self.assertEqual(test.decide(magnetic, -2.2, True, 9, error=-4.0e-7), "keep")
        self.assertIn("unstable", test.text)
        self.assertFalse(test.probing)
        self.assertIsNone(test.ratio)
        # a growing one that ends higher goes back to the copies of the symmetric state, and ends there
        again = SpinStabilityTest(Scf(), enabled=True)
        again.start(_BlockEngine(), sets, -2.0, 4)
        again.observe(magnetic, 5)
        self.assertEqual(again.decide(magnetic, -1.9, True, 9), "return")
        back = again.return_sets(_BlockEngine(), sets)
        np.testing.assert_allclose(back[0].occupations[:2], [1.0, 0.5])
        np.testing.assert_allclose(back[1].occupations[:2], [1.0, 0.5])
        again.observe(sets, 10)
        self.assertEqual(again.decide(sets, -2.0, True, 10), "keep")
        self.assertIn("found no lower state", again.text)
        self.assertIn("it ends there after outer iteration 10", again.text)
        # not armed: occup.in, no temperature, the switch off
        Scf.fixed_occupations = (1.0, 0.5)
        self.assertFalse(SpinStabilityTest(Scf(), enabled=True).armed)
        Scf.fixed_occupations = None
        self.assertFalse(SpinStabilityTest(Scf(), enabled=False).armed)


class SpinFlipTests(unittest.TestCase):
    """The spin-flip test of a spin-symmetric state with integer occupations (PARSEC_FOCK_SPIN_FLIP)."""

    def test_setting_and_arming(self) -> None:
        from parsec_python.SCF.fock_stability import FOCK_SPIN_FLIP_ENV, spin_flip_setting

        with _environment(**{FOCK_SPIN_FLIP_ENV: None}):
            self.assertEqual(spin_flip_setting(), "auto")
        for value in ("off", "margin", "ionic"):
            with _environment(**{FOCK_SPIN_FLIP_ENV: f" {value.upper()} "}):
                self.assertEqual(spin_flip_setting(), value)
        with _environment(**{FOCK_SPIN_FLIP_ENV: "on"}), self.assertRaisesRegex(ValueError, FOCK_SPIN_FLIP_ENV):
            spin_stability_setting()

        class Scf:
            spin_polarized = True
            fixed_occupations = None
            fermi_temperature_kelvin = 0.0

        with _environment(**{FOCK_SPIN_FLIP_ENV: "auto"}):
            # a closed shell needs no temperature for the flip; the test of a partly filled level does
            test = SpinStabilityTest(Scf(), enabled=True)
            self.assertTrue(test.flip_armed and not test.armed and test.waiting)
            self.assertFalse(SpinStabilityTest(Scf(), enabled=False).flip_armed)
        with _environment(**{FOCK_SPIN_FLIP_ENV: None}):
            # (the default since 2026-11-29)
            self.assertTrue(SpinStabilityTest(Scf(), enabled=True).waiting)
        with _environment(**{FOCK_SPIN_FLIP_ENV: "off"}):
            self.assertFalse(SpinStabilityTest(Scf(), enabled=True).waiting)
        # the threshold of each value, and where it acts: in an ionic loop (a relaxation, molecular dynamics) only
        # under ionic; the others still estimate (their NOTE)
        for value, threshold, acts in (("auto", 0.0, False), ("margin", 0.1, False), ("ionic", 0.1, True)):
            with _environment(**{FOCK_SPIN_FLIP_ENV: value}):
                single = SpinStabilityTest(Scf(), enabled=True)
                ionic = SpinStabilityTest(Scf(), enabled=True, ionic=True)
            self.assertEqual(single.flip_threshold, threshold)
            self.assertTrue(single.flip_acts and single.flip_armed and ionic.flip_armed)
            self.assertEqual(ionic.flip_acts, acts)

    def test_the_states_flipped_and_the_natural_orbitals(self) -> None:
        from parsec_python.SCF.fock_stability import FlipEstimate, flipped_natural, integer_symmetric_state

        closed = (_set([1.0, 1.0, 0.0, 0.0]), _set([1.0, 1.0, 0.0, 0.0]))
        self.assertIsNotNone(integer_symmetric_state(closed))
        self.assertIsNone(integer_symmetric_state((_set([1.0, 0.5, 0.0, 0.0]), _set([1.0, 0.5, 0.0, 0.0]))))
        self.assertIsNone(integer_symmetric_state((_set([1.0, 1.0, 0.0, 0.0]), _set([1.0, 0.0, 0.0, 0.0]))))
        blocks = _BlockEngine.occupied_blocks(closed)
        estimate = FlipEstimate(value=-0.1, occupied=1, empty=2, gap=0.3, coulomb=0.4)
        natural = flipped_natural(blocks, closed, estimate)
        sets = _BlockEngine.natural_sets(closed, natural)
        np.testing.assert_allclose(sets[0].occupations, [1.0, 1.0, 1.0, 0.0])
        np.testing.assert_allclose(sets[1].occupations, [1.0, 0.0, 0.0, 0.0])
        # the up channel holds the empty orbital as an occupied column, its empty states orthonormal to it
        np.testing.assert_allclose(sets[0].orbitals[:, 2], closed[0].orbitals[:, 2])
        np.testing.assert_allclose(sets[0].orbitals.T @ sets[0].orbitals, np.eye(sets[0].orbitals.shape[1]), atol=1e-14)
        # the copies of the symmetric state are not changed
        np.testing.assert_allclose(blocks[1][None].occupations, [1.0, 1.0])

    def test_the_estimate_of_two_gaussian_orbitals(self) -> None:
        """J_ia of the densities of two normalized s Gaussians against the closed form ``2 erf(sqrt(mu) R)/R`` (Ry,
        ``mu = p q/(p + q)`` of the density exponents)."""

        from types import SimpleNamespace

        from scipy.special import erf

        from parsec_python.Grid import build_cluster_grid
        from parsec_python.SCF.fock_stability import spin_flip_estimate
        from parsec_python.models import GridSettings, HartreeSettings

        grid = build_cluster_grid(GridSettings(spacing=0.25, radius=8.0, expansion_order=12))
        points = grid.coordinates
        alpha, beta, separation = 0.6, 0.45, 1.3
        first = np.exp(-alpha * np.sum((points - [0.0, 0.0, -0.5 * separation]) ** 2, axis=1))
        second = np.exp(-beta * np.sum((points - [0.0, 0.0, 0.5 * separation]) ** 2, axis=1))
        first /= np.linalg.norm(first)
        second -= first * float(first @ second)
        second /= np.linalg.norm(second)
        orbitals = np.column_stack([first, second])
        sets = (OrbitalSet(orbitals, np.array([1.0, 0.0]), 1.0), OrbitalSet(orbitals, np.array([1.0, 0.0]), 1.0))
        levels = np.array([-0.6, 0.1])
        result = SimpleNamespace(spin=(SimpleNamespace(eigenvalues=levels), SimpleNamespace(eigenvalues=levels)))
        system = SimpleNamespace(grid=grid, input=SimpleNamespace(hartree=HartreeSettings()))
        estimate = spin_flip_estimate(system, sets, result)
        self.assertEqual((estimate.occupied, estimate.empty), (0, 1))
        self.assertAlmostEqual(estimate.gap, 0.7, places=14)
        # the second orbital is orthogonalized against the first: its density is no longer one Gaussian, so the
        # reference is the integral of the densities on the grid with the exact potential of the first
        p = 2.0 * alpha
        rho_first = first * first / grid.volume_element
        distance = np.linalg.norm(points - [0.0, 0.0, -0.5 * separation], axis=1)
        exact_potential = np.where(distance > 1e-12, 2.0 * erf(np.sqrt(p) * distance) / np.maximum(distance, 1e-12),
                                   4.0 * np.sqrt(p / np.pi))
        reference = float((second * second) @ exact_potential)
        self.assertAlmostEqual(estimate.coulomb, reference, delta=2.0e-4 * reference)
        self.assertAlmostEqual(estimate.value, estimate.gap - estimate.coulomb, places=14)
        self.assertGreater(float(rho_first.sum() * grid.volume_element), 0.999)
        # the host plan of an engine's Coulomb pair solver is taken instead of a new one: the same numbers
        from parsec_python.Hartree.kronecker import KroneckerPoisson
        from parsec_python.SCF.fock_stability import _engine_pair_solver
        from parsec_python.V_xc.exact_exchange import pair_hartree_settings

        plan = KroneckerPoisson(grid, multipole_order=pair_hartree_settings(HartreeSettings()).multipole_order)
        engine = SimpleNamespace(solvers=SimpleNamespace(parts=((1.0, plan),)))
        self.assertIs(_engine_pair_solver(engine), plan)
        self.assertEqual(spin_flip_estimate(system, sets, result, engine=engine), estimate)
        # the parts of a weighted pair solver: the weighted sum of their potentials
        weighted = _engine_pair_solver(SimpleNamespace(solvers=SimpleNamespace(parts=((0.25, plan), (0.5, plan)))))
        probe = (first * first / grid.volume_element)[:, None]
        np.testing.assert_allclose(weighted.solve_batch(probe), 0.75 * plan.solve_batch(probe), rtol=1e-14, atol=0)
        self.assertIsNone(_engine_pair_solver(None))
        self.assertIsNone(_engine_pair_solver(SimpleNamespace(solvers=None)))

    def test_the_flip_on_the_wedge_of_a_mesh(self) -> None:
        """The Bloch factors of the silicon cube's 2x2x2 wedge: the flip moves one electron per cell out of the highest
        down levels into the lowest up levels (a level of weight w holds w electrons per cell; the last one reached in
        part), the estimate is the band change plus a_x times the second order of the frozen orbitals (the Hartree
        energy of the moved density and the exchange of each channel's moved shares, which the engine forms; checked
        against the exchange of the flipped state less that of the closed shell), and the flipped sets hold the
        electrons moved."""

        from types import SimpleNamespace

        from parsec_python.SCF.fock_stability import MESH_FLIP_ELECTRONS, _periodic_coulomb, channel_electrons
        from parsec_python.SCF.fock_stability import flipped_natural, integer_symmetric_state, spin_flip_estimate
        from parsec_python.SCF.hybrid import hybrid_definition
        from parsec_python.SCF.hybrid_periodic import BlochExchange
        from parsec_python.tests.unit.test_hybrid_image_pairs import _cube_wedge
        from parsec_python.V_xc.bloch_exchange import bloch_orbital_set

        system, k_points, weights, box, stars = _cube_wedge("2 2 2")
        self.assertLess(float(np.max(np.abs(_periodic_coulomb(box, np.ones(box.size))))), 1e-12)
        generator = np.random.default_rng(3)
        blocks, occupations, levels = [], [], []
        for t in range(len(k_points)):
            block = generator.standard_normal((box.size, 4)) + 1j * generator.standard_normal((box.size, 4))
            blocks.append(np.linalg.qr(block)[0])
            occupations.append(np.array([1.0, 1.0, 0.0, 0.0]))
            levels.append(np.array([-0.5, -0.1 + 0.01 * t, 0.2 - 0.01 * t, 0.6]))
        sets = tuple(bloch_orbital_set(k_points, weights, blocks, occupations, 1.0, box, stars) for _ in range(2))
        self.assertIsNotNone(integer_symmetric_state(sets))
        pooled = np.concatenate(levels)
        result = SimpleNamespace(k_points=k_points, eigenvalues_up=pooled, eigenvalues_down=pooled)
        engine = BlochExchange(system, hybrid_definition(system.input.scf), k_points, weights)
        engine.stars = stars
        with self.assertRaises(NotImplementedError):
            spin_flip_estimate(system, sets, result, fraction=0.25)
        estimate = spin_flip_estimate(system, sets, result, fraction=0.25, engine=engine)
        self.assertAlmostEqual(estimate.moved, MESH_FLIP_ELECTRONS, places=14)
        moved_down = sum(weights[t] * share for t, _n, share in estimate.occupied)
        moved_up = sum(weights[t] * share for t, _n, share in estimate.empty)
        self.assertAlmostEqual(moved_down, 1.0, places=12)
        self.assertAlmostEqual(moved_up, 1.0, places=12)
        # the second level of every k-point (one electron per cell in all) leaves, the third of every k-point fills
        self.assertEqual(sorted((t, n) for t, n, _share in estimate.occupied), [(t, 1) for t in range(len(k_points))])
        self.assertEqual(sorted((t, n) for t, n, _share in estimate.empty), [(t, 2) for t in range(len(k_points))])
        band = sum(weights[t] * s * levels[t][n] for t, n, s in estimate.empty) - sum(
            weights[t] * s * levels[t][n] for t, n, s in estimate.occupied
        )
        self.assertAlmostEqual(estimate.gap, band, places=12)
        hartree, exchange_up, exchange_down = estimate.terms
        self.assertGreaterEqual(hartree, 0.0)
        self.assertLess(exchange_up, 0.0)
        self.assertLess(exchange_down, 0.0)
        self.assertAlmostEqual(estimate.coulomb, hartree + exchange_up + exchange_down, places=12)
        self.assertAlmostEqual(estimate.value, estimate.gap + 0.25 * estimate.coulomb, places=12)
        flipped = engine.natural_sets(sets, flipped_natural(engine.occupied_blocks(sets), sets, estimate))
        before = channel_electrons(sets)
        after = channel_electrons(flipped)
        self.assertAlmostEqual(after[0] - before[0], estimate.moved, places=12)
        self.assertAlmostEqual(after[1] - before[1], -estimate.moved, places=12)
        # The whole mesh reduced by time reversal (every point its own partner), where the exchange is a quadratic
        # form of any orbitals (the images of a wedge are one only for orbitals of its symmetry): E_x of the flipped
        # state less that of the closed shell, less the first order (the closed shell's operator on the moved levels),
        # is the exchange of the moved shares of the estimate.
        fractions = np.array([[a, b, c] for a in (0.0, 0.5) for b in (0.0, 0.5) for c in (0.0, 0.5)])
        points = fractions @ np.asarray(box.reciprocal, dtype=np.float64)
        mesh = BlochExchange.__new__(BlochExchange)
        mesh.potentials, mesh.batch_size, mesh.box, mesh.stars = engine.potentials, engine.batch_size, box, None
        blocks, occupations, levels = [], [], []
        for t in range(8):
            block = generator.standard_normal((box.size, 4)) + 1j * generator.standard_normal((box.size, 4))
            blocks.append(np.linalg.qr(block)[0])
            occupations.append(np.array([1.0, 1.0, 0.0, 0.0]))
            levels.append(np.array([-0.5, -0.1 + 0.01 * t, 0.2 - 0.01 * t, 0.6]))
        full = tuple(bloch_orbital_set(points, np.full(8, 0.125), blocks, occupations, 1.0, box) for _ in range(2))
        pooled = np.concatenate(levels)
        estimate = spin_flip_estimate(
            system, full, SimpleNamespace(k_points=points, eigenvalues_up=pooled, eigenvalues_down=pooled),
            fraction=0.25, engine=mesh,
        )
        _hartree, exchange_up, exchange_down = estimate.terms
        flipped = mesh.natural_sets(full, flipped_natural(mesh.occupied_blocks(full), full, estimate))
        closed = mesh.exchange(full)
        opened = mesh.exchange(flipped)
        operator = mesh.fock_operator(full, mesh.exchange(full, columns="all"), 1.0)
        first = 0.0
        for spin, (sign, moves) in enumerate(((1.0, estimate.empty), (-1.0, estimate.occupied))):
            for t, n, share in moves:
                value = operator.channels[spin].operators[t].expectation_values(blocks[t][:, [n]], scaled=False)[0]
                first += sign * 0.125 * share * float(value)
        second = sum(a.energy for a in opened) - sum(a.energy for a in closed) - first
        self.assertAlmostEqual(second, exchange_up + exchange_down, delta=1e-10 * abs(second))

    def test_the_closed_shell_of_stretched_h2_flips_to_the_triplet(self) -> None:
        """Hartree-Fock of H2 from no moment: at 5 bohr the closed shell lies 0.14 Ry above the triplet, its estimate
        is negative and the test reaches the triplet; at 1.4 bohr the estimate is positive and nothing changes."""

        from parsec_python.SCF.fock_stability import FOCK_SPIN_FLIP_ENV

        flipped = _run_h2(5.0, **{FOCK_SPIN_FLIP_ENV: "auto"})
        self.assertTrue(flipped.converged)
        self.assertGreater(SpinSaddleLoopTests.moment(flipped), 1.99)
        self.assertIn("was unstable", flipped.exact_exchange.spin_stability)
        self.assertIn("lower in E - TS", flipped.exact_exchange.spin_stability)
        bound = _run_h2(1.4, **{FOCK_SPIN_FLIP_ENV: "auto"})
        before = _run_h2(1.4, **{FOCK_SPIN_FLIP_ENV: "off"})
        self.assertIn("stable against a spin flip", bound.exact_exchange.spin_stability)
        self.assertEqual(bound.energies.total, before.energies.total)
        self.assertLess(abs(SpinSaddleLoopTests.moment(bound)), 1.0e-12)
        # a structure of an ionic loop: auto keeps the closed shell (the bits of off) and names its estimate; ionic
        # flips as a single point does
        kept = _run_h2(5.0, ionic=True, **{FOCK_SPIN_FLIP_ENV: "auto"})
        closed = _run_h2(5.0, ionic=True, **{FOCK_SPIN_FLIP_ENV: "off"})
        self.assertEqual(kept.energies.total, closed.energies.total)
        self.assertLess(abs(SpinSaddleLoopTests.moment(kept)), 1.0e-12)
        self.assertIn("a single point would try the flip", kept.exact_exchange.spin_stability)
        self.assertEqual(closed.exact_exchange.spin_stability, "")
        moved = _run_h2(5.0, ionic=True, **{FOCK_SPIN_FLIP_ENV: "ionic"})
        self.assertGreater(SpinSaddleLoopTests.moment(moved), 1.99)
        self.assertAlmostEqual(moved.energies.total, flipped.energies.total, delta=1.0e-6)


class RunnerEngineTests(unittest.TestCase):
    def test_the_engine_of_the_runner_carries_what_its_guard_reads(self) -> None:
        """The Fock engine of the MPI runner (a DeviceFockEngine that does not call its constructor) has the attributes
        that the weighted guard and the start of a meta-GGA hybrid read: without them every cluster hybrid on the
        runner stopped at its semilocal start (AttributeError)."""

        from types import SimpleNamespace

        from parsec_python.acceleration.SCF.hybrid_mpi import MPIFockEngine

        class Exchange:
            @staticmethod
            def pair_solvers(system, definition):
                return SimpleNamespace(description="stub")

        for occupations, expected in ((None, False), ((1.0, 1.0), True)):
            system = SimpleNamespace(input=SimpleNamespace(scf=SimpleNamespace(fixed_occupations=occupations)))
            engine = MPIFockEngine(Exchange(), system, "definition")
            self.assertIs(engine.fixed_occupations, expected)
            self.assertEqual(engine.definition, "definition")
        # occup.in: the guard returns before it reads the result
        self.assertIsNone(engine.weighted_guard(None, "the semilocal start of the Fock loop"))


class SpinSaddleLoopTests(unittest.TestCase):
    """The host Fock loop of a spin-polarized H3 chain with Hartree-Fock at 6000 K from a start without a moment."""

    TEXT = """Boundary_Conditions: cluster
Cluster_Domain_Shape: sphere
Boundary_Sphere_Radius: 5.0 bohr
Grid_Spacing: 0.5 bohr
Coordinate_Unit: Cartesian_Bohr
Expansion_Order: 6
Solver_Lpole: 4
Hartree_Atomic_Tail: off
States_Num: 6
Fermi_Temp: {temperature}
Max_Iter: 80
Convergence_Criterion: 1.0e-6 Ry
Eigensolver: chebff
Mixing_Method: Anderson
Mixing_Param: 0.3
Spin_Polarization: true
Atom_Types_Num: 1
Atom_Type: H
Pseudopotential_Format: martins_new
Local_Component: s
Initial_Spin_Polarization: 0.0
begin Atom_Coord
  0.0 0.0 -1.8
  0.0 0.0  0.0
  0.0 0.0  1.8
end Atom_Coord
Correlation_Type: hf
{extra}"""

    def run_case(self, temperature=6000, extra="", **switches):
        from parsec_python.Input import parse_parsec_input
        from parsec_python.SCF import prepare_single_point, run_scf

        directory = Path(tempfile.mkdtemp(prefix="parsec_fock_stability_"))
        try:
            library = Path(__file__).resolve().parents[1] / "data"
            shutil.copy(library / "H_POTRE.DAT", directory / "H_POTRE.DAT")
            (directory / "parsec.in").write_text(self.TEXT.format(temperature=temperature, extra=extra))
            records = []
            with _environment(**switches):
                result = run_scf(prepare_single_point(parse_parsec_input(directory / "parsec.in").problem),
                                 callback=records.append)
            return result, [record for record in records if isinstance(record, ExchangeLoopIteration)]
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def moment(result) -> float:
        return float(np.sum(result.spin[0].occupations) - np.sum(result.spin[1].occupations))


    def test_the_saddle_is_left_for_the_doublet(self) -> None:
        tested, tested_outer = self.run_case(**{FOCK_SPIN_STABILITY_ENV: None, FOCK_DEXX_FLOOR_ENV: None})
        before, before_outer = self.run_case(**{FOCK_SPIN_STABILITY_ENV: "off", FOCK_DEXX_FLOOR_ENV: "off"})
        self.assertTrue(tested.converged and before.converged)
        # off: the loop stops at its spin-symmetric state, half of an electron in each channel's second level
        self.assertLess(abs(self.moment(before)), 1.0e-2)
        self.assertEqual(before.exact_exchange.spin_stability, "")
        # auto: the test leaves it for the doublet, 0.22 Ry lower
        self.assertGreater(abs(self.moment(tested)), 0.99)
        self.assertLess(tested.energies.total, before.energies.total - 0.2)
        self.assertIn("was unstable", tested.exact_exchange.spin_stability)
        start = next(record.iteration for record in tested_outer if "stability test" in record.outer_note)
        self.assertTrue(tested_outer[start].converged)
        self.assertLess(start, tested_outer[-1].iteration)
        # the steps up to the state of the test are those of the loop without it (the bias of dexx is far below
        # Exx_Tolerance here)
        self.assertEqual(start, before_outer[-1].iteration)
        self.assertAlmostEqual(tested_outer[start].total_energy, before.energies.total, delta=1.0e-7)
        # the loop of the test is plain: no extrapolation after its start
        self.assertFalse(any(record.extrapolated for record in tested_outer[start:]))
        self.assertIsNone(tested.exact_exchange.instability)

    def test_a_stable_state_is_kept(self) -> None:
        """At 35000 K the spin-symmetric state is stable: the displacement decays slowly, the continuation finds no
        lower state, and the loop goes back to the copies of the symmetric state's orbitals and ends there, without a
        moment."""

        tested, outer = self.run_case(temperature=35000)
        before, before_outer = self.run_case(
            temperature=35000, **{FOCK_SPIN_STABILITY_ENV: "off", FOCK_DEXX_FLOOR_ENV: "off"}
        )
        self.assertTrue(tested.converged and before.converged)
        self.assertLess(abs(self.moment(tested)), 1.0e-8)
        text = tested.exact_exchange.spin_stability
        # its ratios (0.81, 0.94, 0.96) leave the verdict to the end of the continuation, which finds no lower state
        self.assertIn("found no lower state", text)
        self.assertIn("went back to the symmetric state", text)
        self.assertIn("it ends there", text)
        self.assertIsNone(tested.exact_exchange.spin_stability_ratio)
        start = next(record.iteration for record in outer if "stability test" in record.outer_note)
        self.assertEqual(start, before_outer[-1].iteration)
        self.assertAlmostEqual(tested.energies.total, before.energies.total, delta=5.0e-4)

    def test_a_slowly_unstable_saddle_is_left(self) -> None:
        """At 33000 K the ratios of the displaced moment stay near 1 (0.87, 1.00, 1.02): no early verdict; the
        continuation grows to a state 8.2e-4 Ry lower in E - TS, which is kept."""

        tested, _outer = self.run_case(temperature=33000)
        self.assertTrue(tested.converged)
        text = tested.exact_exchange.spin_stability
        self.assertIn("was unstable", text)
        self.assertNotIn("stable against a spin transfer", text)
        self.assertGreater(abs(self.moment(tested)), 0.2)

    def test_an_unknown_value_is_refused_before_the_run(self) -> None:
        from parsec_python import cli as cli_module

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            shutil.copy(Path(__file__).resolve().parents[1] / "data" / "H_POTRE.DAT", directory / "H_POTRE.DAT")
            path = directory / "parsec.in"
            path.write_text(self.TEXT.format(temperature=6000, extra=""))
            for name in (FOCK_SPIN_STABILITY_ENV, FOCK_DEXX_FLOOR_ENV):
                with self.subTest(name=name):
                    errors = StringIO()
                    with _environment(**{name: "maybe"}), redirect_stdout(StringIO()), redirect_stderr(errors):
                        code = cli_module.main([str(path), "--quiet"])
                    self.assertEqual(code, 2)
                    self.assertIn(name, errors.getvalue())
                    self.assertFalse((directory / "parsec.out").exists())


def _run_h2(bond: float, ionic: bool = False, **switches):
    """The host Fock loop of H2 with Hartree-Fock at ``bond`` bohr from no moment, 1000 K (the spin-flip test);
    ``ionic``: the structure taken as one of an ionic loop (``SinglePointInput.ionic_loop``)."""

    from dataclasses import replace

    from parsec_python.Input import parse_parsec_input
    from parsec_python.SCF import prepare_single_point, run_scf

    text = SpinSaddleLoopTests.TEXT.format(temperature=1000, extra="")
    text = text.replace("Boundary_Sphere_Radius: 5.0 bohr", f"Boundary_Sphere_Radius: {5.0 + 0.5 * bond} bohr")
    text = text.replace("States_Num: 6", "States_Num: 4")
    text = text.replace(
        "  0.0 0.0 -1.8\n  0.0 0.0  0.0\n  0.0 0.0  1.8\n", f"  0.0 0.0 {0.5 * bond}\n  0.0 0.0 {-0.5 * bond}\n"
    )
    directory = Path(tempfile.mkdtemp(prefix="parsec_spin_flip_"))
    try:
        library = Path(__file__).resolve().parents[1] / "data"
        shutil.copy(library / "H_POTRE.DAT", directory / "H_POTRE.DAT")
        (directory / "parsec.in").write_text(text)
        with _environment(**switches):
            problem = parse_parsec_input(directory / "parsec.in").problem
            return run_scf(prepare_single_point(replace(problem, ionic_loop=True) if ionic else problem))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
