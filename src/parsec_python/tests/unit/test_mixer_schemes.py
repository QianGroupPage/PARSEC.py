"""The opt-in mixer schemes: periodic Pulay and an adaptive depth of the Anderson mixer (``PARSEC_ANDERSON_PERIOD``,
``PARSEC_ANDERSON_DEPTH``), a magnetization parameter (``PARSEC_MAGNETIZATION_MIXING``,
``PARSEC_MAGNETIZATION_ROTATION_MIXING``), from the start or after a stall (``PARSEC_MIXING_STALL``).

Off values: the Anderson mixer bit for bit as ``anderson.f90`` (a transcription of the former loop), the wrappers
absent.  On values: the step rules of the papers on small linear and nonlinear fixed-point problems, the same fixed
point, and refusals of unknown values.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.Mixer import AndersonMixer, make_mixer
from parsec_python.Mixer.anderson_schedule import (
    ADAPTIVE_MAX_DEPTH,
    AndersonSchedule,
    anderson_depth_setting,
    anderson_period_setting,
)
from parsec_python.Mixer.magnetization import STALL_RATIO, STALL_WINDOW, MagnetizationMixer, magnetization_mixer
from parsec_python.Mixer.schemes import scheme_mixer, validate_mixer_switches
from parsec_python.models import MixingSettings

SWITCHES = (
    "PARSEC_ANDERSON_PERIOD",
    "PARSEC_ANDERSON_DEPTH",
    "PARSEC_MAGNETIZATION_MIXING",
    "PARSEC_MAGNETIZATION_ROTATION_MIXING",
    "PARSEC_MIXING_STALL",
    "PARSEC_FORTRAN_NUMERICS",
)


def _clean(**values):
    environment = {key: value for key, value in os.environ.items() if key not in SWITCHES}
    environment.update(values)
    return mock.patch.dict(os.environ, environment, clear=True)


def _former_anderson(settings, pairs):
    """The Anderson loop of the tree before the schemes (anderson.f90), for the bits of the off values."""

    inputs, residuals, out = [], [], []
    for iteration, (x, y) in enumerate(pairs, start=1):
        if (iteration - 1) % settings.restart == 0:
            inputs.clear()
            residuals.clear()
        residual = y - x
        if not residuals:
            mixed = x + settings.parameter * residual
        else:
            previous_inputs = inputs[-settings.memory :]
            previous_residuals = residuals[-settings.memory :]
            differences = np.column_stack([residual - previous for previous in previous_residuals])
            gram = differences.T @ differences
            rhs = differences.T @ residual
            coefficients = np.linalg.solve(gram, rhs)
            average_input = x.copy()
            average_residual = residual.copy()
            for c, xi, ri in zip(coefficients, previous_inputs, previous_residuals):
                average_input += c * (xi - x)
                average_residual += c * (ri - residual)
            mixed = average_input + settings.parameter * average_residual
        inputs.append(x.copy())
        residuals.append(residual.copy())
        if len(inputs) > settings.memory:
            inputs.pop(0)
            residuals.pop(0)
        out.append(mixed)
    return out


def _problem(size=12, seed=3, soft=0.02):
    """A contraction ``g(x) = x* + A (x - x*)`` with one soft mode (Jacobian 1 - soft of the fixed-point map)."""

    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(size, size)))
    spectrum = np.linspace(-0.6, 0.6, size)
    spectrum[0] = 1.0 - soft
    a = q @ np.diag(spectrum) @ q.T
    fixed = rng.normal(size=size)
    return (lambda x: fixed + a @ (x - fixed)), fixed


def _iterate(mixer, g, x0, steps):
    x = x0.copy()
    norms = []
    for iteration in range(1, steps + 1):
        y = g(x)
        norms.append(float(np.linalg.norm(y - x)))
        x = np.asarray(mixer.mix(x, y, iteration=iteration))
    return x, norms


class OffValuesTests(unittest.TestCase):
    def test_anderson_off_is_the_former_loop_bit_for_bit(self) -> None:
        settings = MixingSettings(parameter=0.3, memory=4, restart=7)
        g, _ = _problem()
        rng = np.random.default_rng(5)
        with _clean():
            mixer = AndersonMixer(settings)
            x = rng.normal(size=12)
            pairs, results = [], []
            for iteration in range(1, 30):
                y = g(x) + 1.0e-3 * np.sin(iteration * x)
                pairs.append((x.copy(), y.copy()))
                x = mixer.mix(x, y, iteration=iteration)
                results.append(x)
        former = _former_anderson(settings, pairs)
        for got, expected in zip(results, former):
            self.assertTrue(np.array_equal(got, expected))

    def test_wrappers_are_absent_under_off(self) -> None:
        with _clean():
            mixer = make_mixer(MixingSettings())
            self.assertIs(scheme_mixer(mixer), mixer)
            self.assertIs(scheme_mixer(mixer, channels=2), mixer)
            self.assertIs(scheme_mixer(mixer, points=10), mixer)
            self.assertTrue(AndersonSchedule.current().default)

    def test_fortran_numerics_keeps_the_off_values(self) -> None:
        with _clean(PARSEC_FORTRAN_NUMERICS="on"):
            validate_mixer_switches()
            self.assertEqual(anderson_period_setting(), 1)
            self.assertEqual(anderson_depth_setting(), "off")

    def test_unknown_values_are_refused(self) -> None:
        for name, value in (
            ("PARSEC_ANDERSON_PERIOD", "1"),
            ("PARSEC_ANDERSON_PERIOD", "two"),
            ("PARSEC_ANDERSON_PERIOD", "2.5"),
            ("PARSEC_ANDERSON_DEPTH", "on"),
            ("PARSEC_MAGNETIZATION_MIXING", "-1"),
            ("PARSEC_MAGNETIZATION_MIXING", "nan"),
            ("PARSEC_MAGNETIZATION_ROTATION_MIXING", "0"),
            ("PARSEC_MIXING_STALL", "auto"),
            ("PARSEC_MIXING_STALL", "damped"),
        ):
            with self.subTest(name=name, value=value), _clean(**{name: value}):
                with self.assertRaises(ValueError):
                    validate_mixer_switches()


class AndersonScheduleTests(unittest.TestCase):
    def test_periodic_pulay_takes_linear_steps_between_extrapolations(self) -> None:
        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        g, fixed = _problem()
        with _clean(PARSEC_ANDERSON_PERIOD="3"):
            mixer = AndersonMixer(settings)
            x = np.zeros(12)
            for iteration in range(1, 13):
                y = g(x)
                mixed = mixer.mix(x, y, iteration=iteration)
                if iteration % 3:
                    self.assertTrue(np.array_equal(mixed, x + 0.3 * (y - x)))
                else:
                    self.assertFalse(np.allclose(mixed, x + 0.3 * (y - x)))
                # every pair enters the history
                self.assertEqual(len(mixer._residuals), min(iteration, 4))
                x = mixed
        with _clean(PARSEC_ANDERSON_PERIOD="2"):
            x, norms = _iterate(AndersonMixer(settings), g, np.zeros(12), 120)
        self.assertLess(norms[-1], 1.0e-10)
        np.testing.assert_allclose(x, fixed, atol=1.0e-9)

    def test_adaptive_depth_keeps_more_pairs_and_no_restart(self) -> None:
        settings = MixingSettings(parameter=0.3, memory=4, restart=5)
        g, fixed = _problem(size=30, soft=0.01)
        with _clean(PARSEC_ANDERSON_DEPTH="adaptive"):
            mixer = AndersonMixer(settings)
            x = np.zeros(30)
            lengths = []
            for iteration in range(1, 16):
                y = g(x)
                x = mixer.mix(x, y, iteration=iteration)
                lengths.append(len(mixer._residuals))
            self.assertEqual(max(lengths), ADAPTIVE_MAX_DEPTH)
            # Restart_Mixing 5 clears nothing
            self.assertEqual(lengths[5], 6)
            x, norms = _iterate(AndersonMixer(settings), g, np.zeros(30), 80)
        self.assertLess(norms[-1], 1.0e-9)
        np.testing.assert_allclose(x, fixed, atol=1.0e-8)

    def test_adaptive_depth_clears_at_the_first_iteration_only(self) -> None:
        adaptive = AndersonSchedule(adaptive=True)
        self.assertTrue(adaptive.clears(1, 20))
        self.assertFalse(any(adaptive.clears(i, 20) for i in range(2, 60)))
        default = AndersonSchedule()
        self.assertEqual([i for i in range(1, 60) if default.clears(i, 20)], [1, 21, 41])

    def test_adaptive_window_drops_pairs_of_far_larger_residuals(self) -> None:
        schedule = AndersonSchedule(adaptive=True)
        self.assertEqual(schedule.window([1.0, 1.0e-3, 1.0e-5], 1.0e-5, 4), 2)
        self.assertEqual(schedule.window([1.0, 1.0e-3, 1.0e-5], 1.0e-3, 4), 3)
        self.assertEqual(schedule.window([1.0], 1.0e-6, 4), 0)
        self.assertEqual(AndersonSchedule().window([1.0, 2.0, 3.0, 4.0, 5.0], 1.0, 4), 4)

    def test_conditioning_drops_the_oldest_dependent_columns(self) -> None:
        schedule = AndersonSchedule(adaptive=True)
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 1.0e-9, 0.0])
        c = np.array([0.0, 0.0, 1.0])
        d = np.column_stack([a, b, c])
        gram = d.T @ d
        self.assertEqual(schedule.conditioned(gram, np.zeros(3)), 1)
        self.assertEqual(AndersonSchedule().conditioned(gram, np.zeros(3)), 0)

    def test_wedge_mixer_follows_the_full_vector(self) -> None:
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetryAndersonMixer

        class Reducer:
            def __init__(self, size):
                self.weights = np.ones(size)
                self.reduction = type("R", (), {"multiplicities": np.ones(size), "wedge_size": size})()

            def wedge_values(self, values):
                return np.asarray(values, dtype=np.float64)

            def expand_values(self, values):
                return np.asarray(values, dtype=np.float64)

        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        g, _ = _problem(size=64)
        for values in ({"PARSEC_ANDERSON_PERIOD": "2"}, {"PARSEC_ANDERSON_DEPTH": "adaptive"}):
            with self.subTest(values=values), _clean(**values):
                full, wedge = AndersonMixer(settings), SymmetryAndersonMixer(Reducer(64), settings)
                x1 = x2 = np.linspace(-1.0, 1.0, 64)
                # (the steps before the Gram matrix nears the conditioning bound of the adaptive depth, 1e12 from
                # the eighth step of this problem on, where the two summation orders may drop a column or not; its
                # condition number of up to 4e10 before that lets the two orders part by about 1e-8, which a wrong
                # history would exceed by orders of magnitude)
                for iteration in range(1, 8):
                    x1 = full.mix(x1, g(x1), iteration=iteration)
                    x2 = wedge.mix(x2, g(x2), iteration=iteration)
                    np.testing.assert_allclose(x1, x2, rtol=0.0, atol=1.0e-7)


class MagnetizationTests(unittest.TestCase):
    def test_channels_scale_the_magnetization_part_only(self) -> None:
        recorded = []

        class Inner:
            def mix(self, x, y, iteration=None):
                recorded.append(np.asarray(y) - np.asarray(x))
                return y

            def reset(self):
                pass

        mixer = MagnetizationMixer(Inner(), 4.0)
        x = np.zeros(6)
        y = np.array([1.0, 2.0, 3.0, 0.0, 1.0, 1.0])
        mixer.mix(x, y, iteration=1)
        scaled = recorded[-1]
        up, down = y[:3], y[3:]
        np.testing.assert_allclose(0.5 * (scaled[:3] + scaled[3:]), 0.5 * (up + down))
        np.testing.assert_allclose(0.5 * (scaled[:3] - scaled[3:]), 2.0 * (up - down))

    def test_rotation_scales_the_part_across_the_input_field(self) -> None:
        recorded = []

        class Inner:
            def mix(self, x, y, iteration=None):
                recorded.append(np.asarray(y) - np.asarray(x))
                return y

        n = 2
        x = np.zeros(4 * n)
        x[n:].reshape(3, n)[2, :] = 1.0  # the input field along z at both points
        residual = np.zeros(4 * n)
        residual[:n] = 0.7
        residual[n:].reshape(3, n)[0, :] = 1.0  # across
        residual[n:].reshape(3, n)[2, :] = 2.0  # along
        MagnetizationMixer(Inner(), None, 10.0, n).mix(x, x + residual, iteration=1)
        out = recorded[-1]
        np.testing.assert_allclose(out[:n], 0.7)
        field = out[n:].reshape(3, n)
        np.testing.assert_allclose(field[0], 10.0)
        np.testing.assert_allclose(field[2], 2.0)

    def test_same_fixed_point_of_two_channels(self) -> None:
        g, fixed = _problem(size=20, soft=0.05)
        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        with _clean(PARSEC_MAGNETIZATION_MIXING="4"):
            mixer = magnetization_mixer(AndersonMixer(settings), channels=2)
            self.assertIsInstance(mixer, MagnetizationMixer)
            x, norms = _iterate(mixer, g, np.zeros(20), 150)
        self.assertLess(norms[-1], 1.0e-10)
        np.testing.assert_allclose(x, fixed, atol=1.0e-9)
        with _clean(PARSEC_MAGNETIZATION_MIXING="4"):
            # one channel: nothing to scale
            plain = AndersonMixer(settings)
            self.assertIs(magnetization_mixer(plain), plain)


class Recorder:
    """A mixer that records what it is given and returns its output (linear mixing with parameter 1)."""

    def __init__(self):
        self.calls = []

    def mix(self, x, y, iteration=None):
        self.calls.append((iteration, np.asarray(y) - np.asarray(x)))
        return np.asarray(y)

    def reset(self):
        self.calls.clear()


class StallTests(unittest.TestCase):
    def test_a_loop_without_stall_takes_the_mixer_steps_bit_for_bit(self) -> None:
        g, _ = _problem(size=20)
        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        with _clean():
            x1, reference = _iterate(AndersonMixer(settings), g, np.zeros(20), 30)
        with _clean(PARSEC_MIXING_STALL="magnetization"):
            wrapped = magnetization_mixer(AndersonMixer(settings), channels=2)
            self.assertIsInstance(wrapped, MagnetizationMixer)
            self.assertEqual(wrapped.ratio, STALL_RATIO)
            x2, norms = _iterate(wrapped, g, np.zeros(20), 30)
        self.assertEqual(norms, reference)
        self.assertTrue(np.array_equal(x1, x2))
        self.assertIsNone(wrapped.switched_at)

    def test_the_scaling_starts_after_the_window_with_a_new_history(self) -> None:
        inner = Recorder()
        mixer = MagnetizationMixer(inner, 4.0, after_stall=True)
        x = np.zeros(4)
        residual = np.array([1.0, 1.0, 0.0, 0.0])  # charge 0.5, magnetization 0.5 at both points
        # the first call sets the anchor; STALL_WINDOW calls after it without halving
        for iteration in range(1, STALL_WINDOW + 2):
            mixer.mix(x, x + residual, iteration=iteration)
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        unscaled = inner.calls[:-1]
        self.assertTrue(all(np.array_equal(r, residual) for _, r in unscaled))
        self.assertEqual([i for i, _ in unscaled], list(range(1, STALL_WINDOW + 1)))
        last_iteration, last_residual = inner.calls[-1]
        self.assertEqual(last_iteration, 1)
        np.testing.assert_allclose(last_residual, [2.5, 2.5, -1.5, -1.5])
        mixer.mix(x, x + residual, iteration=STALL_WINDOW + 2)
        self.assertEqual(inner.calls[-1][0], 2)
        # a carried mixer in a new loop (its iterations from 1 again) starts the watch anew
        mixer.mix(x, x + residual, iteration=1)
        self.assertIsNone(mixer.switched_at)
        self.assertEqual(inner.calls[-1][0], 1)
        self.assertTrue(np.array_equal(inner.calls[-1][1], residual))

    def test_the_switch_starts_a_new_history_under_the_adaptive_depth(self) -> None:
        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        with _clean(PARSEC_ANDERSON_DEPTH="adaptive"):
            inner = AndersonMixer(settings)
            mixer = MagnetizationMixer(inner, 4.0, after_stall=True)
            x = np.linspace(-1.0, 1.0, 8)
            residual = np.full(8, 0.5)
            for iteration in range(1, STALL_WINDOW + 1):
                mixer.mix(x, x + residual, iteration=iteration)
            self.assertEqual(len(inner._residuals), STALL_WINDOW)
            mixer.mix(x, x + residual, iteration=STALL_WINDOW + 1)
            self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
            # only the scaled pair of the switch: the pairs of before are gone
            self.assertEqual(len(inner._residuals), 1)

    def test_a_reset_after_the_switch_keeps_the_scaling(self) -> None:
        inner = Recorder()
        mixer = MagnetizationMixer(inner, 4.0, after_stall=True)
        x = np.zeros(4)
        residual = np.array([1.0, 1.0, 0.0, 0.0])
        for iteration in range(1, STALL_WINDOW + 3):
            mixer.mix(x, x + residual, iteration=iteration)
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        self.assertEqual(inner.calls[-1][0], 2)
        mixer.reset()  # (a reset of the loop, e.g. the late spin-flip route)
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        mixer.mix(x, x + residual, iteration=STALL_WINDOW + 3)
        number, scaled = inner.calls[-1]
        self.assertEqual(number, 1)
        np.testing.assert_allclose(scaled, [2.5, 2.5, -1.5, -1.5])
        # before the switch a reset starts the watch anew
        fresh = MagnetizationMixer(Recorder(), 4.0, after_stall=True)
        for iteration in range(1, STALL_WINDOW):
            fresh.mix(x, x + residual, iteration=iteration)
        fresh.reset()
        fresh.mix(x, x + residual, iteration=STALL_WINDOW)
        fresh.mix(x, x + residual, iteration=STALL_WINDOW + 1)
        self.assertIsNone(fresh.switched_at)

    def test_the_switch_leaves_one_note(self) -> None:
        from parsec_python.Mixer.schemes import mixer_note

        mixer = MagnetizationMixer(Recorder(), 4.0, after_stall=True)
        x = np.zeros(4)
        residual = np.array([1.0, 1.0, 0.0, 0.0])
        notes = []
        for iteration in range(1, STALL_WINDOW + 4):
            mixer.mix(x, x + residual, iteration=iteration)
            notes.append(mixer_note(mixer))
        self.assertEqual([i + 1 for i, note in enumerate(notes) if note], [STALL_WINDOW + 1])
        self.assertIn("PARSEC_MIXING_STALL=magnetization", notes[STALL_WINDOW][0])
        self.assertIn("iteration 11", notes[STALL_WINDOW][0])
        self.assertEqual(mixer_note(AndersonMixer(MixingSettings())), ())

    def test_a_set_ratio_and_the_rotation_apply_after_the_stall(self) -> None:
        with _clean(PARSEC_MIXING_STALL="magnetization", PARSEC_MAGNETIZATION_MIXING="2"):
            wrapped = magnetization_mixer(AndersonMixer(MixingSettings()), channels=2)
            self.assertEqual((wrapped.ratio, wrapped.after_stall), (2.0, True))
            plain = AndersonMixer(MixingSettings())
            self.assertIs(magnetization_mixer(plain), plain)
        with _clean(PARSEC_MIXING_STALL="magnetization", PARSEC_MAGNETIZATION_ROTATION_MIXING="10"):
            wrapped = magnetization_mixer(AndersonMixer(MixingSettings()), points=5)
            self.assertEqual((wrapped.ratio, wrapped.rotation, wrapped.points), (None, 10.0, 5))

    def test_converges_to_the_fixed_point_after_a_stall(self) -> None:
        g, fixed = _problem(size=20, soft=0.002)
        settings = MixingSettings(parameter=0.3, memory=4, restart=20)
        with _clean(PARSEC_MIXING_STALL="magnetization"):
            mixer = magnetization_mixer(AndersonMixer(settings), channels=2)
            x, norms = _iterate(mixer, g, np.zeros(20), 400)
        self.assertLess(norms[-1], 1.0e-9)
        np.testing.assert_allclose(x, fixed, atol=1.0e-8)


if __name__ == "__main__":
    unittest.main()
