"""``PARSEC_MIXING_STALL=broyden``: the generalized Broyden mixer from the iteration where an Anderson loop stalls
(``Mixer/stall_broyden.py``).

Off values and loops without a stall: the Anderson mixer bit for bit.  After a stall: the steps of a fresh
``Mixing_Method: broyden`` mixer of the same settings, numbered from 1; the same fixed point; refusals of the
combinations it does not take.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.Mixer import AndersonMixer, GeneralizedBroydenMixer
from parsec_python.Mixer.magnetization import STALL_WINDOW, mixing_stall_setting
from parsec_python.Mixer.schemes import mixer_note, scheme_mixer, validate_mixer_switches
from parsec_python.Mixer.stall_broyden import StallBroydenMixer
from parsec_python.models import MixingSettings

SWITCHES = (
    "PARSEC_ANDERSON_PERIOD",
    "PARSEC_ANDERSON_DEPTH",
    "PARSEC_MAGNETIZATION_MIXING",
    "PARSEC_MAGNETIZATION_ROTATION_MIXING",
    "PARSEC_MIXING_STALL",
    "PARSEC_FORTRAN_NUMERICS",
)
SETTINGS = MixingSettings(parameter=0.3, memory=4, restart=20)


def _clean(**values):
    environment = {key: value for key, value in os.environ.items() if key not in SWITCHES}
    environment.update(values)
    return mock.patch.dict(os.environ, environment, clear=True)


def _contracting(size=20, seed=3):
    """A linear fixed-point map ``g(x) = A x + b`` with a contraction that every mixer resolves fast."""

    generator = np.random.default_rng(seed)
    q, _ = np.linalg.qr(generator.standard_normal((size, size)))
    a = q @ np.diag(np.linspace(-0.6, 0.6, size)) @ q.T
    b = generator.standard_normal(size)
    return lambda x: a @ x + b


def _slow(size=20, seed=5):
    """A linear map with one direction of Jacobian 1 - 1e-3 (a soft mode) beside fast ones."""

    generator = np.random.default_rng(seed)
    q, _ = np.linalg.qr(generator.standard_normal((size, size)))
    values = np.linspace(-0.5, 0.5, size)
    values[0] = 1.0 - 1.0e-3
    a = q @ np.diag(values) @ q.T
    b = generator.standard_normal(size)
    return lambda x: a @ x + b, np.linalg.solve(np.eye(size) - a, b)


def _no_progress(mixer, size, count, reference=None):
    """``count`` steps of ``mixer`` from one input with residuals of norm 1 that turn from step to step (no halving);
    each output equals that of ``reference`` fed the same, where given.  Returns the input."""

    x = np.zeros(size)
    for iteration in range(1, count + 1):
        output = x + np.eye(size)[iteration % size]
        mixed = mixer.mix(x, output, iteration=iteration)
        if reference is not None:
            expected = reference.mix(x, output, iteration=iteration)
            assert np.array_equal(mixed, expected)
    return x


def _iterate(mixer, g, x, steps, first=1):
    xs = []
    for iteration in range(first, first + steps):
        x = mixer.mix(x, g(x), iteration=iteration)
        xs.append(x.copy())
    return x, xs


class StallBroydenTests(unittest.TestCase):
    def test_value_and_refusals(self) -> None:
        with _clean():
            self.assertEqual(mixing_stall_setting(), "off")
        with _clean(PARSEC_MIXING_STALL="broyden"):
            self.assertEqual(mixing_stall_setting(), "broyden")
            validate_mixer_switches()
        for extra in ({"PARSEC_MAGNETIZATION_MIXING": "4"}, {"PARSEC_MAGNETIZATION_ROTATION_MIXING": "10"}):
            with _clean(PARSEC_MIXING_STALL="broyden", **extra):
                with self.assertRaisesRegex(ValueError, "does not combine"):
                    validate_mixer_switches()
        with _clean(PARSEC_MIXING_STALL="anderson"):
            with self.assertRaisesRegex(ValueError, "off, magnetization or broyden"):
                validate_mixer_switches()

    def test_wraps_the_spin_and_noncollinear_vectors_only(self) -> None:
        with _clean(PARSEC_MIXING_STALL="broyden"):
            plain = AndersonMixer(SETTINGS)
            self.assertIs(scheme_mixer(plain, channels=1), plain)
            self.assertIsInstance(scheme_mixer(AndersonMixer(SETTINGS), channels=2), StallBroydenMixer)
            self.assertIsInstance(scheme_mixer(AndersonMixer(SETTINGS), points=5), StallBroydenMixer)
        with _clean():
            plain = AndersonMixer(SETTINGS)
            self.assertIs(scheme_mixer(plain, channels=2), plain)

    def test_a_loop_without_stall_takes_the_anderson_steps_bit_for_bit(self) -> None:
        g = _contracting()
        _, reference = _iterate(AndersonMixer(SETTINGS), g, np.zeros(20), 25)
        with _clean(PARSEC_MIXING_STALL="broyden"):
            wrapped = scheme_mixer(AndersonMixer(SETTINGS), channels=2)
            _, steps = _iterate(wrapped, g, np.zeros(20), 25)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(reference, steps)))
        self.assertIsNone(wrapped.switched_at)
        self.assertEqual(mixer_note(wrapped), ())

    def test_after_the_stall_the_steps_are_those_of_a_fresh_broyden_mixer(self) -> None:
        mixer = StallBroydenMixer(AndersonMixer(SETTINGS))
        # the first call sets the anchor; STALL_WINDOW - 1 calls after it without halving: still Anderson
        x = _no_progress(mixer, 6, STALL_WINDOW, reference=AndersonMixer(SETTINGS))
        self.assertIsNone(mixer.switched_at)
        fresh = GeneralizedBroydenMixer(MixingSettings(parameter=0.3, memory=4, restart=20, method="broyden"))
        y = x.copy()
        # the step of the switch is Broyden's first
        residual = np.eye(6)[(STALL_WINDOW + 1) % 6]
        x = mixer.mix(x, x + residual, iteration=STALL_WINDOW + 1)
        y = fresh.mix(y, y + residual, iteration=1)
        self.assertTrue(np.array_equal(x, y))
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        g = _contracting(size=6)
        for step in range(8):
            x = mixer.mix(x, g(x), iteration=STALL_WINDOW + 2 + step)
            y = fresh.mix(y, g(y), iteration=step + 2)
            self.assertTrue(np.array_equal(x, y))
        notes = mixer_note(mixer)
        self.assertEqual(len(notes), 1)
        self.assertIn(f"from iteration {STALL_WINDOW + 1} on the generalized Broyden mixer", notes[0])
        self.assertIn("PARSEC_MIXING_STALL=broyden", notes[0])
        self.assertEqual(mixer_note(mixer), ())

    def test_resets_and_new_loops(self) -> None:
        mixer = StallBroydenMixer(AndersonMixer(SETTINGS))
        x = _no_progress(mixer, 4, STALL_WINDOW + 1)
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        # a reset by the loop after the switch keeps Broyden and numbers it anew
        mixer.reset()
        self.assertEqual(mixer.switched_at, STALL_WINDOW + 1)
        g = _contracting(size=4)
        fresh = GeneralizedBroydenMixer(MixingSettings(parameter=0.3, memory=4, restart=20, method="broyden"))
        y = x.copy()
        for step in range(4):
            x = mixer.mix(x, g(x), iteration=STALL_WINDOW + 2 + step)
            y = fresh.mix(y, g(y), iteration=step + 1)
            self.assertTrue(np.array_equal(x, y))
        # a new loop with the carried mixer (iterations from 1 again) starts the watch anew: Anderson steps
        anderson = AndersonMixer(SETTINGS)
        z = np.zeros(4)
        for iteration in range(1, 4):
            expected = anderson.mix(z, g(z), iteration=iteration)
            z = mixer.mix(z, g(z), iteration=iteration)
            self.assertTrue(np.array_equal(z, expected))
        self.assertIsNone(mixer.switched_at)

    def test_other_mixers_stay_as_they_are(self) -> None:
        for settings in (
            MixingSettings(parameter=0.3, memory=4, restart=20, method="broyden"),
            MixingSettings(parameter=0.3, memory=4, restart=20, preconditioner="kerker"),
        ):
            inner = AndersonMixer(settings) if settings.method == "anderson" else GeneralizedBroydenMixer(settings)
            reference = AndersonMixer(settings) if settings.method == "anderson" else GeneralizedBroydenMixer(settings)
            mixer = StallBroydenMixer(inner)
            _no_progress(mixer, 4, STALL_WINDOW + 6, reference=reference)
            self.assertIsNone(mixer.switched_at)

    def test_the_wedge_mixer_takes_the_steps_of_the_full_grid(self) -> None:
        # the joined channels' orbit values of a spin loop in the sectors (SymmetryAndersonMixer of the channel pair,
        # Broyden with the orbit weights after the stall) against the full-grid mixers on the expanded vectors
        from types import SimpleNamespace

        from parsec_python.acceleration.SCF.spin_sectors import _ChannelPair
        from parsec_python.acceleration.SCF.symmetry_fields import SymmetryAndersonMixer, SymmetryWeightedMixer

        generator = np.random.default_rng(7)
        orbits = 12
        multiplicities = generator.integers(1, 9, size=orbits)
        reducer = SimpleNamespace(
            reduction=SimpleNamespace(wedge_size=orbits, multiplicities=multiplicities),
            weights=multiplicities.astype(np.float64),
        )
        pair = _ChannelPair(reducer)
        counts = np.concatenate((multiplicities, multiplicities))
        expand = lambda values: np.repeat(values, counts)  # noqa: E731
        size = 2 * orbits
        wedge = StallBroydenMixer(SymmetryAndersonMixer(pair, SETTINGS))
        full = StallBroydenMixer(AndersonMixer(SETTINGS))
        # residuals of one weighted norm that turn from step to step: the stall after STALL_WINDOW steps in both
        w = np.zeros(size)
        for iteration in range(1, STALL_WINDOW + 2):
            step = np.eye(size)[iteration % size] / np.sqrt(counts[iteration % size])
            mixed_wedge = wedge.mix(w, w + step, iteration=iteration)
            mixed_full = full.mix(expand(w), expand(w + step), iteration=iteration)
            self.assertTrue(np.allclose(expand(mixed_wedge), mixed_full, rtol=0.0, atol=1.0e-12))
        self.assertEqual(wedge.switched_at, STALL_WINDOW + 1)
        self.assertEqual(full.switched_at, STALL_WINDOW + 1)
        self.assertIsInstance(wedge.broyden, SymmetryWeightedMixer)
        # then a linear map of the orbit values (symmetric in the weighted product), on both
        q, _ = np.linalg.qr(generator.standard_normal((size, size)))
        root = np.sqrt(counts.astype(np.float64))
        a = (q @ np.diag(np.linspace(-0.6, 0.6, size)) @ q.T) * root[None, :] / root[:, None]
        b = generator.standard_normal(size)
        x_wedge, x_full = mixed_wedge, mixed_full
        for iteration in range(STALL_WINDOW + 2, STALL_WINDOW + 22):
            x_wedge = wedge.mix(x_wedge, a @ x_wedge + b, iteration=iteration)
            reduced = x_full[np.cumsum(counts) - counts]
            x_full = full.mix(x_full, expand(a @ reduced + b), iteration=iteration)
            self.assertTrue(np.allclose(expand(x_wedge), x_full, rtol=0.0, atol=1.0e-9))

    def test_a_slow_loop_reaches_the_same_fixed_point(self) -> None:
        g, solution = _slow()
        with _clean(PARSEC_MIXING_STALL="broyden"):
            mixer = scheme_mixer(AndersonMixer(MixingSettings(parameter=0.3, memory=4, restart=5)), channels=2)
        x = np.zeros(20)
        for iteration in range(1, 400):
            x = mixer.mix(x, g(x), iteration=iteration)
            if np.linalg.norm(g(x) - x) < 1.0e-10:
                break
        self.assertLess(np.linalg.norm(g(x) - x), 1.0e-8)
        self.assertTrue(np.allclose(x, solution, atol=1.0e-6))


if __name__ == "__main__":
    unittest.main()
