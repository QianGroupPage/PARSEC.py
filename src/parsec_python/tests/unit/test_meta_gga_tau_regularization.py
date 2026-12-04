"""The smooth floor of tau of the functionals of z = tau_W/tau, and the floor of the mixed vtau of a meta-GGA loop.

Independent references:

* a test functional of ``z`` with a closed form (``e = n^(4/3) (1 + c z^2)``) is found singular in ``z`` and the
  native SCAN is not;
* the potentials of the regularized functional are the derivatives of its energy (central differences, unpolarized
  and with two spin channels), and where ``tau >= 40 tau_r`` it returns the bits of the bare functional;
* where every orbital is flat (``tau`` and ``sigma`` of round-off) its ``vsigma`` is bounded, the bare one's is not;
* the mixed ``vtau`` of :class:`parsec_python.SCF.meta_gga.MetaGGALoop` is held at ``min(-1/2, min vtau_out)``
  and kept bit for bit where it lies above, and as it is under ``PARSEC_META_GGA_VTAU_FLOOR=off``.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.SCF.meta_gga import VTAU_FLOOR, MetaGGALoop, meta_gga_vtau_floor
from parsec_python.V_xc.scan import NativeScan
from parsec_python.V_xc.tau_regularization import (
    CUTOFF,
    TauRegularizedMetaGGA,
    singular_in_z,
    tau_regularization,
    with_tau_regularization,
)

UNIFORM = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
UNIFORM_CHANNEL = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)


class _ZFunctional:
    """``e = -n^(4/3) (1 + 0.3 z^2)``, ``z = sigma/(8 n tau)`` (per channel with spin), with its exact derivatives."""

    family = "mgga"
    needs_tau = True
    needs_laplacian = False
    supports_device = False

    def unpolarized(self, rho, sigma, tau, lapl=None):
        z = sigma / (8.0 * rho * tau)
        base = rho ** (4.0 / 3.0)
        energy = -base * (1.0 + 0.3 * z * z)
        dz = -base * 0.6 * z
        vrho = -(4.0 / 3.0) * rho ** (1.0 / 3.0) * (1.0 + 0.3 * z * z) + dz * (-z / rho)
        vsigma = dz / (8.0 * rho * tau)
        vtau = dz * (-z / tau)
        return energy, vrho, vsigma, vtau, None

    def polarized(self, up, down, s_uu, s_ud, s_dd, t_up, t_down, lapl_up=None, lapl_down=None):
        e_u, v_u, vs_u, vt_u, _ = self.unpolarized(up, s_uu, t_up)
        e_d, v_d, vs_d, vt_d, _ = self.unpolarized(down, s_dd, t_down)
        zero = np.zeros_like(up)
        return e_u + e_d, v_u, v_d, vs_u, zero, vs_d, vt_u, vt_d, None, None


def _central(function, values, index, relative=1.0e-6):
    step = relative * np.abs(values[index])
    up = [np.array(value, copy=True) for value in values]
    down = [np.array(value, copy=True) for value in values]
    up[index] = up[index] + step
    down[index] = down[index] - step
    return (function(*up) - function(*down)) / (2.0 * step)


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        for value, expected in (("auto", 3.0e-3), ("off", None), ("1e-2", 1.0e-2), (" OFF ", None)):
            with mock.patch.dict(os.environ, {"PARSEC_META_GGA_TAU_REGULARIZATION": value}):
                self.assertEqual(tau_regularization(), expected)
        for value in ("on", "-1", "0", "nan", "x"):
            with mock.patch.dict(os.environ, {"PARSEC_META_GGA_TAU_REGULARIZATION": value}):
                with self.assertRaises(ValueError):
                    tau_regularization()
        with mock.patch.dict(os.environ, {"PARSEC_META_GGA_VTAU_FLOOR": "auto"}):
            self.assertEqual(meta_gga_vtau_floor(), "auto")
        with mock.patch.dict(os.environ, {"PARSEC_META_GGA_VTAU_FLOOR": "on"}):
            with self.assertRaises(ValueError):
                meta_gga_vtau_floor()

    def test_only_functionals_of_z_are_wrapped(self) -> None:
        self.assertTrue(singular_in_z(_ZFunctional()))
        self.assertFalse(singular_in_z(NativeScan()))
        with mock.patch.dict(os.environ, {"PARSEC_META_GGA_TAU_REGULARIZATION": "auto"}):
            self.assertIsInstance(with_tau_regularization(_ZFunctional()), TauRegularizedMetaGGA)
            scan = NativeScan()
            self.assertIs(with_tau_regularization(scan), scan)
        with mock.patch.dict(os.environ, {"PARSEC_META_GGA_TAU_REGULARIZATION": "off"}):
            bare = _ZFunctional()
            self.assertIs(with_tau_regularization(bare), bare)


class RegularizedFunctionalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bare = _ZFunctional()
        self.wrapped = TauRegularizedMetaGGA(self.bare, 3.0e-3)

    def test_potentials_are_the_derivatives_of_the_energy(self) -> None:
        rho = np.array([0.1, 0.05, 0.13, 0.02])
        uniform = UNIFORM * rho ** (5.0 / 3.0)
        # tau from 0.3 tau_r to 30 tau_r (the floor acts), z from 0.2 to 0.9
        tau = 3.0e-3 * uniform * np.array([0.3, 2.0, 8.0, 30.0])
        sigma = 8.0 * rho * tau * np.array([0.2, 0.5, 0.7, 0.9])
        energy, vrho, vsigma, vtau, _ = self.wrapped.unpolarized(rho, sigma, tau)
        function = lambda n, s, t: self.wrapped.unpolarized(n, s, t)[0]  # noqa: E731
        for index, value in enumerate((vrho, vsigma, vtau)):
            np.testing.assert_allclose(value, _central(function, [rho, sigma, tau], index), rtol=1e-6, atol=1e-10)

    def test_spin_potentials_are_the_derivatives_of_the_energy(self) -> None:
        up = np.array([0.06, 0.02, 0.07])
        down = np.array([0.04, 0.03, 0.01])
        t_up = 3.0e-3 * UNIFORM_CHANNEL * up ** (5.0 / 3.0) * np.array([0.5, 4.0, 20.0])
        t_down = 3.0e-3 * UNIFORM_CHANNEL * down ** (5.0 / 3.0) * np.array([1.5, 0.2, 10.0])
        s_uu = 8.0 * up * t_up * 0.4
        s_dd = 8.0 * down * t_down * 0.6
        s_ud = 0.5 * np.sqrt(s_uu * s_dd)
        values = [up, down, s_uu, s_ud, s_dd, t_up, t_down]
        result = self.wrapped.polarized(*values)
        function = lambda *v: self.wrapped.polarized(*v)[0]  # noqa: E731
        for index, slot in ((0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)):
            np.testing.assert_allclose(result[slot], _central(function, values, index), rtol=1e-6, atol=1e-10)

    def test_bits_where_tau_is_far_above_the_floor(self) -> None:
        rho = np.array([0.1, 0.001, 0.5])
        tau = CUTOFF * 3.0e-3 * UNIFORM * rho ** (5.0 / 3.0) * np.array([1.0, 3.0, 100.0])
        sigma = 8.0 * rho * tau * 0.5
        for wrapped, bare in zip(self.wrapped.unpolarized(rho, sigma, tau), self.bare.unpolarized(rho, sigma, tau)):
            if bare is not None:
                np.testing.assert_array_equal(wrapped, bare)

    def test_flat_orbitals_keep_vsigma_bounded(self) -> None:
        rho = np.array([0.13])
        tau = np.array([1.0e-14])
        sigma = np.array([1.0e-14])
        bare = self.bare.unpolarized(rho, sigma, tau)
        wrapped = self.wrapped.unpolarized(rho, sigma, tau)
        self.assertGreater(abs(float(bare[2][0])), 1.0e8)
        self.assertLess(abs(float(wrapped[2][0])), 1.0e3)
        self.assertLess(abs(float(wrapped[3][0])), 1.0e-6)


class WrapperObjectTests(unittest.TestCase):
    def test_copy_and_pickle(self) -> None:
        import copy
        import pickle

        wrapped = TauRegularizedMetaGGA(NativeScan(), 3.0e-3)
        for other in (copy.copy(wrapped), copy.deepcopy(wrapped), pickle.loads(pickle.dumps(wrapped))):
            self.assertEqual(other.epsilon, 3.0e-3)
            self.assertIsInstance(other.evaluator, NativeScan)
            self.assertTrue(other.needs_tau)
        with self.assertRaises(AttributeError):
            object.__new__(TauRegularizedMetaGGA).evaluator

    def test_switches_are_checked_at_preparation(self) -> None:
        from parsec_python.SCF.meta_gga import check_meta_gga_switches

        for name in ("PARSEC_META_GGA_VTAU_FLOOR", "PARSEC_META_GGA_TAU_REGULARIZATION"):
            with mock.patch.dict(os.environ, {name: "bogus"}):
                with self.assertRaises(ValueError):
                    check_meta_gga_switches()
        with mock.patch.dict(os.environ, {"PARSEC_META_GGA_VTAU_FLOOR": "off",
                                          "PARSEC_META_GGA_TAU_REGULARIZATION": "1e-2"}):
            check_meta_gga_switches()


class FlatVsigmaGuardTests(unittest.TestCase):
    def test_nan_of_flat_points_is_zero_and_the_rest_untouched(self) -> None:
        from parsec_python.V_xc.meta_gga import guard_flat_vsigma

        up = np.array([8.2e-4, 0.05, 0.05])
        down = np.array([8.2e-4, 0.04, 0.05])
        s_uu = np.array([9.0e-36, 1.0e-3, 1.0e-3])
        s_dd = np.array([9.0e-36, 2.0e-3, 1.0e-3])
        values = [np.array([np.nan, 0.1, np.nan]), np.array([np.nan, 0.2, 0.3]), np.array([np.nan, 0.3, 0.4])]
        guarded = guard_flat_vsigma(np, up, down, s_uu, s_dd, *values)
        for array in guarded:
            self.assertEqual(array[0], 0.0)  # flat: zero
        np.testing.assert_array_equal([array[1] for array in guarded], [0.1, 0.2, 0.3])
        self.assertTrue(np.isnan(guarded[0][2]))  # not flat: left for the loop to report
        finite = [np.array([0.1, 0.2, 0.3]) for _ in range(3)]
        for given, returned in zip(finite, guard_flat_vsigma(np, up, down, s_uu, s_dd, *finite)):
            self.assertIs(returned, given)


class _Loop(MetaGGALoop):
    """The floor of a loop without a system (only the mixed fields of one channel)."""

    def __init__(self, pending, floor: bool) -> None:
        self.adapter = None
        self.pending = [pending]
        self.vtau_floor = floor
        self.floored_points = 0


class VtauFloorTests(unittest.TestCase):
    def test_floor_holds_the_mixed_vtau(self) -> None:
        mixed = np.array([0.3, -4.0, 0.1, -0.2, 2.0])
        output = np.array([0.2, 4.0, 0.0, -0.01, 1.0])
        loop = _Loop(mixed.copy(), True)
        loop._floor_pending([output])
        np.testing.assert_array_equal(loop.pending[0], np.array([0.3, VTAU_FLOOR, 0.1, -0.2, 2.0]))
        self.assertEqual(loop.floored_points, 1)
        # an output below the floor lowers it: a self-consistent vtau is never cut
        loop = _Loop(mixed.copy(), True)
        loop._floor_pending([np.array([0.2, 4.0, -3.0, -0.01, 1.0])])
        np.testing.assert_array_equal(loop.pending[0], np.array([0.3, -3.0, 0.1, -0.2, 2.0]))

    def test_unchanged_above_the_floor_and_off(self) -> None:
        mixed = np.array([0.3, -0.4, 0.1])
        loop = _Loop(mixed, True)
        loop._floor_pending([np.array([0.1, 0.2, 0.3])])
        self.assertIs(loop.pending[0], mixed)
        loop = _Loop(np.array([-5.0, 1.0]), False)
        loop._floor_pending([np.array([0.1, 0.2])])
        np.testing.assert_array_equal(loop.pending[0], np.array([-5.0, 1.0]))
        self.assertEqual(loop.floored_points, 0)

    def test_log_note(self) -> None:
        from types import SimpleNamespace

        from parsec_python.SCF.meta_gga import vtau_floor_note

        self.assertEqual(vtau_floor_note(SimpleNamespace(meta_gga=SimpleNamespace(vtau_floored=0))), [])
        self.assertEqual(vtau_floor_note(SimpleNamespace()), [])
        note = vtau_floor_note(SimpleNamespace(meta_gga=SimpleNamespace(vtau_floored=8)))
        self.assertEqual(len(note), 1)
        self.assertIn("8 grid values", note[0])


if __name__ == "__main__":
    unittest.main()
