"""The edge ``tau = tau_W`` of a meta-GGA floored there, in the orbital form (``PARSEC_META_GGA_WEIZSAECKER_EDGE``).

Independent references: the floored functional at the edge against the same functional without the floor (the
native SCAN is smooth across ``tau = tau_W``, so the unfloored one is the side ``z < 1`` continued); the codes and
values of the floor on chosen ratios ``z = tau_W/tau``; the bits of ``off`` against the floor without the edge.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from parsec_python.Grid import build_cluster_grid
from parsec_python.V_xc import meta_gga as module
from parsec_python.V_xc.meta_gga import (
    WEIZSAECKER_EDGE,
    WEIZSAECKER_EDGE_BAND,
    grid_gradient,
    kinetic_energy_density,
    meta_gga_weizsaecker_edge,
    meta_gga_xc,
    meta_gga_xc_spin,
    orbital_density_gradient,
    weizsaecker_chain,
    weizsaecker_floor,
)
from parsec_python.V_xc.scan import NativeScan
from parsec_python.models import GridSettings


def _floored():
    functional = NativeScan()
    functional.tau_floor = "weizsaecker"
    return functional


def _one_orbital_fields(core=False):
    """``(grid, n, tau, g)`` of one doubly occupied orbital in the orbital form: ``z = 1`` up to round-off."""

    grid = build_cluster_grid(GridSettings(spacing=0.5, radius=3.5, expansion_order=8, shift=(0.5, 0.5, 0.5)))
    x = grid.coordinates - np.array([0.1, -0.05, 0.2])
    r2 = np.einsum("ij,ij->i", x, x)
    orbital = (np.exp(-0.6 * r2) + 0.3 * x[:, 2] * np.exp(-0.4 * r2))[:, None]
    orbital = orbital / np.linalg.norm(orbital)
    gradient = grid_gradient(grid)
    h3 = grid.volume_element
    occupations = np.array([1.0])
    density = (2.0 / h3) * orbital[:, 0] ** 2
    tau = kinetic_energy_density(orbital, occupations, gradient, h3, degeneracy=2.0)
    g = orbital_density_gradient(orbital, occupations, gradient, h3, degeneracy=2.0)
    return grid, density, tau, g


class WeizsaeckerEdgeTests(unittest.TestCase):
    def test_switch_values(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=False) as environ:
            environ.pop("PARSEC_META_GGA_WEIZSAECKER_EDGE", None)
            environ.pop("PARSEC_FORTRAN_NUMERICS", None)
            self.assertEqual(meta_gga_weizsaecker_edge(), "auto")
            environ["PARSEC_FORTRAN_NUMERICS"] = "on"
            self.assertEqual(meta_gga_weizsaecker_edge(), "off")
            environ["PARSEC_META_GGA_WEIZSAECKER_EDGE"] = "auto"
            self.assertEqual(meta_gga_weizsaecker_edge(), "auto")
            environ["PARSEC_META_GGA_WEIZSAECKER_EDGE"] = "bogus"
            with self.assertRaises(ValueError):
                meta_gga_weizsaecker_edge()
            from parsec_python.SCF.meta_gga import check_meta_gga_switches

            with self.assertRaises(ValueError):
                check_meta_gga_switches()

    def test_codes_and_values_of_the_floor(self) -> None:
        # z = tau_W/tau: 0.5 (free), 1 - 1e-15 and 1 + 1e-14 (round-off of the edge), 1 + 1e-9 (inside the band),
        # 1.01 (a genuine excess: the floor tau_W with its chain rule)
        z = np.array([0.5, 1.0 - 1.0e-15, 1.0 + 1.0e-14, 1.0 + 1.0e-9, 1.01])
        density = np.full(z.size, 0.1)
        sigma = np.full(z.size, 0.02)
        weizsaecker = sigma / (8.0 * density)
        tau = weizsaecker / z
        given, code = weizsaecker_floor(np, density, sigma, tau, edge=True)
        np.testing.assert_array_equal(code, [0, 3, 3, 3, 1])
        np.testing.assert_array_equal(given[0], tau[0])
        np.testing.assert_allclose(given[1:4], weizsaecker[1:4] * (1.0 + WEIZSAECKER_EDGE), rtol=1e-15)
        self.assertEqual(given[4], weizsaecker[4])
        old, old_code = weizsaecker_floor(np, density, sigma, tau)
        np.testing.assert_array_equal(old_code, [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(old, np.maximum(tau, np.where(old_code > 0, weizsaecker, 0.0)))
        # the band's limit
        self.assertLess(1.0e-9, WEIZSAECKER_EDGE_BAND)
        # with the absolute floor: the minimum still wins where tau and the raised floor are below it
        minimum = 3.0 * float(weizsaecker[0])
        _, both = weizsaecker_floor(np, density, sigma, tau, edge=True, minimum=minimum)
        np.testing.assert_array_equal(both, [2, 2, 2, 2, 2])

    def test_chain_keeps_the_derivatives_at_the_edge(self) -> None:
        density = np.full(4, 0.1)
        sigma = np.full(4, 0.02)
        below = np.array([0, 1, 2, 3], dtype=np.int8)
        vrho, vsigma, vtau = (np.array([1.0, 2.0, 3.0, 4.0]) * scale for scale in (1.0, 0.1, 0.01))
        new_rho, new_sigma, new_tau = weizsaecker_chain(np, density, sigma, below, vrho, vsigma, vtau)
        np.testing.assert_array_equal(new_tau, [vtau[0], 0.0, 0.0, vtau[3]])
        np.testing.assert_array_equal(new_rho[[0, 2, 3]], vrho[[0, 2, 3]])
        np.testing.assert_array_equal(new_sigma[[0, 2, 3]], vsigma[[0, 2, 3]])
        self.assertNotEqual(new_rho[1], vrho[1])
        # without an edge point the chain is the former one, bit for bit
        old = np.array([0, 1, 2, 0], dtype=np.int8)
        result = weizsaecker_chain(np, density, sigma, old, vrho, vsigma, vtau)
        np.testing.assert_array_equal(result[2], np.where(old > 0, 0.0, vtau))

    def test_one_orbital_is_on_the_smooth_side(self) -> None:
        # One orbital in the orbital form: z = 1 up to round-off at every point.  With the edge the floored SCAN is
        # the unfloored one (the side z < 1) to the edge's 1e-10; without it vtau is zero at the points that
        # round-off put above the edge and the potentials jump there.
        grid, density, tau, g = _one_orbital_fields()
        z = np.einsum("ij,ij->j", g, g) / (8.0 * density * tau)
        active = density > 1.0e-8
        self.assertLess(float(np.max(np.abs(z[active] - 1.0))), 1.0e-12)
        bare = meta_gga_xc(NativeScan(), density, tau, grid, density_gradient=g)
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}):
            edge = meta_gga_xc(_floored(), density, tau, grid, density_gradient=g)
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "off"}):
            old = meta_gga_xc(_floored(), density, tau, grid, density_gradient=g)
        scale = float(np.max(np.abs(bare.kinetic_potential[active])))
        self.assertGreater(scale, 1.0e-3)
        # (SCAN's alpha = (tau - tau_W)/tau_unif moves by 1e-14 tau_W/tau_unif: 1e-5 in the far tail)
        dense = density > 1.0e-3
        for left, right in (
            (edge.kinetic_potential, bare.kinetic_potential),
            (edge.potential, bare.potential),
            (edge.gradient_flux, bare.gradient_flux),
        ):
            np.testing.assert_allclose(left[..., dense], right[..., dense], rtol=0, atol=1e-9 * np.max(np.abs(right)))
            np.testing.assert_allclose(left[..., active], right[..., active], rtol=0, atol=1e-5 * np.max(np.abs(right)))
        self.assertAlmostEqual(edge.total_energy, bare.total_energy, delta=1e-12 * abs(bare.total_energy))
        jumped = np.abs(old.kinetic_potential - bare.kinetic_potential) > 0.1 * scale
        self.assertGreater(int(np.count_nonzero(jumped & active)), 10)

    def test_one_orbital_spin_channels(self) -> None:
        grid, density, tau, g = _one_orbital_fields()
        n, t, gradient = 0.5 * density, 0.5 * tau, 0.5 * g
        bare = meta_gga_xc_spin(NativeScan(), n, n, t, t, grid, density_gradients=(gradient, gradient))
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}):
            edge = meta_gga_xc_spin(_floored(), n, n, t, t, grid, density_gradients=(gradient, gradient))
        dense = density > 1.0e-3
        for left, right in (
            (edge.kinetic_potential_up, bare.kinetic_potential_up),
            (edge.potential_down, bare.potential_down),
            (edge.gradient_flux_up, bare.gradient_flux_up),
        ):
            np.testing.assert_allclose(left[..., dense], right[..., dense], rtol=0, atol=1e-9 * np.max(np.abs(right)))

    def test_density_form_and_genuine_excess_keep_the_floor(self) -> None:
        # The density form never takes the edge; a core density in n and g (none in tau) gives a genuine excess
        # that keeps the floor tau_W with its chain rule (the derivatives of the floored energy).
        grid, density, tau, g = _one_orbital_fields()
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}):
            form = meta_gga_xc(_floored(), density, tau, grid)
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "off"}):
            old = meta_gga_xc(_floored(), density, tau, grid)
        for name in ("potential", "kinetic_potential", "energy_density"):
            np.testing.assert_array_equal(getattr(form, name), getattr(old, name))
        r2 = np.einsum("ij,ij->i", grid.coordinates, grid.coordinates)
        core = 0.05 * np.exp(-3.0 * r2)
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}):
            result = meta_gga_xc(_floored(), density, tau, grid, core, density_gradient=g)
            gradient = g + grid_gradient(grid).apply(core)
            sigma = np.einsum("ij,ij->j", gradient, gradient)
            _, code = weizsaecker_floor(np, density + core, sigma, tau, edge=True)
        self.assertGreater(int(np.count_nonzero(code == 1)), 10)
        np.testing.assert_array_equal(result.kinetic_potential[code == 1], 0.0)

    def test_gradient_form_of_a_floored_functional(self) -> None:
        settings = SimpleNamespace(xc_functional="scan")
        floored = _floored()
        with mock.patch.object(module, "meta_gga_evaluator", lambda _: floored):
            for edge, form in (("auto", "orbital"), ("off", "density")):
                with mock.patch.dict(
                    "os.environ", {"PARSEC_META_GGA_GRADIENT": "auto", "PARSEC_META_GGA_WEIZSAECKER_EDGE": edge}
                ):
                    module._GRADIENT_FORMS.clear()
                    self.assertEqual(module.meta_gga_gradient_form(settings)[0], form, edge)
        module._GRADIENT_FORMS.clear()
        with mock.patch.dict("os.environ", {"PARSEC_META_GGA_GRADIENT": "auto", "PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}):
            self.assertEqual(module.meta_gga_gradient_form(settings)[0], "orbital")
        module._GRADIENT_FORMS.clear()

    def test_density_form_without_the_floor_or_joint_mixing(self) -> None:
        # The edge acts only on the floor at tau_W: a functional with a kink of its own and no floor (TPSS of libxc
        # with fhc=off) keeps the density form, and so does a floored one whose loop does not mix (V, vtau, W)
        # jointly (PARSEC_META_GGA_MIXING=output or linear, which the orbital form refuses).
        settings = SimpleNamespace(xc_functional="scan")

        class Clamped(NativeScan):
            # tau_W/tau clamped at 1 in the correlation only, as TPSS's z, without a floor of the grid layer
            def unpolarized(self, rho, sigma, tau, lapl=None):
                exchange = NativeScan(1.0, 0.0).unpolarized(rho, sigma, tau, lapl)
                weizsaecker = sigma / (8.0 * rho)
                below = tau < weizsaecker
                correlation = list(NativeScan(0.0, 1.0).unpolarized(rho, sigma, np.maximum(tau, weizsaecker), lapl))
                correlation[3] = np.where(below, 0.0, correlation[3])
                return tuple(None if a is None else a + b for a, b in zip(exchange, correlation))

        environment = {"PARSEC_META_GGA_GRADIENT": "auto", "PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}
        with mock.patch.object(module, "meta_gga_evaluator", lambda _: Clamped()):
            with mock.patch.dict("os.environ", environment):
                module._GRADIENT_FORMS.clear()
                self.assertFalse(module.smooth_at_weizsaecker(Clamped()))
                self.assertEqual(module.meta_gga_gradient_form(settings)[0], "density")
        with mock.patch.object(module, "meta_gga_evaluator", lambda _: _floored()):
            for mixing in ("output", "linear"):
                with mock.patch.dict("os.environ", {**environment, "PARSEC_META_GGA_MIXING": mixing}):
                    module._GRADIENT_FORMS.clear()
                    self.assertEqual(module.meta_gga_gradient_form(settings)[0], "density", mixing)
        module._GRADIENT_FORMS.clear()

    def test_libxc_tpss_with_and_without_the_floor(self) -> None:
        from parsec_python.V_xc.libxc_library import libxc_available

        if not libxc_available():
            self.skipTest("libxc is not available (PARSEC_LIBXC_LIBRARY)")
        environment = {"PARSEC_META_GGA_GRADIENT": "auto", "PARSEC_META_GGA_WEIZSAECKER_EDGE": "auto"}
        for spec, form in (
            ("libxc:mgga_x_tpss+mgga_c_tpss", "orbital"),
            ("libxc:mgga_x_tpss+mgga_c_tpss;fhc=off", "density"),
            ("libxc:mgga_x_r2scan+mgga_c_r2scan", "orbital"),
        ):
            with self.subTest(spec=spec), mock.patch.dict("os.environ", environment):
                module._GRADIENT_FORMS.clear()
                self.assertEqual(module.meta_gga_gradient_form(SimpleNamespace(xc_functional=spec))[0], form)
        module._GRADIENT_FORMS.clear()


if __name__ == "__main__":
    unittest.main()
