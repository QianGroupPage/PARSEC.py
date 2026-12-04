"""The locking of converged columns in the converged first solve of the k-point solvers
(``PARSEC_FIRST_SOLVE_LOCKING``).

``off`` must be the cycles of before bit for bit; ``on`` (and ``auto``, the default, from ``LOCKING_FLOOR`` entries)
must keep every requested column whose residual passed the test of a cycle out of the filter of the next one, reach the
same test with the same levels, filter fewer columns, and give the pools of ranks the numbers of the one-device solver
(run here with NumPy as the array backend).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from parsec_python.Eigensolvers.chebff import ChebFFSettings
from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.Eigensolvers.filter_plan import (
    LOCKING_DEFAULT,
    LOCKING_FLOOR,
    LOCKING_SWITCH,
    converged_solve_degrees,
    degree_runs,
    first_solve_locking_setting,
    first_solve_locks,
)
from parsec_python.Eigensolvers.subspace import SubspaceSettings
from parsec_python.acceleration.Eigensolvers.chebff_spinor import solve_spinor_eigval


class _Dense:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.shape = matrix.shape

    def apply(self, block):
        return self.matrix @ block


def _laplacian_with_wells(points: int = 14, spacing: float = 0.5, depth: float = 6.0) -> np.ndarray:
    one = sp.diags((-np.ones(points - 1), 2.0 * np.ones(points), -np.ones(points - 1)), (-1, 0, 1)) / spacing**2
    eye = sp.identity(points)
    laplacian = (
        sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye) + sp.kron(sp.kron(eye, eye), one)
    )
    x = (np.arange(points) - points / 2 + 0.5) * spacing
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    well = -depth * np.exp(-(X**2 + Y**2 + Z**2) / 8.0) - 0.3 * depth * np.exp(-((X - 2.0) ** 2 + Y**2 + Z**2) / 2.0)
    return (laplacian + sp.diags(well.ravel())).toarray()


class RuleTests(unittest.TestCase):
    def test_switch(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LOCKING_SWITCH, None)
            self.assertEqual(first_solve_locking_setting(), LOCKING_DEFAULT)
            self.assertEqual(LOCKING_DEFAULT, "auto")
        for value in ("auto", " OFF ", "on"):
            with mock.patch.dict(os.environ, {LOCKING_SWITCH: value}):
                self.assertEqual(first_solve_locking_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {LOCKING_SWITCH: "yes"}), self.assertRaises(ValueError):
            first_solve_locking_setting()

    def test_auto_locks_band_stages_from_the_floor(self) -> None:
        from parsec_python.Eigensolvers.eigval import BandStageSettings, ConvergedFirstSolveSettings

        scf = EigvalSettings(initial_method="chebdav")
        # the converged CHEBFF cycles of a band stage, and the band stage of Eigensolver: chebdav (the SCF's values)
        stages = (ConvergedFirstSolveSettings(), BandStageSettings(initial_method="chebdav"))
        for value, small, large in (("off", False, False), ("auto", False, True), ("on", True, True)):
            with mock.patch.dict(os.environ, {LOCKING_SWITCH: value}):
                for band in stages:
                    self.assertEqual(first_solve_locks(LOCKING_FLOOR - 1, 1, band), small)
                    self.assertEqual(first_solve_locks(1, LOCKING_FLOOR, band), large)
                    self.assertEqual(first_solve_locks(200, LOCKING_FLOOR // 200 + 1, band), large)
                    self.assertEqual(first_solve_locks(200, LOCKING_FLOOR // 200 - 1, band), small)
                # the first solve of an SCF (chebdav): only under on
                self.assertEqual(first_solve_locks(200, LOCKING_FLOOR, scf), value == "on")
                self.assertEqual(first_solve_locks(200, LOCKING_FLOOR, None), value == "on")

    def test_the_converged_leading_columns_are_locked(self) -> None:
        degrees = converged_solve_degrees(np.array([1e-9, 5e-7, 2e-6, 1e-9, np.nan]), 1e-6, 8, 20)
        np.testing.assert_array_equal(degrees, [0, 0, 20, 20, 20, 20, 20, 20])
        np.testing.assert_array_equal(converged_solve_degrees(np.array([1e-9, 1e-9]), 1e-6, 4, 20), [0, 0, 20, 20])
        self.assertIsNone(converged_solve_degrees(np.array([2e-6, 1e-9]), 1e-6, 4, 20))
        self.assertEqual(degree_runs([0, 0, 20, 0, 20, 20]), [(0, 2, 0), (2, 3, 20), (3, 4, 0), (4, 6, 20)])


class SpinorLockingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = _laplacian_with_wells().astype(complex)
        self.exact = np.linalg.eigvalsh(self.matrix)
        self.settings = EigvalSettings(
            safety_buffer=8,
            initial_method="chebff",
            chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=2, lanczos_steps=10, block_size=6),
            subspace=SubspaceSettings(polynomial_degree=14, degree_delta=3, block_size=6),
        )

    def _solve(self, locking: str, settings=None, **options):
        with mock.patch.dict(os.environ, {LOCKING_SWITCH: locking}):
            return solve_spinor_eigval(
                _Dense(self.matrix), 40, settings=self.settings if settings is None else settings, xp=np,
                converge_first=True, tolerance=1.0e-6, max_extra_cycles=60, **options,
            )

    def test_locking_reaches_the_test_with_fewer_filtered_columns(self) -> None:
        off = self._solve("off")
        auto = self._solve("on")
        self.assertNotIn("locked_columns", off.stats)
        self.assertGreater(auto.stats["locked_columns"], 0)
        # 14^3 points, 40 states: 8600 -> 5180 columns of the operator at the same cycles
        self.assertLess(auto.stats["application_columns"], 0.75 * off.stats["application_columns"])
        for result in (off, auto):
            scale = float(np.max(np.abs(result.eigenvalues)))
            self.assertLessEqual(float(result.residual_norms.max()), 1.0e-6 * scale)
            np.testing.assert_allclose(result.eigenvalues, self.exact[:40], rtol=0, atol=1.0e-9)
        self.assertLessEqual(auto.stats.get("extra_cycles", 0), off.stats.get("extra_cycles", 0) + 1)

    def test_off_is_the_former_solve(self) -> None:
        from parsec_python.acceleration.Eigensolvers import chebff_spinor

        off = self._solve("off")
        seen = []
        original = chebff_spinor._first_solve

        def spy(*arguments, **keywords):
            seen.append(keywords.get("plan"))
            return original(*arguments, **keywords)

        with mock.patch.object(chebff_spinor, "_first_solve", spy):
            again = self._solve("off")
        self.assertEqual(seen, [None])
        np.testing.assert_array_equal(off.eigenvalues, again.eigenvalues)

    def test_auto_locks_band_stages_only_from_the_floor(self) -> None:
        from parsec_python.Eigensolvers.eigval import ConvergedFirstSolveSettings

        band = ConvergedFirstSolveSettings(
            **{name: getattr(self.settings, name) for name in ("safety_buffer", "initial_method", "chebff", "subspace")}
        )
        # 14^3 rows x 48 columns: below the floor, auto filters every column as off does, bit for bit
        off = self._solve("off", settings=band)
        auto = self._solve("auto", settings=band)
        self.assertNotIn("locked_columns", auto.stats)
        np.testing.assert_array_equal(off.eigenvalues, auto.eigenvalues)
        self.assertEqual(off.stats["application_columns"], auto.stats["application_columns"])
        with mock.patch("parsec_python.Eigensolvers.filter_plan.LOCKING_FLOOR", 48 * 14**3):
            floor = self._solve("auto", settings=band)
            # the converged first solve of an SCF (settings of an SCF): not locked under auto, bit for bit off
            scf_off = self._solve("off")
            scf_auto = self._solve("auto")
        self.assertGreater(floor.stats["locked_columns"], 0)
        self.assertNotIn("locked_columns", scf_auto.stats)
        np.testing.assert_array_equal(scf_off.eigenvalues, scf_auto.eigenvalues)

    def test_auto_locks_the_band_stage_of_chebdav(self) -> None:
        import dataclasses

        from parsec_python.Eigensolvers.eigval import BandStageSettings

        # Eigensolver: chebdav: the band stage keeps the values of the SCF (SCF/bands.py converged_band_settings),
        # whose device first solve converges as the CHEBFF cycles of a band stage do
        scf = dataclasses.replace(self.settings, initial_method="chebdav")
        band = BandStageSettings(**{item.name: getattr(scf, item.name) for item in dataclasses.fields(EigvalSettings)})
        off = self._solve("off", settings=band)
        below = self._solve("auto", settings=band)
        self.assertNotIn("locked_columns", below.stats)
        np.testing.assert_array_equal(off.eigenvalues, below.eigenvalues)
        with mock.patch("parsec_python.Eigensolvers.filter_plan.LOCKING_FLOOR", 48 * 14**3):
            floor = self._solve("auto", settings=band)
            scf_off = self._solve("off", settings=scf)
            scf_auto = self._solve("auto", settings=scf)
        self.assertGreater(floor.stats["locked_columns"], 0)
        self.assertLess(floor.stats["application_columns"], off.stats["application_columns"])
        np.testing.assert_allclose(floor.eigenvalues, self.exact[:40], rtol=0, atol=1.0e-9)
        # the first solve of a chebdav SCF: not locked under auto, bit for bit off
        self.assertNotIn("locked_columns", scf_auto.stats)
        np.testing.assert_array_equal(scf_off.eigenvalues, scf_auto.eigenvalues)

    def test_the_solve_continues_as_a_subspace_state(self) -> None:
        auto = self._solve("on")
        step = solve_spinor_eigval(_Dense(self.matrix), 40, settings=self.settings, state=auto.state, xp=np)
        self.assertEqual(step.stats["subspace_steps"], 1)
        np.testing.assert_allclose(step.eigenvalues, self.exact[:40], rtol=0, atol=1.0e-9)


class HostLockingTests(unittest.TestCase):
    """The reference solver's converged first solve (the band k-points on the host) with locking."""

    def test_the_host_solve_locks_and_reaches_the_same_levels(self) -> None:
        from parsec_python.Eigensolvers import chebyshev as host_chebyshev
        from parsec_python.Eigensolvers.chebdav import ChebDavSettings
        from parsec_python.Eigensolvers.eigval import ConvergedFirstSolveSettings, solve_eigval

        matrix = _laplacian_with_wells()
        exact = np.linalg.eigvalsh(matrix)
        settings = ConvergedFirstSolveSettings(
            safety_buffer=8,
            initial_method="chebff",
            chebff=ChebFFSettings(polynomial_degree=12, filter_cycles=2, lanczos_steps=10, block_size=6),
            chebdav=ChebDavSettings(convergence_tolerance=1.0e-6),
            subspace=SubspaceSettings(polynomial_degree=14, degree_delta=3, block_size=6),
        )
        counts = {}
        for value in ("off", "on"):
            columns = []
            original = host_chebyshev.chebyshev_filter

            def counted(operator, vectors, degree, *arguments, **keywords):
                columns.append(int(np.asarray(vectors).reshape(np.asarray(vectors).shape[0], -1).shape[1]) * degree)
                return original(operator, vectors, degree, *arguments, **keywords)

            with mock.patch.dict(os.environ, {LOCKING_SWITCH: value}), mock.patch.object(
                host_chebyshev, "chebyshev_filter", counted
            ):
                result = solve_eigval(matrix, 40, settings=settings)
            counts[value] = sum(columns)
            np.testing.assert_allclose(result.eigenvalues, exact[:40], rtol=0, atol=1.0e-9)
        self.assertLess(counts["on"], 0.75 * counts["off"])


class PoolLockingTests(unittest.TestCase):
    """The pools of ranks against the one-device solver with locking (the harness of test_kpoint_pools)."""

    def test_converged_first_solve_of_the_pools(self) -> None:
        from parsec_python.acceleration.tests.test_kpoint_pools import _check

        for route in ("rows", "block"):
            with self.subTest(route=route):
                report = _check("eigensolver", "chebdav", "2", "2", f"route={route}", "locking=on")
                entry = report["2"]
                self.assertTrue(entry["ranks_equal"])
                self.assertLess(entry["value_error"], 1.0e-11)
                self.assertLess(entry["norm_error"], 1.0e-11)


if __name__ == "__main__":
    unittest.main()
