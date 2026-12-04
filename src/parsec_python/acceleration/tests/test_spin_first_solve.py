"""The first solve and the start of the collinear spin loop (``PARSEC_SPIN_FIRST_SOLVE``, ``PARSEC_SPIN_SCF_START``).

``PARSEC_SPIN_FIRST_SOLVE=auto`` continues the CHEBDAV first solve of each channel of
:func:`parsec_python.SCF.spin_polarized.run_spin_scf` on the one-device eigensolver of the accelerated full grid
until its pairs meet the k-point solver's test; ``PARSEC_SPIN_SCF_START=auto`` starts that loop as the collinear
k-point loop starts.  The settings and the helpers run on the CPU; the passes of the CuPy eigensolver need a device.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from parsec_python.SCF import spin_polarized as spin


def _cupy_available() -> bool:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


class SettingTests(unittest.TestCase):
    def test_defaults_and_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PARSEC_SPIN_FIRST_SOLVE", None)
            os.environ.pop("PARSEC_SPIN_SCF_START", None)
            self.assertEqual(spin.spin_first_solve_setting(), "off")
            self.assertEqual(spin.spin_scf_start_setting(), "off")
        for name, read in (
            ("PARSEC_SPIN_FIRST_SOLVE", spin.spin_first_solve_setting),
            ("PARSEC_SPIN_SCF_START", spin.spin_scf_start_setting),
        ):
            with mock.patch.dict(os.environ, {name: " OFF "}):
                self.assertEqual(read(), "off")
            with mock.patch.dict(os.environ, {name: "auto"}):
                self.assertEqual(read(), "auto")
            with mock.patch.dict(os.environ, {name: "maybe"}):
                with self.assertRaises(ValueError):
                    read()


class _Refining:
    def __init__(self) -> None:
        self.calls = []

    def refine_first_solve(self, operator, states, *, settings, result, tolerance, limit):
        self.calls.append((operator, states, result, tolerance, limit))
        return "refined", 3


def _settings(method: str, tolerance: float = 1.0e-6):
    return SimpleNamespace(initial_method=method, chebdav=SimpleNamespace(convergence_tolerance=tolerance))


class ConvergedFirstSolveTests(unittest.TestCase):
    def test_chebdav_first_solve_is_refined_to_the_kpoint_test(self) -> None:
        solver = _Refining()
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FIRST_SOLVE": "auto"}):
            os.environ.pop("PARSEC_KPOINT_EXTRA_CYCLES", None)
            result = spin.converged_spin_first_solve(solver, "H", 7, _settings("chebdav", 2.0e-5), "first")
        self.assertEqual(result, "refined")
        self.assertEqual(solver.calls, [("H", 7, "first", 2.0e-5, 24)])
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FIRST_SOLVE": "auto", "PARSEC_KPOINT_EXTRA_CYCLES": "5"}):
            spin.converged_spin_first_solve(solver, "H", 7, _settings("chebdav"), "first")
        self.assertEqual(solver.calls[-1][-1], 5)

    def test_off_chebff_and_other_solvers_keep_the_first_solve(self) -> None:
        solver = _Refining()
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FIRST_SOLVE": "off"}):
            self.assertEqual(spin.converged_spin_first_solve(solver, "H", 7, _settings("chebdav"), "first"), "first")
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_FIRST_SOLVE": "auto"}):
            self.assertEqual(spin.converged_spin_first_solve(solver, "H", 7, _settings("chebff"), "first"), "first")
            self.assertEqual(spin.converged_spin_first_solve(object(), "H", 7, _settings("chebdav"), "first"), "first")
        self.assertEqual(solver.calls, [])


def _system(polarizations: dict, charges: dict | None = None):
    total = np.array([1.0, 2.0, 3.0, 4.0])
    charges = charges or {symbol: 4.0 for symbol in polarizations}
    return SimpleNamespace(
        atoms=tuple(SimpleNamespace(symbol=symbol) for symbol in polarizations),
        input=SimpleNamespace(
            pseudopotentials={
                symbol: SimpleNamespace(initial_spin_polarization=value) for symbol, value in polarizations.items()
            }
        ),
        pseudopotentials={symbol: SimpleNamespace(ionic_charge=charges[symbol]) for symbol in polarizations},
        initial_density=total,
        initial_spin_densities=(1.3 * total, 0.7 * total),
    )


class StartTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("PARSEC_SPIN_SCF_START", "PARSEC_SPIN_START"):
            os.environ.pop(name, None)

    def test_off_keeps_parsec_15_start(self) -> None:
        system = _system({"Fe": 0.3})
        up, down = spin.spin_scf_start_densities(system)
        np.testing.assert_array_equal(up, system.initial_spin_densities[0])
        np.testing.assert_array_equal(down, system.initial_spin_densities[1])

    def test_auto_takes_the_kpoint_start_for_one_sign(self) -> None:
        os.environ["PARSEC_SPIN_SCF_START"] = "auto"
        system = _system({"Fe": 0.3, "O": 0.0}, charges={"Fe": 8.0, "O": 6.0})
        polarization = 8.0 * 0.3 / 14.0
        up, down = spin.spin_scf_start_densities(system, to_internal=lambda values: 2.0 * values)
        np.testing.assert_allclose(up, 2.0 * 0.5 * (1.0 + polarization) * system.initial_density, rtol=0, atol=1e-15)
        np.testing.assert_allclose(down, 2.0 * 0.5 * (1.0 - polarization) * system.initial_density, rtol=0, atol=1e-15)
        np.testing.assert_allclose(up + down, 2.0 * system.initial_density, rtol=0, atol=1e-14)

    def test_initial_moment_line_is_that_of_the_start(self) -> None:
        from parsec_python.Output.parsec_output import ParsecTextReporter

        reporter = ParsecTextReporter.__new__(ParsecTextReporter)
        system = _system({"Fe": 0.3})
        system.grid = SimpleNamespace(integrate=lambda values: float(np.sum(values)))
        (line,) = reporter._initial_moment_lines(system)
        self.assertIn("6.00000", line)  # PARSEC 1.5's channels, 2 p N for N = 10
        os.environ["PARSEC_SPIN_SCF_START"] = "auto"
        (line,) = reporter._initial_moment_lines(system)
        self.assertIn("3.00000", line)  # the start of the loop, p N

    def test_auto_keeps_parsec_15_start_for_both_signs_and_initchrg(self) -> None:
        os.environ["PARSEC_SPIN_SCF_START"] = "auto"
        system = _system({"Fe": 0.3, "Fe_b": -0.3})
        up, _ = spin.spin_scf_start_densities(system)
        np.testing.assert_array_equal(up, system.initial_spin_densities[0])
        os.environ["PARSEC_SPIN_START"] = "initchrg"
        up, _ = spin.spin_scf_start_densities(_system({"Fe": 0.3}))
        np.testing.assert_array_equal(up, _system({"Fe": 0.3}).initial_spin_densities[0])


class SpinResidualTestTests(unittest.TestCase):
    """``PARSEC_SPIN_SRE_TEST``: the joined norm of before, or the larger channel's (PARSEC 1.5's getsre)."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("PARSEC_SPIN_SRE_TEST", "PARSEC_FORTRAN_NUMERICS"):
            os.environ.pop(name, None)
        rng = np.random.default_rng(3)
        self.n = 40
        self.inputs = rng.normal(size=2 * self.n)
        self.outputs = self.inputs + rng.normal(scale=1.0e-3, size=2 * self.n)
        self.densities = np.abs(rng.normal(size=2 * self.n))
        self.densities[self.n:] *= 0.25
        self.volume = 0.2
        self.electrons = float(self.volume * np.sum(self.densities))

    def _metrics(self):
        from parsec_python.SCF.spin_residual import spin_loop_residual_metrics

        return spin_loop_residual_metrics(self.inputs, self.outputs, self.densities, self.volume, self.electrons)

    def test_joined_is_the_former_norm(self) -> None:
        from parsec_python.Mixer import potential_residual_metrics

        metrics = self._metrics()
        former = potential_residual_metrics(self.inputs, self.outputs, self.densities, self.volume, self.electrons)
        self.assertEqual((metrics.weighted, metrics.plain), (former.weighted, former.plain))
        self.assertEqual(metrics.tolerance_residuals, (former.weighted,))
        np.testing.assert_array_equal(metrics.residual, former.residual)

    def test_max_tests_the_larger_channel(self) -> None:
        from parsec_python.Mixer import spin_potential_residual_metrics

        joined = self._metrics()
        n = self.n
        channels = spin_potential_residual_metrics(
            (self.inputs[:n], self.inputs[n:]), (self.outputs[:n], self.outputs[n:]),
            (self.densities[:n], self.densities[n:]), self.volume,
            (float(self.volume * np.sum(self.densities[:n])), float(self.volume * np.sum(self.densities[n:]))),
        )
        for environment in ({"PARSEC_SPIN_SRE_TEST": "max"}, {"PARSEC_FORTRAN_NUMERICS": "on"}):
            with mock.patch.dict(os.environ, environment):
                metrics = self._metrics()
            self.assertEqual(metrics.weighted, max(channels.weighted_by_spin))
            self.assertEqual(metrics.plain, max(channels.plain_by_spin))
            self.assertEqual(metrics.tolerance_residuals, tuple(channels.weighted_by_spin))
            # the joined weighted norm is at most the larger channel's, the joined plain one at least
            self.assertLessEqual(joined.weighted, metrics.weighted)
            self.assertGreaterEqual(joined.plain, metrics.plain)
        with mock.patch.dict(os.environ, {"PARSEC_SPIN_SRE_TEST": "larger"}):
            with self.assertRaises(ValueError):
                self._metrics()


class _Holder:
    """The part of :class:`CuPyEigvalSolver` that ``_result`` reads: the saved state behind ``device_state``."""

    def __init__(self, state) -> None:
        self._state = state

    @property
    def device_state(self):
        return self._state


class OrderedPairsTests(unittest.TestCase):
    """The pairs of :class:`CuPySCFEigensolver` results, and its saved subspace, in ascending order."""

    def _result(self, working_values, requested=3):
        from parsec_python.acceleration.Eigensolvers.eigval import CuPyEigvalDeviceState
        from parsec_python.acceleration.Eigensolvers.subspace import DeviceSubspaceState
        from parsec_python.acceleration.backends.cupy_runtime import CuPySCFEigensolver

        working = np.asarray(working_values, dtype=np.float64)
        vectors = np.arange(5.0 * working.size).reshape(5, working.size)
        state = CuPyEigvalDeviceState(
            operator_dimension=5, requested_states=requested, working_states=working.size, initial_method="chebdav",
            subspace=DeviceSubspaceState(
                operator_dimension=5, working_states=working.size, eigenvalues=working, vectors=vectors,
                filter_lower_bound=0.0, first_filter=False, filters_completed=1,
            ),
            solves_completed=2,
        )
        solver = CuPySCFEigensolver.__new__(CuPySCFEigensolver)
        solver.solver = _Holder(state)
        raw = SimpleNamespace(
            eigenvalues=working[:requested].copy(), vectors=vectors[:, :requested],
            residual_norms=np.array([0.1, 0.2, 0.3]), solver_path="subspace", restarted=False, restart_reason=None,
        )
        return solver, solver._result(raw), vectors, state

    def test_sorted_pairs_pass_unchanged(self) -> None:
        solver, result, vectors, state = self._result([-1.0, -0.5, 0.25, 0.5])
        np.testing.assert_array_equal(result.vectors, vectors[:, :3])
        np.testing.assert_array_equal(result.eigenvalues, [-1.0, -0.5, 0.25])
        self.assertIs(result.state, state)
        self.assertIs(solver.solver.device_state, state)

    def test_pairs_out_of_order_by_ulps_are_ordered_with_the_saved_subspace(self) -> None:
        high = -1.2015997974645602
        low = np.nextafter(np.nextafter(high, -np.inf), -np.inf)
        solver, result, vectors, state = self._result([-2.0, high, low, 0.5])
        np.testing.assert_array_equal(result.eigenvalues, [-2.0, low, high])
        np.testing.assert_array_equal(result.vectors, vectors[:, [0, 2, 1]])
        np.testing.assert_array_equal(result.residual_norms, [0.1, 0.3, 0.2])
        saved = solver.solver.device_state
        self.assertIs(result.state, saved)
        np.testing.assert_array_equal(saved.subspace.eigenvalues, [-2.0, low, high, 0.5])
        np.testing.assert_array_equal(saved.subspace.vectors, vectors[:, [0, 2, 1, 3]])
        self.assertEqual(saved.solves_completed, state.solves_completed)


@unittest.skipUnless(_cupy_available(), "needs a CUDA device and CuPy")
class DeviceRefinementTests(unittest.TestCase):
    """The passes of :meth:`CuPySCFEigensolver.refine_first_solve` on a small operator of one device."""

    def test_passes_reach_the_kpoint_test_and_leave_later_passes_unmeasured(self) -> None:
        from parsec_python.SCF.single_point import eigval_settings_for
        from parsec_python.V_ion import NonlocalProjectorOperator
        from parsec_python.acceleration.backends.cupy_runtime import CuPyHamiltonianBackend
        from parsec_python.models import EigensolverSettings

        dimension, spacing = 240, 0.3
        laplacian = sp.diags(
            (-np.ones(dimension - 1), 2.0 * np.ones(dimension), -np.ones(dimension - 1)), (-1, 0, 1), format="lil"
        )
        laplacian[0, dimension - 1] = laplacian[dimension - 1, 0] = -1.0
        laplacian = (laplacian / spacing**2).tocsr()
        projectors = np.zeros((dimension, 2))
        projectors[10:16, 0] = (0.2, -0.3, 0.4, 0.1, -0.2, 0.05)
        projectors[100:105, 1] = (-0.1, 0.25, 0.3, -0.2, 0.05)
        nonlocal_operator = NonlocalProjectorOperator(
            projectors=sp.csc_matrix(projectors), signs=np.array((1.0, -1.0)), labels=((0, 0, 0), (1, 0, 0))
        )
        potential = -1.5 * np.exp(-((np.arange(dimension) - 70.0) / 9.0) ** 2) - np.exp(
            -((np.arange(dimension) - 170.0) / 12.0) ** 2
        )
        backend = CuPyHamiltonianBackend(laplacian, nonlocal_operator)
        bound = backend.bind(potential)
        operator = bound.as_eigensolver_operator()
        solver = backend.eigenproblem_solver.for_spin_channel(0)
        states, tolerance = 8, 1.0e-9
        settings = eigval_settings_for(
            EigensolverSettings(
                method="chebdav", tolerance=tolerance, first_filter_degree=20, matvec_block_size=4, subspace_buffer=6,
                filter_degree=15,
            ),
            15,
        )
        first = solver(operator, states, settings=settings, state=None)
        refined, passes = solver.refine_first_solve(
            operator, states, settings=settings, result=first, tolerance=tolerance, limit=24
        )
        # the Hamiltonian of the device, as the host diagnostic operator applies it
        dense = np.asarray(bound.as_linear_operator().matmat(np.eye(dimension)), dtype=np.float64)
        dense = 0.5 * (dense + dense.T)
        import cupy

        vectors = cupy.asnumpy(refined.vectors)
        values = np.asarray(refined.eigenvalues)
        residual = np.linalg.norm(dense @ vectors - vectors * values[None, :], axis=0)
        np.testing.assert_allclose(values, np.linalg.eigvalsh(dense)[:states], rtol=0, atol=1e-7)
        self.assertTrue(np.all(np.diff(values) >= 0.0))
        if passes < 24:
            self.assertLessEqual(float(np.max(residual)), 2.0 * tolerance * float(np.max(np.abs(values))))
        self.assertFalse(solver.solver.compute_subspace_residuals)
        later = solver(operator, states, settings=settings, state=refined.state)
        self.assertIsNone(later.residual_norms)


if __name__ == "__main__":
    unittest.main()
