"""The later filter of the k-point solvers with the columns of every degree in the same launches
(``PARSEC_KPOINT_FILTER_MERGE``).

Every column must take the steps and coefficients of its degree group, bit for bit where the operator treats its
columns alike in blocks of any width (a sparse matrix, the Bloch operator of a periodic fixture on the host, the
kernels of the device), in place too, for the plain and the fused recurrence; the launches must be those of the
trailing columns still in the recurrence at each step, never more than one degree group after the other; the solves
of one device and of the pools of ranks must give the numbers of the filter by groups.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from parsec_python.Eigensolvers.chebff import ChebFFSettings
from parsec_python.Eigensolvers.chebyshev import FilterBlock, subspace_filter_blocks
from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.Eigensolvers.filter_plan import MERGE_DEFAULT, MERGE_SWITCH, kpoint_filter_merge_setting
from parsec_python.Eigensolvers.subspace import SubspaceSettings
from parsec_python.acceleration.Eigensolvers import chebff_spinor
from parsec_python.acceleration.Eigensolvers.chebff_spinor import solve_spinor_eigval


class _Sparse:
    """A sparse operator that counts its launches (a column of the product does not depend on the others)."""

    def __init__(self, matrix) -> None:
        self.matrix = sp.csr_matrix(matrix)
        self.shape = self.matrix.shape
        self.launches = 0

    def apply(self, block):
        self.launches += 1
        return np.ascontiguousarray(self.matrix @ block)


class _Fused(_Sparse):
    """:class:`_Sparse` with the fused step of :meth:`..Hamiltonian.device_bloch.DeviceBlochOperator.chebyshev_step`."""

    fused_sector_recurrence = True

    def chebyshev_step(self, current, previous, center, scale, before=None, after=None):
        self.launches += 1
        result = (self.matrix @ current - center * current) * scale
        if previous is not None:
            result = (result - before[None, :] * previous) * after[None, :]
        return np.ascontiguousarray(result)


def _matrix(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=0.03, random_state=seed)
    return sp.csr_matrix((a + a.T) * 0.5 + sp.diags(rng.uniform(-1.0, 4.0, n)))


def _groups(xp, operator, source, out, blocks, center, half_span, sigma_one, chunk, fused=False, stats=None):
    """The filter of :func:`chebff_spinor._subspace_step` by degree groups (the former route)."""
    entering, produced, carried = {}, {}, None
    for block in blocks:
        initial = sigma_one if carried is None else carried
        before, after, carried = chebff_spinor._chain(sigma_one, initial, block.degree)
        width = block.stop - block.start
        entering.setdefault(block.degree, []).append(np.repeat(np.asarray(before)[:, None], width, axis=1))
        produced.setdefault(block.degree, []).append(np.repeat(np.asarray(after)[:, None], width, axis=1))
    for degree in sorted({block.degree for block in blocks}):
        members = [block for block in blocks if block.degree == degree]
        arguments = (
            xp, operator, source, out, slice(members[0].start, members[-1].stop), degree, center, half_span, sigma_one,
            np.concatenate(entering[degree], axis=1), np.concatenate(produced[degree], axis=1), chunk,
        )
        if fused:
            chebff_spinor._filter_group_fused(*arguments, stats)
        else:
            chebff_spinor._filter_group(*arguments)


def _launches(degrees: np.ndarray, chunk: int) -> int:
    """The fewest launches of ``chunk`` columns: at every step those of the trailing columns still in it."""
    return sum(-(-int(np.count_nonzero(degrees >= step)) // chunk) for step in range(1, int(degrees.max()) + 1))


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(MERGE_SWITCH, None)
            self.assertEqual(kpoint_filter_merge_setting(), MERGE_DEFAULT)
        for value in ("auto", " OFF "):
            with mock.patch.dict(os.environ, {MERGE_SWITCH: value}):
                self.assertEqual(kpoint_filter_merge_setting(), value.strip().lower())
        with mock.patch.dict(os.environ, {MERGE_SWITCH: "on"}), self.assertRaises(ValueError):
            kpoint_filter_merge_setting()


class MergedFilterTests(unittest.TestCase):
    lower, upper = 0.5, 5.0

    def _bounds(self):
        half_span = 0.5 * (self.upper - self.lower)
        center = 0.5 * (self.upper + self.lower)
        return center, half_span, half_span / (self.lower - center)

    def _plans(self, width: int):
        split = subspace_filter_blocks(width, 6, 15, 3)
        # ascending degrees of several values (a plan of PARSEC_FILTER_DEGREE_PLAN=rate)
        ladder = tuple(
            FilterBlock(start, min(start + 6, width), min(18, 5 + start // 6)) for start in range(0, width, 6)
        )
        return {"split": split, "ladder": ladder}

    def test_every_column_takes_the_numbers_of_its_group(self) -> None:
        center, half_span, sigma_one = self._bounds()
        matrix = _matrix()
        rng = np.random.default_rng(5)
        for dtype in (np.float64, np.complex128):
            for width in (5, 24, 35, 64, 70, 100, 128, 150, 204):
                for chunk in (64, 32):
                    for name, blocks in self._plans(width).items():
                        for fused in (False, True):
                            with self.subTest(dtype=dtype, width=width, chunk=chunk, plan=name, fused=fused):
                                source = rng.standard_normal((matrix.shape[0], width)).astype(dtype)
                                if dtype is np.complex128:
                                    source += 1j * rng.standard_normal(source.shape)
                                kind = _Fused if fused else _Sparse
                                former = kind(matrix.astype(dtype))
                                expected = np.empty_like(source)
                                _groups(np, former, source, expected, blocks, center, half_span, sigma_one, chunk,
                                        fused=fused)
                                merged = kind(matrix.astype(dtype))
                                degrees, entering, produced = chebff_spinor._column_sequences(blocks, sigma_one, False)
                                found = np.empty_like(source)
                                chebff_spinor._filter_merged(
                                    np, merged, source, found, slice(0, width), degrees, center, half_span, sigma_one,
                                    entering, produced, chunk, fused=fused,
                                )
                                self.assertTrue(np.array_equal(found, expected))
                                self.assertEqual(merged.launches, _launches(degrees, chunk))
                                self.assertLessEqual(merged.launches, former.launches)
                                again = source.copy()
                                chebff_spinor._filter_merged(
                                    np, kind(matrix.astype(dtype)), again, again, slice(0, width), degrees, center,
                                    half_span, sigma_one, entering, produced, chunk, fused=fused,
                                )
                                self.assertTrue(np.array_equal(again, expected))

    def test_a_basis_of_one_chunk_takes_p_plus_delta_launches(self) -> None:
        center, half_span, sigma_one = self._bounds()
        operator = _Sparse(_matrix())
        blocks = subspace_filter_blocks(40, 6, 15, 3)
        degrees, entering, produced = chebff_spinor._column_sequences(blocks, sigma_one, False)
        source = np.random.default_rng(2).standard_normal((operator.shape[0], 40))
        chebff_spinor._filter_merged(
            np, operator, source, np.empty_like(source), slice(0, 40), degrees, center, half_span, sigma_one,
            entering, produced, 64,
        )
        self.assertEqual(operator.launches, 18)  # against 12 + 18 by groups

    def test_degrees_must_ascend(self) -> None:
        center, half_span, sigma_one = self._bounds()
        source = np.zeros((10, 3))
        with self.assertRaises(ValueError):
            chebff_spinor._filter_merged(
                np, _Sparse(sp.identity(10)), source, source.copy(), slice(0, 3), np.array([4, 2, 4]), center,
                half_span, sigma_one, np.zeros((3, 3)), np.zeros((3, 3)), 64,
            )


def _bloch_operator():
    """The Bloch operator of the periodic fixture (a general k-point) on the host array backend."""
    from parsec_python.acceleration.Hamiltonian.device_bloch import DeviceBlochConverter, NumpyArrayBackend
    from parsec_python.Hamiltonian.kpoint_operator import KPointKohnShamHamiltonian
    from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture

    _PeriodicFixture.setUpClass()
    fx = _PeriodicFixture
    converter = DeviceBlochConverter(NumpyArrayBackend())
    return converter.operator(KPointKohnShamHamiltonian(fx.laplacian, fx.gradient, fx.potential, fx.nonlocal_k,
                                                        fx.k_point))


class SolverTests(unittest.TestCase):
    """The one-device solver over a first solve and later steps, merged against groups."""

    def _steps(self, operator, value: str, requested: int, steps: int = 5):
        settings = EigvalSettings(
            safety_buffer=6,
            initial_method="chebff",
            chebff=ChebFFSettings(polynomial_degree=16, filter_cycles=3, lanczos_steps=10, block_size=6),
            subspace=SubspaceSettings(polynomial_degree=14, degree_delta=3, block_size=6),
        )
        state, values, launches = None, [], 0
        with mock.patch.dict(os.environ, {MERGE_SWITCH: value}):
            for _ in range(steps):
                result = solve_spinor_eigval(operator, requested, settings=settings, state=state, xp=np)
                state = result.state
                values.append(result.eigenvalues.copy())
                if result.stats.get("subspace_steps"):
                    launches += int(result.stats["applications"])
        return values, np.asarray(state.vectors).copy(), launches

    def test_the_bloch_operator_gives_the_numbers_of_the_groups(self) -> None:
        operator = _bloch_operator()
        off = self._steps(operator, "off", 30)
        merged = self._steps(operator, "auto", 30)
        for a, b in zip(off[0], merged[0]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(off[1], merged[1])
        self.assertLess(merged[2], off[2])

    def test_a_sparse_operator_over_two_chunks(self) -> None:
        operator = _Sparse(_matrix(500).astype(complex))
        off = self._steps(operator, "off", 90)
        merged = self._steps(operator, "auto", 90)
        for a, b in zip(off[0], merged[0]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(off[1], merged[1])
        self.assertLessEqual(merged[2], off[2])


class PoolTests(unittest.TestCase):
    """The pools of ranks against the one-device solver with the merged filter (the harness of test_kpoint_pools)."""

    def test_later_steps_of_the_pools(self) -> None:
        from parsec_python.acceleration.tests.test_kpoint_pools import _check

        for route in ("rows", "block"):
            with self.subTest(route=route):
                report = _check("eigensolver", "chebff", "1,2,3", "4", f"route={route}", "merge=auto")
                for size in ("1", "2", "3"):
                    entry = report[size]
                    self.assertTrue(entry["ranks_equal"])
                    self.assertLess(entry["value_error"], 1.0e-11)
                    self.assertLess(entry["norm_error"], 1.0e-11)


def _cupy():
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available, require_cupy

        if not cupy_available():
            return None
        return require_cupy()[0]
    except Exception:  # noqa: BLE001
        return None


@unittest.skipUnless(_cupy() is not None, "CUDA required")
class DeviceTests(unittest.TestCase):
    """The merged filter on the device.  A product of cuSPARSE (``cupyx`` CSR times a dense block) may round a column
    otherwise in a block of another width, so that the merged filter agrees with the groups there to round-off only;
    the stencil and CSR kernels of the Bloch operator treat every column alike (the k-point SCFs of the measured set
    gave the same energies to the last bit)."""

    def test_device_sparse_operator(self) -> None:
        cp = _cupy()
        import cupyx.scipy.sparse as csp

        class _Device:
            def __init__(self, matrix) -> None:
                self.matrix = csp.csr_matrix(matrix)
                self.shape = matrix.shape

            def apply(self, block):
                return cp.ascontiguousarray(self.matrix @ block)

        center, half_span = 2.75, 2.25
        sigma_one = half_span / (0.5 - center)
        matrix = _matrix(3000)
        rng = np.random.default_rng(9)
        for dtype in (np.float64, np.complex128):
            for width in (24, 40, 64, 70, 150):
                with self.subTest(dtype=dtype, width=width):
                    host = rng.standard_normal((matrix.shape[0], width)).astype(dtype)
                    if dtype is np.complex128:
                        host += 1j * rng.standard_normal(host.shape)
                    source = cp.asarray(host)
                    operator = _Device(matrix.astype(dtype))
                    blocks = subspace_filter_blocks(width, 6, 15, 3)
                    expected = cp.empty_like(source)
                    _groups(cp, operator, source, expected, blocks, center, half_span, sigma_one, 64)
                    degrees, entering, produced = chebff_spinor._column_sequences(blocks, sigma_one, False)
                    found = cp.empty_like(source)
                    chebff_spinor._filter_merged(
                        cp, operator, source, found, slice(0, width), degrees, center, half_span, sigma_one,
                        entering, produced, 64,
                    )
                    scale = float(cp.max(cp.abs(expected)))
                    self.assertLess(float(cp.max(cp.abs(found - expected))), 1.0e-12 * scale)

    def test_device_bloch_operator(self) -> None:
        cp = _cupy()
        from parsec_python.acceleration.Hamiltonian.device_bloch import CupyArrayBackend, DeviceBlochConverter
        from parsec_python.Hamiltonian.kpoint_operator import KPointKohnShamHamiltonian
        from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture

        _PeriodicFixture.setUpClass()
        fx = _PeriodicFixture
        operator = DeviceBlochConverter(CupyArrayBackend(0)).operator(
            KPointKohnShamHamiltonian(fx.laplacian, fx.gradient, fx.potential, fx.nonlocal_k, fx.k_point)
        )
        rng = np.random.default_rng(12)
        rows = int(operator.shape[0])
        center, half_span = 30.0, 28.0
        sigma_one = half_span / (2.0 - center)
        for width in (20, 36, 70):
            with self.subTest(width=width):
                source = cp.asarray(rng.standard_normal((rows, width)) + 1j * rng.standard_normal((rows, width)))
                blocks = subspace_filter_blocks(width, 6, 15, 3)
                expected = cp.empty_like(source)
                _groups(cp, operator, source, expected, blocks, center, half_span, sigma_one, 64)
                degrees, entering, produced = chebff_spinor._column_sequences(blocks, sigma_one, False)
                found = cp.empty_like(source)
                chebff_spinor._filter_merged(
                    cp, operator, source, found, slice(0, width), degrees, center, half_span, sigma_one, entering,
                    produced, 64,
                )
                scale = float(cp.max(cp.abs(expected)))
                self.assertLess(float(cp.max(cp.abs(found - expected))), 1.0e-12 * scale)


if __name__ == "__main__":
    unittest.main()
