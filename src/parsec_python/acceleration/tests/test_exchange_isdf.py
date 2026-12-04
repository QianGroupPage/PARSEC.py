"""Interpolative separable density fitting of the exact exchange (``Hamiltonian/exchange_isdf.py``, opt-in).

The interpolation of the pair densities through ``N`` points is exact where ``N`` reaches the rank of the pairs (of
each product character, in the coset form of the parity path), and its error falls with ``N`` otherwise.  The device
cases compare ``W = V_x Psi`` and ``E_x`` with the pair solves of :mod:`.exchange_device` on the random sector
orbitals of :mod:`.test_exchange_parity` (the parity classes of D2, D2h, C2v and Cs, the full grid of
``PARSEC_CUPY_EXCHANGE_PARITY=off``, one full-grid block, every device), the decision of a channel whose points
would not be fewer than its pairs (the exact build), and a Fock loop of two H2 molecules.  The host cases check the
K-means, the pseudo-inverse and the fit with NumPy on Gaussian orbitals and a dense kernel.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.acceleration.Hamiltonian import exchange_isdf as isdf


def replace_error(record, error: float):
    from dataclasses import replace

    return replace(record, estimated_error=float(error))


def _gaussian_orbitals(seed: int = 1):
    rng = np.random.default_rng(seed)
    axis = np.linspace(-3.0, 3.0, 12)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    centres = rng.uniform(-1.5, 1.5, size=(10, 3))
    raw = np.exp(-0.8 * ((grid[:, None, :] - centres[None]) ** 2).sum(-1)) * (1.0 + 0.3 * grid[:, :1])
    orbitals, _ = np.linalg.qr(raw)
    distance = np.sqrt(((grid[:, None, :] - grid[None]) ** 2).sum(-1))
    kernel = np.exp(-0.5 * distance) / np.maximum(distance, 0.25)
    return grid, orbitals, kernel


def _host_case(points: int, occupied: int = 6):
    grid, q, kernel = _gaussian_orbitals()
    f = np.ones(occupied)
    f[-1] = 0.5
    exact = np.zeros_like(q)
    for j in range(q.shape[1]):
        for i in range(occupied):
            exact[:, j] -= f[i] * q[:, i] * (kernel @ (q[:, i] * q[:, j]))
    weights = ((q[:, :occupied] ** 2) @ f) * (q**2).sum(1)
    rows = np.flatnonzero(isdf.candidate_mask(weights))
    chosen, _ = isdf.kmeans_points(np, grid[rows], weights[rows], points)
    at = rows[chosen]
    data = isdf.FitBlocks([np.ascontiguousarray(q)], [np.arange(occupied)], [f])
    data.at_points = [q[at]]
    pairs = [((0,), (0,))]
    inverse, _kept = isdf.pseudo_inverse(np, isdf.fit_gram(np, data, pairs))
    zeta = isdf.fit_slice(np, data, pairs, inverse, slice(0, at.size), 400, q.shape[0])
    applied = [np.zeros_like(q)]
    isdf.accumulate_slice(np, data, pairs, kernel @ zeta, slice(0, at.size), 400, q.shape[0], applied)
    return exact, applied[0]


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        for raw, expected in (("", None), ("off", None), ("OFF", None), ("on", isdf.DEFAULT_RANK), ("12", 12.0),
                              ("2.5", 2.5)):
            with mock.patch.dict(os.environ, {isdf.ISDF_SETTING: raw}):
                self.assertEqual(isdf.fock_isdf_setting(), expected, raw)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(isdf.ISDF_SETTING, None)
            self.assertIsNone(isdf.fock_isdf_setting())
        for raw in ("0", "-3", "nan", "inf", "yes", "auto"):
            with mock.patch.dict(os.environ, {isdf.ISDF_SETTING: raw}):
                with self.assertRaisesRegex(ValueError, isdf.ISDF_SETTING):
                    isdf.fock_isdf_setting()

    def test_routes_without_the_interpolation_refuse_it(self) -> None:
        from pathlib import Path
        import shutil
        import tempfile

        from parsec_python.acceleration.SCF.hybrid_mpi import mpi_device_exchange_for
        from parsec_python.acceleration.tests.test_hybrid_device import BASE, H2, HYDROGEN
        from parsec_python.Input import parse_parsec_input
        from parsec_python.SCF import prepare_single_point, run_scf

        # the exchange of several MPI ranks: on every rank, before the SCF
        with mock.patch.dict(os.environ, {isdf.ISDF_SETTING: "8"}):
            with self.assertRaisesRegex(NotImplementedError, isdf.ISDF_SETTING):
                mpi_device_exchange_for(None, None, object(), None)
        # the Fock loop of the host engine, before its start
        directory = Path(tempfile.mkdtemp(prefix="parsec_isdf_"))
        try:
            shutil.copy(HYDROGEN, directory / "H_POTRE.DAT")
            path = directory / "parsec.in"
            path.write_text(BASE.format(states=3, atoms=H2, functional="pbe0", extra="", species=""))
            problem = parse_parsec_input(path).problem
            system = prepare_single_point(problem)
            with mock.patch.dict(os.environ, {isdf.ISDF_SETTING: "on"}):
                with self.assertRaisesRegex(NotImplementedError, isdf.ISDF_SETTING):
                    run_scf(system)
            with mock.patch.dict(os.environ, {isdf.ISDF_SETTING: "many"}):
                with self.assertRaisesRegex(ValueError, isdf.ISDF_SETTING):
                    run_scf(system)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class MemoryPlanTests(unittest.TestCase):
    def test_the_plan_and_the_refusal(self) -> None:
        from parsec_python.acceleration.Hamiltonian import exchange_device

        small = isdf.isdf_planned_bytes(full_size=10**6, rows=250000, group_order=4, states=500, rank=8.0,
                                        weighted=False)
        larger = isdf.isdf_planned_bytes(full_size=10**6, rows=250000, group_order=4, states=500, rank=16.0,
                                         weighted=True)
        full = isdf.isdf_planned_bytes(full_size=10**6, rows=None, group_order=1, states=500, rank=8.0, weighted=False)
        self.assertGreater(small, 8 * 250000 * 1000)
        self.assertGreater(larger, small)
        self.assertGreater(full, small)
        # (the rows of the plan: the coset rows of the parity classes; the full grid for a periodic cell, without
        # parity classes, or with a group beyond the diagonal reflections)
        parity = {"cosets": 2, "octant_points": 1000}
        self.assertEqual(isdf.planned_layout(parity, periodic=False), (2000, 4))
        self.assertEqual(isdf.planned_layout(parity, periodic=True), (None, 1))
        self.assertEqual(isdf.planned_layout(None, periodic=False), (None, 1))
        self.assertEqual(isdf.planned_layout({"cosets": 0, "octant_points": 1000}, periodic=False), (None, 1))
        with mock.patch.object(exchange_device, "_device_memory", lambda device: (2**34, 2**34)):
            isdf.require_isdf_memory({0: small, 1: small})
            # (the message names the share a build may take: 95 % of 16 GiB)
            with self.assertRaisesRegex(MemoryError, r"PARSEC_FOCK_ISDF.* on device 1 .*95 % of its 16\.0 GiB.*\(15\.2 GiB\)"):
                isdf.require_isdf_memory({0: small, 1: int(15.3 * 2**30)})

    def test_the_plan_of_the_pair_tiles(self) -> None:
        """Without pair tiles (PARSEC_FOCK_ISDF) the plan of the exchange keeps xi, the expansions and the solver's
        plans and work, and leaves out the two blocks and their W of a tile."""

        from parsec_python.acceleration.Hamiltonian import exchange_device

        common = dict(full_size=10**6, box_points=2 * 10**6, kernels=["coulomb"], sector_rows={0: 500000, 1: 500000},
                      sector_devices={0: 0, 1: 1}, devices=(0, 1), states=400, channels=1, batch_size=32)
        tiles = exchange_device.planned_exchange_bytes(**common)
        without = exchange_device.planned_exchange_bytes(**common, pair_tiles=False)
        for device in (0, 1):
            self.assertEqual(tiles[device] - without[device], 8 * 32 * exchange_device._TILE_ARRAYS * 10**6)
        parity = {"cosets": 2, "octant_points": 125000, "octant_box": 300000, "box_points": 2 * 10**6}
        tiles = exchange_device.planned_exchange_bytes(**common, parity=parity)
        without = exchange_device.planned_exchange_bytes(**common, parity=parity, pair_tiles=False)
        for device in (0, 1):
            self.assertEqual(tiles[device] - without[device], 8 * 4 * 250000 * 32)
            self.assertGreater(without[device], 8 * 500000 * 208)

    def test_a_negative_dexx_is_no_instability(self) -> None:
        """The instability test of an interpolated loop compares |dexx| (C459H204 at 12: dexx -4e-5, then 3e-5)."""

        from parsec_python.models import ExchangeLoopIteration
        from parsec_python.SCF.hybrid import fock_loop_diagnostics

        errors = [3.9e-2, 1.6e-3, -4.0e-5, 3.0e-5, 7.5e-6, -8.6e-7]
        records = [
            ExchangeLoopIteration(iteration=n + 1, functional="PBE0", fraction=0.25, exchange_energy=-1.0,
                                  total_energy=-10.0 - 1.0e-3 * n, estimated_error=error)
            for n, error in enumerate(errors)
        ]
        self.assertEqual(fock_loop_diagnostics(records, [])["instability"], 4)
        self.assertIsNone(fock_loop_diagnostics(records, [], absolute=True)["instability"])
        # (a rise of |dexx| is still one)
        rising = records[:3] + [replace_error(records[3], 5.0e-3)]
        self.assertEqual(fock_loop_diagnostics(rising, [], absolute=True)["instability"], 4)


class HostInterpolationTests(unittest.TestCase):
    def test_kmeans_is_fixed_and_spread(self) -> None:
        grid, q, _kernel = _gaussian_orbitals()
        weights = (q**2).sum(1) ** 2
        first, iterations = isdf.kmeans_points(np, grid, weights, 40)
        second, _ = isdf.kmeans_points(np, grid, weights, 40)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(iterations, 0)
        self.assertEqual(first.size, np.unique(first).size)
        self.assertLessEqual(first.size, 40)
        self.assertGreater(first.size, 30)
        everything, _ = isdf.kmeans_points(np, grid[:20], weights[:20], 40)
        np.testing.assert_array_equal(everything, np.arange(20))
        # started from the centroids of a structure before: the same points at once, and nearby ones for a weight
        # moved a little
        final: list = []
        isdf.kmeans_points(np, grid, weights, 40, centroids_out=final)
        again, steps = isdf.kmeans_points(np, grid, weights, 40, initial=final[0])
        np.testing.assert_array_equal(again, first)
        self.assertLessEqual(steps, 2)  # (the first assignment, then no change)
        moved, _ = isdf.kmeans_points(np, grid, weights * (1.0 + 1e-6 * grid[:, 0]), 40, initial=final[0])
        self.assertGreaterEqual(np.intersect1d(moved, first).size, first.size - 2)

    def test_candidates_pivots_and_inverses(self) -> None:
        weights = np.array([1.0, 1e-12, 0.5, 0.0, 1e-14])
        np.testing.assert_array_equal(isdf.candidate_mask(weights, tail=1e-11), [True, False, True, False, False])
        rng = np.random.default_rng(0)
        basis = rng.standard_normal((6, 3))
        gram = basis @ basis.T
        inverse, kept = isdf.pseudo_inverse(np, gram)
        self.assertEqual(kept, 3)
        np.testing.assert_allclose(gram @ inverse @ gram, gram, atol=1e-10)
        # three independent rows of very different scales are kept, their copies dropped
        rows = rng.standard_normal((3, 8)) * np.array([[1.0], [1e-4], [1e3]])
        stacked = np.vstack([rows, 2.0 * rows[1:2], rows[0:1] + 1e-14 * rows[2:3]])
        kept_points = isdf.pivoted_points(np, stacked @ stacked.T)
        self.assertEqual(kept_points.size, 3)
        self.assertIn(2, kept_points)
        full = rows @ rows.T
        inverse, rank = isdf.fit_inverse(np, full)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(inverse @ full, np.eye(3), atol=1e-8)
        # a singular matrix takes the pseudo-inverse
        inverse, rank = isdf.fit_inverse(np, stacked @ stacked.T)
        self.assertLess(rank, 5)

    def test_error_falls_and_vanishes_at_the_rank(self) -> None:
        errors = []
        for points in (12, 24, 36):
            exact, interpolated = _host_case(points)
            errors.append(float(np.abs(interpolated - exact).max() / np.abs(exact).max()))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        # 6 occupied of 10 orbitals: 21 + 24 pairs, all reached by 80 points
        exact, interpolated = _host_case(80)
        self.assertLess(float(np.abs(interpolated - exact).max() / np.abs(exact).max()), 1e-6)


def _device_count() -> int:
    if not cupy_available():
        return 0
    import cupy as cp

    return int(cp.cuda.runtime.getDeviceCount())


class _Parity:
    def __init__(self, value: str) -> None:
        self.patch = mock.patch.dict(os.environ, {"PARSEC_CUPY_EXCHANGE_PARITY": value})

    def __enter__(self):
        self.patch.start()

    def __exit__(self, *exc):
        self.patch.stop()


def _blocks(cp, orbitals, application):
    out = []
    for index, sector in enumerate(orbitals.sectors):
        with cp.cuda.Device(sector.device):
            out.append(cp.asnumpy(application.applied[index]))
    return out


@unittest.skipUnless(cupy_available(), "CuPy with a usable CUDA device is required")
class DeviceInterpolationTests(unittest.TestCase):
    def setUp(self) -> None:
        from parsec_python.Grid import build_cluster_grid
        from parsec_python.models import GridSettings

        self.grid = build_cluster_grid(GridSettings(spacing=0.5, radius=4.0, expansion_order=6))
        # W of every column against the pair solves: the fit of every column (PARSEC_FOCK_ISDF_ACE=all); the default
        # columns of the ACE: test_the_ace_of_the_occupied_and_the_lowest_empty_columns
        patch = mock.patch.dict(os.environ, {"PARSEC_FOCK_ISDF_ACE": "all"})
        patch.start()
        self.addCleanup(patch.stop)

    def exact(self, orbitals, solvers, devices=(0,)):
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.exchange_device import apply_device_exchange

        application = apply_device_exchange(orbitals, solvers, devices, columns="all")
        return application.energy, _blocks(cp, orbitals, application)

    def interpolated(self, orbitals, solvers, rank, devices=(0,), *, force=True, two_steps=False):
        import cupy as cp

        exchange = isdf.IsdfExchange(rank, self.grid.coordinates)
        patch = mock.patch.object(isdf, "_exact_pairs", lambda *args: 10**12) if force else None
        if patch is not None:
            patch.start()
        try:
            if two_steps:
                occupied = exchange.apply((0, 1), orbitals, solvers, devices, columns="occupied")
                application = exchange.apply((0, 1), orbitals, solvers, devices, columns="all", known=occupied)
                self.assertTrue(all(block is None for block in occupied.applied))
            else:
                application = exchange.apply((0, 1), orbitals, solvers, devices, columns="all")
        finally:
            if patch is not None:
                patch.stop()
        return exchange, application, application.energy, _blocks(cp, orbitals, application)

    def assert_close(self, reference, result, tolerance):
        (e0, w0), (e1, w1) = reference, result
        scale = max(float(np.abs(block).max()) for block in w0)
        self.assertAlmostEqual(e1, e0, delta=tolerance * abs(e0))
        for a, b in zip(w0, w1):
            self.assertLess(float(np.abs(a - b).max()), tolerance * scale)

    def test_parity_classes_reach_the_pairs(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel

        coulomb = (("coulomb", 1.0, None),)
        for molecule in ("D2h", "D2", "C2v", "Cs"):
            with self.subTest(molecule=molecule):
                orbitals, _ = sector_channel(self.grid, molecule)
                solvers = DevicePairSolvers(self.grid, coulomb, 6, 4)
                reference = self.exact(orbitals, solvers)
                exchange, application, energy, blocks = self.interpolated(orbitals, solvers, 40.0)
                layout = isdf.channel_layout(orbitals, solvers)
                self.assertEqual(layout.kind, "parity")
                self.assertEqual(len(layout.fits), len(orbitals.sectors))
                points = exchange.channels[(0, 1)]
                self.assertFalse(points.exact)
                self.assertLessEqual(points.total, points.requested)
                # (exact to the pivot tolerance of the kept points, PIVOT_TOLERANCE)
                self.assert_close(reference, (energy, blocks), 1e-5)
                # fewer points: an error, larger with fewer
                errors = []
                for rank in (1.0, 3.0):
                    _, _, energy, blocks = self.interpolated(orbitals, solvers, rank)
                    errors.append(abs(energy - reference[0]))
                self.assertGreater(errors[0], errors[1])

    def test_full_grid_paths_and_kernels(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers, _pooled_orbitals
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel
        import cupy as cp

        orbitals, _ = sector_channel(self.grid, "D2")
        for terms in ((("coulomb", 1.0, None),), (("erfc", 1.0, 0.11),), (("coulomb", 0.19, None), ("erf", 0.46, 0.33))):
            with self.subTest(terms=terms):
                solvers = DevicePairSolvers(self.grid, terms, 6, 4)
                with _Parity("off"):
                    reference = self.exact(orbitals, solvers)
                    self.assertEqual(isdf.channel_layout(orbitals, solvers).kind, "full")
                    _, _, energy, blocks = self.interpolated(orbitals, solvers, 40.0)
                self.assert_close(reference, (energy, blocks), 1e-5)
        solvers = DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, 4)
        with cp.cuda.Device(0):
            whole = _pooled_orbitals(cp, orbitals, 0)
        reference = self.exact(whole, solvers)
        _, _, energy, blocks = self.interpolated(whole, solvers, 40.0, two_steps=True)
        self.assert_close(reference, (energy, blocks), 1e-5)

    def test_weighted_sectors_and_their_images(self) -> None:
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers
        from parsec_python.acceleration.tests.test_hybrid_weighted_device import WeightedExchangeDeviceTests

        for shift in (0.5, 0.0):
            with self.subTest(shift=shift):
                grid, weighted, _plain, _full, _occupied = WeightedExchangeDeviceTests()._channels(cp, "Td", shift)
                self.assertTrue(weighted.images)
                solvers = DevicePairSolvers(grid, (("coulomb", 1.0, None),), 6, 4)
                self.grid = grid
                for parity in ("auto", "off"):
                    with _Parity(parity):
                        reference = self.exact(weighted, solvers)
                        exchange, _application, energy, blocks = self.interpolated(weighted, solvers, 40.0)
                        layout = isdf.channel_layout(weighted, solvers)
                        self.assertEqual(layout.kind, "parity" if parity == "auto" else "full")
                        self.assert_close(reference, (energy, blocks), 1e-5)
                        self.assertLessEqual(exchange.channels[(0, 1)].total, exchange.channels[(0, 1)].requested)

    def test_translation_classes_of_a_cell(self) -> None:
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian import exchange_translations as translations
        from parsec_python.acceleration.tests.test_exchange_translations import _cell, _device_channel, _device_solver

        for repeats, points, kind in (((2, 2, 2), 16, "diamond"), ((1, 1, 1), 16, "bcc")):
            with self.subTest(repeats=repeats, kind=kind):
                grid, _reduction, decomposition = _cell(repeats, points, kind=kind)
                orbitals = _device_channel(grid, decomposition, states_per_sector=(5, 3, 0, 4), occupied_fraction=0.6,
                                           devices=(0,))
                solvers = _device_solver(grid, 4)
                self.grid = grid
                for setting, kind_of in (("auto", "translations"), ("off", "full")):
                    with mock.patch.dict(os.environ, {translations.SETTING: setting}):
                        reference = self.exact(orbitals, solvers)
                        self.assertEqual(isdf.channel_layout(orbitals, solvers).kind, kind_of)
                        _, _, energy, blocks = self.interpolated(orbitals, solvers, 40.0)
                    self.assert_close(reference, (energy, blocks), 1e-5)

    def test_the_ace_gives_the_energy_back(self) -> None:
        # W symmetrized in the span of the orbitals: the ACE of an interpolated W gives E_x of its own orbitals back
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers, compress_device_exchange
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel

        import cupy as cp

        orbitals, _ = sector_channel(self.grid, "D2", states=24, occupied=8)
        # (orthonormal columns per sector, as the eigensolvers hand them; the random ones are only normalized)
        for sector in orbitals.sectors:
            with cp.cuda.Device(sector.device):
                basis, _ = cp.linalg.qr(sector.vectors)
                sector.vectors = cp.ascontiguousarray(basis)
        solvers = DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, 4)
        for rank in (1.0, 2.0, 6.0):
            with self.subTest(rank=rank):
                exchange, application, energy, _ = self.interpolated(orbitals, solvers, rank)
                operator = compress_device_exchange(application, fraction=0.25)
                self.assertLess(operator.asymmetry, 1e-12)
                self.assertAlmostEqual(
                    operator.band_energy(orbitals, scaled=False), 2.0 * energy, delta=1e-11 * abs(energy)
                )

    def test_the_ace_of_the_occupied_and_the_lowest_empty_columns(self) -> None:
        """``PARSEC_FOCK_ISDF_ACE=auto`` (the default): the fit and the ACE take the occupied states and the lowest
        empty ones of each sector; with points enough their W is that of the pair solves, the ACE has their columns
        and gives E_x of its orbitals back, and applies V_x to an occupied orbital exactly; ``all`` every column."""

        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers, compress_device_exchange
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel
        from parsec_python.V_xc.exact_exchange import ISDF_ACE_SETTING, isdf_ace_setting

        import cupy as cp

        with mock.patch.dict(os.environ, {ISDF_ACE_SETTING: "maybe"}), self.assertRaisesRegex(ValueError, ISDF_ACE_SETTING):
            isdf.fock_isdf_setting()
        with mock.patch.dict(os.environ, {ISDF_ACE_SETTING: ""}):
            self.assertEqual(isdf_ace_setting(), "auto")
        orbitals, _ = sector_channel(self.grid, "D2", states=24, occupied=8)
        for sector in orbitals.sectors:
            with cp.cuda.Device(sector.device):
                basis, _ = cp.linalg.qr(sector.vectors)
                sector.vectors = cp.ascontiguousarray(basis)
        solvers = DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, 4)
        reference_energy, reference = self.exact(orbitals, solvers)
        with mock.patch.dict(os.environ, {ISDF_ACE_SETTING: "auto"}):
            chosen = isdf.ace_positions(orbitals)
            exchange, application, energy, blocks = self.interpolated(orbitals, solvers, 40.0)
        partner = orbitals.partner_occupations()
        threshold = isdf.exchange_occupation_threshold()
        for index, sector in enumerate(orbitals.sectors):
            occupied = np.flatnonzero(partner[sector.states] > threshold)
            empty = np.setdiff1d(np.arange(sector.local.size), occupied)
            # every occupied state and the lowest empty one(s) of the sector, no more
            self.assertTrue(set(occupied.tolist()) <= set(chosen[index].tolist()))
            self.assertEqual(chosen[index].size - occupied.size, min(empty.size, max(1, int(np.ceil(0.02 * occupied.size)))))
            scale = float(np.abs(reference[index]).max())
            # (W holds the ACE columns only, in their order: one copy of them)
            self.assertEqual(blocks[index].shape, (reference[index].shape[0], chosen[index].size))
            np.testing.assert_allclose(blocks[index], reference[index][:, chosen[index]], atol=1e-5 * scale)
        self.assertAlmostEqual(energy, reference_energy, delta=1e-5 * abs(reference_energy))
        self.assertEqual(sorted(application.ace_positions), sorted(chosen))
        for index, positions in chosen.items():
            np.testing.assert_array_equal(application.ace_positions[index], positions)
        operator = compress_device_exchange(application, fraction=0.25)
        self.assertEqual(operator.rank, sum(int(item.size) for item in chosen.values()))
        self.assertLess(operator.asymmetry, 1e-12)
        self.assertAlmostEqual(operator.band_energy(orbitals, scaled=False), 2.0 * energy, delta=1e-11 * abs(energy))
        with mock.patch.dict(os.environ, {ISDF_ACE_SETTING: "all"}):
            self.assertIsNone(isdf.ace_positions(orbitals))

    def test_channel_without_fewer_solves_keeps_the_pairs(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel

        orbitals, _ = sector_channel(self.grid, "D2")
        solvers = DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, 4)
        energy0, blocks0 = self.exact(orbitals, solvers)
        exchange, application, energy, blocks = self.interpolated(orbitals, solvers, 40.0, force=False)
        self.assertTrue(exchange.channels[(0, 1)].exact)
        self.assertNotIsInstance(application, isdf.IsdfApplication)
        self.assertEqual(energy, energy0)
        for a, b in zip(blocks0, blocks):
            np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(_device_count() >= 2, "two or more CUDA devices are required")
    def test_every_device_gives_the_one_device_operator(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers
        from parsec_python.acceleration.tests.test_exchange_parity import sector_channel

        devices = tuple(range(min(4, _device_count())))
        for molecule, parity in (("D2", "auto"), ("D2", "off"), ("D2h", "auto")):
            with self.subTest(molecule=molecule, parity=parity), _Parity(parity):
                orbitals, _ = sector_channel(self.grid, molecule, devices=devices)
                solvers = DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, 4)
                _, _, e1, w1 = self.interpolated(orbitals, solvers, 6.0, devices=(devices[0],))
                _, _, e4, w4 = self.interpolated(orbitals, solvers, 6.0, devices=devices)
                self.assert_close((e1, w1), (e4, w4), 1e-11)
        # blocks of hundreds of MiB: the copies to the other devices take longer than the launch of the work that
        # reads them (a copy off the stream of that work gave other numbers, 2026-11-28)
        from parsec_python.Grid import build_cluster_grid
        from parsec_python.models import GridSettings

        grid = build_cluster_grid(GridSettings(spacing=0.25, radius=6.5, expansion_order=6))
        self.grid = grid
        orbitals, _ = sector_channel(grid, "D2", states=400, occupied=120, devices=devices)
        solvers = DevicePairSolvers(grid, (("coulomb", 1.0, None),), 6, 32)
        _, _, e1, w1 = self.interpolated(orbitals, solvers, 2.0, devices=(devices[0],))
        _, _, e4, w4 = self.interpolated(orbitals, solvers, 2.0, devices=devices)
        self.assert_close((e1, w1), (e4, w4), 1e-10)
        # devices without the memory of the copies take no part (the device of the blocks takes all)
        home = int(devices[0])
        with mock.patch.object(isdf, "_device_memory_of",
                               lambda device: (2**40, 2**40) if int(device) == home else (0, 2**40)):
            _, _, e0, w0 = self.interpolated(orbitals, solvers, 2.0, devices=devices)
            with mock.patch.object(isdf, "_device_memory_of", lambda device: (0, 2**40)):
                with self.assertRaisesRegex(MemoryError, isdf.ISDF_SETTING):
                    self.interpolated(orbitals, solvers, 2.0, devices=devices)
        self.assert_close((e1, w1), (e0, w0), 1e-10)


@unittest.skipUnless(cupy_available(), "CuPy with a usable CUDA device is required")
class IsdfFockLoopTests(unittest.TestCase):
    """The Fock loop of two H2 molecules with the interpolation against the pair solves."""

    def setUp(self) -> None:
        from parsec_python.acceleration.tests.test_hybrid_device import _Inputs

        self.inputs = _Inputs()
        self.inputs.setUp()

    def tearDown(self) -> None:
        self.inputs.tearDown()

    def run_loop(self, environment, symmetry="auto"):
        from parsec_python.acceleration.driver import prepare_single_point, run_scf

        atoms = "  -1.6 0.0 -0.70\n  -1.6 0.0 0.70\n  1.6 0.0 -0.70\n  1.6 0.0 0.70\n"
        problem = self.inputs.problem("pbe0", states=6, atoms=atoms)
        with mock.patch.dict(os.environ, environment):
            system = prepare_single_point(problem, backend="cupy", symmetry=symmetry)
            return run_scf(system)

    def test_loop_with_many_points_is_the_loop_of_the_pairs(self) -> None:
        for symmetry in ("auto", "off"):
            with self.subTest(symmetry=symmetry):
                reference = self.run_loop({isdf.ISDF_SETTING: "off"}, symmetry)
                with mock.patch.object(isdf, "_exact_pairs", lambda *args: 10**12):
                    result = self.run_loop({isdf.ISDF_SETTING: "40"}, symmetry)
                self.assertTrue(result.converged and result.exact_exchange.converged)
                self.assertIn("ISDF", result.exact_exchange.pair_solver)
                self.assertAlmostEqual(result.energies.total, reference.energies.total, delta=1e-6)
                self.assertAlmostEqual(
                    result.exact_exchange.exchange_energy, reference.exact_exchange.exchange_energy, delta=1e-6
                )
                # few points: converged, within the interpolation error
                with mock.patch.object(isdf, "_exact_pairs", lambda *args: 10**12):
                    coarse = self.run_loop({isdf.ISDF_SETTING: "3"}, symmetry)
                self.assertTrue(coarse.converged and coarse.exact_exchange.converged)
                self.assertLess(abs(coarse.energies.total - reference.energies.total), 5e-2)

    def test_off_is_the_default(self) -> None:
        unset = {key: value for key, value in os.environ.items() if key != isdf.ISDF_SETTING}
        with mock.patch.dict(os.environ, unset, clear=True):
            default = self.run_loop({})
        off = self.run_loop({isdf.ISDF_SETTING: "off"})
        self.assertEqual(default.energies.total, off.energies.total)
        self.assertNotIn("ISDF", off.exact_exchange.pair_solver)


if __name__ == "__main__":
    unittest.main()
