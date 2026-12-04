"""LDA+U on the ranks of the MPI full-SCF runner (SCF/hubbard_mpi.py): the protocol on the CPU with toy sectors."""

from concurrent.futures import ThreadPoolExecutor
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.acceleration.experimental.mpi_scf import MPISCFError, MPISectorContext, MPISymmetryDensityBuilder
from parsec_python.acceleration.SCF import hubbard_mpi
from parsec_python.acceleration.SCF.hubbard_mpi import HubbardService, MPIDeviceHubbard, channel_selection
from parsec_python.acceleration.tests.test_mpi_domain import _Comm, _World
from parsec_python.acceleration.tests.test_mpi_scf import _PrivateState, _make_solver

ATOMS = 2


class _FakeHubbard:
    """Stands for DeviceHubbard on the host: fixed projector columns per sector, the products of its basis."""

    def __init__(self, rank):
        self.rank = rank
        self.atom_count = ATOMS
        self.orbits = None
        self.average = None
        self.occupation_seconds = 0.0
        self.bind_seconds = 0.0
        self.projectors = SimpleNamespace(atom_count=ATOMS, atom_indices=(0, 2), hubbard_u=np.full(ATOMS, 0.3),
                                          hubbard_j=np.zeros(ATOMS))
        rng = np.random.default_rng(7)
        self.columns = {sector: rng.standard_normal((rows, 5 * ATOMS)) for sector, rows in enumerate((8, 5, 4, 4))}
        self.slopes = {sector: rng.standard_normal((3, rows, 5 * ATOMS)) for sector, rows in enumerate((8, 5, 4, 4))}
        self.bound = []
        self.dropped = 0
        self.products = []

    def _left_atoms(self, kind):
        return ATOMS

    def bind(self, potentials):
        self.bound.append(None if potentials is None else np.array(potentials, copy=True))

    def _drop_gradients(self):
        self.dropped += 1

    def _products(self, key, vectors, weights, record, gradients, left_kind):
        self.products.append(int(key))
        weights = np.asarray(weights, dtype=np.float64)
        vectors = np.asarray(vectors, dtype=np.float64)[:, : weights.size]
        overlaps = (self.columns[key].T @ vectors).reshape(ATOMS, 5, -1)
        occupation = np.einsum("amn,n,akn->amk", overlaps, weights, overlaps)
        slopes = np.zeros((3,) + occupation.shape)
        if gradients is not None:
            for axis in range(3):
                slope = (self.slopes[key][axis].T @ vectors).reshape(ATOMS, 5, -1)
                slopes[axis] = np.einsum("amn,n,akn->amk", slope, weights, overlaps)
        return occupation, slopes


def _subspace(state):
    return SimpleNamespace(vectors=state.vectors, handover=None)


class HubbardProtocolTests(unittest.TestCase):
    def run_ranks(self, size, root_action):
        world = _World(size)
        devices = {}

        def rank_main(rank):
            context = MPISectorContext(_Comm(world, rank))
            solver, builder = _make_solver(context)
            device = devices[rank] = _FakeHubbard(rank)
            context.hubbard_service = HubbardService(device, lambda: None)
            if rank:
                context.worker_loop(solver, builder)
                return None
            try:
                return root_action(solver, MPIDeviceHubbard(device, context, solver),
                                   MPISymmetryDensityBuilder(builder, context, solver))
            finally:
                context.stop_workers()

        with patch.object(_PrivateState, "subspace", property(_subspace), create=True), \
                patch.object(HubbardService, "_gradients", lambda self: "gradients"), \
                ThreadPoolExecutor(max_workers=size) as pool:
            futures = [pool.submit(rank_main, rank) for rank in range(size)]
            results = [future.result(timeout=25) for future in futures]
        return results[0], devices

    def test_the_ranks_bind_sum_and_force_as_one_process(self):
        occupations = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
        found = {}
        for size in (1, 2, 4):
            def root_action(solver, hubbard, builder):
                first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
                hubbard.bind(np.full((ATOMS, 5, 5), 0.25))
                hubbard.bind(None)
                matrices = hubbard.occupation_matrices(first.vectors, occupations)
                # (the density command releases the results of the solve; the matrices read the saved subspaces)
                builder(first.vectors, occupations, 0.25)
                again = hubbard.occupation_matrices(first.vectors, occupations)
                result = SimpleNamespace(wavefunctions=first.vectors, occupations=occupations, spin=None)
                forces = hubbard.forces(SimpleNamespace(atoms=(None, None, None)), result)
                return matrices, again, forces

            (matrices, again, forces), devices = self.run_ranks(size, root_action)
            found[size] = (matrices, forces)
            np.testing.assert_array_equal(matrices, again)
            self.assertGreater(float(np.abs(matrices).max()), 0.1)
            self.assertEqual(forces.shape, (3, 3))
            np.testing.assert_array_equal(forces[1], 0.0)
            for rank, device in devices.items():
                # every rank wrote both coefficient sets, in order
                self.assertEqual(len(device.bound), 2)
                np.testing.assert_array_equal(device.bound[0], 0.25)
                self.assertIsNone(device.bound[1])
                # its own sectors alone, the gradients released after the forces
                self.assertTrue(set(device.products) <= set(range(4)))
                self.assertEqual(device.dropped, 1)
            owned = sorted(sector for device in devices.values() for sector in set(device.products))
            self.assertEqual(owned, sorted(set(owned)))
        for size in (2, 4):
            np.testing.assert_allclose(found[size][0], found[1][0], rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(found[size][1], found[1][1], rtol=0.0, atol=1.0e-13)

    def test_the_two_spin_channels_read_the_sectors_of_their_own_channel(self):
        import contextlib
        from dataclasses import replace as replaced

        from parsec_python.acceleration.Eigensolvers import symmetry as symmetry_module
        from parsec_python.acceleration.tests.test_mpi_scf import _ToySector

        class _ShiftedSector(_ToySector):
            # the sectors of the down channel hold other vectors (rows rolled by one)
            def solve(self, count, settings):
                result = super().solve(count, settings)
                vectors = np.roll(np.asarray(result.vectors), 1, axis=0)
                self.device_state.vectors = vectors
                return replaced(result, vectors=vectors)

        fake = SimpleNamespace(cuda=SimpleNamespace(Device=lambda index: contextlib.nullcontext()))
        up_weights = np.array([1.0, 1.0, 0.6, 0.2, 0.0])
        down_weights = np.array([1.0, 0.8, 0.5, 0.0, 0.0])
        found = {}
        for size in (1, 2, 4):
            world = _World(size)

            def rank_main(rank):
                context = MPISectorContext(_Comm(world, rank))
                solver, builder = _make_solver(context)
                solver._new_sector_solver = lambda sector: _ShiftedSector(
                    sector, solver.decomposition.sector_size(sector))
                device = _FakeHubbard(rank)
                context.hubbard_service = HubbardService(device, lambda: None)
                if rank:
                    context.worker_loop(solver, builder)
                    return None
                try:
                    hubbard = MPIDeviceHubbard(device, context, solver)
                    channels = [solver.for_spin_channel(index) for index in range(2)]
                    settings = EigvalSettings(safety_buffer=1)
                    up = channels[0](solver.full_operator, 5, settings=settings)
                    down = channels[1](solver.full_operator, 5, settings=settings)
                    self.assertEqual((up.vectors.spin_channel, down.vectors.spin_channel), (0, 1))
                    terms = hubbard.terms([up.vectors, down.vectors], [up_weights, down_weights])
                    alike = hubbard.terms([up.vectors, down.vectors], [up_weights, up_weights])
                    result = SimpleNamespace(spin=[SimpleNamespace(wavefunctions=up.vectors, occupations=up_weights),
                                                   SimpleNamespace(wavefunctions=down.vectors,
                                                                   occupations=down_weights)])
                    forces = hubbard.forces(SimpleNamespace(atoms=(None, None, None)), result)
                    return np.asarray(terms.occupations), np.asarray(alike.occupations), forces
                finally:
                    context.stop_workers()

            with patch.object(_PrivateState, "subspace", property(_subspace), create=True), \
                    patch.object(symmetry_module, "require_cupy", lambda: (fake, None)), \
                    patch.object(HubbardService, "_gradients", lambda self: "gradients"), \
                    ThreadPoolExecutor(max_workers=size) as pool:
                futures = [pool.submit(rank_main, rank) for rank in range(size)]
                found[size] = [future.result(timeout=25) for future in futures][0]
            occupations, alike, _forces = found[size]
            # the same weights in both channels: the matrices of the two channels differ (their own vectors)
            self.assertGreater(float(np.abs(alike[0] - alike[1]).max()), 1.0e-3)
        for size in (2, 4):
            for index in range(3):
                np.testing.assert_allclose(found[size][index], found[1][index], rtol=0.0, atol=1.0e-13)

    def test_a_failure_of_one_rank_stops_every_rank(self):
        world = _World(2)

        def rank_main(rank):
            context = MPISectorContext(_Comm(world, rank))
            solver, builder = _make_solver(context)
            device = _FakeHubbard(rank)
            if rank == 1:
                def fail(*arguments):
                    raise MemoryError("injected LDA+U failure")
                device._products = fail
            context.hubbard_service = HubbardService(device, lambda: None)
            with self.assertRaisesRegex(MPISCFError, "injected LDA\\+U failure"):
                if rank:
                    context.worker_loop(solver, builder)
                else:
                    first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
                    MPIDeviceHubbard(device, context, solver).occupation_matrices(
                        first.vectors, np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
            self.assertTrue(context.failed)

        with patch.object(_PrivateState, "subspace", property(_subspace), create=True), \
                ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(rank_main, rank) for rank in range(2)]:
                future.result(timeout=25)

    def test_a_rank_without_the_service_names_it(self):
        world = _World(1)
        context = MPISectorContext(_Comm(world, 0))
        solver, _builder = _make_solver(context)
        with self.assertRaisesRegex(MPISCFError, "no LDA\\+U service"):
            context.execute(solver, "hubbard_bind", None)


class SelectionTests(unittest.TestCase):
    def test_weighted_partners_are_counted_per_solved_state(self):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetryOrbitals

        orbitals = CuPySymmetryOrbitals(
            scaled_wedge_vectors=None, representations=np.array([0, 1, 0], dtype=np.int32),
            full_to_wedge=np.arange(4), device_full_to_wedge=None, phases=None, full_size=4,
            representation_columns=np.array([0, 0, 1], dtype=np.int32), sector_vectors=(None, None),
            state_weights=np.array([1, 2, 1]),
        )
        channel, representations, columns, occupations = channel_selection(
            orbitals, np.array([1.0, 0.5, 0.5, 0.25]), None)
        self.assertIsNone(channel)
        np.testing.assert_array_equal(representations, [0, 1, 0])
        np.testing.assert_array_equal(columns, [0, 0, 1])
        np.testing.assert_array_equal(occupations, [1.0, 1.0, 0.25])
        with self.assertRaises(TypeError):
            channel_selection(np.zeros((4, 3)), np.ones(3), None)


class SwitchTests(unittest.TestCase):
    def test_values(self):
        for value, expected in (("", "auto"), ("auto", "auto"), ("off", "off"), ("0", "off")):
            with patch.dict(os.environ, {hubbard_mpi.SWITCH: value}):
                self.assertEqual(hubbard_mpi.mpi_ldau_setting(), expected)
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "on"}):
            with self.assertRaises(ValueError):
                hubbard_mpi.mpi_ldau_setting()

    def test_off_keeps_the_refusal_of_the_ranks(self):
        from parsec_python.acceleration.driver import _refuse_corrections

        problem = SimpleNamespace(pseudopotentials={"Ag": SimpleNamespace(has_hubbard=True, hubbard_j=0.0)},
                                  grid=SimpleNamespace(periodicity=3))
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "off"}):
            with self.assertRaises(NotImplementedError) as raised:
                _refuse_corrections(problem, is_periodic=False, mpi_context=object())
            # (the message of before, word for word)
            self.assertEqual(str(raised.exception), "LDA+U is not implemented for the MPI SCF of several ranks; run it "
                                                    "in one process (--serial-control)")
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "auto"}):
            _refuse_corrections(problem, is_periodic=False, mpi_context=object())
            # (one process as before, and J != 0 refused on the ranks too)
            _refuse_corrections(problem, is_periodic=False, mpi_context=None)
            problem.pseudopotentials["Ag"].hubbard_j = 0.1
            with self.assertRaisesRegex(NotImplementedError, "ldaplusu_j"):
                _refuse_corrections(problem, is_periodic=False, mpi_context=object())

    def test_the_ranks_take_ldau_of_a_cell_under_auto(self):
        from parsec_python.acceleration.SCF.gamma_features import LDAU_SWITCH, correction_refusal

        problem = SimpleNamespace(
            scf=SimpleNamespace(is_hybrid=False, spin_polarized=False, van_der_waals=False),
            pseudopotentials={"Ag": SimpleNamespace(has_hubbard=True, hubbard_j=0.0)},
        )
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "auto", LDAU_SWITCH: "auto"}):
            self.assertIsNone(correction_refusal(problem, features=False, ranks=True))
            self.assertEqual(correction_refusal(problem, features=False), "LDA+U")
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "off"}):
            self.assertEqual(correction_refusal(problem, features=False, ranks=True), "LDA+U")
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "auto", LDAU_SWITCH: "off"}):
            self.assertEqual(correction_refusal(problem, features=False, ranks=True), "LDA+U")
        problem.scf.spin_polarized = True
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "auto", LDAU_SWITCH: "auto",
                                     "PARSEC_LDAU_SPIN_SECTORS": "off"}):
            self.assertEqual(correction_refusal(problem, features=False, ranks=True), "LDA+U")
        with patch.dict(os.environ, {hubbard_mpi.SWITCH: "auto", LDAU_SWITCH: "auto",
                                     "PARSEC_LDAU_SPIN_SECTORS": "auto"}):
            self.assertIsNone(correction_refusal(problem, features=False, ranks=True))


if __name__ == "__main__":
    unittest.main()
