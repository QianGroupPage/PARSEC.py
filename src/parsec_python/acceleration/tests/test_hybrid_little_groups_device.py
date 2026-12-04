"""The little groups of a wedge's targets in the device exchange (``PARSEC_HYBRID_LITTLE_GROUPS``).

``apply_device_bloch_exchange`` with the little groups (``auto``) gives ``W`` and ``E_x`` of ``off`` and of the host
loop to round-off with fewer pair solves, on one device and on several, with the orbitals on the host or on the
devices, for every column, the occupied ones, and the others after them; where a density matrix breaks the operations
its sources need, the build is that of ``off``.  Random orbitals closed under the groups
(:func:`parsec_python.tests.unit.test_hybrid_little_groups.symmetric_set`).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np


def _cupy_available() -> bool:
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - no CUDA here
        return False


@unittest.skipUnless(_cupy_available(), "needs CuPy and a CUDA device")
class DeviceLittleGroupTests(unittest.TestCase):
    def builds(self, orbital_set, potentials, box, devices, value: str, on_devices: bool):
        import cupy as cp
        from dataclasses import replace

        import parsec_python.acceleration.Hamiltonian.bloch_exchange_device as module
        from parsec_python.acceleration.Hamiltonian.bloch_exchange_device import (
            DevicePeriodicBox,
            DevicePeriodicPairSolvers,
            apply_device_bloch_exchange,
            device_bloch_channel,
        )

        if on_devices:
            blocks = []
            for t, block in enumerate(orbital_set.orbitals):
                with cp.cuda.Device(devices[t % len(devices)]):
                    blocks.append(cp.asarray(block))
            orbital_set = replace(orbital_set, orbitals=tuple(blocks))
        with mock.patch.dict(os.environ, {"PARSEC_HYBRID_LITTLE_GROUPS": value}), mock.patch.object(
            module, "SMALL_BUILD_POINTS", 0.0 if len(devices) > 1 else module.SMALL_BUILD_POINTS
        ):
            solvers = DevicePeriodicPairSolvers(
                potentials.kernel, DevicePeriodicBox(box.shape, potentials.fft_shape, getattr(box, "flat", None)), 3
            )
            channel = device_bloch_channel(orbital_set, box.volume_element)
            occupied = apply_device_bloch_exchange(channel, solvers, devices, columns="occupied")
            occupied_energy = occupied.energy
            occupied_solves = occupied.pair_solves
            completed = apply_device_bloch_exchange(channel, solvers, devices, known=occupied)
            whole = apply_device_bloch_exchange(channel, solvers, devices, columns="all")
            return (
                [cp.asnumpy(block) for block in whole.applied],
                [cp.asnumpy(block) for block in completed.applied],
                whole.energy,
                whole.pair_solves,
                occupied_solves,
                occupied_energy,
            )

    def run_case(self, mesh: str, shift_block: bool = False, **options) -> None:
        import cupy as cp

        from parsec_python.SCF.hybrid import hybrid_definition
        from parsec_python.SCF.hybrid_periodic import periodic_pair_potentials
        from parsec_python.tests.unit.test_hybrid_image_pairs import _cube_wedge
        from parsec_python.tests.unit.test_hybrid_little_groups import symmetric_set
        from parsec_python.V_xc.bloch_exchange import apply_bloch_exchange

        system, k_points, weights, box, stars = _cube_wedge(mesh, shift_block)
        self.assertIsNotNone(stars.little_groups)
        orbital_set = symmetric_set(k_points, weights, box, stars, **options)
        potentials = periodic_pair_potentials(system, hybrid_definition(system.input.scf))
        with mock.patch.dict(os.environ, {"PARSEC_HYBRID_LITTLE_GROUPS": "off"}):
            host = apply_bloch_exchange(orbital_set, potentials, columns="all")
        scale = max(float(np.max(np.abs(block))) for block in host.applied)
        count = cp.cuda.runtime.getDeviceCount()
        for devices in ((0,), tuple(range(min(count, 3)))):
            for on_devices in (False, True):
                found = {value: self.builds(orbital_set, potentials, box, devices, value, on_devices)
                         for value in ("off", "auto")}
                for value in ("off", "auto"):
                    applied, completed, energy, _solves, _occupied, occupied_energy = found[value]
                    for a, b, c in zip(applied, completed, host.applied):
                        np.testing.assert_allclose(a, c, rtol=0.0, atol=1.0e-12 * scale)
                        np.testing.assert_allclose(b, c, rtol=0.0, atol=1.0e-12 * scale)
                    self.assertAlmostEqual(energy, host.energy, delta=1.0e-12 * abs(host.energy))
                    self.assertAlmostEqual(occupied_energy, host.energy, delta=1.0e-12 * abs(host.energy))
                if options.get("broken"):
                    # the sources turned would not be those of the mesh: every pair, as off (bit for bit on one device;
                    # on several the rows of the tiles arrive in the order of their threads)
                    self.assertEqual(found["auto"][3], found["off"][3])
                    for a, b in zip(found["auto"][0], found["off"][0]):
                        if len(devices) == 1:
                            np.testing.assert_array_equal(a, b)
                        else:
                            np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-14 * scale)
                else:
                    self.assertLess(found["auto"][3], found["off"][3], (devices, on_devices))
                    self.assertLess(found["auto"][4], found["off"][4], (devices, on_devices))

    def test_the_mesh_2x2x2(self) -> None:
        self.run_case("2 2 2")

    def test_the_mesh_2x2x2_with_a_cut_multiplet(self) -> None:
        self.run_case("2 2 2", cut=True)

    def test_the_mesh_3x3x3(self) -> None:
        self.run_case("3 3 3", cut=True)

    def test_the_mesh_4x4x4(self) -> None:
        self.run_case("4 4 4")

    def test_the_fortran_derived_routines(self) -> None:
        self.run_case("2 2 2", shift_block=True)

    def test_a_density_matrix_that_breaks_the_operations(self) -> None:
        self.run_case("2 2 2", broken=True)

    def test_the_groups_that_do_not_fit_the_device(self) -> None:
        # free memory between the build without the groups and with them: every source, the build of off, noted
        import cupy as cp

        import parsec_python.acceleration.Hamiltonian.bloch_exchange_device as module
        from parsec_python.acceleration.Hamiltonian.bloch_exchange_device import (
            DevicePeriodicBox,
            DevicePeriodicPairSolvers,
            apply_device_bloch_exchange,
            device_bloch_channel,
            planned_bloch_exchange_bytes,
        )
        from parsec_python.SCF.hybrid import hybrid_definition
        from parsec_python.SCF.hybrid_periodic import periodic_pair_potentials
        from parsec_python.tests.unit.test_hybrid_image_pairs import _cube_wedge
        from parsec_python.tests.unit.test_hybrid_little_groups import symmetric_set

        system, k_points, weights, box, stars = _cube_wedge("2 2 2")
        orbital_set = symmetric_set(k_points, weights, box, stars)
        potentials = periodic_pair_potentials(system, hybrid_definition(system.input.scf))
        solvers = DevicePeriodicPairSolvers(
            potentials.kernel, DevicePeriodicBox(box.shape, potentials.fft_shape, getattr(box, "flat", None)), 3
        )
        channel = device_bloch_channel(orbital_set, box.volume_element)
        states = [np.arange(np.asarray(values).size) for values in channel.occupations]
        occupied = tuple(tuple(int(v) for v in channel.occupied(rep)) for rep in range(channel.representatives))
        groups = module._device_little_groups(cp, channel, solvers, states, occupied, 0)
        self.assertTrue(groups.active)
        plain = planned_bloch_exchange_bytes(channel, solvers, (0,))[0]
        grouped = planned_bloch_exchange_bytes(channel, solvers, (0,), groups)[0]
        self.assertGreater(grouped, plain)
        pool = cp.get_default_memory_pool()
        real = cp.cuda.runtime.memGetInfo

        def between(*_args):
            # (what the pool holds free counts as free too: take it off)
            return ((plain + grouped) // 2 - int(pool.free_bytes()), real()[1])

        with mock.patch.object(cp.cuda.runtime, "memGetInfo", side_effect=between):
            tight = apply_device_bloch_exchange(channel, solvers, (0,), columns="all")
        self.assertEqual(tight.little_groups[0], 0)
        self.assertEqual(tight.little_groups[-1], "memory")
        with mock.patch.dict(os.environ, {"PARSEC_HYBRID_LITTLE_GROUPS": "off"}):
            off = apply_device_bloch_exchange(channel, solvers, (0,), columns="all")
        self.assertEqual(tight.pair_solves, off.pair_solves)
        for a, b in zip(tight.applied, off.applied):
            np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))
        # with the memory there, the groups
        roomy = apply_device_bloch_exchange(channel, solvers, (0,), columns="all")
        self.assertEqual(roomy.little_groups[0], channel.representatives)
        self.assertLess(roomy.pair_solves, off.pair_solves)


if __name__ == "__main__":
    unittest.main()
