"""The device spin-orbit term of fully relativistic UPF species (``V_LS = Phi M Phi^H``), NumPy as the array backend.

``DeviceBlochConverter`` (k-point and self-consistent cluster drivers) and ``CuPySpinorHamiltonian`` (the correctness
baseline) must apply the same operator as the host ``apply_spin_orbit``, alone and next to species of the PARSEC
form (``v_ion`` / ``v_so``).  The GPU runs the same code with CuPy arrays.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from parsec_python.acceleration.Hamiltonian.device_bloch import DeviceBlochConverter, NumpyArrayBackend
from parsec_python.Eigensolvers.perturbative_soc import build_spin_orbit_projectors
from parsec_python.Eigensolvers.projector_soc import AtomProjectorSpinOrbit
from parsec_python.Grid import build_cluster_grid
from parsec_python.Hamiltonian.kpoint_operator import KPointKohnShamHamiltonian
from parsec_python.Hamiltonian.kpoint_spinor_operator import KPointSpinorKohnShamHamiltonian
from parsec_python.Hamiltonian.spinor_operator import SpinorKohnShamHamiltonian, apply_spin_orbit
from parsec_python.models import Atom, GridSettings, SpeciesPotential
from parsec_python.tests.unit.test_hamiltonian_fast_paths import _PeriodicFixture, _random_spinor
from parsec_python.tests.unit.test_upf import _upf_text
from parsec_python.V_ion import build_nonlocal_projectors, load_pseudopotentials


def _cupy_usable() -> bool:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available

        return bool(cupy_available())
    except Exception:  # pragma: no cover
        return False


class DeviceProjectorSpinOrbitTests(_PeriodicFixture):
    # the array backend of the converter: the GPU class below overrides it
    @staticmethod
    def make_backend():
        return NumpyArrayBackend()

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._directory = tempfile.TemporaryDirectory()
        path = Path(cls._directory.name) / "Xx.upf"
        path.write_text(_upf_text(spin_orbit=True, element="Xx", j_split=0.4), encoding="utf-8")
        cls.fr_specs = {
            "Xx": SpeciesPotential(
                path, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True
            )
        }
        cls.fr_pots = load_pseudopotentials(cls.fr_specs, xc_functional="pbe")
        box = float(cls.cell.lattice_vectors[0, 0])
        cls.fr_atoms = [Atom("Xx", [0.3 * box, 0.5 * box, 0.5 * box]), Atom("Xx", [0.6 * box, 0.55 * box, 0.45 * box])]
        cls.fr_soc = tuple(
            build_spin_orbit_projectors(
                cls.grid, cls.fr_atoms, cls.fr_pots, cls.fr_specs, cls.cell.lattice_vectors,
                k_point=cls.k_point, include_projector_potentials=True,
            )
        )
        # one list of both kinds, an atom of each species interleaved
        atoms = [cls.atoms[0], cls.fr_atoms[0], cls.atoms[1], cls.fr_atoms[1]]
        pots = {**cls.pots, **cls.fr_pots}
        specs = {**cls.specs, **cls.fr_specs}
        cls.mixed_soc = tuple(
            build_spin_orbit_projectors(
                cls.grid, atoms, pots, specs, cls.cell.lattice_vectors,
                k_point=cls.k_point, include_projector_potentials=True,
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def setUp(self) -> None:
        self.backend = self.make_backend()
        self.converter = DeviceBlochConverter(self.backend)
        self.scalar = KPointKohnShamHamiltonian(
            self.laplacian, self.gradient, self.potential, self.nonlocal_k, self.k_point
        )
        rng = np.random.default_rng(2)
        self.field = 0.2 * rng.normal(size=(3, self.grid.size))
        self.delta = 0.1 * rng.normal(size=self.grid.size)

    def test_the_lists_hold_what_is_meant(self) -> None:
        self.assertTrue(all(isinstance(atom, AtomProjectorSpinOrbit) for atom in self.fr_soc))
        kinds = [isinstance(atom, AtomProjectorSpinOrbit) for atom in self.mixed_soc]
        self.assertEqual(sorted(kinds), [False, False, True, True])

    def test_the_device_operator_matches_the_host_k_point(self) -> None:
        spinor = _random_spinor(self.grid.size, 4, seed=3)
        for name, soc, extra in (
            ("projector form", self.fr_soc, {}),
            ("projector form + field", self.fr_soc, dict(xc_field=self.field)),
            ("projector form + delta", self.fr_soc, dict(xc_delta=self.delta)),
            ("mixed", self.mixed_soc, {}),
            ("mixed + field", self.mixed_soc, dict(xc_field=self.field)),
        ):
            with self.subTest(name):
                host = KPointSpinorKohnShamHamiltonian(self.scalar, soc, **extra)
                device = self.converter.operator(host)
                reference = host.apply(spinor)
                bare = KPointSpinorKohnShamHamiltonian(self.scalar, (), **extra).apply(spinor)
                self.assertGreater(np.abs(reference - bare).max(), 1e-3)  # the term acts
                np.testing.assert_allclose(device.matmat(spinor), reference, atol=1e-10)
                np.testing.assert_allclose(device.matmat(spinor[:, 0]), reference[:, 0], atol=1e-10)

    def test_the_device_term_alone_is_the_host_apply_spin_orbit(self) -> None:
        spinor = _random_spinor(self.grid.size, 3, seed=11)
        for soc in (self.fr_soc, self.mixed_soc):
            host = KPointSpinorKohnShamHamiltonian(self.scalar, soc)
            device = self.converter.operator(host)
            term = self.backend.asnumpy(device._spin_orbit(self.backend.asarray(spinor)))
            np.testing.assert_allclose(term, apply_spin_orbit(soc, spinor), atol=1e-11)

    def test_the_device_operator_is_hermitian(self) -> None:
        host = KPointSpinorKohnShamHamiltonian(self.scalar, self.mixed_soc, xc_field=self.field)
        device = self.converter.operator(host)
        a, b = _random_spinor(self.grid.size, 2, seed=1), _random_spinor(self.grid.size, 2, seed=2)
        np.testing.assert_allclose(
            a.conj().T @ device.matmat(b), (b.conj().T @ device.matmat(a)).conj().T, atol=1e-8
        )

    def test_the_static_matrices_are_uploaded_once(self) -> None:
        host = KPointSpinorKohnShamHamiltonian(self.scalar, self.mixed_soc)
        first = self.converter.operator(host).soc
        again = self.converter.operator(KPointSpinorKohnShamHamiltonian(self.scalar, self.mixed_soc)).soc
        self.assertIs(first, again)


@unittest.skipUnless(_cupy_usable(), "CuPy with a usable CUDA device is required")
class CupyProjectorSpinOrbitTests(DeviceProjectorSpinOrbitTests):
    """The same operator on a CUDA device (cuSPARSE products, complex coefficients)."""

    @staticmethod
    def make_backend():
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.device_bloch import CupyArrayBackend

        return CupyArrayBackend(int(cp.cuda.Device().id))


class IsolatedDeviceProjectorSpinOrbitTests(unittest.TestCase):
    """A cluster: the spinor Hamiltonian of an isolated system, on the device operator and ``CuPySpinorHamiltonian``'s algebra."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        path = Path(cls._directory.name) / "Xx.upf"
        path.write_text(_upf_text(spin_orbit=True, element="Xx", j_split=0.4), encoding="utf-8")
        cls.specs = {
            "Xx": SpeciesPotential(
                path, -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True
            )
        }
        cls.pots = load_pseudopotentials(cls.specs, xc_functional="pbe")
        cls.grid = build_cluster_grid(GridSettings(spacing=0.5, radius=5.0))
        cls.atoms = (Atom("Xx", np.array([0.2, -0.3, 0.1])), Atom("Xx", np.array([1.9, 0.6, -0.8])))
        cls.soc = tuple(
            build_spin_orbit_projectors(
                cls.grid, cls.atoms, cls.pots, cls.specs, include_projector_potentials=True
            )
        )
        from parsec_python.Laplacian import build_negative_laplacian

        cls.laplacian = build_negative_laplacian(cls.grid)
        cls.nonlocal_operator = build_nonlocal_projectors(cls.grid, cls.atoms, cls.pots, cls.specs)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _host(self):
        potential = np.linspace(-1.0, 0.5, self.grid.size)
        return SpinorKohnShamHamiltonian(self.laplacian, potential, self.nonlocal_operator, soc_projectors=self.soc)

    def test_the_device_operator_matches_the_host(self) -> None:
        host = self._host()
        spinor = _random_spinor(self.grid.size, 3, seed=4)
        device = DeviceBlochConverter(NumpyArrayBackend()).operator(host)
        np.testing.assert_allclose(device.matmat(spinor), host.apply(spinor), atol=1e-10)

    @unittest.skipUnless(_cupy_usable(), "CuPy with a usable CUDA device is required")
    def test_the_cupy_spinor_hamiltonian_matches_the_host(self) -> None:
        import cupy as cp

        from parsec_python.acceleration.backends.cupy_spinor import CuPySpinorHamiltonian
        from parsec_python.acceleration.Hamiltonian.device_bloch import CupyArrayBackend

        host = self._host()
        spinor = _random_spinor(self.grid.size, 3, seed=8)
        device = CuPySpinorHamiltonian(
            self.laplacian, host._diagonal if hasattr(host, "_diagonal") else host.effective_potential,
            self.nonlocal_operator, self.soc,
        )
        np.testing.assert_allclose(cp.asnumpy(device.apply(cp.asarray(spinor))), host.apply(spinor), atol=1e-10)
        # the converter's device operator as well
        other = DeviceBlochConverter(CupyArrayBackend(int(cp.cuda.Device().id))).operator(host)
        np.testing.assert_allclose(other.matmat(spinor), host.apply(spinor), atol=1e-10)

    def test_the_cupy_baseline_algebra_matches_the_host(self) -> None:
        from parsec_python.acceleration.backends.cupy_spinor import (
            _DeviceProjectorSOC,
            apply_projector_spin_orbit,
        )

        spinor = _random_spinor(self.grid.size, 3, seed=6)
        n = self.grid.size
        atoms = [_DeviceProjectorSOC(np, atom) for atom in self.soc]
        up, down = apply_projector_spin_orbit(np, atoms, spinor[:n], spinor[n:])
        np.testing.assert_allclose(np.vstack([up, down]), apply_spin_orbit(self.soc, spinor), atol=1e-11)


if __name__ == "__main__":
    unittest.main()
