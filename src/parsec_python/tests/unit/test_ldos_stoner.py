"""The rigid-band Stoner term of the LDOS step of two spin channels (``PARSEC_LDOS_STONER``, Mixer/stoner.py).

The step against the dense solve of ``(1 - K_H chi_LDOS - K_xc chi_S) x = R``, the cap of the enhancement, the local
spin kernel (symmetric, exchange-dominated), the switch, and a spin SCF of a small cluster that ends at the energy of
the LDOS step without the term.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.Input.parsec_input import ParsecInputError, parse_parsec_input
from parsec_python.Mixer import ldos_preconditioner as ldos
from parsec_python.Mixer.ldos_preconditioner import BoxOperator, GridBox, LdosPreconditioner, box_filter
from parsec_python.Mixer.stoner import LDOS_STONER_ENV, StonerTerm, ldos_stoner_setting, spin_kernel

DATA = Path(__file__).resolve().parents[1] / "data"


def _dense(operator, size) -> np.ndarray:
    return np.column_stack([operator(np.eye(size)[:, column]) for column in range(size)])


class StepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = (5, 5, 6)
        self.lattice = np.array([[6.0, 0.0, 0.0], [0.8, 5.5, 0.0], [0.4, -0.5, 7.0]])
        self.box = GridBox(self.shape, self.lattice, (True, True, True), np.arange(int(np.prod(self.shape))))
        self.n = self.box.size
        coulomb = BoxOperator(self.box, box_filter(self.lattice, self.shape, ldos._coulomb_kernel))
        self.coulomb = _dense(coulomb.apply_native, self.n)
        rng = np.random.default_rng(11)
        self.rng = rng
        self.up = np.abs(rng.standard_normal(self.n)) * 0.03 + 0.01
        self.down = np.abs(rng.standard_normal(self.n)) * 0.02 + 0.005
        self.density_up = np.abs(rng.standard_normal(self.n)) * 0.02 + 0.01
        self.density_down = np.abs(rng.standard_normal(self.n)) * 0.02 + 0.005

    def preconditioner(self, scale=1.0, cap=None):
        preconditioner = LdosPreconditioner(self.box, 0.05, np, tolerance=1.0e-13, dimension=2 * self.n)
        preconditioner.set_fields([self.up, self.down])
        term = StonerTerm(np) if cap is None else StonerTerm(np, cap)
        term.set_densities([self.density_up, self.density_down])
        term._kernel = tuple(scale * part for part in term._kernel)
        preconditioner.stoner = term
        return preconditioner

    def dense_operator(self, kernel):
        n = self.n
        total = (self.up + self.down).sum()
        hartree = np.zeros((2 * n, 2 * n))
        for source, channel in enumerate((self.up, self.down)):
            for target, other in enumerate((self.up, self.down)):
                block = np.outer(channel, other) / total - (np.diag(channel) if source == target else 0.0)
                for out in range(2):
                    hartree[out * n : (out + 1) * n, target * n : (target + 1) * n] += self.coulomb @ block
        # chi_S: every level of a channel moves by the mean potential over its LDOS, one Fermi level
        q = (self.up.sum(), self.down.sum())
        chi = np.zeros((2 * n, 2 * n))
        for s, d_s in enumerate((self.up, self.down)):
            chi[s * n : (s + 1) * n, s * n : (s + 1) * n] -= np.outer(d_s, d_s) / q[s]
            for t, d_t in enumerate((self.up, self.down)):
                chi[s * n : (s + 1) * n, t * n : (t + 1) * n] += np.outer(d_s, d_t) / (q[0] + q[1])
        f_uu, f_ud, f_du, f_dd = kernel
        xc = np.block([[np.diag(f_uu), np.diag(f_ud)], [np.diag(f_du), np.diag(f_dd)]])
        return np.eye(2 * n) - hartree - xc @ chi

    def test_the_step_solves_the_model(self) -> None:
        preconditioner = self.preconditioner()
        residual = self.rng.standard_normal(2 * self.n)
        step = preconditioner.apply(residual, channels=2)
        operator = self.dense_operator(preconditioner.stoner._kernel)
        self.assertLess(preconditioner.stoner.capped, 1)
        np.testing.assert_allclose(operator @ step, residual, atol=1.0e-9)
        # the moment's step is enhanced (exchange makes the moment soft)
        self.assertGreater(preconditioner.stoner.last_enhancement, 1.0)

    def test_the_enhancement_is_capped(self) -> None:
        preconditioner = self.preconditioner(scale=200.0, cap=10.0)
        residual = self.rng.standard_normal(2 * self.n)
        preconditioner.apply(residual, channels=2)
        self.assertEqual(preconditioner.stoner.capped, 1)
        self.assertAlmostEqual(preconditioner.stoner.last_enhancement, 10.0, places=9)

    def test_one_channel_and_missing_fields_keep_the_ldos_step(self) -> None:
        plain = LdosPreconditioner(self.box, 0.05, np, tolerance=1.0e-13, dimension=2 * self.n)
        plain.set_fields([self.up, self.down])
        residual = self.rng.standard_normal(2 * self.n)
        expected = plain.apply(residual, channels=2)
        preconditioner = self.preconditioner()
        preconditioner.stoner.set_densities(None)
        np.testing.assert_array_equal(preconditioner.apply(residual, channels=2), expected)
        preconditioner = self.preconditioner()
        preconditioner.set_fields([self.up, None])
        self.assertEqual(preconditioner.stoner.corrected(expected, lambda v: v, self.up, None) is expected, True)

    def test_the_kernel(self) -> None:
        f_uu, f_ud, f_du, f_dd = spin_kernel(self.density_up, self.density_down)
        np.testing.assert_allclose(f_ud, f_du, rtol=1.0e-4, atol=1.0e-6)
        self.assertTrue(np.all(f_uu < 0.0) and np.all(f_dd < 0.0))
        # exchange dominates: same-spin derivatives below the opposite-spin (correlation only) ones
        self.assertTrue(np.all(f_uu < f_ud) and np.all(f_dd < f_du))
        # the exchange part of the same-spin derivative of a dense channel: -(2/3) (6/pi)^(1/3) n^(-2/3) Ry bohr^3
        dense = np.full(4, 0.5)
        f_uu, _, _, _ = spin_kernel(dense, dense)
        exchange = -(2.0 / 3.0) * (6.0 / np.pi) ** (1.0 / 3.0) * 0.5 ** (-2.0 / 3.0)
        self.assertLess(abs(f_uu[0] / exchange - 1.0), 0.1)

    def test_the_switch(self) -> None:
        with mock.patch.dict(os.environ, {LDOS_STONER_ENV: "maybe"}):
            with self.assertRaises(ValueError):
                ldos_stoner_setting()
        with mock.patch.dict(os.environ, {LDOS_STONER_ENV: ""}):
            self.assertEqual(ldos_stoner_setting(), "off")


_CLUSTER = """Boundary_Sphere_Radius: 9.0 bohr
Grid_Spacing: 0.7 bohr
Coordinate_Unit: Cartesian_Bohr
Expansion_Order: 6
States_Num: 8
Fermi_Temp: 1000 K
Max_Iter: 80
Convergence_Criterion: 1.0e-6 Ry
Correlation_Type: ca
Eigensolver: chebff
Spin_Polarization: .true.
Mixing_Preconditioner: ldos
Atom_Types_Num: 1
Atom_Type: Na
Local_Component: d
Initial_Spin_Polarization: 0.5
begin Atom_Coord
 0.0 0.0 3.1
 0.0 0.0 -3.1
 3.1 0.0 0.0
 -3.3 0.2 0.0
 0.1 3.2 0.4
end Atom_Coord
"""


@mock.patch.dict(os.environ, {ldos.LDOS_DEVICE_ENV: "host"})
class SCFTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.directory = Path(self._folder.name)
        self.count = 0

    def run_case(self, **environment):
        from parsec_python.cli import main as cli_main

        self.count += 1
        folder = self.directory / f"case{self.count}"
        folder.mkdir()
        shutil.copy(DATA / "Na_POTRE.DAT", folder / "Na_POTRE.DAT")
        path = folder / "parsec.in"
        path.write_text(_CLUSTER, encoding="utf-8")
        with mock.patch.dict(os.environ, environment):
            self.assertEqual(cli_main([str(path), "--quiet"]), 0)
        with np.load(folder / "parsec_python_results.npz") as archive:
            energy = float(archive["energy_total_ry"])
        return energy, (folder / "parsec.out").read_text(encoding="utf-8", errors="replace")

    def test_the_term_ends_at_the_energy_of_the_ldos_step(self) -> None:
        plain, text = self.run_case(**{LDOS_STONER_ENV: "off"})
        self.assertNotIn("Stoner", text)
        energy, text = self.run_case(**{LDOS_STONER_ENV: "on"})
        self.assertIn("rigid-band Stoner term", text)
        self.assertGreater(ldos.RECORD.get("stoner_enhancement", 0.0), 0.0)
        self.assertAlmostEqual(energy, plain, delta=2.0e-6)

    def test_an_unknown_value_is_an_input_error(self) -> None:
        folder = self.directory / "refused"
        folder.mkdir()
        shutil.copy(DATA / "Na_POTRE.DAT", folder / "Na_POTRE.DAT")
        (folder / "parsec.in").write_text(_CLUSTER, encoding="utf-8")
        with mock.patch.dict(os.environ, {LDOS_STONER_ENV: "yes"}):
            with self.assertRaises(ParsecInputError):
                parse_parsec_input(folder / "parsec.in")


if __name__ == "__main__":
    unittest.main()
