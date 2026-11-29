"""Tests for the periodic (Gamma-point) collinear spin-polarized SCF path.

``run_scf_spin_polarized`` is written generically against both prepared-
system types; these tests confirm it actually works unchanged on a
:class:`~parsec_python.SCF.pbc.PeriodicPreparedSinglePointSystem`, and that
the CLI dispatches to it correctly for a real text ``parsec.in``.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from parsec_python import (
    Atom,
    EigensolverSettings,
    HartreeSettings,
    PeriodicCell,
    PeriodicGridSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)
from parsec_python.cli import main as cli_main
from parsec_python.SCF.pbc import prepare_periodic_single_point
from parsec_python.SCF.spin_polarized import run_scf_spin_polarized
from parsec_python.tests.archives import read_archive

_AU_POTRE = (
    Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "Au_POTRE.DAT"
)


def _periodic_au_problem(box: float = 8.0) -> SinglePointInput:
    cell = PeriodicCell(lattice_vectors=box * np.eye(3))
    return SinglePointInput(
        atoms=[Atom("Au", [box / 2, box / 2, box / 2])],
        pseudopotentials={
            "Au": SpeciesPotential(_AU_POTRE, 0, initial_spin_polarization=0.3)
        },
        grid=PeriodicGridSettings(spacing=0.6, expansion_order=6),
        periodic_cell=cell,
        scf=SCFSettings(
            max_iterations=40,
            number_of_states=10,
            spin_polarized=True,
            convergence_criterion=5.0e-3,
        ),
        hartree=HartreeSettings(multipole_order=4),
        eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-6),
    )


class PeriodicSpinPolarizedLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        system = prepare_periodic_single_point(_periodic_au_problem())
        cls.result = run_scf_spin_polarized(system)

    def test_converges(self) -> None:
        self.assertTrue(self.result.converged)

    def test_reproduces_au_atomic_moment(self) -> None:
        # Au's atomic ground state ([Xe]4f14 5d10 6s1) has one unpaired
        # electron; a large enough box should reproduce this even under
        # periodic (Ewald) boundary conditions.
        self.assertAlmostEqual(self.result.magnetic_moment, 1.0, places=1)

    def test_includes_nonzero_ewald_ion_ion_energy(self) -> None:
        """Distinguishes this from the isolated path: a single periodic
        atom still self-interacts with its own periodic images."""
        self.assertNotEqual(self.result.energies.ion_ion, 0.0)


_BASE_PERIODIC_INPUT = """\
Periodic_System: .true.
Boundary_Conditions: bulk

begin Cell_Shape
   8.0  8.0  8.0
end Cell_Shape

Coordinate_Unit: Cartesian_Bohr

Grid_Spacing: 0.6
Expansion_Order: 6

States_Num: 10
Net_Charges: 0
Fermi_Temp: 500.0
Max_Iter: 40
Convergence_Criterion: 5.0e-3

Mixing_Method: Anderson
Mixing_Param: 0.25
Eigensolver: chebff

Spin_Polarization: .true.

Atom_Types_Num: 1
Total_Atom_Num: 1

Atom_Type: Au
Initial_Spin_Polarization: 0.3
Local_Component: s
Begin atom_coord
   4.0 4.0 4.0
End atom_coord

Correlation_Type: CA
"""


class PeriodicSpinPolarizedCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.directory = Path(self._tmpdir.name)
        shutil.copy(_AU_POTRE, self.directory / "Au_POTRE.DAT")

    def _write_input(self, name: str, extra: str = "") -> Path:
        path = self.directory / name
        path.write_text(_BASE_PERIODIC_INPUT + extra, encoding="utf-8")
        return path

    def test_full_periodic_run_converges_via_cli(self) -> None:
        input_path = self._write_input("parsec.in")
        exit_code = cli_main([str(input_path), "--quiet"])
        self.assertEqual(exit_code, 0)

        log_text = (self.directory / "parsec.out").read_text(encoding="utf-8")
        self.assertIn("Spin-polarized SCF iter", log_text)
        self.assertIn("Self-consistency convergence achieved.", log_text)
        # No SO_PSP species in this input, so no SOC section should appear.
        self.assertNotIn("Perturbative spin-orbit correction", log_text)

        archive = read_archive(self.directory / "parsec_python_results.npz")
        self.assertTrue(bool(archive["converged"]))
        self.assertAlmostEqual(float(archive["magnetic_moment"]), 1.0, places=1)

    def test_periodic_so_psp_without_spin_polarization_is_rejected(self) -> None:
        # the perturbative correction is applied to the collinear ground state: without it (and without
        # SO_from_scratch) a periodic SO_PSP species has no calculation to run
        text = _BASE_PERIODIC_INPUT.replace(
            "Atom_Type: Au\n", "Atom_Type: Au\nSO_PSP: .true.\n"
        ).replace("Spin_Polarization: .true.\n", "")
        input_path = self.directory / "parsec.in"
        input_path.write_text(text, encoding="utf-8")
        exit_code = cli_main([str(input_path), "--dry-run"])
        self.assertEqual(exit_code, 2)

    def test_periodic_so_psp_runs_the_perturbative_correction_at_gamma(self) -> None:
        text = _BASE_PERIODIC_INPUT.replace("Atom_Type: Au\n", "Atom_Type: Au\nSO_PSP: .true.\n")
        input_path = self.directory / "parsec.in"
        input_path.write_text(text, encoding="utf-8")
        self.assertEqual(cli_main([str(input_path), "--quiet"]), 0)
        log_text = (self.directory / "parsec.out").read_text(encoding="utf-8")
        self.assertIn("Perturbative spin-orbit correction", log_text)
        self.assertIn("k-point    1 of    1", log_text)
        archive = read_archive(self.directory / "parsec_python_results.npz")
        # one result per k-point, 2N spinor levels each
        self.assertEqual(np.asarray(archive["soc_eigenvalues_ry"]).shape, (1, 20))
        self.assertEqual(np.asarray(archive["soc_magnetic_moment"]).shape, (1, 20))
        scalar = np.sort(
            np.concatenate([archive["eigenvalues_up_ry"], archive["eigenvalues_down_ry"]])
        )
        shift = np.asarray(archive["soc_eigenvalues_ry"])[0] - scalar
        self.assertGreater(np.abs(shift).max(), 1.0e-4)  # the spin-orbit term splits the d levels

    def test_periodic_so_psp_reports_every_k_point(self) -> None:
        text = _BASE_PERIODIC_INPUT.replace(
            "Atom_Type: Au\n", "Atom_Type: Au\nSO_PSP: .true.\n"
        ).replace(
            "Atom_Types_Num: 1\n",
            "Kpoint_Method: mp\nbegin Monkhorst_Pack_Grid\n2 1 1\nend Monkhorst_Pack_Grid\n\nAtom_Types_Num: 1\n",
        )
        input_path = self.directory / "parsec.in"
        input_path.write_text(text, encoding="utf-8")
        self.assertEqual(cli_main([str(input_path), "--quiet"]), 0)
        log_text = (self.directory / "parsec.out").read_text(encoding="utf-8")
        self.assertIn("k-point    2 of    2", log_text)
        archive = read_archive(self.directory / "parsec_python_results.npz")
        self.assertEqual(np.asarray(archive["soc_eigenvalues_ry"]).shape, (2, 20))


if __name__ == "__main__":
    unittest.main()
