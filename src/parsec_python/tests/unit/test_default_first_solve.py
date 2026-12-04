"""``PARSEC_DEFAULT_FIRST_SOLVE``: the first solve of an input without an ``Eigensolver`` line (CPU, no SCF).

Checked here: the values of the switch (an unknown one refused by the input reader), ``PARSEC_FORTRAN_NUMERICS=on``
giving CHEBDAV unless the switch is set; ``auto`` translating CHEBDAV with ``atomic_first_solve`` (CHEBFF from the
pseudo-atomic start where it fills a first solve of the accelerated driver, decided there), ``on`` CHEBFF with
``FF_MaxIter`` 3, ``off`` CHEBDAV alone, whatever the device; an input that names its ``Eigensolver`` keeping it; a
cluster with self-consistent spin-orbit coupling taking CHEBFF under every value; the reader's checks the same under
every device (``FF_Residual_Test`` of a CHEBDAV input is refused); and the MPI runner reading the same first solve
from the raw input before MPI starts.  The device path (CHEBFF from the start, CHEBDAV without it, the same bits) is
in ``acceleration/tests/test_atomic_start.py`` (``AtomicFirstSolveTests``).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from parsec_python.Input.first_solve_default import (
    DEFAULT_FIRST_SOLVE_DEFAULT,
    DEFAULT_FIRST_SOLVE_SWITCH,
    default_eigensolver,
    default_first_solve,
    default_first_solve_setting,
    raw_input_eigensolver,
)

_DATA = Path(__file__).resolve().parents[1] / "data"
_SOLVER_LINES = ("eigensolver", "ff_maxiter", "chebdav_degree")


def _environment(**values):
    names = {DEFAULT_FIRST_SOLVE_SWITCH, "PARSEC_FORTRAN_NUMERICS", "PARSEC_DEVICE"}
    environment = {name: value for name, value in os.environ.items() if name not in names}
    environment.update(values)
    return mock.patch.dict(os.environ, environment, clear=True)


class SettingTests(unittest.TestCase):
    def test_values(self) -> None:
        with _environment():
            self.assertEqual(default_first_solve_setting(), DEFAULT_FIRST_SOLVE_DEFAULT)
            self.assertEqual(DEFAULT_FIRST_SOLVE_DEFAULT, "auto")
        for value, expected in (("auto", "auto"), ("off", "off"), ("chebdav", "off"), (" ON ", "on"), ("chebff", "on")):
            with _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: value}):
                self.assertEqual(default_first_solve_setting(), expected)
        with _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: "arpack"}):
            with self.assertRaisesRegex(ValueError, DEFAULT_FIRST_SOLVE_SWITCH):
                default_first_solve_setting()

    def test_choices(self) -> None:
        for value, expected in (("auto", ("chebdav", True)), ("on", ("chebff", False)), ("off", ("chebdav", False))):
            for device in ("cpu", "gpu"):
                with self.subTest(value=value, device=device), _environment(
                    **{DEFAULT_FIRST_SOLVE_SWITCH: value, "PARSEC_DEVICE": device}
                ):
                    self.assertEqual(default_first_solve(), expected)
                    self.assertEqual(default_first_solve(spin_orbit_cluster=True), ("chebff", False))

    def test_fortran_numerics(self) -> None:
        with _environment(PARSEC_FORTRAN_NUMERICS="on"):
            self.assertEqual(default_first_solve(), ("chebdav", False))
        with _environment(PARSEC_FORTRAN_NUMERICS="on", **{DEFAULT_FIRST_SOLVE_SWITCH: "on"}):
            self.assertEqual(default_eigensolver(), "chebff")

    def test_raw_items(self) -> None:
        def items(**values):
            return [SimpleNamespace(key=key, value=value) for key, value in values.items()]

        with _environment():
            self.assertEqual(raw_input_eigensolver(items()), "chebdav")
            self.assertEqual(raw_input_eigensolver(items(eigensolver="CHEBFF  # 1.5")), "chebff")
            self.assertEqual(raw_input_eigensolver(items(so_from_scratch=".true.")), "chebff")
            self.assertEqual(
                raw_input_eigensolver(items(so_from_scratch=".true.", boundary_conditions="bulk")), "chebdav"
            )
        with _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: "on"}):
            self.assertEqual(raw_input_eigensolver(items()), "chebff")


class TranslationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        shutil.copy(_DATA / "H_POTRE.DAT", self.folder / "H_POTRE.DAT")
        lines = (_DATA / "H_cli_smoke.in").read_text().splitlines()
        self.lines = [line for line in lines if not line.strip().lower().startswith(_SOLVER_LINES)]

    def _translate(self, *extra):
        from parsec_python.Input.parsec_input import parse_parsec_input

        path = self.folder / "parsec.in"
        path.write_text("\n".join(self.lines + list(extra)) + "\n")
        return parse_parsec_input(path, pseudopotential_directory=self.folder)

    def test_input_without_the_line(self) -> None:
        for environment, method, cycles, atomic in (
            ({}, "chebdav", 2, True),
            ({"PARSEC_DEVICE": "cpu"}, "chebdav", 2, True),
            ({DEFAULT_FIRST_SOLVE_SWITCH: "off"}, "chebdav", 2, False),
            ({DEFAULT_FIRST_SOLVE_SWITCH: "on"}, "chebff", 3, False),
            ({"PARSEC_FORTRAN_NUMERICS": "on"}, "chebdav", 2, False),
        ):
            with self.subTest(**environment), _environment(**environment):
                translation = self._translate()
                eigensolver = translation.problem.eigensolver
                self.assertEqual(eigensolver.method, method)
                self.assertEqual(eigensolver.first_filter_cycles, cycles)
                self.assertEqual(eigensolver.first_filter_degree, 20)
                self.assertEqual(eigensolver.atomic_first_solve, atomic)
                self.assertEqual(translation.default_first_solve, method)
                # (the text of the settings, hashed by cache keys, is that of before under off)
                self.assertEqual("atomic_first_solve" in repr(eigensolver), atomic)

    def test_a_named_eigensolver_is_kept(self) -> None:
        for value in ("auto", "off", "on"):
            for named, cycles in (("chebdav", 2), ("chebff", 3)):
                with self.subTest(value=value, named=named), _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: value}):
                    translation = self._translate(f"Eigensolver: {named}")
                    self.assertEqual(translation.problem.eigensolver.method, named)
                    self.assertEqual(translation.problem.eigensolver.first_filter_cycles, cycles)
                    self.assertFalse(translation.problem.eigensolver.atomic_first_solve)
                    self.assertIsNone(translation.default_first_solve)

    def test_the_checks_do_not_depend_on_the_device(self) -> None:
        from parsec_python.Input.parsec_input import ParsecInputError

        for device in ("cpu", "gpu"):
            with self.subTest(device=device), _environment(PARSEC_DEVICE=device):
                # FF_Residual_Test is a CHEBFF option: refused for an input without Eigensolver on every device
                with self.assertRaises((ParsecInputError, ValueError)):
                    self._translate("FF_Residual_Test: stop")

    def test_spin_orbit_cluster_takes_chebff(self) -> None:
        # the spinor loop of a cluster runs CHEBFF only (CHEBDAV stopped such an input before its first iteration),
        # whatever the switch says; a named Eigensolver is kept
        example = Path(__file__).resolve().parents[4] / "examples" / "0d_AuH" / "reduced_self_consistent_soc"
        if not example.is_dir():
            self.skipTest("the AuH example is not in this tree")
        for name in ("Au_POTRE.DAT", "H_POTRE.DAT"):
            shutil.copy(example / name, self.folder / name)
        lines = (example / "parsec.in").read_text().splitlines()
        self.lines = [line for line in lines if not line.strip().lower().startswith(_SOLVER_LINES)]
        for environment in ({DEFAULT_FIRST_SOLVE_SWITCH: "off"}, {}, {"PARSEC_FORTRAN_NUMERICS": "on"}):
            with self.subTest(**environment), _environment(**environment):
                translation = self._translate()
                self.assertEqual(translation.problem.eigensolver.method, "chebff")
                self.assertEqual(translation.problem.eigensolver.first_filter_cycles, 3)
                self.assertFalse(translation.problem.eigensolver.atomic_first_solve)
                self.assertEqual(translation.default_first_solve, "chebff")
        with _environment(PARSEC_FORTRAN_NUMERICS="on"):
            self.assertEqual(self._translate("Eigensolver: chebdav").problem.eigensolver.method, "chebdav")

    def test_unknown_value_is_an_input_error(self) -> None:
        from parsec_python.Input.parsec_input import ParsecInputError

        with _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: "fast"}):
            with self.assertRaisesRegex(ParsecInputError, DEFAULT_FIRST_SOLVE_SWITCH):
                self._translate()

    def test_mpi_runner_reads_the_same_first_solve(self) -> None:
        from parsec_python.acceleration.benchmarks.mpi_full_scf import _input_first_solve_is_chebff

        path = self.folder / "plain.in"
        path.write_text("Grid_Spacing: 0.5\n")
        named = self.folder / "named.in"
        named.write_text("Eigensolver: chebff\n")
        for device in ("cpu", "gpu"):
            with _environment(PARSEC_DEVICE=device):
                self.assertFalse(_input_first_solve_is_chebff(path))
                self.assertTrue(_input_first_solve_is_chebff(named))
        with _environment(**{DEFAULT_FIRST_SOLVE_SWITCH: "on"}):
            self.assertTrue(_input_first_solve_is_chebff(path))


if __name__ == "__main__":
    unittest.main()
