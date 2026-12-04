"""``--symmetry auto`` on the command line gives a periodic cell the solver symmetry of the default (no option).

The parser keeps no point group for a cell of the default routines (its forces are not symmetrized), and the
command line decides whether its SCF takes the sectors of the cell.  An explicit ``auto`` is the default the option
names; until 2026-11-28 it kept such a cell on the full grid, while the omitted option took the sectors.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import parsec_python.acceleration.cli as cli_module

_EXAMPLE = Path(__file__).resolve().parents[4] / "examples" / "3d_Si"


class _Stop(Exception):
    pass


@unittest.skipUnless((_EXAMPLE / "parsec.in").is_file(), "examples/3d_Si is missing")
class PeriodicSymmetryOptionTests(unittest.TestCase):
    def _solver_symmetry(self, *extra: str, ignore: bool = False) -> str | None:
        seen: dict = {}

        def prepare(problem, **keywords):
            seen["symmetry"] = keywords.get("symmetry")
            raise _Stop()

        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(_EXAMPLE / "parsec.in", Path(folder) / "parsec.in")
            shutil.copy(_EXAMPLE / "Si_POTRE.DAT", Path(folder) / "Si_POTRE.DAT")
            if ignore:
                with open(Path(folder) / "parsec.in", "a", encoding="utf-8") as stream:
                    stream.write("\nIgnore_Symmetry: .true.\n")
            previous = os.getcwd()
            os.chdir(folder)
            try:
                with patch.object(cli_module, "prepare_single_point", side_effect=prepare), \
                        redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    cli_module.main(["parsec.in", "--no-archive", "--log", "parsec.out", *extra])
            finally:
                os.chdir(previous)
        return seen.get("symmetry")

    def test_explicit_auto_is_the_default(self) -> None:
        self.assertEqual(self._solver_symmetry(), "auto")
        self.assertEqual(self._solver_symmetry("--symmetry", "auto"), "auto")
        self.assertEqual(self._solver_symmetry("--symmetry", "off"), "off")

    def test_the_option_overrides_ignore_symmetry(self) -> None:
        self.assertEqual(self._solver_symmetry(ignore=True), "off")
        self.assertEqual(self._solver_symmetry("--symmetry", "auto", ignore=True), "auto")

    def test_the_mpi_runner_takes_the_same_rule(self) -> None:
        from dataclasses import replace

        from parsec_python.Input import parse_parsec_input
        from parsec_python.acceleration.benchmarks.mpi_full_scf import _periodic_solver_symmetry

        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(_EXAMPLE / "parsec.in", Path(folder) / "parsec.in")
            shutil.copy(_EXAMPLE / "Si_POTRE.DAT", Path(folder) / "Si_POTRE.DAT")
            translation = parse_parsec_input(Path(folder) / "parsec.in")
        # (the rules of a cluster give 'off' for a cell of the default routines, whose parser keeps no group)
        self.assertEqual(_periodic_solver_symmetry(translation, None, "off"), "auto")
        self.assertEqual(_periodic_solver_symmetry(translation, "auto", "off"), "auto")
        self.assertEqual(_periodic_solver_symmetry(translation, "off", "off"), "off")
        ignored = replace(translation, ignore_symmetry=True)
        self.assertEqual(_periodic_solver_symmetry(ignored, None, "off"), "off")
        self.assertEqual(_periodic_solver_symmetry(ignored, "auto", "off"), "auto")

    def test_unknown_switch_values_are_refused(self) -> None:
        for name in (
            "PARSEC_GENERALIZED_FORCE_WEDGE", "PARSEC_GENERALIZED_CONFINED_WEDGE", "PARSEC_PERIODIC_SUPERCELL_GROUP"
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: "maybe"}):
                error = StringIO()
                with tempfile.TemporaryDirectory() as folder:
                    shutil.copy(_EXAMPLE / "parsec.in", Path(folder) / "parsec.in")
                    shutil.copy(_EXAMPLE / "Si_POTRE.DAT", Path(folder) / "Si_POTRE.DAT")
                    previous = os.getcwd()
                    os.chdir(folder)
                    try:
                        with patch.object(cli_module, "prepare_single_point", side_effect=_Stop()), \
                                redirect_stdout(StringIO()), redirect_stderr(error):
                            code = cli_module.main(["parsec.in", "--no-archive", "--log", "parsec.out"])
                    finally:
                        os.chdir(previous)
                self.assertEqual(code, 2)
                self.assertIn(name, error.getvalue())


if __name__ == "__main__":
    unittest.main()
