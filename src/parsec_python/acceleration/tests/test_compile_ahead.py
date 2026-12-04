"""Kernels compiled ahead of their first launch on background threads (``PARSEC_CUPY_COMPILE_AHEAD``).

CPU tests: the switch, the compilations planned for the inputs of the examples, nothing under ``off``, a failing
task dropped and the device a process compiles on.  On a GPU, in fresh processes with empty kernel caches: every
task of the examples compiles, and a run of the command line with compilations ahead prints the energies of a run
without.
"""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from parsec_python.acceleration.backends import compile_ahead
from parsec_python.acceleration.backends.cupy import cupy_available

_ROOT = Path(__file__).resolve().parents[4]


def _cubic_cell(folder: Path, extra: str = ""):
    """Si8 in its conventional cube with a 2x2x2 mesh (the table of the tests), read from ``folder``."""
    import shutil

    from parsec_python.Input.parsec_input import parse_parsec_input

    side = 10.26
    sites = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    sites += [(x + 0.25, y + 0.25, z + 0.25) for x, y, z in sites]
    lines = ["Periodic_System: .true.", "Boundary_Conditions: bulk", "begin Cell_Shape", f"  {side} 0 0",
             f"  0 {side} 0", f"  0 0 {side}", "end Cell_Shape", "Lattice_Vector_Scale: 1.0 bohr",
             "Coordinate_Unit: Cartesian_Bohr", "Grid_Spacing: 0.4", "Correlation_Type: ca", "States_Num: 22",
             "Kpoint_Method: mp", "begin Monkhorst_Pack_Grid", "2 2 2", "end Monkhorst_Pack_Grid", "Atom_Types_Num: 1",
             "Atom_Type: Si", "Element_Symbol: Si", "Pseudopotential_Format: martins_new", "Local_Component: p",
             "begin Atom_Coord", *[f"  {x * side:.8f} {y * side:.8f} {z * side:.8f}" for x, y, z in sites],
             "end Atom_Coord"]
    (folder / "parsec.in").write_text("\n".join(lines) + "\n" + extra)
    shutil.copy(_ROOT / "src" / "parsec_python" / "tests" / "data" / "Si_POTRE.DAT", folder / "Si_POTRE.DAT")
    return parse_parsec_input(folder / "parsec.in").problem


def _problem(folder: str, pp: str):
    from parsec_python.Input.parsec_input import parse_parsec_input

    return parse_parsec_input(_ROOT / folder / "parsec.in", pseudopotential_directory=_ROOT / pp).problem


class _FakeCuPy:
    """Enough of CuPy for a worker thread: devices that record which one a thread made its own."""

    def __init__(self) -> None:
        self.used = []
        self.cuda = SimpleNamespace(Device=lambda device_id: _Device(self, device_id))


class _Device:
    def __init__(self, cp, device_id) -> None:
        self.cp, self.id = cp, device_id

    def use(self) -> None:
        self.cp.used.append(self.id)

    def __enter__(self):
        raise AssertionError("the worker makes its device its own (use); leaving a block would set device 0")

    def __exit__(self, *exc):
        return False


class CompileAheadTests(unittest.TestCase):
    def setUp(self) -> None:
        compile_ahead.wait(60.0)
        compile_ahead._SUBMITTED.clear()
        compile_ahead._FAILURES.clear()
        compile_ahead._DONE.clear()

    def test_the_switch(self) -> None:
        for raw, value in (("", "auto"), ("auto", "auto"), (" OFF ", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_CUPY_COMPILE_AHEAD": raw}):
                self.assertEqual(compile_ahead.compile_ahead_setting(), value)
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_COMPILE_AHEAD": "on"}):
            with self.assertRaises(ValueError):
                compile_ahead.compile_ahead_setting()
            with self.assertRaises(ValueError):
                compile_ahead.start(None)

    def test_the_plans_of_the_examples(self) -> None:
        hybrid = "examples/0d_hybrid_functionals"
        setup = [("orbital_density",), ("ionic_sum",), ("symmetric_boundary",), ("projectors",)]
        checks = ("device_checks",)
        # the steps of the first solve of a cluster, one task (CHEBDAV, the inputs without Eigensolver:; CHEBFF with the
        # module of its pseudo-atomic start first)
        first = [("first_solve", "lanczos", "generalized_ritz")]
        cases = (
            (f"{hybrid}/CH4/pbe0", hybrid,
             [("hybrid_xc", "pbe0", False), checks, *setup, ("device_xc", "pbe", False), *first]),
            (f"{hybrid}/O2/b3lyp", hybrid,
             [("hybrid_xc", "b3lyp", True), checks, *setup, ("device_xc", "pbe", True), *first]),
            (f"{hybrid}/CH4/pbe", hybrid, [checks, *setup, ("device_xc", "pbe", False), *first]),
            ("examples/0d_meta_gga/CH4/scan", "examples/0d_meta_gga", [checks, *setup, ("stencil_xc",), *first]),
            # CA-LDA of a cluster is the native evaluator's; the fcc cell of silicon keeps its functional on the host
            ("examples/0d_benzene", "examples/0d_benzene", [checks, *setup, ("first_solve", "atomic_start", "lanczos")]),
            # a k-point mesh before the command line has decided its route
            ("examples/3d_meta_gga/Si_k222/pbe", "examples/3d_meta_gga", [checks]),
        )
        # (the inputs without Eigensolver: CHEBDAV under PARSEC_DEFAULT_FIRST_SOLVE=off; under auto the module of the
        # pseudo-atomic start as well, whose CHEBFF replaces CHEBDAV where the start fills a first solve)
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_XC": "auto", "PARSEC_DEFAULT_FIRST_SOLVE": "off"}):
            for folder, pp, expected in cases:
                keys = [task.key[:3] for task in compile_ahead.planned_tasks(_problem(folder, pp))]
                self.assertEqual(keys, expected, folder)
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_XC": "auto", "PARSEC_DEFAULT_FIRST_SOLVE": "auto"}):
            keys = [task.key[:3] for task in compile_ahead.planned_tasks(_problem(f"{hybrid}/CH4/pbe0", hybrid))]
            self.assertEqual(keys[-1], ("first_solve", "atomic_start", "lanczos"))
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_XC": "off", "PARSEC_DEFAULT_FIRST_SOLVE": "off"}):
            keys = [task.key for task in compile_ahead.planned_tasks(_problem(f"{hybrid}/CH4/pbe0", hybrid))]
            self.assertEqual(keys, [checks, *setup, *first])
        # a mesh the run keeps as a k-point loop: the generalized Rayleigh-Ritz of the k-point solver, complex and
        # real blocks; the QR of the former route takes none of those kernels
        generalized = [("generalized_ritz", "complex"), ("generalized_ritz", "real")]
        cell = _problem("examples/3d_meta_gga/Si_k222/pbe", "examples/3d_meta_gga")
        self.assertEqual([task.key for task in compile_ahead.planned_tasks(cell, kpoint_solver=True)],
                         [checks, *generalized])
        for environment in ({"PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": "block"}, {"PARSEC_KPOINT_GENERALIZED_RITZ": "off"}):
            with mock.patch.dict(os.environ, environment):
                self.assertEqual([task.key for task in compile_ahead.planned_tasks(cell, kpoint_solver=True)],
                                 [checks])
        # a periodic hybrid with a mesh
        keys = [task.key[:3] for task in compile_ahead.planned_tasks(
            _problem("examples/3d_hybrid_functionals/Si_k222/pbe0", "examples/3d_hybrid_functionals"),
            kpoint_solver=True)]
        self.assertEqual(keys[-2:], generalized)
        self.assertEqual([task.key for task in compile_ahead.planned_tasks(None)], [checks])

    def test_the_steps_of_the_first_solve(self) -> None:
        import dataclasses

        benzene = _problem("examples/0d_benzene", "examples/0d_benzene")
        keys = lambda problem: [task.key for task in compile_ahead._first_solve_tasks(problem, problem.scf)]  # noqa: E731
        first = [("first_solve", "lanczos", "generalized_ritz")]
        every = [("first_solve", "atomic_start", "lanczos", "generalized_ritz")]
        self.assertEqual(keys(benzene), every)
        for environment, expected in (
            ({"PARSEC_CUPY_GENERALIZED_RITZ": "off"}, [("first_solve", "atomic_start", "lanczos")]),
            ({"PARSEC_CUPY_GENERALIZED_RITZ": "on"}, every),
            ({"PARSEC_ATOMIC_START": "off"}, first),
            ({"PARSEC_ATOMIC_START": "on"}, every),
        ):
            with mock.patch.dict(os.environ, environment):
                self.assertEqual(keys(benzene), expected, environment)
        # a spin-polarized run takes no atomic start under auto, only under on
        spin = dataclasses.replace(benzene, scf=dataclasses.replace(benzene.scf, spin_polarized=True))
        self.assertEqual(keys(spin), first)
        with mock.patch.dict(os.environ, {"PARSEC_ATOMIC_START": "on"}):
            self.assertEqual(keys(spin), every)
        # CHEBDAV: no atomic start; ARPACK: none
        for method, expected in (("chebdav", first), ("arpack", [])):
            changed = dataclasses.replace(benzene, eigensolver=dataclasses.replace(benzene.eigensolver, method=method))
            self.assertEqual(keys(changed), expected, method)
        # a mesh: none (the k-point solver, or the supercell once the command line has taken that route); the Gamma
        # point alone as a mesh of one unshifted point or a list of the zero vector: planned
        cell = _problem("examples/3d_meta_gga/Si_k222/pbe", "examples/3d_meta_gga")
        self.assertEqual(keys(cell), [])
        self.assertFalse(compile_ahead._gamma_alone(cell))
        import numpy as np

        def sampling(dimensions=None, shift=None, points=None):
            return SimpleNamespace(monkhorst_pack_dimensions=dimensions, monkhorst_pack_shift=shift, kpoints=points)

        for gamma in (sampling(), sampling((1, 1, 1)), sampling((1, 1, 1), (0.0, 0.0, 0.0)),
                      sampling(points=np.zeros((1, 4)))):
            self.assertTrue(compile_ahead._gamma_alone(gamma))
        for sampled in (sampling((2, 2, 2)), sampling((1, 1, 1), (0.5, 0.5, 0.5)), sampling(points=np.zeros((2, 4))),
                        sampling(points=np.full((1, 4), 0.25))):
            self.assertFalse(compile_ahead._gamma_alone(sampled))

    def test_the_local_ionic_potential_of_a_cell(self) -> None:
        # a cubic cell of the default routines: the series of its local ionic potential first; none under
        # PARSEC_PERIODIC_SETUP_DEVICE=off or with the Fortran-derived routines
        with tempfile.TemporaryDirectory(prefix="parsec_ahead_cell_") as folder:
            for routines, expected in (("", True), ("Use_Fortran_Routines: .true.\n", False)):
                problem = _cubic_cell(Path(folder), routines)
                # Si8 lies below the size of PARSEC_PERIODIC_SETUP_SERIES=auto (its series on the host): the short-ranged
                # kernel alone; the series too where the device sums it
                keys = [task.key for task in compile_ahead.planned_tasks(problem)]
                self.assertEqual(keys[:1] == [("periodic_local", "short_range")], expected, routines)
                self.assertEqual(sum(key[0] == "periodic_local" for key in keys), int(expected))
                # (where the device sums it: the module of the series under PARSEC_PERIODIC_SERIES_KERNELS=auto, the
                # stages of the CuPy kernels under off)
                module = [("periodic_local", part) for part in ("series_module", "short_range")]
                parts = [("periodic_local", part) for part in ("weight", "structure", "spectrum", "short_range")]
                with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SETUP_SERIES": "device"}):
                    keys = [task.key for task in compile_ahead.planned_tasks(problem)]
                    self.assertEqual(keys[:2] == module, expected, routines)
                    self.assertEqual(sum(key[0] == "periodic_local" for key in keys), 2 * int(expected))
                with mock.patch.dict(
                    os.environ, {"PARSEC_PERIODIC_SETUP_SERIES": "device", "PARSEC_PERIODIC_SERIES_KERNELS": "off"}
                ):
                    keys = [task.key for task in compile_ahead.planned_tasks(problem)]
                    self.assertEqual(keys[:4] == parts, expected, routines)
                with mock.patch.dict(os.environ, {"PARSEC_PERIODIC_SETUP_DEVICE": "off"}):
                    keys = [task.key for task in compile_ahead.planned_tasks(problem)]
                    self.assertFalse(any(key[0] == "periodic_local" for key in keys))

    def test_off_starts_nothing(self) -> None:
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_COMPILE_AHEAD": "off"}):
            self.assertFalse(compile_ahead.start(None))
        self.assertEqual(compile_ahead._SUBMITTED, set())

    def test_tasks_run_once_and_a_failing_task_is_dropped(self) -> None:
        calls = []

        def good(cp, device_id):
            calls.append(("good", device_id))

        def bad(cp, device_id):
            raise RuntimeError("no such kernel")

        tasks = [compile_ahead.Task(("good",), good), compile_ahead.Task(("bad",), bad)]
        fake = _FakeCuPy()
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_COMPILE_AHEAD": "auto", "PARSEC_CUPY_DEVICES": "1"}), \
                mock.patch.object(compile_ahead, "planned_tasks", return_value=tasks), \
                mock.patch("parsec_python.acceleration.backends.cupy.require_cupy", return_value=(fake, None)), \
                mock.patch("parsec_python.acceleration.backends.cupy.cupy_device_count", return_value=2):
            self.assertTrue(compile_ahead.start(None, threads=2))
            self.assertTrue(compile_ahead.wait(30.0))
            # handed over once per process
            self.assertFalse(compile_ahead.start(None))
        self.assertEqual(calls, [("good", 1)])
        # each thread made device 1 its own, with no return to device 0 at its end
        self.assertEqual(set(fake.used), {1})
        report = compile_ahead.report()
        self.assertEqual(report["done"], [("good",)])
        self.assertEqual([key for key, _ in report["failures"]], [("bad",)])
        self.assertIn("no such kernel", report["failures"][0][1])

    def test_the_device_of_the_process(self) -> None:
        device = compile_ahead._device_of_process
        with mock.patch("parsec_python.acceleration.backends.cupy.cupy_device_count", return_value=4):
            for environment, expected in (
                ({"PARSEC_CUPY_DEVICES": "auto"}, 0),
                ({"PARSEC_CUPY_DEVICES": "2,3"}, 2),
                ({"PARSEC_CUPY_DEVICES": "current"}, None),
                ({"PARSEC_CUPY_DEVICES": "7"}, None),
                # an MPI rank that sees four devices and was given none of its own
                ({"PARSEC_CUPY_DEVICES": "auto", "PMI_SIZE": "4"}, None),
                ({"PARSEC_CUPY_DEVICES": "1", "PMI_SIZE": "4"}, 1),
            ):
                cleared = {name: "" for name in compile_ahead._WORLD_SIZE_VARIABLES}
                with mock.patch.dict(os.environ, {**cleared, **environment}):
                    self.assertEqual(device(None, None), expected, environment)
            self.assertEqual(device(None, 3), 3)
        with mock.patch("parsec_python.acceleration.backends.cupy.cupy_device_count", return_value=1), \
                mock.patch.dict(os.environ, {"PARSEC_CUPY_DEVICES": "auto", "PMI_SIZE": "4"}):
            # one device per rank (CUDA_VISIBLE_DEVICES of the launcher)
            self.assertEqual(device(None, None), 0)


_AHEAD = r"""
import os, sys
os.environ["CUPY_CACHE_DIR"] = sys.argv[1]
from parsec_python.Input.parsec_input import parse_parsec_input
from parsec_python.acceleration.backends import compile_ahead
for folder, pp in zip(sys.argv[2::2], sys.argv[3::2]):
    compile_ahead.start(parse_parsec_input(folder + "/parsec.in", pseudopotential_directory=pp).problem,
                        kpoint_solver=True)
assert compile_ahead.wait(600.0)
report = compile_ahead.report()
print("DONE", sorted(key[0] for key in report["done"]))
print("FAILURES", report["failures"])
"""


_CLI = "import sys; from parsec_python.acceleration import cli; sys.exit(cli.main(sys.argv[1:]))"

_SERIES = r"""
import os, sys
from types import SimpleNamespace
os.environ["CUPY_CACHE_DIR"] = sys.argv[1]
import numpy as np
import cupy as cp
import cupy.cuda.compiler as compiler
from parsec_python.acceleration.V_ion import periodic_local_device as local
calls = []
original = compiler._compile_with_cache_cuda
def counted(*arguments, **keywords):
    calls.append(1)
    return original(*arguments, **keywords)
compiler._compile_with_cache_cuda = counted
for part in local.WARM_PARTS:
    local.warm_kernels(cp, part)
warmed = len(calls)
shift = tuple(float(v) for v in sys.argv[2:5])
# a small cell and one whose frequencies are more than 512^2 (the passes of the scans of the masks)
for points, side, atoms in (((12, 14, 16), (9.0, 10.0, 11.0), 5), ((72, 72, 72), (26.9, 26.9, 26.9), 64)):
    positions = np.random.default_rng(3).uniform(0.0, 9.0, size=(atoms, 3))
    local._structure_factor_series_device(cp, SimpleNamespace(points_per_axis=points, shift=shift), positions,
                                          np.full(atoms, 4.0), 0.8, 1.0e-10, np.diag(side))
local._kernel(cp)
print("COMPILES", warmed, len(calls) - warmed)
"""

# PARSEC_PERIODIC_SERIES_KERNELS=auto: the module of the series compiled ahead, then the series of other cells
_MODULE_SERIES = r"""
import os, sys
from types import SimpleNamespace
os.environ["CUPY_CACHE_DIR"] = sys.argv[1]
import numpy as np
import cupy as cp
import cupy.cuda.compiler as compiler
from parsec_python.acceleration.V_ion import periodic_local_device as local
calls = []
original = compiler._compile_with_cache_cuda
def counted(*arguments, **keywords):
    calls.append(1)
    return original(*arguments, **keywords)
compiler._compile_with_cache_cuda = counted
for part in (local.MODULE_PART, "short_range"):
    local.warm_kernels(cp, part)
warmed = len(calls)
for shift in ((0.5, 0.5, 0.5), (0.0, 0.0, 0.0)):
    for points, side, atoms in (((12, 14, 16), (9.0, 10.0, 11.0), 5), ((72, 72, 72), (26.9, 26.9, 26.9), 64)):
        positions = np.random.default_rng(3).uniform(0.0, 9.0, size=(atoms, 3))
        local._series_by_module(cp, SimpleNamespace(points_per_axis=points, shift=shift), positions,
                                np.full(atoms, 4.0), 0.8, 1.0e-10, np.diag(side))
print("COMPILES", warmed, len(calls) - warmed)
"""


@unittest.skipUnless(cupy_available(), "CuPy is not available")
class CompileAheadDeviceTests(unittest.TestCase):
    def test_the_tasks_of_the_examples_compile(self) -> None:
        # every task of a hybrid, a spin hybrid, a GGA and a meta-GGA cluster and of a cell compiles on the device
        hybrid = _ROOT / "examples" / "0d_hybrid_functionals"
        folders = [
            (hybrid / "CH4" / "pbe0", hybrid), (hybrid / "O2" / "b3lyp", hybrid), (hybrid / "CH4" / "pbe", hybrid),
            (_ROOT / "examples" / "0d_meta_gga" / "CH4" / "scan", _ROOT / "examples" / "0d_meta_gga"),
            (_ROOT / "examples" / "3d_meta_gga" / "Si_k222" / "pbe", _ROOT / "examples" / "3d_meta_gga"),
            (_ROOT / "examples" / "0d_benzene", _ROOT / "examples" / "0d_benzene"),
        ]
        with tempfile.TemporaryDirectory(prefix="parsec_ahead_cache_") as cache:
            environment = dict(os.environ, PYTHONPATH=str(_ROOT / "src"), PARSEC_CUPY_COMPILE_AHEAD="auto")
            arguments = [str(value) for pair in folders for value in pair]
            result = subprocess.run([sys.executable, "-c", _AHEAD, cache, *arguments], env=environment,
                                    capture_output=True, text=True, timeout=900)
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            lines = {line.split(" ", 1)[0]: line.split(" ", 1)[1] for line in result.stdout.splitlines()
                     if line.startswith(("DONE", "FAILURES"))}
            self.assertEqual(lines["FAILURES"], "[]")
            for name in ("hybrid_xc", "device_checks", "orbital_density", "ionic_sum", "symmetric_boundary",
                         "projectors", "device_xc", "stencil_xc", "generalized_ritz", "first_solve"):
                self.assertIn(f"'{name}'", lines["DONE"])

    def test_the_series_of_a_cell_compiles_nothing_after_the_warm_up(self) -> None:
        # the kernels of the structure-factor series of the local ionic potential, compiled on a small cell in its
        # parts, are those of other cells (other sizes, atoms and charges; a shifted grid and one without shift)
        for shift in (("0.5", "0.5", "0.5"), ("0", "0", "0")):
            with tempfile.TemporaryDirectory(prefix="parsec_ahead_series_") as cache:
                environment = dict(os.environ, PYTHONPATH=str(_ROOT / "src"))
                result = subprocess.run([sys.executable, "-c", _SERIES, cache, *shift], env=environment,
                                        capture_output=True, text=True, timeout=600)
                self.assertEqual(result.returncode, 0, result.stderr[-3000:])
                line = next(line for line in result.stdout.splitlines() if line.startswith("COMPILES"))
                warmed, later = (int(value) for value in line.split()[1:])
                self.assertGreater(warmed, 10)
                self.assertEqual(later, 0, shift)

    def test_the_module_of_the_series_compiles_nothing_after_the_warm_up(self) -> None:
        # PARSEC_PERIODIC_SERIES_KERNELS=auto: two compilations ahead (the module of the series and the short-ranged
        # kernel), none in the series of other cells, shifted or not (cuBLAS and cuFFT compile nothing)
        with tempfile.TemporaryDirectory(prefix="parsec_ahead_module_") as cache:
            environment = dict(os.environ, PYTHONPATH=str(_ROOT / "src"))
            result = subprocess.run([sys.executable, "-c", _MODULE_SERIES, cache], env=environment,
                                    capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            line = next(line for line in result.stdout.splitlines() if line.startswith("COMPILES"))
            warmed, later = (int(value) for value in line.split()[1:])
            self.assertLessEqual(warmed, 2)
            self.assertEqual(later, 0)

    def test_a_run_with_compilations_ahead_prints_the_same_energies(self) -> None:
        folder = _ROOT / "examples" / "0d_hybrid_functionals"
        text = (folder / "CH4" / "pbe0" / "parsec.in").read_text()
        text = text.replace("Grid_Spacing: 0.160", "Grid_Spacing: 0.30").replace("Exx_Tolerance: 1e-8", "Exx_Tolerance: 1e-6")
        energies = {}
        with tempfile.TemporaryDirectory(prefix="parsec_ahead_run_") as work:
            for value in ("off", "auto"):
                run = Path(work) / value
                run.mkdir()
                (run / "parsec.in").write_text(text)
                environment = dict(os.environ, PYTHONPATH=str(_ROOT / "src"), PARSEC_CUPY_COMPILE_AHEAD=value,
                                   CUPY_CACHE_DIR=str(Path(work) / f"cache_{value}"))
                result = subprocess.run(
                    [sys.executable, "-c", _CLI, "parsec.in", "--pp-dir", str(folder), "--no-archive", "--gpus", "1"],
                    cwd=run, env=environment, capture_output=True, text=True, timeout=1200,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-3000:])
                output = (run / "parsec.out").read_text()
                energies[value] = re.findall(r"Total Energy[^=\n]*=\s*(\S+)", output)
        self.assertTrue(energies["off"])
        self.assertEqual(energies["auto"], energies["off"])


if __name__ == "__main__":
    unittest.main()
