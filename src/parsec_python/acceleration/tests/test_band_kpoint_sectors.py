"""Band k-points of a Gamma cell solved in the sectors of their little groups (``PARSEC_BAND_KPOINT_SECTORS``).

CPU: the operations a sector SCF hands to the bands (:class:`BandSymmetry`), the test that admits only them, and the
switch.  GPU: the silicon cube with a band path through Gamma, X, R and a general line, its SCF in the weighted
sectors and its bands in the sectors of the little groups (the floor of the k-point sectors lowered so that the small
cell splits) against the bands of every k-point on the whole grid.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.tests.test_cli_periodic_sector_forces import displaced_positions, write_silicon


class BandSymmetryTests(unittest.TestCase):
    def test_the_switch(self) -> None:
        from parsec_python.acceleration.SCF.band_sectors import band_kpoint_sectors_setting

        for value, expected in (("", "auto"), ("auto", "auto"), ("OFF", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_BAND_KPOINT_SECTORS": value}):
                self.assertEqual(band_kpoint_sectors_setting(), expected)
        with mock.patch.dict(os.environ, {"PARSEC_BAND_KPOINT_SECTORS": "on"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_BAND_KPOINT_SECTORS"):
                band_kpoint_sectors_setting()
        # PARSEC_BAND_HOST_CHECK, read with it
        with mock.patch.dict(os.environ, {"PARSEC_BAND_HOST_CHECK": "maybe"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_BAND_HOST_CHECK"):
                band_kpoint_sectors_setting()

    def test_the_share_a_chunk_may_take(self) -> None:
        # three quarters of the available host memory with the uploads of PARSEC_KPOINT_HOST_MEMORY=auto (the
        # defaults), a half under PARSEC_BAND_HOST_CHECK=half or PARSEC_KPOINT_HOST_MEMORY=off
        from parsec_python.acceleration.SCF import band_sectors

        for check, memory, expected in (
            ("", "", 0.75), ("auto", "auto", 0.75), ("half", "auto", 0.5), ("auto", "off", 0.5), ("HALF", "off", 0.5),
        ):
            with self.subTest(check=check, memory=memory), mock.patch.dict(
                os.environ, {"PARSEC_BAND_HOST_CHECK": check, "PARSEC_KPOINT_HOST_MEMORY": memory}
            ):
                self.assertEqual(band_sectors.host_fraction(), expected)
        self.assertEqual(band_sectors.HOST_FRACTION, 0.5)

    def test_the_host_share_of_a_process(self) -> None:
        # PARSEC_BAND_HOST_CHECK: the available host memory, shared by the MPI ranks of a node; none under off
        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers import spill_buffers
        from parsec_python.acceleration.SCF import band_sectors

        with mock.patch.object(spill_buffers, "host_available_bytes", return_value=8.0e9), mock.patch.object(
            band_sectors, "_cgroup_room", return_value=None
        ):
            self.assertEqual(band_sectors._host_share(None), 8.0e9)
            self.assertEqual(band_sectors._host_share(SimpleNamespace(ranks_per_node=4)), 2.0e9)
            with mock.patch.dict(os.environ, {"PARSEC_BAND_HOST_CHECK": "off"}):
                self.assertIsNone(band_sectors._host_share(None))
        # a memory cgroup with less room than MemAvailable: its room
        with mock.patch.object(spill_buffers, "host_available_bytes", return_value=8.0e9), mock.patch.object(
            band_sectors, "_cgroup_room", return_value=3.0e9
        ):
            self.assertEqual(band_sectors._host_share(None), 3.0e9)
        with mock.patch.object(spill_buffers, "host_available_bytes", return_value=None), mock.patch.object(
            band_sectors, "_cgroup_room", return_value=None
        ):
            self.assertIsNone(band_sectors._host_share(None))
        # cgroup v2: the least room of the group and the groups above it; "max" is no limit; v1: limit - usage
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "job" / "step").mkdir(parents=True)
            (root / "job" / "memory.max").write_text("10000\n")
            (root / "job" / "memory.current").write_text("4000\n")
            (root / "job" / "step" / "memory.max").write_text("max\n")
            (root / "job" / "step" / "memory.current").write_text("3000\n")
            table = root / "cgroup"
            table.write_text("0::/job/step\n")
            self.assertEqual(band_sectors._cgroup_room(str(root), str(table)), 6000)
            table.write_text("0::/\n")
            self.assertIsNone(band_sectors._cgroup_room(str(root), str(table)))
            (root / "memory" / "job").mkdir(parents=True)
            (root / "memory" / "job" / "memory.limit_in_bytes").write_text("9000\n")
            (root / "memory" / "job" / "memory.usage_in_bytes").write_text("2500\n")
            table.write_text("4:memory:/job\n")
            self.assertEqual(band_sectors._cgroup_room(str(root), str(table)), 6500)
            self.assertIsNone(band_sectors._cgroup_room(str(root), str(root / "missing")))
        text = band_sectors._host_message([0.1, 0.0, 0.0], 3.0 * (1 << 30), 2.0 * (1 << 30), 4)
        self.assertIn("keeps 3.0 GiB of subspaces on the host", text)
        self.assertIn("2.0 GiB of host memory are available to this process", text)
        self.assertIn("PARSEC_BAND_HOST_CHECK=off", text)

    def test_only_the_operations_of_the_scf_are_admitted(self) -> None:
        from types import SimpleNamespace

        from parsec_python.Input import parse_parsec_input
        from parsec_python.Grid.pbc import build_periodic_grid
        from parsec_python.acceleration.SCF.band_sectors import BandSymmetry, _band_invariance_class
        from parsec_python.acceleration.SCF.kpoint_sectors import CellGroup

        with tempfile.TemporaryDirectory() as name:
            problem = parse_parsec_input(write_silicon(Path(name), positions=displaced_positions(0.0))).problem
        grid = build_periodic_grid(problem.periodic_cell, problem.grid)
        cell = CellGroup(grid, problem.atoms)
        self.assertGreater(cell.order, 8)
        counts = grid.points_per_axis
        # the operations about the origin without translations: a symmetry of the potential that leaves the
        # face-centring translations out
        about_origin = [
            index for index in range(cell.order) if not np.any(np.asarray(cell.shifts[index]) % np.asarray(counts))
        ]
        symmetry = BandSymmetry.of_reduction(
            SimpleNamespace(
                group_order=len(about_origin),
                full_operations=np.asarray([cell.matrices[index] for index in about_origin]),
                full_translations=np.zeros((len(about_origin), 3), dtype=np.int64),
            ),
            grid,
        )
        self.assertEqual(symmetry.count, len(about_origin))
        lattice = np.asarray(problem.periodic_cell.lattice_vectors, dtype=np.float64)
        k_points = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
        invariance = _band_invariance_class()(cell, symmetry, k_points, np.ones(2), lattice)
        for index in range(cell.order):
            self.assertEqual(invariance(index), index in about_origin, index)
            self.assertEqual(invariance.in_density_group(index), index in about_origin, index)
        self.assertIsNone(BandSymmetry.of_reduction(SimpleNamespace(group_order=1), grid))


def _cupy_ready() -> bool:
    try:
        from parsec_python.acceleration.backends.cupy import cupy_available
        from parsec_python.acceleration.backends.native import native_available

        return bool(cupy_available() and native_available())
    except Exception:  # pragma: no cover
        return False


#: Gamma-X and Gamma-R of the simple cubic cell (little groups C4v and C3v with the face-centring translations), and
#: a general line (no operation but the identity: the k-points stay whole).
PATH = (
    "begin bandstruc\n"
    "1 0.0 0.0 0.0  0.5 0.0 0.0  G-X\n"
    "1 0.0 0.0 0.0  0.5 0.5 0.5  G-R\n"
    "1 0.1 0.2 0.3  0.2 0.3 0.4  A-B\n"
    "end bandstruc\nbandstruc_points 2\n"
)
SETTINGS = {
    "Grid_Spacing": "0.57",
    "Expansion_Order": "8",
    "States_Num": "22",
    "Convergence_Criterion": "1.0e-9",
    "Diag_Tolerance": "1.0e-10",
    "Correlation_Type": "pbe",
}


def _bands(directory: Path, setting: str, transform=None, environment=None):
    import parsec_python.acceleration.cli as cli_module
    from parsec_python.acceleration.SCF import band_sectors, kpoint_sectors

    path = write_silicon(directory, PATH, positions=displaced_positions(0.0), settings=SETTINGS)
    calls = []
    original = band_sectors.solve_band_sectors

    def recorder(*arguments, **keywords):
        found = original(*arguments, **keywords)
        calls.append(found is not None)
        return found if transform is None or found is None else transform(found)

    errors = StringIO()
    variables = {"PARSEC_BAND_KPOINT_SECTORS": setting, "PARSEC_PERIODIC_SECTOR_BANDS": "auto", **(environment or {})}
    with mock.patch.dict(os.environ, variables), mock.patch.object(kpoint_sectors, "_MINIMUM_ENTRIES", 0), \
            mock.patch.object(band_sectors, "solve_band_sectors", side_effect=recorder), \
            redirect_stdout(StringIO()), redirect_stderr(errors):
        status = cli_module.main([str(path), "--quiet", "--backend", "cupy"])
    bands = {}
    if status == 0:
        with np.load(directory / "parsec_python_bands.npz", allow_pickle=True) as data:
            bands = {key: data[key] for key in data.files}
    output = directory / "parsec.out"
    log = output.read_text(encoding="utf-8", errors="replace") if output.exists() else ""
    return status, bands, calls, errors.getvalue() + log


@unittest.skipUnless(_cupy_ready(), "CUDA runtime or native extension is unavailable")
class SectorBandPathTests(unittest.TestCase):
    def test_the_bands_of_the_sectors_equal_those_of_the_whole_grid(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            root = Path(name)
            status, sectors, calls, errors = _bands(root / "sectors", "auto")
            self.assertEqual(status, 0, errors[-4000:])
            self.assertEqual(calls, [True])
            self.assertIn("Band k-points in the sectors of their little groups", errors)
            status, whole, calls, errors = _bands(root / "whole", "off")
            self.assertEqual(status, 0, errors[-4000:])
            self.assertEqual(calls, [])
            self.assertNotIn("Band k-points in the sectors of their little groups", errors)
        values, reference = np.asarray(sectors["eigenvalues_ry"]), np.asarray(whole["eigenvalues_ry"])
        self.assertEqual(values.shape, reference.shape)
        self.assertEqual(values.shape[-1], 22)
        difference = float(np.abs(values - reference).max())
        print(f"\n largest band difference, sectors of the little groups - whole k-points: {difference:.3e} Ry")
        np.testing.assert_allclose(values, reference, rtol=0, atol=1e-8)
        self.assertLess(float(np.nanmax(sectors["residual_norms"])), 1e-6)

    def test_chunks_whose_subspaces_do_not_fit_the_host_are_solved_in_parts(self) -> None:
        # PARSEC_BAND_HOST_CHECK=auto: the host is made small for the subspaces (200 units, of which a chunk may take
        # 75 %, each k-point needs 100): every chunk of the devices is solved one k-point at a time, with the bands of
        # the whole grid; a host smaller than one k-point stops with what it needs
        from parsec_python.acceleration.SCF import band_sectors

        def need(solver, job, degree):
            return 100 * int(job.n_tasks)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            root = Path(name)
            with mock.patch.object(band_sectors, "_host_need", side_effect=need), \
                    mock.patch.object(band_sectors, "_host_share", return_value=200.0):
                status, parts, calls, errors = _bands(root / "parts", "auto")
            self.assertEqual(status, 0, errors[-4000:])
            self.assertIn("chunk(s) of k-points solved in parts", errors)
            status, whole, _, errors = _bands(root / "whole", "off")
            self.assertEqual(status, 0, errors[-4000:])
            np.testing.assert_allclose(
                np.asarray(parts["eigenvalues_ry"]), np.asarray(whole["eigenvalues_ry"]), rtol=0, atol=1e-8
            )
            with mock.patch.object(band_sectors, "_host_need", side_effect=need), \
                    mock.patch.object(band_sectors, "_host_share", return_value=50.0):
                status, _, _, errors = _bands(root / "small", "auto")
            self.assertNotEqual(status, 0)
            self.assertIn("of subspaces on the host between the solves of its sectors", errors)

    def test_the_bands_of_classes_equal_those_of_the_whole_grid(self) -> None:
        # PARSEC_KPOINT_SECTOR_CLASSES=auto: the sectors of a band k-point that the operations of its little group
        # beyond the commuting involutions carry into each other are solved once, the others take their levels
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            root = Path(name)
            classes = {"PARSEC_KPOINT_SECTOR_CLASSES": "auto"}
            status, sectors, calls, errors = _bands(root / "classes", "auto", environment=classes)
            self.assertEqual(status, 0, errors[-4000:])
            self.assertEqual(calls, [True])
            self.assertIn("sectors not solved, images of others (PARSEC_KPOINT_SECTOR_CLASSES=auto)", errors)
            status, whole, calls, errors = _bands(root / "whole", "off", environment=classes)
            self.assertEqual(status, 0, errors[-4000:])
            self.assertEqual(calls, [])
        values, reference = np.asarray(sectors["eigenvalues_ry"]), np.asarray(whole["eigenvalues_ry"])
        self.assertEqual(values.shape, reference.shape)
        difference = float(np.abs(values - reference).max())
        print(f"\n largest band difference, classes of sectors - whole k-points: {difference:.3e} Ry")
        np.testing.assert_allclose(values, reference, rtol=0, atol=1e-8)
        self.assertLess(float(np.nanmax(sectors["residual_norms"])), 1e-6)

    def test_a_chebdav_solve_re_solves_a_k_point_beyond_the_residual_tolerance_whole(self) -> None:
        # the first k-point reported with a residual of 1 Ry by the sectors: the CHEBDAV first solve of the input
        # re-solves it whole (SCF/bands.py, residual_tolerance 2e-2) and keeps its levels
        def spoiled(found):
            # (levels, residuals and the k-points left to the whole-grid route of PARSEC_BAND_BUFFER)
            values, residuals, unsplit = found
            residuals = np.array(residuals, copy=True)
            residuals[0] = 1.0
            return np.array(values, copy=True), residuals, unsplit

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            root = Path(name)
            status, spoilt, calls, errors = _bands(root / "spoilt", "auto", transform=spoiled)
            self.assertEqual(status, 0, errors[-4000:])
            self.assertEqual(calls, [True])
            self.assertIn("Chebyshev-Davidson", errors)
            status, whole, calls, errors = _bands(root / "whole", "off")
            self.assertEqual(status, 0, errors[-4000:])
        self.assertLess(float(spoilt["residual_norms"][0, 0]), 1e-6)
        self.assertGreaterEqual(int(spoilt["solver_attempts"][0, 0]), 2)
        self.assertEqual(int(np.max(spoilt["solver_attempts"][0, 1:])), 1)
        np.testing.assert_allclose(spoilt["eigenvalues_ry"], whole["eigenvalues_ry"], rtol=0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
