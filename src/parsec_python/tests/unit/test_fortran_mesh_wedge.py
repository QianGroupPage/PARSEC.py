"""The Monkhorst-Pack mesh of an oblique bulk cell on the Fortran-derived routines (``PARSEC_FORTRAN_MESH_WEDGE``).

PARSEC 1.5's ``irrbz`` reduces a mesh by every operation of the space group and keeps the representatives folded along
the reciprocal vectors.  On Fortran's general grid of an oblique cell the operations that turn a grid axis onto another
direction change the finite-difference operators, and the finite-difference Bloch operator is not invariant under
``k -> k + G``: that wedge is not the energy of the same mesh without symmetry (primitive bcc Fe 4x4x4 with spin at
0.3 bohr: 8.9e-4 Ry).

* ``auto`` (default): on Fortran-derived routines the input did not request (a shifted mesh, a coarse grid), scalar and
  collinear-spin orbitals without a hybrid take the shortest representatives, the shared images of the zone boundary
  and the wedge of the operations that keep the operators, the forces averaged over the whole group; the wedge is then
  the whole mesh at its shortest images.  ``Use_Fortran_Routines: .true.`` keeps PARSEC 1.5's wedge, with a note.
* ``all``: the same under ``Use_Fortran_Routines: .true.``.
* ``off``: PARSEC 1.5's wedge, as before.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.Grid.kpoints import fortran_mesh_wedge_setting, kpoint_sampling
from parsec_python.tests.unit.test_oblique_kpoint_wedge import _problem_wedge_is_the_whole_mesh
from parsec_python.tests.unit.test_soc_kpoint_wedge import _Directory, _text

_SCALAR = dict(extra="", so_psp=".false.")
_HALF = "begin Monkhorst_Pack_Shift\n0.5 0.5 0.5\nend Monkhorst_Pack_Shift"
_OFF = {"PARSEC_FORTRAN_MESH_WEDGE": "off"}
_CUBE_ATOMS = "  0.0 0.0 0.0\n  3.35 3.35 3.35"
_ALL = {"PARSEC_FORTRAN_MESH_WEDGE": "all"}


def _shifted(extra: str = "") -> str:
    """Primitive fcc Au with a shifted 4x4x4 mesh: the Fortran-derived routines by default."""

    return _text(cell="fcc", shift=_HALF, extra=extra, so_psp=".false.")


def _coarse(extra: str = "") -> str:
    """Primitive fcc Au at 0.6 bohr (a grid too coarse for the default routines) with PARSEC 1.5's unshifted mesh."""

    return _text(cell="fcc", spacing=0.6, extra=extra, so_psp=".false.").replace("Expansion_Order: 6", "Expansion_Order: 12")


class FortranMeshWedgeTests(_Directory):
    def notes(self, translation):
        return [line for line in translation.warnings if "PARSEC_FORTRAN_MESH_WEDGE" in line]

    def assert_same_points(self, first, second) -> None:
        a, b = kpoint_sampling(first), kpoint_sampling(second)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_unrequested_routines_take_the_exact_wedge(self) -> None:
        for name, text in (("shifted", _shifted()), ("coarse", _coarse())):
            with self.subTest(mesh=name):
                translation = self.parse(text)
                problem = translation.problem
                self.assertTrue(translation.routines.fortran)
                self.assertIsNot(translation.routines.requested, True)
                self.assertTrue(problem.kpoint_shortest_representatives)
                self.assertTrue(problem.kpoint_tie_images)
                # 12 of the 48 operations keep the operators of the general grid; the forces keep all 48
                self.assertEqual(int(problem.space_group.order), 12)
                self.assertEqual(int(problem.force_space_group.order), 48)
                self.assertTrue(problem.scf.symmetrize_density)
                self.assertTrue(_problem_wedge_is_the_whole_mesh(problem))
                weights = kpoint_sampling(problem)[1]
                self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=14)
                notes = self.notes(translation)
                self.assertEqual(len(notes), 1, notes)
                self.assertIn("were not requested", notes[0])
                self.assertIn("PARSEC_FORTRAN_MESH_WEDGE=off", notes[0])

    def test_off_keeps_parsec_15s_wedge(self) -> None:
        for name, build in (("shifted", _shifted), ("coarse", _coarse)):
            with self.subTest(mesh=name):
                off = self.parse(build(), _OFF)
                self.assertFalse(off.problem.kpoint_shortest_representatives)
                self.assertFalse(off.problem.kpoint_tie_images)
                self.assertEqual(int(off.problem.space_group.order), 48)
                self.assertEqual(self.notes(off), [])
                # the wedge of the input that asks for the routines (unchanged under auto)
                requested = self.parse(build("Use_Fortran_Routines: .true."))
                self.assertIs(requested.routines.requested, True)
                self.assert_same_points(off.problem, requested.problem)

    def test_requested_routines_keep_the_wedge_with_a_note(self) -> None:
        text = _shifted("Use_Fortran_Routines: .true.")
        translation = self.parse(text)
        off = self.parse(text, _OFF)
        self.assertFalse(translation.problem.kpoint_shortest_representatives)
        self.assertEqual(int(translation.problem.space_group.order), 48)
        self.assert_same_points(translation.problem, off.problem)
        notes = self.notes(translation)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("PARSEC_FORTRAN_MESH_WEDGE=all", notes[0])
        self.assertEqual(self.notes(off), [])
        # all: the exact wedge here too, the points of the unrequested routines
        every = self.parse(text, _ALL)
        self.assertTrue(every.problem.kpoint_shortest_representatives)
        self.assertEqual(int(every.problem.space_group.order), 12)
        self.assert_same_points(every.problem, self.parse(_shifted()).problem)
        self.assertNotIn("were not requested", self.notes(every)[0])

    def test_routes_it_leaves_alone(self) -> None:
        cases = (
            # an orthogonal grid: every operation keeps its operators, and folded points are the shortest
            ("cube", _text(cell="cube", shift=_HALF, **_SCALAR).replace(_CUBE_ATOMS, "  0.0 0.0 0.0").replace(
                "Total_Atom_Num: 2", "Total_Atom_Num: 1")),
            # a hybrid keeps PARSEC 1.5's mesh (its exchange sums over the time-reversal pairs)
            ("hybrid", _shifted().replace("Correlation_Type: CA", "Correlation_Type: PBE0")),
            # spinors: their own wedges
            ("spin-orbit", _text(cell="fcc", shift=_HALF)),
        )
        for name, text in cases:
            with self.subTest(case=name):
                default = self.parse(text)
                off = self.parse(text, _OFF)
                self.assertEqual(self.notes(default), [])
                self.assertEqual(
                    bool(default.problem.kpoint_shortest_representatives),
                    bool(off.problem.kpoint_shortest_representatives),
                )
                self.assertEqual(
                    None if default.problem.space_group is None else int(default.problem.space_group.order),
                    None if off.problem.space_group is None else int(off.problem.space_group.order),
                )
                self.assert_same_points(default.problem, off.problem)

    def test_an_unknown_value_stops_every_input(self) -> None:
        for value, expected in (("", "auto"), ("auto", "auto"), ("ALL", "all"), ("off", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_MESH_WEDGE": value}):
                self.assertEqual(fortran_mesh_wedge_setting(), expected)
        with mock.patch.dict(os.environ, {"PARSEC_FORTRAN_MESH_WEDGE": "on"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_FORTRAN_MESH_WEDGE"):
                fortran_mesh_wedge_setting()
        with self.assertRaisesRegex(Exception, "PARSEC_FORTRAN_MESH_WEDGE"):
            self.parse(_text(cell="cube", **_SCALAR), {"PARSEC_FORTRAN_MESH_WEDGE": "on"})


if __name__ == "__main__":
    unittest.main()
