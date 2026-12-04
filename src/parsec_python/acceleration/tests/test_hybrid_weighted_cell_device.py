"""The exact exchange of the weighted sectors of a bulk cell at the Gamma point (``PARSEC_ORBITAL_GROUP_HYBRID_CELL``).

A model Hamiltonian (Laplacian and Gaussian wells with their periodic images) of a diamond cube and of a rock-salt
cube on a periodic grid is solved in the weighted sectors of a subgroup ``H`` of the group ``G`` of the cell, whose
operations ``r -> R r + t`` carry the translations of the face-centred lattice and, for diamond, the fractional
translation of its glide operations (:class:`parsec_python.acceleration.Symmetry.PointGroupReduction`).  On the CPU:
the forms of the sectors, the row maps of the coset representatives with their translations, and the density matrix
of the weighted states (the coset images and the self form) against that of the full grid; the switch and the inputs
it takes.  On a GPU: ``W`` of every solved state, ``E_x`` and the ACE of the weighted channel through the cuFFT pair
solver of the cell, in the classes of the half-cell translations of the sectors and of the images
(``Hamiltonian/exchange_translations.py``), in the pooled full-grid block (``PARSEC_CUPY_EXCHANGE_TRANSLATIONS=off``)
and through the tiles of the sectors (``PARSEC_CUPY_EXCHANGE_POOL=off``), against the full-grid states of the same
levels, and the abelian sectors of the same cell.
"""

from __future__ import annotations

from collections import Counter
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.acceleration.tests.test_hybrid_weighted_device import _cut, _expansion, _occupation, _sector_states

_FCC = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))


def _crystal(name: str, side: float = 6.0):
    """The atoms, the cubic sides and the well depths of ``diamond`` or ``rocksalt`` (one cube of ``side`` bohr)."""

    from parsec_python.models import Atom

    if name in ("diamond", "breathing"):
        atoms = [Atom("C", tuple(side * (np.array(b) + s))) for s in (0.0, 0.25) for b in _FCC]
        if name == "breathing":
            # the four neighbours of the atom at the origin moved out along their bonds: Td about that atom, no
            # translation of the cell left
            moved = []
            for atom in atoms:
                difference = np.asarray(atom.position) - side * np.rint(np.asarray(atom.position) / side)
                if abs(np.linalg.norm(difference) - side * np.sqrt(3.0) / 4.0) < 1e-9:
                    atom = Atom("C", tuple(np.mod(np.asarray(atom.position) + 0.3 * np.sign(difference), side)))
                moved.append(atom)
            atoms = moved
        return atoms, np.full(3, side), {"C": 2.0}
    atoms = [Atom("Na", tuple(side * np.array(b))) for b in _FCC] + [
        Atom("Cl", tuple(side * (np.array(b) + np.array((0.5, 0.0, 0.0))))) for b in _FCC
    ]
    return atoms, np.full(3, side), {"Na": 1.0, "Cl": 2.5}


def _model(name: str, shift: float, points: int = 12):
    """The periodic grid, the model Hamiltonian, the abelian route of the cell and its weighted sectors."""

    from parsec_python.acceleration.Symmetry import SignedPermutationReduction, detect_point_group_reduction
    from parsec_python.acceleration.Symmetry.axis_reflection import periodic_abelian_reduction
    from parsec_python.acceleration.tests.test_orbital_groups import _periodic_model

    atoms, sides, depths = _crystal(name)
    grid, hamiltonian = _periodic_model(sides, points, shift, atoms, depths)
    origin = SignedPermutationReduction.detect(grid, atoms)
    abelian = periodic_abelian_reduction(grid, atoms, origin)
    weighted = detect_point_group_reduction(grid, atoms, origin)
    return grid, hamiltonian, abelian, weighted


class CellPartnerTests(unittest.TestCase):
    """The forms of the sectors of a cell and the density matrix they give (host)."""

    def test_forms_and_row_maps_of_the_cosets(self) -> None:
        from parsec_python.acceleration.Symmetry import PointGroupReduction
        from parsec_python.acceleration.Symmetry.exchange_partners import exchange_partners

        for name, glide in (("diamond", True), ("rocksalt", False)):
            with self.subTest(name=name):
                grid, _hamiltonian, _abelian, reduction = _model(name, 0.5)
                self.assertIsInstance(reduction, PointGroupReduction)
                self.assertIsNotNone(reduction.full_translations)
                partners = exchange_partners(reduction)
                self.assertEqual(partners.cosets * reduction.group_order, len(reduction.full_operations))
                self.assertEqual(len(partners.weights), reduction.sector_characters.shape[0])
                self.assertIsNotNone(partners.translations)
                np.testing.assert_array_equal(partners.translations[0], 0)
                # the glide operations of diamond move the rows by a quarter of the cube's diagonal
                self.assertEqual(bool(np.any(partners.translations != 0)), glide)
                for coset in range(1, partners.cosets):
                    mapping = partners.row_map(coset)
                    self.assertEqual(sorted(mapping.tolist()), list(range(grid.size)))

    def test_density_matrix_of_the_weighted_states(self) -> None:
        from parsec_python.acceleration.Symmetry.exchange_partners import exchange_partners

        for name, shift in (("diamond", 0.5), ("diamond", 0.0), ("rocksalt", 0.5), ("breathing", 0.5)):
            with self.subTest(name=name, shift=shift):
                grid, hamiltonian, _abelian, reduction = _model(name, shift)
                values, vectors = np.linalg.eigh(hamiltonian.toarray())
                cut = _cut(values, 14)
                full = vectors[:, values < cut] @ vectors[:, values < cut].T
                partners = exchange_partners(reduction)
                maps = [np.arange(grid.size)] + [partners.row_map(c) for c in range(1, partners.cosets)]
                decomposition, found = _sector_states(grid, hamiltonian, reduction, cut)
                mixed = np.zeros_like(full)
                for representation, _values, sector_vectors in found:
                    weight = partners.weights[representation]
                    for column in range(sector_vectors.shape[1]):
                        state = decomposition.expand_vector(sector_vectors[:, column], representation)
                        if partners.images[representation]:
                            mixed += sum(np.outer(state[m], state[m]) for m in maps) * (weight / partners.cosets)
                        else:
                            mixed += weight * np.outer(state, state)
                self.assertLess(float(np.abs(mixed - full).max()), 1e-12)


class CompressedImageTests(unittest.TestCase):
    """The images of each state on as few columns as they span keep ``F F^T`` (host, NumPy in place of CuPy)."""

    def test_the_pair_terms_of_the_images_are_kept(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import compressed_images

        shim = SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray, asfortranarray=np.asfortranarray)
        rng = np.random.default_rng(7)
        rows = 60
        # state 4: five images in a three-dimensional space; state 9: two images of one line (signs); state 2: one
        basis = np.linalg.qr(rng.standard_normal((rows, 3)))[0]
        four = basis @ rng.standard_normal((3, 5))
        line = rng.standard_normal(rows)
        nine = np.column_stack([line, -line])
        two = rng.standard_normal((rows, 1))
        values = np.column_stack([four[:, :2], nine[:, :1], two, four[:, 2:], nine[:, 1:]])
        states = np.array([4, 4, 9, 2, 4, 4, 4, 9])
        compressed, kept = compressed_images(shim, values, states)
        self.assertEqual(sorted(kept.tolist()), [2, 4, 4, 4, 9])
        for state in (2, 4, 9):
            before = values[:, states == state]
            after = compressed[:, kept == state]
            np.testing.assert_allclose(after @ after.T, before @ before.T, atol=1e-12)
        # distinct states: nothing to combine, the block as it is
        same, same_states = compressed_images(shim, values[:, :4], np.array([1, 2, 3, 4]))
        np.testing.assert_array_equal(same, values[:, :4])
        np.testing.assert_array_equal(same_states, [1, 2, 3, 4])


class CellSwitchTests(unittest.TestCase):
    """``PARSEC_ORBITAL_GROUP_HYBRID_CELL`` and the cells it takes (host)."""

    @staticmethod
    def _problem(*, lattice=None, spin=False, periodicity=3, kpoints=False):
        lattice = np.diag([10.0, 10.0, 10.0]) if lattice is None else np.asarray(lattice, dtype=float)
        return SimpleNamespace(
            scf=SimpleNamespace(spin_polarized=spin, noncollinear=False, self_consistent_spin_orbit=False,
                                is_hybrid=True, is_meta_gga=False),
            periodic_cell=SimpleNamespace(lattice_vectors=lattice, dimensions=3),
            grid=SimpleNamespace(periodicity=periodicity),
            has_kpoint_sampling=kpoints,
        )

    def test_the_cells_it_takes(self) -> None:
        from parsec_python.acceleration import driver

        with patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_HYBRID_CELL": "auto", "PARSEC_ORBITAL_GROUP_HYBRID": "auto"}):
            self.assertIsNone(driver._weighted_cell_hybrid_refusal(self._problem()))
            self.assertIsNone(driver._weighted_hybrid_refusal(self._problem(), None))
            reason = "a hybrid functional of a periodic cell"
            self.assertEqual(driver._weighted_cell_hybrid_refusal(self._problem(spin=True)), reason)
            self.assertEqual(driver._weighted_cell_hybrid_refusal(self._problem(periodicity=2)), reason)
            oblique = [[10.0, 0.0, 0.0], [5.0, 8.66, 0.0], [0.0, 0.0, 10.0]]
            self.assertEqual(driver._weighted_cell_hybrid_refusal(self._problem(lattice=oblique)), reason)
            # several MPI ranks keep the abelian group whatever the cell
            self.assertEqual(
                driver._weighted_hybrid_refusal(self._problem(), SimpleNamespace(exchange=False)),
                "a hybrid functional on several MPI ranks",
            )
        with patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_HYBRID_CELL": "off"}):
            self.assertEqual(
                driver._weighted_hybrid_refusal(self._problem(), None), "a hybrid functional of a periodic cell"
            )
        with patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_HYBRID": "off", "PARSEC_ORBITAL_GROUP_HYBRID_CELL": "auto"}):
            self.assertEqual(driver._weighted_hybrid_refusal(self._problem(), None), "a hybrid functional")

    def test_every_sector_through_its_images(self) -> None:
        # PARSEC_WEIGHTED_EXCHANGE_IMAGES: auto (default) takes every solved sector through the coset images of its
        # states; off keeps the self form of the sectors whose representations are complete (the rocksalt cell has such
        # sectors)
        from parsec_python.acceleration.Hamiltonian.exchange_device import (
            WeightedExchange,
            weighted_exchange_images_setting,
        )

        _grid, _hamiltonian, _abelian, reduction = _model("rocksalt", 0.5)
        count = len(reduction.sector_weights)
        with patch.dict(os.environ, {"PARSEC_WEIGHTED_EXCHANGE_IMAGES": ""}):
            self.assertEqual(weighted_exchange_images_setting(), "auto")
            weighting = WeightedExchange(reduction)
            self.assertTrue(all(weighting.stands_for_images(s) for s in range(count)))
        with patch.dict(os.environ, {"PARSEC_WEIGHTED_EXCHANGE_IMAGES": "off"}):
            weighting = WeightedExchange(reduction)
            forms = [weighting.stands_for_images(s) for s in range(count)]
            self.assertEqual(forms, [bool(value) for value in weighting.partners.images])
            self.assertFalse(all(forms))
        with patch.dict(os.environ, {"PARSEC_WEIGHTED_EXCHANGE_IMAGES": "yes"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_WEIGHTED_EXCHANGE_IMAGES must be auto, on or off"):
                weighted_exchange_images_setting()
        # a cluster: the self form under auto (as before), the images of every sector under on
        from parsec_python.acceleration.tests.test_hybrid_weighted_device import _model as cluster_model

        _grid, _hamiltonian, _abelian, cluster = cluster_model("Td", 0.5)
        sectors = len(cluster.sector_weights)
        with patch.dict(os.environ, {"PARSEC_WEIGHTED_EXCHANGE_IMAGES": "auto"}):
            weighting = WeightedExchange(cluster)
            self.assertEqual([weighting.stands_for_images(s) for s in range(sectors)],
                             [bool(value) for value in weighting.partners.images])
        with patch.dict(os.environ, {"PARSEC_WEIGHTED_EXCHANGE_IMAGES": "on"}):
            self.assertTrue(all(WeightedExchange(cluster).stands_for_images(s) for s in range(sectors)))

    def test_the_guard_after_the_start_of_a_cell_carries_its_potential(self) -> None:
        # a partly filled degenerate level after the semilocal start: a cell hands the converged potential of that start
        # to the run of the abelian sectors (WeightedHybridAbandoned.warm_start), a cluster and other stages do not
        from parsec_python.acceleration.SCF.hybrid import (
            SEMILOCAL_START_STAGE,
            DeviceFockEngine,
            WeightedHybridAbandoned,
        )

        result = SimpleNamespace(
            sector_states=(np.array([0, 3]), np.array([1.0, 2.0]), np.array([1, 3])),
            eigenvalues=np.array([-1.0, -0.5, -0.5, -0.5]), occupations=np.array([1.0, 2 / 3, 2 / 3, 2 / 3]),
            spin=None, next_effective_potential=np.full(6, 0.25), hartree_potential=np.full(6, 0.5),
        )
        for cell, stage, carried in ((True, SEMILOCAL_START_STAGE, True), (True, "outer iteration 2", False),
                                     (False, SEMILOCAL_START_STAGE, False)):
            engine = object.__new__(DeviceFockEngine)
            engine.fixed_occupations = False
            engine.cell = cell
            with self.assertRaises(WeightedHybridAbandoned) as caught:
                engine.weighted_guard(result, stage)
            warm = caught.exception.warm_start
            self.assertEqual(warm is not None, carried, (cell, stage))
            if carried:
                np.testing.assert_array_equal(warm.input_potential, result.next_effective_potential)
                np.testing.assert_array_equal(warm.hartree_potential, result.hartree_potential)
                self.assertIsNone(warm.eigensolver_state)

    def test_the_values(self) -> None:
        from parsec_python.acceleration.Symmetry.weighted_inputs import weighted_input_setting, weighted_input_settings

        for value, expected in (("", "auto"), ("auto", "auto"), (" OFF ", "off")):
            with patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_HYBRID_CELL": value}):
                self.assertEqual(weighted_input_setting("hybrid_cell"), expected)
        with patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_HYBRID_CELL": "on"}):
            with self.assertRaisesRegex(ValueError, "PARSEC_ORBITAL_GROUP_HYBRID_CELL must be auto or off"):
                weighted_input_settings()


def _device_solver(grid, batch_size, *, screened=False):
    from parsec_python.acceleration.tests.test_exchange_translations import _device_solver as solver

    return solver(grid, batch_size, screened=screened)


@unittest.skipUnless(cupy_available(), "CuPy with a usable CUDA device is required")
class WeightedCellExchangeDeviceTests(unittest.TestCase):
    """``W``, ``E_x`` and the ACE of weighted sector orbitals of a cell against the full grid and the abelian sectors."""

    def _channels(self, cp, name, shift, *, smearing=None, empty=4, devices=(0,), count=12):
        from parsec_python.acceleration.Hamiltonian.exchange_device import (
            ChannelOrbitals,
            OrbitalSector,
            WeightedExchange,
        )

        grid, hamiltonian, abelian, reduction = _model(name, shift)
        values, vectors = np.linalg.eigh(hamiltonian.toarray())
        cut = _cut(values, count)
        reached = int(np.flatnonzero(_occupation(values, cut, smearing) > 1.0e-12)[-1]) + 1
        top = _cut(values, max(reached, int(np.searchsorted(values, cut))) + empty)

        def sector_channel(reduction, weighted):
            decomposition, found = _sector_states(grid, hamiltonian, reduction, top)
            weighting = WeightedExchange(reduction) if weighted else None
            sectors, occupations, start = [], [], 0
            for index, (representation, sector_values, sector_vectors) in enumerate(found):
                size = sector_values.size
                device = int(devices[index % len(devices)])
                with cp.cuda.Device(device):
                    basis = cp.ascontiguousarray(cp.asarray(sector_vectors))
                sectors.append(
                    OrbitalSector(
                        representation, device, basis, np.arange(size), np.arange(start, start + size),
                        _expansion(decomposition, representation),
                    )
                )
                weight = 1.0 if weighting is None else weighting.sector_weight(representation)
                occupations.append(_occupation(sector_values, cut, smearing) * weight)
                start += size
            occupations = np.concatenate(occupations)
            if weighting is None:
                return ChannelOrbitals(tuple(sectors), occupations, 2.0, int(grid.size),
                                       float(grid.volume_element)), decomposition, found
            return (
                weighting.channel(tuple(sectors), occupations, 2.0, int(grid.size), float(grid.volume_element)),
                decomposition,
                found,
            )

        weighted = sector_channel(reduction, True)
        plain = sector_channel(abelian, False)
        occupied = np.flatnonzero(_occupation(values, cut, smearing) > 1.0e-12)
        targets = []
        decomposition, found = weighted[1], weighted[2]
        for representation, _values, sector_vectors in found:
            for column in range(sector_vectors.shape[1]):
                targets.append(decomposition.expand_vector(sector_vectors[:, column], representation))
        columns = np.column_stack([vectors[:, occupied]] + [np.column_stack(targets)])
        full_occupations = np.concatenate([_occupation(values[occupied], cut, smearing), np.zeros(len(targets))])
        with cp.cuda.Device(int(devices[0])):
            block = cp.asfortranarray(cp.asarray(columns))
        full = ChannelOrbitals(
            (OrbitalSector(None, int(devices[0]), block, np.arange(columns.shape[1]), np.arange(columns.shape[1]), None),),
            full_occupations, 2.0, int(grid.size), float(grid.volume_element),
        )
        return grid, weighted[0], plain[0], full, occupied.size

    def check(self, name, shift, *, smearing=None, devices=(0,), screened=False, tolerance=1e-11,
              paths=("translations", "pool", "tiles")):
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.exchange_device import (
            apply_device_exchange,
            compress_device_exchange,
        )

        grid, weighted, plain, full, occupied = self._channels(cp, name, shift, smearing=smearing, devices=devices)
        self.assertTrue(weighted.images)
        solvers = _device_solver(grid, 4, screened=screened)
        reference = apply_device_exchange(full, solvers, (int(devices[0]),), columns="all")
        with cp.cuda.Device(int(devices[0])):
            reference_w = cp.asnumpy(reference.applied[0])[:, occupied:]
        scale = float(np.abs(reference_w).max())
        abelian = apply_device_exchange(plain, solvers, devices, columns="all")
        expected_paths = {
            "translations": Counter({"translations": 2}),
            "pool": Counter({"pool": 2, "full": 2}),
            "tiles": Counter({"full": 2}),
        }
        environments = {
            "translations": {"PARSEC_CUPY_EXCHANGE_TRANSLATIONS": "auto", "PARSEC_CUPY_EXCHANGE_POOL": "auto"},
            "pool": {"PARSEC_CUPY_EXCHANGE_TRANSLATIONS": "off", "PARSEC_CUPY_EXCHANGE_POOL": "auto"},
            "tiles": {"PARSEC_CUPY_EXCHANGE_TRANSLATIONS": "auto", "PARSEC_CUPY_EXCHANGE_POOL": "off"},
        }
        results = {}
        for path, environment in environments.items():
            if path not in paths:
                continue
            solvers.take_paths()
            with patch.dict(os.environ, environment):
                first = apply_device_exchange(weighted, solvers, devices, columns="occupied")
                application = apply_device_exchange(weighted, solvers, devices, columns="all", known=first)
            self.assertEqual(solvers.take_paths(), expected_paths[path], path)
            column = 0
            for index, sector in enumerate(weighted.sectors):
                with cp.cuda.Device(sector.device):
                    unfolded = cp.asnumpy(sector.expansion.unfold(cp, cp.asfortranarray(application.applied[index])))
                for local in range(sector.local.size):
                    error = float(np.abs(unfolded[:, local] - reference_w[:, column]).max())
                    self.assertLess(error, tolerance * scale, (name, shift, path, index, local))
                    column += 1
            self.assertAlmostEqual(application.energy, reference.energy, delta=tolerance * abs(reference.energy))
            self.assertAlmostEqual(application.energy, abelian.energy, delta=tolerance * abs(reference.energy))
            results[path] = application
        # the translation classes and the pooled block take the images of a state on the columns they span
        # (compressed_images): fewer pairs than the tiles, which read every image; with whole occupations fewer than the
        # abelian sectors solve (the Fermi tail of a smeared level brings more occupied states, each with its images)
        first = results.get("translations", results["pool"])
        self.assertLess(results["pool"].pair_solves, results["tiles"].pair_solves)
        if "translations" in results:
            self.assertLess(results["translations"].pair_solves, results["tiles"].pair_solves)
        if smearing is None and (not weighted.weighting.every_image or name != "breathing"):
            # (the cell of Td about an atom has sectors of complete representations, whose images add pairs)
            self.assertLess(first.pair_solves, abelian.pair_solves)
        # the ACE of every weighted sector gives E_x of its own orbitals back (to the asymmetry of M)
        operator = compress_device_exchange(first, fraction=0.25)
        band = operator.band_energy(weighted, scaled=False)
        bound = max(1.0e-10, 10.0 * operator.asymmetry) * abs(operator.energy)
        self.assertAlmostEqual(band, 2.0 * operator.energy, delta=bound)
        abelian_operator = compress_device_exchange(abelian, fraction=0.25)
        self.assertAlmostEqual(
            abelian_operator.band_energy(plain, scaled=False), band,
            delta=bound + 10.0 * abelian_operator.asymmetry * abs(operator.energy),
        )

    def test_diamond(self) -> None:
        for shift in (0.5, 0.0):
            with self.subTest(shift=shift):
                self.check("diamond", shift)

    def test_a_point_group_about_an_atom(self) -> None:
        # Td about an atom of the cell, no translation: the pooled block (no half-cell translation) and the tiles
        grid, _hamiltonian, _abelian, reduction = _model("breathing", 0.5)
        self.assertIsNone(reduction.full_translations)
        self.assertEqual(len(reduction.full_operations), 24)
        self.check("breathing", 0.5, paths=("pool", "tiles"))

    def test_rocksalt_screened_kernel_and_smeared_occupations(self) -> None:
        self.check("rocksalt", 0.5, screened=True)
        self.check("diamond", 0.5, smearing=0.05, tolerance=1e-10)

    def test_every_device(self) -> None:
        import cupy as cp

        count = int(cp.cuda.runtime.getDeviceCount())
        if count < 2:
            self.skipTest("one device")
        from parsec_python.acceleration.Hamiltonian import exchange_translations as translations

        with patch.object(translations, "SMALL_BUILD_POINTS", 0.0):
            self.check("diamond", 0.5, devices=tuple(range(min(count, 4))))


if __name__ == "__main__":
    unittest.main()
