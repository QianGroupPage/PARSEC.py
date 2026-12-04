"""LDA+U in the k-point loops (Bloch projectors, k-summed occupations).

PARSEC builds the occupation matrices of every iteration but the first from
the orbitals of the iteration before (``parsec.F90:1135``, ``calcden.f90z``)
and adds ``sum_(m,m') |phi_m> D_(m,m') <phi_m'|`` to the Hamiltonian of every
k-point (``plusu.f90z``).  Its k-point forms are wrong (the projector offset
of ``plusu.f90z`` never advances past the first atom and ``calcden.f90z``
projects without the Bloch phases), so the k-point loops of this port use the
correct Bloch form of :mod:`parsec_python.Hamiltonian.hubbard`:

* the projectors of k-point ``k`` carry ``exp(-i k.(r + L))``
  (:func:`~parsec_python.Hamiltonian.hubbard.build_hubbard_projectors` with
  ``k_point``), built once per k-point;
* ``N^s = sum_k w_k sum_n f_nks <phi|psi_nks><psi_nks|phi>`` is summed over the
  k-points of every channel, its real part kept (time reversal of collinear
  spin) and, for an irreducible wedge of a space group, averaged over the
  group with the rotation of the d harmonics;
* one ``D^s`` from that ``N`` serves every k-point of the channel.

A k-point Hamiltonian with the term is a :class:`BlochHubbardHamiltonian`.
The device workers of the acceleration package apply it on their device
(``acceleration/Hamiltonian/device_bloch.py``: ``P_k D P_k^H`` beside the KB
term), and :meth:`KPointHubbard.occupation` forms ``N_k`` where the orbitals
are (``xp``), so LDA+U takes the backend every k-point loop takes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .kpoint_solver import whole_orbitals
from ..Hamiltonian.hubbard import (
    HubbardOperator,
    HubbardProjectors,
    HubbardTerms,
    build_hubbard_projectors,
    hubbard_atom_permutations,
    hubbard_replica_lattice,
    hubbard_symmetry_lattice,
    hubbard_terms,
    kpoint_occupation_matrix,
    symmetrize_occupations,
    time_reversal_occupations,
)


@dataclass(frozen=True)
class BlochHubbardHamiltonian:
    """A k-point (or band) Hamiltonian plus its LDA+U term ``P_k D P_k^H``."""

    base: object
    hubbard: HubbardOperator

    @property
    def shape(self) -> tuple[int, int]:
        return self.base.shape

    def apply(self, vectors: np.ndarray) -> np.ndarray:
        result = np.asarray(self.base.apply(vectors))
        return result + self.hubbard.apply(vectors)

    def as_linear_operator(self):
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator(
            self.shape,
            matvec=self.apply,
            matmat=self.apply,
            rmatvec=self.apply,
            dtype=complex,
        )


def kpoint_backend(system) -> str | None:
    """The k-point backend a loop of ``system`` asks for: ``None``, the default one.

    LDA+U once kept its loops on the CPU, when the device workers had no
    LDA+U term; they apply it now (see the module text).
    """

    return None


def reduced_kpoint_set(problem, group) -> bool:
    """Whether the k-points of ``problem`` are a set reduced by ``group``, whose stars the occupation matrices complete.

    A ``Monkhorst_Pack_Shift`` mesh (Fortran's ``irrbz``, as before), and a k-point list whose density the run averages
    over the group (``Symmetrize_Charge_Density``) where the list has unequal weights (a written wedge, the wedge of
    ``Kpoint_Method: generalized``, the test of ``Forces.periodic.reduced_kpoint_operations``) or is not mapped onto
    itself by the group (a wedge of equal weights).  Before 2026-11-28 only the mesh was averaged: a weighted list
    with LDA+U summed the occupation matrices of its own points alone (Cu4 U 4 eV, 1.5e-3 Ry off its mesh).  A whole
    mesh written as a list, and a list whose density is not averaged, keep their sums.
    """

    if getattr(problem, "monkhorst_pack_shift", None) is not None:
        return True
    points = getattr(problem, "kpoints", None)
    scf = getattr(problem, "scf", None)
    if points is None or not getattr(scf, "symmetrize_density", False):
        return False
    weights = np.asarray(getattr(problem, "kpoint_weights", None), dtype=float).reshape(-1)
    if weights.size > 1 and np.any(weights != weights[0]):
        return True
    from ..Grid.kpoints import list_preserving_operations

    kept = list_preserving_operations(group, points, weights, problem.periodic_cell.lattice_vectors)
    return kept.order < group.order


@dataclass
class KPointHubbard:
    """The LDA+U state of one k-point loop.

    ``k_points`` are the Cartesian k-points of the loop; ``operations`` the
    group average of :func:`~parsec_python.Hamiltonian.hubbard.symmetrize_occupations`
    (``None``: none).  The Bloch projectors are built on first use (in the
    worker that owns the k-point) and kept.
    """

    system: object
    k_points: np.ndarray
    operations: list | None = None
    _projectors: dict = field(default_factory=dict, repr=False)
    # Per k-point, the support rows and values of every atom's five
    # projectors (host), and their copies on the devices that hold orbitals.
    _blocks: dict = field(default_factory=dict, repr=False)
    _device_blocks: dict = field(default_factory=dict, repr=False)

    @classmethod
    def for_system(cls, system, k_points: np.ndarray) -> "KPointHubbard | None":
        """The state of ``system``'s LDA+U atoms, ``None`` without LDA+U."""

        projectors: HubbardProjectors | None = getattr(system, "hubbard", None)
        if projectors is None:
            return None
        problem = system.input
        operations = None
        group = getattr(problem, "space_group", None)
        if group is not None and group.order > 1 and reduced_kpoint_set(problem, group):
            # An irreducible wedge of the space group (irrbz.f90, or a reduced
            # list): complete the stars by the group average of the occupation
            # matrices (the group of a wire or slab is that of alatt).
            operations = hubbard_atom_permutations(
                system.atoms,
                projectors.atom_indices,
                hubbard_symmetry_lattice(system),
                group,
            )
        return cls(system=system, k_points=np.asarray(k_points, dtype=float), operations=operations)

    @property
    def template(self) -> HubbardProjectors:
        return self.system.hubbard

    def projectors(self, k_index: int) -> HubbardProjectors:
        cached = self._projectors.get(k_index)
        if cached is None:
            system = self.system
            # Replicas along the periodic vectors (a wire or slab: those
            # alone, nreplica(1:pbc%per) = 1 of upot.F90).
            cached = build_hubbard_projectors(
                system.grid,
                system.atoms,
                system.pseudopotentials,
                system.input.pseudopotentials,
                hubbard_replica_lattice(system),
                k_point=self.k_points[k_index],
            )
            self._projectors[k_index] = cached
        return cached

    def hamiltonian(self, base, k_index: int, potential_matrices: np.ndarray | None):
        """``base`` plus the term of ``potential_matrices`` (``None``: ``base``)."""

        if potential_matrices is None:
            return base
        return BlochHubbardHamiltonian(
            base, HubbardOperator(self.projectors(k_index), potential_matrices)
        )

    def occupation(
        self, k_index: int, vectors, occupations, weight: float, xp=np
    ) -> np.ndarray:
        """``w_k N_k`` of one k-point and channel (complex, host ``(atoms, 5, 5)``).

        ``vectors`` are the orbitals of the whole grid where the worker keeps
        them: host arrays (``xp`` NumPy) or device arrays of the array module
        ``xp``, where ``N_k`` is formed on the device from the support rows of
        every atom (:meth:`_device_occupation`) and only the matrices come back.
        """

        grid_size = int(self.system.grid.size)
        if xp is np:
            return kpoint_occupation_matrix(
                self.projectors(k_index),
                whole_orbitals(vectors, grid_size, "LDA+U"),
                occupations,
                weight,
            )
        if int(vectors.shape[0]) != grid_size:
            whole_orbitals(vectors, grid_size, "LDA+U")  # refuses a block of grid rows
        return float(weight) * self._device_occupation(k_index, vectors, occupations, xp)

    def occupation_with(self, projectors: HubbardProjectors, vectors, occupations, weight: float, xp=np) -> np.ndarray:
        """``w_k N`` of orbitals ``vectors`` on the rows of ``projectors`` (complex, host ``(atoms, 5, 5)``): the
        states of a sector of a k-point with the projectors reduced to its rows
        (``acceleration/SCF/kpoint_sectors.py``, ``PARSEC_KPOINT_SECTOR_LDAU``), host or device orbitals as
        :meth:`occupation` takes them."""

        if xp is np or isinstance(vectors, np.ndarray):
            return kpoint_occupation_matrix(projectors, np.asarray(vectors), occupations, weight)
        return float(weight) * self._device_occupation(None, vectors, occupations, xp, projectors=projectors)

    def _atom_blocks(self, k_index, projectors: HubbardProjectors | None = None):
        """``(rows, values)`` of every LDA+U atom at k-point ``k_index``: its support rows and the
        ``(rows, 5)`` values of its five Bloch projectors there (of ``projectors`` where given: the rows of a
        sector, kept with that object)."""

        key = k_index if projectors is None else ("rows", id(projectors))
        found = self._blocks.get(key)
        if found is not None and (projectors is None or found[0] is projectors):
            return found[1]
        blocks = _atom_blocks_of(self.projectors(k_index) if projectors is None else projectors, self.template.atom_count)
        self._blocks[key] = (projectors, blocks)
        return blocks

    def _device_occupation(self, k_index, vectors, occupations, xp, projectors: HubbardProjectors | None = None):
        """``N_k = sum_n f_n <phi|u_n><u_n|phi>`` of device orbitals (index order of
        :func:`~parsec_python.Hamiltonian.hubbard.occupation_matrices`), with the projectors of k-point ``k_index``
        or ``projectors``."""

        occupations = np.asarray(occupations, dtype=np.float64)
        occupied = np.flatnonzero(occupations != 0.0)
        atoms = self.template.atom_count
        if occupied.size == 0:
            return np.zeros((atoms, 5, 5), dtype=np.complex128)
        device = getattr(getattr(vectors, "device", None), "id", None)
        key = (k_index if projectors is None else ("rows", id(projectors)), device)
        found = self._device_blocks.get(key)
        if found is not None and (projectors is None or found[0] is projectors):
            blocks = found[1]
        else:
            blocks = [
                (xp.asarray(rows), xp.asarray(values.conj().T))
                for rows, values in self._atom_blocks(k_index, projectors)
            ]
            self._device_blocks[key] = (projectors, blocks)
        return _occupation_of_blocks(blocks, vectors, occupations, occupied, xp)

    def terms(self, summed: Sequence[np.ndarray]) -> HubbardTerms:
        """``D`` and ``E_U`` of the k-summed matrices of every channel, up first."""

        matrices = np.stack([time_reversal_occupations(block) for block in summed])
        if self.operations is not None:
            matrices = symmetrize_occupations(matrices, self.operations)
        return hubbard_terms(self.template, list(matrices))


def _atom_blocks_of(projectors: HubbardProjectors, atom_count: int) -> list:
    """``(rows, values)`` of every LDA+U atom of ``projectors``: its support rows and the ``(rows, 5)`` values of its
    five projectors there."""

    matrix = projectors.projectors.tocsc()
    blocks = []
    for atom in range(int(atom_count)):
        columns = matrix[:, 5 * atom : 5 * atom + 5].tocsr()
        rows = np.flatnonzero(np.diff(columns.indptr))
        blocks.append((rows, np.asarray(columns[rows].toarray(), dtype=np.complex128)))
    return blocks


def _occupation_of_blocks(blocks, vectors, occupations: np.ndarray, occupied: np.ndarray, xp) -> np.ndarray:
    """``sum_n f_n <phi|u_n><u_n|phi>`` of device orbitals from the device ``(rows, P^H)`` of every atom (``occupied``:
    the indices of the nonzero occupations, at least one)."""

    selected = vectors[:, : int(occupied[-1]) + 1]
    weights = xp.asarray(occupations[: int(occupied[-1]) + 1])
    dots = xp.stack([adjoint @ selected[rows] for rows, adjoint in blocks])
    matrices = xp.einsum("amn,akn->akm", dots * weights[None, None, :], dots.conj())
    host = getattr(matrices, "get", None)
    return np.asarray(host() if host is not None else matrices, dtype=np.complex128)


class SectorOccupation:
    """:meth:`KPointHubbard.occupation_with` without the state of a loop: ``w N`` of the states of a sector from the
    projectors reduced to its rows (``HubbardProjectors``, whose atoms are those of the loop), the device copies of their
    atom blocks kept by projectors.  The worker processes of the k-point sectors
    (``acceleration/SCF/kpoint_processes.py``) form the occupation matrices of their sectors with it: the same
    operations as the loop's own method, so the same numbers."""

    def __init__(self) -> None:
        self._blocks: dict[int, tuple] = {}  # id(projectors) -> (projectors, host blocks)
        self._device_blocks: dict[tuple, tuple] = {}  # (id(projectors), device) -> (projectors, device blocks)

    def __call__(self, projectors: HubbardProjectors, vectors, occupations, weight: float, xp=np) -> np.ndarray:
        if xp is np or isinstance(vectors, np.ndarray):
            return kpoint_occupation_matrix(projectors, np.asarray(vectors), occupations, weight)
        occupations = np.asarray(occupations, dtype=np.float64)
        occupied = np.flatnonzero(occupations != 0.0)
        atoms = projectors.atom_count
        if occupied.size == 0:
            return float(weight) * np.zeros((atoms, 5, 5), dtype=np.complex128)
        device = getattr(getattr(vectors, "device", None), "id", None)
        found = self._device_blocks.get((id(projectors), device))
        if found is not None and found[0] is projectors:
            blocks = found[1]
        else:
            host = self._blocks.get(id(projectors))
            if host is None or host[0] is not projectors:
                host = (projectors, _atom_blocks_of(projectors, atoms))
                self._blocks[id(projectors)] = host
            blocks = [(xp.asarray(rows), xp.asarray(values.conj().T)) for rows, values in host[1]]
            self._device_blocks[(id(projectors), device)] = (projectors, blocks)
        return float(weight) * _occupation_of_blocks(blocks, vectors, occupations, occupied, xp)


class SectorHubbardPart:
    """The ``hubbard_part`` of the sector geometry of a k-point loop with LDA+U (``PARSEC_KPOINT_SECTOR_LDAU``):
    ``part(task, projectors, vectors, occupations, xp)`` is ``{name: w N}`` of the states of a sector of task ``task``
    with the projectors reduced to its rows, ``labels(task)`` the ``(name, w)`` of the task (the part of the density and
    the weight of its k-point).  :meth:`recipe` gives a worker process of the sectors what it needs besides the
    projectors (:class:`SectorOccupation`)."""

    def __init__(self, hubbard: KPointHubbard, labels) -> None:
        self.hubbard = hubbard
        self._labels = labels

    def __call__(self, task: int, projectors: HubbardProjectors, vectors, occupations, xp=np) -> dict:
        name, weight = self._labels(task)
        return {name: self.hubbard.occupation_with(projectors, vectors, occupations, weight, xp=xp)}

    def recipe(self, task: int) -> tuple[str, float]:
        name, weight = self._labels(task)
        return str(name), float(weight)


__all__ = ["BlochHubbardHamiltonian", "KPointHubbard", "SectorHubbardPart", "SectorOccupation", "kpoint_backend"]
