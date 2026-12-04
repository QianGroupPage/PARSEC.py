"""LDA+U on the ranks of the MPI full-SCF runner (``PARSEC_MPI_LDAU``).

One process holds the LDA+U term of ``upot.F90`` in its device Hamiltonians
(:class:`..Hamiltonian.hubbard_device.DeviceHubbard`): the fifteen expansion
columns of every LDA+U atom behind the KB columns of every operator, whose
coefficients ``D`` it writes before each solve, and the occupation matrices
``N`` formed from the bases of every sector it solves.  On the ranks of the
runner (:class:`..experimental.mpi_scf.MPISectorContext`) the sectors are
divided among the ranks and only the root runs the SCF loop; three commands
of the sector context carry the term there (:class:`HubbardService` on every
rank, :class:`MPIDeviceHubbard` on the root):

``hubbard_bind``
    ``D`` of the channel the root solves next, written by every rank into the
    operators of its sectors (the two channels of a spin loop share the
    operators: each channel's matrices go in before its solve, as in one
    process);
``hubbard_occupations``
    ``sum_n f_n <phi_a,m|psi_n><psi_n|phi_a,m'>`` of the selected states of
    each channel over the sector bases of each rank (the saved subspaces of
    its sector solvers, which hold the states of the last solve, as the
    nonlocal forces read them), summed over the ranks; the root turns the
    matrices of the representatives of the atom orbits onto the other atoms
    (:class:`..Hamiltonian.hubbard_device.HubbardOrbits`) and averages them
    over the full group of weighted sectors
    (:class:`..Hamiltonian.hubbard_device.HubbardGroupAverage`) as one process
    does;
``hubbard_forces``
    the same with the gradients of the projectors (every LDA+U atom), from
    which the root forms the LDA+U forces.

A basis that the ranks of a group share by columns adds the columns of each
rank (``Eigensolvers/mpi_shared_basis.SharedBasis``); a basis that every rank
of a group holds whole (after a CHEBDAV first solve) is added by the group's
first rank alone, as the density and the nonlocal forces are
(``MPISectorContext.whole_basis_sectors``).  The parts of the ranks are summed
by an ``Allreduce``, so the matrices agree with those of one process to the
rounding of the reduction.

``auto`` (the default since 2026-11-29): LDA+U (``J = 0``) of a cluster and of
a bulk orthorhombic cell at the Gamma point on the ranks of the runner, in the
sectors the runner takes for them (a spin run under the opt-in
``PARSEC_LDAU_SPIN_SECTORS``, as in one process), with its forces and
relaxations.  ``off``: refused on the ranks as before (one process,
``--serial-control``).

Units Ry, bohr; projectors and orbitals carry PARSEC's ``sqrt(h^3)``.
"""

from __future__ import annotations

import os
from time import perf_counter
from typing import Any

import numpy as np

SWITCH = "PARSEC_MPI_LDAU"
DEFAULT = "auto"
_SETTINGS = ("auto", "off")


def mpi_ldau_setting() -> str:
    """``PARSEC_MPI_LDAU``: ``auto`` (the default) or ``off`` (``0``, ``false``, ``no`` mean ``off``); another value
    is an error before the SCF."""

    value = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if value in {"0", "false", "no"}:
        value = "off"
    if value not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be auto or off, not {value!r}")
    return value


def channel_selection(wavefunctions, occupations, channel: int | None) -> tuple:
    """``(channel, sectors, sector columns, occupations)`` of the selected states of one channel.

    The occupations are those that :meth:`..Hamiltonian.hubbard_device.DeviceHubbard._channel_blocks` takes: the
    orbitals of a result of weighted sectors list every partner, whose occupations are summed back per solved state
    (or the solved occupations a shared level keeps).  The sector bases themselves stay on the ranks.
    """

    from ..Eigensolvers.symmetry import CuPySymmetryOrbitals

    if not isinstance(wavefunctions, CuPySymmetryOrbitals):
        raise TypeError("LDA+U on the MPI ranks reads the orbitals of the symmetry sectors")
    occupations = np.asarray(occupations, dtype=np.float64)
    repeats = getattr(wavefunctions, "state_weights", None)
    if repeats is not None:
        repeats = np.asarray(repeats, dtype=np.int64)
        solved = getattr(wavefunctions, "state_occupations", None)
        if solved is not None and occupations.size in {int(repeats.sum()), repeats.size}:
            occupations = np.asarray(solved, dtype=np.float64)
        elif occupations.size == int(repeats.sum()) and occupations.size != repeats.size:
            starts = np.concatenate(([0], np.cumsum(repeats)[:-1]))
            occupations = np.add.reduceat(occupations, starts)
    if wavefunctions.representation_columns is None:
        raise RuntimeError("the symmetry orbitals of this iteration name no sector columns")
    if any(item is not None for item in (getattr(wavefunctions, "sector_expansions", None) or ())):
        raise NotImplementedError(
            "LDA+U reads the sector orbitals on the rows of their sectors; units of irreducible "
            "representations on partner rows (PARSEC_ORBITAL_IRREP_ROWS=partner) are not supported with it "
            "(PARSEC_ORBITAL_IRREP_ROWS=sector)"
        )
    representations = np.ascontiguousarray(wavefunctions.representations, dtype=np.int32)
    columns = np.ascontiguousarray(wavefunctions.representation_columns, dtype=np.int32)
    if occupations.shape != representations.shape:
        raise ValueError("the occupations differ in count from the selected states")
    return (None if channel is None else int(channel), representations, columns,
            np.ascontiguousarray(occupations, dtype=np.float64))


def _channel_solvers(solver, channel):
    """The sector solvers of ``channel`` (``None``: the only one) of the symmetry eigensolver of a rank."""

    if channel is None:
        return solver._solvers
    if getattr(solver, "_spin_channels", None) is None:
        if int(channel) != 0:
            raise RuntimeError("the sector solver of this rank serves no second spin channel")
        return solver._solvers
    return solver._channel_value(int(channel), "_solvers")


class HubbardService:
    """The LDA+U commands of one rank (``hubbard_*``, :meth:`..experimental.mpi_scf.MPISectorContext._apply`).

    ``device`` is the :class:`..Hamiltonian.hubbard_device.DeviceHubbard` of the rank's prepared system,
    ``reference_of()`` the reference system of the present structure (the driver's ``move_atoms`` rebinds it).
    """

    def __init__(self, device, reference_of) -> None:
        self.device = device
        self.reference_of = reference_of

    def handle(self, command: str, payload, solver, context):
        if command == "hubbard_bind":
            self.device.bind(None if payload is None else np.asarray(payload, dtype=np.float64))
            return None
        if command == "hubbard_occupations":
            return self._sums(solver, context, str(payload["kind"]), payload["selections"], None)
        if command == "hubbard_forces":
            gradients = self._gradients()
            try:
                return self._sums(solver, context, "P", payload["selections"], gradients)
            finally:
                self.device._drop_gradients()
        raise ValueError(f"unknown LDA+U command: {command}")

    def _gradients(self):
        from parsec_python.Forces.hubbard_force import build_hubbard_projector_gradients
        from parsec_python.Hamiltonian.hubbard import hubbard_replica_lattice

        reference = self.reference_of()
        return build_hubbard_projector_gradients(
            reference.grid,
            self.device.projectors,
            reference.atoms,
            reference.pseudopotentials,
            hubbard_replica_lattice(reference),
        )

    def _sums(self, solver, context, kind: str, selections, gradients) -> np.ndarray:
        """``(channels, atoms, 5, 5)`` of the products of this rank's sectors; with ``gradients``
        ``(channels, 4, atoms, 5, 5)``: the occupations, then the three slopes."""

        from parsec_python.Hamiltonian.hubbard import HUBBARD_ORBITALS

        device = self.device
        if kind not in ("P", "R") or (kind == "R" and device.orbits is None):
            raise ValueError(f"LDA+U columns {kind!r} are not held by the sector operators of this rank")
        atoms = device._left_atoms(kind)
        shape = (atoms, HUBBARD_ORBITALS, HUBBARD_ORBITALS)
        found = []
        for channel, representations, columns, occupations in selections:
            representations = np.asarray(representations, dtype=np.int32)
            columns = np.asarray(columns, dtype=np.int32)
            solvers = _channel_solvers(solver, channel)
            # (a basis of a group that this rank holds whole is added by the group's first rank alone)
            occupations = np.asarray(
                context._counted_occupations(solvers, representations, np.asarray(occupations, dtype=np.float64)),
                dtype=np.float64,
            )
            occupation = np.zeros(shape, dtype=np.float64)
            slopes = np.zeros((3,) + shape, dtype=np.float64)
            for sector in context.owned_sectors:
                selected = np.flatnonzero(representations == int(sector))
                if not selected.size:
                    continue
                weights = occupations[selected]
                if not np.any(weights != 0.0):
                    continue
                if not np.array_equal(columns[selected], np.arange(selected.size)):
                    raise RuntimeError("the selected states of a sector are not its leading columns")
                state = getattr(solvers[int(sector)], "device_state", None)
                if state is None:
                    raise RuntimeError("a sector no longer holds the orbitals of the last SCF iteration")
                part = device._products(
                    int(sector), state.subspace.vectors, weights, getattr(state.subspace, "handover", None),
                    gradients, kind,
                )
                occupation = occupation + part[0]
                if gradients is not None:
                    slopes = slopes + part[1]
            found.append(occupation if gradients is None else np.concatenate([occupation[None], slopes]))
        return np.ascontiguousarray(np.stack(found), dtype=np.float64)


class MPIDeviceHubbard:
    """The LDA+U term of the root of the runner: :class:`..Hamiltonian.hubbard_device.DeviceHubbard` whose
    coefficients, occupation matrices and forces are commands to every rank (the module text).  Every other
    attribute is that of the root's own term (``inner``)."""

    def __init__(self, inner, context, solver) -> None:
        self.inner = inner
        self.context = context
        self.solver = solver

    def __getattr__(self, name: str):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    # ----- geometry and the term in the Hamiltonian ---------------------------

    def move(self, moved):
        return self.inner.move(moved)

    def bind(self, potentials) -> None:
        """``D`` (``(atoms, 5, 5)``, ``None``: zero) on the devices of every rank."""

        context = self.context
        if context.stopped:
            # (no rank serves commands any longer: the root's own operators alone)
            self.inner.bind(potentials)
            return
        # (the root's own operators are written by its service, which counts bind_seconds)
        payload = None if potentials is None else np.ascontiguousarray(potentials, dtype=np.float64)
        context.execute(self.solver, "hubbard_bind", payload)

    def hamiltonian(self, backend, effective_potential, term):
        """Bind ``D`` of ``term`` (``None``: zero) on every rank and the local potential."""

        self.bind(None if term is None else term.potentials)
        return backend.bind(effective_potential)

    # ----- occupation matrices --------------------------------------------------

    def _spin(self) -> bool:
        return getattr(self.solver, "_spin_channels", None) is not None

    def _matrices(self, orbitals) -> list[np.ndarray]:
        started = perf_counter()
        inner = self.inner
        kind = "R" if inner.orbits is not None else "P"
        spin = self._spin()
        selections = [
            channel_selection(vectors, weights, index if spin else None)
            for index, (vectors, weights) in enumerate(orbitals)
        ]
        summed = self.context.execute(self.solver, "hubbard_occupations", {"kind": kind, "selections": selections})
        matrices = []
        for matrix in summed:
            matrix = np.asarray(matrix, dtype=np.float64)
            if kind == "R":
                matrix = inner.orbits.expand(matrix)
            if inner.average is not None:
                # weighted sectors: the matrices of every partner (HubbardGroupAverage)
                matrix = inner.average.occupations(matrix)
            matrices.append(matrix)
        inner.occupation_seconds += perf_counter() - started
        return matrices

    def occupation_matrices(self, wavefunctions, occupations, gradients=None):
        """``N`` of one channel (``(atoms, 5, 5)``), summed over the sectors of every rank."""

        if gradients is not None:
            raise NotImplementedError("the LDA+U slopes on the MPI ranks are formed by forces()")
        return self._matrices([(wavefunctions, occupations)])[0]

    def terms(self, wavefunctions, occupations):
        """``calcden.f90z`` of the orbitals of each channel, up first, over the sectors of every rank."""

        from parsec_python.Hamiltonian.hubbard import hubbard_terms

        return hubbard_terms(self.inner.projectors, self._matrices(list(zip(wavefunctions, occupations))))

    # ----- forces ---------------------------------------------------------------

    def forces(self, system, result) -> np.ndarray:
        """The LDA+U forces (``(atoms, 3)``, Ry/bohr) of a converged result: those of
        :meth:`..Hamiltonian.hubbard_device.DeviceHubbard.forces` with the products of every rank,
        ``F_a = (2/nspin) sum_s sum_(m,k) D^s_(m,k) (A^s_c[a,m,k] + A^s_c[a,k,m])``."""

        from parsec_python.Hamiltonian.hubbard import hubbard_terms

        from ..Hamiltonian.hubbard_device import require_symmetric_term

        inner = self.inner
        require_symmetric_term(inner.projectors)
        channels = getattr(result, "spin", None)
        orbitals = (
            [(result.wavefunctions, result.occupations)]
            if channels is None
            else [(channel.wavefunctions, channel.occupations) for channel in channels]
        )
        spin = channels is not None
        selections = [
            channel_selection(vectors, weights, index if spin else None)
            for index, (vectors, weights) in enumerate(orbitals)
        ]
        summed = self.context.execute(self.solver, "hubbard_forces", {"selections": selections})
        occupations = []
        for item in summed:
            matrix = np.asarray(item[0], dtype=np.float64)
            if inner.average is not None:
                matrix = inner.average.occupations(matrix)
            occupations.append(matrix)
        terms = hubbard_terms(inner.projectors, occupations)
        factor = 2.0 / len(orbitals)
        indices = list(inner.projectors.atom_indices)
        hubbard = np.zeros((len(indices), 3), dtype=np.float64)
        for spin_index, item in enumerate(summed):
            matrix = terms.potentials[spin_index]
            slopes = np.asarray(item[1:], dtype=np.float64)
            for axis in range(3):
                value = np.einsum("amk,amk->a", matrix, slopes[axis]) + np.einsum(
                    "amk,akm->a", matrix, slopes[axis]
                )
                hubbard[:, axis] += factor * value
        if inner.average is not None:
            # weighted sectors: the forces of every partner (HubbardGroupAverage)
            hubbard = inner.average.forces(hubbard)
        forces = np.zeros((len(system.atoms), 3), dtype=np.float64)
        forces[indices] += hubbard
        return forces


def ranks_hubbard(device, context, solver, reference_of):
    """The LDA+U term of a system prepared with the MPI sector context ``context``: every rank serves the commands
    of the term (:class:`HubbardService`, set on the context); the root gets :class:`MPIDeviceHubbard`, a worker
    its own ``device`` (it runs no SCF loop)."""

    if solver is None:
        raise RuntimeError("LDA+U on the MPI ranks needs the symmetry-sector eigensolver of the runner")
    context.hubbard_service = HubbardService(device, reference_of)
    if int(context.rank) != int(context.root):
        return device
    return MPIDeviceHubbard(device, context, solver)


__all__ = [
    "DEFAULT",
    "HubbardService",
    "MPIDeviceHubbard",
    "SWITCH",
    "channel_selection",
    "mpi_ldau_setting",
    "ranks_hubbard",
]
