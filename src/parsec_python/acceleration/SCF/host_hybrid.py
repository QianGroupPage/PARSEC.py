"""The Fock loop of a hybrid functional on the CPU backends of the accelerated driver (``PARSEC_CPU_HYBRID_SECTORS``).

The device Fock loop (:mod:`.hybrid`) keeps the orbitals in the symmetry sectors of the GPUs and writes ``a_x V_ACE``
into the device operators.  On a CPU backend (``--device cpu``) the accelerated driver solves the orbitals of a
cluster in the sectors of the host (:mod:`..Eigensolvers.host_sectors`) or on the full grid of the native or SciPy
backend; :class:`HostExchangeDevice` (``system.exchange_device``) gives the loop of
:func:`parsec_python.SCF.hybrid.run_hybrid_scf` its pieces there:

* the exchange is that of the reference path (:class:`parsec_python.SCF.hybrid.HostExchange`): the orbitals of every
  listed state on the full grid (the sector orbitals expanded, the partners of weighted states with them), ``W = V_x
  Psi`` by the pair solver of the run (Kronecker on the box of a cluster, in its reflection-parity classes under
  ``PARSEC_CPU_EXCHANGE_PARITY``, :class:`ParityPairPoisson`) and ``V_ACE = -xi xi^T`` with
  ``xi = W L^-T``, ``L L^T = -Psi^T W`` (:func:`parsec_python.V_xc.exchange_operator.compress_exchange`), the energies
  and the outer DIIS on the same host arrays;
* in the sectors the block of each, ``U_G^T V_ACE U_G = -(U_G^T xi)(U_G^T xi)^T``, joins its host operator
  (:meth:`..Eigensolvers.host_sectors.HostSymmetrySCFEigensolver.bind_sector_term`).  The exchange of a density matrix
  that keeps the group commutes with its operations, so the blocks are exact; the columns of ``xi`` of another sector
  vanish there to round-off and are left out (:data:`SECTOR_COLUMN_FLOOR`).  On the full grid the term joins the bound
  host Hamiltonian (:class:`HostExchangeHamiltonian`, ``SCF/single_point.py``);
* the semilocal start, the warm starts between the loops and the guard of weighted sectors are those of the device
  loop (:class:`.hybrid.DeviceFockEngine`).

Units Ry, bohr.  Nothing here prints or opens files.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from parsec_python.SCF.hybrid import HostExchange, HybridDefinition, default_pair_solver

from .hybrid import DeviceExchange, DeviceFockEngine, _periodic_reference

from ..Eigensolvers.host_sectors import (
    CPU_EXCHANGE_PARITY_SWITCH,
    CPU_HYBRID_SECTORS_SWITCH,
    cpu_exchange_parity_setting,
    cpu_hybrid_sectors_setting,
)

#: Columns of ``U_G^T xi`` whose norm is below this share of the largest column of the sector are left out of its
#: block: the columns of the states of other sectors, which vanish there to round-off (an error of the square of
#: this share in the operator).
SECTOR_COLUMN_FLOOR = 1.0e-10

#: The name of the exchange term of a sector (``host_sectors.SECTOR_TERM_NAMES``).
EXCHANGE_TERM = "exchange"


def cpu_hybrid_route(problem, *, symmetry: str | None = None, ignore_symmetry: bool = False) -> bool:
    """Whether the hybrid of ``problem`` on a CPU backend in one process runs on the accelerated driver: a cluster
    whose pairs the Kronecker solver takes, under ``PARSEC_CPU_HYBRID_SECTORS=auto`` and ``PARSEC_CPU_SECTORS=auto``,
    with symmetry allowed (not ``--symmetry off`` or ``Ignore_Symmetry``) and without LDA+U: the run that the host
    sectors can take.  The others keep the reference solver, a periodic cell among them
    (:func:`..Eigensolvers.host_sectors.cpu_hybrid_sectors_setting`)."""

    from ..Eigensolvers.host_sectors import cpu_sectors_setting

    if cpu_hybrid_sectors_setting() == "off" or cpu_sectors_setting() == "off":
        return False
    if symmetry == "off" or (symmetry is None and ignore_symmetry):
        return False
    if any(getattr(item, "has_hubbard", False) for item in (getattr(problem, "pseudopotentials", {}) or {}).values()):
        # (a hybrid with LDA+U, which the input reader refuses, keeps the reference solver and its message)
        return False
    if getattr(problem, "periodic_cell", None) is not None:
        return False
    settings = getattr(getattr(problem, "scf", None), "exact_exchange", None)
    return getattr(settings, "pair_solver", "kronecker") == "kronecker"


#: A parity component of a density at most this share of its largest component is round-off of the sum of its eight
#: images (a density of one class has the others zero to a few units of the last place): no solve is made for it.
PARITY_ROUND_OFF = 1.0e-13


class ParityPairPoisson:
    """The Kronecker pair solver of a cluster (``solver``) in its reflection-parity classes.

    A box symmetric about the origin along every axis (``KroneckerPoisson.parity_symmetric``: the box of every cluster
    grid) splits any density into its eight parity components ``f_t`` on the octant, each a function of one class whose
    potential is the octant solve of that class (``KroneckerPoisson.solve_parity``, a sixteenth of the flops of the
    box transforms); their sum is the potential of the whole box to round-off (``Hartree/kronecker.py``, "Reflection
    -parity classes").  The pair density of two orbitals of reflection sectors has one class, whose component is the
    density itself on the octant and the others zero, so one octant solve serves it; a density of no definite parity
    takes the octant solves of the classes it has.  The GPU route forms its pair densities in those classes from the
    sector orbitals (``Hamiltonian/exchange_device.py``); here they are formed on the full grid and split.
    """

    def __init__(self, solver) -> None:
        self.solver = solver
        self.layout = solver.parity_layout
        self.size = int(solver.size)
        self.class_solves = 0
        self.description = (
            f"{getattr(solver, 'description', type(solver).__name__)}; the pair densities in reflection-parity classes "
            f"on the {'x'.join(str(value) for value in self.layout.half_shape)} octant"
        )

    def solve_batch(self, densities: np.ndarray) -> np.ndarray:
        densities = np.asarray(densities, dtype=np.float64)
        single = densities.ndim == 1
        block = densities[:, None] if single else densities
        components = self.layout.components(block)
        potentials = np.zeros_like(components)
        # (a class whose component is round-off of the sum of the images, PARITY_ROUND_OFF of the largest component of
        # its column, is left out: the density has no part in it)
        largest = np.max(np.abs(components), axis=(0, 1))
        for parity in range(components.shape[0]):
            columns = np.flatnonzero(np.max(np.abs(components[parity]), axis=0) > PARITY_ROUND_OFF * largest)
            if columns.size:
                potentials[parity][:, columns] = self.solver.solve_parity(parity, components[parity][:, columns])
                self.class_solves += int(columns.size)
        result = self.layout.values(potentials, block.shape[0])
        return result[:, 0] if single else result

    def __call__(self, density: np.ndarray) -> np.ndarray:
        return self.solve_batch(density)


def parity_pair_solver(solver):
    """``solver`` with its Kronecker solvers of a box symmetric about the origin in their parity classes
    (:class:`ParityPairPoisson`; the parts of a two-kernel functional each); ``solver`` itself otherwise."""

    from parsec_python.Hartree.kronecker import KroneckerPoisson
    from parsec_python.SCF.hybrid import WeightedPairPoisson

    if isinstance(solver, KroneckerPoisson):
        return ParityPairPoisson(solver) if solver.parity_symmetric else solver
    if isinstance(solver, WeightedPairPoisson):
        parts = [(weight, parity_pair_solver(part)) for weight, part in solver.parts]
        if all(part is original for (_, part), (_, original) in zip(parts, solver.parts)):
            return solver
        return WeightedPairPoisson(parts)
    return solver


class _SectorExchangeTerm:
    """``-a_x X X^T`` of one sector (``X = U_G^T xi``, the columns of the sector)."""

    def __init__(self, projectors: np.ndarray, fraction: float) -> None:
        self.projectors = np.ascontiguousarray(projectors, dtype=np.float64)
        self.fraction = float(fraction)

    def apply(self, vectors) -> np.ndarray:
        block = np.asarray(vectors, dtype=np.float64)
        return -self.fraction * (self.projectors @ (self.projectors.T @ block))


class HostExchangeHamiltonian:
    """A bound CPU-backend Hamiltonian of the full grid plus ``a_x V_ACE`` of a host Fock loop (``term``: a
    :class:`parsec_python.V_xc.exchange_operator.CompressedExchange`), as the reference Hamiltonian adds it."""

    def __init__(self, bound, term) -> None:
        self.bound = bound
        self.term = term

    @property
    def shape(self):
        return self.bound.shape

    @property
    def spectral_margin(self) -> float:
        return float(getattr(self.bound, "spectral_margin", 0.0) or 0.0)

    def without_orbital_term(self):
        strip = getattr(self.bound, "without_orbital_term", None)
        return HostExchangeHamiltonian(strip() if callable(strip) else self.bound, self.term)

    def apply(self, vectors):
        block = np.asarray(vectors, dtype=np.float64)
        return self.bound.apply(block) + self.term.apply(block)

    def apply_kinetic(self, vectors):
        return self.bound.apply_kinetic(vectors)

    def apply_local(self, vectors):
        return self.bound.apply_local(vectors)

    def apply_nonlocal(self, vectors):
        return self.bound.apply_nonlocal(vectors)

    #: The attributes of the bound Hamiltonian's operator that the eigensolvers' bounds read, carried over.
    BOUND_ATTRIBUTES = ("spectral_margin", "spectral_start_vector")

    def as_linear_operator(self):
        """The operator of ``bound + term`` with the bound attributes of ``bound``'s own operator
        (:data:`BOUND_ATTRIBUTES`, and ``without_orbital_term`` where it carries a margin), so that the filter bound
        follows the policy of the CPU full grid."""

        from scipy.sparse.linalg import LinearOperator

        operator = LinearOperator(self.shape, matvec=self.apply, matmat=self.apply, rmatvec=self.apply, dtype=np.float64)
        factory = getattr(self.bound, "as_linear_operator", None)
        inner = factory() if callable(factory) else None
        for name in self.BOUND_ATTRIBUTES:
            value = getattr(inner, name, None)
            if value is not None:
                setattr(operator, name, value)
        if getattr(inner, "spectral_margin", None) is not None and callable(getattr(self.bound, "without_orbital_term", None)):
            operator.without_orbital_term = lambda: self.without_orbital_term().as_linear_operator()
        return operator

    def as_eigensolver_operator(self):
        return self.as_linear_operator()

    def as_sparse(self):
        return (self.bound.as_sparse() + self.term.as_sparse()).tocsr()

    def __matmul__(self, vectors):
        return self.apply(vectors)


class HostExchangeDevice(DeviceExchange):
    """``system.exchange_device`` of a hybrid on a CPU backend of the accelerated driver (see the module text).

    ``sectors``: the host sector eigensolver, ``None`` on the full grid; ``start_xc`` the start evaluators of the
    loop (``None`` entries: the reference functional), ``batch_size`` ``Exx_Batch_Size``.
    """

    def __init__(self, *, backend, sectors, start_xc=(None, None), batch_size: int, volume_element: float) -> None:
        self.backend = backend
        self.sectors = sectors
        self.devices = ()
        self.start_xc = tuple(start_xc)
        self.batch_size = int(batch_size)
        self.volume_element = float(volume_element)
        self.multipole_order = 0
        self.expansions: dict = {}
        self.weightings: dict = {}
        self._solvers: dict = {}
        self.bound = None
        # the term of the full grid (a CompressedExchange), which the system's Hamiltonian adds (SCF/single_point.py)
        self.full_grid_term = None
        # U_G^T of every sector, as CSR (by representation)
        self._reductions: dict[int, sp.csr_matrix] = {}
        self.bind_seconds = 0.0

    # ----- orbitals ------------------------------------------------------------------------------------------

    def orbital_sets(self, result):
        """The channels of an SCF result as host orbital sets of the full grid (every listed state)."""

        from parsec_python.SCF.hybrid import orbital_sets_of

        return orbital_sets_of(result)

    # ----- the term in the Hamiltonians ------------------------------------------------------------------------

    def sector_reduction(self, representation: int) -> sp.csr_matrix:
        """``U_G^T`` of sector ``representation``: row ``k`` (its orbit ``w``) holds ``phase_G(j) / sqrt(m_w)`` at
        the grid rows ``j`` of the orbit (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.
        reduce_vector`)."""

        key = int(representation)
        found = self._reductions.get(key)
        if found is None:
            decomposition = self.sectors.decomposition
            reduction = decomposition.reduction
            full_to_wedge = np.asarray(reduction.full_to_wedge, dtype=np.int64)
            rows = np.asarray(decomposition.orbit_to_sector[key], dtype=np.int64)[full_to_wedge]
            phases = np.asarray(decomposition.phases[key], dtype=np.float64)
            keep = (rows >= 0) & (phases != 0.0)
            columns = np.flatnonzero(keep)
            values = phases[keep] / np.sqrt(np.asarray(reduction.multiplicities, dtype=np.float64)[full_to_wedge[keep]])
            found = sp.csr_matrix(
                (values, (rows[keep], columns)), shape=(int(decomposition.sector_size(key)), full_to_wedge.size)
            )
            found.sum_duplicates()
            found.sort_indices()
            self._reductions[key] = found
        return found

    def bind(self, channel) -> None:
        """Bind ``a_x V_ACE`` of a channel (a :class:`~parsec_python.V_xc.exchange_operator.CompressedExchange`;
        ``None`` removes it): its block to every sector, or the term of the full grid."""

        from time import perf_counter

        started = perf_counter()
        if channel is None or getattr(channel, "released", False):
            channel = None
        if self.sectors is None:
            self.full_grid_term = channel
        else:
            from ..Hamiltonian.host_sector_terms import RowParts

            xi = None if channel is None else np.asarray(channel.projectors, dtype=np.float64)
            for representation in self.sectors._owned_representations:
                term = None
                if xi is not None:
                    reduced = np.asarray(RowParts(self.sector_reduction(representation)) @ xi)
                    norms = np.linalg.norm(reduced, axis=0)
                    largest = float(norms.max(initial=0.0))
                    kept = np.flatnonzero(norms > SECTOR_COLUMN_FLOOR * largest) if largest > 0.0 else []
                    if len(kept):
                        term = _SectorExchangeTerm(reduced[:, kept], float(channel.fraction))
                self.sectors.bind_sector_term(EXCHANGE_TERM, representation, term)
        self.bound = channel
        self.bind_seconds += perf_counter() - started

    # ----- the loop ------------------------------------------------------------------------------------------

    def planned_device_bytes(self, reference, definition: HybridDefinition, states: int) -> dict[int, int]:
        return {}

    def require_interpolation_memory(self, reference, definition: HybridDefinition, states: int) -> None:
        return None

    def pair_solvers(self, system, definition: HybridDefinition):
        """The pair solver of the reference loop (:func:`parsec_python.SCF.hybrid.default_pair_solver`), one per
        definition for the run."""

        key = (tuple(definition.terms), float(definition.fraction), definition.pair_solver)
        solver = self._solvers.get(key)
        if solver is None:
            reference = getattr(system, "reference", system)
            solver = default_pair_solver(reference, definition)
            if _periodic_reference(reference) is None and cpu_exchange_parity_setting() == "auto":
                # (a cluster: the Kronecker box in its reflection-parity classes, PARSEC_CPU_EXCHANGE_PARITY)
                solver = parity_pair_solver(solver)
            self._solvers[key] = solver
        return solver

    def fock_engine(self, system, definition: HybridDefinition) -> "HostFockEngine":
        if _periodic_reference(system) is None and definition.pair_solver != "kronecker":
            raise NotImplementedError(
                "the Fock loop of a CPU backend on the accelerated driver solves the pair densities with the Kronecker "
                f"solver (Exx_Pair_Solver: kronecker); {CPU_HYBRID_SECTORS_SWITCH}=off runs it on the reference solver"
            )
        return HostFockEngine(self, system, definition)


class HostFockEngine(DeviceFockEngine):
    """The pieces of :func:`parsec_python.SCF.hybrid.run_hybrid_scf` on a CPU backend: the exchange of
    :class:`parsec_python.SCF.hybrid.HostExchange` on host orbitals of the full grid, the warm starts and the guard of
    :class:`.hybrid.DeviceFockEngine`."""

    takes_hooks = True

    def __init__(self, exchange: HostExchangeDevice, system, definition: HybridDefinition) -> None:
        self.device = exchange
        self.definition = definition
        self.solvers = exchange.pair_solvers(system, definition)
        self.host = HostExchange(getattr(system, "reference", system), definition, self.solvers)
        scf = getattr(getattr(system, "input", None), "scf", None)
        self.fixed_occupations = getattr(scf, "fixed_occupations", None) is not None
        self.cell = _periodic_reference(system) is not None
        self.isdf = None

    @property
    def description(self) -> str:
        return self.host.description

    def take_exchange_paths(self):
        return None

    def describe_exchange(self, paths) -> str:
        return self.host.description

    def orbital_sets(self, result):
        return self.device.orbital_sets(result)

    def exchange(self, sets, *, columns: str = "occupied", known=None):
        return self.host.exchange(sets, columns=columns, known=known)

    def fock_operator(self, sets, applications, fraction: float):
        return self.host.fock_operator(sets, applications, fraction)

    def cross_energy(self, operator, sets) -> float:
        return self.host.cross_energy(operator, sets)

    def drop_orbitals(self, sets, result=None) -> None:
        return None

    def occupied_blocks(self, sets) -> list:
        return self.host.occupied_blocks(sets)

    def natural_sets(self, sets, natural):
        return self.host.natural_sets(sets, natural)

    def release(self, operator) -> None:
        self.device.bind(None)


def host_exchange_for(reference, backend, sectors, *, start_xc=(None, None)) -> HostExchangeDevice | None:
    """The :class:`HostExchangeDevice` of a hybrid on a CPU backend (``None`` without a hybrid)."""

    scf = getattr(getattr(reference, "input", None), "scf", None)
    if not getattr(scf, "is_hybrid", False):
        return None
    from parsec_python.SCF.hybrid import hybrid_functional_of

    hybrid_functional_of(scf)  # the input's overrides are valid
    cpu_exchange_parity_setting()  # (a value it does not know stops the run here)
    return HostExchangeDevice(
        backend=backend,
        sectors=sectors,
        start_xc=start_xc,
        batch_size=scf.exact_exchange.batch_size,
        volume_element=float(reference.grid.volume_element),
    )


def host_exchange_hamiltonian(bound, exchange_device):
    """``bound`` with the full-grid term of a host Fock loop where the system holds one (``SCF/single_point.py``);
    ``bound`` itself otherwise."""

    term = getattr(exchange_device, "full_grid_term", None)
    if term is None:
        return bound
    return HostExchangeHamiltonian(bound, term)


__all__ = [
    "CPU_HYBRID_SECTORS_SWITCH",
    "EXCHANGE_TERM",
    "HostExchangeDevice",
    "HostExchangeHamiltonian",
    "HostFockEngine",
    "SECTOR_COLUMN_FLOOR",
    "cpu_hybrid_route",
    "CPU_EXCHANGE_PARITY_SWITCH",
    "ParityPairPoisson",
    "cpu_exchange_parity_setting",
    "cpu_hybrid_sectors_setting",
    "parity_pair_solver",
    "host_exchange_for",
    "host_exchange_hamiltonian",
]
