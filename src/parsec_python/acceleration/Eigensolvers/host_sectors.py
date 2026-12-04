"""The symmetry sectors of the orbitals on the CPU backends (``PARSEC_CPU_SECTORS``, ``--device cpu``).

The GPU route solves every one-dimensional sector of the point group on its own
(:class:`.symmetry.CuPySymmetrySCFEigensolver`): the sector basis ``U_r`` of a real character takes one value per
orbit of the grid, ``H_r = U_r^T H U_r`` has the rows of the orbits its character admits, and the spectrum of ``H``
is the union of the spectra of the ``H_r``.  The work of an eigensolver (rows times states squared) falls by about
the square of the number of sectors.  This module gives the CPU backends (NumPy/SciPy, the native C++ extension)
the same sectors:

* :class:`HostSymmetrySCFEigensolver` keeps the decisions of the GPU route that do not depend on a device, which it
  inherits: the first state counts of the sectors (their shares of the valence orbitals of the atoms, weighted
  sectors of a subgroup), the spectral bracket that grows a sector whose last level lies below the cutoff of the
  window, the trim of the counts after every solve, ``Fix_Number_Eigenvalues``, the weighted selection of the states,
  the two spin channels.  Each sector is solved by the reference eigensolver of the CPU full grid
  (:func:`parsec_python.Eigensolvers.eigval.solve_eigval`: CHEBFF or CHEBDAV first, one SUBSPACE pass afterwards,
  ARPACK and DIAGLA as there) on a host Hamiltonian of the sector, the fused OpenMP operator of the native extension
  where it is built (:class:`..backends.native.NativeHamiltonianBackend`) and SciPy's CSR products otherwise.  The
  sector operators are the reductions of the full-grid operators the GPU route uploads
  (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.reduce_operators`, the projectors of one
  atom per orbit of :func:`..Symmetry.axis_reflection.compress_projectors_for_sectors`).  The sectors are solved one
  after another, their Hamiltonian applications on the OpenMP team of the process (``--threads``) and their dense
  steps on one BLAS thread unless the sector is large (``PARSEC_CPU_SECTOR_BLAS_THREADS``, :func:`sector_blas_threads`):
  no two of them compete for the cores.
* :class:`HostSymmetryOrbitals` and :class:`HostSymmetryDensityBuilder` hold the selected states on the rows of
  their sectors and sum the density on the orbits, as on the GPU (no full-grid orbital is formed in the SCF loop);
  the fields of the SCF keep one value per orbit (:class:`..SCF.SymmetrySCFReducer`).
* :class:`HostSectorBackend` stands for the full-grid Hamiltonian of the backend: it takes the orbit fields of the
  loop and builds the full-grid operator only where something applies it (none of the SCF loop does).

``PARSEC_CPU_SECTORS``: ``auto`` (the default) takes the sectors on a CPU backend wherever the GPU route takes them
for a cluster or a cell at the Gamma point and nothing of the input needs a term the host sector operators do not
carry (:func:`host_sector_refusal`); ``off`` keeps the full grid of before, bit for bit.  The k-points of a mesh have
sectors of their own on the CPU route already (``SCF/kpoint_sectors.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from parsec_python.Eigensolvers.eigval import EigvalSettings, EigvalState, solve_eigval
from parsec_python.V_ion import NonlocalProjectorOperator

from ..backends.base import BoundHamiltonian, HamiltonianBackend
from ..backends.cupy import CuPyTimingStats
from ..models import BackendInfo
from ..Occupations.symmetry_density import CuPySymmetryDensityBuilder
from .symmetry import (
    CuPySymmetryOrbitals,
    CuPySymmetrySCFEigensolver,
    SectorSpinChannel,
    cut_sectors_first_setting,
    identity_sector_states_setting,
    irrep_units_refusal,
    regrown_trim_setting,
    sector_growth_release_setting,
    weighted_state_count_setting,
)
from .sector_growth import sector_warm_growth_setting, warm_growth_host_setting

CPU_SECTORS_SWITCH = "PARSEC_CPU_SECTORS"
#: The terms of the loop the host sectors carry since 2026-11-29, each under a switch of its own (``auto`` takes the
#: sectors, ``off`` keeps the full grid of before): LDA+U and the orbital term of a meta-GGA
#: (``Hamiltonian/host_sector_terms.py``).
CPU_LDAU_SECTORS_SWITCH = "PARSEC_CPU_LDAU_SECTORS"
CPU_META_GGA_SECTORS_SWITCH = "PARSEC_CPU_META_GGA_SECTORS"
#: The self-consistent hybrid of a cluster on a CPU backend: the accelerated driver with the exchange on the host
#: (``SCF/host_hybrid.py``) under ``auto``, the reference solver under ``off``.
CPU_HYBRID_SECTORS_SWITCH = "PARSEC_CPU_HYBRID_SECTORS"
#: The reflection-parity classes of the pair densities of that Fock loop (``SCF/host_hybrid.ParityPairPoisson``).
CPU_EXCHANGE_PARITY_SWITCH = "PARSEC_CPU_EXCHANGE_PARITY"


def _auto_or_off(name: str) -> str:
    value = os.environ.get(name, "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError(f"{name} must be auto or off, not {value!r}")
    return value


def cpu_sectors_setting() -> str:
    """``PARSEC_CPU_SECTORS``: ``auto`` (default) or ``off``; another value is an error (and so is one of the switches
    of the terms the sectors carry, read with it)."""

    value = _auto_or_off(CPU_SECTORS_SWITCH)
    sector_blas_threads_setting()  # (and the BLAS threads of the sector solves, checked with it)
    cpu_ldau_sectors_setting()
    cpu_meta_gga_sectors_setting()
    cpu_hybrid_sectors_setting()
    cpu_exchange_parity_setting()
    return value


def cpu_ldau_sectors_setting() -> str:
    """``PARSEC_CPU_LDAU_SECTORS``: ``auto`` (default) solves an LDA+U run on a CPU backend in the sectors, the term
    of each sector its reduced projectors and the potential matrices of the loop
    (:class:`..Hamiltonian.host_sector_terms.HostSectorHubbard`); ``off`` keeps the full grid, as before."""

    return _auto_or_off(CPU_LDAU_SECTORS_SWITCH)


def cpu_hybrid_sectors_setting() -> str:
    """``PARSEC_CPU_HYBRID_SECTORS``: ``auto`` (default) runs the self-consistent hybrid of a cluster on a CPU backend
    in one process on the accelerated driver, in the host sectors where the run takes them and on its full grid
    otherwise, with the exchange of the reference path on the host (``SCF/host_hybrid.py``); ``off`` sends it to the
    reference solver, as before.  The hybrid of a periodic cell keeps the reference solver under either value: in the
    weighted sectors of a cell with translations (Si8, Si64 at Gamma) its Fock loop did not converge, and a cell was not
    faster than the reference solver on the host (C8 PBE0 at h = 0.28 bohr 78.5 against 18.0 s)."""

    return _auto_or_off(CPU_HYBRID_SECTORS_SWITCH)


def cpu_exchange_parity_setting() -> str:
    """``PARSEC_CPU_EXCHANGE_PARITY``: ``auto`` (default) solves the pair densities of the host Fock loop of a cluster
    on a CPU backend in the reflection-parity classes of the Kronecker solver (``SCF/host_hybrid.ParityPairPoisson``);
    ``off`` solves every pair on the whole box, as the reference loop does."""

    return _auto_or_off(CPU_EXCHANGE_PARITY_SWITCH)


def cpu_meta_gga_sectors_setting() -> str:
    """``PARSEC_CPU_META_GGA_SECTORS``: ``auto`` (default) solves a meta-GGA on a CPU backend in the sectors, with the
    derivatives between them of the GPU route on the host (:class:`..Hamiltonian.host_sector_terms.HostSectorMetaGGA`);
    ``off`` keeps the full grid, as before."""

    return _auto_or_off(CPU_META_GGA_SECTORS_SWITCH)


def host_sector_refusal(problem, *, mpi_context=None) -> str | None:
    """Why a run on a CPU backend keeps its orbitals on the full grid, or ``None`` where it takes the sectors.

    The host sector operators carry the kinetic, local and nonlocal terms of the Hamiltonian, and since 2026-11-29
    the LDA+U term, the orbital term of a meta-GGA (``Hamiltonian/host_sector_terms.py``) and the exchange of the
    hybrid of a cluster (``SCF/host_hybrid.py``) under their switches (:func:`cpu_ldau_sectors_setting`,
    :func:`cpu_meta_gga_sectors_setting`, :func:`cpu_hybrid_sectors_setting`; ``off``: the full grid, as before).  A
    term the loop adds to the bound full-grid Hamiltonian that they do not carry (the kinetic terms of an embedding,
    LDA+U with a meta-GGA or a hybrid, the hybrid of a cell) stays on the full grid, and so do the ranks of an MPI
    run.
    A cluster and a cell that the route of the sectors of the driver takes (a cell at the Gamma point; its other
    conditions are those of the GPU route) are solved in them.  Read on every input of the driver, so that a value of
    the switch it does not know stops the run at preparation.
    """

    if cpu_sectors_setting() == "off":
        return f"{CPU_SECTORS_SWITCH}=off"
    if mpi_context is not None:
        return "the ranks of an MPI run (the sectors of the CPU backends are those of one process)"
    scf = getattr(problem, "scf", None)
    species = getattr(problem, "pseudopotentials", {}) or {}
    hubbard = any(getattr(item, "has_hubbard", False) for item in species.values())
    meta_gga = bool(getattr(scf, "is_meta_gga", False))
    hybrid = bool(getattr(scf, "is_hybrid", False))
    for condition, reason in (
        (hubbard and cpu_ldau_sectors_setting() == "off", f"LDA+U under {CPU_LDAU_SECTORS_SWITCH}=off"),
        (meta_gga and cpu_meta_gga_sectors_setting() == "off", f"a meta-GGA under {CPU_META_GGA_SECTORS_SWITCH}=off"),
        (hybrid and cpu_hybrid_sectors_setting() == "off", f"a hybrid functional under {CPU_HYBRID_SECTORS_SWITCH}=off"),
    ):
        if condition:
            return reason
    for condition, reason in (
        (hubbard and meta_gga, "LDA+U with a meta-GGA"),
        (hybrid and hubbard, "a hybrid functional with LDA+U"),
        (hybrid and getattr(problem, "periodic_cell", None) is not None, "a hybrid functional of a periodic cell"),
        (getattr(problem, "embedding", None) is not None, "an embedding (FDET)"),
        (
            bool(getattr(scf, "self_consistent_spin_orbit", False)) or bool(getattr(scf, "noncollinear", False)),
            "spinors (spin-orbit coupling or non-collinear spin)",
        ),
    ):
        if condition:
            return f"{reason}: a term of the Hamiltonian that the host sector operators do not carry"
    return None


CPU_SECTOR_BLAS_SWITCH = "PARSEC_CPU_SECTOR_BLAS_THREADS"
#: rows x states^2 of a sector from which its dense steps take more than one BLAS thread (``auto``)
SECTOR_BLAS_ENTRIES = 2**33


def sector_blas_threads_setting() -> str | int:
    """``PARSEC_CPU_SECTOR_BLAS_THREADS``: ``auto`` (default), ``keep`` or a positive count; another value is an
    error."""

    value = os.environ.get(CPU_SECTOR_BLAS_SWITCH, "auto").strip().lower() or "auto"
    if value in {"auto", "keep"}:
        return value
    if value.isdigit() and int(value) >= 1:
        return int(value)
    raise ValueError(f"{CPU_SECTOR_BLAS_SWITCH} must be auto, keep or a positive integer, not {value!r}")


def sector_blas_threads(rows: int, states: int, setting, available: int) -> int:
    """The BLAS threads of the solve of one sector of ``rows`` x ``states``.

    The dense steps of a sector (the Rayleigh-Ritz products and the orthogonalization of its block) are small
    beside its Hamiltonian applications, which the OpenMP team of the native extension makes: under ``auto`` they
    take one thread up to :data:`SECTOR_BLAS_ENTRIES` rows x states^2 and then one more per such share, at most the
    count the library had (``available``).  A team of BLAS threads beside the OpenMP team made the steps of small
    sectors several times slower (their threads and the waiting OpenMP threads compete for the cores).  A count
    names the threads, ``keep`` leaves the library as it is.
    """

    if setting == "keep":
        return max(1, int(available))
    if isinstance(setting, int):
        return int(setting)
    work = int(rows) * int(states) * int(states)
    return max(1, min(int(available), work // SECTOR_BLAS_ENTRIES + 1))


#: The floor of a cell in the host sectors (grid points x states) under ``auto`` of the floors of the GPU route
#: (:func:`host_cell_any_size`): first runs on the CPU of an A100 node, 64 threads, full grid -> sectors: an H atom in
#: a cube of 6 bohr (2,744 x 4) 0.42 -> 0.47 s of the program (the SCF 0.33 -> 0.25 s, the setup of the sectors
#: more), C8 (10,648 x 20) 41.1 -> 8.4 s, Si8 (10,648 x 24) 44.4 -> 6.5 s.
HOST_CELL_FLOOR_ENTRIES = 2**15


def host_cell_any_size(problem, backend, mpi_context) -> bool:
    """Whether a periodic cell takes the floor of the host sectors (:data:`HOST_CELL_FLOOR_ENTRIES`) instead of those
    of the GPU route: its run resolves to a CPU backend that takes them (:func:`host_sector_refusal`) in one process,
    and ``PARSEC_PERIODIC_SECTOR_FLOOR`` and ``PARSEC_PERIODIC_SPIN_SECTOR_FLOOR`` are ``auto``.  Their floors (2^24
    entries, and the rule of a wire or slab under the former) weigh the fixed work of a sector on a device, about
    10 ms per sector and SCF step, which the host does not have (Si8 at Gamma, 10,648 points x 24 states: 44.4 s on
    the full grid of the CPU, 6.5 s in its sectors).  An integer or ``off`` of either switch keeps both floors as they
    are given, as on a GPU."""

    def automatic(name: str) -> bool:
        return (os.environ.get(name, "auto").strip().lower() or "auto") == "auto"

    if mpi_context is not None or not automatic("PARSEC_PERIODIC_SECTOR_FLOOR"):
        return False
    if not automatic("PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"):
        return False
    if host_sector_refusal(problem, mpi_context=mpi_context) is not None:
        return False
    try:
        from ..backends.selection import resolve_backend

        return resolve_backend(backend, problem).selected != "cupy"
    except Exception:  # (a backend that cannot be resolved is refused later, with its reason)
        return False


def host_decomposition_refusal(decomposition) -> str | None:
    """Why the sectors of ``decomposition`` are not solved on the host: the units of ``PARSEC_ORBITAL_IRREPS``
    (projected sectors, partner rows), a route of the CuPy backend; ``None`` otherwise."""

    if tuple(getattr(decomposition, "projected_sectors", ()) or ()):
        return "the units of PARSEC_ORBITAL_IRREPS are a route of the CuPy backend"
    return None


# ----- the full-grid Hamiltonian of a sector run -------------------------------------------------------------------


class HostSectorIdentity:
    """The eigensolver operator of a :class:`HostSectorBackend`: an identity the SCF loop hands back, which names the
    CPU backend whose operators the sectors take (``native`` or ``scipy``)."""

    def __init__(self, backend_name: str) -> None:
        self.backend_name = str(backend_name)


def sector_backend_factory(backend_name: str) -> Callable[[sp.csr_matrix, NonlocalProjectorOperator], HamiltonianBackend]:
    """The host Hamiltonian of one sector: the fused OpenMP operator of the native extension (``native``), SciPy's
    CSR products otherwise."""

    if str(backend_name) == "native":
        from ..backends.native import NativeHamiltonianBackend

        return lambda kinetic, nonlocal_operator: NativeHamiltonianBackend(kinetic, nonlocal_operator)
    from ..backends.scipy import ScipyHamiltonianBackend

    return lambda kinetic, nonlocal_operator: ScipyHamiltonianBackend(kinetic, nonlocal_operator)


def host_backend_info(selection) -> BackendInfo:
    """The :class:`..models.BackendInfo` of a CPU run in the sectors (``selection``: the backend selection)."""

    details: tuple[tuple[str, str], ...] = ()
    if selection.selected == "native":
        from ..backends.native import native_build_info

        build = dict(native_build_info())
        details = tuple(
            (f"openmp_{name}", str(build.get(name, "")))
            for name in ("enabled", "max_threads", "thread_source")
            if name in build
        )
        implementation = "C++17/OpenMP fused float64 Hamiltonian action of every symmetry sector"
    else:
        implementation = "SciPy CSR products of every symmetry sector"
    return BackendInfo(
        requested=selection.requested,
        selected=selection.selected,
        device="CPU",
        implementation=implementation,
        fallback_reasons=tuple(selection.fallback_reasons),
        details=details,
    )


class _IdentityBound(BoundHamiltonian):
    """The bound Hamiltonian of a :class:`HostSectorBackend`: its eigensolver operator is the backend's identity."""

    def as_eigensolver_operator(self):
        return self.backend.eigensolver_operator


class HostSectorBackend(HamiltonianBackend):
    """The full-grid Hamiltonian of a CPU run whose orbitals are solved in the sectors.

    It takes the local potential of the SCF loop as the loop holds it (one value per orbit,
    :class:`..SCF.symmetry_fields.SymmetryScalarField`, or a full-grid array) and keeps it for the sector
    eigensolver (``local_field``).  The full-grid operator of the backend (``inner_factory``, the native or SciPy
    backend of before) is built only where something applies the full-grid Hamiltonian; it then takes the potential
    expanded to the grid.  The eigensolver identity (``eigensolver_operator``) is what the bound Hamiltonian hands
    the SCF loop, so that the sector eigensolver can check that no other term was bound to it.
    """

    def __init__(self, shape, inner_factory: Callable[[], HamiltonianBackend], info: BackendInfo) -> None:
        super().__init__(shape)
        self._inner_factory = inner_factory
        self._inner: HamiltonianBackend | None = None
        self.info = info
        self.timing_stats = CuPyTimingStats()
        self.local_field: Any = np.zeros(int(shape[0]), dtype=np.float64)
        self.eigensolver_operator = HostSectorIdentity(info.selected)
        self.symmetry_eigensolver = None
        self.eigenproblem_solver = None
        self.orbital_density_builder = None

    @property
    def local_potential(self):
        return self.local_field

    def _full(self, field) -> np.ndarray:
        from ..SCF.symmetry_fields import SymmetryScalarField

        if isinstance(field, SymmetryScalarField):
            return np.ascontiguousarray(field.values[field.reduction.full_to_wedge], dtype=np.float64)
        return np.asarray(field, dtype=np.float64)

    @property
    def inner(self) -> HamiltonianBackend:
        if self._inner is None:
            self._inner = self._inner_factory()
            self._inner.update_local(self._full(self.local_field))
        return self._inner

    def update_local(self, effective_potential) -> None:
        from ..SCF.symmetry_fields import SymmetryScalarField

        started = perf_counter()
        if isinstance(effective_potential, SymmetryScalarField):
            field = effective_potential.copy()
        else:
            field = np.asarray(effective_potential, dtype=np.float64)
            if field.shape != (self.shape[0],):
                raise ValueError("effective potential does not match the Hamiltonian")
            field = field.copy()
        if not np.all(np.isfinite(field.values if isinstance(field, SymmetryScalarField) else field)):
            raise ValueError("effective potential contains nonfinite values")
        self.local_field = field
        if self._inner is not None:
            self._inner.update_local(self._full(field))
        self.statistics.local_updates += 1
        self.statistics.local_update_seconds += perf_counter() - started

    def bind(self, effective_potential) -> BoundHamiltonian:
        return _IdentityBound(self, effective_potential)

    def replace_nonlocal_operator(self, nonlocal_operator) -> None:
        if self._inner is not None:
            self._inner.replace_nonlocal_operator(nonlocal_operator)
        # (a full-grid operator built later reads the projectors of the reference of the moved atoms)

    def apply(self, vectors):
        started = perf_counter()
        result = self.inner.apply(vectors)
        self.statistics.applications += 1
        self.statistics.vectors_applied += 1 if np.ndim(vectors) == 1 else int(np.shape(vectors)[1])
        self.statistics.apply_seconds += perf_counter() - started
        return result

    def apply_kinetic(self, vectors):
        return self.inner.apply_kinetic(vectors)

    def apply_local(self, vectors):
        return self.inner.apply_local(vectors)

    def apply_nonlocal(self, vectors):
        return self.inner.apply_nonlocal(vectors)

    def as_sparse(self) -> sp.csr_matrix:
        return self.inner.as_sparse()

    def synchronize_statistics(self) -> None:
        """Put the applications of the sector operators into the statistics of the run."""

        solver = self.symmetry_eigensolver
        operators = [item for item in getattr(solver, "_operators", ()) or () if item is not None]
        totals = (
            sum(int(item.statistics.applications) for item in operators),
            sum(int(item.statistics.vectors_applied) for item in operators),
            sum(float(item.statistics.apply_seconds) for item in operators),
        )
        before = getattr(self, "_sector_totals", (0, 0, 0.0))
        # (what the sectors applied since the last call, beside the full-grid applications counted in apply)
        self.statistics.applications += totals[0] - before[0]
        self.statistics.vectors_applied += totals[1] - before[1]
        self.statistics.apply_seconds += totals[2] - before[2]
        self._sector_totals = totals


# ----- one sector ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HostSectorResult:
    """The result of one solve of one sector (the fields :class:`.symmetry.CuPySymmetrySCFEigensolver` reads)."""

    eigenvalues: np.ndarray
    vectors: np.ndarray
    residual_norms: np.ndarray | None
    state: EigvalState
    solver_path: str
    restarted: bool
    restart_reason: str | None
    requested_states: int
    working_states: int
    solve_seconds: float
    filter_precision: str = "float64"
    handover: Any | None = None
    handover_step: dict | None = None
    iterative_counts: tuple[int, int] | None = None

    @property
    def wavefunctions(self) -> np.ndarray:
        return self.vectors


#: The names of the terms a sector holds beside its backend, in the order they are added to a product
#: (:meth:`HostSymmetrySCFEigensolver.bind_sector_term`, ``Hamiltonian/host_sector_terms.py``).
SECTOR_TERM_NAMES = ("hubbard", "kinetic", "exchange")


def _backend_operator(backend) -> LinearOperator:
    return LinearOperator(
        backend.shape, matvec=backend.apply, matmat=backend.apply, rmatvec=backend.apply, dtype=np.float64
    )


def _sector_operator(backend, terms) -> LinearOperator:
    """The operator of a sector with its bound ``terms``: ``backend x + sum_t t x`` (each term in turn, as the CPU full
    grid adds its host terms to the bound backend, ``SCF/single_point.py``).  A term with a Gershgorin bound of its
    eigenvalues (``spectral_margin``, the orbital term of a meta-GGA) gives the operator that margin and the operator
    without it (``without_orbital_term``), which the reference bounds read
    (:func:`parsec_python.Eigensolvers.spectral_bounds.orbital_term_margin`), as on the devices, and the row sums of
    that bound (``spectral_start_vector``), the start of the targeted Lanczos bound where the policy reads one."""

    def apply(vectors):
        block = np.asarray(vectors, dtype=np.float64)
        result = backend.apply(block)
        for term in terms:
            result = result + term.apply(block)
        return result

    operator = LinearOperator(backend.shape, matvec=apply, matmat=apply, rmatvec=apply, dtype=np.float64)
    margin = sum(float(getattr(term, "spectral_margin", 0.0) or 0.0) for term in terms)
    if margin > 0.0:
        bare = [term for term in terms if not float(getattr(term, "spectral_margin", 0.0) or 0.0) > 0.0]
        operator.spectral_margin = float(margin)
        operator.without_orbital_term = lambda: _sector_operator(backend, bare) if bare else _backend_operator(backend)
        # the row sums of the terms' Gershgorin bounds: the start vector of the targeted Lanczos bound
        # (PARSEC_META_GGA_FILTER_BOUND=targeted reads spectral_start_vector where the operator has one)
        starts = [
            np.asarray(start, dtype=np.float64)
            for start in (getattr(term, "spectral_start_vector", None) for term in terms)
            if start is not None
        ]
        if starts:
            operator.spectral_start_vector = starts[0] if len(starts) == 1 else np.sum(starts, axis=0)
    return operator


class HostSectorSolver:
    """The persistent reference eigensolver of one sector on its host Hamiltonian.

    ``solve`` is :func:`~parsec_python.Eigensolvers.eigval.solve_eigval` with the saved state of the last call,
    the policy of the CPU full grid: the selected first solver, then one SUBSPACE pass per call.  The interface is
    the part of :class:`.eigval.CuPyEigvalSolver` that the sector eigensolver uses.  ``terms`` (shared with the
    sector eigensolver and the other spin channel's solver of the sector): the terms of the loop bound to the
    sector beside its backend (LDA+U, the orbital term of a meta-GGA, the exchange of a hybrid,
    :data:`SECTOR_TERM_NAMES`), each with ``apply``; none, the backend alone, as before.
    """

    def __init__(self, backend: HamiltonianBackend, terms: dict | None = None) -> None:
        self.backend = backend
        self.terms = {} if terms is None else terms
        self.settings = EigvalSettings(safety_buffer=0)
        self._state: EigvalState | None = None
        self.growth_record = dict(saved=0, no_room=0, failed=0, other_rank=0)
        self.handover_record = dict(ensure_rotations=0, deferred_trims=0, disabled=False)
        self.operator = backend

    @property
    def device_state(self) -> EigvalState | None:
        return self._state

    def reset(self) -> None:
        self._state = None

    def stage_growth_start(self, requested_states: int, settings: EigvalSettings | None = None) -> bool:
        """A growth starts from new vectors, as the reference first solvers do (returns ``False``)."""

        if settings is not None:
            self.settings = settings
        self._state = None
        return False

    def ensure_ritz_vectors(self) -> bool:
        return False

    def start_new_scf_loop(self) -> EigvalState | None:
        state = self._state
        if state is not None and not state.subspace.first_filter:
            self._state = replace(state, subspace=replace(state.subspace, first_filter=True))
        return self._state

    def translate_saved_rows(self, source_rows) -> EigvalState | None:
        state = self._state
        if state is None:
            return None
        rows = np.asarray(source_rows, dtype=np.int64)
        valid = rows >= 0
        vectors = state.subspace.vectors
        moved = np.zeros_like(vectors)
        moved[valid] = vectors[rows[valid]]
        self._state = replace(state, subspace=replace(state.subspace, vectors=moved))
        return self._state

    def truncate_state(self, requested_states: int) -> EigvalState:
        state = self._state
        if state is None:
            raise ValueError("cannot truncate an empty eigensolver state")
        requested_states = int(requested_states)
        working = min(int(self.backend.shape[0]), requested_states + int(self.settings.safety_buffer))
        if working > state.working_states:
            raise ValueError("truncate_state cannot grow the saved subspace")
        if requested_states == state.requested_states and working == state.working_states:
            return state
        saved = state.subspace
        subspace = replace(
            saved,
            working_states=working,
            eigenvalues=np.ascontiguousarray(saved.eigenvalues[:working]),
            vectors=saved.vectors[:, :working],
        )
        self._state = replace(state, requested_states=requested_states, working_states=working, subspace=subspace)
        return self._state

    def update_settings(self, settings: EigvalSettings) -> None:
        self.settings = settings

    def update_local_potential(self, values) -> None:
        self.backend.update_local(values)

    def _operator(self) -> LinearOperator:
        backend = self.backend
        terms = [self.terms[name] for name in SECTOR_TERM_NAMES if self.terms.get(name) is not None]
        return _sector_operator(backend, terms) if terms else _backend_operator(backend)

    def solve(self, requested_states: int, *, settings: EigvalSettings | None = None, spectral_bound=None):
        if settings is not None:
            self.settings = settings
        started = perf_counter()
        result = solve_eigval(self._operator(), int(requested_states), settings=self.settings, state=self._state)
        self._state = result.state
        return HostSectorResult(
            eigenvalues=np.asarray(result.eigenvalues, dtype=np.float64),
            vectors=result.vectors,
            residual_norms=None if result.residual_norms is None else np.asarray(result.residual_norms),
            state=result.state,
            solver_path=result.solver_path,
            restarted=bool(result.restarted),
            restart_reason=result.restart_reason,
            requested_states=int(requested_states),
            working_states=int(result.state.working_states),
            solve_seconds=perf_counter() - started,
            iterative_counts=result.iterative_counts,
        )


# ----- the orbitals and their density ----------------------------------------------------------------------------


@dataclass(frozen=True)
class HostSymmetryOrbitals(CuPySymmetryOrbitals):
    """:class:`.symmetry.CuPySymmetryOrbitals` whose sector vectors are host arrays; the export stays on the host."""

    def to_full_host(self, block_states: int = 64) -> np.ndarray:
        if block_states < 1:
            raise ValueError("block_states must be positive")
        full = np.empty(self.solved_shape, dtype=np.float64, order="F")
        phases_table = np.asarray(self.phases)
        full_to_wedge = np.asarray(self.full_to_wedge, dtype=np.int64)
        if self.scaled_wedge_vectors is None and (
            self.sector_vectors is None or self.sector_orbits is None or self.sector_scales is None
            or self.wedge_size is None or self.representation_columns is None
        ):
            raise RuntimeError("lazy symmetry orbitals are incomplete")
        for representation in range(int(phases_table.shape[0])):
            output_columns = np.flatnonzero(self.representations == representation)
            if not output_columns.size:
                continue
            phases = np.asarray(phases_table[representation], dtype=np.float64)
            for start in range(0, output_columns.size, block_states):
                columns = output_columns[start : start + block_states]
                if self.scaled_wedge_vectors is not None:
                    wedge = np.asarray(self.scaled_wedge_vectors)[:, columns]
                else:
                    source = np.asarray(self.sector_vectors[representation])
                    selected = source[:, self.representation_columns[columns]]
                    wedge = np.zeros((self.wedge_size, columns.size), dtype=np.float64)
                    wedge[self.sector_orbits[representation], :] = selected * self.sector_scales[representation][:, None]
                full[:, columns] = wedge[full_to_wedge, :] * phases[:, None]
        if self.state_weights is not None:
            return self.point_group.partner_states(full, self.state_weights, self.state_levels)
        return full

    def to_full_device(self):
        """The orbitals of a CPU run lie on the host: the export of :meth:`to_full_host`."""

        return self.to_full_host()


def host_sector_density(vectors, occupations, volume_element) -> np.ndarray:
    """``(2/dV) sum_n f_n |v_n|^2`` on the rows of a sector (the scales of the orbits follow in the builder)."""

    from parsec_python.Occupations.fermi_dirac import density_from_orbitals

    return density_from_orbitals(np.asarray(vectors), np.asarray(occupations, dtype=np.float64), volume_element)


class HostSymmetryDensityBuilder(CuPySymmetryDensityBuilder):
    """The density of the sector orbitals of a CPU run on the orbits (no pool of a device to release)."""

    def __init__(self, device_builder=None, timing_stats=None, reducer=None) -> None:
        super().__init__(host_sector_density if device_builder is None else device_builder, timing_stats, reducer)

    def _release_large_unused_pool(self, wavefunctions) -> None:
        return None

    def release_joined(self) -> None:
        self._releasing = ()
        self._held = None


def materialize_host_wavefunctions(system, result) -> None:
    """Replace the sector orbitals of a CPU run's ``result`` by one host matrix (the export of the GPU route's
    :func:`..SCF.single_point.materialize_wavefunctions` without a device); nothing for other orbitals."""

    from ..SCF.single_point import whole_partner_states

    wavefunctions = getattr(result, "wavefunctions", None)
    if isinstance(wavefunctions, np.ndarray) or not callable(getattr(wavefunctions, "to_full_host", None)):
        return
    started = perf_counter()
    whole = whole_partner_states(wavefunctions)
    channels = getattr(result, "spin", None)
    channel_whole = None if channels is None else tuple(
        whole_partner_states(channel.wavefunctions) for channel in channels
    )
    result.wavefunctions = np.asarray(wavefunctions.to_full_host(), dtype=np.float64)
    if channels is not None:
        count = channels[0].eigenvalues.size
        host = result.wavefunctions
        result.spin = (
            replace(channels[0], wavefunctions=host[:, :count]),
            replace(channels[1], wavefunctions=host[:, count:]),
        )
    if whole is not None:
        result.parsec_dat_states = whole
    if channel_whole is not None and any(item is not None for item in channel_whole):
        result.parsec_dat_channel_states = channel_whole
    timing_stats = getattr(system.backend, "timing_stats", None)
    if timing_stats is not None:
        timing_stats.final_wavefunction_download_seconds += perf_counter() - started


# ----- the sectors -------------------------------------------------------------------------------------------


class HostSymmetrySCFEigensolver(CuPySymmetrySCFEigensolver):
    """The sectors of ``decomposition`` solved on the host, one after another (see the module text).

    ``backend_factory(kinetic, nonlocal)`` makes the host Hamiltonian of one sector (the native or SciPy backend);
    ``local_potential_getter`` returns the local field the SCF loop bound last (the orbit field of
    :class:`HostSectorBackend`).  The selection of the states, the growth and the trim of the sectors are those of
    :class:`.symmetry.CuPySymmetrySCFEigensolver`.
    """

    def __init__(
        self,
        full_operator: Any,
        negative_laplacian: Any,
        nonlocal_operator: NonlocalProjectorOperator,
        decomposition,
        *,
        timing_stats: CuPyTimingStats,
        local_potential_getter: Callable[[], Any] | None = None,
        backend_factory: Callable[[sp.csr_matrix, NonlocalProjectorOperator], HamiltonianBackend] | None = None,
        mpi_context: Any | None = None,
        **_device_options,
    ) -> None:
        # (_device_options: the cache, placement and filter options of the GPU route, which the host does not read)
        if mpi_context is not None:
            raise ValueError("the sectors of a CPU backend are those of one process (no MPI context)")
        refusal = irrep_units_refusal(decomposition, None) or host_decomposition_refusal(decomposition)
        if refusal is not None:
            raise ValueError(refusal)
        started = perf_counter()
        backend_name = getattr(full_operator, "backend_name", "scipy")
        if backend_factory is None:
            backend_factory = sector_backend_factory(backend_name)
        self.full_operator = full_operator
        self.decomposition = decomposition
        self.timing_stats = timing_stats
        self._local_potential_getter = local_potential_getter
        self._backend_factory = backend_factory
        self.backend_name = str(backend_name)
        self._state = None
        self._sector_counts = None
        self._solvers: list[HostSectorSolver] = []
        self._operators: list[HamiltonianBackend] = []
        self._sector_timing_stats = []
        self.scheduler_batches = 0
        self.scheduler_wall_seconds = 0.0
        self.memory_allocator_policy = "host memory (NumPy arrays)"
        self.sector_state_storage = "host"
        self.state_fit_bytes = None
        self._spill_staging = None
        self._spill_buffers = None
        self._spill_seconds = {}
        self._previous_memory_allocator = None
        self._memory_allocator_evaluated = True
        self.mpi_context = None
        self._mpi_latest_results = {}
        self._mpi_retained_results = {}
        self._later_filter_passes = {}
        self.ritz_handover_policy = "rotation"
        self._handover_passes = {}
        # the switches the inherited selection reads, as the GPU route reads them at construction
        sector_growth_release_setting()
        cut_sectors_first_setting()
        regrown_trim_setting()
        self.identity_sector_states = identity_sector_states_setting()
        sector_warm_growth_setting()
        warm_growth_host_setting()
        weighted_state_count_setting()
        count = int(decomposition.representation_count)
        self._primary_device_id = 0
        self.device_ids = ()
        self._owned_representations = tuple(range(count))
        self.sector_device_groups = {}
        self.process_divided_bases = None
        self.placement_record = None
        self._sector_device_ids = (0,) * count
        self.scheduler_workers = 1
        self.scheduler_mode = "host"
        self._serial_per_device = False
        self._streams = [None] * count
        self._executor = None
        self.pool_release_devices = ()
        self._pool_releases = {}
        self.bound_schedule = "inline"
        self._precompute_bounds = False
        self.collective_lanczos = False
        self._bound_streams = [None] * count
        self._bound_executor = None
        self._partner_units = ()
        self._solved_rows = tuple(int(decomposition.sector_size(index)) for index in range(count))
        self.partner_rows_record = None
        self.nested_representations = ()
        symmetric_rows = np.flatnonzero(np.all(decomposition.characters == 1, axis=1))
        if symmetric_rows.size != 1:
            raise RuntimeError("reflection character table has no unique totally symmetric sector")
        self.totally_symmetric_representation = int(symmetric_rows[0])

        from ..Laplacian import materialize_negative_laplacian
        from ..Symmetry.axis_reflection import compress_projectors_for_sectors
        from ..Symmetry.operator_cache import ReducedOperatorCacheInfo

        kinetic = sp.csr_matrix(materialize_negative_laplacian(negative_laplacian), dtype=np.float64)
        kinetic.sum_duplicates()
        kinetic.sort_indices()
        projectors = sp.csc_matrix(nonlocal_operator.projectors, dtype=np.float64)
        projectors.sort_indices()
        canonical = NonlocalProjectorOperator(
            projectors=projectors,
            signs=np.asarray(nonlocal_operator.signs, dtype=np.float64).copy(),
            labels=tuple(nonlocal_operator.labels),
        )
        laplacians = decomposition.reduce_operators(kinetic)
        nonlocals = decomposition.reduce_nonlocal_operators(
            compress_projectors_for_sectors(canonical, decomposition.reduction)
        )
        build_seconds = perf_counter() - started
        self.operator_cache_info = ReducedOperatorCacheInfo(
            enabled=False, status="disabled (host sectors)", key=None, path=None, hash_seconds=0.0,
            load_seconds=0.0, build_seconds=build_seconds, write_seconds=0.0, stencil_builder="csr",
        )
        self.totally_symmetric_stencil = None
        self._totally_symmetric_negative_laplacian = laplacians[self.totally_symmetric_representation]
        self._sector_orbits = tuple(
            np.ascontiguousarray(decomposition.sector_orbit_indices(index)) for index in range(count)
        )
        self._sector_expansions = None
        scales = []
        for orbits in self._sector_orbits:
            values = np.ascontiguousarray(1.0 / np.sqrt(decomposition.reduction.multiplicities[orbits]), dtype=np.float64)
            values.setflags(write=False)
            scales.append(values)
        self._sector_scales = tuple(scales)
        # the terms of the loop bound to each sector beside its backend (bind_sector_term), shared by the solvers of
        # both spin channels of the sector
        self._sector_terms = tuple({} for _ in range(count))
        for index in range(count):
            backend = backend_factory(laplacians[index], nonlocals[index])
            self._operators.append(backend)
            self._sector_timing_stats.append(CuPyTimingStats())
            self._solvers.append(self._new_sector_solver(index))
        self._sector_local_potentials = tuple(None for _ in range(count))
        self.assembled_sector_count = count
        self.local_potential_storage = "one host array per sector"
        self.finite_difference_storage = "float64_csr"
        self.finite_difference_neighbors = "private_per_representation"
        self.timing_stats.initialization_seconds += perf_counter() - started

    # ----- what the GPU route asks of its devices --------------------------------------------------------------

    def _new_sector_solver(self, representation: int) -> HostSectorSolver:
        return HostSectorSolver(self._operators[representation], self._sector_terms[representation])

    def bind_sector_term(self, name: str, representation: int, term) -> None:
        """Bind ``term`` (an object with ``apply``; ``None`` removes it) as the term ``name`` of
        :data:`SECTOR_TERM_NAMES` of sector ``representation``: every later solve of the sector, in either spin
        channel, applies it beside the backend.  The loop binds the terms of a channel before it solves that
        channel, as on the devices (``SCF/single_point.py``, ``hamiltonian``)."""

        if name not in SECTOR_TERM_NAMES:
            raise ValueError(f"a sector term is one of {', '.join(SECTOR_TERM_NAMES)}, not {name!r}")
        terms = self._sector_terms[int(representation)]
        if term is None:
            terms.pop(name, None)
        else:
            terms[name] = term

    def sector_term(self, name: str, representation: int):
        """The term ``name`` bound to sector ``representation`` (``None``: none)."""

        return self._sector_terms[int(representation)].get(name)

    def _configure_large_problem_allocator(self, counts) -> None:
        return None

    def restore_memory_allocator(self) -> None:
        return None

    def _margin_fraction_local(self, low, high, increment=None) -> float:
        # the margin of the first counts is kept whole: host memory is not planned per device
        return 1.0

    def ensure_ritz_vectors(self) -> int:
        return 0

    def prefetch_force_gradients(self) -> None:
        # (built when the forces ask: a thread beside the loop would take cores from it)
        return None

    def _release_sector_blocks(self, representation: int) -> None:
        return None

    def _update_local_potential(self, full_potential) -> None:
        from ..SCF.symmetry_fields import SymmetryScalarField

        if isinstance(full_potential, SymmetryScalarField):
            if full_potential.reduction is self.decomposition.reduction:
                wedge = full_potential.values
            elif getattr(full_potential.reduction, "subgroup", None) is self.decomposition.reduction:
                wedge = full_potential.reduction.to_subgroup(full_potential.values)
            else:
                raise ValueError("local potential uses a different symmetry map")
        else:
            wedge = self.decomposition.invariant_wedge_values(np.asarray(full_potential, dtype=np.float64))
        started = perf_counter()
        wedge = np.ascontiguousarray(wedge, dtype=np.float64)
        for representation, operator in enumerate(self._operators):
            if operator is not None:
                operator.update_local(np.ascontiguousarray(wedge[self._sector_orbits[representation]]))
        self.timing_stats.potential_update_seconds += perf_counter() - started

    def _run_one_sector(self, representation, count, settings, *, reset, grow=False, spectral_bound=None):
        solver = self._solvers[representation]
        if reset:
            if grow:
                solver.stage_growth_start(count, settings)
            else:
                solver.reset()
        return solver.solve(count, settings=settings)

    def _run_local_sector_jobs(self, representations, counts, settings, *, reset, grow=False):
        started = perf_counter()
        results = {}
        # The BLAS of the dense steps of each solve with the threads its size repays (sector_blas_threads), the
        # counts of the libraries put back afterwards.
        from ..Parallel.blas import blas_threads, set_blas_threads

        setting = sector_blas_threads_setting()
        previous = blas_threads() if setting != "keep" else {}
        current = None
        try:
            for representation in representations:
                if previous:
                    wanted = sector_blas_threads(
                        self._solved_rows[representation], int(counts[representation]), setting,
                        max(previous.values()),
                    )
                    if wanted != current:
                        set_blas_threads(wanted)
                        current = wanted
                results[representation] = self._run_one_sector(
                    representation, counts[representation], settings, reset=reset, grow=grow
                )
        finally:
            if previous and current is not None:
                set_blas_threads(1, previous=previous)
        self.scheduler_batches += 1
        elapsed = perf_counter() - started
        self.scheduler_wall_seconds += elapsed
        if reset:
            self.timing_stats.first_solve_seconds += elapsed
            self.timing_stats.first_solve_calls += 1
        else:
            self.timing_stats.subspace_solve_seconds += elapsed
            self.timing_stats.subspace_solve_calls += 1
        self.timing_stats.solve_calls += 1
        return results

    def __call__(self, operator, requested_states, *, settings, state=None):
        if operator is not self.full_operator:
            raise ValueError(
                "the host symmetry sectors received a Hamiltonian with a term they do not carry "
                f"({type(operator).__name__}); run with {CPU_SECTORS_SWITCH}=off"
            )
        return super().__call__(operator, requested_states, settings=settings, state=state)

    def _pack_selected_wedge_vectors(self, results, selected_representations, selected_columns):
        packed = super()._pack_selected_wedge_vectors(results, selected_representations, selected_columns)
        return HostSymmetryOrbitals(**{name: getattr(packed, name) for name in packed.__dataclass_fields__})

    def for_spin_channel(self, index: int) -> SectorSpinChannel:
        if index not in (0, 1):
            raise ValueError("a spin channel is 0 (up) or 1 (down)")
        channels = getattr(self, "_spin_channels", None)
        if channels is None:
            solvers = [self._new_sector_solver(representation) for representation in range(len(self._solvers))]
            self._channel_store = [
                None,
                {"_solvers": solvers, "_state": None, "_sector_counts": None, "_mpi_latest_results": {},
                 "_mpi_retained_results": {}},
            ]
            self._active_spin_channel = 0
            channels = self._spin_channels = (SectorSpinChannel(self, 0), SectorSpinChannel(self, 1))
        return channels[index]

    def replace_nonlocal_operator(self, nonlocal_operator) -> None:
        from ..Symmetry.axis_reflection import compress_projectors_for_sectors

        reduced = self.decomposition.reduce_nonlocal_operators(
            compress_projectors_for_sectors(nonlocal_operator, self.decomposition.reduction)
        )
        for representation, operator in enumerate(self._operators):
            operator.replace_nonlocal_operator(reduced[representation])
            self._solvers[representation].backend = operator

    # ----- forces ------------------------------------------------------------------------------------------------

    def _sector_force_gradients(self):
        """``(projectors, per-sector gradients, phases)``: the three gradient matrices reduced to every sector."""

        from types import SimpleNamespace

        from ..Symmetry.axis_reflection import compress_gradients_for_sectors, sector_gradient_atoms

        provider = self.projector_gradient_provider
        if provider is None:
            raise RuntimeError("this eigensolver was not given the projector gradients of its system")
        started = perf_counter()
        reduction = self.decomposition.reduction
        atoms = sector_gradient_atoms(reduction)
        gradients = compress_gradients_for_sectors(
            provider() if atoms is None else provider(atom_indices=atoms), reduction
        )
        self.projector_force_labels = tuple(gradients.labels)
        built = perf_counter()
        reduced = [
            self.decomposition.reduce_nonlocal_operators(
                SimpleNamespace(projectors=component, signs=gradients.signs, labels=gradients.labels)
            )
            for component in gradients.components
        ]
        per_sector = {
            representation: tuple(
                sp.csc_matrix(reduced[axis][representation].projectors, dtype=np.float64) for axis in range(3)
            )
            for representation in self._owned_representations
        }
        return len(gradients.labels), per_sector, {"gradients": built - started, "reduction": perf_counter() - built}

    def _projector_force_terms_local(self, representations, columns, occupations, gradients=None) -> np.ndarray:
        """``t[q, c] = 4 sum_n f_n s_q <beta_q|psi_n><d_c beta_q|psi_n>`` of the selected states of every sector."""

        count, per_sector, phases = self._force_gradients_now() if gradients is None else gradients
        contracted = perf_counter()
        total = np.zeros((count, 3), dtype=np.float64)
        for representation in self._owned_representations:
            selected = np.flatnonzero(representations == representation)
            if not selected.size:
                continue
            weights = np.asarray(occupations[selected], dtype=np.float64)
            if not np.array_equal(columns[selected], np.arange(selected.size)):
                raise RuntimeError("the selected states of a sector are not its leading columns")
            occupied = np.flatnonzero(weights != 0.0)
            if not occupied.size:
                continue
            weights = weights[: int(occupied[-1]) + 1]
            state = self._solvers[representation].device_state
            if state is None or int(state.subspace.vectors.shape[1]) < weights.size:
                raise RuntimeError("a sector no longer holds the orbitals of the last SCF iteration")
            vectors = np.asarray(state.subspace.vectors[:, : weights.size], dtype=np.float64)
            operator = self._operators[representation]
            projectors = getattr(operator, "projectors", None)
            signs = np.asarray(getattr(operator, "signs", ()), dtype=np.float64)
            if projectors is None or projectors.shape[1] == 0:
                continue
            signed = np.asarray(projectors.T @ vectors)[:count] * signs[:count, None]
            signed *= (4.0 * weights)[None, :]
            for axis, gradient in enumerate(per_sector[representation]):
                total[:, axis] += np.sum(signed * np.asarray(gradient.T @ vectors), axis=1)
        self.force_phase_seconds = {**phases, "contraction": perf_counter() - contracted}
        return total

    # ----- what the reports read ----------------------------------------------------------------------------

    @property
    def fused_projector_scatter(self) -> bool:
        return False

    @property
    def custom_projector_projection(self) -> bool:
        return False

    @property
    def projector_reduction_modes(self) -> str:
        return "host sparse products"

    @property
    def stencil_kernel(self) -> str:
        return f"host CSR ({self.backend_name})"

    @property
    def coefficient_codes(self) -> str:
        return "none (CSR coefficients)"

    @property
    def later_filter_precision(self) -> str:
        return "float64"

    @property
    def recorded_filter_graphs(self) -> str:
        return "none (host)"

    @property
    def ritz_pipeline(self) -> str | None:
        return None

    @property
    def exchange_copies(self) -> str | None:
        return None

    @property
    def low_memory_ritz_sectors(self) -> tuple[int, ...]:
        return ()

    @property
    def sector_pool_releases(self) -> dict:
        return {}

    @property
    def spill_staging(self):
        return None

    @property
    def ritz_handover(self) -> str:
        return "rotation"

    @property
    def ritz_handover_record(self) -> dict:
        return {}


__all__ = [
    "CPU_SECTORS_SWITCH",
    "CPU_SECTOR_BLAS_SWITCH",
    "HOST_CELL_FLOOR_ENTRIES",
    "HostSectorBackend",
    "HostSectorIdentity",
    "HostSectorSolver",
    "HostSymmetryDensityBuilder",
    "HostSymmetryOrbitals",
    "HostSymmetrySCFEigensolver",
    "cpu_sectors_setting",
    "host_backend_info",
    "host_cell_any_size",
    "host_decomposition_refusal",
    "host_sector_refusal",
    "materialize_host_wavefunctions",
    "sector_backend_factory",
    "sector_blas_threads",
    "sector_blas_threads_setting",
]
