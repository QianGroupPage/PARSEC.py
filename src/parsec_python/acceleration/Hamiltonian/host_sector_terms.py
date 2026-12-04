"""LDA+U and the orbital term of a meta-GGA in the symmetry sectors of a CPU run (``--device cpu``).

The sectors of the CPU backends (:mod:`..Eigensolvers.host_sectors`, ``PARSEC_CPU_SECTORS``) solve every sector
``U_G^T H U_G`` with the reference eigensolver on a host Hamiltonian of the sector (the fused OpenMP operator of the
native extension, or SciPy's CSR products) that carries the kinetic, local and nonlocal terms.  The terms an SCF loop
adds to the Hamiltonian of a channel join each sector beside it
(:meth:`..Eigensolvers.host_sectors.HostSymmetrySCFEigensolver.bind_sector_term`); the algebra of each is that of the
GPU route, which writes them into its device operators:

* LDA+U (:class:`HostSectorHubbard`, ``PARSEC_CPU_LDAU_SECTORS``).  ``H_U = sum_a |phi_a> D^a <phi_a|`` has the
  block ``U_G^T H_U U_G = P_G D P_G^T`` in sector ``G``, ``P_G = U_G^T P`` the projectors of every LDA+U atom
  reduced to the sector (:meth:`..Symmetry.representations.ReflectionRepresentationDecomposition.reduce_nonlocal_operators`),
  applied as the CPU full grid applies ``P D P^T`` (:class:`parsec_python.Hamiltonian.hubbard.HubbardOperator`).
  ``H_U`` commutes with the operations of the sectors where ``D`` turns with the d harmonics of the atoms, which the
  occupation matrices of the orbitals of all sectors do (``Hamiltonian/hubbard_device.py``); those of weighted
  sectors are averaged over the full group (``HubbardGroupAverage``), as on the GPU.  The occupation matrices are
  formed from the sector vectors, ``P^T psi = P_G^T c`` for an orbital ``psi = U_G c``, and so are the LDA+U forces,
  with the projector gradients reduced alike: :class:`.hubbard_device.DeviceHubbard` with its products on the host.
  The coefficients of the device operators (the fifteen columns per atom of ``augmented_nonlocal_operator``) have no
  counterpart: the native operator owns a copy of its KB signs, so the term is applied beside it.

Units Ry, bohr; projectors and orbitals carry PARSEC's ``sqrt(h^3)``.  Nothing here prints or opens files.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from parsec_python.Hamiltonian.hubbard import HUBBARD_ORBITALS, HubbardOperator, HubbardProjectors

from .hubbard_device import DeviceHubbard, sector_group_average

#: The name of the LDA+U term of a sector (``host_sectors.SECTOR_TERM_NAMES``).
HUBBARD_TERM = "hubbard"


class HostSectorHubbard(DeviceHubbard):
    """The LDA+U term of a CPU run in the host sectors (see the module text).

    ``projectors`` are the LDA+U projectors of the reference system, ``kb_count`` the number of its KB columns,
    ``backend`` the :class:`..Eigensolvers.host_sectors.HostSectorBackend`, ``sectors`` its
    :class:`..Eigensolvers.host_sectors.HostSymmetrySCFEigensolver`, ``average`` the group average of weighted
    sectors (``None``: the sectors solve every partner).  The sector terms hold the projectors of every LDA+U atom
    (no orbits), so the occupation matrices are those of every atom.
    """

    def __init__(self, projectors: HubbardProjectors, kb_count: int, backend, sectors, average=None) -> None:
        super().__init__(projectors, kb_count, backend, sectors, None, average)

    def _set_projectors(self, projectors: HubbardProjectors) -> None:
        super()._set_projectors(projectors)
        # the projectors of every LDA+U atom reduced to each sector, the factor of its term (by representation)
        self._sector_projectors: dict[int, HubbardProjectors] = {}

    def sector_projectors(self, representation: int) -> HubbardProjectors:
        """``P_G`` of sector ``representation`` as :class:`HubbardProjectors` (CSC, the rows of the sector)."""

        key = int(representation)
        found = self._sector_projectors.get(key)
        if found is None:
            columns = sp.csc_matrix(self._host_columns(key, "P").T, dtype=np.float64)
            columns.sort_indices()
            found = replace(self.projectors, projectors=columns)
            self._sector_projectors[key] = found
        return found

    def move(self, moved):
        """Take the projectors of moved atoms (``moved``: the reference system of the new structure) and return the
        KB factor for the sectors; the term is unbound until the next loop binds its first ``D``."""

        projectors = moved.hubbard
        if projectors is None or tuple(projectors.atom_indices) != tuple(self.projectors.atom_indices):
            raise ValueError("moved atoms must keep their LDA+U atoms")
        self.kb_count = int(len(moved.nonlocal_operator.signs))
        if self.average is not None:
            self.average = sector_group_average(
                projectors, self.sectors.decomposition.reduction, moved.atoms, moved.grid
            )
        self._set_projectors(projectors)
        self.bind(None)
        return moved.nonlocal_operator

    def bind(self, potentials) -> None:
        """Bind ``P_G D P_G^T`` of ``D`` (``(atoms, 5, 5)``; ``None`` removes the term) to every sector."""

        started = perf_counter()
        for representation in self.sectors._owned_representations:
            term = (
                None
                if potentials is None
                else HubbardOperator(self.sector_projectors(representation), np.asarray(potentials, dtype=np.float64))
            )
            self.sectors.bind_sector_term(HUBBARD_TERM, representation, term)
        self.bind_seconds += perf_counter() - started

    def _sector_device(self, key, vectors) -> int:
        return 0

    def _block_products(self, key, device: int, block, weights, gradients=None, left_kind: str = "P"):
        """``sum_n f_n c c^T`` and, with ``gradients``, ``sum_n f_n g_c c^T`` of one host block (``(atoms, 5, 5)``
        and ``(3, atoms, 5, 5)``), the products of :meth:`.DeviceHubbard._block_products` with NumPy."""

        atoms = self._left_atoms(left_kind)
        weights = np.asarray(weights, dtype=np.float64)
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[:, None]
        count = int(block.shape[1])
        occupation = np.zeros((atoms, HUBBARD_ORBITALS, HUBBARD_ORBITALS), dtype=np.float64)
        slopes = None if gradients is None else np.zeros((3, atoms, HUBBARD_ORBITALS, HUBBARD_ORBITALS))
        if not count or not np.any(weights[:count] != 0.0):
            return occupation, slopes
        factors = weights[:count]
        overlaps = np.asarray(self._host_columns(key, left_kind) @ block).reshape(atoms, HUBBARD_ORBITALS, count)
        transposed = np.swapaxes(overlaps, 1, 2)
        occupation += np.matmul(overlaps * factors[None, None, :], transposed)
        if gradients is not None:
            for axis in range(3):
                slope = np.asarray(self._host_columns(key, f"G{axis}", gradients) @ block)
                slopes[axis] += np.matmul(
                    slope.reshape(atoms, HUBBARD_ORBITALS, count) * factors[None, None, :], transposed
                )
        return occupation, slopes


def host_sector_hubbard_for(reference, backend, sectors) -> HostSectorHubbard | None:
    """The :class:`HostSectorHubbard` of a CPU run in the host sectors, ``None`` without LDA+U or sectors."""

    projectors = getattr(reference, "hubbard", None)
    decomposition = getattr(sectors, "decomposition", None)
    if projectors is None or decomposition is None:
        return None
    average = sector_group_average(projectors, decomposition.reduction, reference.atoms, reference.grid)
    return HostSectorHubbard(projectors, len(reference.nonlocal_operator.signs), backend, sectors, average)


# ----- products on the threads of the process ------------------------------------------------------------------------

#: Entries of a CSR product (nonzeros times columns) from which it is split by rows over the threads of the process.
PARALLEL_PRODUCT_ENTRIES = 2**21

_POOL = None
_POOL_LOCK = None


def host_term_threads() -> int:
    """The threads of the products of the host terms: the OpenMP team of the native extension where it is built
    (``--threads``), else ``OMP_NUM_THREADS``, else the CPUs of the process less four (the rule of the extension)."""

    try:
        from ..backends.native import native_available, native_build_info

        if native_available():
            return max(1, int(dict(native_build_info()).get("openmp_max_threads", 1)))
    except Exception:  # (an extension that cannot report its team: the rule below)
        pass
    import os

    value = os.environ.get("OMP_NUM_THREADS", "").strip()
    if value.isdigit() and int(value) >= 1:
        return int(value)
    from ..Parallel.pool import available_cpus

    return max(1, int(available_cpus()) - 4)


def _pool(threads: int):
    global _POOL, _POOL_LOCK
    import threading
    from concurrent.futures import ThreadPoolExecutor

    if _POOL_LOCK is None:
        _POOL_LOCK = threading.Lock()
    with _POOL_LOCK:
        if _POOL is None or _POOL._max_workers != threads:
            if _POOL is not None:
                _POOL.shutdown(wait=True)
            _POOL = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="parsec-host-term")
        return _POOL


class RowParts:
    """A CSR matrix with its row blocks for ``M @ X`` on the threads of the process.

    SciPy's CSR products release the GIL, so blocks of rows run side by side; every row is the sum of its entries in
    the order of the whole matrix, so the product is the same to the bit for every number of blocks.  Up to
    :data:`PARALLEL_PRODUCT_ENTRIES` nonzeros times columns, or with one thread, the whole matrix in one product.
    """

    def __init__(self, matrix: sp.csr_matrix, threads: int | None = None) -> None:
        self.matrix = sp.csr_matrix(matrix, dtype=np.float64)
        self.matrix.sort_indices()
        self.shape = self.matrix.shape
        self.threads = host_term_threads() if threads is None else max(1, int(threads))
        self._blocks = None

    def _parts(self):
        if self._blocks is None:
            rows, nonzeros = int(self.shape[0]), int(self.matrix.nnz)
            # contiguous blocks of about equal nonzeros
            targets = np.linspace(0, nonzeros, self.threads + 1)
            bounds = np.unique(np.concatenate(([0], np.searchsorted(self.matrix.indptr, targets[1:-1]), [rows])))
            self._blocks = [
                (int(start), int(stop), self.matrix[int(start) : int(stop)])
                for start, stop in zip(bounds[:-1], bounds[1:])
                if stop > start
            ]
        return self._blocks

    def __matmul__(self, block):
        block = np.asarray(block, dtype=np.float64)
        columns = 1 if block.ndim == 1 else int(block.shape[1])
        if self.threads == 1 or int(self.matrix.nnz) * columns < PARALLEL_PRODUCT_ENTRIES:
            return np.asarray(self.matrix @ block)
        parts = self._parts()
        if len(parts) == 1:
            return np.asarray(self.matrix @ block)
        output = np.empty((int(self.shape[0]),) + block.shape[1:], dtype=np.float64)

        def product(part) -> None:
            start, stop, rows = part
            output[start:stop] = rows @ block

        for _ in _pool(self.threads).map(product, parts):
            pass
        return output


# ----- the orbital term of a meta-GGA -------------------------------------------------------------------------------

#: The name of the orbital term of a meta-GGA in a sector (``host_sectors.SECTOR_TERM_NAMES``).
KINETIC_TERM = "kinetic"


class HostKineticTerm:
    """``sum_a B_a^T diag(v_a) B_a`` (and the orbital form's ``2 [P^T diag(W'_a) B_a + B_a^T diag(W'_a) P]``) of one
    sector on the host: :class:`.meta_gga_device.DeviceKineticTerm` with SciPy's CSR products.

    ``derivatives`` are the :class:`.meta_gga_device.SectorDerivative` of the sector (or of the full grid),
    ``target_orbits`` per derivative the wedge orbits of its target (``None`` on the full grid), ``source_orbits``
    those of the sector itself.  :meth:`bind` takes ``vtau`` (and ``W`` along the derivative directions) in the
    layout of the wedge (or of the full grid); :attr:`spectral_margin` is Gershgorin's bound of the bound term.
    """

    def __init__(self, derivatives, target_orbits, source_orbits=None, threads: int | None = None) -> None:
        threads = host_term_threads() if threads is None else threads
        self.forward = [RowParts(item.matrix, threads) for item in derivatives]
        self.backward = [RowParts(sp.csr_matrix(item.matrix.T), threads) for item in derivatives]
        self.targets = [item.target for item in derivatives]
        self.orbits = [None if orbits is None else np.asarray(orbits, dtype=np.int64) for orbits in target_orbits]
        self._source_orbits = None if source_orbits is None else np.asarray(source_orbits, dtype=np.int64)
        self.rows = int(self.forward[0].shape[1])
        self.potentials: list = [None] * len(self.forward)
        self.doubled_fluxes: list = [None] * len(self.forward)
        self._shared = None
        self.shared_orbits = None
        self.spectral_margin = 0.0
        # the row sums of Gershgorin's bound (the start vector of the targeted Lanczos bound, spectral_start_vector)
        self.row_sums = None

    def shared_rows(self) -> list:
        """Per derivative ``(target rows, source rows)`` of the orbits of both sectors (``None``: the same rows)."""

        if self._shared is None:
            shared, orbits = [], []
            for target in self.orbits:
                if target is None or self._source_orbits is None:
                    shared.append(None)
                    orbits.append(None)
                    continue
                common, target_rows, source_rows = np.intersect1d(
                    target, self._source_orbits, assume_unique=True, return_indices=True
                )
                shared.append((target_rows.astype(np.int64), source_rows.astype(np.int64)))
                orbits.append(common)
            self._shared = shared
            self.shared_orbits = orbits
        return self._shared

    @property
    def bound(self) -> bool:
        return self.potentials[0] is not None

    def bind(self, potential, fluxes=None) -> None:
        values = np.asarray(potential, dtype=np.float64)
        for index, orbits in enumerate(self.orbits):
            selected = values if orbits is None else values[orbits]
            if selected.shape != (self.forward[index].shape[0],):
                raise ValueError("vtau does not match the derivative of the operator")
            self.potentials[index] = np.ascontiguousarray(selected)
        if fluxes is None:
            self.doubled_fluxes = [None] * len(self.forward)
        else:
            if len(fluxes) != len(self.forward):
                raise ValueError("W needs one component per derivative direction")
            shared = self.shared_rows()
            for index, orbits in enumerate(self.orbits):
                component = np.asarray(fluxes[index], dtype=np.float64)
                selected = component if orbits is None else component[orbits]
                if selected.shape != (self.forward[index].shape[0],):
                    raise ValueError("W does not match the derivative of the operator")
                if shared[index] is not None:
                    selected = selected[shared[index][0]]
                self.doubled_fluxes[index] = np.ascontiguousarray(2.0 * selected)
        self.spectral_margin = self._row_sum_bound()

    def _row_sum_bound(self) -> float:
        """Gershgorin's bound of the term (:meth:`.meta_gga_device.DeviceKineticTerm._row_sum_bound`)."""

        total = None
        for index, (forward, backward, potential) in enumerate(zip(self.forward, self.backward, self.potentials)):
            row_sums = np.asarray(abs(forward.matrix) @ np.ones(forward.shape[1])).ravel()
            weights = np.abs(potential) * row_sums
            doubled = self.doubled_fluxes[index]
            shared = None if doubled is None else self._shared[index]
            if doubled is not None:
                flux = np.abs(doubled)
                if shared is None:
                    weights = weights + flux
                else:
                    weights[shared[0]] += flux
            contribution = np.asarray(abs(backward.matrix) @ weights).ravel()
            if doubled is not None:
                if shared is None:
                    contribution += flux * row_sums
                else:
                    contribution[shared[1]] += flux * row_sums[shared[0]]
            total = contribution if total is None else total + contribution
        self.row_sums = total
        return float(total.max()) if total is not None and total.size else 0.0

    @property
    def spectral_start_vector(self):
        """The row sums of Gershgorin's bound of the bound term (``None`` before a bind): the start of the targeted
        Lanczos bound (``PARSEC_META_GGA_FILTER_BOUND=targeted``), as ``row_sums`` of
        :class:`.meta_gga_device.DeviceKineticTerm`."""

        return self.row_sums

    def apply(self, block) -> np.ndarray:
        """``H_tau X`` (a new array of the layout of ``X``)."""

        columns = np.asarray(block, dtype=np.float64)
        was_vector = columns.ndim == 1
        if was_vector:
            columns = columns[:, None]
        result = np.zeros_like(columns)
        for index, (forward, backward, potential) in enumerate(zip(self.forward, self.backward, self.potentials)):
            derivative = np.asarray(forward @ columns)
            scaled = potential[:, None] * derivative
            doubled = self.doubled_fluxes[index]
            if doubled is None:
                result += np.asarray(backward @ scaled)
                continue
            # 2 W' P x into the scaled derivative, then B^T s + P^T 2 W' (B x)
            shared = self._shared[index]
            if shared is None:
                scaled += doubled[:, None] * columns
                result += np.asarray(backward @ scaled) + doubled[:, None] * derivative
                continue
            target_rows, source_rows = shared
            scaled[target_rows] += doubled[:, None] * columns[source_rows]
            result += np.asarray(backward @ scaled)
            result[source_rows] += doubled[:, None] * derivative[target_rows]
        return result[:, 0] if was_vector else result

    def kinetic_sums(self, block, occupations, gradient: bool = False):
        """Per derivative ``sum_n f_n (B_a x_n)^2`` on the rows of its target; with ``gradient`` also
        ``sum_n f_n x_n (B_a x_n)`` on the shared rows: ``(squares, products)``."""

        weights = np.asarray(occupations, dtype=np.float64)
        block = np.asarray(block, dtype=np.float64)
        shared = self.shared_rows() if gradient else None
        sums, products = [], []
        for index, forward in enumerate(self.forward):
            values = np.asarray(forward @ block)
            sums.append((values * values) @ weights)
            if gradient:
                rows = shared[index]
                if rows is None:
                    products.append((block * values) @ weights)
                else:
                    target_rows, source_rows = rows
                    products.append((block[source_rows] * values[target_rows]) @ weights)
        return (sums, products) if gradient else sums


class HostSectorMetaGGA:
    """The orbital term of a meta-GGA in the host sectors of a CPU run (``system.meta_gga_device``).

    :class:`.meta_gga_device.DeviceMetaGGA` with the terms of :class:`HostKineticTerm` bound to the sectors
    (:meth:`..Eigensolvers.host_sectors.HostSymmetrySCFEigensolver.bind_sector_term`) and ``tau`` (and the orbital
    form of the density gradient) summed from the sector vectors on the host.  ``sectors`` is the host sector
    eigensolver, ``reducer`` the orbit fields of the loop, ``grid`` the grid of the run.
    """

    def __init__(self, *, backend, sectors, reducer, grid) -> None:
        self.backend = backend
        self.sectors = sectors
        self.reducer = reducer
        self.grid = grid
        self.terms: dict = {}
        self.directions = np.eye(3)
        self.statistics = dict(build_seconds=0.0, bind_seconds=0.0, tau_seconds=0.0, tau_calls=0, binds=0)
        self.weighted_maps = None
        self._bound_none = True

    def prepare(self) -> None:
        if self.terms:
            return
        from .meta_gga_device import (
            WeightedOrbitMaps,
            derivative_directions,
            sector_derivatives,
            target_orbit_indices,
            weighted_sectors,
        )

        started = perf_counter()
        decomposition = self.sectors.decomposition
        wanted = list(self.sectors._owned_representations)
        derivatives = sector_derivatives(self.grid, decomposition, wanted)
        if weighted_sectors(decomposition):
            if self.reducer is None:
                raise NotImplementedError("the meta-GGA term of weighted sectors needs the fields on orbits")
            self.weighted_maps = WeightedOrbitMaps(self.grid, decomposition.reduction, self.reducer.reduction)
        else:
            self.directions = derivative_directions(decomposition.reduction)[0]
        for representation in wanted:
            pieces = derivatives[representation]
            orbits = [target_orbit_indices(decomposition, item.target) for item in pieces]
            self.terms[representation] = HostKineticTerm(
                pieces, orbits, source_orbits=decomposition.sector_orbit_indices(representation)
            )
        self.statistics["build_seconds"] += perf_counter() - started

    @property
    def device_bytes(self) -> dict[int, int]:
        return {}

    @property
    def flux_device_bytes(self) -> dict[int, int]:
        return {}

    def _values(self, field) -> np.ndarray:
        if self.reducer is not None:
            return np.ascontiguousarray(self.reducer.wedge_values(field), dtype=np.float64)
        return np.ascontiguousarray(field, dtype=np.float64)

    def _layout(self, values):
        return self.reducer.field(values) if self.reducer is not None else values

    def bind(self, kinetic_potential, gradient_flux=None) -> None:
        """Bind ``vtau`` (and ``W`` of the orbital form, three Cartesian components in the layout of ``vtau``) to
        every sector; ``None`` removes the term."""

        if kinetic_potential is None:
            if gradient_flux is not None:
                raise ValueError("W of the orbital form comes with vtau")
            if not self._bound_none:
                for representation in self.terms:
                    self.sectors.bind_sector_term(KINETIC_TERM, representation, None)
                self._bound_none = True
            return
        self.prepare()
        started = perf_counter()
        values = self._values(kinetic_potential)
        rotated = None
        if gradient_flux is not None:
            components = np.stack([self._values(component) for component in gradient_flux])
            if components.shape != (3, values.size):
                raise ValueError("W needs three components in the layout of vtau")
            if self.weighted_maps is not None:
                rotated = np.ascontiguousarray(self.weighted_maps.vector_to_subgroup(components))
            else:
                rotated = np.ascontiguousarray(self.directions.T @ components)
        if self.weighted_maps is not None:
            values = self.weighted_maps.scalar_to_subgroup(values)
        for representation, term in self.terms.items():
            term.bind(values, None if rotated is None else list(rotated))
            self.sectors.bind_sector_term(KINETIC_TERM, representation, term)
        self._bound_none = False
        self.statistics["bind_seconds"] += perf_counter() - started
        self.statistics["binds"] += 1

    def tau(self, wavefunctions, occupations, degeneracy: float, gradient: bool = False):
        """``tau`` (Hartree) of the sector orbitals as an orbit field (with ``gradient`` also the three Cartesian
        components of the orbital form of the density gradient), as :meth:`.meta_gga_device.DeviceMetaGGA.tau`."""

        from ..Eigensolvers.symmetry import CuPySymmetryOrbitals

        self.prepare()
        started = perf_counter()
        factor = 0.5 * float(degeneracy) / float(self.grid.volume_element)
        gradient_factor = 2.0 * float(degeneracy) / float(self.grid.volume_element)
        occupations = np.asarray(occupations, dtype=np.float64)
        if isinstance(wavefunctions, CuPySymmetryOrbitals):
            tau, along = self._sector_tau(wavefunctions, occupations, gradient)
            if self.weighted_maps is not None:
                tau = self.weighted_maps.scalar_average(tau)
                if gradient:
                    along = self.weighted_maps.vector_average(along)
            tau = factor * tau
            cartesian = self.directions @ (gradient_factor * along) if gradient else None
        else:
            # full-grid orbitals (a materialized result): the reference's tau, reduced to the orbits
            from parsec_python.V_xc.meta_gga import grid_gradient, kinetic_energy_density, orbital_density_gradient

            block = np.asarray(wavefunctions, dtype=np.float64)
            derivative = grid_gradient(self.grid)
            volume = self.grid.volume_element
            full = kinetic_energy_density(block, occupations, derivative, volume, degeneracy=degeneracy)
            tau = full if self.reducer is None else self.reducer.wedge_values(self.reducer.from_full(full))
            cartesian = None
            if gradient:
                components = np.asarray(
                    orbital_density_gradient(block, occupations, derivative, volume, degeneracy=degeneracy)
                )
                if self.reducer is not None:
                    rows = np.asarray(self.reducer.reduction.representative_rows, dtype=np.int64)
                    components = components[:, rows]
                cartesian = components
        result = self._layout(np.ascontiguousarray(tau))
        self.statistics["tau_seconds"] += perf_counter() - started
        self.statistics["tau_calls"] += 1
        if not gradient:
            return result
        return result, tuple(self._layout(np.ascontiguousarray(row)) for row in cartesian)

    def _sector_tau(self, wavefunctions, occupations, gradient: bool):
        """Per orbit ``sum_n f_n sum_a (B x)^2 / m`` and (``gradient``) ``sum_n f_n x (B_a x) / m``."""

        from .meta_gga_device import target_orbit_indices

        decomposition = self.sectors.decomposition
        multiplicities = np.asarray(decomposition.reduction.multiplicities, dtype=np.float64)
        wedge = np.zeros(decomposition.wedge_size, dtype=np.float64)
        along = np.zeros((3, decomposition.wedge_size), dtype=np.float64) if gradient else None
        if any(item is not None for item in (getattr(wavefunctions, "sector_expansions", None) or ())):
            raise NotImplementedError(
                "the meta-GGA kinetic density reads the sector orbitals on the rows of their sectors "
                "(PARSEC_ORBITAL_IRREP_ROWS=sector)"
            )
        for representation in range(decomposition.representation_count):
            output_columns = np.flatnonzero(wavefunctions.representations == representation)
            if output_columns.size == 0:
                continue
            term = self.terms.get(representation)
            if term is None:
                raise RuntimeError(f"sector {representation} has no meta-GGA term")
            weights = occupations[output_columns]
            if wavefunctions.sector_vectors is not None:
                vectors = np.asarray(wavefunctions.sector_vectors[representation])
                source = wavefunctions.representation_columns[output_columns]
                prefix = np.array_equal(source, np.arange(source.size, dtype=source.dtype))
                block = vectors[:, : source.size] if prefix else vectors[:, source]
            else:
                orbits = decomposition.sector_orbit_indices(representation)
                scaled = np.asarray(wavefunctions.scaled_wedge_vectors)
                block = scaled[orbits][:, output_columns] * np.sqrt(multiplicities[orbits])[:, None]
            sums = term.kinetic_sums(block, weights, gradient=gradient)
            if gradient:
                sums, products = sums
                for axis, (orbits, values) in enumerate(zip(term.shared_orbits, products)):
                    along[axis, orbits] += values / multiplicities[orbits]
            for target, values in zip(term.targets, sums):
                orbits = target_orbit_indices(decomposition, target)
                wedge[orbits] += values / multiplicities[orbits]
        return wedge, along


def host_sector_meta_gga_for(reference, backend, sectors, reducer) -> HostSectorMetaGGA | None:
    """The :class:`HostSectorMetaGGA` of a meta-GGA run in the host sectors (``None`` without either)."""

    scf = getattr(getattr(reference, "input", None), "scf", None)
    if sectors is None or not getattr(scf, "is_meta_gga", False):
        return None
    term = HostSectorMetaGGA(backend=backend, sectors=sectors, reducer=reducer, grid=reference.grid)
    term.prepare()
    return term


__all__ = [
    "HUBBARD_TERM",
    "HostKineticTerm",
    "HostSectorHubbard",
    "HostSectorMetaGGA",
    "KINETIC_TERM",
    "host_sector_hubbard_for",
    "host_sector_meta_gga_for",
]
