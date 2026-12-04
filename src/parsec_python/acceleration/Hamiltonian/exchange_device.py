"""Exact exchange of a hybrid functional on the devices of a CuPy calculation.

The physics is that of :mod:`parsec_python.V_xc.exchange_operator` (units Ry
and bohr, orbitals ``q = sqrt(h^3) psi``, occupations ``f`` in ``[0, 1]`` per
spin, spin weight ``w`` 2 for an unpolarized set and 1 per channel):

``W = V_x Psi``,  ``(V_x q)_k = - sum_(j occ) f_j q_j v[q_j q_k / h^3]``,
``M = -Psi^T W = L L^T``,  ``xi = W L^-T``,  ``a_x V_ACE = -a_x xi xi^T``,
``E_x = (w/2) sum_i f_i <q_i|W_i>``

(adaptively compressed exchange: Lin, J. Chem. Theory Comput. 12, 2242
(2016); its use in SPARC: Jing, Suryanarayana, arXiv:2406.16998, Sec. 2.2,
and the batched pair solves of Jing, Sharma, Pask, Suryanarayana,
arXiv:2501.16572, Sec. 3, whose principles are followed here without any
SPARC code; the signs and the triangular factor are those of
:mod:`parsec_python.V_xc.exchange_operator`).  What this module adds is where
the arrays are.

Orbitals.  The eigensolvers of an accelerated calculation keep the orbitals
of a spin channel either as one full-grid block on one device, or in the
symmetry sectors of the exact reflection group, each sector on its device
(:class:`parsec_python.acceleration.Eigensolvers.symmetry.CuPySymmetryOrbitals`),
or on the host where a sector was spilled.  An orbital of sector ``G`` is
``q = U_G c`` with the orthonormal expansion ``U_G`` (phase times
``1/sqrt(|O|)`` on the points of each orbit, :class:`SectorExpansion`).  The
occupied density matrix of each channel is invariant under the group, so
``V_x`` commutes with it: ``V_x U_G c`` lies in sector ``G`` again, ``M`` is
block diagonal over the sectors, and the compressed operator of each
sector is ``-xi_G xi_G^T`` with ``xi_G = U_G^T xi`` (sector rows, the
sector's own columns).  ``W_G = U_G^T W`` and ``xi_G`` therefore take the
memory of the sector's orbitals on the sector's device, nothing more.

Pair densities.  A pair density ``q_j q_k`` of two orbitals of sectors ``A``
and ``B`` lies in sector ``A B``; the Kronecker-product Poisson solver
(:class:`parsec_python.acceleration.Hartree.kronecker_device.DeviceKroneckerPoisson`)
solves it on the box of the domain.
The occupied columns of every sector are cut into blocks of
``Exx_Batch_Size`` columns; a tile is a pair of blocks (each unordered pair
once, a block with itself for its pairs ``i <= j``, an empty target block
with every occupied block).  Tiles go to the devices of the process, the
most expensive first, each to the least loaded device.  The folded parts of
``W`` are added to ``W_G`` on the device of the sector, with a lock per
sector.  Every pair is solved once, wherever its two orbitals are.

Two paths form a tile.  Orbitals on the full grid, and sector orbitals with
``PARSEC_CUPY_EXCHANGE_PARITY=off``: the device unfolds the two blocks to the
full grid, solves their pair densities ``Exx_Batch_Size`` at a time,
accumulates both blocks' parts of ``W`` on the full grid and folds them back.
Sector orbitals of a box symmetric about the origin (the default): the
sectors are irreducible representations of a group of diagonal reflections
(or contain one), so a sector function is a sum of ``m = 8/g`` reflection
parity classes and is fixed by its values at the images ``h_c r`` of the
octant points ``r`` under one operation ``h_c`` of each coset of the group
(:class:`ParityGroup`).  A tile gathers its blocks into that coset form
(``m R`` rows, ``R`` the octant points, about ``N/g``), forms the class
components of its pair densities (:func:`parity_densities`), solves each
class on the octant (:meth:`DevicePairSolvers.solve_parity`), accumulates
``W`` in coset form (:func:`parity_update`) and folds it with one gather per
sector row (:class:`ParitySector`).  No full-grid block is formed; the
result is the full-grid path's to round-off.

Weighted sectors.  The sectors of a subgroup ``H`` of the point group ``G``
with weights (``PARSEC_ORBITAL_GROUP_HYBRID=auto``, :class:`WeightedExchange`)
hold one partner of some degenerate levels.  The density matrix of their
weighted, ``G``-averaged density is ``sum_s (o_s/[G:H]) sum_c F_cs F_cs^T``
(``o_s`` the occupation times the weight, ``F_cs(r) = phi_s(c r)`` for the
right coset representatives ``c``, :mod:`..Symmetry.exchange_partners`), for
every solved sector (``PARSEC_WEIGHTED_EXCHANGE_IMAGES=on``, and ``auto`` for a
periodic cell: the average over ``G`` of ``o_s phi_s phi_s^T`` for any state of
the sector); under ``off`` (``auto`` for a cluster) a sector whose levels have
all their partners among the solved states takes ``o_s phi_s phi_s^T`` instead,
which is that average for pure partners only.  The coset images are blocks of their own
(:class:`ImageExpansion`): partners of every target (tiles of kind
``image``, the ``W`` of the target only), never targets, since ``K``
commutes with ``G`` and ``W`` of a solved state lies in its sector.  Their
pair densities take the parity classes where the images keep the
reflections of the sectors (the diagonal subgroup of ``H``, normal in ``G``
for Td over D2d and Oh over D4h), the full grid otherwise.  ``E_x`` and the
ACE of every solved sector are those of the solved states with ``o_s``.

Nothing here prints or opens files.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
from threading import Lock
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from parsec_python.V_xc.exact_exchange import exchange_occupation_threshold


# ---------------------------------------------------------------------------
# Orbitals of one channel, sector by sector.
# ---------------------------------------------------------------------------


# A persistent stream per device for gathering the columns of a basis that
# another device reads (CuPy's pool keeps the blocks freed on a stream for
# that stream: they are returned after every build, release_gather_blocks).
_GATHER_STREAMS: dict[int, Any] = {}
# Bytes of one chunk of a host basis in the products of the energies and of M.
_PRODUCT_CHUNK_BYTES = 256 * 1024 * 1024
_GATHER_LOCK = Lock()


def _gather_stream(cp, device: int):
    """The gather stream of ``device``; the caller holds ``_GATHER_LOCK``."""

    stream = _GATHER_STREAMS.get(int(device))
    if stream is None:
        with cp.cuda.Device(int(device)):
            stream = cp.cuda.Stream(non_blocking=True)
        _GATHER_STREAMS[int(device)] = stream
    return stream


def release_gather_blocks(cp) -> None:
    """Return the pool blocks of the gather streams to their devices."""

    with _GATHER_LOCK:
        streams = list(_GATHER_STREAMS.items())
    for device, stream in streams:
        with cp.cuda.Device(device):
            stream.synchronize()
            cp.get_default_memory_pool().free_all_blocks(stream=stream)


class SectorExpansion:
    """``U_G`` of one symmetry sector: its rows on the full grid and back.

    ``point_rows[p]`` is the sector row of the orbit of full-grid point
    ``p`` (``-1`` where the sector's character rejects the orbit) and
    ``point_weights[p]`` the phase of ``p`` times ``1/sqrt(|O|)`` (zero where
    rejected): ``(U_G c)[p] = point_weights[p] c[point_rows[p]]``.
    ``orbit_points[r]`` lists the full-grid points of row ``r`` (padded with
    ``0`` and weight ``0``): ``(U_G^T q)[r] = sum_k orbit_weights[r, k]
    q[orbit_points[r, k]]``, a fixed-order sum.  Device copies are made per
    device on first use.
    """

    def __init__(
        self,
        full_to_wedge: np.ndarray,
        phases: np.ndarray,
        sector_orbits: np.ndarray,
        sector_scales: np.ndarray,
        wedge_size: int,
    ) -> None:
        full_to_wedge = np.asarray(full_to_wedge, dtype=np.int64)
        phases = np.asarray(phases, dtype=np.float64)
        sector_orbits = np.asarray(sector_orbits, dtype=np.int64)
        scales = np.asarray(sector_scales, dtype=np.float64)
        self.full_size = int(full_to_wedge.size)
        self.rows = int(sector_orbits.size)
        wedge_to_row = np.full(int(wedge_size), -1, dtype=np.int64)
        wedge_to_row[sector_orbits] = np.arange(self.rows, dtype=np.int64)
        point_rows = wedge_to_row[full_to_wedge]
        admitted = point_rows >= 0
        weights = np.zeros(self.full_size, dtype=np.float64)
        weights[admitted] = phases[admitted] * scales[point_rows[admitted]]
        self.point_rows = np.where(admitted, point_rows, 0)
        self.point_weights = weights
        # Points of every row, in increasing point order.
        points = np.flatnonzero(admitted)
        order = np.argsort(point_rows[points], kind="stable")
        points = points[order]
        rows_of = point_rows[points]
        counts = np.bincount(rows_of, minlength=self.rows)
        width = int(counts.max(initial=1))
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        slot = np.arange(points.size) - np.repeat(starts, counts)
        self.orbit_points = np.zeros((self.rows, width), dtype=np.int64)
        self.orbit_weights = np.zeros((self.rows, width), dtype=np.float64)
        self.orbit_points[rows_of, slot] = points
        self.orbit_weights[rows_of, slot] = weights[points]
        # 1/sqrt|O_w| of every row (the parity classes fold W with it).
        self.row_scales = np.ascontiguousarray(scales)
        self._device: dict[int, tuple] = {}
        self._lock = Lock()
        self._parity: dict = {}

    def _arrays(self, cp):
        device = int(cp.cuda.Device().id)
        with self._lock:
            found = self._device.get(device)
            if found is None:
                found = tuple(
                    cp.asarray(array)
                    for array in (
                        self.point_rows,
                        self.point_weights,
                        self.orbit_points,
                        self.orbit_weights,
                    )
                )
                self._device[device] = found
        return found

    def unfold(self, cp, block):
        """``U_G C`` of a sector block on the current device (full grid x columns, F order)."""

        point_rows, point_weights, _, _ = self._arrays(cp)
        full = cp.asfortranarray(block[point_rows, :])
        full *= point_weights[:, None]
        return full

    def fold(self, cp, full):
        """``U_G^T F`` of a full-grid block on the current device (sector rows x columns)."""

        _, _, orbit_points, orbit_weights = self._arrays(cp)
        result = cp.zeros((self.rows, int(full.shape[1])), dtype=cp.float64, order="F")
        for slot in range(int(orbit_points.shape[1])):
            result += full[orbit_points[:, slot], :] * orbit_weights[:, slot, None]
        return result

    def device_bytes(self) -> int:
        return int(
            self.point_rows.nbytes
            + self.point_weights.nbytes
            + self.orbit_points.nbytes
            + self.orbit_weights.nbytes
        )

    def on_device(self, device: int) -> bool:
        """Whether the device copies of :meth:`_arrays` are on ``device`` already."""

        with self._lock:
            return int(device) in self._device


@dataclass
class OrbitalSector:
    """The orbitals of one channel that one sector (or the full grid) holds.

    ``vectors`` has the sector's rows (the full grid without symmetry) and at
    least the columns ``local``; ``states[k]`` is the channel state of local
    column ``local[k]``.  It lies on ``device`` or, spilled, on the host.
    ``expansion`` is ``None`` on the full grid.
    """

    representation: int | None
    device: int
    vectors: Any
    local: np.ndarray
    states: np.ndarray
    expansion: SectorExpansion | None

    @property
    def rows(self) -> int:
        return int(self.vectors.shape[0])

    def columns(self, cp, positions: np.ndarray):
        """The columns ``local[positions]`` on the current device and stream, F order.

        The basis is not written while the exchange is formed.  On the same
        device the columns are taken on the current stream.  From a basis on
        another device, an F-contiguous range goes as one peer copy on the
        current stream; any other selection -- and the eigensolvers hand
        C-ordered sector bases and strided full-grid blocks -- is first
        gathered into a temporary on the source device's gather stream.  The
        temporary's block returns to that stream's pool arena when it is
        dropped, so the gather stream waits for an event recorded after the
        copy on the current stream: no later gather can reuse the block while
        the copy still reads it.
        """

        selected = self.local[np.asarray(positions, dtype=np.int64)]
        vectors = self.vectors
        if vectors is None:
            raise RuntimeError("these orbitals were dropped after their exchange operator was built")
        current = int(cp.cuda.Device().id)
        if not isinstance(vectors, cp.ndarray):
            return cp.asarray(np.asfortranarray(np.asarray(vectors)[:, selected]), dtype=cp.float64)
        source_device = int(vectors.device.id)
        contiguous = self._contiguous(selected)
        view = vectors[:, int(selected[0]) : int(selected[-1]) + 1] if contiguous else None
        if source_device == current:
            if view is not None:
                return cp.asfortranarray(view)
            return cp.asfortranarray(vectors[:, cp.asarray(selected)])
        gather = None
        if view is None or not view.flags.f_contiguous:
            with cp.cuda.Device(source_device):
                with _GATHER_LOCK:
                    gather = _gather_stream(cp, source_device)
                    with gather:
                        view = cp.asfortranarray(
                            view if view is not None else vectors[:, cp.asarray(selected)]
                        )
                        gather.synchronize()
        copy = cp.empty(view.shape, dtype=cp.float64, order="F")
        copy.data.copy_from_device_async(view.data, view.nbytes)
        if gather is not None:
            # While ``view`` is alive: whatever the gather stream runs next
            # (and reuses the block of ``view`` for) comes after the copy.
            gather.wait_event(cp.cuda.get_current_stream().record())
        return copy

    @staticmethod
    def _contiguous(selected: np.ndarray) -> bool:
        return bool(selected.size) and bool(np.all(np.diff(selected) == 1))

    def products(self, cp, positions: np.ndarray, right, *, diagonal: bool = False, single_dot: bool = False):
        """``C^T R`` (or its diagonal, column by column) on the current device.

        ``C`` are the columns ``local[positions]`` and ``R`` a device block
        with the sector's rows.  A basis that was spilled to the host is
        uploaded in row chunks of at most 256 MiB, so that no complete copy
        of it is made on the device.  ``single_dot``: the diagonal of one
        column as a cuBLAS dot product; a ``(rows, 1)`` block is C- and
        F-contiguous at once, and CuPy sends its column sum to a CUB
        segmented reduction, whose kernel a first run compiles (1.5-1.7 s on
        A100).  The weighted sectors of a point group, which often hold one
        occupied state per sector, ask for it (the last bit of the sum may
        differ; other orbitals keep the sum of before).
        """

        vectors = self.vectors
        if vectors is None:
            raise RuntimeError("these orbitals were dropped after their exchange operator was built")
        if isinstance(vectors, cp.ndarray):
            block = self.columns(cp, positions)
            if diagonal and single_dot and int(block.shape[1]) == 1:
                return cp.reshape(block[:, 0] @ right[:, 0], (1,))
            return cp.sum(block * right, axis=0) if diagonal else block.T @ right
        selected = self.local[np.asarray(positions, dtype=np.int64)]
        host = np.asarray(vectors)
        rows = int(host.shape[0])
        step = max(1, _PRODUCT_CHUNK_BYTES // (8 * max(1, selected.size)))
        total = None
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            block = cp.asarray(np.asfortranarray(host[start:stop][:, selected]), dtype=cp.float64)
            part = (
                cp.sum(block * right[start:stop], axis=0)
                if diagonal
                else block.T @ right[start:stop]
            )
            total = part if total is None else total + part
        return total

    def full_columns(self, cp, positions: np.ndarray):
        """``U_G`` of :meth:`columns` on the current device (full grid)."""

        block = self.columns(cp, positions)
        if self.expansion is None:
            return block
        return self.expansion.unfold(cp, block)


class ImageExpansion:
    """The expansion of the coset image ``F_c(r) = phi(c r)`` of the orbitals of a sector (weighted sectors).

    ``source`` is the :class:`SectorExpansion` of the sector (the orbits of the subgroup ``H``) and ``row_map[p]``
    the grid row of ``c r_p`` (:meth:`..Symmetry.exchange_partners.ExchangePartners.row_map`): ``(U_c C)[p] =
    (U_G C)[row_map[p]]``.  The image of a sector function lies in a sector of ``c^-1 H c``, not of ``H``: it is read
    (the pair densities of the parity classes, :func:`parity_context`, or the full grid, :meth:`unfold`) and never
    folded.  The full-grid arrays are formed where they are read and not kept on the host.
    """

    def __init__(self, source: SectorExpansion, row_map: np.ndarray) -> None:
        self.source = source
        self.row_map = np.asarray(row_map, dtype=np.int64)
        self.full_size = int(source.full_size)
        self.rows = int(source.rows)
        self.row_scales = source.row_scales
        self._device: dict[int, tuple] = {}
        self._lock = Lock()
        self._parity: dict = {}

    @property
    def point_rows(self) -> np.ndarray:
        return self.source.point_rows[self.row_map]

    @property
    def point_weights(self) -> np.ndarray:
        return self.source.point_weights[self.row_map]

    def _arrays(self, cp):
        device = int(cp.cuda.Device().id)
        with self._lock:
            found = self._device.get(device)
            if found is None:
                found = (cp.asarray(self.point_rows), cp.asarray(self.point_weights))
                self._device[device] = found
        return found

    def unfold(self, cp, block):
        """``U_c C`` of a block of the sector's columns on the current device (full grid x columns, F order)."""

        point_rows, point_weights = self._arrays(cp)
        full = cp.asfortranarray(block[point_rows, :])
        full *= point_weights[:, None]
        return full

    def fold(self, cp, full):  # pragma: no cover - never called: an image takes no W
        raise RuntimeError("the coset image of a sector's orbitals is not folded")

    def device_bytes(self) -> int:
        return int(16 * self.full_size)

    def on_device(self, device: int) -> bool:
        with self._lock:
            return int(device) in self._device


@dataclass
class ChannelOrbitals:
    """The orbitals of one spin channel (``spin_weight`` 1) or of both (2).

    The weighted sectors of a point group (``PARSEC_ORBITAL_GROUP_HYBRID``, :class:`WeightedExchange`) add, per state,
    ``partner_counts`` (the weight of its sector: the partners it stands for, each of occupation ``occupations /
    partner_counts``) and ``pair_shares`` (the share of its occupation each of its pair terms carries: 1 for a state
    that stands for itself, ``1/[G:H]`` for one that stands for its coset images), ``images`` (the coset images of
    the occupied states of the sectors of the images form, an :class:`OrbitalSector` with an :class:`ImageExpansion`
    each, its columns those of the sector) and the ``weighting`` that made them; ``occupations`` are the occupations
    of the SCF loop, times the weights.  ``None``, empty and ``None`` for the sectors of an abelian group and the full
    grid, whose arrays are read as before.
    """

    sectors: tuple[OrbitalSector, ...]
    occupations: np.ndarray
    spin_weight: float
    full_size: int
    volume_element: float
    partner_counts: np.ndarray | None = None
    pair_shares: np.ndarray | None = None
    images: tuple = ()
    weighting: Any = None

    @property
    def state_count(self) -> int:
        return int(self.occupations.size)

    def partner_occupations(self) -> np.ndarray:
        """The occupation of every partner of each state (``occupations`` without weighted sectors)."""

        if self.partner_counts is None:
            return self.occupations
        return self.occupations / self.partner_counts

    def pair_weights(self) -> np.ndarray:
        """The occupation each pair term of a state carries (``occupations`` without weighted sectors)."""

        if self.pair_shares is None:
            return self.occupations
        return self.occupations * self.pair_shares

    def occupied_states(self) -> np.ndarray:
        return np.flatnonzero(self.partner_occupations() > exchange_occupation_threshold())

    def source(self, index: int) -> OrbitalSector:
        """``sectors[index]``, or past them the image ``images[index - len(sectors)]`` (the blocks of a plan)."""

        index = int(index)
        count = len(self.sectors)
        return self.sectors[index] if index < count else self.images[index - count]

    def all_sources(self) -> tuple:
        """The sectors and then the images (the indices of :meth:`source`)."""

        return tuple(self.sectors) + tuple(self.images)


class WeightedExchange:
    """The exact exchange of the weighted sectors of one point group (``PARSEC_ORBITAL_GROUP_HYBRID``).

    ``partners`` (:func:`..Symmetry.exchange_partners.exchange_partners`) gives the weight and the form of every
    solved sector and the coset representatives; the image expansions of a sector are made once
    (:meth:`image_expansion`).  :meth:`channel` makes the :class:`ChannelOrbitals` of any columns of the sectors (an
    eigensolver's orbitals, the natural orbitals of the outer DIIS).
    """

    def __init__(self, reduction) -> None:
        from ..Symmetry.exchange_partners import exchange_partners

        self.reduction = reduction
        self.partners = exchange_partners(reduction)
        # PARSEC_WEIGHTED_EXCHANGE_IMAGES: every sector through the coset images of its states (exact for any sector
        # states) under on, and under auto for the weighted sectors of a periodic cell; the self form of the sectors
        # whose representations are complete under off, and under auto for a cluster, as before
        setting = weighted_exchange_images_setting()
        periodic = hasattr(getattr(reduction, "grid", None), "cell")
        self.every_image = setting == "on" or (setting == "auto" and periodic)
        self._images: dict = {}
        self._lock = Lock()

    def sector_weight(self, representation: int) -> float:
        return float(self.partners.weights[int(representation)])

    def stands_for_images(self, representation: int) -> bool:
        return self.every_image or bool(self.partners.images[int(representation)])

    def image_expansion(self, representation: int, expansion: SectorExpansion, coset: int) -> ImageExpansion:
        key = (int(representation), int(coset))
        with self._lock:
            found = self._images.get(key)
            if found is not None and found.source is expansion:
                return found
        made = ImageExpansion(expansion, self.partners.row_map(coset))
        with self._lock:
            self._images[key] = made
        return made

    def channel(self, sectors, occupations, spin_weight: float, full_size: int, volume_element: float) -> ChannelOrbitals:
        """The weighted :class:`ChannelOrbitals` of ``sectors`` (every state in one of them) and ``occupations``."""

        occupations = np.asarray(occupations, dtype=np.float64)
        counts = np.zeros(occupations.size, dtype=np.float64)
        shares = np.zeros(occupations.size, dtype=np.float64)
        cosets = int(self.partners.cosets)
        for sector in sectors:
            if sector.representation is None or sector.expansion is None:
                raise ValueError("the weighted exchange needs the orbitals of the sectors")
            counts[sector.states] = self.sector_weight(sector.representation)
            shares[sector.states] = 1.0 / cosets if self.stands_for_images(sector.representation) else 1.0
        if np.any(counts <= 0.0):
            raise ValueError("every state of a weighted channel must belong to one of its sectors")
        partner = occupations / counts
        images = []
        threshold = exchange_occupation_threshold()
        for sector in sectors:
            if not self.stands_for_images(sector.representation):
                continue
            if not np.any(partner[sector.states] > threshold):
                continue
            for coset in range(1, cosets):
                images.append(
                    OrbitalSector(
                        representation=sector.representation,
                        device=sector.device,
                        vectors=sector.vectors,
                        local=sector.local,
                        states=sector.states,
                        expansion=self.image_expansion(sector.representation, sector.expansion, coset),
                    )
                )
        return ChannelOrbitals(
            tuple(sectors),
            occupations,
            float(spin_weight),
            int(full_size),
            float(volume_element),
            partner_counts=counts,
            pair_shares=shares,
            images=tuple(images),
            weighting=self,
        )


#: ``auto``: the self-consistent hybrid of a cluster solves the weighted sectors of a subgroup of its point group where
#: the plan of the group takes them (its exchange through the coset images of the weighted states,
#: :class:`WeightedExchange`); ``off``: a hybrid keeps the abelian group, as before.
WEIGHTED_HYBRID_SWITCH = "PARSEC_ORBITAL_GROUP_HYBRID"

#: The form of the solved sectors in the exchange of weighted sectors (:class:`WeightedExchange`).
WEIGHTED_EXCHANGE_IMAGES_SWITCH = "PARSEC_WEIGHTED_EXCHANGE_IMAGES"


def weighted_exchange_images_setting() -> str:
    """``PARSEC_WEIGHTED_EXCHANGE_IMAGES``: ``auto`` (default, since 2026-11-28), ``on`` or ``off``.

    ``on``: every solved sector of weighted sectors enters the exchange through the coset images of its states,
    ``(o_s/[G:H]) sum_c F_cs F_cs^T``, the average over ``G`` of ``o_s phi_s phi_s^T`` for any state of the sector, so
    the operator and ``E_x`` of an SCF step are those of the weighted, ``G``-averaged density matrix of its states.
    ``off``: a sector whose representations have all their partners among the solved states takes ``o_s phi_s
    phi_s^T`` (the "self" form, :mod:`..Symmetry.exchange_partners`), as before: the same density matrix only where
    the states are pure partners of their levels, the converged eigenstates; for the states of an SCF step that mix
    representations of one sector it is not invariant under ``G``, which puts an error of first order in that mixing
    into the estimated exchange error of the Fock loop (measured: it turns negative, about -1e-9 to -1e-8 Ry, and the
    one-sided stop test ends the loop early, its energy some 1e-9 to 1e-8 Ry from the exact one).  ``auto``: ``on``
    for the weighted sectors of a periodic cell (``PARSEC_ORBITAL_GROUP_HYBRID_CELL``, whose builds combine the images
    of a state onto the columns they span, :func:`compressed_images`), ``off`` for a cluster, whose images take more
    pair solves than its abelian sectors (bit for bit as before).  A wrong value is refused when the device exchange
    is set up (:func:`parsec_python.acceleration.SCF.hybrid.device_exchange_for`)."""

    value = os.environ.get(WEIGHTED_EXCHANGE_IMAGES_SWITCH, "auto").strip().lower() or "auto"
    if value not in {"auto", "on", "off"}:
        raise ValueError(f"{WEIGHTED_EXCHANGE_IMAGES_SWITCH} must be auto, on or off, not {value!r}")
    return value


def weighted_hybrid_enabled() -> bool:
    """Whether ``PARSEC_ORBITAL_GROUP_HYBRID`` lets a hybrid's exchange read weighted sectors (:mod:`..Symmetry.weighted_inputs`)."""

    from ..Symmetry.weighted_inputs import weighted_input_setting

    return weighted_input_setting("hybrid") == "auto"


def channel_orbitals(
    wavefunctions,
    occupations,
    spin_weight: float,
    volume_element: float,
    expansions=None,
    sector_devices=None,
    weightings=None,
):
    """:class:`ChannelOrbitals` of an eigensolver's orbitals.

    ``wavefunctions`` is a device (or host) full-grid block or the
    :class:`~parsec_python.acceleration.Eigensolvers.symmetry.CuPySymmetryOrbitals`
    of the sectors; ``expansions`` caches the :class:`SectorExpansion` of
    each representation (a dict filled here), ``sector_devices`` names the
    device of a spilled sector.  Orbitals of the weighted sectors of a point
    group (``PARSEC_ORBITAL_GROUP_HYBRID=auto``) take ``occupations`` of the
    solved states, times their weights (those of the SCF loop, or
    ``SinglePointResult.sector_states``), and give a weighted channel
    (:class:`WeightedExchange`, cached per reduction in ``weightings``).
    """

    from ..backends.cupy import require_cupy
    from ..Eigensolvers.symmetry import CuPySymmetryOrbitals

    cp, _ = require_cupy()
    occupations = np.asarray(occupations, dtype=np.float64)
    expansions = {} if expansions is None else expansions
    weighting = None
    if isinstance(wavefunctions, CuPySymmetryOrbitals):
        if wavefunctions.remote_sectors:
            raise NotImplementedError(
                "the exchange operator of a hybrid functional needs the orbitals of every "
                "symmetry sector in this process (no MPI ranks)"
            )
        if wavefunctions.point_group is not None:
            # The sectors of a subgroup with weights (Symmetry.PointGroupReduction) hold one partner of some degenerate
            # levels; the pair densities take the other partners as the coset images of those states
            # (WeightedExchange, PARSEC_ORBITAL_GROUP_HYBRID=auto).  Under off a hybrid run keeps the abelian group
            # (driver._orbital_group_refusal), so only orbitals of another run arrive here.
            if not weighted_hybrid_enabled():
                raise NotImplementedError(
                    "the exchange operator of a hybrid functional needs every partner of every occupied "
                    "level, which the weighted sectors of a point group hold only through the coset images "
                    f"of {WEIGHTED_HYBRID_SWITCH}=auto (a hybrid run keeps the abelian group of its structure under off)"
                )
            if occupations.size != int(np.asarray(wavefunctions.representations).size):
                raise ValueError(
                    "the exchange of weighted sectors takes one occupation per solved state (times its weight)"
                )
            reduction = wavefunctions.point_group
            weightings = {} if weightings is None else weightings
            key = id(reduction)
            found = weightings.get(key)
            if found is None or found.reduction is not reduction:
                found = WeightedExchange(reduction)
                weightings[key] = found
            weighting = found
        for record in wavefunctions.sector_handovers or ():
            if record is not None and not getattr(record, "rotated", True):
                raise NotImplementedError(
                    "the exchange operator of a hybrid functional needs Ritz vectors; the "
                    "triangular Ritz hand-over (PARSEC_CUPY_RITZ_HANDOVER) is not supported with it"
                )
        if wavefunctions.scaled_wedge_vectors is not None or wavefunctions.sector_vectors is None:
            raise RuntimeError(
                "the symmetry orbitals of this iteration were released before the exchange "
                "operator read them"
            )
        if any(item is not None for item in (getattr(wavefunctions, "sector_expansions", None) or ())):
            raise NotImplementedError(
                "the exchange operator of a hybrid functional reads the sector orbitals on the rows of their sectors; units of irreducible "
                "representations on partner rows (PARSEC_ORBITAL_IRREP_ROWS=partner) are not supported with it "
                "(PARSEC_ORBITAL_IRREP_ROWS=sector)"
            )
        sectors = []
        for representation, vectors in enumerate(wavefunctions.sector_vectors):
            selected = np.flatnonzero(wavefunctions.representations == representation)
            if not selected.size:
                continue
            if vectors is None or hasattr(vectors, "group"):
                raise NotImplementedError(
                    "the exchange operator of a hybrid functional needs every sector basis on "
                    "one device (a basis shared by several devices is not supported)"
                )
            expansion = expansions.get(representation)
            if expansion is None:
                expansion = SectorExpansion(
                    wavefunctions.full_to_wedge,
                    cp.asnumpy(wavefunctions.phases[representation])
                    if isinstance(wavefunctions.phases, cp.ndarray)
                    else np.asarray(wavefunctions.phases[representation]),
                    wavefunctions.sector_orbits[representation],
                    wavefunctions.sector_scales[representation],
                    int(wavefunctions.wedge_size),
                )
                expansions[representation] = expansion
            if isinstance(vectors, cp.ndarray):
                device = int(vectors.device.id)
            elif sector_devices is not None:
                device = int(sector_devices[representation])
            else:
                device = int(cp.cuda.Device().id)
            sectors.append(
                OrbitalSector(
                    representation=representation,
                    device=device,
                    vectors=vectors,
                    local=np.asarray(wavefunctions.representation_columns[selected], dtype=np.int64),
                    states=selected.astype(np.int64),
                    expansion=expansion,
                )
            )
        if weighting is not None:
            return weighting.channel(
                tuple(sectors), occupations, float(spin_weight), int(wavefunctions.full_size), float(volume_element)
            )
        return ChannelOrbitals(
            tuple(sectors),
            occupations,
            float(spin_weight),
            int(wavefunctions.full_size),
            float(volume_element),
        )
    if getattr(wavefunctions, "ndim", 2) != 2:
        raise ValueError("orbitals must be a (grid, states) block")
    count = int(wavefunctions.shape[1])
    if count != occupations.size:
        raise ValueError("one occupation per orbital column is required")
    device = (
        int(wavefunctions.device.id)
        if isinstance(wavefunctions, cp.ndarray)
        else int(cp.cuda.Device().id)
    )
    sector = OrbitalSector(
        representation=None,
        device=device,
        vectors=wavefunctions,
        local=np.arange(count, dtype=np.int64),
        states=np.arange(count, dtype=np.int64),
        expansion=None,
    )
    return ChannelOrbitals(
        (sector,), occupations, float(spin_weight), int(wavefunctions.shape[0]), float(volume_element)
    )


# ---------------------------------------------------------------------------
# Pair solvers on every device.
# ---------------------------------------------------------------------------


class DevicePairSolvers:
    """The Kronecker pair solver of a hybrid's exchange kernel, uploaded per device.

    ``terms`` are ``(kernel, weight, omega)``.  One term solves its kernel
    with weight one (the fraction ``a_x`` scales the operator).  Two terms
    (CAM-B3LYP: ``0.19/r + 0.46 erf(w r)/r``) give the operator of fraction
    one with ``sum_t a_t v_t``, as
    :func:`parsec_python.SCF.hybrid.default_pair_solver` builds it: by
    default one solve of the weighted kernel ``a/r + b K(r)``
    (:class:`parsec_python.Hartree.kronecker.KroneckerPoisson` with
    ``weights``), with ``single_solve=False`` one solve per kernel, summed
    (the form of :class:`parsec_python.SCF.hybrid.WeightedPairPoisson`).
    The host plans are built once; ``batch_size`` densities make one solve.
    """

    def __init__(
        self,
        grid,
        terms,
        multipole_order: int,
        batch_size: int,
        *,
        single_solve: bool = True,
        background: bool = False,
        parity: bool = False,
    ) -> None:
        # Both switches of the parity path are read here, so that a wrong
        # value is refused when the solver is made, not at a later build.
        self.parity = bool(parity) and exchange_parity_setting() != "off"
        exchange_parity_box_setting()
        # Builds by path since the last take_paths (record_path).
        self._paths: Counter = Counter()
        self.batch_size = max(1, int(batch_size))
        self.terms = tuple((str(kernel), float(weight), omega) for kernel, weight, omega in terms)
        self.multipole_order = int(multipole_order)
        self.setup_seconds = 0.0
        self._devices: dict[int, tuple] = {}
        self._streams: dict = {}
        self._lock = Lock()
        self._built = None
        # With ``background`` the host plans are built on a thread of their
        # own (NumPy only, nothing on a device), beside the semilocal start
        # of the Fock loop; the first use waits for them.
        self._future = None
        if background:
            from concurrent.futures import ThreadPoolExecutor as _Pool

            pool = _Pool(max_workers=1, thread_name_prefix="parsec-exx-plan")
            self._future = pool.submit(self._build, grid, single_solve)
            pool.shutdown(wait=False)
        else:
            self._built = self._build(grid, single_solve)

    def _build(self, grid, single_solve: bool):
        from parsec_python.Hartree.kronecker import KroneckerPoisson

        started = perf_counter()
        kernels = [kernel for kernel, _weight, _omega in self.terms]
        screened_kernels = {kernel for kernel in kernels if kernel != "coulomb"}
        if single_solve and len(self.terms) == 2 and "coulomb" in kernels and len(screened_kernels) == 1:
            coulomb = next(term for term in self.terms if term[0] == "coulomb")
            screened = next(term for term in self.terms if term[0] != "coulomb")
            host = KroneckerPoisson(
                grid,
                kernel=screened[0],
                omega=float(screened[2]),
                multipole_order=self.multipole_order,
                weights=(coulomb[1], screened[1]),
            )
            parts = ((1.0, host),)
            labels = [
                f"{coulomb[1]:g}/r + {screened[1]:g} {screened[0]}(w r)/r in one solve, "
                f"w = {float(screened[2]):g} bohr^-1"
            ]
        else:
            weighted = len(self.terms) > 1
            parts = tuple(
                (
                    weight if weighted else 1.0,
                    KroneckerPoisson(
                        grid,
                        kernel=kernel,
                        omega=None if kernel == "coulomb" else float(omega),
                        multipole_order=self.multipole_order,
                    ),
                )
                for kernel, weight, omega in self.terms
            )
            labels = [f"{weight:g} x {kernel}" for kernel, weight, _omega in self.terms] if weighted else []
        if self.parity and all(host.parity_symmetric for _weight, host in parts):
            # A run whose sector orbitals will take the parity path: the plans
            # of the eight classes (host arrays, a fraction of the full plan)
            # on this thread rather than in the first build.
            for _weight, host in parts:
                for parity in range(8):
                    host.parity_plan(parity)
        self.setup_seconds = perf_counter() - started
        base = str(getattr(parts[0][1], "description", "Kronecker-product FD solver")).replace(
            "Kronecker-product", "FP64 CUDA Kronecker-product", 1
        )
        description = base + (f"; {', '.join(labels)}" if labels else "") + (
            f"; devices take tiles of {self.batch_size}-column orbital blocks"
        )
        return parts, description

    def _ready(self):
        if self._built is None:
            self._built = self._future.result()
        return self._built

    @property
    def parts(self):
        return self._ready()[0]

    @property
    def hosts(self):
        return tuple(host for _weight, host in self.parts)

    @property
    def size(self) -> int:
        return int(self.hosts[0].size)

    @property
    def description(self) -> str:
        """:meth:`describe` of the builds since the last :meth:`take_paths`."""

        return self.describe()

    def describe(self, paths=None) -> str:
        """The solver, and the path the builds of ``paths`` took (counts by path, :meth:`record_path`; default: the
        builds since the last :meth:`take_paths`): parity classes, the full grid or both."""

        paths = self._paths if paths is None else paths
        text = self._ready()[1]
        if int(paths.get("parity", 0)) > 0:
            octant = "x".join(str(value) for value in self.hosts[0].parity_layout.half_shape)
            text += (
                "; the pair densities of symmetry-sector orbitals in reflection-parity classes on the "
                f"{octant} octant"
            )
            if int(paths.get("full", 0)) > 0:
                text += ", the others on the full grid"
        return text

    def record_path(self, path: str) -> None:
        """Count a build that took ``path`` (``"parity"`` or ``"full"``) for :meth:`describe`."""

        with self._lock:
            self._paths[str(path)] += 1

    def take_paths(self) -> Counter:
        """The counts of :meth:`record_path` since the last call, forgotten here (the Fock loop names the builds
        of each step and of its run, :func:`parsec_python.SCF.hybrid.run_hybrid_scf`)."""

        with self._lock:
            paths, self._paths = self._paths, Counter()
        return paths

    def solvers(self, device: int):
        from ..Hartree.kronecker_device import WORK_ARRAYS_PER_DENSITY, DeviceKroneckerPoisson

        with self._lock:
            found = self._devices.get(int(device))
        if found is not None:
            return found
        per_density = 8 * (WORK_ARRAYS_PER_DENSITY * self.hosts[0].box_size + 3 * self.size)
        # Lazy: the full-box plans are uploaded by the first full-grid solve;
        # a run of parity classes never holds them (parity_plan).
        made = tuple(
            DeviceKroneckerPoisson(
                host, device_id=int(device), memory_budget=per_density * self.batch_size, lazy=True
            )
            for host in self.hosts
        )
        with self._lock:
            self._devices[int(device)] = made
        return made

    def stream(self, device: int, purpose: str = "work"):
        """A persistent non-blocking stream of ``device`` for the exchange (``work`` or ``delivery``).

        Kept for the run: CuPy's pool keeps the blocks freed on a stream for
        that stream, so the streams are reused and their blocks returned
        after every build (:meth:`release_blocks`).
        """

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        key = (int(device), purpose)
        with self._lock:
            stream = self._streams.get(key)
            if stream is None:
                with cp.cuda.Device(int(device)):
                    stream = cp.cuda.Stream(non_blocking=True)
                self._streams[key] = stream
        return stream

    def release_blocks(self) -> None:
        """Return the pool blocks the exchange streams freed, for the eigensolvers."""

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        with self._lock:
            streams = list(self._streams.items())
        for (device, _purpose), stream in streams:
            with cp.cuda.Device(device):
                stream.synchronize()
                cp.get_default_memory_pool().free_all_blocks(stream=stream)

    def plan_bytes(self) -> int:
        return int(sum(host.plan.nbytes() for host in self.hosts))

    def solve(self, cp, device: int, densities):
        """Potentials ``(full grid, nb)`` (Ry, F order) of densities on ``device``."""

        from parsec_python.Hartree.kronecker import solve_block

        total = None
        for (weight, _host), solver in zip(self.parts, self.solvers(device)):
            values = solve_block(solver.plan, densities, cp).T
            if weight != 1.0:
                values = weight * values
            total = values if total is None else total + values
        return total

    def parity_layout(self):
        """The octant layout shared by every part, or ``None`` (no symmetric box, or parts that differ)."""

        layouts = []
        for host in self.hosts:
            if not host.parity_symmetric:
                return None
            layouts.append(host.parity_layout)
        first = layouts[0]
        for other in layouts[1:]:
            if other.images.shape != first.images.shape or not np.array_equal(other.images, first.images):
                return None
        return first

    def solve_parity_box(self, cp, device: int, parity: int, box):
        """Potentials ``(nb, R)`` (Ry) of class densities times ``8 pi`` on the octant box ``(nb, hx, hy, hz)``.

        One part only (the box is the right-hand side of its solve, in place):
        :func:`parsec_python.Hartree.kronecker.solve_box` with ``prescaled``.
        """

        from parsec_python.Hartree.kronecker import solve_box

        ((weight, _host),) = self.parts
        (solver,) = self.solvers(device)
        values = solve_box(solver.parity_plan(parity), box, cp, prescaled=True)
        if weight != 1.0:
            values *= weight
        return values

    def solve_parity(self, cp, device: int, parity: int, densities):
        """Potentials ``(nb, R)`` (Ry, C order) of class densities ``(R, nb)`` on ``device``."""

        from parsec_python.Hartree.kronecker import solve_block

        total = None
        for (weight, _host), solver in zip(self.parts, self.solvers(device)):
            values = solve_block(solver.parity_plan(parity), densities, cp)
            if weight != 1.0:
                values *= weight
            total = values if total is None else total + values
        return total


# ---------------------------------------------------------------------------
# Device memory of the exchange.
# ---------------------------------------------------------------------------

#: Bytes per box point of a device Kronecker plan (eigenvector products,
#: spectral factors, face corrections; the split screening's exterior tails):
#: kron's measured 0.9 GB (Coulomb) and 3.0 GB (erfc) at n = 170, rounded up.
_PLAN_BYTES_PER_BOX_POINT = {"coulomb": 200, "screened": 650}
#: Work arrays per density of one solve (kronecker_device.WORK_ARRAYS_PER_DENSITY)
#: and full-grid arrays per tile column (two unfolded blocks, two accumulators,
#: densities, potentials and the solve's own three).
_WORK_PER_DENSITY = 8
_TILE_ARRAYS = 9


def estimated_box_points(grid, kernels, multipole_order: int) -> int:
    """Points of the Kronecker box of ``grid`` (bounding box and automatic padding, no plan built)."""

    try:
        lower, upper = _estimated_box(grid, kernels, multipole_order)
        return int(np.prod(upper - lower + 1))
    except Exception:  # an estimate only: the bounding box of the grid
        integers = np.asarray(grid.integer_coordinates, dtype=np.int64)
        return int(np.prod(integers.max(axis=0) - integers.min(axis=0) + 1))


#: Bytes per point of the full box of the device plans of the eight parity
#: classes (measured on the k03 grid: 35 Coulomb, 88 erfc), rounded up.
_PARITY_PLAN_BYTES_PER_BOX_POINT = {"coulomb": 50, "screened": 120}


def planned_parity(grid, kernels, multipole_order: int, reduction) -> dict | None:
    """What the parity path of a sector run will hold (an estimate for the memory rules), or ``None``.

    ``reduction`` is the symmetry reduction of the sectors; the path is
    planned where its diagonal reflections are two or more, the Kronecker
    box (bounding box and automatic padding) is symmetric about the origin
    and ``PARSEC_CUPY_EXCHANGE_PARITY`` is not ``off``.  Returns the cosets
    ``m``, the octant points ``R`` with an active image, the octant box and
    the full box.
    """

    from parsec_python.Hartree import kronecker

    if exchange_parity_setting() == "off" or reduction is None:
        return None
    operations = getattr(reduction, "operations", None)
    if operations is None:
        diagonal = int(reduction.group_order)
    else:
        diagonal = sum(
            1 for operation in np.asarray(operations) if np.array_equal(np.abs(operation), np.eye(3))
        )
    if diagonal < 2:
        return None
    try:
        lower, upper = _estimated_box(grid, kernels, multipole_order)
        shift = np.asarray(grid.settings.shift, dtype=np.float64)
        if not np.all(lower + upper + 2.0 * shift == 0.0):
            return None
        shape = tuple(int(v) for v in upper - lower + 1)
        layout = kronecker._parity_layout(grid.integer_coordinates, lower, shape)
    except Exception:  # an estimate only
        return None
    return {
        "cosets": 8 // diagonal,
        "octant_points": int(layout.size),
        "octant_box": int(layout.half_size),
        "box_points": int(np.prod(shape)),
    }


def _estimated_box(grid, kernels, multipole_order: int):
    """``(lower, upper)`` integer corners of the Kronecker box of ``grid`` (no plan built)."""

    from parsec_python.Hartree import kronecker

    integers = np.asarray(grid.integer_coordinates, dtype=np.int64)
    lower, upper = integers.min(axis=0), integers.max(axis=0)
    spacing = float(grid.spacing)
    source_squared = float(np.max(np.einsum("ij,ij->i", grid.coordinates, grid.coordinates)))
    smearing = 0.0
    if any(kernel != "coulomb" for kernel in kernels):
        argument = kronecker._smearing_exponent_argument(int(multipole_order))
        smearing = spacing * math.sqrt(argument / kronecker.DEFAULT_SMEARING_LIMIT)
    below, above = kronecker._automatic_padding(
        lower, upper, np.asarray(grid.settings.shift, dtype=np.float64), spacing, source_squared, smearing
    )
    return lower - below, upper + above


def planned_exchange_bytes(
    *,
    full_size: int,
    box_points: int,
    kernels,
    sector_rows: dict,
    sector_devices: dict,
    devices,
    states: int,
    channels: int,
    batch_size: int,
    parity: dict | None = None,
    pair_tiles: bool = True,
) -> dict[int, int]:
    """Device bytes the exchange of a hybrid keeps or takes beside the orbitals, by device.

    - ``xi`` of every channel (``W`` shares its buffer) on the device of each
      sector: rows times the sector's share of ``states`` (proportional to
      its rows, plus 8), 8 bytes each;
    - on every solving device: the sector expansions (32 bytes per full-grid
      point and sector), the Kronecker plan (:data:`_PLAN_BYTES_PER_BOX_POINT`
      times the box) and the work of one tile (``(9 N + 8 B) b`` doubles).

    ``sector_rows``/``sector_devices`` map each sector (``None``: the full
    grid) to its rows and device.  The grouped filter's work is not counted:
    it takes what the device has free (:func:`.chebyshev._exchange_block_filter`).

    ``parity`` (:func:`planned_parity`) plans the path of the parity classes
    instead: the class plans, the coset maps (32 bytes per grid point in all)
    and the tile of :func:`parity_tile_bytes`.

    ``pair_tiles=False`` plans the exchange of interpolated pair densities
    (``PARSEC_FOCK_ISDF``, which forms no pair tiles): ``xi``, the expansions
    and plans stay, a tile keeps the densities and the solve of a batch but
    not the two blocks and their ``W`` (the build of the interpolation is
    :func:`.exchange_isdf.isdf_planned_bytes`).

    The pooled block of the sector orbitals of a periodic cell
    (``PARSEC_CUPY_EXCHANGE_POOL``, :func:`pooled_exchange_bytes`) is not
    planned: a build takes it only where it fits what the devices have free
    then (:func:`pooled_exchange_fits`), and the tiles of the sectors
    otherwise, whose ``W_G`` and tile work are planned here.  Planned, it
    would send sector states to the host to make room for a block the tiles
    do without.
    """

    total_rows = max(1, sum(int(rows) for rows in sector_rows.values()))
    counts = {int(device): 0 for device in devices}
    for key, rows in sector_rows.items():
        device = int(sector_devices[key])
        share = int(math.ceil(int(states) * int(rows) / total_rows)) + 8
        counts[device] = counts.get(device, 0) + 8 * int(rows) * min(int(states), share) * int(channels)
    screened = any(kernel != "coulomb" for kernel in kernels)
    kind = "screened" if screened else "coulomb"
    if parity is None:
        plan = _PLAN_BYTES_PER_BOX_POINT[kind] * int(box_points)
        work = 8 * int(batch_size) * ((_TILE_ARRAYS * int(full_size) if pair_tiles else 0)
                                      + _WORK_PER_DENSITY * int(box_points))
        expansions = 32 * int(full_size) * sum(1 for key in sector_rows if key is not None)
    else:
        box = int(parity["box_points"])
        octant_box = int(parity["octant_box"])
        cosets = int(parity["cosets"])
        plan = _PARITY_PLAN_BYTES_PER_BOX_POINT[kind] * box
        work = parity_tile_bytes(
            coset_rows=cosets * int(parity["octant_points"]),
            octant_points=int(parity["octant_points"]),
            octant_box=octant_box,
            classes=cosets,
            batch_size=int(batch_size),
            densities_per_solve=parity_densities_per_solve(int(batch_size), box, octant_box, cosets),
        )
        if not pair_tiles:
            work -= 8 * 4 * cosets * int(parity["octant_points"]) * int(batch_size)
        expansions = 32 * int(full_size)
    for device in devices:
        counts[int(device)] = counts.get(int(device), 0) + plan + work + expansions
    return counts


def parity_densities_per_solve(batch_size: int, box_points: int, octant_box: int, classes: int) -> int:
    """``D``, the pair densities of one class solve of the parity path.

    A chunk holds the densities (on the octant box) and the potentials (on
    ``R``) of all ``m`` classes of its pairs at once.  ``D = b B/B_oct``
    (about ``8 b``) for one or two classes keeps that at the size of the
    ``b`` full-box densities of the full-grid path's solve; with four classes
    (Cs, Ci, C2) ``D`` is halved, so that ``m D`` stays the same and the
    parity path never holds more than the full-grid path.
    """

    ratio = max(1, int(box_points) // max(1, int(octant_box)))
    return max(int(batch_size), (2 * int(batch_size) * ratio) // max(2, int(classes)))


def parity_tile_bytes(*, coset_rows: int, octant_points: int, octant_box: int, classes: int,
                      batch_size: int, densities_per_solve: int, box_work: bool = True) -> int:
    """Device bytes of one tile of the parity path on a solving device.

    Two blocks and their ``W`` in coset form (``4 m R b``), the class
    densities of a chunk on the octant box and their potentials on ``R``
    (``m D (B_oct + R)``) and, with ``box_work``, the work of one class
    solve on the octant box (``8 B_oct D``); ``D`` densities per class solve
    (:func:`parity_densities_per_solve`).
    """

    rows = 4 * int(coset_rows) * int(batch_size)
    rows += int(classes) * int(densities_per_solve) * (int(octant_box) + int(octant_points))
    if box_work:
        rows += _WORK_PER_DENSITY * int(octant_box) * int(densities_per_solve)
    return 8 * rows


def require_exchange_memory(orbitals: ChannelOrbitals, solvers, devices, *, parity=None) -> None:
    """Refuse, with the numbers, a build whose ``W`` cannot be held where its sectors are."""

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    needed: dict[int, int] = {}
    for sector in orbitals.sectors:
        needed[sector.device] = needed.get(sector.device, 0) + 8 * sector.rows * int(sector.local.size)
    if parity is None:
        work = 8 * int(solvers.batch_size) * _TILE_ARRAYS * int(orbitals.full_size)
    else:
        work = parity_tile_bytes(
            coset_rows=parity.coset_rows,
            octant_points=int(parity.layout.size),
            octant_box=int(parity.layout.half_size),
            classes=len(parity.group.cosets),
            batch_size=int(solvers.batch_size),
            densities_per_solve=parity.densities_per_solve,
            box_work=False,
        )
    for device in devices:
        needed[int(device)] = needed.get(int(device), 0) + work
    for device, count in sorted(needed.items()):
        with cp.cuda.Device(device):
            free, total = cp.cuda.runtime.memGetInfo()
            available = int(free) + int(cp.get_default_memory_pool().free_bytes())
        if count > available:
            raise MemoryError(
                f"the exact exchange of this hybrid needs {count / 2**30:.1f} GiB on device {device} "
                f"(W = V_x Psi of its sectors and the tile work) and {available / 2**30:.1f} GiB of "
                f"{int(total) / 2**30:.1f} GiB are free there; run it on more GPUs (the symmetry "
                "sectors spread over them), with fewer States_Num, or a smaller Exx_Batch_Size"
            )


# ---------------------------------------------------------------------------
# W = V_x Psi.
# ---------------------------------------------------------------------------


_ROW_KERNEL_SOURCE = r"""
extern "C" __global__ void exchange_row(
    const double* __restrict__ second,      // q_j (n x nb, columns of stride n)
    const double* __restrict__ potentials,  // v_ij (n x nb)
    const double* __restrict__ first,       // q_i (n)
    const double* __restrict__ weights,     // f_j (nb)
    const double first_weight,              // f_i
    double* __restrict__ first_acc,         // W_i (n)
    double* __restrict__ second_acc,        // W_j (n x nb) or null
    const long long n,
    const int nb)
{
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const double qi = first[p] * first_weight;
    double sum = 0.0;
    for (int j = 0; j < nb; ++j) {
        const double v = potentials[p + (long long)j * n];
        sum += weights[j] * second[p + (long long)j * n] * v;
        if (second_acc != nullptr) second_acc[p + (long long)j * n] -= qi * v;
    }
    first_acc[p] -= sum;
}
"""
_ROW_KERNELS: dict[int, Any] = {}


def _accumulate_row(cp, second, potentials, first, weights, first_weight, first_acc, second_acc) -> None:
    """``W_i -= sum_j f_j q_j v_ij`` and ``W_j -= f_i q_i v_ij`` in one pass over the grid.

    The arrays are F-contiguous blocks of the full grid on the current
    device (``first``/``first_acc`` contiguous columns); ``second_acc`` is
    ``None`` for an empty target row (no ``W_j`` update).  Every point sums
    its ``nb`` terms in a fixed order.
    """

    device = int(cp.cuda.Device().id)
    kernel = _ROW_KERNELS.get(device)
    if kernel is None:
        kernel = cp.RawKernel(_ROW_KERNEL_SOURCE, "exchange_row", options=("--fmad=false",))
        _ROW_KERNELS[device] = kernel
    count, width = int(second.shape[0]), int(second.shape[1])
    for array in (second, potentials) + (() if second_acc is None else (second_acc,)):
        if not array.flags.f_contiguous or array.shape != (count, width):
            raise ValueError("the row update needs F-contiguous (grid x batch) blocks")
    if not (first.flags.c_contiguous and first_acc.flags.c_contiguous):
        raise ValueError("the row update needs contiguous columns")
    threads = 256
    kernel(
        ((count + threads - 1) // threads,),
        (threads,),
        (
            second,
            potentials,
            first,
            cp.ascontiguousarray(weights, dtype=cp.float64),
            np.float64(first_weight),
            first_acc,
            second_acc if second_acc is not None else np.uintp(0),
            np.int64(count),
            np.int32(width),
        ),
    )


# ---------------------------------------------------------------------------
# Pair densities in reflection-parity classes (sector orbitals, no full grid).
# ---------------------------------------------------------------------------

#: ``auto`` (default): the pair densities of sector orbitals are solved in
#: reflection-parity classes on the octant of a symmetric box; ``off``: on
#: the full grid, the sectors unfolded (the path of runs without sectors).
PARITY_SETTING = "PARSEC_CUPY_EXCHANGE_PARITY"


def exchange_parity_setting() -> str:
    """``PARSEC_CUPY_EXCHANGE_PARITY``: ``auto`` (default) or ``off``."""

    raw = os.environ.get(PARITY_SETTING, "auto").strip().lower() or "auto"
    if raw not in ("auto", "off"):
        raise ValueError(f"{PARITY_SETTING} must be auto or off, not {raw!r}")
    return raw


def exchange_parity_box_setting() -> bool:
    """``PARSEC_CUPY_EXCHANGE_PARITY_BOX``: ``1`` (default) forms the class densities on the octant box, ``0`` on ``R``."""

    raw = os.environ.get("PARSEC_CUPY_EXCHANGE_PARITY_BOX", "1").strip() or "1"
    if raw not in ("0", "1"):
        raise ValueError("PARSEC_CUPY_EXCHANGE_PARITY_BOX must be 0 or 1")
    return raw == "1"


@dataclass(frozen=True)
class ParityGroup:
    """The diagonal reflections of the sectors and their cosets among the eight sign operations.

    ``operations`` are the indices (:data:`parsec_python.Hartree.kronecker.SIGN_OPERATIONS`;
    composition is the exclusive or of the indices) of the sign operations
    that map every orbit of the sectors onto itself; ``cosets`` holds one
    operation of every coset of that group, the identity first.  A sector
    function ``f`` with character ``chi`` on the group is fixed on the
    octant point ``r`` by its ``m = len(cosets)`` values ``f(h_c r)``, and
    its parity components are ``f_t(r) = (1/m) sum_c chi_t(h_c) f(h_c r)``
    for the ``m`` classes ``t`` that restrict to ``chi``
    (:meth:`classes`); back, ``f(h_c r) = sum_t chi_t(h_c) f_t(r)``.
    """

    operations: tuple[int, ...]
    cosets: tuple[int, ...]

    def classes(self, character: dict) -> tuple[int, ...]:
        """The parity classes whose character restricted to the group is ``character`` (op -> +-1)."""

        from parsec_python.Hartree.kronecker import parity_character

        return tuple(
            t for t in range(8)
            if all(parity_character(t, op) == character[op] for op in self.operations)
        )

    def table(self, classes) -> np.ndarray:
        """``chi_t(h_c)`` for the classes (rows) and the cosets (columns)."""

        from parsec_python.Hartree.kronecker import parity_character

        return np.array(
            [[parity_character(t, h) for h in self.cosets] for t in classes], dtype=np.float64
        )


def _sector_operations(expansion: SectorExpansion, layout) -> tuple[tuple[int, ...], dict] | None:
    """The sign operations that keep every orbit of a sector, and the sector's character on them.

    Decided on the octant points whose eight images are distinct active
    points admitted by the sector (no stabilizer): operation ``s`` belongs to
    the group when ``s r`` and ``r`` lie in the same orbit (sector row) for
    all of them, and ``chi(s)`` is the sign of the ratio of their phases.
    """

    images = layout.images
    generic = np.all(images >= 0, axis=0)
    for d in range(3):
        if layout.on_plane[d]:
            generic &= layout.octant_coordinates[:, d] != 0
    points = images[:, generic]
    if not points.size:
        return None
    weights = expansion.point_weights[points]
    admitted = np.all(weights != 0.0, axis=0)
    points, weights = points[:, admitted], weights[:, admitted]
    if not points.shape[1]:
        return None
    rows = expansion.point_rows[points]
    operations, character = [], {}
    for operation in range(8):
        if not np.all(rows[operation] == rows[0]):
            continue
        signs = np.sign(weights[operation]) * np.sign(weights[0])
        if not np.all(signs == signs[0]):
            return None
        operations.append(operation)
        character[operation] = int(signs[0])
    return tuple(operations), character


def _parity_group(operations: tuple[int, ...]) -> ParityGroup:
    covered: set[int] = set()
    cosets = []
    for operation in range(8):
        if operation in covered:
            continue
        cosets.append(operation)
        covered.update(operation ^ element for element in operations)
    return ParityGroup(tuple(operations), tuple(cosets))


@dataclass
class ParitySector:
    """The coset form of one sector's orbitals and the fold of ``W`` back into its rows.

    The coset form of a block of sector columns has ``m * size`` rows, row
    ``c * size + k`` the value at ``h_c r_k`` (``r_k`` the octant points of
    the solver's :class:`~parsec_python.Hartree.kronecker.ParityLayout``):
    ``rows``/``weights`` gather it from the sector rows (``U_G`` at those
    points: phase over ``sqrt|O|``, zero where the image is not active).
    ``W`` of a sector function is fixed by any point of each orbit,
    ``(U_G^T W)_w = sqrt|O_w| phase(e) W(e)``: ``fold_entries[w]`` is the
    first coset row in orbit ``w`` and ``fold_weights[w]`` that factor.
    """

    character: dict
    rows: np.ndarray
    weights: np.ndarray
    fold_entries: np.ndarray
    fold_weights: np.ndarray
    _device: dict = field(default_factory=dict, repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def arrays(self, cp):
        device = int(cp.cuda.Device().id)
        with self._lock:
            found = self._device.get(device)
            if found is None:
                found = tuple(
                    cp.asarray(array)
                    for array in (self.rows, self.weights, self.fold_entries, self.fold_weights)
                )
                self._device[device] = found
        return found

    def device_bytes(self) -> int:
        return int(self.rows.nbytes + self.weights.nbytes + self.fold_entries.nbytes + self.fold_weights.nbytes)


def _parity_sector(expansion: SectorExpansion, layout, group: ParityGroup, character: dict) -> ParitySector:
    points = layout.images[list(group.cosets)]
    present = points >= 0
    safe = np.where(present, points, 0)
    rows = np.where(present, expansion.point_rows[safe], 0).reshape(-1)
    weights = np.where(present, expansion.point_weights[safe], 0.0).reshape(-1)
    entries = np.flatnonzero(weights != 0.0)
    order = np.argsort(rows[entries], kind="stable")
    entries = entries[order]
    sorted_rows = rows[entries]
    first = np.ones(sorted_rows.size, dtype=bool)
    first[1:] = sorted_rows[1:] != sorted_rows[:-1]
    if not np.array_equal(sorted_rows[first], np.arange(expansion.rows)):
        raise RuntimeError("the coset points of the octant do not reach every orbit of a sector")
    chosen = entries[first]
    return ParitySector(
        character=dict(character),
        rows=np.ascontiguousarray(rows.astype(np.int64)),
        weights=np.ascontiguousarray(weights),
        fold_entries=np.ascontiguousarray(chosen.astype(np.int64)),
        fold_weights=np.ascontiguousarray(weights[chosen] / expansion.row_scales**2),
    )


@dataclass
class ParityContext:
    """What the parity path of one channel needs: octant, group, the sectors' coset maps."""

    layout: Any
    group: ParityGroup
    sectors: tuple[ParitySector, ...]
    densities_per_solve: int
    _tables: dict = field(default_factory=dict, repr=False)
    _box_maps: dict = field(default_factory=dict, repr=False)

    @property
    def coset_rows(self) -> int:
        return len(self.group.cosets) * int(self.layout.size)

    def box_map(self, cp):
        """Device ``int32`` map of the octant box: the index in ``R`` of each point, ``-1`` elsewhere."""

        device = int(cp.cuda.Device().id)
        found = self._box_maps.get(device)
        if found is None:
            values = np.full(int(self.layout.half_size), -1, dtype=np.int32)
            values[self.layout.box_index] = np.arange(int(self.layout.size), dtype=np.int32)
            found = cp.asarray(values)
            self._box_maps[device] = found
        return found

    def target_classes(self, first: int, second: int) -> tuple[int, ...]:
        """Parity classes of the pair densities of sectors ``first`` and ``second`` (indices)."""

        a, b = self.sectors[first].character, self.sectors[second].character
        return self.group.classes({op: a[op] * b[op] for op in self.group.operations})

    def tables(self, cp, classes: tuple[int, ...], inverse_volume: float):
        """Device ``chi_t(h_c)`` of the classes: densities (``1/(m h^3)``), ``W``, box densities (``8 pi/(m h^3)``)."""

        key = (int(cp.cuda.Device().id), classes)
        found = self._tables.get(key)
        if found is None:
            table = self.group.table(classes)
            scale = inverse_volume / len(self.group.cosets)
            found = (cp.asarray(table * scale), cp.asarray(table), cp.asarray(table * (8.0 * math.pi * scale)))
            self._tables[key] = found
        return found


def parity_context(orbitals: ChannelOrbitals, solvers) -> ParityContext | None:
    """The :class:`ParityContext` of a channel, or ``None`` where the full-grid path is taken.

    ``None`` with ``PARSEC_CUPY_EXCHANGE_PARITY=off``, for orbitals on the
    full grid, a solver box that is not symmetric about the origin, and a
    group of fewer than two diagonal reflections (no gain).
    """

    if exchange_parity_setting() == "off":
        return None
    if not orbitals.sectors or any(sector.expansion is None for sector in orbitals.sectors):
        return None
    layout = solvers.parity_layout()
    if layout is None:
        return None
    found = []
    # (the coset images of weighted sectors after the sectors, the indices of ChannelOrbitals.source: their pair
    # densities take the parity classes where the images keep the same reflections as the sectors)
    sources = orbitals.all_sources()
    for sector in sources:
        expansion = sector.expansion
        key = ("operations", id(layout))
        cached = expansion._parity.get(key)
        if cached is None:
            cached = _sector_operations(expansion, layout)
            expansion._parity[key] = cached if cached is not None else False
        if not cached:
            return None
        found.append(cached)
    operations = found[0][0]
    if any(item[0] != operations for item in found) or len(operations) < 2:
        return None
    group = _parity_group(operations)
    sectors = []
    for sector, (_operations, character) in zip(sources, found):
        key = ("sector", id(layout), group.cosets)
        cached = sector.expansion._parity.get(key)
        if cached is None:
            cached = _parity_sector(sector.expansion, layout, group, character)
            sector.expansion._parity[key] = cached
        sectors.append(cached)
    host = solvers.hosts[0]
    step = parity_densities_per_solve(
        int(solvers.batch_size), int(host.box_size), int(layout.half_size), len(group.cosets)
    )
    return ParityContext(layout, group, tuple(sectors), step)


def parity_columns(cp, context: ParityContext, orbitals: ChannelOrbitals, block) -> Any:
    """The coset form of a block's columns on the current device (``m * size`` x columns, F order)."""

    sector = orbitals.source(block.sector)
    columns = sector.columns(cp, block.positions)
    rows, weights, _, _ = context.sectors[block.sector].arrays(cp)
    values = cp.asfortranarray(columns[rows, :])
    values *= weights[:, None]
    return values


def parity_fold(cp, context: ParityContext, block, values) -> Any:
    """``U_G^T W`` of the coset form of a sector block's ``W`` (sector rows x columns, F order)."""

    _, _, entries, weights = context.sectors[block.sector].arrays(cp)
    folded = cp.asfortranarray(values[entries, :])
    folded *= weights[:, None]
    return folded


_PARITY_KERNEL_SOURCE = r"""
extern "C" __global__ void parity_pair_densities(
    const double* __restrict__ first,    // coset form of block 1 (m n_r x columns)
    const double* __restrict__ second,   // coset form of block 2
    const long long* __restrict__ left,  // pair k: column of block 1
    const long long* __restrict__ right, // pair k: column of block 2
    const double* __restrict__ table,    // chi_t(h_c) / (m h^3), classes x m
    double* __restrict__ out,            // classes x count x n_r
    const long long n_r, const int cosets, const int classes, const int count, const int per_thread)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_r) return;
    const long long ld = (long long)cosets * n_r;
    const int k0 = blockIdx.y * per_thread;
    const int k1 = min(count, k0 + per_thread);
    double products[8];
    for (int k = k0; k < k1; ++k) {
        const double* a = first + left[k] * ld + r;
        const double* b = second + right[k] * ld + r;
        for (int c = 0; c < cosets; ++c) products[c] = a[c * n_r] * b[c * n_r];
        for (int t = 0; t < classes; ++t) {
            double sum = 0.0;
            for (int c = 0; c < cosets; ++c) sum += table[t * cosets + c] * products[c];
            out[((long long)t * count + k) * n_r + r] = sum;
        }
    }
}

extern "C" __global__ void parity_pair_box_densities(
    const double* __restrict__ first, const double* __restrict__ second,
    const long long* __restrict__ left, const long long* __restrict__ right,
    const double* __restrict__ table,    // 8 pi chi_t(h_c) / (m h^3), classes x m
    const int* __restrict__ box_map,     // octant box point -> index in R, -1 elsewhere
    double* __restrict__ out,            // classes x count x octant box (zero outside R)
    const long long n_r, const long long n_box, const int cosets, const int classes, const int count,
    const int per_thread)
{
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_box) return;
    const long long r = box_map[b];
    const long long ld = (long long)cosets * n_r;
    const int k0 = blockIdx.y * per_thread;
    const int k1 = min(count, k0 + per_thread);
    double products[8];
    for (int k = k0; k < k1; ++k) {
        if (r < 0) {
            for (int t = 0; t < classes; ++t) out[((long long)t * count + k) * n_box + b] = 0.0;
            continue;
        }
        const double* a = first + left[k] * ld + r;
        const double* q = second + right[k] * ld + r;
        for (int c = 0; c < cosets; ++c) products[c] = a[c * n_r] * q[c * n_r];
        for (int t = 0; t < classes; ++t) {
            double sum = 0.0;
            for (int c = 0; c < cosets; ++c) sum += table[t * cosets + c] * products[c];
            out[((long long)t * count + k) * n_box + b] = sum;
        }
    }
}

extern "C" __global__ void parity_pair_update(
    const double* p0, const double* p1, const double* p2, const double* p3,
    const double* p4, const double* p5, const double* p6, const double* p7,
    const double* __restrict__ table,    // chi_t(h_c), classes x m
    const double* first, const double* second,
    const long long* __restrict__ left, const long long* __restrict__ right,
    const double* __restrict__ first_weights, const double* __restrict__ second_weights,
    const signed char* __restrict__ second_update,
    double* first_acc, double* second_acc,  // may be the same block (a diagonal tile)
    const long long n_r, const int cosets, const int classes, const int count)
{
    const long long ld = (long long)cosets * n_r;
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= ld) return;
    const int c = (int)(p / n_r);
    const long long r = p - (long long)c * n_r;
    const double* potentials[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    double coefficient[8];
    for (int t = 0; t < classes; ++t) coefficient[t] = table[t * cosets + c];
    double sum = 0.0;
    long long current = -1;
    for (int k = 0; k < count; ++k) {
        double v = 0.0;
        for (int t = 0; t < classes; ++t) v += coefficient[t] * potentials[t][(long long)k * n_r + r];
        const long long i = left[k];
        const long long j = right[k];
        if (i != current) {
            if (current >= 0) first_acc[p + current * ld] -= sum;
            sum = 0.0;
            current = i;
        }
        sum += second_weights[j] * second[p + j * ld] * v;
        if (second_update[k]) second_acc[p + j * ld] -= first_weights[i] * first[p + i * ld] * v;
    }
    if (current >= 0) first_acc[p + current * ld] -= sum;
}
"""
_PARITY_KERNELS: dict[int, Any] = {}
_PARITY_DENSITIES_PER_THREAD = 8


def _parity_kernels(cp):
    device = int(cp.cuda.Device().id)
    found = _PARITY_KERNELS.get(device)
    if found is None:
        module = cp.RawModule(code=_PARITY_KERNEL_SOURCE, options=("--fmad=false",))
        found = (
            module.get_function("parity_pair_densities"),
            module.get_function("parity_pair_update"),
            module.get_function("parity_pair_box_densities"),
        )
        _PARITY_KERNELS[device] = found
    return found


def parity_densities(cp, context: ParityContext, first, second, left, right, table):
    """Class densities ``(classes, count, size)`` of the pairs ``(left[k], right[k])`` of two coset blocks.

    ``rho_t(r) = (1/m) sum_c chi_t(h_c) q_i(h_c r) q_j(h_c r) / h^3``
    (``table`` holds ``chi_t(h_c) / (m h^3)``).
    """

    kernel = _parity_kernels(cp)[0]
    size = int(context.layout.size)
    cosets = len(context.group.cosets)
    classes = int(table.shape[0])
    count = int(left.size)
    out = cp.empty((classes, count, size), dtype=cp.float64)
    threads = 256
    per_thread = _PARITY_DENSITIES_PER_THREAD
    grid = ((size + threads - 1) // threads, (count + per_thread - 1) // per_thread)
    kernel(
        grid,
        (threads,),
        (first, second, left, right, table, out, np.int64(size), np.int32(cosets), np.int32(classes),
         np.int32(count), np.int32(per_thread)),
    )
    return out


def parity_box_densities(cp, context: ParityContext, first, second, left, right, table):
    """``8 pi`` times the class densities of :func:`parity_densities`, on the octant box.

    Shape ``(classes, count, hx, hy, hz)``, zero outside ``R`` (``table``
    holds ``8 pi chi_t(h_c) / (m h^3)``): each class block is the
    right-hand side of :meth:`DevicePairSolvers.solve_parity_box`, without a
    scatter.
    """

    kernel = _parity_kernels(cp)[2]
    layout = context.layout
    size = int(layout.size)
    boxed = int(layout.half_size)
    cosets = len(context.group.cosets)
    classes = int(table.shape[0])
    count = int(left.size)
    out = cp.empty((classes, count) + tuple(layout.half_shape), dtype=cp.float64)
    threads = 256
    per_thread = _PARITY_DENSITIES_PER_THREAD
    grid = ((boxed + threads - 1) // threads, (count + per_thread - 1) // per_thread)
    kernel(
        grid,
        (threads,),
        (first, second, left, right, table, context.box_map(cp), out, np.int64(size), np.int64(boxed),
         np.int32(cosets), np.int32(classes), np.int32(count), np.int32(per_thread)),
    )
    return out


def parity_update(cp, context: ParityContext, potentials, table, first, second, left, right,
                  first_weights, second_weights, second_update, first_acc, second_acc) -> None:
    """``W_i -= sum_j f_j q_j v_ij`` and, where ``second_update``, ``W_j -= f_i q_i v_ij``, in coset form.

    ``potentials[t]`` are the class potentials ``(count, size)`` (C order);
    ``v_ij(h_c r) = sum_t chi_t(h_c) v_t(r)``.  One thread per coset row
    runs the pairs in their order (fixed-order sums; ``second_acc`` may be
    ``first_acc``).
    """

    kernel = _parity_kernels(cp)[1]
    rows = context.coset_rows
    classes = len(potentials)
    if classes > 8:
        raise ValueError("at most eight parity classes")
    for array in (first, second, first_acc) + (() if second_acc is None else (second_acc,)):
        if not array.flags.f_contiguous or int(array.shape[0]) != rows:
            raise ValueError("the parity update needs F-contiguous coset blocks")
    pointers = list(potentials) + [potentials[0]] * (8 - classes)
    threads = 256
    kernel(
        ((rows + threads - 1) // threads,),
        (threads,),
        tuple(pointers)
        + (
            table, first, second, left, right, first_weights, second_weights, second_update,
            first_acc, first_acc if second_acc is None else second_acc,
            np.int64(context.layout.size), np.int32(len(context.group.cosets)), np.int32(classes),
            np.int32(int(left.size)),
        ),
    )


def _tile_pairs(kind: str, first_count: int, second_count: int):
    """Pairs ``(left, right, second_update)`` of a tile, row by row (``i`` outer)."""

    if kind == "diagonal":
        left, right = np.triu_indices(first_count)
        update = left != right
    else:
        left = np.repeat(np.arange(first_count), second_count)
        right = np.tile(np.arange(second_count), first_count)
        update = np.full(left.size, kind == "pair")
    return left.astype(np.int64), right.astype(np.int64), update.astype(np.int8)


def _run_parity_tiles(cp, context: ParityContext, orbitals: ChannelOrbitals, solvers, blocks, work,
                      device: int, deliver, timing: dict, ready=None) -> None:
    """The tiles ``work`` of ``device`` in parity classes (the module text; no full-grid array).

    The two blocks of a tile are gathered into coset form, the pair
    densities of up to ``context.densities_per_solve`` pairs are formed per
    class, solved on the octant class by class, and both blocks' ``W`` are
    accumulated in coset form and folded into their sectors.
    """

    inverse_volume = 1.0 / float(orbitals.volume_element)
    pending: list = []
    step = int(context.densities_per_solve)
    # One solver part (every hybrid but the two-solve variant): the class
    # densities are formed on the octant box itself (no scatter, no copy).
    boxed = len(solvers.parts) == 1 and exchange_parity_box_setting()

    def settle() -> None:
        for begin, finish in pending:
            finish.synchronize()
            timing[device] += cp.cuda.get_elapsed_time(begin, finish) * 1.0e-3
        pending.clear()

    # (the occupations of the pair terms: those of the SCF loop, or for weighted sectors their share per image)
    pair_weights = orbitals.pair_weights()

    def weights_of(block):
        sector = orbitals.source(block.sector)
        return cp.asarray(pair_weights[sector.states[block.positions]])

    with cp.cuda.Device(device), solvers.stream(device):
        # The builds of a channel meet (nearly) all eight classes: their
        # plans go to the device at its first build, outside the timed solves.
        for solver in solvers.solvers(device):
            for parity in range(8):
                solver.parity_plan(parity)
        first_index = None
        first = first_acc = first_weights = None
        for tile in work:
            if ready is not None:
                ready(tile)
            if tile.first != first_index:
                if first_acc is not None:
                    deliver(blocks[first_index], parity_fold(cp, context, blocks[first_index], first_acc))
                first_index = tile.first
                first = parity_columns(cp, context, orbitals, blocks[first_index])
                first_acc = cp.zeros(first.shape, dtype=cp.float64, order="F")
                first_weights = weights_of(blocks[first_index])
            second_block = blocks[tile.second]
            if tile.kind == "diagonal":
                second, second_acc, second_weights = first, first_acc, first_weights
            else:
                second = parity_columns(cp, context, orbitals, second_block)
                second_acc = (
                    cp.zeros(second.shape, dtype=cp.float64, order="F") if tile.kind == "pair" else None
                )
                second_weights = weights_of(second_block)
            classes = context.target_classes(blocks[first_index].sector, second_block.sector)
            density_table, table, box_table = context.tables(cp, classes, inverse_volume)
            left, right, update = (
                cp.asarray(values) for values in _tile_pairs(tile.kind, first.shape[1], second.shape[1])
            )
            for begin in range(0, int(left.size), step):
                i, j, u = left[begin : begin + step], right[begin : begin + step], update[begin : begin + step]
                if boxed:
                    densities = parity_box_densities(cp, context, first, second, i, j, box_table)
                else:
                    densities = parity_densities(cp, context, first, second, i, j, density_table)
                start, finish = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                potentials = [
                    solvers.solve_parity_box(cp, device, parity, densities[index])
                    if boxed
                    else solvers.solve_parity(cp, device, parity, densities[index].T)
                    for index, parity in enumerate(classes)
                ]
                finish.record()
                pending.append((start, finish))
                del densities
                parity_update(cp, context, potentials, table, first, second, i, j, first_weights,
                              second_weights, u, first_acc, second_acc)
                del potentials
            settle()
            if tile.kind == "pair":
                deliver(second_block, parity_fold(cp, context, second_block, second_acc))
            del second, second_acc
        if first_acc is not None:
            deliver(blocks[first_index], parity_fold(cp, context, blocks[first_index], first_acc))


@dataclass
class DeviceExchangeApplication:
    """``W_G = U_G^T V_x Psi_G`` of every sector of one channel and what it took.

    ``applied[s]`` belongs to ``orbitals.sectors[s]`` (sector rows x its
    columns ``local``, on its device), with zero columns for the states not in
    ``columns``.  ``energy`` is ``E_x`` of the channel (Ry, unscaled).
    """

    orbitals: ChannelOrbitals
    applied: list
    columns: tuple[int, ...]
    occupied: tuple[int, ...]
    energy: float
    pair_solves: int
    poisson_seconds: float
    seconds: float
    #: the application of the orbitals unfolded to one full-grid block (:func:`_apply_pooled_exchange`), kept by an
    #: application of the occupied columns that a later build completes; ``None`` otherwise
    pooled: Any = None


@dataclass
class _Block:
    sector: int
    positions: np.ndarray  # positions into the sector's local columns
    occupied: bool


@dataclass
class _Tile:
    first: int
    second: int
    pairs: int
    # "diagonal", "pair" (two occupied blocks), "empty" (empty first, occupied second) or "image" (any first, the coset
    # images of an occupied block of a weighted sector second: the W of the first only)
    kind: str


def _blocks(orbitals: ChannelOrbitals, wanted: set[int], size: int):
    """Occupied blocks of every sector and the blocks of wanted empty states."""

    occupied_blocks: list[_Block] = []
    empty_blocks: list[_Block] = []
    partner = orbitals.partner_occupations()
    for index, sector in enumerate(orbitals.sectors):
        weights = partner[sector.states]
        occupied = np.flatnonzero(weights > exchange_occupation_threshold())
        empty = np.array(
            [position for position in np.flatnonzero(weights <= exchange_occupation_threshold())
             if int(sector.states[position]) in wanted],
            dtype=np.int64,
        )
        for start in range(0, occupied.size, size):
            occupied_blocks.append(_Block(index, occupied[start : start + size], True))
        for start in range(0, empty.size, size):
            empty_blocks.append(_Block(index, empty[start : start + size], False))
    return occupied_blocks, empty_blocks


def _image_blocks(orbitals: ChannelOrbitals, size: int) -> list:
    """The blocks of the coset images of the occupied states of weighted sectors (none for other orbitals)."""

    blocks: list[_Block] = []
    if not orbitals.images:
        return blocks
    partner = orbitals.partner_occupations()
    offset = len(orbitals.sectors)
    for index, image in enumerate(orbitals.images):
        occupied = np.flatnonzero(partner[image.states] > exchange_occupation_threshold())
        for start in range(0, occupied.size, size):
            blocks.append(_Block(offset + index, occupied[start : start + size], True))
    return blocks


@dataclass
class ExchangePlan:
    """The blocks and tiles of one build of ``W = V_x Psi`` (see the module text).

    ``blocks`` are the occupied blocks of every sector (``occupied_blocks``
    of them) followed by the blocks of the wanted empty states and, for the
    weighted sectors of a point group, the blocks of the coset images of the
    occupied states (``ChannelOrbitals.images``; tiles of kind ``image``,
    whose second block is a partner only); ``tiles`` pair them.  The plan
    depends on the occupations and the sector columns only, so every MPI
    rank makes the same one.
    """

    blocks: list
    tiles: list
    occupied_blocks: int
    occupied: tuple[int, ...]
    wanted_empty: frozenset
    columns: str

    @property
    def pair_solves(self) -> int:
        return int(sum(tile.pairs for tile in self.tiles))

    def done(self) -> tuple[int, ...]:
        """The channel states whose ``W`` the build forms (occupied, and the wanted empty ones)."""

        return tuple(sorted(set(self.occupied) | (set(self.wanted_empty) if self.columns == "all" else set())))


def plan_exchange(
    orbitals: ChannelOrbitals,
    batch_size: int,
    *,
    columns: str = "all",
    known: "DeviceExchangeApplication | None" = None,
) -> ExchangePlan:
    """The :class:`ExchangePlan` of a build (``columns`` and ``known`` as in :func:`apply_device_exchange`)."""

    occupied_states = [int(state) for state in orbitals.occupied_states()]
    all_states = set(range(orbitals.state_count))
    if columns not in ("all", "occupied"):
        raise ValueError("columns must be 'all' or 'occupied'")
    if known is not None:
        if known.orbitals is not orbitals or tuple(known.occupied) != tuple(occupied_states):
            raise ValueError("the known application belongs to other orbitals")
        if set(known.columns) != set(occupied_states):
            raise ValueError("a known application must hold the occupied columns")
    size = int(batch_size)
    wanted_empty = (all_states - set(occupied_states)) if columns == "all" else set()
    occupied_blocks, empty_blocks = _blocks(orbitals, wanted_empty, size)
    # The coset images of the occupied states of weighted sectors (PARSEC_ORBITAL_GROUP_HYBRID): partners of every
    # target, never targets themselves (none for other orbitals).
    image_blocks = _image_blocks(orbitals, size)
    images_start = len(occupied_blocks) + len(empty_blocks)
    blocks = occupied_blocks + empty_blocks + image_blocks
    tiles: list[_Tile] = []
    if known is None:
        for first in range(len(occupied_blocks)):
            count = occupied_blocks[first].positions.size
            tiles.append(_Tile(first, first, count * (count + 1) // 2, "diagonal"))
            for second in range(first + 1, len(occupied_blocks)):
                tiles.append(
                    _Tile(first, second, count * occupied_blocks[second].positions.size, "pair")
                )
            for offset, image in enumerate(image_blocks):
                tiles.append(_Tile(first, images_start + offset, count * image.positions.size, "image"))
    for offset, empty in enumerate(empty_blocks):
        for second in range(len(occupied_blocks)):
            tiles.append(
                _Tile(
                    len(occupied_blocks) + offset,
                    second,
                    empty.positions.size * occupied_blocks[second].positions.size,
                    "empty",
                )
            )
        for image_offset, image in enumerate(image_blocks):
            tiles.append(
                _Tile(
                    len(occupied_blocks) + offset,
                    images_start + image_offset,
                    empty.positions.size * image.positions.size,
                    "image",
                )
            )
    return ExchangePlan(
        blocks=blocks,
        tiles=tiles,
        occupied_blocks=len(occupied_blocks),
        occupied=tuple(occupied_states),
        wanted_empty=frozenset(wanted_empty),
        columns=columns,
    )


def assign_tiles(tiles, devices) -> dict:
    """Tiles of every device: the most expensive first, each to the least loaded device.

    ``devices`` are hashable names (device indices in one process, ``(rank,
    device)`` across MPI ranks); ties go to the first in ``devices``.  A
    device then runs its tiles grouped by their first block.
    """

    devices = tuple(devices)
    order = {device: index for index, device in enumerate(devices)}
    loads = {device: 0 for device in devices}
    assigned: dict = {device: [] for device in devices}
    for tile in sorted(tiles, key=lambda item: -item.pairs):
        device = min(devices, key=lambda name: (loads[name], order[name]))
        loads[device] += tile.pairs
        assigned[device].append(tile)
    for device in devices:
        assigned[device].sort(key=lambda item: (item.first, item.second))
    return assigned


def touched_blocks(work) -> set[int]:
    """Indices of the blocks whose ``W`` the tiles ``work`` form (both blocks of a pair, the first of the others)."""

    touched: set[int] = set()
    for tile in work:
        touched.add(int(tile.first))
        if tile.kind == "pair":
            touched.add(int(tile.second))
    return touched


def run_exchange_tiles(
    orbitals: ChannelOrbitals,
    solvers: DevicePairSolvers,
    plan: ExchangePlan,
    assigned: dict,
    applied: list,
    *,
    parity: "ParityContext | None",
    ready=None,
) -> dict[int, float]:
    """Run the tiles ``assigned[device]`` on the devices of this process; ``W`` goes into ``applied``.

    ``applied[s]`` receives the folded parts of ``W`` of ``orbitals.sectors[s]``
    on that sector's device (a block of every touched sector must be there).
    ``ready(tile)``, where given, is called on a device's thread before the
    tile reads its blocks and returns once their orbitals are in place (the
    replicas an MPI rank receives meanwhile, ``SCF/hybrid_mpi.py``).
    Returns the seconds of the pair solves per device (CUDA events).
    """

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    blocks = plan.blocks
    size = int(solvers.batch_size)
    devices = tuple(assigned)
    locks = [Lock() for _ in orbitals.sectors]
    inverse_volume = 1.0 / float(orbitals.volume_element)
    timing = {device: 0.0 for device in devices}
    # The bases were written on the eigensolvers' streams and W was zeroed on
    # the current one: every stream of every device involved is done first.
    for device in sorted({sector.device for sector in orbitals.sectors} | set(devices)):
        cp.cuda.Device(device).synchronize()

    def deliver(block: _Block, part) -> None:
        """Add a folded part of ``W`` to its sector, on the sector's device.

        The part is ready when the worker's stream reaches the recorded
        event; the copy and the addition run on a stream of the sector's
        device that only deliveries use, one at a time (the lock), and the
        part is kept until they are done.
        """

        sector = orbitals.sectors[block.sector]
        target = applied[block.sector]
        positions = block.positions
        ready = cp.cuda.get_current_stream().record()
        with locks[block.sector]:
            with cp.cuda.Device(sector.device):
                stream = solvers.stream(sector.device, "delivery")
                with stream:
                    stream.wait_event(ready)
                    if int(part.device.id) == sector.device:
                        received = part
                    else:
                        received = cp.empty(part.shape, dtype=cp.float64, order="F")
                        received.data.copy_from_device_async(part.data, part.nbytes)
                    if OrbitalSector._contiguous(positions):
                        start, stop = int(positions[0]), int(positions[-1]) + 1
                        target[:, start:stop] += received
                    else:
                        index = cp.asarray(positions)
                        target[:, index] = target[:, index] + received
                stream.synchronize()

    def folded(block: _Block, full):
        sector = orbitals.sectors[block.sector]
        if sector.expansion is None:
            return cp.asfortranarray(full)
        return sector.expansion.fold(cp, full)

    def solve(device: int, densities, pending: list):
        """Potentials of ``densities``; the solve is timed by CUDA events."""

        begin = cp.cuda.Event()
        finish = cp.cuda.Event()
        begin.record()
        potentials = solvers.solve(cp, device, densities)
        finish.record()
        pending.append((begin, finish))
        return potentials

    def settle(device: int, pending: list) -> None:
        for begin, finish in pending:
            finish.synchronize()
            timing[device] += cp.cuda.get_elapsed_time(begin, finish) * 1.0e-3
        pending.clear()

    # (the occupations of the pair terms: those of the SCF loop, or for weighted sectors their share per image)
    pair_weights = orbitals.pair_weights()

    def run(device: int) -> None:
        work = assigned[device]
        if not work:
            return
        pending: list = []
        # Each device works on a stream of its own: what one device queues
        # never waits for what another queues.
        with cp.cuda.Device(device), solvers.stream(device):
            first_index = None
            first_full = first_acc = None
            first_weights = None
            for tile in work:
                if ready is not None:
                    ready(tile)
                if tile.first != first_index:
                    if first_acc is not None:
                        deliver(blocks[first_index], folded(blocks[first_index], first_acc))
                    first_index = tile.first
                    block = blocks[first_index]
                    sector = orbitals.sectors[block.sector]
                    first_full = sector.full_columns(cp, block.positions)
                    first_acc = cp.zeros(first_full.shape, dtype=cp.float64, order="F")
                    first_weights = pair_weights[sector.states[block.positions]]
                second_block = blocks[tile.second]
                if tile.kind == "diagonal":
                    # Pairs i <= j of one block, Exx_Batch_Size at a time:
                    # W_i -= f_j q_j v_ij and, for i != j, W_j -= f_i q_i v_ij,
                    # added to the columns by one-hot products.
                    count = first_full.shape[1]
                    left, right = np.triu_indices(count)
                    weights = cp.asarray(first_weights)
                    left_device = cp.asarray(left)
                    right_device = cp.asarray(right)
                    for begin in range(0, left.size, size):
                        i = left_device[begin : begin + size]
                        j = right_device[begin : begin + size]
                        width = int(i.size)
                        first_columns = first_full[:, i]
                        second_columns = first_full[:, j]
                        densities = cp.asfortranarray(first_columns * second_columns)
                        densities *= inverse_volume
                        potentials = solve(device, densities, pending)
                        del densities
                        selector = cp.zeros((width, count), dtype=cp.float64)
                        rows = cp.arange(width)
                        gathered = second_columns * potentials
                        gathered *= weights[j][None, :]
                        selector[rows, i] = 1.0
                        first_acc -= gathered @ selector
                        mask = (i != j).astype(cp.float64)
                        gathered = first_columns * potentials
                        gathered *= (weights[i] * mask)[None, :]
                        selector.fill(0.0)
                        selector[rows, j] = 1.0
                        first_acc -= gathered @ selector
                        del gathered, potentials, first_columns, second_columns
                    settle(device, pending)
                    continue
                # A pair of blocks (or an empty block with an occupied one):
                # one solve per row i of the first block, its pairs with every
                # column j of the second, W_i -= sum_j f_j q_j v_ij (a GEMV)
                # and W_j -= f_i q_i v_ij.
                # (an image block of a weighted sector unfolds through its coset image)
                sector = orbitals.source(second_block.sector)
                second_full = sector.full_columns(cp, second_block.positions)
                second_weights = cp.asarray(pair_weights[sector.states[second_block.positions]])
                second_acc = (
                    cp.zeros(second_full.shape, dtype=cp.float64, order="F")
                    if tile.kind == "pair"
                    else None
                )
                densities = cp.empty(second_full.shape, dtype=cp.float64, order="F")
                for row in range(first_full.shape[1]):
                    column = first_full[:, row : row + 1]
                    cp.multiply(second_full, column * inverse_volume, out=densities)
                    potentials = cp.asfortranarray(solve(device, densities, pending))
                    _accumulate_row(
                        cp,
                        second_full,
                        potentials,
                        first_full[:, row],
                        second_weights,
                        float(first_weights[row]),
                        first_acc[:, row],
                        second_acc,
                    )
                    del potentials
                settle(device, pending)
                del densities
                if tile.kind == "pair":
                    deliver(second_block, folded(second_block, second_acc))
                del second_full, second_acc
            if first_acc is not None:
                deliver(blocks[first_index], folded(blocks[first_index], first_acc))

    if parity is not None:
        # The translation classes of a periodic cell's sector orbitals bring their own loop
        # (exchange_translations.TranslationContext.run_tiles); the parity classes of a cluster's take this module's.
        runner = getattr(parity, "run_tiles", None)

        def run(device: int) -> None:  # noqa: F811 -- the parity path replaces the full-grid loop
            if assigned[device]:
                if callable(runner):
                    runner(cp, orbitals, solvers, blocks, assigned[device], device, deliver, timing, ready)
                    return
                _run_parity_tiles(
                    cp, parity, orbitals, solvers, blocks, assigned[device], device, deliver, timing, ready
                )

    try:
        persistent = getattr(solvers, "run_on_devices", None)
        if len(devices) == 1:
            run(devices[0])
        elif devices and callable(persistent):
            # threads kept for the run by the solvers (the cuFFT pair solver of a periodic cell: its plans)
            persistent(run, devices)
        elif devices:
            with ThreadPoolExecutor(max_workers=len(devices), thread_name_prefix="parsec-exx") as pool:
                for future in [pool.submit(run, device) for device in devices]:
                    future.result()
    finally:
        solvers.release_blocks()
        release_gather_blocks(cp)
    return timing


def sector_exchange_energies(
    orbitals: ChannelOrbitals, applied: list, sectors=None, positions: dict | None = None
) -> dict[int, float]:
    """``sum_i f_i <q_i|W_i>`` of every sector (index into ``orbitals.sectors``; unscaled).

    ``sectors`` limits the sum to those indices (the sectors an MPI rank
    owns); a sector without occupied states gives nothing.  ``positions``:
    the sorted columns a sector's ``W`` holds where it holds fewer than its
    states (the ACE columns of the interpolated exchange, every occupied
    state among them), ``None`` for every column.
    """

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    values: dict[int, float] = {}
    # (weighted sectors: a state with its weight, sum_s o_s <phi_s|W_s>, the partners of a level alike)
    partner = orbitals.partner_occupations()
    for index, sector in enumerate(orbitals.sectors):
        if sectors is not None and index not in sectors:
            continue
        weights = orbitals.occupations[sector.states]
        occupied = np.flatnonzero(partner[sector.states] > exchange_occupation_threshold())
        if not occupied.size:
            continue
        columns = occupied
        held = None if positions is None else positions.get(index)
        if held is not None and int(np.size(held)) < int(sector.local.size):
            held = np.asarray(held, dtype=np.int64)
            columns = np.searchsorted(held, occupied)
            if np.any(columns >= held.size) or np.any(held[np.minimum(columns, held.size - 1)] != occupied):
                raise ValueError("the columns of W do not hold every occupied state")
        with cp.cuda.Device(sector.device):
            # (a sector of weighted sectors with one occupied state: a dot product, OrbitalSector.products)
            products = sector.products(
                cp, occupied, applied[index][:, columns], diagonal=True, single_dot=orbitals.weighting is not None
            )
            values[index] = float(cp.asnumpy(products) @ weights[occupied])
    return values


def apply_device_exchange(
    orbitals: ChannelOrbitals,
    solvers: DevicePairSolvers,
    devices: Sequence[int],
    *,
    columns: str = "all",
    known: DeviceExchangeApplication | None = None,
) -> DeviceExchangeApplication:
    """``W = V_x Psi`` of a channel on ``devices`` (see the module text).

    ``columns="occupied"`` forms the occupied columns only (enough for the
    energy); ``"all"`` every column.  ``known``, an application of the
    occupied columns of the same orbitals, is completed with the empty ones
    and consumed (its ``W`` becomes the result's; the pooled block of
    :func:`_apply_pooled_exchange` is freed).  Sector orbitals of a periodic
    cell go through one full-grid block (:func:`pooled_exchange_applies`)
    where it fits the free memory of the devices now
    (:func:`pooled_exchange_fits`), else through the tiles of their sectors;
    where their sectors carry half-cell translations, through the coset
    blocks of those translations before (:mod:`.exchange_translations`,
    ``PARSEC_CUPY_EXCHANGE_TRANSLATIONS``), where those fit.
    """

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    record = getattr(solvers, "record_path", None)
    if not callable(record):
        record = None
    # The pooled block of sector orbitals (PARSEC_CUPY_EXCHANGE_POOL): where it fits the devices now, else the
    # tiles of the sectors; before it, the coset blocks of their half-cell translations where the sectors carry
    # such translations (PARSEC_CUPY_EXCHANGE_TRANSLATIONS, exchange_translations.py) and they fit.  A build that
    # completes a known application takes the path that application took.  Every build of such orbitals is counted
    # as "translations", "pool" or "pool-fallback" (the solver's description); one whose coset blocks did not fit
    # also as "translations-unfit".
    if known is not None and known.pooled is not None:
        from .exchange_translations import TranslationChannel, apply_translation_exchange

        if isinstance(known.pooled.orbitals, TranslationChannel):
            if record is not None:
                record("translations")
            return apply_translation_exchange(orbitals, solvers, devices, columns=columns, known=known)
        if record is not None:
            record("pool")
        return _apply_pooled_exchange(orbitals, solvers, devices, columns=columns, known=known)
    if pooled_exchange_applies(orbitals, solvers):
        if known is None:
            from .exchange_translations import (
                apply_translation_exchange,
                translation_context,
                translation_exchange_fits,
            )

            context = translation_context(orbitals, solvers)
            if context is not None:
                if translation_exchange_fits(orbitals, context, solvers, devices, columns=columns):
                    if record is not None:
                        record("translations")
                    return apply_translation_exchange(
                        orbitals, solvers, devices, columns=columns, known=None, context=context
                    )
                if record is not None:
                    # not a path of its own: the build takes the pooled block or the tiles below
                    record("translations-unfit")
        if known is None and pooled_exchange_fits(orbitals, solvers, devices, columns=columns):
            if record is not None:
                record("pool")
            return _apply_pooled_exchange(orbitals, solvers, devices, columns=columns, known=None)
        if record is not None:
            record("pool-fallback")
    started = perf_counter()
    plan = plan_exchange(orbitals, solvers.batch_size, columns=columns, known=known)
    # Sector orbitals of a symmetric box: the pair densities in parity classes.
    parity = parity_context(orbitals, solvers)
    if record is not None:
        record("full" if parity is None else "parity")
    # W of every sector on its device.
    if known is not None:
        applied = known.applied
    else:
        require_exchange_memory(orbitals, solvers, devices, parity=parity)
        applied = []
        for sector in orbitals.sectors:
            with cp.cuda.Device(sector.device):
                applied.append(
                    cp.zeros((sector.rows, sector.local.size), dtype=cp.float64, order="F")
                )
    devices = tuple(int(device) for device in devices) or (orbitals.sectors[0].device,)
    timing = run_exchange_tiles(
        orbitals, solvers, plan, assign_tiles(plan.tiles, devices), applied, parity=parity
    )
    energy = 0.0
    for value in sector_exchange_energies(orbitals, applied).values():
        energy += value
    energy *= 0.5 * orbitals.spin_weight
    return DeviceExchangeApplication(
        orbitals=orbitals,
        applied=applied,
        columns=plan.done(),
        occupied=plan.occupied,
        energy=float(energy) if known is None else float(known.energy),
        pair_solves=int(plan.pair_solves + (0 if known is None else known.pair_solves)),
        poisson_seconds=float(max(timing.values(), default=0.0) + (0.0 if known is None else known.poisson_seconds)),
        seconds=float(perf_counter() - started + (0.0 if known is None else known.seconds)),
    )


POOL_SETTING = "PARSEC_CUPY_EXCHANGE_POOL"


def exchange_pool_setting() -> str:
    """``PARSEC_CUPY_EXCHANGE_POOL``: ``auto`` (default) or ``off``.

    ``auto``: the sector orbitals of a periodic cell at the Gamma point (the real abelian sectors of
    ``PARSEC_GAMMA_HYBRID_SECTORS=auto``, whose pair densities have no parity classes: the cuFFT pair solver of the
    cell takes the full grid) are unfolded once into one full-grid block, whose ``W`` the tiles of the full grid
    form, folded back to every sector once (:func:`_apply_pooled_exchange`), where the block fits the free memory
    of its device (:func:`pooled_exchange_fits`; else the tiles of ``off`` for that build and its completion).
    Where the sectors carry half-cell translations, their coset blocks in the classes of those translations come
    first (:mod:`.exchange_translations`, ``PARSEC_CUPY_EXCHANGE_TRANSLATIONS``).  ``off``: the tiles pair the blocks
    of every sector, each unfolded where a tile reads it (a few columns per sector: small transforms), as before
    (also without the translation classes).  A wrong value is refused when the device exchange is set up
    (:func:`parsec_python.acceleration.SCF.hybrid.device_exchange_for`).
    """

    value = os.environ.get(POOL_SETTING, "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError(f"{POOL_SETTING} must be auto or off")
    return value


def pooled_exchange_applies(orbitals: ChannelOrbitals, solvers) -> bool:
    """Whether the sectors of ``orbitals`` are orbitals :func:`apply_device_exchange` can pool into one full-grid block.

    Sector orbitals (more than one sector, each with its expansion, all in this process) whose pair densities take
    the full-grid path of a periodic cell's solver (``small_build``, no parity layout), under
    :func:`exchange_pool_setting` ``auto``.  The orbitals of a cluster (the Kronecker solver, parity classes or not)
    keep the tiles of their sectors, whatever the switch says (it is read after the solver).  Whether the block fits
    the devices is :func:`pooled_exchange_fits`.
    """

    if not callable(getattr(solvers, "small_build", None)) or solvers.parity_layout() is not None:
        return False
    if exchange_pool_setting() == "off":
        return False
    sectors = orbitals.sectors
    return len(sectors) > 1 and all(sector.expansion is not None for sector in sectors)


#: Share of a device's memory a pooled build leaves free beside its estimate (:func:`pooled_exchange_bytes`):
#: cuFFT plans and their work areas, the rounding of CuPy's pool.
POOL_MEMORY_MARGIN = 0.02


def _image_columns(orbitals: ChannelOrbitals) -> list[tuple[int, np.ndarray]]:
    """``(image, positions)`` of the occupied columns of every coset image of weighted sectors (none otherwise)."""

    if not orbitals.images:
        return []
    partner = orbitals.partner_occupations()
    threshold = exchange_occupation_threshold()
    found = []
    for number, image in enumerate(orbitals.images):
        occupied = np.flatnonzero(partner[image.states] > threshold)
        if occupied.size:
            found.append((number, occupied))
    return found


#: Eigenvalues of the overlap of the coset images of one state below this share of the largest are dropped
#: (:func:`compressed_images`: the round-off of the images of an exact multiplet, which span fewer dimensions).
IMAGE_RANK_TOLERANCE = 1.0e-14


def compressed_images(cp, values, states: np.ndarray):
    """The coset images of every state among the columns ``values`` (``states[j]`` the state of column ``j``), ``F``,
    replaced by ``F V`` for the eigenvectors ``V`` of their overlap ``F^T F`` whose eigenvalues exceed
    :data:`IMAGE_RANK_TOLERANCE` of the largest: ``F V V^T F^T = F F^T``, so the pair terms of the state's images, ``f F
    F^T`` with the share ``f`` of the state, are those of the fewer columns.  The ``[G:H] - 1`` images of a state of a
    ``d``-dimensional level span at most ``d`` dimensions (a weight-3 state of a diamond cell: three of five, a
    one-dimensional level: one).  Used by the images of the weighted sectors of a cell (the translation classes and the
    pooled block); one overlap of all the columns and one product with the block-diagonal ``V``.  ``(values,
    states)`` of the kept columns, in the order of the states."""

    states = np.asarray(states, dtype=np.int64)
    width = int(states.size)
    if width < 2 or np.unique(states).size == width:
        return values, states
    overlap = cp.asnumpy(values.T @ values)
    order = np.argsort(states, kind="stable")
    sorted_states = states[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_states[1:] != sorted_states[:-1])))
    ends = np.concatenate((starts[1:], [width]))
    blocks, kept = [], []
    for begin, end in zip(starts, ends):
        columns = order[begin:end]
        part = overlap[np.ix_(columns, columns)]
        eigenvalues, vectors = np.linalg.eigh(0.5 * (part + part.T))
        keep = eigenvalues > IMAGE_RANK_TOLERANCE * max(float(eigenvalues.max(initial=0.0)), 0.0)
        if np.any(keep):
            blocks.append((columns, vectors[:, keep]))
            kept.append(np.full(int(np.count_nonzero(keep)), int(sorted_states[begin]), dtype=np.int64))
    count = int(sum(vectors.shape[1] for _columns, vectors in blocks))
    transform = np.zeros((width, count), dtype=np.float64)
    column = 0
    for columns, vectors in blocks:
        transform[columns, column : column + vectors.shape[1]] = vectors
        column += vectors.shape[1]
    result = cp.asfortranarray(values @ cp.asarray(transform))
    return result, (np.concatenate(kept) if kept else np.zeros(0, dtype=np.int64))


def _whole_channel(
    orbitals: ChannelOrbitals, device: int, vectors, image_vectors=None, image_states=None
) -> ChannelOrbitals:
    """The channel of the pooled block: one full-grid sector of every state, ``vectors`` on ``device``.

    Weighted sectors (``orbitals.images``): the unfolded images of their occupied states, ``image_vectors``, are one
    full-grid source block of their own (``images``), with the weights and shares of the states (``image_states``: the
    state of each of its columns, where :func:`compressed_images` has combined them; else those of
    :func:`_image_columns`)."""

    count = int(orbitals.state_count)
    whole = OrbitalSector(
        representation=None,
        device=int(device),
        vectors=vectors,
        local=np.arange(count, dtype=np.int64),
        states=np.arange(count, dtype=np.int64),
        expansion=None,
    )
    if orbitals.partner_counts is None:
        return ChannelOrbitals(
            (whole,), orbitals.occupations, float(orbitals.spin_weight), int(orbitals.full_size),
            float(orbitals.volume_element),
        )
    columns = _image_columns(orbitals)
    if image_states is not None:
        states = np.asarray(image_states, dtype=np.int64)
    else:
        states = (
            np.concatenate([np.asarray(orbitals.images[number].states[positions], dtype=np.int64)
                            for number, positions in columns])
            if columns
            else np.zeros(0, dtype=np.int64)
        )
    images = (
        OrbitalSector(
            representation=None,
            device=int(device),
            vectors=image_vectors,
            local=np.arange(states.size, dtype=np.int64),
            states=states,
            expansion=None,
        ),
    ) if states.size else ()
    return ChannelOrbitals(
        (whole,), orbitals.occupations, float(orbitals.spin_weight), int(orbitals.full_size),
        float(orbitals.volume_element),
        partner_counts=orbitals.partner_counts,
        pair_shares=orbitals.pair_shares,
        images=images,
    )


def _pooled_devices(orbitals: ChannelOrbitals, solvers, devices, columns: str, known=None) -> tuple[int, ...]:
    """The devices of the full-grid build of the pooled block: ``devices``, or its home alone for a small build."""

    home = int(orbitals.sectors[0].device)
    devices = tuple(int(device) for device in devices) or (home,)
    if len(devices) > 1 and solvers.small_build(_whole_channel(orbitals, home, None), columns=columns, known=known):
        devices = (home,)
    return devices


def pooled_exchange_bytes(orbitals: ChannelOrbitals, solvers, devices, *, columns: str = "all") -> dict[int, int]:
    """Device bytes a build through the pooled block takes (:func:`_apply_pooled_exchange`), by device.

    On the home of the block (the device of the first sector), ``8 N M`` for the unfolded orbitals ``P`` and the
    larger of: the unfolding of the widest sector (two of its full-grid blocks and its sector block, before ``W``
    exists); ``W`` (``8 N M``) and the work of one tile of the full grid (:data:`_TILE_ARRAYS` full-grid arrays of
    ``Exx_Batch_Size`` columns, and a received tile where other devices take tiles); ``W``, the fold of the widest
    sector (one of its full-grid blocks and three of its sector blocks) and the folded ``W_G`` of the home's sectors;
    and the sector expansions the home does not hold yet.  On every other device of the build the work of one tile
    and on the device of every sector its folded ``W_G``, as on the tile path (:func:`require_exchange_memory`).
    What the devices hold already is not counted: :func:`pooled_exchange_fits` compares with what they have free.
    """

    home = int(orbitals.sectors[0].device)
    full = int(orbitals.full_size)
    block = 8 * full * int(orbitals.state_count)
    batch = int(solvers.batch_size)
    builders = _pooled_devices(orbitals, solvers, devices, columns)
    tile = 8 * batch * _TILE_ARRAYS * full
    received = 8 * batch * full if any(device != home for device in builders) else 0
    parts: dict[int, int] = {}
    unfold = fold = expansions = 0
    for sector in orbitals.sectors:
        rows, count = int(sector.rows), int(sector.local.size)
        parts[int(sector.device)] = parts.get(int(sector.device), 0) + 8 * rows * count
        unfold = max(unfold, 8 * count * (2 * full + rows))
        fold = max(fold, 8 * count * (full + 3 * rows))
        if not sector.expansion.on_device(home):
            expansions += int(sector.expansion.device_bytes())
    # the unfolded coset images of the occupied states of weighted sectors (sources only, no W)
    images = 8 * full * int(sum(int(positions.size) for _number, positions in _image_columns(orbitals)))
    needed = {device: count for device, count in parts.items() if device != home}
    for device in builders:
        if device != home:
            needed[device] = needed.get(device, 0) + tile
    needed[home] = block + images + expansions + max(
        unfold, block + tile + received, block + fold + parts.get(home, 0)
    )
    return needed


def _device_memory(device: int) -> tuple[int, int]:
    """``(available, total)`` bytes of ``device``: what the driver has free and the free blocks of CuPy's pool."""

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    with cp.cuda.Device(int(device)):
        free, total = cp.cuda.runtime.memGetInfo()
        return int(free) + int(cp.get_default_memory_pool().free_bytes()), int(total)


def pooled_exchange_fits(orbitals: ChannelOrbitals, solvers, devices, *, columns: str = "all") -> bool:
    """Whether the pooled block of ``orbitals`` and its build fit what every device has free now.

    :func:`pooled_exchange_bytes` and :data:`POOL_MEMORY_MARGIN` of the device against the driver's free bytes and
    the free blocks of CuPy's pool.  The block lands on one device whatever the sectors' placement, so a large cell
    whose sectors fit their devices may not fit it: :func:`apply_device_exchange` then forms ``W`` with the tiles of
    the sectors (``W_G`` and the tile work only, where the sectors are).
    """

    for device, count in sorted(pooled_exchange_bytes(orbitals, solvers, devices, columns=columns).items()):
        available, total = _device_memory(device)
        if count + POOL_MEMORY_MARGIN * float(total) > float(available):
            return False
    return True


def _pooled_orbitals(cp, orbitals: ChannelOrbitals, device: int) -> ChannelOrbitals:
    """The orbitals of every sector unfolded into one full-grid block on ``device`` (columns in state order)."""

    count = int(orbitals.state_count)
    images = None
    with cp.cuda.Device(int(device)):
        full = cp.zeros((int(orbitals.full_size), count), dtype=cp.float64, order="F")
        for sector in orbitals.sectors:
            if not sector.local.size:
                continue
            block = sector.full_columns(cp, np.arange(sector.local.size, dtype=np.int64))
            full[:, cp.asarray(sector.states)] = block
            del block
        # Weighted sectors: the coset images of their occupied states, unfolded through the row maps of the cosets.
        columns = _image_columns(orbitals)
        width = int(sum(int(positions.size) for _number, positions in columns))
        states = None
        if width:
            images = cp.empty((int(orbitals.full_size), width), dtype=cp.float64, order="F")
            start = 0
            for number, positions in columns:
                block = orbitals.images[number].full_columns(cp, positions)
                images[:, start : start + positions.size] = block
                start += int(positions.size)
                del block
            states = np.concatenate(
                [np.asarray(orbitals.images[number].states[positions], dtype=np.int64) for number, positions in columns]
            )
            # the images of each state on as few columns as they span (compressed_images)
            images, states = compressed_images(cp, images, states)
        cp.cuda.get_current_stream().synchronize()
    return _whole_channel(orbitals, device, full, images, states)


def _apply_pooled_exchange(
    orbitals: ChannelOrbitals,
    solvers,
    devices: Sequence[int],
    *,
    columns: str,
    known: DeviceExchangeApplication | None,
) -> DeviceExchangeApplication:
    """:func:`apply_device_exchange` of sector orbitals through one full-grid block (``PARSEC_CUPY_EXCHANGE_POOL``).

    ``U_G`` is orthonormal and ``V_x`` maps every sector into itself, so ``W_G = U_G^T W`` of the full-grid ``W``
    of the unfolded orbitals is the sector's part, and ``E_x`` is that of the full grid.  The full-grid build is
    the one of an input without sectors (its tiles of ``Exx_Batch_Size`` columns, its devices: one where the build
    is small, ``small_build``).  An application of the occupied columns keeps the full-grid one, which a later
    build of every column completes and consumes (as the tile path consumes ``known``: the full-grid ``W``, the
    unfolded orbitals and the folded parts of the occupied columns are freed, ``known.pooled`` is ``None`` after
    it); an application of every column drops it.
    """

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    started = perf_counter()
    if known is not None:
        inner_known = known.pooled
        pooled = inner_known.orbitals
        # Consumed: the folded parts of the occupied build are not read (the full-grid W is completed and folded
        # again), so they go before the build.
        known.applied[:] = [None] * len(known.applied)
        known.pooled = None
    else:
        inner_known = None
        pooled = _pooled_orbitals(cp, orbitals, int(orbitals.sectors[0].device))
    devices = _pooled_devices(orbitals, solvers, devices, columns, known=inner_known)
    inner = apply_device_exchange(pooled, solvers, devices, columns=columns, known=inner_known)
    whole = inner.applied[0]
    applied = []
    with cp.cuda.Device(int(whole.device.id)):
        for sector in orbitals.sectors:
            part = sector.expansion.fold(cp, whole[:, cp.asarray(sector.states)])
            cp.cuda.get_current_stream().synchronize()
            if int(part.device.id) != int(sector.device):
                with cp.cuda.Device(int(sector.device)):
                    moved = cp.empty(part.shape, dtype=cp.float64, order="F")
                    moved.data.copy_from_device(part.data, part.nbytes)
                part = moved
            applied.append(part)
    del whole
    keep = columns == "occupied"
    result = DeviceExchangeApplication(
        orbitals=orbitals,
        applied=applied,
        columns=inner.columns,
        occupied=inner.occupied,
        energy=float(inner.energy),
        pair_solves=int(inner.pair_solves),
        poisson_seconds=float(inner.poisson_seconds),
        seconds=float(perf_counter() - started + (0.0 if known is None else known.seconds)),
        pooled=inner if keep else None,
    )
    if not keep:
        # The full-grid W (inner.applied is known.pooled.applied where it completed one) and the unfolded orbitals
        # (and the unfolded coset images of weighted sectors).
        inner.applied[:] = [None] * len(inner.applied)
        for sector in pooled.all_sources():
            sector.vectors = None
    return result


# ---------------------------------------------------------------------------
# ACE.
# ---------------------------------------------------------------------------


@dataclass
class DeviceCompressedExchange:
    """``a_x V_ACE = -a_x xi xi^T`` of one channel, ``xi_G`` per sector.

    ``projectors[representation]`` is ``xi_G`` on the sector's device
    (``None`` for the full grid key).  ``rank`` counts every column,
    ``energy`` is ``E_x`` of the orbitals it was built from (Ry, unscaled).
    """

    projectors: dict
    fraction: float
    energy: float
    spin_weight: float
    asymmetry: float
    pair_solves: int
    seconds: float
    rank: int = 0
    released: bool = False

    def release(self) -> None:
        """Free the device memory of ``xi``; the scalars stay."""

        self.projectors = {}
        self.released = True

    def band_energy(self, orbitals: ChannelOrbitals, *, scaled: bool = True) -> float:
        """``w sum_i f_i <q_i|a_x V_ACE|q_i>`` of ``orbitals`` (Ry).

        ``scaled=False`` without ``a_x``: ``2 E_x(P, P0)`` of the orbitals
        ``P`` with this operator of ``P0``.
        """

        from ..backends.cupy import require_cupy

        if self.released:
            raise RuntimeError("the compressed exchange operator was released")
        cp, _ = require_cupy()
        factor = -(self.fraction if scaled else 1.0)
        total = 0.0
        partner = orbitals.partner_occupations()
        for sector in orbitals.sectors:
            xi = self.projectors.get(sector.representation)
            if xi is None:
                continue
            weights = orbitals.occupations[sector.states]
            occupied = np.flatnonzero(partner[sector.states] > exchange_occupation_threshold())
            if not occupied.size:
                continue
            with cp.cuda.Device(int(xi.device.id)):
                overlaps = sector.products(cp, occupied, xi)
                values = cp.sum(overlaps * overlaps, axis=1)
                total += float(cp.asnumpy(values) @ weights[occupied])
        return float(self.spin_weight * factor * total)


def _right_solve_lower_transpose(cp, lower, block) -> None:
    """``block <- block L^-T`` in place (``block`` F-contiguous, rows x k)."""

    from cupy.cuda import device as cuda_device
    from cupy_backends.cuda.libs import cublas

    lower = cp.asfortranarray(lower)
    rows, count = int(block.shape[0]), int(block.shape[1])
    if not block.flags.f_contiguous:
        raise ValueError("the block of the triangular solve must be F-contiguous")
    if rows == 0 or count == 0:
        return
    handle = cuda_device.get_cublas_handle()
    one = np.array(1.0, dtype=np.float64)
    mode = cublas.getPointerMode(handle)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    try:
        cublas.dtrsm(
            handle,
            cublas.CUBLAS_SIDE_RIGHT,
            cublas.CUBLAS_FILL_MODE_LOWER,
            cublas.CUBLAS_OP_T,
            cublas.CUBLAS_DIAG_NON_UNIT,
            rows,
            count,
            one.ctypes.data,
            lower.data.ptr,
            count,
            block.data.ptr,
            rows,
        )
    finally:
        cublas.setPointerMode(handle, mode)


def compress_device_exchange(
    application: DeviceExchangeApplication, *, fraction: float = 1.0, sectors=None
) -> DeviceCompressedExchange:
    """``xi_G = W_G L_G^-T`` with ``M_G = -Psi_G^T W_G = L_G L_G^T`` per sector.

    ``W`` is overwritten by ``xi`` (the application is consumed).  ``M_G``
    is symmetrized; its asymmetry ``max|M - M^T| / max|M|`` over the sectors
    is reported.  ``sectors`` limits the compression to those indices of
    ``application.orbitals.sectors`` (the sectors an MPI rank owns); the
    rank counts their columns only.
    """

    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    orbitals = application.orbitals
    # The ACE of chosen columns per sector (the interpolated exchange, PARSEC_FOCK_ISDF_ACE: the occupied states and
    # the lowest empty ones); None: every orbital of the block.
    subsets = getattr(application, "ace_positions", None)
    if subsets is None and len(application.columns) != orbitals.state_count:
        raise ValueError("ACE needs V_x applied to every orbital of the block")
    started = perf_counter()
    projectors: dict = {}
    asymmetry = 0.0
    rank = 0
    for index, sector in enumerate(orbitals.sectors):
        if sectors is not None and index not in sectors:
            continue
        applied = application.applied[index]
        positions = np.arange(sector.local.size)
        subset = None if subsets is None else subsets.get(index)
        with cp.cuda.Device(sector.device):
            if subset is not None and subset.size < sector.local.size:
                if not subset.size:
                    application.applied[index] = None
                    continue
                positions = np.asarray(subset, dtype=np.int64)
                if int(applied.shape[1]) != int(positions.size):
                    # (the interpolated exchange cuts its W to these columns already: exchange_isdf.consistent_columns)
                    applied = cp.asfortranarray(applied[:, cp.asarray(positions)])
            overlap = -sector.products(cp, positions, applied)
            scale = float(cp.abs(overlap).max()) if overlap.size else 0.0
            if scale > 0.0:
                asymmetry = max(asymmetry, float(cp.abs(overlap - overlap.T).max()) / scale)
            overlap = 0.5 * (overlap + overlap.T)
            try:
                lower = cp.linalg.cholesky(overlap)
            except Exception as error:  # cuSOLVER reports through LinAlgError or NaN
                raise np.linalg.LinAlgError(
                    "the exchange matrix M = -Psi^T V_x Psi of a symmetry sector is not "
                    "positive definite; ACE needs orbitals that overlap the occupied ones"
                ) from error
            from ..backends.device_checks import all_finite

            if not all_finite(lower):
                raise np.linalg.LinAlgError(
                    "the exchange matrix M = -Psi^T V_x Psi of a symmetry sector is not "
                    "positive definite; ACE needs orbitals that overlap the occupied ones"
                )
            if not applied.flags.f_contiguous:
                applied = cp.asfortranarray(applied)
            _right_solve_lower_transpose(cp, lower, applied)
            cp.cuda.get_current_stream().synchronize()
        projectors[sector.representation] = applied
        application.applied[index] = None
        rank += int(positions.size)
    return DeviceCompressedExchange(
        projectors=projectors,
        fraction=float(fraction),
        energy=float(application.energy),
        spin_weight=float(orbitals.spin_weight),
        asymmetry=float(asymmetry),
        pair_solves=int(application.pair_solves),
        seconds=float(application.seconds + perf_counter() - started),
        rank=rank,
    )


__all__ = [
    "ChannelOrbitals",
    "DeviceCompressedExchange",
    "DeviceExchangeApplication",
    "DevicePairSolvers",
    "ImageExpansion",
    "OrbitalSector",
    "SectorExpansion",
    "WEIGHTED_HYBRID_SWITCH",
    "WeightedExchange",
    "apply_device_exchange",
    "channel_orbitals",
    "compress_device_exchange",
    "estimated_box_points",
    "planned_exchange_bytes",
    "require_exchange_memory",
    "weighted_hybrid_enabled",
]
