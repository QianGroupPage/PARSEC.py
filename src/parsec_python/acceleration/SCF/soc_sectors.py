"""Double-group sectors and Kramers pairs of the self-consistent spin-orbit loop of a cluster.

``PARSEC_SOC_SECTORS`` (``auto`` by default since 2026-11-21, ``off`` before; ``kramers``, ``on``, ``fourfold``;
``auto`` is ``kramers`` from :data:`MINIMUM_ENTRIES` on, and ``fourfold`` from :data:`FOURFOLD_MINIMUM_ENTRIES` on for
clusters of :data:`FOURFOLD_MINIMUM_STATES` states or more, or where the Kramers sector would not fit the device,
under ``PARSEC_SOC_AUTO_FOURFOLD=auto``, the default since 2026-11-28, :func:`resolve_soc_sectors`).  PARSEC 1.5
drops to the identity with spin-orbit coupling, and so does the accelerated spinor loop of :mod:`.self_consistent_soc`
under ``off``: it filters ``N_e + 6`` complex spinors of ``2 n`` rows.  With it, the loop solves the sectors of the
double group of the cluster that hold one state of every Kramers pair:

* **The Kramers sector** (``kramers`` and ``on``).  The point group of the atoms on the grid is the subgroup of the
  reflections and two-fold rotations along the axes
  (:class:`~parsec_python.acceleration.Symmetry.axis_reflection.AxisReflectionReduction`).  A two-fold rotation or a
  mirror ``g`` with its axis along ``a`` acts on spinors as ``-i sigma_a`` times its spatial map, so ``g^2 = -1`` and
  its eigenvalues are ``+/- i``.  Time reversal ``T = -i sigma_y K`` commutes with ``g`` and sends the ``+i`` sector to
  the ``-i`` one, so the ``+i`` sector holds exactly one state of every Kramers pair: half the states on half the rows
  (``n`` complex).  In it the component along the spin state ``|+a>`` is odd under the spatial ``g`` and the one along
  ``|-a>`` even.  ``g`` is taken along ``z`` where the group has one (``C2z`` or ``sigma_z``), else along ``x`` or
  ``y``.
* **Real arithmetic.**  When ``g`` lies along ``z`` and the group also holds an operation ``h`` along ``x`` or ``y``
  (a two-fold rotation or a mirror), ``A = T h`` is antiunitary with ``A^2 = +1`` and maps the sector onto itself
  (``h`` anticommutes with ``g`` in the double group), so the sector has a real basis: the operator restricted to it
  is a real symmetric matrix of ``n`` rows.  The basis is made of the real symmetry functions of the scalar group
  ``<g, h>`` (two characters per spin component) times a phase per block, so the kinetic term, the local potential
  and the Kleinman-Bylander projectors stay block diagonal and as sparse as on the whole grid; only the spin-orbit
  projectors couple the blocks.  Without such an ``h`` the sector is complex with ``n`` rows.
* **Parity** (``on``).  Inversion is spin-blind and commutes with every operation, so a cluster with a centre of
  inversion splits the sector further into its even and odd halves, two independent problems of about ``n / 2``
  rows.  The number of pairs each one solves is first set by its share of the rows (with a margin); when every
  state a parity solved lies among the lowest pairs of both, it may miss some, so its count grows and it is solved
  again.
* Clusters without a two-fold rotation or mirror (``Ci``, ``C1``) keep the whole grid: the run says so in a note
  and takes the former route.

Every reduced state stands for a Kramers pair: its eigenvalue enters the occupations twice, as the two states of
the whole-grid route, and its density counts with the occupations of both (the partner ``T psi`` has the same
density point by point).  The Hartree and exchange-correlation potentials, the mixing and the energies stay those of
the reference loop on the whole grid; the final spinors come back to the host as the ``N`` states of the whole-grid
route (each reduced state and its partner).

The folded matrices are ``S^T K S`` (kinetic), ``S^T P`` (projectors) and ``P_so^H S`` (spin-orbit projectors) of
the sparse symmetry functions ``S`` of every block, built once with SciPy and uploaded once; an SCF iteration
uploads only the local potential of the sector (the orbit averages of the potential).  With
``PARSEC_SYMMETRY_ATOM_TOLERANCE`` above its default the atoms may be off their symmetric places by that much; the
sectors then solve the operator projected on them (the orbit averages of the potential, the projectors of every
atom folded), which differs from that of the input by about that distance.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from typing import Any

import numpy as np
import scipy.sparse as sp

SWITCH = "PARSEC_SOC_SECTORS"
_SETTINGS = ("off", "auto", "kramers", "on", "fourfold")
#: The value where none is named (since 2026-11-21; ``off`` before): :func:`resolve_soc_sectors`.
DEFAULT = "auto"
#: The smallest whole-grid spinor basis, ``2 n`` rows times the states and the buffer of the filter (complex
#: entries), from which ``auto`` takes the Kramers sector (2^25).  Below it the kernels of the real-arithmetic sector,
#: compiled once on a machine (an empty CuPy kernel cache), cost more than the smaller solve saves on a first run.
#: One A100, every run a fresh process with an empty kernel cache, process wall seconds ``off`` -> ``kramers``
#: (entries): AuH 10.5 -> 13.2 (3.7e5), Au2 at h = 0.4 bohr 12.7 -> 17.7 (4.7e6), Au2 19.0 -> 20.5 (1.48e7), Au4
#: 19.8 -> 22.0 (1.80e7), H-Au-Au-H 23.0 -> 21.2 (2.04e7), Au6 27.1 -> 25.5 (3.38e7), Au13 28.6 -> 22.8 (3.76e7),
#: Au13 at h = 0.33 bohr 47.0 -> 26.7 (6.68e7), Au20 74.6 -> 29.1 (1.30e8); with a warm cache the sector is faster
#: at every size (README, ``PARSEC_SOC_SECTORS``).
MINIMUM_ENTRIES = 1 << 25
#: ``PARSEC_SOC_AUTO_FOURFOLD``: ``auto`` (the default since 2026-11-28, opt-in from 2026-11-22) lets
#: ``PARSEC_SOC_SECTORS=auto`` take ``fourfold`` from :data:`FOURFOLD_MINIMUM_ENTRIES` on where the spinor loop asks for
#: :data:`FOURFOLD_MINIMUM_STATES` states or more, and at any size from the floor of the Kramers sector on where the
#: estimate of its device memory (:func:`kramers_device_bytes`) exceeds :data:`FOURFOLD_MEMORY_FRACTION` of the device;
#: ``off`` keeps ``kramers`` at every size, the default before.  On clusters with few states the two sectors' own
#: Lanczos bounds and Rayleigh-Ritz problems cost more per iteration than they save (Au4 D2d, Au6 Oh).
FOURFOLD_SWITCH = "PARSEC_SOC_AUTO_FOURFOLD"
#: The value of :data:`FOURFOLD_SWITCH` where none is named (since 2026-11-28; ``off`` before).
FOURFOLD_DEFAULT = "auto"
#: Under ``PARSEC_SOC_AUTO_FOURFOLD=auto`` the speed rule of ``fourfold`` (with :data:`FOURFOLD_MINIMUM_ENTRIES`):
#: the states of the spinor loop (``States_Num``, or the electrons and six).  One A100, fresh processes with empty
#: kernel caches, SCF seconds ``kramers`` -> ``fourfold`` (2026-11-28): faster from 132 states on (Au13 160, Ag13 160,
#: Ge29 132, Au20 236, Ge35 160, Ag38 460, Au38 460, Ge47 210, Au20 at h = 0.3 bohr 236, Ag55 and Au55 640: 3 to 36 %),
#: slower below (Au4 D2d at 56 states 13 and 20 %, Au6 Oh at 80 states 2 %).
FOURFOLD_MINIMUM_STATES = 128
#: The share of the device's memory above which the estimated peak of the Kramers sector takes ``fourfold`` under
#: ``PARSEC_SOC_AUTO_FOURFOLD=auto`` at any size (:func:`kramers_device_bytes`; the peak of ``fourfold`` was 3 to 26 %
#: lower on the clusters measured).
FOURFOLD_MEMORY_FRACTION = 0.75
#: The smallest whole-grid spinor basis (complex entries, as :data:`MINIMUM_ENTRIES`) from which
#: ``PARSEC_SOC_AUTO_FOURFOLD=auto`` splits the Kramers sector by a four-fold operation about z (2^26).  One A100,
#: fresh processes, process wall seconds ``kramers`` -> ``fourfold``, first runs with an empty kernel cache (warm in
#: brackets), entries.  Faster: Ag13 at h = 0.30 bohr 27.3 -> 26.2 (11.8 -> 10.5, the same iterations), 8.90e7; Ge29
#: (Td) 28.0 -> 25.3 (15.0 -> 11.9, 23 -> 18 iterations), 8.86e7; Au20 27.6 -> 24.9 (15.0 -> 12.1, the same), 1.30e8;
#: Ge35 (Td) 41.7 -> 27.6 (28.6 -> 14.5, 45 -> 16), 1.38e8; Ag38 28.8 -> 25.8 (18.9 -> 15.8), 2.06e8; Au6 (Oh)
#: 28.5 -> 27.4 (12.7 -> 11.7, 22 -> 17 iterations, slower per iteration), 7.27e7.  Slower: Au4 (D2d, S4z, h = 0.26
#: bohr) in a sphere of 13.5 bohr 30.5 -> 30.8 (14.9 -> 15.5, 24 iterations both), 7.27e7, and of 15.5 bohr 36.6 ->
#: 38.9 (21.0 -> 23.4, 23 -> 30), 1.10e8.  Just below the floor Au13 at h = 0.33 bohr (6.68e7) was faster, 25.6 -> 24.6 (9.7 -> 9.2); the small
#: clusters further below slower, SCF seconds with a warm cache Au2 3.6 -> 4.8 (1.48e7), Au4 3.1 -> 4.3 (1.80e7),
#: Au13 3.4 -> 3.4-3.6 and Ag13 4.3 -> 4.6 (3.76e7), Ge4, Ge6 and Ge8 2.3-5.2 -> 4.4-6.2 (5e6 to 8e6) (README,
#: ``PARSEC_SOC_AUTO_FOURFOLD``).
FOURFOLD_MINIMUM_ENTRIES = 1 << 26

# Sign operations (x, y, z) -> (s_x x, s_y y, s_z z) of the axis-reflection group.
_C2Z = (-1, -1, 1)
_MZ = (1, 1, -1)
_INVERSION = (-1, -1, -1)
# Operations with their axis along x or y: C2x, C2y, sigma_x, sigma_y.
_PERPENDICULAR = ((1, -1, -1), (-1, 1, -1), (-1, 1, 1), (1, -1, 1))
# The choices of g in order: along z, then along x, then along y.
_FIRST = (_C2Z, _MZ, (1, -1, -1), (-1, 1, 1), (-1, 1, -1), (1, -1, 1))
_ROOT_HALF = 2.0 ** -0.5
# Four-fold operations about z (``fourfold``): the matrix ``R`` of ``r -> R r`` and the name.  Both square to C2z and
# turn a spinor as the rotation by +pi/2 about z, ``diag(exp(-i pi/4), exp(+i pi/4))`` (S4z is the inversion, which
# turns no spin, times that rotation).
_FOUR_FOLD = (
    (((0, -1, 0), (1, 0, 0), (0, 0, 1)), "C4z"),
    (((0, 1, 0), (-1, 0, 0), (0, 0, -1)), "S4z"),
)
_EIGHTH = complex(np.exp(0.25j * np.pi))
# |+a>, |-a> (eigenstates of sigma_a with +1, -1) as (up, down) amplitudes, per axis a.
_SPIN_STATES = {
    0: ((_ROOT_HALF + 0j, _ROOT_HALF + 0j), (_ROOT_HALF + 0j, -_ROOT_HALF + 0j)),
    1: ((_ROOT_HALF + 0j, 1j * _ROOT_HALF), (_ROOT_HALF + 0j, -1j * _ROOT_HALF)),
    2: ((1.0 + 0j, 0j), (0j, 1.0 + 0j)),
}
_NAMES = {
    (1, 1, 1): "E",
    (-1, -1, 1): "C2z",
    (-1, 1, -1): "C2y",
    (1, -1, -1): "C2x",
    (1, 1, -1): "sigma_z",
    (1, -1, 1): "sigma_y",
    (-1, 1, 1): "sigma_x",
    (-1, -1, -1): "i",
}


def soc_sectors_setting() -> str:
    """``PARSEC_SOC_SECTORS``: ``auto`` (the default since 2026-11-21: ``kramers`` from :data:`MINIMUM_ENTRIES` on,
    and under ``PARSEC_SOC_AUTO_FOURFOLD=auto``, its default since 2026-11-28, ``fourfold`` from
    :data:`FOURFOLD_MINIMUM_ENTRIES` on for a loop of :data:`FOURFOLD_MINIMUM_STATES` states or more, and wherever
    the estimated peak of the Kramers sector, :func:`kramers_device_bytes`, exceeds :data:`FOURFOLD_MEMORY_FRACTION`
    of the memory of the device; :func:`resolve_soc_sectors`), ``off``
    (the whole grid, the default before), ``kramers`` (the ``+i`` sector of a two-fold operation at every size: one
    state per Kramers pair), ``on`` (that sector split by inversion parity where the cluster has a centre of
    inversion) or ``fourfold`` (since 2026-11-22, at every size: the real sector of C2z split by the eigenvalues of a
    four-fold rotation or rotoinversion about z where the cluster has one, :func:`_four_fold_splits`; ``kramers``
    otherwise).  A cluster without a two-fold rotation or mirror keeps the
    whole grid with a note.  Another value is an error before the SCF."""

    text = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be one of {', '.join(_SETTINGS)}, not {text!r}")
    return text


def soc_auto_fourfold_setting() -> str:
    """``PARSEC_SOC_AUTO_FOURFOLD``: ``auto`` (the default since 2026-11-28, opt-in from 2026-11-22:
    ``PARSEC_SOC_SECTORS=auto`` takes ``fourfold`` where the whole-grid spinor basis reaches
    :data:`FOURFOLD_MINIMUM_ENTRIES` and the loop asks for :data:`FOURFOLD_MINIMUM_STATES` states or more, or where the
    Kramers sector would not fit the device, :data:`FOURFOLD_SWITCH`) or ``off`` (``kramers`` at every size above
    :data:`MINIMUM_ENTRIES`, the default before).  Another value is an error before the SCF."""

    text = os.environ.get(FOURFOLD_SWITCH, FOURFOLD_DEFAULT).strip().lower() or FOURFOLD_DEFAULT
    if text not in ("auto", "off"):
        raise ValueError(f"{FOURFOLD_SWITCH} must be auto or off, not {text!r}")
    return text


def kramers_device_bytes(system) -> float:
    """The estimated peak device memory of the Kramers sector loop of ``system`` (bytes): 1.14 GiB and, per point of
    the grid, 7.2 kB and 22 bytes per state of the spinor loop, fitted to the peaks of 15 clusters of Au, Ag and Ge on
    one A100 (2026-11-28: 4 to 640 states, 2e5 to 9e5 points; within -12 to +16 % of each)."""

    from parsec_python.SCF.self_consistent_soc import _number_of_states

    points = float(system.grid.size)
    states = float(_number_of_states(system))
    return 1.14 * 2.0 ** 30 + points * (7.2e3 + 22.0 * states)


def _device_total_bytes() -> float | None:
    """The memory of the current CUDA device (bytes), ``None`` without CuPy or a device."""

    try:
        import cupy as cp

        return float(cp.cuda.Device().mem_info[1])
    except Exception:  # noqa: BLE001 - no device: no estimate
        return None


def whole_grid_spinor_entries(system) -> int:
    """The complex entries of the whole-grid spinor basis of ``system``: ``2 n`` rows times the states the spinor
    loop asks for and the buffer of its filter (``SCF/self_consistent_soc._number_of_states``)."""

    from parsec_python.SCF.self_consistent_soc import _number_of_states

    states = int(_number_of_states(system)) + int(system.input.eigensolver.subspace_buffer)
    return 2 * int(system.grid.size) * states


def resolve_soc_sectors(setting: str, system, *, forced: bool = False) -> tuple[str, str]:
    """The route of ``setting`` for ``system``: ``(route, reason)`` with ``route`` ``off``, ``kramers``, ``on`` or
    ``fourfold``.

    ``auto`` takes ``kramers`` where the whole-grid spinor basis (:func:`whole_grid_spinor_entries`) reaches
    :data:`MINIMUM_ENTRIES`, or where ``--symmetry on`` asks for a reduction (``forced``), and ``off`` below it with
    the ``reason`` of the note.  Under ``PARSEC_SOC_AUTO_FOURFOLD=auto`` (the default since 2026-11-28) it takes
    ``fourfold`` instead from :data:`FOURFOLD_MINIMUM_ENTRIES` on where the loop asks for
    :data:`FOURFOLD_MINIMUM_STATES` states or more, and wherever it would take ``kramers`` if the estimated peak of that
    loop (:func:`kramers_device_bytes`) exceeds :data:`FOURFOLD_MEMORY_FRACTION` of the memory of the device (the
    detection of the plan takes ``kramers`` where the cluster has no four-fold operation about z or its sector is
    complex).  Every other value is its own route (``reason`` empty).  The decision reads the grid, the input and the
    memory of the device, the same in every process of a node.
    """

    if setting != "auto":
        return setting, ""
    entries = whole_grid_spinor_entries(system)
    kramers = forced or entries >= MINIMUM_ENTRIES
    if soc_auto_fourfold_setting() == "auto":
        from parsec_python.SCF.self_consistent_soc import _number_of_states

        if entries >= FOURFOLD_MINIMUM_ENTRIES and int(_number_of_states(system)) >= FOURFOLD_MINIMUM_STATES:
            return "fourfold", ""
        if kramers:
            total = _device_total_bytes()
            if total is not None and kramers_device_bytes(system) > FOURFOLD_MEMORY_FRACTION * total:
                return "fourfold", ""
    if kramers:
        return "kramers", ""
    return "off", (
        f"the whole-grid spinor basis ({entries} complex entries: 2 x {int(system.grid.size)} rows x states and "
        f"buffer) is below the floor of auto ({MINIMUM_ENTRIES}), where the kernels of the sector compiled on a first "
        "run cost more than it saves; PARSEC_SOC_SECTORS=kramers takes it at every size"
    )


def _spin_axis(signs: tuple[int, ...]) -> int | None:
    """The axis of the spin rotation of a sign operation: a two-fold rotation turns about its +1 axis, a mirror is
    the inversion (spin-blind) times the rotation about its -1 axis; ``E`` and ``i`` turn no spin."""

    minus = [axis for axis, value in enumerate(signs) if value < 0]
    if len(minus) == 2:
        return 3 - sum(minus)
    if len(minus) == 1:
        return minus[0]
    return None


def _phase(spin: int, character: int, axis: int | None) -> complex:
    """The phase ``c`` of the block (spin, character of ``h``) that makes ``c f`` (``f`` real) real under
    ``A = T h``: ``c^2 = -i chi`` (upper) or ``i chi`` (lower) for ``h`` about ``x``, ``c^2 = -chi`` about ``y``."""

    if axis is None:
        return 1.0 + 0.0j
    if axis == 0:
        square = (-1j if spin == 0 else 1j) * character
    else:
        square = -float(character) + 0.0j
    return complex(np.sqrt(complex(square)))


@dataclasses.dataclass
class SectorBlock:
    """One block of the reduced basis: the real symmetry functions ``basis`` (``n x size``, orthonormal columns) of
    one character of the scalar group times the spin state ``spinor`` (the up and down amplitudes of ``|+a>`` or
    ``|-a>`` along the axis ``a`` of ``g``: ``spin`` 0 or 1) and ``phase``; ``sector`` is its parity sector."""

    spin: int
    spinor: tuple[complex, complex]
    characters: tuple[int, ...]
    phase: complex
    basis: sp.csr_matrix
    sector: int

    @property
    def size(self) -> int:
        return int(self.basis.shape[1])


@dataclasses.dataclass
class SpinorSectorPlan:
    """The reduced bases of the sectors (see the module docstring).

    ``real``: an ``h`` exists and the reduced operators are real symmetric.  ``generators`` names ``g`` (and ``h``,
    and ``i`` with parity sectors), ``group`` the operations the atoms and the grid keep, ``parities`` the inversion
    parity of every sector (``(None,)`` for one sector).
    """

    grid_size: int
    blocks: tuple[SectorBlock, ...]
    real: bool
    generators: tuple[str, ...]
    group: tuple[str, ...]
    parities: tuple[int | None, ...]
    # ``fourfold``: the sectors of a four-fold operation as ``(parity sector, C)``: their columns are the real
    # combinations ``C`` (sparse, columns orthonormal) of the columns of the blocks of that parity sector; the name of
    # the operation; ``None``: no such split
    splits: tuple | None = None
    split_name: str = ""
    # the folded parts of the blocks the splits combine, kept for the sectors of one set of operators
    _fold_cache: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    # the parts of the blocks that do not depend on the atoms (the kinetic term of one Laplacian, the orbit averages,
    # the unfold), kept for the structures of an ionic loop that reuse the plan (:func:`detect_sector_plan`'s cache)
    _static_cache: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)

    @property
    def sector_count(self) -> int:
        return len(self.splits) if self.splits else len(self.parities)

    def sector_blocks(self, sector: int) -> tuple[SectorBlock, ...]:
        if self.splits:
            sector = int(self.splits[sector][0])
        return tuple(block for block in self.blocks if block.sector == sector)

    def sector_dimension(self, sector: int) -> int:
        if self.splits:
            return int(self.splits[sector][1].shape[1])
        return sum(block.size for block in self.sector_blocks(sector))

    @property
    def dimension(self) -> int:
        return sum(block.size for block in self.blocks)

    def description(self) -> str:
        arithmetic = "real" if self.real else "complex"
        text = f"group {{{', '.join(self.group)}}}; sector +i of {self.generators[0]}"
        if self.real:
            text += f" made real by T {self.generators[1]}"
        if self.splits:
            sizes = " and ".join(
                f"{self.sector_dimension(index)} ("
                + ("" if self.parities[base] is None else ("even, " if self.parities[base] > 0 else "odd, "))
                + f"{'+' if index % 2 == 0 else '-'}exp(i pi/4))"
                for index, (base, _) in enumerate(self.splits)
            )
            text += (
                (", split by the parity of i" if len(self.parities) > 1 else "")
                + f", split by the eigenvalues of {self.split_name}: {sizes} {arithmetic} rows"
            )
        elif self.sector_count > 1:
            sizes = " and ".join(
                f"{self.sector_dimension(index)} ({'even' if parity > 0 else 'odd'})"
                for index, parity in enumerate(self.parities)
            )
            text += f", split by the parity of i: {sizes} {arithmetic} rows"
        else:
            text += f": {self.dimension} {arithmetic} rows"
        return text + (
            f" for one state of each Kramers pair (whole grid: {2 * self.grid_size} complex rows for both)"
        )


def _character_basis(maps, characters, representatives: np.ndarray, size: int) -> sp.csr_matrix:
    """Orthonormal real functions ``sum_g chi(g) e_(g r)`` of the orbits of ``representatives``; the orbits whose
    stabilizer has a character -1 give zero and are left out."""

    count = int(representatives.size)
    rows = np.concatenate([np.asarray(mapping)[representatives] for mapping in maps])
    columns = np.tile(np.arange(count, dtype=np.int64), len(maps))
    data = np.repeat(np.asarray(characters, dtype=np.float64), count)
    matrix = sp.csr_matrix((data, (rows, columns)), shape=(size, count))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    norms = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel()
    keep = np.flatnonzero(norms > 0.5)
    matrix = matrix.tocsc()[:, keep] @ sp.diags(1.0 / np.sqrt(norms[keep]))
    matrix = sp.csr_matrix(matrix)
    matrix.sort_indices()
    return matrix


@dataclasses.dataclass(frozen=True)
class _SectorGenerators:
    """The operations of a sector route: ``group`` (names of the operations the atoms and the grid keep), ``g``,
    the real-making ``h`` (or ``None``) and whether the parity of ``i`` splits the sector; ``g`` is ``None`` with
    ``reason`` for a cluster without a two-fold rotation or mirror."""

    group: tuple[str, ...]
    first: tuple[int, ...] | None
    second: tuple[int, ...] | None
    inversion: bool
    reason: str
    # ``fourfold``: the four-fold operation about z that splits the real sector of C2z, ``(matrix, name)``
    four_fold: tuple | None = None

    def describe(self) -> str:
        """The generators in words (the ``orbital_symmetry`` line of the report)."""
        text = f"sector +i of {_NAMES[self.first]}"
        if self.second is not None:
            text += f" made real by T {_NAMES[self.second]}"
        if self.inversion:
            text += ", split by the parity of i"
        if self.four_fold is not None:
            text += f", split by the eigenvalues of {self.four_fold[1]}"
        return text + f" in the double group of {{{', '.join(self.group)}}}"


def _four_fold_operation(grid, atoms, tolerance: float):
    """The first operation of :data:`_FOUR_FOLD` that maps the atoms (within ``tolerance``) and the grid points onto
    themselves, as ``(matrix, name, row map)`` (``map[i]``: the row of ``R r_i``), or ``None``."""

    from ..Symmetry.axis_reflection import _atoms_are_invariant_operation, _grid_row_mapping_operation

    for matrix, name in _FOUR_FOLD:
        operation = np.asarray(matrix, dtype=np.int8)
        if not _atoms_are_invariant_operation(atoms, operation, tolerance):
            continue
        mapping = _grid_row_mapping_operation(grid, operation, 1.0e-10)
        if mapping is not None:
            return matrix, name, np.asarray(mapping, dtype=np.int64)
    return None


def _sector_generators(
    grid, atoms, *, parity: bool, atom_tolerance: float | None, fourfold: bool = False
) -> _SectorGenerators:
    """The group of the atoms on the grid and the operations :func:`detect_sector_plan` builds the sectors of
    (with ``fourfold`` the four-fold operation about z that splits a real sector of C2z, where there is one)."""

    from ..Symmetry.axis_reflection import AxisReflectionReduction, symmetry_atom_tolerance

    tolerance = symmetry_atom_tolerance() if atom_tolerance is None else float(atom_tolerance)
    reduction = AxisReflectionReduction.detect(grid, atoms, atom_tolerance=tolerance)
    present = [tuple(int(value) for value in row) for row in np.asarray(reduction.signs)]
    group = tuple(_NAMES[signs] for signs in sorted(present, key=lambda s: list(_NAMES).index(s)))
    # g: along z if the group has such an operation (an h along x or y may then make the sector real), else along
    # x or y (then no operation is perpendicular to it: the product would lie along z).
    first = next((signs for signs in _FIRST if signs in present), None)
    if first is None:
        return _SectorGenerators(
            group=group,
            first=None,
            second=None,
            inversion=False,
            reason=f"the group {{{', '.join(group)}}} of the cluster on the grid has no two-fold rotation or mirror",
        )
    second = None
    if _spin_axis(first) == 2:
        second = next((signs for signs in _PERPENDICULAR if signs in present), None)
    four_fold = None
    if fourfold and first == _C2Z and second is not None:
        # (a real sector of C2z: the four-fold operation squares to it and T h inverts it, so its two eigenspaces
        # in the sector are real, _four_fold_splits)
        found = _four_fold_operation(grid, atoms, tolerance)
        four_fold = None if found is None else found[:2]
    return _SectorGenerators(
        group=group,
        first=first,
        second=second,
        inversion=bool(parity and _INVERSION in present),
        reason="",
        four_fold=four_fold,
    )


def soc_orbital_symmetry(grid, atoms, setting: str, *, atom_tolerance: float | None = None) -> tuple[str, str]:
    """What the report says of the orbitals of a run with ``PARSEC_SOC_SECTORS=setting`` (``kramers``, ``on`` or
    ``fourfold``) whose input allows symmetry, and the reason the spinors stay on the whole grid (``""`` where the
    sectors are used).  It finds the group as :func:`detect_sector_plan` does, without building the bases."""

    generators = _sector_generators(
        grid, atoms, parity=setting == "on", atom_tolerance=atom_tolerance, fourfold=setting == "fourfold"
    )
    if generators.first is None:
        return f"full grid ({SWITCH}={setting}: {generators.reason})", generators.reason
    return (
        f"spin-orbit double-group {generators.describe()}, one state per Kramers pair ({SWITCH}={setting})",
        "",
    )


def detect_sector_plan(
    grid,
    atoms,
    *,
    parity: bool = True,
    atom_tolerance: float | None = None,
    fourfold: bool = False,
    cache: dict | None = None,
) -> tuple[SpinorSectorPlan | None, str]:
    """The reduced bases of a cluster (split by inversion parity with ``parity`` where the cluster has a centre of
    inversion; with ``fourfold`` instead by the eigenvalues of a four-fold operation about z where the sector is a
    real one of C2z, :func:`_four_fold_splits`), or ``None`` with the reason the whole grid stays.

    ``cache`` (a dict the caller keeps, the structures of an ionic loop): the bases depend on the grid and the
    operations alone, so a structure whose atoms keep the operations of a plan made before on the same grid takes that
    plan (the same bases, and the parts of its folds that do not depend on the atoms)."""

    chosen = _sector_generators(
        grid, atoms, parity=parity, atom_tolerance=atom_tolerance, fourfold=fourfold
    )
    if chosen.first is None:
        return None, chosen.reason
    key = (
        id(grid), chosen.group, chosen.first, chosen.second, chosen.inversion,
        None if chosen.four_fold is None else chosen.four_fold[1], bool(parity), bool(fourfold),
    )
    if cache is not None:
        kept = cache.get(key)
        if kept is not None and kept[0] is grid:
            return kept[1], ""
    plan, reason = _built_sector_plan(grid, atoms, chosen, atom_tolerance)
    if cache is not None and plan is not None:
        cache[key] = (grid, plan)
    return plan, reason


def _built_sector_plan(grid, atoms, chosen, atom_tolerance) -> tuple[SpinorSectorPlan | None, str]:
    """The plan of :func:`detect_sector_plan` for the operations ``chosen`` (:func:`_sector_generators`)."""

    from ..Symmetry.axis_reflection import _grid_row_mapping, _orbit_labels

    group = chosen.group
    first, second, inversion = chosen.first, chosen.second, chosen.inversion
    first_axis = _spin_axis(first)
    generators = [first] + ([second] if second is not None else []) + ([_INVERSION] if inversion else [])
    elements: list[tuple[tuple[int, ...], tuple[int, ...]]] = []  # (signs, exponents)
    for exponents in np.ndindex(*(2,) * len(generators)):
        signs = np.ones(3, dtype=np.int64)
        for generator, power in zip(generators, exponents):
            if power:
                signs = signs * np.asarray(generator)
        elements.append((tuple(int(value) for value in signs), tuple(int(value) for value in exponents)))
    maps = []
    for signs, _ in elements:
        mapping = _grid_row_mapping(grid, np.asarray(signs, dtype=np.int8), 1.0e-10)
        if mapping is None:  # the detector accepted it: cannot happen
            return None, f"the grid does not map onto itself under {_NAMES[signs]}"
        maps.append(np.asarray(mapping, dtype=np.int64))
    representatives, _, _ = _orbit_labels(maps)
    size = int(grid.size)
    axis = None if second is None else _spin_axis(second)
    spin_states = _SPIN_STATES[first_axis]
    parities: tuple[int | None, ...] = (1, -1) if inversion else (None,)
    blocks: list[SectorBlock] = []
    for sector, parity_character in enumerate(parities):
        for spin in (0, 1):
            # +i of -i sigma_a g: the component along |+a> is odd under g, the one along |-a> even.
            first_character = -1 if spin == 0 else 1
            for second_character in ((1, -1) if second is not None else (None,)):
                generator_characters = (
                    (first_character,)
                    + ((second_character,) if second_character is not None else ())
                    + ((parity_character,) if parity_character is not None else ())
                )
                characters = [
                    int(np.prod([chi if power else 1 for chi, power in zip(generator_characters, exponents)]))
                    for _, exponents in elements
                ]
                basis = _character_basis(maps, characters, representatives, size)
                phase = _phase(spin, second_character if second_character is not None else 1, axis)
                blocks.append(
                    SectorBlock(
                        spin=spin,
                        spinor=spin_states[spin],
                        characters=generator_characters,
                        phase=phase,
                        basis=basis,
                        sector=sector,
                    )
                )
    plan = SpinorSectorPlan(
        grid_size=size,
        blocks=tuple(blocks),
        real=second is not None,
        generators=tuple(_NAMES[signs] for signs in generators),
        group=group,
        parities=parities,
    )
    if plan.dimension != size:
        raise RuntimeError(f"the spinor sectors have {plan.dimension} rows, not the {size} of half the spinor space")
    if any(plan.sector_dimension(index) == 0 for index in range(plan.sector_count)):
        raise RuntimeError("a parity sector of the spinors is empty")
    if chosen.four_fold is not None:
        from ..Symmetry.axis_reflection import symmetry_atom_tolerance

        tolerance = symmetry_atom_tolerance() if atom_tolerance is None else float(atom_tolerance)
        found = _four_fold_operation(grid, atoms, tolerance)
        splits = []
        for sector in range(len(parities)) if found is not None else ():
            pair = _four_fold_splits(plan, found[2], plan.sector_blocks(sector))
            if pair is None or any(int(split.shape[1]) == 0 for split in pair):
                splits = []
                break
            splits += [(sector, split) for split in pair]
        if splits:
            plan = dataclasses.replace(
                plan, splits=tuple(splits), split_name=found[1], generators=plan.generators + (found[1],)
            )
    return plan, ""


def _sector_unfold(plan: SpinorSectorPlan, blocks) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """The up and down components ``(n, rows)`` of the columns of ``blocks`` of ``plan``, complex."""

    size = plan.grid_size
    components = []
    for spin in (0, 1):
        pieces = []
        for block in blocks:
            amplitude = block.spinor[spin] * block.phase
            if amplitude != 0:
                pieces.append(block.basis * amplitude)
            else:
                pieces.append(sp.csr_matrix((size, block.size), dtype=np.complex128))
        components.append(sp.hstack(pieces, format="csr").astype(np.complex128))
    return components[0], components[1]


def _four_fold_splits(plan: SpinorSectorPlan, mapping: np.ndarray, blocks, tolerance: float = 1.0e-9):
    """The columns of the two eigenspaces of a four-fold operation ``Q`` about z in the real sector of C2z of
    ``plan`` (``PARSEC_SOC_SECTORS=fourfold``), as real combinations of its columns, or ``None``.

    ``Q`` (C4z or S4z) turns a spinor as the rotation by +pi/2 about z and maps the grid points by ``mapping``
    (``map[i]``: the row of ``R r_i``), so ``Q^2`` is the operation ``g = C2z`` of the sector, ``+i`` there: the
    eigenvalues of ``Q`` in the sector are ``+-exp(i pi/4)``, and ``Q`` commutes with the Hamiltonian of a cluster
    whose atoms and grid it keeps.  The columns of the sector are real symmetry functions of the abelian group
    ``<C2z, h>`` times a spin state and a phase, real under ``A = T h``; ``R`` normalizes that group, so ``Q`` maps
    every column onto one column times a phase, and ``h Q h^-1 = Q^-1`` makes its matrix ``M`` in these columns
    symmetric (``M_ab = <a|Q|b>``, the transpose of a unitary matrix that ``A`` turns into its inverse): a permutation
    of order two with phases.  A column that ``Q`` keeps is an eigenvector; a pair ``a, b`` that it exchanges gives
    ``(a + b)/sqrt 2`` and ``(a - b)/sqrt 2`` for ``+-M_ab``: real combinations, so both eigenspaces keep the real
    arithmetic.  ``blocks``: those of one parity sector (inversion commutes with ``Q`` and ``A``), whose columns
    are split.  ``None`` where ``M`` is not of that form (it then keeps the sector unsplit)."""

    size = sum(block.size for block in blocks)
    up, down = _sector_unfold(plan, blocks)
    inverse = np.empty_like(mapping)
    inverse[mapping] = np.arange(mapping.size, dtype=mapping.dtype)
    # (Q psi)(r) = U psi(R^-1 r): the rows of Q psi at the points r = R r_i are those of psi at r_i
    turned_up = up[inverse] * np.exp(-0.25j * np.pi)
    turned_down = down[inverse] * np.exp(0.25j * np.pi)
    matrix = (up.conj().T @ turned_up + down.conj().T @ turned_down).tocsc()
    matrix.data[np.abs(matrix.data) < tolerance] = 0.0
    matrix.eliminate_zeros()
    columns = int(matrix.shape[1])
    counts = np.diff(matrix.indptr)
    if columns != size or np.any(counts != 1):
        return None
    targets = matrix.indices.astype(np.int64)
    values = matrix.data.astype(np.complex128)
    if np.max(np.abs(np.abs(values) - 1.0)) > 1.0e-8:
        return None
    if np.any(targets[targets] != np.arange(columns)) or np.max(np.abs(values[targets] - values)) > 1.0e-8:
        return None
    rows = {0: [], 1: []}
    cols = {0: [], 1: []}
    data = {0: [], 1: []}
    count = {0: 0, 1: 0}

    def sector_of(value) -> int | None:
        if abs(value - _EIGHTH) < 1.0e-8:
            return 0
        if abs(value + _EIGHTH) < 1.0e-8:
            return 1
        return None

    root = _ROOT_HALF
    for column in range(columns):
        target = int(targets[column])
        if target < column:
            continue
        value = values[column]
        sector = sector_of(value)
        if sector is None:
            return None
        if target == column:
            rows[sector].append(column)
            cols[sector].append(count[sector])
            data[sector].append(1.0)
            count[sector] += 1
            continue
        other = 1 - sector
        for which, sign in ((sector, 1.0), (other, -1.0)):
            rows[which] += [column, target]
            cols[which] += [count[which], count[which]]
            data[which] += [root, sign * root]
            count[which] += 1
    splits = tuple(
        sp.csr_matrix(
            (np.asarray(data[index], dtype=np.float64), (np.asarray(rows[index]), np.asarray(cols[index]))),
            shape=(columns, count[index]),
        )
        for index in (0, 1)
    )
    return splits


# --------------------------------------------------------------- folded host matrices
def _soc_projector_matrix(soc_projectors, size: int) -> sp.csr_matrix:
    """``[v_ion | v_so]`` of every atom as one ``(n, 16 atoms)`` matrix (the ``forward`` of
    :meth:`~parsec_python.acceleration.Hamiltonian.device_bloch.DeviceBlochConverter._soc_parts`)."""

    rows, columns, data = [], [], []
    for index, atom in enumerate(soc_projectors):
        support = np.asarray(atom.support_rows, dtype=np.int64)
        rows.append(np.repeat(support, 16))
        columns.append(np.tile(np.arange(16) + 16 * index, support.size))
        data.append(np.asarray(atom.stacked).reshape(-1))
    values = np.concatenate(data)
    return sp.coo_matrix(
        (values.astype(np.complex128), (np.concatenate(rows), np.concatenate(columns))),
        shape=(size, 16 * len(soc_projectors)),
    ).tocsr()


def _soc_signs(soc_projectors) -> np.ndarray:
    return np.asarray(
        [
            np.where(np.asarray([1, 1, 1, 2, 2, 2, 2, 2]) == 1, atom.sign[0], atom.sign[1])
            for atom in soc_projectors
        ],
        dtype=np.float64,
    )[:, :, None]


@dataclasses.dataclass
class FoldedParts:
    """The host matrices of the reduced operator of one sector (see :func:`fold_operator`)."""

    kinetic: sp.csr_matrix  # block diagonal S^T K S
    averages: sp.csr_matrix  # (rows, n): the orbit averages of a potential, (S o S)^T
    projectors: sp.csr_matrix | None  # block diagonal S^T P (rows, blocks * projectors)
    projector_signs: np.ndarray | None
    soc: sp.csr_matrix | None  # real: [Re G_up; Im G_up; Re G_dn; Im G_dn]; complex: [G_up; G_dn], G_s = P_so^H S c
    soc_signs: np.ndarray | None
    soc_atoms: int
    unfold: sp.csr_matrix  # real: [Re U_up; Im U_up; Re U_dn; Im U_dn] (4n, rows); complex: [U_up; U_dn] (2n, rows)
    real: bool
    grid_size: int

    @property
    def dimension(self) -> int:
        return int(self.kinetic.shape[0])


def fold_operator(
    plan: SpinorSectorPlan, laplacian, nonlocal_operator, soc_projectors, sector: int = 0
) -> FoldedParts:
    """Fold the static terms of the spinor operator into the reduced basis of one sector of ``plan``.

    The sectors of a four-fold operation (``plan.splits``) are real combinations ``C`` of the columns of the blocks:
    their parts are those of the blocks (folded once for the sectors of one set of operators) turned by ``C``
    (:func:`_split_parts`)."""

    if plan.splits:
        anchors = (laplacian, nonlocal_operator, soc_projectors)
        cached = plan._fold_cache.get("anchors")
        if cached is None or any(a is not b for a, b in zip(anchors, cached)):
            plan._fold_cache.clear()
            plan._fold_cache["anchors"] = anchors
        base_sector, split = plan.splits[sector]
        base = plan._fold_cache.get(base_sector)
        if base is None:
            base = plan._fold_cache[base_sector] = _fold_blocks(
                plan, plan.sector_blocks(sector), laplacian, nonlocal_operator, soc_projectors
            )
        return _split_parts(base, split)
    return _fold_blocks(plan, plan.sector_blocks(sector), laplacian, nonlocal_operator, soc_projectors)


def _split_parts(base: FoldedParts, split: sp.csr_matrix) -> FoldedParts:
    """The parts of the sector whose columns are ``B C`` (``split`` = ``C``, real, orthonormal columns) from the
    parts of the columns ``B`` (:func:`_fold_blocks`): ``C^T K C``, ``C^T P``, ``G C``, ``U C``, and the orbit
    averages ``(C o C)^T`` of those of ``B`` (the potential is constant on the orbits of the scalar group and the
    same on the orbits a four-fold operation of the atoms exchanges, so it stays diagonal)."""

    split = sp.csr_matrix(split, dtype=np.float64)
    transposed = split.T.tocsr()
    kinetic = (transposed @ (base.kinetic @ split)).tocsr()
    kinetic.sort_indices()
    averages = (transposed.multiply(transposed) @ base.averages).tocsr()
    projectors = None if base.projectors is None else (transposed @ base.projectors).tocsr()
    soc = None if base.soc is None else (base.soc @ split).tocsr()
    if soc is not None:
        soc.eliminate_zeros()
    unfold = (base.unfold @ split).tocsr()
    unfold.eliminate_zeros()
    return FoldedParts(
        kinetic=kinetic,
        averages=averages,
        projectors=projectors,
        projector_signs=base.projector_signs,
        soc=soc,
        soc_signs=base.soc_signs,
        soc_atoms=base.soc_atoms,
        unfold=unfold,
        real=base.real,
        grid_size=base.grid_size,
    )


def _static_parts(plan: SpinorSectorPlan, blocks, laplacian):
    """``(transposed bases, kinetic, averages, unfold)`` of ``blocks``: the parts that do not depend on the atoms,
    made once per plan, blocks and Laplacian (``plan._static_cache``) and the same as made again."""

    key = tuple(id(block) for block in blocks)
    kept = plan._static_cache.get(key)
    if kept is not None and kept[0] is laplacian:
        return kept[1:]
    size = plan.grid_size
    matrix = sp.csr_matrix(laplacian, dtype=np.float64)
    transposes, kinetic_blocks, average_blocks = [], [], []
    for block in blocks:
        basis = block.basis
        transposed = basis.T.tocsr()
        transposes.append(transposed)
        kinetic_blocks.append((transposed @ (matrix @ basis)).tocsr())
        average_blocks.append(transposed.multiply(transposed).tocsr())
    kinetic = sp.block_diag(kinetic_blocks, format="csr")
    kinetic.sort_indices()
    averages = sp.vstack(average_blocks, format="csr")
    unfold_rows = []
    for spin in (0, 1):
        pieces = []
        for block in blocks:
            amplitude = block.spinor[spin] * block.phase
            if amplitude != 0:
                pieces.append(block.basis * amplitude)
            else:
                pieces.append(sp.csr_matrix((size, block.size), dtype=np.complex128))
        unfold_rows.append(sp.hstack(pieces, format="csr").astype(np.complex128))
    if plan.real:
        unfold = sp.vstack([part for matrix in unfold_rows for part in (matrix.real, matrix.imag)], format="csr")
        unfold = unfold.astype(np.float64)
    else:
        unfold = sp.vstack(unfold_rows, format="csr")
        if not np.any(unfold.data.imag):
            unfold = unfold.real.tocsr()
    unfold.eliminate_zeros()
    parts = (transposes, kinetic, averages, unfold)
    plan._static_cache[key] = (laplacian, *parts)
    return parts


def _fold_blocks(plan: SpinorSectorPlan, blocks, laplacian, nonlocal_operator, soc_projectors) -> FoldedParts:
    """The parts of the columns of ``blocks`` (:func:`fold_operator`)."""

    size = plan.grid_size
    transposes, kinetic, averages, unfold = _static_parts(plan, blocks, laplacian)
    projectors = None
    if nonlocal_operator is not None and nonlocal_operator.projectors.shape[1]:
        projectors = nonlocal_operator.projectors
        if np.iscomplexobj(projectors.data) and np.any(projectors.data.imag != 0):
            raise NotImplementedError("the sectors of the spin-orbit loop take real Kleinman-Bylander projectors")
        projectors = sp.csr_matrix(
            projectors.real if np.iscomplexobj(projectors.data) else projectors, dtype=np.float64
        )
    folded_projectors = None
    projector_signs = None
    if projectors is not None:
        folded_projectors = sp.block_diag(
            [(transposed @ projectors).tocsr() for transposed in transposes], format="csr"
        )
        projector_signs = np.tile(np.asarray(nonlocal_operator.signs, dtype=np.float64), len(blocks))
    soc = None
    soc_signs = None
    atoms = len(soc_projectors)
    if atoms:
        adjoint = _soc_projector_matrix(soc_projectors, size).conj().T.tocsr()
        folded = [(adjoint @ block.basis).tocsr() for block in blocks]
        per_spin = []
        for spin in (0, 1):
            pieces = []
            for block, matrix in zip(blocks, folded):
                amplitude = block.spinor[spin] * block.phase
                if amplitude != 0:
                    pieces.append(matrix * amplitude)
                else:
                    pieces.append(sp.csr_matrix((16 * atoms, block.size), dtype=np.complex128))
            per_spin.append(sp.hstack(pieces, format="csr"))
        if plan.real:
            stacked = [part for matrix in per_spin for part in (matrix.real, matrix.imag)]
            soc = sp.vstack(stacked, format="csr").astype(np.float64)
        else:
            soc = sp.vstack(per_spin, format="csr")
            if not np.any(soc.data.imag):
                soc = soc.real.tocsr()
        soc.eliminate_zeros()
        soc_signs = _soc_signs(soc_projectors)
    return FoldedParts(
        kinetic=kinetic,
        averages=averages,
        projectors=folded_projectors,
        projector_signs=projector_signs,
        soc=soc,
        soc_signs=soc_signs,
        soc_atoms=atoms,
        unfold=unfold,
        real=plan.real,
        grid_size=size,
    )


# ----------------------------------------------------------------------- device side
class DeviceSectorParts:
    """The folded matrices of one sector on one device (uploaded once)."""

    def __init__(self, backend, folded: FoldedParts) -> None:
        from ..Hamiltonian.device_bloch import _ladder_and_lz

        xp = backend.xp
        self.backend = backend
        self.xp = xp
        self.real = folded.real
        self.dimension = folded.dimension
        self.grid_size = folded.grid_size
        self.kinetic = backend.matrix(folded.kinetic, dtype=np.float64)
        self.averages = folded.averages
        if folded.projectors is not None:
            self.projectors = backend.matrix(folded.projectors, dtype=np.float64)
            self.projectors_adjoint = backend.matrix(folded.projectors.T.tocsr(), dtype=np.float64)
            self.projector_signs = backend.asarray(folded.projector_signs)
        else:
            self.projectors = self.projectors_adjoint = self.projector_signs = None
        self.atoms = folded.soc_atoms
        if folded.soc is not None:
            soc_dtype = np.float64 if not np.iscomplexobj(folded.soc.data) else np.complex128
            self.soc_dtype = soc_dtype
            self.soc = backend.matrix(folded.soc, dtype=soc_dtype)
            self.soc_adjoint = backend.matrix(folded.soc.conj().T.tocsr(), dtype=soc_dtype)
            self.soc_signs = backend.asarray(folded.soc_signs)
            ladder_down, ladder_up, lz_half, quarter_ll1, _ = _ladder_and_lz()
            self.ladder_from_down = xp.asarray(ladder_down).astype(xp.complex128)
            self.ladder_from_up = xp.asarray(ladder_up).astype(xp.complex128)
            self.lz_half = xp.asarray(lz_half)[:, None]
            self.quarter_ll1 = xp.asarray(quarter_ll1)[:, None]
        else:
            self.soc = None
        unfold_dtype = np.float64 if not np.iscomplexobj(folded.unfold.data) else np.complex128
        self.unfold = backend.matrix(folded.unfold, dtype=unfold_dtype)
        self.unfold_complex = unfold_dtype == np.complex128

    def potential(self, host_potential: np.ndarray):
        """The local potential of the sector rows: the orbit averages of the whole-grid potential."""
        values = self.averages @ np.asarray(host_potential, dtype=np.float64)
        return self.backend.asarray(np.ascontiguousarray(values))

    # ------------------------------------------------------------- products
    def product(self, matrix, block, matrix_complex: bool = False):
        """``matrix @ block``, C-contiguous; a real matrix on a complex block runs on its real view."""
        xp = self.xp
        if not matrix_complex and block.dtype == xp.complex128:
            return xp.ascontiguousarray(matrix @ block.view(xp.float64)).view(xp.complex128)
        return xp.ascontiguousarray(matrix @ block)

    def spin_orbit(self, block):
        """The spin-orbit term of the reduced block (``DeviceBlochOperator._spin_orbit`` in the sector rows)."""
        xp = self.xp
        atoms = self.atoms
        rows = 16 * atoms
        vectors = int(block.shape[1])
        soc_complex = self.soc_dtype == np.complex128
        if self.real:
            stacked = self.product(self.soc, block)  # (4 rows, vectors) real
            overlaps_up = stacked[:rows] + 1j * stacked[rows : 2 * rows]
            overlaps_dn = stacked[2 * rows : 3 * rows] + 1j * stacked[3 * rows :]
        else:
            if soc_complex and block.dtype != xp.complex128:
                block = block.astype(xp.complex128)
            stacked = self.product(self.soc, block, soc_complex)
            overlaps_up, overlaps_dn = stacked[:rows], stacked[rows:]
        sign = self.soc_signs
        overlaps_up = overlaps_up.reshape(atoms, 16, vectors)
        overlaps_dn = overlaps_dn.reshape(atoms, 16, vectors)
        io_up, so_up = sign * overlaps_up[:, :8], sign * overlaps_up[:, 8:]
        io_dn, so_dn = sign * overlaps_dn[:, :8], sign * overlaps_dn[:, 8:]
        coefficients = xp.empty((2, atoms, 16, vectors), dtype=xp.complex128)
        for spin, (sigma, io_same, so_same, ladder, io_other, so_other) in enumerate(
            (
                (1.0, io_up, so_up, self.ladder_from_down, io_dn, so_dn),
                (-1.0, io_dn, so_dn, self.ladder_from_up, io_up, so_up),
            )
        ):
            lz = sigma * self.lz_half
            coefficients[spin, :, :8] = lz * so_same + xp.matmul(ladder, so_other)
            coefficients[spin, :, 8:] = (
                lz * io_same
                + (self.quarter_ll1 - 0.5 * lz) * so_same
                + xp.matmul(ladder, io_other - 0.5 * so_other)
            )
        coefficients = coefficients.reshape(2 * rows, vectors)
        if self.real:
            # Re(G^H c) = Re(G)^T Re(c) + Im(G)^T Im(c), in the stacked order of the rows of ``soc``
            parts = xp.empty((4 * rows, vectors), dtype=xp.float64)
            parts[:rows] = coefficients[:rows].real
            parts[rows : 2 * rows] = coefficients[:rows].imag
            parts[2 * rows : 3 * rows] = coefficients[rows:].real
            parts[3 * rows :] = coefficients[rows:].imag
            return self.product(self.soc_adjoint, parts)
        return self.product(self.soc_adjoint, coefficients, soc_complex)

    def unfold_block(self, block):
        """The whole-grid spinors ``(2n, vectors)`` complex of reduced columns."""
        xp = self.xp
        n = self.grid_size
        if self.real:
            parts = self.product(self.unfold, block)
            return xp.concatenate((parts[:n] + 1j * parts[n : 2 * n], parts[2 * n : 3 * n] + 1j * parts[3 * n :]))
        if self.unfold_complex and block.dtype != xp.complex128:
            block = block.astype(xp.complex128)
        return self.product(self.unfold, block, self.unfold_complex)

    def density(self, vectors, weights: np.ndarray, chunk: int):
        """``sum_j w_j |psi_j|^2`` (device, grid length) of the unfolded columns of ``vectors``."""
        xp = self.xp
        n = self.grid_size
        total = xp.zeros(n, dtype=xp.float64)
        for c0 in range(0, weights.size, chunk):
            c1 = min(c0 + chunk, weights.size)
            if not np.any(weights[c0:c1]):
                continue
            block = xp.ascontiguousarray(vectors[:, c0:c1])
            if self.real:
                values = self.product(self.unfold, block)  # (4n, columns): Re/Im of up, Re/Im of down
                squares = values * values
            else:
                values = self.unfold_block(block)
                squares = values.real * values.real + values.imag * values.imag
            per_point = squares.reshape(-1, n, c1 - c0).sum(axis=0)
            total += per_point @ xp.asarray(np.ascontiguousarray(weights[c0:c1]))
        return total


class SectorSpinorOperator:
    """The spinor operator of one SCF iteration in the reduced basis of one sector (``shape``, ``apply``)."""

    def __init__(self, parts: DeviceSectorParts, diagonal) -> None:
        self.parts = parts
        self.diagonal = diagonal
        self.shape = (parts.dimension, parts.dimension)
        self.real_arithmetic = parts.real

    def as_eigensolver_operator(self) -> "SectorSpinorOperator":
        return self

    def apply(self, block):
        parts = self.parts
        result = parts.product(parts.kinetic, block)
        result += self.diagonal[:, None] * block
        if parts.projectors is not None:
            coefficients = parts.product(parts.projectors_adjoint, block)
            coefficients *= parts.projector_signs[:, None]
            result += parts.product(parts.projectors, coefficients)
        if parts.soc is not None:
            result += parts.spin_orbit(block)
        return result


class SectorOperators:
    """The operators of every sector of one SCF iteration (what the hooks pass to the eigensolver hook)."""

    def __init__(self, operators: list[SectorSpinorOperator]) -> None:
        self.sectors = operators
        dimension = sum(operator.shape[0] for operator in operators)
        self.shape = (dimension, dimension)

    def as_eigensolver_operator(self) -> "SectorOperators":
        return self


@dataclasses.dataclass
class SectorSpinors:
    """The orbitals of a sector solve: per sector its ``vectors`` (reduced rows x solved pairs) on the device and
    the place of every column among the ``count // 2`` lowest pairs (``-1``: not among them); each column stands for
    one Kramers pair of the ``count`` whole-grid states."""

    parts: list[DeviceSectorParts]
    vectors: list[Any]
    places: list[np.ndarray]
    count: int

    @classmethod
    def single(cls, parts: DeviceSectorParts, vectors, count: int) -> "SectorSpinors":
        columns = int(vectors.shape[1])
        return cls([parts], [vectors], [np.arange(columns, dtype=np.int64)], int(count))

    @property
    def shape(self) -> tuple[int, int]:
        return (2 * self.parts[0].grid_size, self.count)

    def pair_weights(self, occupations: np.ndarray) -> np.ndarray:
        """The occupation of every pair: the sum of those of its two states (the second may lie beyond ``count``)."""
        occupations = np.asarray(occupations, dtype=np.float64)
        pairs = (self.count + 1) // 2
        padded = np.zeros(2 * pairs)
        padded[: occupations.size] = occupations
        return padded[0::2] + padded[1::2]

    def density(self, occupations: np.ndarray, volume_element: float, chunk: int) -> np.ndarray:
        weights = self.pair_weights(occupations)
        total = None
        for parts, vectors, places in zip(self.parts, self.vectors, self.places):
            sector_weights = np.where(places >= 0, weights[np.maximum(places, 0)], 0.0)
            part = parts.density(vectors, sector_weights, chunk)
            total = part if total is None else total + part
        backend = self.parts[0].backend
        return np.asarray(backend.asnumpy(total), dtype=np.float64) / volume_element

    def full_spinors(self, chunk: int) -> np.ndarray:
        """The ``count`` whole-grid spinors on the host: each pair as ``psi`` then ``T psi = (-conj(d), conj(u))``.

        The pairs are taken in the order of their places, ``chunk // 2`` at a time from whichever sector holds
        them, unfolded and interleaved on the device (``psi``, ``T psi``, ...) and brought to the host in one copy
        that fills consecutive columns of the output: every row of the host array is written in one stretch."""
        n = self.parts[0].grid_size
        count = self.count
        pairs = (count + 1) // 2
        backend = self.parts[0].backend
        xp = self.parts[0].xp
        # the sector and the column that hold every place (-1: none, its two columns stay zero)
        owner_sector = np.full(pairs, -1, dtype=np.int64)
        owner_column = np.full(pairs, -1, dtype=np.int64)
        for sector, places in enumerate(self.places):
            columns = np.flatnonzero((places >= 0) & (places < pairs))
            owner_sector[places[columns]] = sector
            owner_column[places[columns]] = columns
        output = np.empty((2 * n, count), dtype=np.complex128)
        step = max(1, int(chunk) // 2)
        for p0 in range(0, pairs, step):
            p1 = min(p0 + step, pairs)
            width = min(2 * p1, count) - 2 * p0
            owners = owner_sector[p0:p1]
            if np.all(owners < 0):
                output[:, 2 * p0 : 2 * p0 + width] = 0.0
                continue
            allocate = xp.zeros if np.any(owners < 0) else xp.empty
            combined = allocate((2 * n, 2 * (p1 - p0)), dtype=xp.complex128)
            for sector, (parts, vectors) in enumerate(zip(self.parts, self.vectors)):
                local = np.flatnonzero(owners == sector)
                if local.size == 0:
                    continue
                columns = owner_column[p0:p1][local]
                if np.all(np.diff(columns) == 1):
                    block = vectors[:, int(columns[0]) : int(columns[-1]) + 1]
                else:
                    block = vectors[:, xp.asarray(columns)]
                spinors = parts.unfold_block(xp.ascontiguousarray(block))
                if local.size == p1 - p0:
                    # every pair of the chunk from this sector, in order (always so for one sector)
                    first, second = slice(0, None, 2), slice(1, None, 2)
                else:
                    first, second = xp.asarray(2 * local), xp.asarray(2 * local + 1)
                combined[:, first] = spinors
                combined[:n, second] = -xp.conj(spinors[n:])
                combined[n:, second] = xp.conj(spinors[:n])
                del spinors
            host = backend.asnumpy(combined)
            del combined
            output[:, 2 * p0 : 2 * p0 + width] = host[:, :width]
        return output


@dataclasses.dataclass
class SectorEigvalResult:
    eigenvalues: np.ndarray
    vectors: SectorSpinors
    state: Any
    stats: dict


@dataclasses.dataclass
class _SectorStates:
    """The eigensolver states of the sectors and the number of pairs each one solves."""

    counts: list[int]
    states: list[Any]

    def for_new_scf_loop(self) -> "_SectorStates":
        """The states marked for the first SUBSPACE call of the loop of a moved structure
        (:func:`parsec_python.SCF.single_point.state_for_new_potential`, ``solver%firstfilt``)."""
        from parsec_python.SCF.single_point import state_for_new_potential

        return _SectorStates(list(self.counts), [state_for_new_potential(state) for state in self.states])


def _add_stats(total: dict, stats: dict) -> None:
    for key, value in stats.items():
        total[key] = total.get(key, 0.0) + value


class SectorRoute:
    """The hooks of :func:`parsec_python.SCF.self_consistent_soc.run_self_consistent_soc` for the sectors."""

    def __init__(self, plan: SpinorSectorPlan, backend, soc_projectors) -> None:
        self.plan = plan
        self.backend = backend
        self.soc_projectors = soc_projectors
        self.parts: list[DeviceSectorParts] | None = None
        self._anchors: tuple = ()
        self.setup_seconds = 0.0
        self.regrown = 0

    def _device_parts(self, laplacian, nonlocal_operator) -> list[DeviceSectorParts]:
        anchors = (laplacian, nonlocal_operator)
        if self.parts is None or any(a is not b for a, b in zip(anchors, self._anchors)):
            start = time.perf_counter()
            self.parts = [
                DeviceSectorParts(
                    self.backend, fold_operator(self.plan, laplacian, nonlocal_operator, self.soc_projectors, sector)
                )
                for sector in range(self.plan.sector_count)
            ]
            self.backend.synchronize()
            self.setup_seconds += time.perf_counter() - start
            self._anchors = anchors
        return self.parts

    def hamiltonian(self, scalar_hamiltonian, soc_projectors):
        from .self_consistent_soc import _host_parts

        if soc_projectors is not self.soc_projectors:
            self.soc_projectors = soc_projectors
            self.parts = None
        laplacian, nonlocal_operator, potential = _host_parts(scalar_hamiltonian)
        parts = self._device_parts(laplacian, nonlocal_operator)
        operators = [SectorSpinorOperator(part, part.potential(potential)) for part in parts]
        return operators[0] if len(operators) == 1 else SectorOperators(operators)

    def accepts(self, operator, state) -> bool:
        """Whether the eigensolver state ``state`` of a loop before (the structure before an ionic step) belongs to
        the sectors of ``operator``: the same number of sectors with the same dimensions, so that its vectors are
        columns of the same reduced bases (which depend on the grid and the group, not on the atoms)."""
        from ..Eigensolvers.chebff_spinor import SpinorEigvalState

        def fits(sub, sector) -> bool:
            if not isinstance(sub, SpinorEigvalState) or int(sub.operator_dimension) != int(sector.shape[0]):
                return False
            vectors = sub.vectors
            # a real sector keeps real vectors, a complex one complex vectors
            return vectors is None or bool(getattr(sector, "real_arithmetic", False)) == (
                not np.issubdtype(vectors.dtype, np.complexfloating)
            )

        if isinstance(operator, SectorOperators):
            return (
                isinstance(state, _SectorStates)
                and len(state.states) == len(operator.sectors)
                and all(sub is None or fits(sub, sector) for sub, sector in zip(state.states, operator.sectors))
            )
        return fits(state, operator)

    def _first_counts(self, pairs: int) -> list[int]:
        """Pairs per sector of a first solve: its share of the rows and two more."""
        total = self.plan.dimension
        counts = []
        for index in range(self.plan.sector_count):
            dimension = self.plan.sector_dimension(index)
            share = pairs * dimension / total
            counts.append(int(min(dimension, max(1, math.ceil(share) + 2))))
        return counts

    def eigensolver(self, operator, requested_states: int, *, settings, state=None) -> SectorEigvalResult:
        from ..Eigensolvers.chebff_spinor import solve_spinor_eigval

        requested = int(requested_states)
        pairs = (requested + 1) // 2
        buffer_pairs = max(pairs, (requested + int(settings.safety_buffer) + 1) // 2) - pairs
        xp, sync = self.backend.xp, self.backend.synchronize
        if not isinstance(operator, SectorOperators):
            sector_settings = dataclasses.replace(settings, safety_buffer=buffer_pairs)
            result = solve_spinor_eigval(operator, pairs, settings=sector_settings, state=state, xp=xp, sync=sync)
            eigenvalues = np.repeat(np.asarray(result.eigenvalues, dtype=np.float64), 2)[:requested]
            return SectorEigvalResult(
                eigenvalues=eigenvalues,
                vectors=SectorSpinors.single(operator.parts, result.vectors, requested),
                state=result.state,
                stats=result.stats,
            )
        sectors = operator.sectors
        if state is None:
            state = _SectorStates(counts=self._first_counts(pairs), states=[None] * len(sectors))
        dimensions = [int(sector.shape[0]) for sector in sectors]
        total_dimension = sum(dimensions)
        stats: dict = {}
        results: list = [None] * len(sectors)
        pending = list(range(len(sectors)))
        while True:
            for index in pending:
                share = buffer_pairs * dimensions[index] / total_dimension
                buffer = min(max(2, math.ceil(share)), dimensions[index] - state.counts[index])
                sector_settings = dataclasses.replace(settings, safety_buffer=max(0, buffer))
                result = solve_spinor_eigval(
                    sectors[index],
                    state.counts[index],
                    settings=sector_settings,
                    state=state.states[index],
                    xp=xp,
                    sync=sync,
                )
                _add_stats(stats, result.stats)
                results[index] = result
                state.states[index] = result.state
            merged = sorted(
                (float(value), index, column)
                for index, result in enumerate(results)
                for column, value in enumerate(np.asarray(result.eigenvalues, dtype=np.float64))
            )
            if len(merged) < pairs:
                raise RuntimeError("the parity sectors solved fewer pairs than requested")
            cut = merged[pairs - 1][0]
            # a sector whose every solved pair lies at or below the cut may miss pairs below it
            pending = [
                index
                for index, result in enumerate(results)
                if float(np.max(result.eigenvalues)) <= cut and state.counts[index] < dimensions[index]
            ]
            if not pending:
                break
            for index in pending:
                state.counts[index] = min(
                    dimensions[index], state.counts[index] + max(2, math.ceil(0.25 * state.counts[index]))
                )
                state.states[index] = None  # a first solve with the larger count
                self.regrown += 1
        places = [np.full(int(result.eigenvalues.size), -1, dtype=np.int64) for result in results]
        values = []
        for place, (value, index, column) in enumerate(merged[:pairs]):
            places[index][column] = place
            values.append(value)
        eigenvalues = np.repeat(np.asarray(values, dtype=np.float64), 2)[:requested]
        spinors = SectorSpinors(
            parts=[sector.parts for sector in sectors],
            vectors=[result.vectors for result in results],
            places=places,
            count=requested,
        )
        stats["sector_pairs"] = float(sum(state.counts))
        return SectorEigvalResult(eigenvalues=eigenvalues, vectors=spinors, state=state, stats=stats)

    def density(self, spinors, occupations, volume_element) -> np.ndarray:
        from ..Eigensolvers.chebff_spinor import _filter_columns

        return spinors.density(occupations, volume_element, _filter_columns())

    def to_host(self, spinors) -> np.ndarray:
        from ..Eigensolvers.chebff_spinor import _filter_columns

        if isinstance(spinors, SectorSpinors):
            return spinors.full_spinors(_filter_columns())
        return self.backend.asnumpy(spinors)


__all__ = [
    "SWITCH",
    "DeviceSectorParts",
    "FoldedParts",
    "SectorOperators",
    "SectorRoute",
    "SectorSpinorOperator",
    "SectorSpinors",
    "SpinorSectorPlan",
    "detect_sector_plan",
    "fold_operator",
    "soc_sectors_setting",
]
