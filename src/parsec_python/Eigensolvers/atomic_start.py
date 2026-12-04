"""Pseudo-atomic orbitals as the first trial subspace of CHEBFF (``PARSEC_ATOMIC_START``).

PARSEC 1.5 starts the first eigensolve of an SCF from random vectors (``init_vector.f90z``,
``random_Nvector``), and so does this package by default: the first solve has to filter the occupied subspace out of
noise, a large part of a first calculation.  Octopus (``LCAOStart = lcao_states``) and Quantum ESPRESSO
(``startingwfc = 'atomic+random'``) start instead from the pseudo-atomic orbitals of the pseudopotential tables.
Under ``PARSEC_ATOMIC_START=auto`` (the default) the first CHEBFF solve of the accelerated driver does the same where
the basis of a sector (or of a unit of irreducible representations) lies on one device, whether its cycles
orthonormalize by QR or take the generalized Ritz solve, under ``on`` also where several devices or MPI ranks hold
the basis.  ``auto`` keeps the random start of spin-polarized runs, of the MPI runner, of a basis below
:func:`atomic_start_min_size`, and of a run whose start leaves a group of degenerate levels at the Fermi level partly
filled (:func:`open_shell`, over the levels of all the sectors and units): a start that keeps the symmetry of the
structure reaches the symmetric state of an open shell, which random vectors leave for a lower one.

The orbitals.  Every table holds the reduced radial pseudo-wavefunctions ``u_l(r)`` of its channels (the functions
whose squares, weighted by the occupations of the reference configuration, give the atomic valence density of the
superposed start density).  Atom ``a`` at ``R_a`` contributes the functions

``phi_alm(r) = u_l(|r - R_a|) / |r - R_a| * Y_lm(r - R_a)``

for the channels its table occupies (all its channels where the occupied ones give fewer functions than the states
asked for), with the real harmonics of the projectors (``V_ion.ionic_potential.real_spherical_harmonics``), cut at
the radius beyond which a share :data:`TAIL_NORM` of ``integral u_l^2 dr`` lies.  A grid vector is
``sqrt(dV) phi(r_i)``, normalized like a wavefunction; a periodic cell sums the images that reach the grid.  A
symmetry sector takes ``U^T phi`` (:func:`sector_block`, the reduction of the projectors), of one atom per orbit where
the reduction knows the orbits: the functions of the other atoms of an orbit give the same vectors in a sector of a
one-dimensional character.  Functions that the symmetry of their atom excludes from a sector leave round-off there
and are dropped (:data:`VANISHING_NORM`).  A unit of irreducible representations (``PARSEC_ORBITAL_IRREPS``) on the
orbits of a larger subgroup takes the block of that subgroup's one sector (its partner rows); a unit on the rows of
its sector takes the sector's block, which the start projects with the unit's projector (the span ``P B``).

The start (``acceleration/Eigensolvers/atomic_start.py``, on the device of the operator).  With ``B`` the block of
these vectors, ``S = B^T B`` and ``A = B^T H B``, the lowest Ritz pairs of ``H`` in the span of ``B``
(:func:`canonical_ritz`: ``A c = theta S c`` after the canonical orthogonalization of ``S``, which drops the
directions below :data:`OVERLAP_CUTOFF` of its largest eigenvalue) form the first trial basis where they fill it;
a sector whose margins ask for more states than its functions give keeps the random start, bit for bit.  Every
column keeps :data:`RANDOM_SHARE` of its random draw (``'atomic+random'``), so that a state the atomic functions do
not hold (a diffuse state beside a hydrogen-terminated surface, a state in the vacuum of a slab) is not missing from
the start.  The Ritz values set the first filter window of CHEBFF (the bound update of a cycle,
``chebff._updated_filter_bounds``, applied to them), and the first solve runs :func:`atomic_first_cycles` cycles,
one more of the input's while the Ritz values still move (:func:`atomic_values_moving`: a poor set of functions).
A sector that grows in the spectral bracket of its first solve (more of the lowest levels than the states it was
given) takes the start again for its larger count: the growth is part of the first solve.  A first solve whose start
:func:`atomic_start_worse` finds clearly worse than a start can be runs again from the random vectors of ``off``,
bit for bit.

What it changes: the path of the first solve, hence the vectors and levels of the first SCF iteration and the path
of the loop; the converged state is the fixed point of the same equations (within the SCF criterion).  ``off`` (and
``PARSEC_FORTRAN_NUMERICS=on``) starts from random vectors, bit for bit as before.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

ATOMIC_START_SWITCH = "PARSEC_ATOMIC_START"
ATOMIC_START_DEFAULT = "auto"
_VALUES = ("off", "auto", "on")

#: The share of ``integral u_l^2 dr`` left beyond the radius that cuts a pseudo-atomic orbital.
TAIL_NORM = 1.0e-3
#: An unoccupied channel (an unbound one does not decay) is cut at this multiple of the largest occupied radius.
UNOCCUPIED_RADIUS_FACTOR = 1.5
#: No orbital reaches beyond this radius (bohr).
MAXIMUM_RADIUS = 20.0
#: The share of a random column (of unit norm) added to every atomic start column ('atomic+random').
RANDOM_SHARE = 0.05
#: A function whose projection onto a sector is shorter than this is taken to vanish there (an orbital whose
#: symmetry excludes the representation leaves round-off of its unit norm; the others keep 1e-2 or more).
VANISHING_NORM = 1.0e-4
#: Directions of the overlap of the atomic functions below this share of its largest eigenvalue are dropped.
OVERLAP_CUTOFF = 1.0e-7


def atomic_start_setting() -> str:
    """``PARSEC_ATOMIC_START``: ``auto`` (the default: the atomic start of the module text where the basis of a sector
    lies on one device, under the QR cycles and the generalized Ritz solve of ``PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ``
    alike; not for spin-polarized runs, not in the MPI runner, not for a basis below :func:`atomic_start_min_size`,
    and not where the levels of the start leave a group of degenerate levels partly filled, :func:`open_shell`),
    ``on`` (on one device in any case, and where the devices of a process or the MPI ranks of a run hold the basis
    together) or ``off`` (random first vectors, PARSEC 1.5).

    Read through :func:`parsec_python.fortran_numerics.switch_value`, so ``PARSEC_FORTRAN_NUMERICS=on`` gives ``off``
    unless the switch itself is set.  An unknown value is an error.
    """

    from parsec_python.fortran_numerics import switch_value

    value = switch_value(ATOMIC_START_SWITCH, ATOMIC_START_DEFAULT) or ATOMIC_START_DEFAULT
    if value not in _VALUES:
        raise ValueError(f"{ATOMIC_START_SWITCH} must be off, auto or on, not {value!r}")
    return value


def atomic_start_requested() -> bool:
    """Whether a first solve of a basis on one device takes the atomic start (``auto`` and ``on``)."""

    return atomic_start_setting() != "off"


def atomic_start_shared() -> bool:
    """Whether a first solve of a basis that several devices or MPI ranks hold takes it too (``on``)."""

    return atomic_start_setting() == "on"


ATOMIC_START_SIZE_SWITCH = "PARSEC_ATOMIC_START_MIN_SIZE"
ATOMIC_START_SIZE_DEFAULT = 10_000_000


def atomic_start_min_size() -> int:
    """``PARSEC_ATOMIC_START_MIN_SIZE``: under ``auto`` a first solve takes the atomic start only where its basis
    reaches this many rows times states (default ``1e7``; ``0``: every basis).

    Below it the start saved at most 0.4 s of a first run with a warm kernel cache (Si 8, diamond 216 and 512 cells,
    fcc Al 108, A100) and its compiled module cost 0.5 s more with an empty cache; the gains of whole seconds began at
    4e7 (a molecule of an XPS series, 1.3e6 rows and 32 states) and every open shell that the start trapped (the Mn2
    and Fe2 dimers) lay below 3.3e6.  An integer (``1e7`` notation is read); a negative or unreadable value is an
    error.
    """

    import os

    value = os.environ.get(ATOMIC_START_SIZE_SWITCH, "").strip().lower()
    if not value:
        return ATOMIC_START_SIZE_DEFAULT
    try:
        size = float(value)
    except ValueError:
        size = -1.0
    if not np.isfinite(size) or size < 0.0 or size != np.floor(size):
        raise ValueError(f"{ATOMIC_START_SIZE_SWITCH} must be a non-negative integer, not {value!r}")
    return int(size)


#: ``tempkry`` of PARSEC's ``const.f90``: one kelvin in Ry.
KELVIN_RY = 6.33327186e-06
#: Levels of the atomic start closer than this many ``kT`` of the electronic temperature to the next one form one
#: group of :func:`open_shell` (two levels within 4 kT on either side of the Fermi level both take occupations between
#: 0.018 and 0.982) ...
DEGENERACY_KT = 4.0
#: ... and never closer than this (Ry): partners of a symmetry that the grid splits (a fixed-occupation run has no
#: temperature).
DEGENERACY_MINIMUM = 1.0e-4


def degeneracy_tolerance(temperature_kelvin: float | None) -> float:
    """The spacing below which two levels of the start count as one group (:data:`DEGENERACY_KT`)."""

    temperature = 0.0 if temperature_kelvin is None else max(float(temperature_kelvin), 0.0)
    return max(DEGENERACY_KT * KELVIN_RY * temperature, DEGENERACY_MINIMUM)


def open_shell(values, pairs: float, weights=None, tolerance: float = DEGENERACY_MINIMUM) -> bool:
    """Whether ``pairs`` electron pairs filled in order of ``values`` (each level counted ``weights`` times: the
    dimension of its representation in weighted sectors) leave a group of two or more states partly filled.

    A group is a run of levels whose neighbours lie closer than ``tolerance``.  A partly filled group of degenerate
    levels (the pi or delta pair of a dimer at the Fermi level) is where a start that keeps the symmetry of the
    structure (the atomic orbitals, adapted to the sectors) reaches the symmetric state with equal fractional
    occupations, which random vectors leave: Fe2 without spin 15.6 mRy, ferromagnetic Mn2 38 mRy above the state of
    the random start.  ``True`` also where the levels hold fewer than ``pairs`` states (the boundary is not known).
    """

    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.ones(values.size) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if values.size != weights.size:
        raise ValueError("values and weights differ in length")
    pairs = float(pairs)
    if pairs <= 0.0:
        return False
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    if float(np.sum(weights)) < pairs - 1.0e-9:
        return True
    edges = np.concatenate(([0], np.flatnonzero(np.diff(values) > float(tolerance)) + 1, [values.size]))
    below = 0.0
    for first, stop in zip(edges[:-1], edges[1:]):
        held = float(np.sum(weights[first:stop]))
        if held >= 2.0 - 1.0e-9 and below + 1.0e-9 < pairs < below + held - 1.0e-9:
            return True
        below += held
        if below >= pairs - 1.0e-9:
            return False
    return False


ATOMIC_START_CYCLES_SWITCH = "PARSEC_ATOMIC_START_CYCLES"
ATOMIC_START_CYCLES_DEFAULT = "1"


def atomic_start_cycles_setting() -> int | None:
    """``PARSEC_ATOMIC_START_CYCLES``: the CHEBFF cycles of a first solve whose basis the atomic start fills.

    An integer from 1 to 50 (default 1): at most that many of the ``FF_MaxIter`` cycles run; ``input``: the
    ``FF_MaxIter`` cycles of the input.  A first solve whose basis keeps random columns (fewer atomic functions
    than its states) runs the input's cycles.  An unknown value is an error.
    """

    import os

    value = os.environ.get(ATOMIC_START_CYCLES_SWITCH, ATOMIC_START_CYCLES_DEFAULT).strip().lower()
    value = value or ATOMIC_START_CYCLES_DEFAULT
    if value == "input":
        return None
    try:
        cycles = int(value)
    except ValueError:
        cycles = 0
    if not 1 <= cycles <= 50:
        raise ValueError(f"{ATOMIC_START_CYCLES_SWITCH} must be input or an integer from 1 to 50, not {value!r}")
    return cycles


#: A first solve from the atomic start takes one more of the input's cycles while the Ritz values of its lower
#: three quarters moved in the last cycle by more than this share of their spread (atomic functions that give a
#: poor start: their first cycle moves its values by half their spread, where the pseudo-atomic orbitals of a
#: molecule or a solid move them by a tenth).
MOVING_SHARE = 0.25


def atomic_values_moving(previous: np.ndarray | None, current: np.ndarray) -> bool:
    """Whether the Ritz values of the lower three quarters of a first solve moved by more than :data:`MOVING_SHARE`
    of their spread in the last cycle (``previous``: those before it, the atomic Ritz values before the first)."""

    if previous is None:
        return False
    current = np.asarray(current, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    lower = max(1, (3 * current.size) // 4)
    if previous.size < lower:
        return False
    spread = float(current[lower - 1] - current[0])
    change = float(np.max(np.abs(current[:lower] - previous[:lower])))
    return change > MOVING_SHARE * max(spread, 1.0e-12)


#: A first solve from the atomic start goes back to the random start where the lowest Ritz value of the start lies
#: more than this share of the spread of its Ritz values (at least :data:`WORSE_SPREAD_FLOOR`) above the lowest value
#: of the short Lanczos run of the solve (an upper bound of the lowest level, from a random vector), or where its
#: cycles raised the mean of the lower three quarters of those values by more than this share
#: (:func:`atomic_start_worse`).  A guard against gross failures: a start that misses the lowest level by a large
#: part of its spread, or cycles that move it away from the levels.
WORSE_SHARE = 0.25
#: The smallest spread (Ry) of :func:`atomic_start_worse`: a start of one or two values, or of a degenerate group,
#: is not refused for a rise of round-off size.
WORSE_SPREAD_FLOOR = 1.0e-2


class AtomicStartWorse(RuntimeError):
    """A first solve from the atomic start that is clearly worse than a start can be (:func:`atomic_start_worse`):
    the solver starts again from the random vectors of ``PARSEC_ATOMIC_START=off``, bit for bit."""


def _lower_spread(values: np.ndarray) -> tuple[int, float]:
    """The lower three quarters of ``values`` (ascending) and their scale: the spread of all of them, at least
    :data:`WORSE_SPREAD_FLOOR`."""

    lower = max(1, (3 * values.size) // 4)
    return lower, max(float(values[-1] - values[0]), WORSE_SPREAD_FLOOR)


def atomic_start_worse(
    start_values,
    lanczos_lowest: float,
    lower_bound: float,
    upper_bound: float,
    values=None,
) -> str | None:
    """Why a first solve from the atomic start is clearly worse than a start can be, or ``None``.

    ``start_values``: the Ritz values of the start (ascending); ``lanczos_lowest``: the lowest Ritz value of the short
    Lanczos run of the solve; ``lower_bound`` and ``upper_bound``: the filter window; ``values``: the Ritz values after
    the cycles (``None`` before the first).  Every Ritz value bounds its level from above, so a start whose lowest value
    lies more than :data:`WORSE_SHARE` of the spread of its values (at least :data:`WORSE_SPREAD_FLOOR`) above the
    Lanczos value lacks the lowest level by at least that much, and cycles that raise the mean of the lower three
    quarters by more than that share moved the basis away from the levels it is to hold.  A value or a window that is
    not finite, or a crossed window, is refused as well.  A guard against gross failures only: the short Lanczos run
    lies well above the lowest level of a large sector (k05 sectors: -0.85 against -2.25 Ry), so a start that misses
    a level by less than that passes.
    """

    start = np.asarray(start_values, dtype=np.float64).ravel()
    if start.size == 0 or not np.all(np.isfinite(start)):
        return "Ritz values of the start that are not finite"
    if not (np.isfinite(lower_bound) and np.isfinite(upper_bound) and lower_bound < upper_bound):
        return "a filter window that is not finite or crossed"
    lower, spread = _lower_spread(start)
    if values is None:
        if np.isfinite(lanczos_lowest) and float(start[0]) > float(lanczos_lowest) + WORSE_SHARE * spread:
            return (f"its lowest Ritz value {float(start[0]):.6g} Ry lies above the lowest Lanczos value "
                    f"{float(lanczos_lowest):.6g} Ry of a random vector")
        return None
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size < lower or not np.all(np.isfinite(values)):
        return "Ritz values of the cycles that are not finite"
    rise = float(np.mean(values[:lower]) - np.mean(start[:lower]))
    if rise > WORSE_SHARE * spread:
        return f"its cycles raised the mean of the lower Ritz values by {rise:.6g} Ry"
    return None


def atomic_first_cycles(input_cycles: int, filled: bool) -> int:
    """The CHEBFF cycles of a first solve: the input's, or where the atomic start fills the basis at most
    :func:`atomic_start_cycles_setting`."""

    cycles = atomic_start_cycles_setting() if filled else None
    return int(input_cycles) if cycles is None else min(int(input_cycles), cycles)


def orbital_cutoff(radii: np.ndarray, reduced: np.ndarray, tail: float = TAIL_NORM) -> float:
    """The radius beyond which the share ``tail`` of ``integral u^2 dr`` lies (the last radius of the table at most)."""

    radii = np.asarray(radii, dtype=np.float64)
    weights = np.asarray(reduced, dtype=np.float64) ** 2
    if radii.size < 2:
        return float(radii[-1]) if radii.size else 0.0
    pieces = 0.5 * (weights[1:] + weights[:-1]) * np.diff(radii)
    total = float(np.sum(pieces))
    if not np.isfinite(total) or total <= 0.0:
        return 0.0
    # norm left beyond radii[i]
    beyond = total - np.concatenate(([0.0], np.cumsum(pieces)))
    inside = np.flatnonzero(beyond <= tail * total)
    index = int(inside[0]) if inside.size else radii.size - 1
    return float(radii[min(index, radii.size - 1)])


@dataclass(frozen=True)
class OrbitalChannel:
    """One radial function ``R_l = u_l / r`` of a species on its radial grid, cut at ``radius``."""

    angular_momentum: int
    radii: np.ndarray
    radial: np.ndarray
    radius: float
    occupation: float


def species_channels(potential: Any, *, unoccupied: bool) -> tuple[OrbitalChannel, ...]:
    """The orbital channels of a table: those its reference configuration occupies, or all of them."""

    radii = np.asarray(potential.radii, dtype=np.float64)
    occupations = dict(getattr(potential, "channel_occupations", {}) or {})
    usable = {}
    for angular_momentum in sorted(potential.radial_wavefunctions):
        reduced = np.asarray(potential.radial_wavefunctions[angular_momentum], dtype=np.float64)
        if reduced.shape == radii.shape and np.all(np.isfinite(reduced)) and np.any(reduced):
            usable[angular_momentum] = reduced
    occupied_radii = [
        orbital_cutoff(radii, reduced)
        for angular_momentum, reduced in usable.items()
        if float(occupations.get(angular_momentum, 0.0)) > 0.0
    ]
    cap = UNOCCUPIED_RADIUS_FACTOR * max(occupied_radii) if occupied_radii else None
    channels = []
    for angular_momentum, reduced in usable.items():
        occupation = float(occupations.get(angular_momentum, 0.0))
        if occupation <= 0.0 and not unoccupied:
            continue
        radius = orbital_cutoff(radii, reduced)
        if occupation <= 0.0 and cap is not None:
            radius = min(radius, cap)
        radius = min(radius, MAXIMUM_RADIUS)
        if radius <= 0.0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            radial = np.where(radii > 0.0, reduced / np.where(radii > 0.0, radii, 1.0), 0.0)
        if radii[0] <= 0.0 and radii.size > 1:
            # u_l / r at the origin: the limit of the next sample (only l = 0 is nonzero there)
            radial[0] = radial[1] if angular_momentum == 0 else 0.0
        channels.append(OrbitalChannel(int(angular_momentum), radii, radial, float(radius), occupation))
    return tuple(channels)


def _cluster_ball(grid: Any, centre: np.ndarray, radius: float):
    """``(rows, relative, distances)`` of the points of a cluster grid within ``radius`` of ``centre``.

    The points of a cluster grid are ``(i + shift) h`` for the integers ``i`` its lookup table holds; the box of
    integers around the centre is searched instead of every point (the same rows as
    ``V_ion.ionic_potential.dense_support``, in a different order).
    """

    spacing = float(grid.spacing)
    shift = np.asarray(grid.settings.shift, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    low = np.floor((centre - radius) / spacing - shift).astype(np.int64) - 1
    high = np.ceil((centre + radius) / spacing - shift).astype(np.int64) + 1
    low = np.maximum(low, np.asarray(grid.index_min, dtype=np.int64))
    high = np.minimum(high, np.asarray(grid.index_max, dtype=np.int64))
    if np.any(high < low):
        empty = np.empty(0, dtype=np.int64)
        return empty, np.empty((0, 3)), np.empty(0)
    axes = [np.arange(low[axis], high[axis] + 1, dtype=np.int64) for axis in range(3)]
    offsets = [((axes[axis] + shift[axis]) * spacing - centre[axis]) for axis in range(3)]
    squared = (
        offsets[0][:, None, None] ** 2 + offsets[1][None, :, None] ** 2 + offsets[2][None, None, :] ** 2
    )
    inside = squared <= radius * radius
    if not np.any(inside):
        empty = np.empty(0, dtype=np.int64)
        return empty, np.empty((0, 3)), np.empty(0)
    i, j, k = np.nonzero(inside)
    local = np.asarray(grid.index_min, dtype=np.int64)
    rows = grid.lookup[axes[0][i] - local[0], axes[1][j] - local[1], axes[2][k] - local[2]].astype(np.int64)
    keep = rows >= 0
    rows = rows[keep]
    relative = grid.coordinates[rows] - centre
    distances = np.linalg.norm(relative, axis=1)
    return rows, relative, distances


def _is_cluster_grid(grid: Any) -> bool:
    from parsec_python.Grid.cluster import RealSpaceGrid

    return isinstance(grid, RealSpaceGrid) and getattr(grid, "lookup", None) is not None


@dataclass(frozen=True)
class AtomicOrbitals:
    """The pseudo-atomic orbitals of a structure on the full grid, as COO entries (``rows x columns``)."""

    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    count: int
    full_size: int
    labels: tuple[tuple[int, int, int], ...]

    def block(self) -> sp.csc_matrix:
        matrix = sp.coo_matrix(
            (self.values, (self.rows, self.columns)), shape=(self.full_size, self.count)
        ).tocsc()
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix


def build_atomic_orbitals(
    grid: Any,
    atoms: Sequence[Any],
    potentials: Mapping[str, Any],
    *,
    lattice_vectors: np.ndarray | None = None,
    periodic_dimensions: int = 3,
    k_point: np.ndarray | None = None,
    atom_indices: Sequence[int] | None = None,
    unoccupied: bool = False,
) -> AtomicOrbitals:
    """The pseudo-atomic orbitals of the atoms ``atom_indices`` (every atom by default) on ``grid``.

    One column per atom, channel and real harmonic (``labels[q] = (atom, l, m)``), the images of a periodic cell
    summed into it (:func:`V_ion.ionic_potential.build_nonlocal_projectors` finds them the same way).
    """

    from parsec_python.V_ion import ionic_potential as ionic

    complex_valued = k_point is not None
    if complex_valued and lattice_vectors is None:
        raise ValueError("a k-point needs the lattice vectors")
    k_point = None if k_point is None else np.asarray(k_point, dtype=np.float64)
    sqrt_dv = float(np.sqrt(grid.volume_element))
    cluster = lattice_vectors is None and not getattr(grid, "is_confined_periodic", False) and _is_cluster_grid(grid)
    extent = (
        ionic._fractional_extent(grid, lattice_vectors)
        if lattice_vectors is not None and periodic_dimensions == 3 and not getattr(grid, "is_confined_periodic", False)
        else None
    )
    species: dict[str, tuple[OrbitalChannel, ...]] = {}
    indices = range(len(atoms)) if atom_indices is None else [int(index) for index in atom_indices]
    row_parts: list[np.ndarray] = []
    column_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    labels: list[tuple[int, int, int]] = []
    column = 0
    for atom_index in indices:
        atom = atoms[atom_index]
        channels = species.get(atom.symbol)
        if channels is None:
            channels = species[atom.symbol] = species_channels(potentials[atom.symbol], unoccupied=unoccupied)
        if not channels:
            continue
        position = np.asarray(atom.position, dtype=np.float64)
        reach = max(channel.radius for channel in channels)
        if cluster:
            translations = np.zeros((1, 3))
        elif lattice_vectors is not None and periodic_dimensions == 2:
            translations = ionic._periodic_image_translations(lattice_vectors, reach, periodic_dimensions)
        else:
            translations = ionic._image_translations(grid, lattice_vectors, position, reach)
        if extent is not None:
            translations = ionic._reaching_translations(extent, position, reach, translations)
        images = []
        for translation in translations:
            if cluster:
                rows, relative, distances = _cluster_ball(grid, position + translation, reach)
            else:
                rows, relative, distances = ionic._support_finder(grid, position + translation, reach)
            if rows.size:
                phase = (
                    None
                    if k_point is None
                    else np.exp(-1j * ((grid.coordinates[rows] - translation) @ k_point))
                )
                images.append((np.asarray(rows, dtype=np.int64), np.asarray(relative), np.asarray(distances), phase))
        if not images:
            continue
        for channel in channels:
            width = 2 * channel.angular_momentum + 1
            for rows, relative, distances, phase in images:
                inside = distances <= channel.radius
                if not np.any(inside):
                    continue
                kept_rows = rows[inside]
                radial = np.interp(distances[inside], channel.radii, channel.radial, right=0.0) * sqrt_dv
                harmonics = ionic.real_spherical_harmonics(channel.angular_momentum, relative[inside])
                values = harmonics * radial[:, None]
                if phase is not None:
                    values = values * phase[inside][:, None]
                for harmonic in range(width):
                    row_parts.append(kept_rows)
                    column_parts.append(np.full(kept_rows.size, column + harmonic, dtype=np.int64))
                    value_parts.append(values[:, harmonic])
            labels.extend((int(atom_index), channel.angular_momentum, harmonic) for harmonic in range(width))
            column += width
    dtype = np.complex128 if complex_valued else np.float64
    if row_parts:
        rows = np.concatenate(row_parts)
        columns = np.concatenate(column_parts)
        values = np.concatenate(value_parts).astype(dtype, copy=False)
    else:
        rows = columns = np.empty(0, dtype=np.int64)
        values = np.empty(0, dtype=dtype)
    return AtomicOrbitals(rows, columns, values, column, int(grid.size), tuple(labels))


def orbital_count(atoms: Sequence[Any], potentials: Mapping[str, Any], *, unoccupied: bool) -> int:
    """The number of pseudo-atomic orbitals of all the atoms (``2 l + 1`` per channel)."""

    counts: dict[str, int] = {}
    total = 0
    for atom in atoms:
        if atom.symbol not in counts:
            counts[atom.symbol] = sum(
                2 * channel.angular_momentum + 1
                for channel in species_channels(potentials[atom.symbol], unoccupied=unoccupied)
            )
        total += counts[atom.symbol]
    return total


def sector_block(orbitals: AtomicOrbitals, decomposition: Any, representation: int) -> sp.csc_matrix:
    """``U_Gamma^T B`` of the orbitals in sector ``representation`` (columns that vanish there are dropped).

    The reduction of the Kleinman-Bylander projectors
    (``acceleration.Symmetry.representations.ReflectionRepresentationDecomposition._assemble_reduced_nonlocal``):
    row ``i`` of orbit ``w`` goes to the sector row of ``w`` with the phase of the sector at ``i`` and
    ``1 / sqrt(|O_w|)``.
    """

    index = int(representation)
    reduction = decomposition.reduction
    row_orbits = reduction.full_to_wedge[orbitals.rows]
    sector_rows = decomposition.orbit_to_sector[index, row_orbits]
    keep = sector_rows >= 0
    scale = 1.0 / np.sqrt(reduction.multiplicities[row_orbits[keep]].astype(np.float64))
    values = orbitals.values[keep] * decomposition.phases[index, orbitals.rows[keep]] * scale
    reduced = sp.coo_matrix(
        (values, (sector_rows[keep], orbitals.columns[keep])),
        shape=(decomposition.sector_size(index), orbitals.count),
    ).tocsc()
    reduced.sum_duplicates()
    reduced.eliminate_zeros()
    norms = np.sqrt(np.asarray(abs(reduced).power(2).sum(axis=0)).ravel())
    # (the functions that the symmetry of their atom excludes from the sector leave round-off)
    held = np.flatnonzero(norms > VANISHING_NORM)
    if held.size < reduced.shape[1]:
        reduced = reduced[:, held]
    reduced.sort_indices()
    return sp.csc_matrix(reduced)


def sector_supported(decomposition: Any, representation: int) -> bool:
    """Whether :func:`sector_block` gives the coordinates of sector ``representation``: a sector of the stabilizer
    rule, or a unit of irreducible representations on the rows of its sector (``PARSEC_ORBITAL_IRREPS``: the block of
    its sector, which the start projects with the unit's projector in its Ritz step); not a unit solved on partner
    rows, whose block is that of the one sector of its larger subgroup (``partner_decomposition``)."""

    partner = getattr(decomposition, "partner_cosets", None)
    return partner is None or partner(int(representation)) is None


class AtomicStart:
    """The pseudo-atomic orbitals of one structure, built when a first solve asks for them.

    ``block(decomposition, representation)`` gives the host block of a sector (or of the full grid without a
    decomposition); the orbitals on the full grid are kept until :meth:`release`.  Thread-safe: the sectors of one
    process may ask at the same time.
    """

    def __init__(
        self,
        grid: Any,
        atoms: Sequence[Any],
        potentials: Mapping[str, Any],
        *,
        states: int | None = None,
        lattice_vectors: np.ndarray | None = None,
        periodic_dimensions: int = 3,
        k_point: np.ndarray | None = None,
        representatives: np.ndarray | None = None,
    ) -> None:
        self.grid = grid
        self.atoms = tuple(atoms)
        self.potentials = dict(potentials)
        self.lattice_vectors = None if lattice_vectors is None else np.asarray(lattice_vectors, dtype=np.float64)
        self.periodic_dimensions = int(periodic_dimensions)
        self.k_point = None if k_point is None else np.asarray(k_point, dtype=np.float64)
        self.representatives = None if representatives is None else np.asarray(representatives, dtype=np.int64)
        occupied = orbital_count(self.atoms, self.potentials, unoccupied=False)
        # the unoccupied channels too where the occupied ones give fewer functions than the states asked for
        self.unoccupied = bool(states is not None and occupied < int(states))
        self._lock = threading.Lock()
        self._orbitals: AtomicOrbitals | None = None
        self.build_seconds = 0.0
        self.requests = 0
        # the guards of auto (atomic_start_source): the electron pairs of an unpolarized run and the spacing of a
        # group of levels (open_shell); None where the run does not say (a start built for a test)
        self.occupied_pairs: float | None = None
        self.level_tolerance = DEGENERACY_MINIMUM

    def function_count(self) -> int:
        """The functions of all the atoms (every atom of every orbit)."""

        count = getattr(self, "_function_count", None)
        if count is None:
            count = self._function_count = orbital_count(self.atoms, self.potentials, unoccupied=self.unoccupied)
        return int(count)

    def column_bound(self) -> int:
        """The functions of the atoms this start takes (one per orbit where it knows the orbits): no sector holds
        more."""

        bound = getattr(self, "_column_bound", None)
        if bound is None:
            indices = self._atom_indices()
            atoms = self.atoms if indices is None else [self.atoms[int(index)] for index in indices]
            bound = self._column_bound = orbital_count(atoms, self.potentials, unoccupied=self.unoccupied)
        return int(bound)

    def _atom_indices(self):
        if self.representatives is None or self.representatives.size != len(self.atoms):
            return None
        return np.flatnonzero(self.representatives == np.arange(len(self.atoms)))

    def orbitals(self, *, all_atoms: bool = False) -> AtomicOrbitals:
        from time import perf_counter

        if all_atoms:
            return build_atomic_orbitals(
                self.grid, self.atoms, self.potentials, lattice_vectors=self.lattice_vectors,
                periodic_dimensions=self.periodic_dimensions, k_point=self.k_point, unoccupied=self.unoccupied,
            )
        with self._lock:
            if self._orbitals is None:
                started = perf_counter()
                self._orbitals = build_atomic_orbitals(
                    self.grid, self.atoms, self.potentials, lattice_vectors=self.lattice_vectors,
                    periodic_dimensions=self.periodic_dimensions, k_point=self.k_point,
                    atom_indices=self._atom_indices(), unoccupied=self.unoccupied,
                )
                self.build_seconds += perf_counter() - started
            return self._orbitals

    def block(self, decomposition: Any = None, representation: int | None = None) -> sp.csc_matrix | None:
        """The host block of the orbitals in a sector, or on the full grid; ``None`` where none applies."""

        self.requests += 1
        if decomposition is None:
            return self.orbitals(all_atoms=False).block()
        if not sector_supported(decomposition, int(representation)):
            return None
        return sector_block(self.orbitals(), decomposition, int(representation))

    def release(self) -> None:
        with self._lock:
            self._orbitals = None


def canonical_ritz(
    overlap: np.ndarray, projected: np.ndarray, count: int, *, cutoff: float = OVERLAP_CUTOFF
) -> tuple[np.ndarray, np.ndarray]:
    """The lowest ``count`` Ritz pairs ``(theta, C)`` of ``A c = theta S c`` (host), after the canonical
    orthogonalization of ``S`` (directions below ``cutoff`` times its largest eigenvalue dropped); ``C^H S C = I``."""

    overlap = 0.5 * (overlap + overlap.conj().T)
    projected = 0.5 * (projected + projected.conj().T)
    values, vectors = np.linalg.eigh(overlap)
    largest = float(values[-1]) if values.size else 0.0
    kept = values > cutoff * max(largest, 1.0e-300)
    transform = vectors[:, kept] / np.sqrt(values[kept])[None, :]
    reduced = transform.conj().T @ projected @ transform
    reduced = 0.5 * (reduced + reduced.conj().T)
    theta, rotation = np.linalg.eigh(reduced)
    count = min(int(count), theta.size)
    return theta[:count], transform @ rotation[:, :count]


def host_atomic_ritz(operator: Any, block: sp.csc_matrix, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The lowest ``count`` Ritz pairs of ``operator`` in the span of ``block`` on the host: values and vectors."""

    dense = block.toarray()
    applied = np.asarray(operator @ dense)
    overlap = dense.conj().T @ dense
    projected = dense.conj().T @ applied
    theta, coefficients = canonical_ritz(overlap, projected, count)
    return theta, dense @ coefficients


__all__ = [
    "ATOMIC_START_DEFAULT",
    "ATOMIC_START_SIZE_SWITCH",
    "ATOMIC_START_SWITCH",
    "AtomicOrbitals",
    "AtomicStart",
    "AtomicStartWorse",
    "WORSE_SHARE",
    "WORSE_SPREAD_FLOOR",
    "atomic_start_worse",
    "OVERLAP_CUTOFF",
    "RANDOM_SHARE",
    "TAIL_NORM",
    "atomic_start_min_size",
    "atomic_start_requested",
    "atomic_start_shared",
    "atomic_start_setting",
    "build_atomic_orbitals",
    "canonical_ritz",
    "degeneracy_tolerance",
    "host_atomic_ritz",
    "open_shell",
    "orbital_count",
    "orbital_cutoff",
    "sector_block",
    "sector_supported",
]
