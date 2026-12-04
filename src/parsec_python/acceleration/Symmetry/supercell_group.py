"""The group of a periodic supercell at the Gamma point with its pure translations of order four.

The weighted sectors of a bulk cell (:func:`.axis_reflection.detect_point_group_reduction`) take the operations
``r -> R r + t`` of :func:`.axis_reflection._space_group_operations`: the signed permutations with the half-cell
translations of a cell that repeats a smaller one (order two, real characters) and, where these are all the pure
translations of the crystal, the operations whose translation is a fraction of the cell (the glides of diamond).
A cell of ``n x n x n`` cubes of a face-centred crystal with ``n`` even has more pure translations than the
half-cell ones: those of order four (the face centrings of a 2 x 2 x 2 cell of diamond; 32 translations, 8 of them
half-cell ones), whose characters are complex (``+-i``: the points of the Brillouin zone of the primitive cell
that are not their own inverse).  The group found was therefore Td x 8 = 192 operations for 64 atoms of diamond
(the glides do not close with the half-cell translations alone: ``(-C2z, d)^2`` is a face centring), not the 1536 of
Oh with the 32 translations, and Oh x 8 = 384 for a 2 x 2 x 2 cell of rock salt or of an fcc metal (of 1536).

The weighted plan (:func:`.orbital_groups.orbital_group_plan`) needs real one-dimensional characters of the solved
subgroup ``H`` only, not of ``G``: a representation of ``G`` must have one component in a sector of ``H``
(the partners at the other points of its star are the images under the cosets), so the full group may hold
translations of complex characters.  With them ``H`` grows (64 operations of the 2 x 2 x 2 diamond cell instead of
32, 128 of the rock-salt and fcc cells instead of 64) and merges more of its sectors: the rows times states solved
fall from 0.0098 to 0.0029 of the full basis for the 2 x 2 x 2 cell of diamond (0.0034 for zincblende), from
0.0049 to 0.0015 for rock salt and fcc, and from 0.0098 to 0.0034 for a 4 x 4 x 4 cell of diamond (its translations
of order four, a0 Z^3; the face centrings of order eight are left out, and with them the glides).

``PARSEC_PERIODIC_SUPERCELL_GROUP`` (:func:`supercell_group_setting`) chooses it: ``on`` (opt-in) takes the larger
group where its plan solves fewer rows times states (plus :data:`SECTOR_ENTRIES` per solved sector) than that of
before, for the inputs of :func:`supercell_group_wanted`; ``off`` (the default) keeps the group of before, bit for
bit.  The weighted levels are those of the full grid (the totals at 1e-9 Ry within 1.3e-10 Ry of the group of before
for diamond of 512 to 4096 atoms, Si and SiC of 512 and 1728).  The first steps of diamond of 4096 and 8000 atoms in
the larger group missed members of degenerate levels of a sector (the CHEBDAV first solve holds at most as many
members of a level as random vectors reached it), which ``PARSEC_CHEBDAV_COMPLETION=auto`` adds in one process (on
the ranks of the MPI runner, whose first counts are the even share, the first step of 4096 atoms held all members,
one level of a sector unconverged); with it the larger group took diamond of 4096 atoms from 51.6 to 16.3 s of SCF and
of 8000 atoms from 119.0 to 61.7 s (one A100, first runs), and the cells of 512
atoms gain 10 to 20 % of the SCF but lose that to the detection (0.6 to 1.5 s on the host).  It stays opt-in: Si4096
in the larger group kept two members of levels at the top of the valence band of one sector out of its first solve,
beyond the reach of the completion, and converged 2.08 Ry above the group of before.
"""

from __future__ import annotations

import os

import numpy as np

_SWITCH = "PARSEC_PERIODIC_SUPERCELL_GROUP"
#: The most operations of the larger group (its multiplication table and the plan search, a few seconds on a host
#: core at 1536: :func:`.orbital_groups.subgroup_classes`); a larger one keeps the group of before.
MAXIMUM_ORDER = 1536
#: The order of the pure translations taken (those of order dividing it): four, the face centrings of a 2 x 2 x 2
#: cell, whose real two-dimensional representations the plan's subgroups reach; the order-eight centrings of larger
#: cells would make groups beyond :data:`MAXIMUM_ORDER`.
TRANSLATION_ORDER = 4
#: The fixed cost of one solved sector per SCF step in grid points times states, in the choice between the larger
#: group and the group of before (:func:`supercell_sector_cost`); ``0`` compares the rows times states alone.
SECTOR_ENTRIES = 0


def supercell_group_setting() -> str:
    """``PARSEC_PERIODIC_SUPERCELL_GROUP``: ``off`` (the default) or ``on`` (opt-in; see the module docstring)."""

    value = os.environ.get(_SWITCH, "off").strip().lower() or "off"
    if value not in ("on", "off"):
        raise ValueError(f"{_SWITCH} must be on or off, not {value!r}")
    return value


def supercell_group_wanted(problem, spin_polarized: bool, mpi_context) -> bool:
    """Whether the weighted sectors of ``problem`` may take the larger group (``PARSEC_PERIODIC_SUPERCELL_GROUP=on``):
    the unpolarized semilocal orbitals of a bulk cell (LDA, GGA, a libxc LDA or GGA, smearing, forces), in one
    process or on the ranks of an MPI run (``mpi_context``), whose ranks take the group of before where they cannot
    divide the sectors of the larger one (``driver._ranks_divide_sectors``).  Spin, exact exchange, meta-GGA,
    LDA+U, ``occup.in`` and ``Fix_Number_Eigenvalues`` read the partners of the weighted states in ways not
    validated with translations of complex characters; they keep the group of before."""

    if supercell_group_setting() != "on":
        return False
    if spin_polarized:
        return False
    if getattr(problem, "periodic_cell", None) is None:
        return False
    if int(getattr(getattr(problem, "grid", None), "periodicity", 3)) != 3:
        return False
    scf = getattr(problem, "scf", None)
    if scf is None:
        return False
    for flag in ("is_hybrid", "is_meta_gga", "noncollinear", "self_consistent_spin_orbit"):
        if bool(getattr(scf, flag, False)):
            return False
    if getattr(scf, "fixed_occupations", None) is not None:
        return False
    if any(getattr(item, "has_hubbard", False) for item in getattr(problem, "pseudopotentials", {}).values()):
        return False
    if getattr(getattr(problem, "eigensolver", None), "fixed_state_count", False):
        return False
    return True


def _whole_steps(values: np.ndarray, steps: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """``(rounded, whole)``: ``values`` (bohr) in grid steps, rounded, and whether each row is whole steps to the
    limit of :func:`.axis_reflection._translations_mapping`."""

    in_steps = values / steps
    rounded = np.rint(in_steps)
    limit = 1.0e-6 if tolerance <= 1.0e-7 else np.maximum(1.0e-6, 2.5 * tolerance / np.asarray(steps, dtype=np.float64))
    return rounded.astype(np.int64), np.all(np.abs(in_steps - rounded) <= limit, axis=1)


def pure_translations(grid, species: dict, trees: dict, *, atom_tolerance: float) -> list[np.ndarray] | None:
    """The pure translations of the atoms whose order divides :data:`TRANSLATION_ORDER` (grid steps modulo the
    counts, the zero first, then ascending), or ``None`` where the grid takes none of them.

    A translation carries the first atom of the smallest species onto an atom of it: the candidates are the
    differences, kept where they are whole steps of that order, then those that carry a few atoms of every species
    near atoms of it, and the survivors are matched in full."""

    from .axis_reflection import (
        _atoms_are_invariant_operation,
        _cell_steps,
        _lattice_period,
        _sampled_translations,
    )

    period = _lattice_period(grid)
    counts = np.asarray(grid.points_per_axis, dtype=np.int64)
    steps = _cell_steps(grid)
    symbol = min(species, key=lambda name: (len(species[name]), name))
    positions = species[symbol]
    differences = positions - positions[0]
    differences = differences - period * np.floor(differences / period)
    rounded, whole = _whole_steps(differences, steps, atom_tolerance)
    rows = np.mod(rounded[whole], counts)
    rows = rows[np.all(np.mod(TRANSLATION_ORDER * rows, counts) == 0, axis=1)]
    rows = np.unique(rows, axis=0).reshape(-1, 3)
    radius = 2.0 * (atom_tolerance * (1.0 + 1.0e-9) + 1.0e-12)
    rows = _sampled_translations(species, trees, np.eye(3), period, steps, rows, radius, symbol)
    # The translations that map the atoms form a group: a candidate in the group the accepted ones generate needs no
    # matching of its own (the 64 of a 4 x 4 x 4 cell of diamond from three matched in full).
    closure = {(0, 0, 0)}
    for row in rows:
        key = tuple(int(v) for v in row)
        if key in closure:
            continue
        if not _atoms_are_invariant_operation(species, np.eye(3), atom_tolerance, period, row * steps):
            continue
        frontier = list(closure)
        while frontier:
            fresh = []
            for element in frontier:
                total = tuple(int(v) for v in np.mod(np.asarray(element) + row, counts))
                if total not in closure:
                    closure.add(total)
                    fresh.append(total)
            frontier = fresh
    found = sorted(closure)
    if found[0] != (0, 0, 0):
        return None
    return [np.asarray(element, dtype=np.int64) for element in found]


def affine_table(matrices, shifts, counts) -> np.ndarray:
    """The multiplication table of the operations ``(R_i, t_i)`` (signed permutations, translations in grid steps
    modulo ``counts``) as :func:`.orbital_groups.multiplication_table` of their affine matrices gives it, from
    ``(R_i R_j, t_i + R_i t_j)``; raises ``ValueError`` where they are not closed or not distinct."""

    counts = np.asarray(counts, dtype=np.int64)
    rotations = np.asarray(matrices, dtype=np.int64).reshape(-1, 3, 3)
    translations = np.mod(np.asarray(shifts, dtype=np.int64).reshape(-1, 3), counts)
    order = rotations.shape[0]
    distinct, label = np.unique(rotations.reshape(order, 9), axis=0, return_inverse=True)
    label = np.asarray(label, dtype=np.int64).reshape(-1)
    distinct = distinct.reshape(-1, 3, 3)
    products = np.einsum("aij,bjk->abik", distinct, distinct).reshape(-1, 9)
    position = {row.tobytes(): index for index, row in enumerate(distinct.reshape(-1, 9))}
    rotation_table = np.array([position.get(row.tobytes(), -1) for row in products], dtype=np.int64)
    if np.any(rotation_table < 0):
        raise ValueError("the operations are not closed under multiplication")
    rotation_table = rotation_table.reshape(distinct.shape[0], distinct.shape[0])
    radix = np.array([counts[1] * counts[2], counts[2], 1], dtype=np.int64)
    span = int(np.prod(counts))
    codes = label * span + translations @ radix
    order_of = np.argsort(codes, kind="stable")
    sorted_codes = codes[order_of]
    if np.any(np.diff(sorted_codes) == 0):
        raise ValueError("the operations are not distinct")
    table = np.empty((order, order), dtype=np.int64)
    for i in range(order):
        moved = np.mod(translations[i][None, :] + translations @ rotations[i].T, counts)
        product_codes = rotation_table[label[i], label] * span + moved @ radix
        found = np.searchsorted(sorted_codes, product_codes)
        found = np.minimum(found, order - 1)
        if np.any(sorted_codes[found] != product_codes):
            raise ValueError("the operations are not closed under multiplication")
        table[i] = order_of[found]
    return table


def supercell_operations(grid, atoms, matrices, shifts, *, atom_tolerance: float, lattice_tolerance: float):
    """``(matrices, shifts, table, half)`` of the larger group of a bulk cell, or ``None`` where it has no more
    operations than ``matrices`` / ``shifts`` (those of :func:`.axis_reflection._space_group_operations`, a group) or
    more than :data:`MAXIMUM_ORDER`.

    The operations are ``(R, t_R + tau)`` for every pure translation ``tau`` of :func:`pure_translations` and every
    signed permutation ``R`` with a translation ``t_R`` that maps the atoms: those of ``matrices`` with theirs, and the
    others where :func:`.axis_reflection._translations_mapping` decides one (the glides of diamond); where these do
    not close into a group (the glides of a cell whose face centrings are of order eight) the operations of
    ``matrices`` alone, which always do (the translations of order four are mapped onto each other by every ``R``).
    The identity comes first, then the pure translations; ``half`` are the indices of those of order two (a normal
    subgroup of real characters: ``required`` of the plan).
    """

    from .axis_reflection import (
        _UNDECIDED,
        _candidate_operations,
        _cell_steps,
        _general_frame_operations,
        _integer_operation_parameters,
        _lattice_period,
        _periodic_row_major,
        _positions_by_species,
        _translations_mapping,
        confined_grid,
    )

    if not atoms or _lattice_period(grid) is None or confined_grid(grid) or not _periodic_row_major(grid):
        return None
    if _general_frame_operations(grid):
        return None
    counts = np.asarray(grid.points_per_axis, dtype=np.int64)
    species = _positions_by_species(atoms)
    trees: dict = {}
    translations = pure_translations(grid, species, trees, atom_tolerance=atom_tolerance)
    if translations is None:
        return None
    base_matrices = [np.asarray(matrix, dtype=np.int8) for matrix in matrices]
    base_shifts = [np.mod(np.asarray(shift, dtype=np.int64), counts) for shift in shifts]
    base_pure = sum(1 for matrix in base_matrices if np.array_equal(matrix, np.eye(3)))
    if len(translations) <= base_pure:
        return None
    period = _lattice_period(grid)
    steps = _cell_steps(grid)
    # one translation per point operation: those of the group of before, then a search for the others
    chosen: list[tuple[np.ndarray, np.ndarray]] = []
    seen = set()
    for matrix, shift in zip(base_matrices, base_shifts):
        key = matrix.tobytes()
        if key not in seen:
            seen.add(key)
            chosen.append((matrix, shift))
    base_count = len(chosen)
    for operation in _candidate_operations(grid):
        matrix = np.asarray(operation, dtype=np.int8)
        if matrix.tobytes() in seen or _integer_operation_parameters(grid, matrix, lattice_tolerance) is None:
            continue
        found = _translations_mapping(species, trees, matrix, period, steps, counts, atom_tolerance)
        if found is _UNDECIDED or not found:
            continue
        seen.add(matrix.tobytes())
        chosen.append((matrix, np.mod(np.asarray(found[0], dtype=np.int64), counts)))
    for point_parts in (chosen, chosen[:base_count]):
        if len(point_parts) * len(translations) > MAXIMUM_ORDER:
            continue
        found_matrices, found_shifts = [], []
        for matrix, shift in point_parts:
            for translation in translations:
                found_matrices.append(matrix)
                found_shifts.append(np.mod(shift + translation, counts))
        # the identity first, then the pure translations (the first point part is the identity's, zero translation)
        if not (np.array_equal(found_matrices[0], np.eye(3)) and not np.any(found_shifts[0])):
            return None
        try:
            table = affine_table(found_matrices, found_shifts, counts)
        except ValueError:
            continue
        if len(found_matrices) <= len(base_matrices):
            return None
        half = tuple(
            index
            for index in range(len(translations))
            if not np.any(np.mod(2 * found_shifts[index], counts))
        )
        return found_matrices, found_shifts, table, half
    return None


def _solved(plan) -> int:
    """The solved sectors of ``plan``: its units of irreducible representations where it has them."""

    units = getattr(plan, "units", None)
    return len(units) if units else len(plan.characters)


def supercell_sector_cost(problem, grid_size: int) -> float:
    """The fixed cost of one solved sector in units of the grid points times states of ``problem``
    (:data:`SECTOR_ENTRIES` over the basis), with which :func:`extended_plan` compares the larger group with the group
    of before; ``0`` where the states are not known."""

    if SECTOR_ENTRIES <= 0:
        return 0.0
    from ..SCF.gamma_hybrid_route import _states

    try:
        basis = int(grid_size) * int(_states(problem))
    except (AttributeError, OSError, TypeError, ValueError):
        return 0.0
    return float(SECTOR_ENTRIES) / float(basis) if basis > 0 else 0.0


def extended_plan(grid, atoms, candidates, shifts, plan, *, atom_tolerance: float, lattice_tolerance: float,
                  units, sector_cost: float, comparison_cost: float = 0.0):
    """``(candidates, shifts, table, plan)`` of the larger group where its plan costs less than ``plan`` (the rows
    times states of the least plan, plus the larger of ``sector_cost`` and ``comparison_cost`` per solved sector,
    :func:`supercell_sector_cost`), else ``None``."""

    from .orbital_groups import orbital_group_plan

    found = supercell_operations(
        grid, atoms, candidates, shifts, atom_tolerance=atom_tolerance, lattice_tolerance=lattice_tolerance
    )
    if found is None:
        return None
    matrices, translations, table, half = found
    from .axis_reflection import _affine_matrix

    elements = [_affine_matrix(matrix, shift) for matrix, shift in zip(matrices, translations)]
    counts = np.asarray(grid.points_per_axis, dtype=np.int64)
    larger = orbital_group_plan(
        elements, modulus=counts, required=half, units=units, table=table, classes=True,
        **({} if sector_cost <= 0.0 else {"sector_cost": sector_cost}),
    )
    per_sector = max(sector_cost, comparison_cost, 0.0)
    before = float(plan.cost) + per_sector * _solved(plan)
    after = float(larger.cost) + per_sector * _solved(larger)
    if not after < before - 1.0e-12:
        return None
    return matrices, translations, table, larger


__all__ = [
    "MAXIMUM_ORDER",
    "TRANSLATION_ORDER",
    "affine_table",
    "extended_plan",
    "pure_translations",
    "supercell_group_setting",
    "supercell_group_wanted",
    "supercell_operations",
]
