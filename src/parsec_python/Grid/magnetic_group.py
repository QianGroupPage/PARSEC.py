"""The magnetic group of the initial moments and the irreducible k-point wedge of magnetic spinors.

A spinor state with a magnetization ``m(r)`` (non-collinear magnetism, or collinear spin with spin-orbit coupling) is
not invariant under time reversal ``T``, which turns ``m`` over, nor under every operation of the space group of the
atoms: an operation ``g: r -> U r + c`` turns an axial vector with its proper part ``U' = det(U) U``.  Its magnetic
group consists of the operations of the space group that carry the moment of every atom onto that of its image,
either alone (``m_(g a) = U' m_a``, a unitary element) or followed by time reversal (``m_(g a) = -U' m_a``, the
antiunitary element ``g T``).  In Fe with the moment along ``z`` 8 of the 16 operations of ``4/mm'm'`` are
antiunitary (the two-fold rotations perpendicular to ``z`` and the mirrors containing it, times ``T``); in an
antiferromagnet a translation that carries the up atoms onto the down ones belongs to it times ``T``.

A unitary element maps the Bloch states of ``k`` onto those of ``R k`` (``R`` its rotation in reciprocal space), an
antiunitary one onto those of ``-R k``, with the same levels; the irreducible wedge of a Monkhorst-Pack mesh under
the group of the rotations ``s_g R_g`` (``s_g = 1`` for a unitary element, ``-1`` for an antiunitary one) then gives
the energy of the whole mesh where the density and the magnetization are averaged over the magnetic group:

``n(r) <- (1/|G|) sum_g n(g r)``, ``m(r) <- (1/|G|) sum_g s_g U'_g^T m(g r)``

(the axial average; :func:`symmetrize_magnetic`).  This is Quantum ESPRESSO's ``t_rev`` (``sgam_at_mag``: the
operations that keep the starting magnetization, alone or with time reversal) and spglib's magnetic symmetry with
time-reversal flags (Shinohara, Togo and Tanaka, Acta Cryst. A 79, 390 (2023)), built here from the equations above.
With collinear spin along ``z`` (the spin-polarized spin-orbit loop, whose field is ``delta sigma_z``) only the
operations whose proper part maps ``z`` onto ``+-z`` take part, and an element exchanges the two spin channels where
``s_g (U'_g z . z) = -1`` (:func:`symmetrize_collinear_channels`).  Where every moment is zero the group is the space
group with time reversal (``T`` and every ``g T`` keep the moments), the wedge that of non-magnetic spin-orbit
coupling, and the magnetization average zero, also where the identity alone keeps the cell (the time-reversal pairs of
the mesh); on a shifted mesh that ``k -> -k`` does not keep, the unitary elements that keep it alone
(:func:`mesh_keeping_elements`).  The pure translations of a supercell are averaged apart from the cosets they form
(:func:`compact_translations`).

``PARSEC_MAGNETIC_KPOINT_WEDGE`` (:func:`magnetic_kpoint_wedge_setting`) decides whether the default routines reduce
the mesh of magnetic spinors so; the symmetry search, its candidates (the operations that map the grid, the mesh and
the grid's finite-difference operators onto themselves) and its notes are
:func:`parsec_python.Input.parsec_input._default_routines_magnetic_wedge`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .point_group import ScalarSymmetrization, gathered_images
from .space_group import SpaceGroup

MAGNETIC_KPOINT_WEDGE_ENV = "PARSEC_MAGNETIC_KPOINT_WEDGE"
#: The value of PARSEC_MAGNETIC_KPOINT_WEDGE without the variable.
MAGNETIC_KPOINT_WEDGE_DEFAULT = "auto"
MAGNETIC_KPOINT_FORCE_WEDGE_ENV = "PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE"
#: The value of PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE without the variable.
MAGNETIC_KPOINT_FORCE_WEDGE_DEFAULT = "auto"
#: The largest deviation of a moment of an image from the turned moment, relative to the largest moment, that keeps
#: an operation in the magnetic group.
MOMENT_TOLERANCE = 1.0e-6


def magnetic_kpoint_wedge_setting() -> str:
    """``PARSEC_MAGNETIC_KPOINT_WEDGE``: the Monkhorst-Pack mesh of magnetic spinors on the default routines.

    * ``auto`` (default): a single point of a bulk cell with non-collinear magnetism or with collinear spin and
      self-consistent spin-orbit coupling, whose density is averaged (``Symmetrize_Charge_Density``, true by default
      on these routines' k-point path) reduces its mesh to the irreducible wedge of the magnetic group of its initial
      moments (:func:`magnetic_space_group`, among the operations that map the grid, the mesh and the grid's
      finite-difference operators onto themselves), the density and the magnetization averaged over that group
      (:func:`symmetrize_magnetic`, :func:`symmetrize_collinear_channels`).  A mesh with a ``Monkhorst_Pack_Shift``
      block (and an explicit ``Symmetrize_Charge_Density: .true.``) reaches these routines only under
      ``Use_Fortran_Routines: .false.``.  The forces and ``bfgs`` / ``simple`` relaxations of non-collinear magnetism
      take it under :func:`magnetic_kpoint_force_wedge_setting`.  The symmetric state is not tested for stability by
      default: as Quantum ESPRESSO and VASP do, the run keeps the magnetic group of its start moments
      (``PARSEC_MAGNETIC_WEDGE_STABILITY=on`` tests it, :mod:`parsec_python.acceleration.SCF.magnetic_wedge_stability`).
    * ``off``: the whole mesh, as before, bit for bit.

    Any other value is refused before the SCF."""

    value = os.environ.get(MAGNETIC_KPOINT_WEDGE_ENV, MAGNETIC_KPOINT_WEDGE_DEFAULT).strip().lower()
    value = value or MAGNETIC_KPOINT_WEDGE_DEFAULT
    if value not in ("auto", "off"):
        raise ValueError(f"{MAGNETIC_KPOINT_WEDGE_ENV} must be auto or off, got {value!r}")
    return value


def magnetic_kpoint_force_wedge_setting() -> str:
    """``PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE``: the forces and relaxations of magnetic spinors on the wedge of
    ``PARSEC_MAGNETIC_KPOINT_WEDGE``.

    * ``auto`` (default): the forces of a single point and a ``bfgs`` or ``simple`` relaxation take that wedge, of the
      elements of the magnetic group that also map the movable atoms onto movable ones (:func:`movable_subgroup`);
      the nonlocal force of each k-point is weighted by its own weight and the forces are completed and averaged over
      every element (:func:`every_element`; a unitary element and one with time reversal turn a force alike, by
      their spatial part), which keeps a relaxed structure in the group.  Molecular dynamics and ``manual``
      movements keep the whole mesh (they use no symmetry, as PARSEC).
    * ``off``: forces and moving atoms keep the whole mesh, as before, bit for bit.

    ``PARSEC_MAGNETIC_KPOINT_WEDGE=off`` and ``PARSEC_KPOINT_FORCE_WEDGE=off`` keep the whole mesh too.  Any other
    value is refused before the SCF."""

    value = os.environ.get(MAGNETIC_KPOINT_FORCE_WEDGE_ENV, MAGNETIC_KPOINT_FORCE_WEDGE_DEFAULT).strip().lower()
    value = value or MAGNETIC_KPOINT_FORCE_WEDGE_DEFAULT
    if value not in ("auto", "off"):
        raise ValueError(f"{MAGNETIC_KPOINT_FORCE_WEDGE_ENV} must be auto or off, got {value!r}")
    return value


@dataclass(frozen=True)
class MagneticSpaceGroup(SpaceGroup):
    """The operations of a space group that keep the moments, alone or with time reversal (see the module text).

    The fields of :class:`~parsec_python.Grid.space_group.SpaceGroup` hold the spatial operations (what the density,
    the forces and every scalar field are averaged over); ``signs`` holds ``s_g`` of each: ``1`` where ``g`` keeps the
    moments, ``-1`` where ``g T`` does.  ``time_reversal`` marks the group of zero moments, where both do (``signs``
    are then all ``1`` and every element also comes with ``T``).  ``axis`` is the spin axis of a collinear loop (the
    unit vector the operations map onto ``+-axis``), ``None`` for non-collinear magnetism.

    ``translation_count``: the first that many operations are the pure translations of the group that keep the moments
    alone (the cells of a supercell, a normal subgroup ``T``; the identity first), the others one element of each other
    coset of ``T`` (:func:`compact_translations`): the group is every product of one of them with an element of
    ``T`` (:attr:`element_count` elements), and the averages first average over ``T`` and then over the cosets.  ``1``
    where every element is held."""

    signs: tuple[int, ...] = ()
    time_reversal: bool = False
    axis: tuple[float, float, float] | None = None
    translation_count: int = 1

    @property
    def sign_array(self) -> np.ndarray:
        """``(order,)`` the ``s_g`` as floats."""

        return np.asarray(self.signs, dtype=np.float64).reshape(-1)

    @property
    def coset_indices(self) -> list[int]:
        """The operations of one element of each coset of the translations: the identity and those after them."""

        return [0, *range(int(self.translation_count), self.order)]

    @property
    def element_count(self) -> int:
        """The elements of the group (the operations held where :attr:`translation_count` is one)."""

        return int(self.translation_count) * len(self.coset_indices)

    @property
    def antiunitary_count(self) -> int:
        """The elements ``g T`` of the group (every element where :attr:`time_reversal`)."""

        if self.time_reversal:
            return self.element_count
        return int(self.translation_count) * int(sum(1 for index in self.coset_indices if self.signs[index] < 0))

    @property
    def axial_matrices(self) -> np.ndarray:
        """``(order, 3, 3)``: the Cartesian ``U' = det(U) U`` of every operation (how it turns a moment)."""

        rotations = np.asarray(self.cartesian_rotations, dtype=np.float64).reshape(-1, 3, 3)
        determinants = np.rint(np.linalg.det(rotations))
        return determinants[:, None, None] * rotations

    def kpoint_rotations(self) -> np.ndarray:
        """``(m, 3, 3)`` integer rotations of the k-points (reciprocal-lattice coordinates): ``s_g G_g`` of every
        element (``G = transpose(M)``), each once, the identity first; with :attr:`time_reversal` the ``G_g`` alone
        (the caller adds ``-G_g`` through time reversal)."""

        found: list[np.ndarray] = []
        keys: set[bytes] = set()
        signs = np.ones(self.order, dtype=np.int64) if self.time_reversal else np.asarray(self.signs, dtype=np.int64)
        for sign, rotation in zip(signs, self.reciprocal_rotations):
            matrix = (int(sign) * np.asarray(rotation, dtype=np.int64)).astype(np.int64)
            key = matrix.tobytes()
            if key in keys:
                continue
            keys.add(key)
            found.append(matrix)
        identity = np.eye(3, dtype=np.int64)
        found.sort(key=lambda matrix: 0 if np.array_equal(matrix, identity) else 1)
        return np.asarray(found, dtype=np.int64).reshape(-1, 3, 3)


#: The most atoms for which :func:`with_every_translation` searches the translations of every rotation (above it the
#: group keeps one translation per rotation, as the search of the space group finds it).
TRANSLATION_SEARCH_ATOMS = 128


def with_every_translation(group: SpaceGroup, lattice_vectors, atoms, counts, shift, *,
                           tolerance: float = 1.0e-6) -> SpaceGroup:
    """``group`` with every fractional translation of each of its rotations that maps the atoms (by their labels) and
    the grid (``counts`` points along the lattice vectors, ``shift`` the offset of the first point in steps) onto
    themselves, the identity first.

    The search of the space group keeps one translation per rotation; an antiferromagnet has more that matter: the
    translation that carries the up atoms onto the down ones belongs to the magnetic group times time reversal (it
    maps ``k`` onto ``-k``), the identity with no translation alone.  The candidates of a rotation ``M`` are
    ``t = f_0 - M^-1 f_j`` for every atom ``j`` labelled as atom ``0`` (``T(f) = M (f - t)``, lattice coordinates).
    Above :data:`TRANSLATION_SEARCH_ATOMS` atoms ``group`` is returned as it is."""

    from .space_group import SYMMETRY_TOLERANCE

    lattice = np.asarray(lattice_vectors, dtype=np.float64).reshape(3, 3)
    if len(atoms) > TRANSLATION_SEARCH_ATOMS or len(atoms) == 0:
        return group
    inverse = np.linalg.inv(lattice)
    positions = np.array([np.asarray(atom.position, dtype=np.float64) for atom in atoms]).reshape(-1, 3)
    fractions = positions @ inverse
    labels = np.array([atom.symbol for atom in atoms])
    first = labels == labels[0]
    n = np.asarray(counts, dtype=np.float64).reshape(3)
    s = np.asarray(shift, dtype=np.float64).reshape(3)
    corners = (np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.float64) + s) / n

    def wrapped(values):
        return values - np.rint(values)

    def maps_atoms(matrix, translation) -> bool:
        mapped = (fractions - translation) @ matrix.T
        # (atom 0 first: the candidate maps it onto an atom by construction, the others decide)
        for label in np.unique(labels):
            members = labels == label
            difference = wrapped(mapped[members][:, None, :] - fractions[members][None, :, :])
            close = np.max(np.abs(difference), axis=2) <= tolerance
            if not (np.all(close.sum(axis=1) == 1) and np.all(close.sum(axis=0) == 1)):
                return False
        return True

    def maps_grid(matrix, translation) -> bool:
        target = ((corners - translation) @ matrix.T) * n - s
        return bool(np.max(np.abs(target - np.rint(target))) <= 1.0e-6)

    def folded(translation):
        translation = translation - np.floor(translation + 1.0e-9)
        return np.where(np.abs(translation) < 1.0e-9, 0.0, translation)

    def searched(matrix, first_only: bool) -> list[np.ndarray]:
        found: list[np.ndarray] = []
        for target in fractions[first]:
            translation = folded(fractions[0] - np.linalg.solve(matrix, target))
            if any(np.max(np.abs(wrapped(translation - other))) <= tolerance for other in found):
                continue
            if maps_grid(matrix, translation) and maps_atoms(matrix, translation):
                found.append(translation)
                if first_only:
                    break
        return found

    # the pure translations (those of the identity); the translations of any other rotation are one of them plus
    # each pure translation ((M, t) (1, u) = (M, t + u) maps the atoms and the grid where both factors do)
    pure = searched(np.eye(3), False)
    rotations, translations, cartesian, names, numbers = [], [], [], [], []
    for rotation, cartesian_rotation, label, number in zip(
        group.rotations, group.cartesian_rotations, group.labels, group.candidate_numbers
    ):
        matrix = np.asarray(rotation, dtype=np.float64)
        if np.array_equal(matrix, np.eye(3)):
            found = pure
        else:
            one = searched(matrix, True)
            found = [folded(one[0] + shift) for shift in pure] if one else []
        for translation in found:
            rotations.append(rotation)
            translations.append(tuple(float(value) for value in translation))
            cartesian.append(cartesian_rotation)
            names.append(label)
            numbers.append(number)
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    order = sorted(
        range(len(rotations)),
        key=lambda index: 0 if (rotations[index] == identity and not any(translations[index])) else 1,
    )
    if not order or not (rotations[order[0]] == identity and not any(translations[order[0]])):
        return group
    if len(order) == group.order:
        return group
    last = translations[order[-1]]
    return SpaceGroup(
        rotations=tuple(rotations[index] for index in order),
        translations=tuple(translations[index] for index in order),
        cartesian_rotations=tuple(cartesian[index] for index in order),
        labels=tuple(names[index] for index in order),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(numbers[index] for index in order),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
    )


def atom_moments(atoms, specifications, *, axis=None) -> np.ndarray:
    """``(atoms, 3)`` initial moments: ``Initial_Spin_Polarization`` of the species times the ``Initial_NCL_Moment``
    of the atom (zero for an atom without one), or with ``axis`` (a collinear loop) the polarization of the species
    along that axis."""

    rows = []
    for atom in atoms:
        polarization = float(getattr(specifications[atom.symbol], "initial_spin_polarization", 0.0) or 0.0)
        if axis is not None:
            rows.append(polarization * np.asarray(axis, dtype=np.float64))
        elif getattr(atom, "initial_moment", None) is not None:
            rows.append(polarization * np.asarray(atom.initial_moment, dtype=np.float64))
        else:
            rows.append(np.zeros(3))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def magnetic_space_group(group: SpaceGroup, atom_images: np.ndarray, moments, *, axis=None,
                         tolerance: float = MOMENT_TOLERANCE) -> MagneticSpaceGroup:
    """The magnetic group of ``moments`` (``(atoms, 3)``, Cartesian) among the operations of ``group``.

    ``atom_images`` is ``(order, atoms)``: the atom each operation maps every atom onto
    (:func:`~parsec_python.Grid.space_group.space_group_atom_images`).  An operation is kept with ``s = 1`` where
    ``m_(g a) = U' m_a`` for every atom and with ``s = -1`` where ``m_(g a) = -U' m_a``, both within ``tolerance``
    times the largest moment; ``axis`` (a collinear loop) keeps only those whose proper part maps the axis onto
    ``+-axis``.  Where every moment is zero every operation is kept, with time reversal."""

    moments = np.asarray(moments, dtype=np.float64).reshape(-1, 3)
    images = np.asarray(atom_images, dtype=np.int64).reshape(group.order, -1)
    if images.shape[1] != moments.shape[0]:
        raise ValueError("one moment per atom is required")
    rotations = np.asarray(group.cartesian_rotations, dtype=np.float64).reshape(-1, 3, 3)
    scale = float(np.max(np.linalg.norm(moments, axis=1), initial=0.0))
    unit = None if axis is None else np.asarray(axis, dtype=np.float64) / float(np.linalg.norm(axis))
    zero = scale == 0.0
    kept: list[int] = []
    signs: list[int] = []
    for index in range(group.order):
        proper = float(np.rint(np.linalg.det(rotations[index]))) * rotations[index]
        if unit is not None and abs(abs(float(unit @ proper @ unit)) - 1.0) > 1.0e-8:
            # a collinear loop: the operation turns the spin axis onto another direction
            continue
        if zero:
            kept.append(index)
            signs.append(1)
            continue
        turned = moments @ proper.T
        imaged = moments[images[index]]
        if float(np.max(np.abs(imaged - turned), initial=0.0)) <= tolerance * scale:
            kept.append(index)
            signs.append(1)
        elif float(np.max(np.abs(imaged + turned), initial=0.0)) <= tolerance * scale:
            kept.append(index)
            signs.append(-1)
    if not kept or kept[0] != 0:
        raise ValueError("the first operation of the space group must be the identity")
    from .space_group import SYMMETRY_TOLERANCE

    last = group.translations[kept[-1]]
    return MagneticSpaceGroup(
        rotations=tuple(group.rotations[index] for index in kept),
        translations=tuple(group.translations[index] for index in kept),
        cartesian_rotations=tuple(group.cartesian_rotations[index] for index in kept),
        labels=tuple(group.labels[index] for index in kept),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(group.candidate_numbers[index] for index in kept),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
        signs=tuple(signs),
        time_reversal=zero,
        axis=None if unit is None else tuple(float(value) for value in unit),
    )


def mesh_keeping_elements(group: MagneticSpaceGroup, dimensions, shift, *, tolerance: float = 1.0e-8):
    """The elements of ``group`` whose k-point rotation ``s_g G_g`` maps the Monkhorst-Pack mesh onto itself (the
    k-points ``(i + s)/n``), as a :class:`MagneticSpaceGroup` (``group`` itself where all do).  A unitary element whose
    ``G`` maps the mesh keeps it; an antiunitary one needs ``-G`` to (a shift other than 0 or 1/2 is not symmetric
    under ``k -> -k``).  The elements kept form a group: those of a set of k-point maps that keep the mesh do.  The
    group of zero moments (:attr:`MagneticSpaceGroup.time_reversal`) on a mesh that ``k -> -k`` does not keep (a shift
    of a quarter) loses time reversal: its unitary elements whose ``G`` keeps the mesh remain, and the magnetization
    is averaged over them as over those of moments (the mesh without ``-k`` need not give zero)."""

    from dataclasses import replace

    counts = np.asarray([int(value) for value in dimensions], dtype=np.float64)
    offsets = np.asarray([float(value) for value in shift], dtype=np.float64)
    corners = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.float64)
    points = (corners + offsets) / counts

    def keeps(matrix) -> bool:
        target = (points @ np.asarray(matrix, dtype=np.float64).T) * counts - offsets
        return bool(np.max(np.abs(target - np.rint(target))) <= tolerance)

    if group.time_reversal and not keeps(-np.eye(3)):
        group = replace(group, time_reversal=False, signs=tuple(1 for _ in range(group.order)))
    kept = []
    for index, rotation in enumerate(group.reciprocal_rotations):
        signs = (1, -1) if group.time_reversal else (int(group.signs[index]),)
        if all(keeps(sign * rotation) for sign in signs):
            kept.append(index)
    if len(kept) == group.order:
        return group
    return element_subset(group, kept)


def element_subset(group: MagneticSpaceGroup, kept) -> MagneticSpaceGroup:
    """The elements ``kept`` (indices, the identity first) of ``group``, as a :class:`MagneticSpaceGroup` (every
    translation of :attr:`MagneticSpaceGroup.translation_count` kept, as every subgroup of these callers keeps them)."""

    from .space_group import SYMMETRY_TOLERANCE

    kept = [int(index) for index in kept]
    if not kept or kept[0] != 0:
        raise ValueError("a subset of a magnetic group keeps its identity first")
    translations_kept = sum(1 for index in kept if index < group.translation_count)
    if translations_kept != group.translation_count and group.translation_count > 1:
        raise ValueError("a subset of a magnetic group keeps all of its pure translations")
    last = group.translations[kept[-1]]
    return MagneticSpaceGroup(
        rotations=tuple(group.rotations[index] for index in kept),
        translations=tuple(group.translations[index] for index in kept),
        cartesian_rotations=tuple(group.cartesian_rotations[index] for index in kept),
        labels=tuple(group.labels[index] for index in kept),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(group.candidate_numbers[index] for index in kept),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
        signs=tuple(group.signs[index] for index in kept),
        time_reversal=group.time_reversal,
        axis=group.axis,
        translation_count=translations_kept,
    )


def compact_translations(group: MagneticSpaceGroup, *, tolerance: float = 1.0e-6) -> MagneticSpaceGroup:
    """``group`` with its pure translations that keep the moments alone (``T``, a normal subgroup: the cells of a
    supercell) first and one element of every other coset of ``T`` after them (``translation_count``).

    ``(M, t)`` times a translation ``(1, u)`` of ``T`` is ``(M, t + u)``, so a coset holds the elements of one rotation
    and sign whose translations differ by those of ``T``.  The average over the group is the average over ``T``
    followed by that over the cosets (``P_G = P_C P_T``, ``T`` normal), which costs ``|T| + |G|/|T|`` images of the
    grid in place of ``|G|``: a 4 x 4 x 4 supercell of bcc Fe holds 2,048 elements, 128 translations and 16 cosets.
    Where ``T`` is the identity alone, or the cosets do not come out even, ``group`` is returned as it is."""

    from .space_group import SYMMETRY_TOLERANCE

    if group.translation_count > 1:
        return group
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    pure = [index for index in range(group.order) if group.rotations[index] == identity
            and (group.time_reversal or group.signs[index] > 0)]
    if len(pure) <= 1 or pure[0] != 0 or group.order % len(pure):
        return group
    shifts = np.asarray([group.translations[index] for index in pure], dtype=np.float64)

    def key(index: int) -> tuple:
        moved = np.asarray(group.translations[index], dtype=np.float64)[None, :] + shifts
        moved = moved - np.floor(moved + tolerance)
        rows = sorted(tuple(int(value) for value in np.rint(row / tolerance)) for row in moved)
        return (group.rotations[index], int(group.signs[index]), rows[0])

    pure_set = set(pure)
    seen: set = set()
    cosets: list[int] = []
    for index in range(group.order):
        if index in pure_set:
            continue
        found = key(index)
        if found in seen:
            continue
        seen.add(found)
        cosets.append(index)
    if len(pure) * (len(cosets) + 1) != group.order:
        return group
    order = pure + cosets
    last = group.translations[order[-1]]
    return MagneticSpaceGroup(
        rotations=tuple(group.rotations[index] for index in order),
        translations=tuple(group.translations[index] for index in order),
        cartesian_rotations=tuple(group.cartesian_rotations[index] for index in order),
        labels=tuple(group.labels[index] for index in order),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(group.candidate_numbers[index] for index in order),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
        signs=tuple(group.signs[index] for index in order),
        time_reversal=group.time_reversal,
        axis=group.axis,
        translation_count=len(pure),
    )


def every_element(group: MagneticSpaceGroup, *, tolerance: float = 1.0e-6) -> MagneticSpaceGroup:
    """``group`` with every element held (``translation_count`` one): each element of a coset (an operation after
    the pure translations of :func:`compact_translations`) times each pure translation, ``(M, t + u)``, the identity
    first.  What the forces and the moved positions are averaged over (a few atoms times the elements, where the
    grid fields take the cheaper averages of the compact form); ``group`` itself where every element is held."""

    from .space_group import SYMMETRY_TOLERANCE

    if not isinstance(group, MagneticSpaceGroup) or int(group.translation_count) <= 1:
        return group
    shifts = [np.asarray(group.translations[index], dtype=np.float64) for index in range(group.translation_count)]
    order: list[tuple[int, np.ndarray]] = []
    for coset in group.coset_indices:
        base = np.asarray(group.translations[coset], dtype=np.float64)
        for shift in shifts:
            moved = base + shift
            moved = moved - np.floor(moved + tolerance)
            moved[np.abs(moved) < tolerance] = 0.0
            order.append((coset, moved))
    last = order[-1][1]
    return MagneticSpaceGroup(
        rotations=tuple(group.rotations[index] for index, _ in order),
        translations=tuple(tuple(float(value) for value in moved) for _, moved in order),
        cartesian_rotations=tuple(group.cartesian_rotations[index] for index, _ in order),
        labels=tuple(group.labels[index] for index, _ in order),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(group.candidate_numbers[index] for index, _ in order),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
        signs=tuple(group.signs[index] for index, _ in order),
        time_reversal=group.time_reversal,
        axis=group.axis,
        translation_count=1,
    )


def movable_subgroup(group: MagneticSpaceGroup, atom_images, movable) -> MagneticSpaceGroup:
    """The elements of ``group`` (every element held: ``translation_count`` one) that map every movable atom onto a
    movable one, a subgroup (the stabilizer of the partition into movable and fixed atoms); ``group`` itself where
    all do or ``movable`` is ``None``.  ``atom_images`` is ``(order, atoms)``
    (:func:`~parsec_python.Grid.space_group.space_group_atom_images`), ``movable`` the flags of a relaxation."""

    if movable is None:
        return group
    if int(group.translation_count) > 1:
        raise ValueError("the subgroup of the movable atoms is taken before the translations are set apart")
    mask = np.asarray(movable, dtype=bool).reshape(-1)
    images = np.asarray(atom_images, dtype=np.int64).reshape(group.order, -1)
    if images.shape[1] != mask.size:
        raise ValueError("one flag per atom is required")
    kept = [index for index in range(group.order) if np.array_equal(mask[images[index]], mask)]
    if len(kept) == group.order:
        return group
    return element_subset(group, kept)


def magnetic_group_of(system) -> MagneticSpaceGroup | None:
    """The magnetic group a prepared system averages its density and magnetization over, or ``None``: the
    ``space_group`` of its input where that is a :class:`MagneticSpaceGroup` and the density is averaged
    (``density_symmetry``)."""

    group = getattr(getattr(system, "input", None), "space_group", None)
    if not isinstance(group, MagneticSpaceGroup) or getattr(system, "density_symmetry", None) is None:
        return None
    if int(getattr(system.density_symmetry, "order", 0)) != group.order:
        raise RuntimeError("the density symmetry of the system is not that of its magnetic group")
    return group


def _report(before: np.ndarray, after: np.ndarray, volume_element: float) -> ScalarSymmetrization:
    total = float(np.sum(before))
    deviation = float(np.max(np.abs(after - before), initial=0.0))
    return ScalarSymmetrization(
        maximum_deviation_percent=(deviation / total * 100.0 if total else 0.0),
        charge_before=total * float(volume_element),
        charge_after=float(np.sum(after)) * float(volume_element),
    )


def _translation_average(values: np.ndarray, grid_symmetry, group: MagneticSpaceGroup) -> np.ndarray:
    """The average of a field (``(..., points)``) over the pure translations of ``group`` (its first
    ``translation_count`` operations), the field itself where there are none."""

    count = int(group.translation_count)
    if count <= 1:
        return values
    total = np.zeros_like(values)
    for operation in range(count):
        total += gathered_images(values, grid_symmetry, operation)
    return total / float(count)


def _scalar_average(values: np.ndarray, grid_symmetry, group: MagneticSpaceGroup) -> np.ndarray:
    """The average of a scalar field over the group: over its pure translations, then over one element of each
    coset (every element where ``translation_count`` is one)."""

    values = _translation_average(values, grid_symmetry, group)
    cosets = group.coset_indices
    total = np.zeros_like(values)
    for operation in cosets:
        total += gathered_images(values, grid_symmetry, operation)
    return total / float(len(cosets))


def symmetrize_magnetic(density, magnetization, grid_symmetry, group: MagneticSpaceGroup, volume_element: float):
    """The average of a non-collinear density and magnetization (``(3, points)``) over a magnetic group: ``n(g r)``
    and ``s_g U'^T m(g r)`` of every element (``grid_symmetry`` the permutations of the grid points of the operations
    of ``group``, in its order); with :attr:`MagneticSpaceGroup.time_reversal` the magnetization is zero.  Returns the
    density, the magnetization and the reports of the total density and of the local-frame densities ``(n +- |m|)/2``
    (what ``Symmetrize_Charge_Density`` prints)."""

    density = np.asarray(density, dtype=np.float64)
    magnetization = np.asarray(magnetization, dtype=np.float64).reshape(3, -1)
    new_density = _scalar_average(density, grid_symmetry, group)
    if group.time_reversal:
        new_magnetization = np.zeros_like(magnetization)
    else:
        # (the pure translations keep the moments alone: U' = 1, s = 1)
        averaged = _translation_average(magnetization, grid_symmetry, group)
        turns = group.axial_matrices
        signs = group.sign_array
        cosets = group.coset_indices
        total = np.zeros_like(magnetization)
        for operation in cosets:
            total += signs[operation] * (turns[operation].T @ gathered_images(averaged, grid_symmetry, operation))
        new_magnetization = total / float(len(cosets))
    length = np.sqrt(np.sum(magnetization * magnetization, axis=0))
    new_length = np.sqrt(np.sum(new_magnetization * new_magnetization, axis=0))
    reports = (
        _report(density, new_density, volume_element),
        _report(0.5 * (density + length), 0.5 * (new_density + new_length), volume_element),
        _report(0.5 * (density - length), 0.5 * (new_density - new_length), volume_element),
    )
    return new_density, new_magnetization, reports


def channel_signs(group: MagneticSpaceGroup) -> np.ndarray:
    """``(order,)``: ``1`` where an element keeps the spin channels of a collinear loop along ``group.axis``, ``-1``
    where it exchanges them (``s_g (U'_g a . a) = -1``)."""

    if group.axis is None:
        raise ValueError("the channels of a collinear loop need the spin axis of the magnetic group")
    axis = np.asarray(group.axis, dtype=np.float64)
    turned = np.einsum("i,gij,j->g", axis, group.axial_matrices, axis)
    signs = np.ones(group.order) if group.time_reversal else group.sign_array
    return np.where(signs * np.rint(turned) < 0.0, -1.0, 1.0)


def symmetrize_collinear_channels(up, down, grid_symmetry, group: MagneticSpaceGroup, volume_element: float):
    """The average of the spin densities of a collinear spinor loop over a magnetic group: the density over every
    element, the magnetization ``up - down`` with the sign of :func:`channel_signs` (zero with
    :attr:`MagneticSpaceGroup.time_reversal`).  Returns ``up``, ``down`` and the reports of the total, up and down
    densities."""

    up = np.asarray(up, dtype=np.float64)
    down = np.asarray(down, dtype=np.float64)
    density = up + down
    new_density = _scalar_average(density, grid_symmetry, group)
    if group.time_reversal:
        new_moment = np.zeros_like(density)
    else:
        moment = _translation_average(up - down, grid_symmetry, group)
        signs = channel_signs(group)
        cosets = group.coset_indices
        total = np.zeros_like(moment)
        for operation in cosets:
            total += signs[operation] * gathered_images(moment, grid_symmetry, operation)
        new_moment = total / float(len(cosets))
    new_up = 0.5 * (new_density + new_moment)
    new_down = 0.5 * (new_density - new_moment)
    reports = (
        _report(density, new_density, volume_element),
        _report(up, new_up, volume_element),
        _report(down, new_down, volume_element),
    )
    return new_up, new_down, reports


__all__ = [
    "MAGNETIC_KPOINT_FORCE_WEDGE_DEFAULT",
    "MAGNETIC_KPOINT_FORCE_WEDGE_ENV",
    "MAGNETIC_KPOINT_WEDGE_DEFAULT",
    "MAGNETIC_KPOINT_WEDGE_ENV",
    "MOMENT_TOLERANCE",
    "MagneticSpaceGroup",
    "atom_moments",
    "channel_signs",
    "compact_translations",
    "element_subset",
    "every_element",
    "magnetic_group_of",
    "magnetic_kpoint_force_wedge_setting",
    "magnetic_kpoint_wedge_setting",
    "magnetic_space_group",
    "mesh_keeping_elements",
    "movable_subgroup",
    "symmetrize_collinear_channels",
    "symmetrize_magnetic",
]
