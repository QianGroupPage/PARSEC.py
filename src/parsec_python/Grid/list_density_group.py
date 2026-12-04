"""The group a ``Kpoint_List`` averages its density over (``Symmetrize_Charge_Density``) on an oblique grid.

``symm_scalar`` averages the density of a written list over every operation of the space group that maps the grid
onto itself.  On a grid whose finite-difference operators an operation does not keep (Fortran's general grid of an
oblique cell, the default routines' grid of one: the three-fold axes of the primitive cubic cells off their body
diagonal, the hexagonal ones) that operation is no symmetry of the discrete Bloch Hamiltonian.  Two kinds of list:

* a wedge of the group (its stars incomplete), whose stars the average over every operation completes: that average
  is the energy of the stars only to the order of the discretization (primitive bcc Fe without spin, PARSEC 1.5's
  wedge of the 4x4x4 mesh written out: 1.24e-3 Ry; wurtzite SiC with an atom moved: 3.5e-4 Ry).  The run takes the
  stars of its points instead (:func:`unfolded_list`): every point's weight shared equally among the classes of its
  star modulo the reciprocal lattice, as the average over the group distributes it, those classes at their shortest
  images with the images of a point of the zone boundary at equal shares, reduced again by the operations that keep the
  grid's operators (with time reversal), the density averaged over those operations: the energy of the stars on the
  same grid, at the cost of their points;
* a list that the group maps onto itself modulo the reciprocal lattice (a whole mesh written out, its stars complete):
  the average over every operation moves its density from the list's own by little (1e-7 to 2e-6 Ry without spin,
  3e-5 Ry for collinear-spin bcc Fe against the fixed point of the discrete problem next to it).  The exact average
  is over the operations that keep the grid's finite-difference operators
  (:func:`parsec_python.Grid.kpoints.stencil_preserving_operations`) and map the points the run solves onto
  themselves exactly, as vectors up to the sign of time reversal (:func:`exact_list_operations`), but from the start
  of an SCF it can reach another solution of the discrete problem (collinear-spin bcc Fe, 27 points: two solutions
  2.9e-3 Ry apart, the higher one from the atomic start, in 3.5 times the iterations); after a first SCF with the
  average over every operation it reaches the fixed point next to that state (``SinglePointInput.
  density_stage_group``).

``PARSEC_KPOINT_LIST_DENSITY_GROUP`` (:func:`kpoint_list_density_group_setting`) decides where.
"""

from __future__ import annotations

import numpy as np

from .cell import reciprocal_lattice
from .space_group import SYMMETRY_TOLERANCE, SpaceGroup

KPOINT_LIST_DENSITY_GROUP_ENV = "PARSEC_KPOINT_LIST_DENSITY_GROUP"
#: The value of PARSEC_KPOINT_LIST_DENSITY_GROUP without the variable.
KPOINT_LIST_DENSITY_GROUP_DEFAULT = "auto"
KPOINT_LIST_DENSITY_GROUP_VALUES = ("auto", "all", "exact", "staged", "off")
#: Coordinates of written points compare to this (reciprocal-lattice coordinates), the precision of a written list.
LIST_TOLERANCE = 1.0e-6


def kpoint_list_density_group_setting() -> str:
    """``PARSEC_KPOINT_LIST_DENSITY_GROUP``: the group a ``Kpoint_List`` of a bulk cell with
    ``Symmetrize_Charge_Density`` averages its density over (scalar and collinear-spin orbitals without a hybrid
    functional), where an operation of the space group does not keep the finite-difference operators of the grid
    (see the module text).

    * ``auto`` (default): on the default routines and on Fortran-derived routines that the input did not request, a
      wedge of the group runs the stars of its points reduced by the operations that keep the operators, at their
      shortest images (more points); a list whose stars are complete keeps the average over every operation;
      ``Use_Fortran_Routines: .true.`` keeps PARSEC 1.5's average for a wedge too, with a note.
    * ``all``: ``auto`` under ``Use_Fortran_Routines: .true.`` too.
    * ``exact``: on every route, a wedge as ``auto`` and a list whose stars are complete averaged over the operations
      that keep the operators and map its points onto themselves from the start.
    * ``staged``: on every route, a wedge as ``auto``; a single point of a list whose stars are complete converges with
      the average over every operation first and then continues from that state with the average of ``exact``
      (``SinglePointInput.density_stage_group``); its forces and moving atoms, and a run under ``--mpi`` (whose k-point
      solver does not gather the potentials of the first state), take ``exact``.
    * ``off``: the average over every operation of the space group that maps the grid, as before, bit for bit.

    Read through :func:`parsec_python.fortran_numerics.switch_value`; ``PARSEC_FORTRAN_NUMERICS`` does not list it (it
    acts on the default routines and on Fortran-derived routines the run chose itself).  Any other value is refused
    before the SCF."""

    from ..fortran_numerics import switch_value

    value = switch_value(KPOINT_LIST_DENSITY_GROUP_ENV, KPOINT_LIST_DENSITY_GROUP_DEFAULT) or (
        KPOINT_LIST_DENSITY_GROUP_DEFAULT
    )
    if value not in KPOINT_LIST_DENSITY_GROUP_VALUES:
        raise ValueError(
            f"{KPOINT_LIST_DENSITY_GROUP_ENV} must be " + ", ".join(KPOINT_LIST_DENSITY_GROUP_VALUES[:-1])
            + f" or {KPOINT_LIST_DENSITY_GROUP_VALUES[-1]}, got {value!r}"
        )
    return value


def operation_subset(group: SpaceGroup, kept) -> SpaceGroup:
    """The operations ``kept`` (indices, the identity first) of ``group``; ``group`` itself where all are kept."""

    kept = [int(index) for index in kept]
    if len(kept) == group.order:
        return group
    last = group.translations[kept[-1]]
    return SpaceGroup(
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
    )


def _signed_key(fraction, scale: float) -> tuple:
    """The class of ``fraction`` under ``k -> -k`` (as vectors, no reciprocal vector added), on the grid of
    ``1/scale``."""

    first = tuple(int(value) for value in np.rint(np.asarray(fraction, dtype=np.float64) * scale))
    second = tuple(-value for value in first)
    return min(first, second)


def _class_key(fraction, scale: float) -> tuple:
    """The class of ``fraction`` modulo the reciprocal lattice and under ``k -> -k``, on the grid of ``1/scale``."""

    modulus = int(round(scale))
    candidates = []
    for value in (fraction, -np.asarray(fraction, dtype=np.float64)):
        whole = np.rint(np.asarray(value, dtype=np.float64) * scale).astype(np.int64)
        candidates.append(tuple(int(item) for item in np.mod(whole, modulus)))
    return min(candidates)


def exact_list_operations(group: SpaceGroup, k_points, weights, lattice_vectors, *,
                          tolerance: float = LIST_TOLERANCE) -> SpaceGroup:
    """The operations of ``group`` that map the weighted points ``k_points`` (Cartesian, 1/bohr; the points the run
    solves) onto themselves exactly: ``G f`` of every point (``G`` the
    :attr:`~parsec_python.Grid.space_group.SpaceGroup.reciprocal_rotations`, ``f`` reciprocal-lattice coordinates) is
    ``+-`` a point of the same total weight, with no reciprocal vector added (the finite-difference Bloch operator is not
    invariant under ``k -> k + G``; time reversal keeps the density of scalar and collinear-spin orbitals).  The
    operations kept form a group (the stabilizer of a weighted set of classes)."""

    vectors = reciprocal_lattice(np.asarray(lattice_vectors, dtype=np.float64))
    fractions = np.atleast_2d(np.asarray(k_points, dtype=np.float64)) @ np.linalg.inv(vectors)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    scale = 1.0 / float(tolerance)
    classes: dict[tuple, float] = {}
    for fraction, weight in zip(fractions, weights):
        key = _signed_key(fraction, scale)
        classes[key] = classes.get(key, 0.0) + float(weight)
    total = max(float(np.sum(np.abs(weights))), 1.0e-300)
    kept = []
    for index, rotation in enumerate(group.reciprocal_rotations):
        images = fractions @ np.asarray(rotation, dtype=np.float64).T
        if all(
            abs(classes.get(_signed_key(image, scale), -total) - classes[_signed_key(fraction, scale)]) <= 1.0e-8 * total
            for image, fraction in zip(images, fractions)
        ):
            kept.append(index)
    return operation_subset(group, kept)


def unfolded_list(k_points, weights, lattice_vectors, group: SpaceGroup, subgroup: SpaceGroup, *,
                  tolerance: float = LIST_TOLERANCE) -> tuple[np.ndarray, np.ndarray, int] | None:
    """``(k_points, weights, classes)``: the stars of a weighted list under ``group``, reduced by ``subgroup``
    (``None`` where an image under ``subgroup`` is no image of the stars to ``tolerance``).

    Each point's weight is shared equally among the classes of its star modulo the reciprocal lattice and under
    ``k -> -k`` (what the average over ``group`` gives the density of its point, also for weights that are not those
    of the stars), equal classes of several points summed.  Every class runs at its shortest images, a point of the
    zone boundary as all of them with equal shares of its weight (to the precision of a written list,
    :func:`parsec_python.Grid.kpoints.written_tie_images`); these vectors are reduced by ``subgroup`` with time
    reversal as vectors (one representative per orbit of exact images, the weight of the orbit), so that the average
    over ``subgroup`` gives every image of every class.  ``classes`` is the number of classes of the stars.  The order
    follows the written points and, within a star, the operations of ``group``."""

    from .kpoints import written_tie_images

    vectors = reciprocal_lattice(np.asarray(lattice_vectors, dtype=np.float64))
    fractions = np.atleast_2d(np.asarray(k_points, dtype=np.float64)) @ np.linalg.inv(vectors)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    scale = 1.0 / float(tolerance)
    rotations = [np.asarray(rotation, dtype=np.float64) for rotation in group.reciprocal_rotations]
    star_classes: dict[tuple, list] = {}
    for fraction, weight in zip(fractions, weights):
        members: dict[tuple, np.ndarray] = {}
        for rotation in rotations:
            image = rotation @ fraction
            members.setdefault(_class_key(image, scale), image)
        share = float(weight) / float(len(members))
        for key, image in members.items():
            if key in star_classes:
                star_classes[key][1] += share
            else:
                star_classes[key] = [image, share]
    classes = list(star_classes.values())
    images = written_tie_images(np.asarray([fraction for fraction, _ in classes], dtype=np.float64), vectors)
    exact: dict[tuple, list] = {}
    for (_, weight), group_images in zip(classes, images):
        share = float(weight) / float(group_images.shape[0])
        for image in group_images:
            key = _signed_key(image, scale)
            if key in exact:
                exact[key][1] += share
            else:
                exact[key] = [np.asarray(image, dtype=np.float64), share]
    sub_rotations = [np.asarray(rotation, dtype=np.float64) for rotation in subgroup.reciprocal_rotations]
    taken: set = set()
    representatives, orbit_weights = [], []
    for key, (fraction, _) in exact.items():
        if key in taken:
            continue
        orbit = {_signed_key(rotation @ fraction, scale) for rotation in sub_rotations}
        if any(member not in exact for member in orbit):
            # (an image of the subgroup outside the shortest images of the stars: the precision of the list)
            return None
        weight = 0.0
        for member in orbit:
            if member not in taken:
                weight += exact[member][1]
                taken.add(member)
        representatives.append(fraction)
        orbit_weights.append(weight)
    return (
        np.asarray(representatives, dtype=np.float64).reshape(-1, 3) @ vectors,
        np.asarray(orbit_weights, dtype=np.float64),
        len(star_classes),
    )


def list_density_group(problem, routines, *, forces: bool = False, one_image_per_point: bool = False):
    """``(problem, notes)``: a ``Kpoint_List`` of a bulk cell whose density ``Symmetrize_Charge_Density`` averages over
    a space group with an operation that does not keep the grid's finite-difference operators, under
    ``PARSEC_KPOINT_LIST_DENSITY_GROUP`` (see the module text); ``problem`` itself without a note where nothing changes
    (every bit kept: under ``auto`` and ``all`` every list whose stars are complete).

    Scalar and collinear-spin orbitals without a hybrid functional; ``forces`` (a single point's forces, a relaxation):
    the forces and moved positions keep the average over the whole group under ``PARSEC_KPOINT_FORCE_GROUP=crystal``
    (``force_space_group``), so that a relaxed structure keeps it, as for the wedge of a Monkhorst-Pack mesh, and
    ``staged`` takes ``exact``.  ``one_image_per_point`` (``Create_DOS``, ``Output_GW``): a wedge keeps its points (and
    the average over every operation).  ``staged`` sets ``SinglePointInput.density_stage_group``, which the command line
    takes after the first SCF (:func:`parsec_python.cli`)."""

    from dataclasses import replace

    from .kpoints import (
        grid_stencil_lines,
        kpoint_force_group_setting,
        kpoint_sampling,
        list_preserving_operations,
        stencil_preserving_operations,
    )

    setting = kpoint_list_density_group_setting()
    group = getattr(problem, "space_group", None)
    scf = problem.scf
    if (
        setting == "off"
        or problem.periodic_cell is None
        or getattr(problem, "kpoints", None) is None
        or int(getattr(problem.grid, "periodicity", 3)) != 3
        or group is None
        or int(group.order) <= 1
        or not scf.symmetrize_density
        or scf.is_hybrid
        or scf.noncollinear
        or scf.self_consistent_spin_orbit
        or any(getattr(specification, "spin_orbit", False) for specification in problem.pseudopotentials.values())
        or getattr(group, "signs", ()) != ()
    ):
        return problem, []
    lattice_vectors = np.asarray(problem.periodic_cell.lattice_vectors, dtype=np.float64)
    counts, lines = grid_stencil_lines(problem.periodic_cell, problem.grid)
    stencil = stencil_preserving_operations(group, lattice_vectors, counts, lines=lines)
    if int(stencil.order) >= int(group.order):
        return problem, []
    full = int(group.order)
    requested = bool(routines.fortran and routines.requested is True)
    written = np.asarray(problem.kpoints, dtype=np.float64)
    written_weights = np.asarray(problem.kpoint_weights, dtype=np.float64)
    closed = int(list_preserving_operations(group, written, written_weights, lattice_vectors).order) == full
    what = (
        f"{full - int(stencil.order)} of the {full} operations of the space group do not keep the finite-difference "
        "operators of this oblique grid (they turn a grid axis onto another direction)"
    )
    if closed and setting in ("auto", "all"):
        # (a list whose stars are complete keeps the average over every operation: its error is small, and the exact
        # average can reach another solution from the start; exact and staged take it)
        return problem, []
    if requested and setting == "auto":
        return problem, [
            f"Kpoint_List with Symmetrize_Charge_Density: the list is a wedge of the space group, whose average over "
            f"every operation completes its stars; PARSEC 1.5's average is kept (Use_Fortran_Routines: .true.), but "
            f"{what}. PARSEC_KPOINT_LIST_DENSITY_GROUP=all runs the stars of its points under the operations that keep "
            "them"
        ]
    changes: dict = {}
    if (
        forces
        and kpoint_force_group_setting() == "crystal"
        and getattr(problem, "force_space_group", None) is None
    ):
        # the forces and moved positions keep the average over the whole group (PARSEC_KPOINT_FORCE_GROUP)
        changes["force_space_group"] = group
    if closed:
        points, weights = kpoint_sampling(problem)
        kept = exact_list_operations(stencil, points, weights, lattice_vectors)
        from ..Input.generalized_kpoints import _mpi_world

        # (the MPI k-point solver does not gather the input potentials the second SCF starts from: exact there)
        if setting == "staged" and not forces and _mpi_world() is None:
            # a first SCF with the average over every operation, then the exact one from its state (the CLI)
            return replace(problem, density_stage_group=kept), [
                f"Kpoint_List with Symmetrize_Charge_Density: the group maps the list onto itself, but {what}: the "
                f"SCF converges with the average over every operation and then continues from that state with the "
                f"average over the {int(kept.order)} operations that keep them and map the listed points onto "
                "themselves (PARSEC_KPOINT_LIST_DENSITY_GROUP=staged)"
            ]
        changes["space_group"] = kept if int(kept.order) > 1 else None
        if int(kept.order) <= 1:
            changes["scf"] = replace(scf, symmetrize_density=False)
        how = (
            f"the density is averaged over the {int(kept.order)} operations that keep them and map the listed points "
            "onto themselves"
            if int(kept.order) > 1
            else "no operation besides the identity keeps them and maps the listed points onto themselves, so the "
            "density is not averaged"
        )
        return replace(problem, **changes), [
            f"Kpoint_List with Symmetrize_Charge_Density: the group maps the list onto itself, but {what}: {how} "
            f"(PARSEC_KPOINT_LIST_DENSITY_GROUP={setting}; auto averages over every operation)"
        ]
    if one_image_per_point:
        return problem, []
    unfolded = unfolded_list(written, written_weights, lattice_vectors, group, stencil)
    if unfolded is None:
        return problem, [
            f"Kpoint_List with Symmetrize_Charge_Density: the list is a wedge of the space group, and {what}; its stars "
            "are not closed under the operations that keep them to the precision of the list, so the average over every"
            " operation is kept"
        ]
    points, weights, classes = unfolded
    changes.update(
        kpoints=points,
        kpoint_weights=weights,
        space_group=stencil if int(stencil.order) > 1 else None,
        # (the shortest images of the stars are the points: no further shares)
        kpoint_tie_images=False,
        kpoint_written_ties=False,
    )
    if int(stencil.order) <= 1:
        changes["scf"] = replace(scf, symmetrize_density=False)
    reduced = (
        f"reduced by the {int(stencil.order)} operations that keep them and time reversal, the density averaged over "
        "them"
        if int(stencil.order) > 1
        else "reduced by time reversal alone, the density not averaged"
    )
    return replace(problem, **changes), [
        f"Kpoint_List with Symmetrize_Charge_Density: the list is a wedge of the space group, whose average over every "
        f"operation completes its stars, but {what}, so that average gives the stars only to the order of the "
        f"discretization: the run takes the {classes} classes of the stars of its {len(written)} points, each point's "
        "weight shared equally among its star, at their shortest images (a point of the zone boundary as all of them "
        f"with equal shares), {reduced}: {len(points)} points (PARSEC_KPOINT_LIST_DENSITY_GROUP=off keeps the listed "
        "points with the average over every operation)"
    ]


__all__ = [
    "KPOINT_LIST_DENSITY_GROUP_DEFAULT",
    "KPOINT_LIST_DENSITY_GROUP_ENV",
    "KPOINT_LIST_DENSITY_GROUP_VALUES",
    "LIST_TOLERANCE",
    "exact_list_operations",
    "kpoint_list_density_group_setting",
    "list_density_group",
    "operation_subset",
    "unfolded_list",
]
