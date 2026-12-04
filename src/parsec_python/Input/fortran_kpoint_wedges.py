"""Exact k-point wedges of the Fortran-derived routines that the input did not request: slabs, generalized grids and
magnetic spinors.

PARSEC 1.5's ``irrbz`` reduces a Monkhorst-Pack mesh by every operation of the space group of the atoms and keeps its
representatives folded along the reciprocal vectors.  On an oblique grid an operation that turns a grid axis onto
another direction is no symmetry of the finite-difference operators, the finite-difference Bloch operator is not
invariant under ``k -> k + G``, and time reversal and the operations that turn the moments are no symmetries of a
magnetic state: the wedge then differs from the same points without symmetry.  ``PARSEC_FORTRAN_MESH_WEDGE``
(:func:`parsec_python.Grid.kpoints.fortran_mesh_wedge_setting`) takes the exact wedge for the bulk meshes of scalar
and collinear-spin orbitals; the switches here do the same, each with the values of that switch (``auto``: on
Fortran-derived routines the run chose itself, ``all``: also under ``Use_Fortran_Routines: .true.``, ``off``: PARSEC
1.5's wedge, bit for bit):

* ``PARSEC_FORTRAN_SLAB_WEDGE`` (:func:`stencil_exact_slab_mesh`): the Monkhorst-Pack mesh of a slab with an oblique
  in-plane lattice (graphene, a hexagonal or rhombic surface cell) at the shortest representatives of its points, the
  images of a point of the zone boundary with equal shares, reduced by the operations of the slab's group that keep
  the grid's finite-difference operators;
* ``PARSEC_FORTRAN_GENERALIZED_WEDGE`` (:func:`stencil_exact_generalized_group`): the wedge of a generalized regular
  grid (``Kpoint_Method: generalized``) of a bulk cell reduced by the operations that keep the grid's operators (as
  its forces already were), its points of the zone boundary as all their shortest images;
* ``PARSEC_FORTRAN_MAGNETIC_WEDGE`` (:func:`fortran_magnetic_wedge`): the mesh of non-collinear magnetism and of
  collinear spin with spin-orbit coupling reduced by the magnetic group of the initial moments (the default routines'
  wedge, :mod:`parsec_python.Grid.magnetic_group`) instead of the group of the atoms, the density and the
  magnetization averaged over it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

FORTRAN_SLAB_WEDGE_ENV = "PARSEC_FORTRAN_SLAB_WEDGE"
FORTRAN_GENERALIZED_WEDGE_ENV = "PARSEC_FORTRAN_GENERALIZED_WEDGE"
FORTRAN_MAGNETIC_WEDGE_ENV = "PARSEC_FORTRAN_MAGNETIC_WEDGE"
WEDGE_VALUES = ("auto", "all", "off")


def _setting(name: str) -> str:
    from ..fortran_numerics import switch_value

    value = switch_value(name, "auto") or "auto"
    if value not in WEDGE_VALUES:
        raise ValueError(f"{name} must be auto, all or off, got {value!r}")
    return value


def fortran_slab_wedge_setting() -> str:
    """``PARSEC_FORTRAN_SLAB_WEDGE``: the wedge of the Monkhorst-Pack mesh of a slab with an oblique in-plane lattice
    on the Fortran-derived routines (scalar and collinear-spin orbitals without a hybrid functional; every slab runs
    on them), where no free level is below zero (that mesh follows ``PARSEC_KPOINT_MESH_GUARD``).

    * ``auto`` (default): on routines the input did not request, the mesh runs at the shortest representatives of its
      points, the images of a point of the zone boundary with equal shares, reduced by the operations of the slab's
      group that keep the grid's finite-difference operators (and time reversal): its wedge gives the energy of the
      whole mesh at its shortest images on the same grid.  A mesh whose points do not change keeps every bit.
      ``Use_Fortran_Routines: .true.`` keeps PARSEC 1.5's points, with a note.
    * ``all``: the same under ``Use_Fortran_Routines: .true.`` too.
    * ``off``: the representatives folded into ``(-1/2, 1/2]``, as before.

    Any other value is refused before the SCF."""

    return _setting(FORTRAN_SLAB_WEDGE_ENV)


def fortran_generalized_wedge_setting() -> str:
    """``PARSEC_FORTRAN_GENERALIZED_WEDGE``: the wedge of a generalized regular grid of a bulk cell on the
    Fortran-derived routines (``Kpoint_Method: generalized``, a single point of scalar or collinear-spin orbitals and
    the forces of its wedge).

    * ``auto`` (default): on routines the input did not request, the operations that also keep the finite-difference
      operators of the grid (Fortran's general grid of an oblique cell turns its auxiliary directions under the
      others) reduce the grid with time reversal and average the density, and a point of the zone boundary runs as all
      its shortest images with equal shares: the wedge gives the energy of the same grid without symmetry at its
      shortest images.  ``Use_Fortran_Routines: .true.`` keeps every operation of the group (the forces of the wedge
      keep those that keep the operators, as before), with a note.
    * ``all``: the same under ``Use_Fortran_Routines: .true.`` too.
    * ``off``: every operation of the group that keeps the grid for a single point (the subgroup that keeps the
      operators for forces), one image per point, as before.

    Any other value is refused before the SCF."""

    return _setting(FORTRAN_GENERALIZED_WEDGE_ENV)


def fortran_magnetic_wedge_setting() -> str:
    """``PARSEC_FORTRAN_MAGNETIC_WEDGE``: the Monkhorst-Pack mesh of a bulk cell with non-collinear magnetism or with
    collinear spin and spin-orbit coupling on the Fortran-derived routines.

    PARSEC 1.5 reduces it by the space group of the atoms (with time reversal for collinear spin), which ignores the
    moments: a moment that an operation (or time reversal) turns over makes that wedge another state's (the Au pair
    with moments moved along its axis: 3.9e-5 Ry from the whole mesh, its force slope off by a constant 1.9e-6
    Ry/bohr).

    * ``auto`` (default): on routines the input did not request, a single point and the forces of one reduce the mesh
      by the magnetic group of the initial moments among the operations of the group that keep the grid's
      finite-difference operators (an element ``g T`` maps ``k`` onto ``-R k``; the default routines' wedge,
      ``PARSEC_MAGNETIC_KPOINT_WEDGE``), at the shortest representatives with the images of a point of the zone
      boundary at equal shares, and average the density and the magnetization over it; where no element besides the
      identity remains, the whole mesh without time reversal.  ``Use_Fortran_Routines: .true.`` keeps PARSEC 1.5's
      wedge, with a note.
    * ``all``: the same under ``Use_Fortran_Routines: .true.`` too.
    * ``off``: PARSEC 1.5's wedge of the atoms' group, as before.

    Any other value is refused before the SCF."""

    return _setting(FORTRAN_MAGNETIC_WEDGE_ENV)


def _applies(setting: str, routines) -> bool:
    """Whether a switch of these values acts on ``routines``: Fortran-derived routines, not requested unless ``all``."""

    if setting == "off" or not getattr(routines, "fortran", False):
        return False
    return setting == "all" or routines.requested is not True


def _spinors(problem) -> bool:
    scf = problem.scf
    return bool(
        scf.noncollinear
        or scf.self_consistent_spin_orbit
        or any(getattr(specification, "spin_orbit", False) for specification in problem.pseudopotentials.values())
    )


def slab_stencil_subgroup(group, cell, settings):
    """The operations of a slab's ``group`` that keep the finite-difference operators of its grid (the in-plane axes,
    the auxiliary direction of an oblique pair, the confined axis), as a ``SpaceGroup``; ``group`` itself where all
    do."""

    from ..Grid.kpoints import _free_level_stencil, stencil_preserving_matrices
    from ..Grid.list_density_group import operation_subset

    stencil = _free_level_stencil(cell, settings)
    if stencil is None or group is None:
        return group
    counts, lines, _, _ = stencil
    flags = stencil_preserving_matrices(group.rotation_matrices, counts, lines)
    return operation_subset(group, [index for index, flag in enumerate(flags) if flag])


def stencil_exact_slab_mesh(problem, routines, sampled, *, one_image_per_point: bool):
    """``(problem, notes)``: the Monkhorst-Pack mesh of a slab with an oblique in-plane lattice on the Fortran-derived
    routines without a free level below zero (``PARSEC_FORTRAN_SLAB_WEDGE``, ``sampled`` its points as the problem
    gives them).

    The slab's wedge (``PARSEC_SLAB_MESH_SYMMETRY``, or time reversal alone) keeps PARSEC 1.5's representatives folded
    into ``(-1/2, 1/2]`` along the reciprocal vectors; on an oblique in-plane lattice a folded point need not be the
    shortest of its images, and the images of a point of the zone boundary are not treated alike by the
    finite-difference Bloch operator (graphene 6x6x1 at 0.35 bohr: 1.6e-4 Ry from the whole mesh at its shortest
    images with shared ties).  Here the mesh takes the shortest representatives, the shared images of the zone boundary
    and the operations of its group that keep the grid's finite-difference operators, as a bulk mesh does under
    ``PARSEC_FORTRAN_MESH_WEDGE``.  A mesh whose points and group do not change is returned as it is, without a note.
    """

    from ..Grid.kpoints import kpoint_force_group_setting, kpoint_sampling

    setting = fortran_slab_wedge_setting()
    scf = problem.scf
    if (
        setting == "off"
        or not getattr(routines, "fortran", False)
        or one_image_per_point
        or problem.monkhorst_pack_shift is None
        or problem.monkhorst_pack_dimensions is None
        or int(getattr(problem.grid, "periodicity", 3)) != 2
        or scf.is_hybrid
        or _spinors(problem)
    ):
        return problem, []
    requested = routines.requested is True
    group = problem.space_group
    changes: dict = {"kpoint_shortest_representatives": True, "kpoint_tie_images": True}
    kept = group
    if group is not None and int(group.order) > 1:
        kept = slab_stencil_subgroup(group, problem.periodic_cell, problem.grid)
        if int(kept.order) < int(group.order):
            changes["space_group"] = kept if int(kept.order) > 1 else None
            if kpoint_force_group_setting() == "crystal" and getattr(problem, "force_space_group", None) is None:
                changes["force_space_group"] = group
    moved = replace(problem, **changes)
    after = kpoint_sampling(moved)
    unchanged = (
        moved.space_group is group
        and after is not None
        and np.shape(after[0]) == np.shape(sampled[0])
        and np.array_equal(after[0], sampled[0])
        and np.array_equal(after[1], sampled[1])
    )
    if unchanged:
        return problem, []
    full = 1 if group is None else int(group.order)
    order = 1 if moved.space_group is None else int(moved.space_group.order)
    what = (
        "the representatives of PARSEC 1.5's slab wedge are folded into (-1/2, 1/2] along the reciprocal vectors, which "
        "on this oblique in-plane lattice need not be the shortest images, and the finite-difference Bloch operator is "
        "not invariant under k -> k + G"
        + (
            f"; {full - order} of the {full} operations of the slab's group change the finite-difference operators of "
            "the grid"
            if order < full
            else ""
        )
    )
    if requested and setting != "all":
        return problem, [
            f"Monkhorst_Pack_Grid of the slab: PARSEC 1.5's points (Use_Fortran_Routines: .true.): {what}. "
            "PARSEC_FORTRAN_SLAB_WEDGE=all takes the shortest representatives with the images of a point of the zone "
            "boundary at equal shares"
        ]
    reduced = (
        f"reduced by {order} operations of the slab's group and time reversal" if order > 1 else "reduced by time "
        "reversal alone"
    )
    return moved, [
        "Monkhorst_Pack_Grid of the slab: the mesh runs at the shortest representatives of its points, the images of a "
        f"point of the zone boundary with equal shares, {reduced} ({len(after[0])} points), so that its wedge gives the "
        f"energy of the whole mesh at its shortest images: {what} (PARSEC_FORTRAN_SLAB_WEDGE=off keeps PARSEC 1.5's "
        "points)"
    ]


def stencil_exact_generalized_group(space_group, cell, settings, routines, *, forces: bool):
    """``(group, ties, note)`` of the wedge of a generalized grid of a bulk cell on the Fortran-derived routines under
    ``PARSEC_FORTRAN_GENERALIZED_WEDGE`` (``space_group``: the operations of the run that keep the grid).

    ``group`` is the subgroup that keeps the grid's finite-difference operators where the switch acts on a single point
    (``forces``: the caller takes that subgroup already), ``space_group`` itself otherwise; ``ties`` whether the points
    of the zone boundary run as all their shortest images; ``note`` what changed (``None``: nothing)."""

    from ..Grid.cell import reciprocal_lattice
    from ..Grid.kpoints import grid_stencil_lines, oblique_reciprocal_lattice, stencil_preserving_operations

    setting = fortran_generalized_wedge_setting()
    lattice_vectors = np.asarray(cell.lattice_vectors, dtype=np.float64)
    if (
        setting == "off"
        or not getattr(routines, "fortran", False)
        or not oblique_reciprocal_lattice(reciprocal_lattice(lattice_vectors))
    ):
        return space_group, False, None
    grouped = space_group is not None and int(space_group.order) > 1
    kept = space_group
    if grouped and not forces:
        counts, lines = grid_stencil_lines(cell, settings)
        kept = stencil_preserving_operations(space_group, lattice_vectors, counts, lines=lines)
    fewer = grouped and int(kept.order) < int(space_group.order)
    if not _applies(setting, routines):
        if not fewer:
            return space_group, False, None
        return space_group, False, (
            "Kpoint_Method generalized: PARSEC 1.5's wedge of every operation (Use_Fortran_Routines: .true.): "
            f"{int(space_group.order) - int(kept.order)} of the {int(space_group.order)} operations change the "
            "finite-difference operators of this oblique grid. PARSEC_FORTRAN_GENERALIZED_WEDGE=all takes the "
            "operations that keep them"
        )
    if not grouped or forces:
        return space_group, True, None
    note = None
    if fewer:
        note = (
            f"Kpoint_Method generalized: the wedge takes {int(kept.order)} of the {int(space_group.order)} operations of "
            "the space group, those that keep the finite-difference operators of this oblique grid (the others turn a "
            "grid axis onto another direction), with time reversal, and a point of the zone boundary runs as all its "
            "shortest images with equal shares, so that the wedge gives the energy of the same grid without symmetry "
            "(PARSEC_FORTRAN_GENERALIZED_WEDGE=off keeps every operation)"
        )
    return (kept if int(kept.order) > 1 else None), True, note


def fortran_magnetic_wedge(atoms, symmetry_atoms, specifications, periodic_cell, grid, mesh, *, noncollinear: bool,
                           routines, restart: bool, fixed_occupations: bool, movable, warnings: list[str]):
    """The :class:`~parsec_python.Grid.magnetic_group.MagneticSpaceGroup` that reduces the Monkhorst-Pack ``mesh``
    (``(dimensions, shift)``) of magnetic spinors on the Fortran-derived routines (``PARSEC_FORTRAN_MAGNETIC_WEDGE``),
    or ``None`` for PARSEC 1.5's wedge of the atoms' group.

    The magnetic group of the initial moments (non-collinear: ``Initial_Spin_Polarization`` times ``Initial_NCL_Moment``;
    collinear spin with spin-orbit coupling: the polarization along ``z``) among the operations of the crystal (the
    species that differ in their polarization alone counted as one) that map Fortran's grid (its counts and shift, the
    translations ``adjust_step`` made it take) and its finite-difference operators onto themselves, with every
    translation of each rotation, and, with the sign of each element, the mesh; ``movable`` (the flags of a ``bfgs`` or
    ``simple`` relaxation) keeps the elements that map movable atoms onto movable ones.  Where no element besides the
    identity remains, the identity alone without time reversal (the whole mesh).  The caller runs the mesh at its
    shortest representatives with the images of a point of the zone boundary at equal shares, as the default routines'
    wedge (:func:`parsec_python.Input.parsec_input._default_routines_magnetic_wedge`), and the loops average the density
    and the magnetization over the group.  ``None`` (PARSEC 1.5's wedge, with a note where the reason is not plain)
    under ``off``, under ``Use_Fortran_Routines: .true.`` without ``all``, for a ``Restart_Run`` and for the fixed
    occupations of ``occup.in``."""

    from ..Grid.kpoints import grid_stencil_lines, stencil_preserving_operations
    from ..Grid.magnetic_group import (
        atom_moments,
        compact_translations,
        element_subset,
        magnetic_space_group,
        mesh_keeping_elements,
        movable_subgroup,
        with_every_translation,
    )
    from ..Grid.pbc import fortran_grid_counts
    from ..Grid.space_group import find_grid_space_group, space_group_atom_images
    from .parsec_input import ParsecInputError, _chemical_symmetry_atoms

    setting = fortran_magnetic_wedge_setting()
    what = "non-collinear magnetism" if noncollinear else "spin-polarized spin-orbit coupling"
    if not _applies(setting, routines):
        if getattr(routines, "fortran", False) and setting != "off":
            warnings.append(
                f"Monkhorst_Pack_Grid of {what}: PARSEC 1.5's wedge of the space group of the atoms "
                "(Use_Fortran_Routines: .true.), which ignores the moments (an operation that turns them, and for "
                "collinear spin time reversal, maps the state onto another one). PARSEC_FORTRAN_MAGNETIC_WEDGE=all takes "
                "the magnetic group of the initial moments"
            )
        return None
    if restart or fixed_occupations:
        warnings.append(
            f"Monkhorst_Pack_Grid of {what}: PARSEC 1.5's wedge of the space group of the atoms is kept: "
            + ("a Restart_Run, whose start field need not keep the magnetic group of the initial moments"
               if restart else "the fixed occupations of occup.in")
            + f" ({FORTRAN_MAGNETIC_WEDGE_ENV})"
        )
        return None
    lattice_vectors = np.asarray(periodic_cell.lattice_vectors, dtype=np.float64)
    labelled = _chemical_symmetry_atoms(symmetry_atoms, specifications)
    try:
        counts = np.asarray(fortran_grid_counts(periodic_cell, grid)[0], dtype=np.int64)
        shift = tuple(float(value) for value in grid.shift)
        on_grid = find_grid_space_group(lattice_vectors, labelled, counts, shift)
        stencil_counts, lines = grid_stencil_lines(periodic_cell, grid)
        stencil = stencil_preserving_operations(on_grid, lattice_vectors, stencil_counts, lines=lines)
        candidates = with_every_translation(stencil, lattice_vectors, labelled, counts, shift)
        images = space_group_atom_images(candidates, lattice_vectors, labelled)
    except ValueError as error:
        raise ParsecInputError(f"symmetry operations: {error}") from error
    axis = None if noncollinear else (0.0, 0.0, 1.0)
    moments = atom_moments(atoms, specifications, axis=axis)
    magnetic = magnetic_space_group(candidates, images, moments, axis=axis)
    flagged = magnetic
    if movable is not None:
        try:
            flagged = movable_subgroup(magnetic, space_group_atom_images(magnetic, lattice_vectors, labelled), movable)
        except ValueError as error:
            raise ParsecInputError(f"symmetry operations: {error}") from error
    kept = mesh_keeping_elements(flagged, *mesh)
    group = compact_translations(kept)
    if group.element_count <= 1 and not group.time_reversal:
        group = element_subset(kept, [0]) if kept.order > 1 else kept
        warnings.append(
            f"Monkhorst_Pack_Grid of {what}: no element of the magnetic group of the initial moments besides the identity "
            "maps Fortran's grid, its finite-difference operators and the mesh onto themselves, so the whole mesh runs "
            "without time reversal at the shortest images of its points (PARSEC 1.5 reduces it by the space group of the "
            f"atoms, which ignores the moments; {FORTRAN_MAGNETIC_WEDGE_ENV}=off keeps that)"
        )
        return group
    body = (
        f"the {group.element_count} operations of the space group and time reversal (the initial moments are zero)"
        if group.time_reversal
        else f"the magnetic group of the initial moments, {group.element_count} operations of the space group, "
        f"{group.antiunitary_count} of them with time reversal (k -> -R k)"
    )
    warnings.append(
        f"Monkhorst_Pack_Grid of {what}: the mesh is reduced to the irreducible wedge of {body}, at the shortest "
        "representatives of its points with the images of a point of the zone boundary at equal shares, and the density "
        "and the magnetization are averaged over it (PARSEC 1.5 reduces it by the space group of the atoms, which "
        f"ignores the moments; {FORTRAN_MAGNETIC_WEDGE_ENV}=off keeps that)"
    )
    return group


__all__ = [
    "fortran_magnetic_wedge",
    "FORTRAN_GENERALIZED_WEDGE_ENV",
    "FORTRAN_MAGNETIC_WEDGE_ENV",
    "FORTRAN_SLAB_WEDGE_ENV",
    "WEDGE_VALUES",
    "fortran_generalized_wedge_setting",
    "fortran_magnetic_wedge_setting",
    "fortran_slab_wedge_setting",
    "slab_stencil_subgroup",
    "stencil_exact_generalized_group",
    "stencil_exact_slab_mesh",
]
