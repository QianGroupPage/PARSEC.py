"""The second SCF of a single point whose density average continues with a subgroup of its space group.

``PARSEC_KPOINT_LIST_DENSITY_GROUP=staged`` (:func:`parsec_python.Grid.list_density_group.list_density_group`): a
``Kpoint_List`` whose stars are complete on an oblique grid converges first with its density averaged over every
operation of the space group, which no average over fewer operations moves far, and then continues from the input
potentials of that state with the density averaged over the operations that keep the grid's finite-difference
operators and map its points onto themselves (``SinglePointInput.density_stage_group``): the fixed point of the
discrete problem next to the first state, where an SCF with the exact average from the atomic start can reach another
solution (collinear-spin bcc Fe: two solutions 2.9e-3 Ry apart).
"""

from __future__ import annotations

from dataclasses import replace


def staged_density_system(system):
    """The prepared periodic system of the second SCF (its input's ``space_group`` the stage group, the density
    symmetry that of the stage group), or ``None`` where the input has no stage group or averages no density."""

    problem = getattr(system, "input", None)
    group = getattr(problem, "density_stage_group", None)
    if group is None or getattr(system, "density_symmetry", None) is None:
        return None
    from ..Grid.space_group import periodic_grid_symmetry

    stage_input = replace(problem, space_group=group, density_stage_group=None)
    return replace(system, input=stage_input, density_symmetry=periodic_grid_symmetry(system.grid, group))


def stage_note(first_iterations: int, group) -> str:
    """The ``parsec.out`` line between the two SCFs."""

    return (
        f" Density average of the Kpoint_List: the SCF converged in {int(first_iterations)} iterations with the average "
        f"over every operation; it continues from that state with the average over the {int(group.order)} operations "
        "that keep the grid's finite-difference operators (PARSEC_KPOINT_LIST_DENSITY_GROUP=staged)"
    )


__all__ = ["stage_note", "staged_density_system"]
