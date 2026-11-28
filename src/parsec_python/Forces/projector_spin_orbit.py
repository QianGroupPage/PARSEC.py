"""Forces of the spin-orbit term of a fully relativistic UPF potential (:mod:`parsec_python.Eigensolvers.projector_soc`).

The spin-orbit energy of spinor states ``n`` (``f_n`` electrons) is ``E_SO = sum_n f_n <psi_n|Phi M Phi^H|psi_n>`` with the
columns ``phi_c(r - R) = sqrt(dV) R_c(|r - R|) Y_lm(r - R)`` of each atom and the real symmetric coefficient matrix ``M``
(``s a L.S`` per projector).  The columns depend on the atom position only through ``r - R``, so with the overlaps
``o_(sigma,c) = <phi_c|psi_sigma>`` and ``d o/dR = -<G_c|psi_sigma>``, ``G_c = grad_r phi_c``,

``F_a = -dE_SO/dR_a = 2 sum_n f_n Re sum_(sigma,c) conj(<G_c|psi_n,sigma>) (M o_n)_(sigma,c)``.

The radial functions and slopes are those the scalar projectors of the same potential use in their forces
(:func:`~parsec_python.Pseudopotential.radial_derivatives.radial_projector_with_derivative`, the cubic spline and its derivative
with ``Cubic_Spline``), divided by ``sqrt(w_j)`` as in :class:`~parsec_python.Eigensolvers.projector_soc.SpinOrbitChannel`.
The columns of the double grid are not differentiated here.  The Bloch phase of a k-point is not differentiated (it does not
depend on the atom position).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from ..Eigensolvers.projector_soc import AtomProjectorSpinOrbit, spin_orbit_channels
from ..models import Atom, SpeciesPotential
from ..Pseudopotential import ParsecPseudopotential, ParsecRadialSpline
from ..Pseudopotential.radial_derivatives import radial_projector_with_derivative, spline_derivative
from ..V_ion import ionic_potential as _ionic
from ..V_ion.ionic_potential import _projector_support_radius
from .nonlocal_force import _PROJECTOR_GRADIENT_FLOOR
from .spin_orbit import _BLOCK_BYTES, _sparse_module, complex_harmonics_with_gradients


@dataclass(frozen=True)
class AtomProjectorGradients:
    """``grad_r phi_c`` of one atom on the support rows of its columns: ``components`` has shape ``(3, rows, N)``."""

    atom_index: int
    support_rows: np.ndarray
    components: np.ndarray


def build_projector_spin_orbit_gradients(
    grid,
    atoms: Sequence[Atom],
    potentials: Mapping[str, ParsecPseudopotential],
    specifications: Mapping[str, SpeciesPotential],
    projectors: Sequence[AtomProjectorSpinOrbit],
    lattice_vectors: np.ndarray | None = None,
    k_point: np.ndarray | None = None,
) -> list[AtomProjectorGradients]:
    """Gradients of the columns that :func:`~parsec_python.Eigensolvers.projector_soc.build_projector_spin_orbit` made.

    ``projectors`` are those columns: the images, support radius, Bloch phase and radial interpolation are rebuilt from the
    same arguments and the rows must come out equal.  Within ``_PROJECTOR_GRADIENT_FLOOR`` of an atom the gradient is
    evaluated at that distance, as for the scalar projectors.  With ``Double_Grid_Order`` above 1 each coarse point
    sums the gradients of its fine samples with the weights of the columns (the support, which coarse points have a fine
    point inside the cutoff, is held fixed: the radial tables vanish there).
    """

    from ..V_ion.double_grid import double_grid_support

    order = int(getattr(getattr(grid, "settings", None), "double_grid_order", 1) or 1)
    spacing = float(getattr(grid, "spacing", 0.0))
    sqrt_dv = np.sqrt(grid.volume_element)
    k_vector = None if k_point is None else np.asarray(k_point, dtype=float)
    result: list[AtomProjectorGradients] = []
    for atom_projectors in projectors:
        atom = atoms[atom_projectors.atom_index]
        potential = potentials[atom.symbol]
        specification = specifications[atom.symbol]
        local_l = specification.local_angular_momentum
        channels = spin_orbit_channels(potential)
        support_radius = _projector_support_radius(potential)
        position = np.asarray(atom.position, dtype=np.float64)
        translations = (
            np.zeros((1, 3))
            if lattice_vectors is None
            else _ionic._periodic_image_translations(lattice_vectors, support_radius)
        )
        tables = []
        for channel in channels:
            weighted, weighted_slope, _ = radial_projector_with_derivative(
                potential, channel.angular_momentum, local_l, channel.index
            )
            scale = 1.0 / np.sqrt(
                next(
                    c.weight
                    for c in potential.kb_channels
                    if c.angular_momentum == channel.angular_momentum and c.index == channel.index
                )
            )
            table, slope = weighted * scale, weighted_slope * scale
            spline = (
                ParsecRadialSpline.from_positive_grid(potential.radii, table, grid.settings.stencil_half_width)
                if specification.use_spline
                else None
            )
            tables.append((table, slope, spline))
        rows_union = atom_projectors.support_rows
        components = np.zeros((3, rows_union.size, atom_projectors.column_count), dtype=complex)
        seen: list[np.ndarray] = []
        for translation in translations:
            if order > 1:
                support = double_grid_support(grid.coordinates, position + translation, support_radius, order, spacing)
                rows = support.rows
                fine = support.radius.shape[1]
                relative, distance, weights = support.relative.reshape(-1, 3), support.radius.reshape(-1), support.weights
            else:
                rows, relative, distance = _ionic._support_finder(grid, position + translation, support_radius)
                weights = None
            if not rows.size:
                continue
            seen.append(rows)
            phase = (
                np.ones(rows.size)
                if k_vector is None
                else np.exp(-1j * ((grid.coordinates[rows] - translation) @ k_vector))
            )
            scale_rows = sqrt_dv * phase
            clamped = np.maximum(distance, max(potential.radii[0], _PROJECTOR_GRADIENT_FLOOR))
            inverse = 1.0 / clamped
            unit = relative * inverse[:, None]
            local_rows = np.searchsorted(rows_union, rows)
            start = 0
            for channel, (table, slope_table, spline) in zip(channels, tables):
                l = channel.angular_momentum
                width = 2 * l + 1
                harmonics, harmonic_gradients = complex_harmonics_with_gradients(l, unit, inverse)
                if spline is not None:
                    value = spline(np.maximum(clamped, potential.radii[0]))
                    slope = spline_derivative(spline, np.maximum(clamped, potential.radii[0]))
                else:
                    value = np.interp(clamped, potential.radii, table, left=table[0], right=0.0)
                    slope = np.interp(clamped, potential.radii, slope_table, right=0.0)
                gradient = value[:, None, None] * harmonic_gradients + (slope[:, None] * harmonics)[:, :, None] * unit[:, None, :]
                if weights is not None:
                    gradient = np.einsum("pf,pfmc->pmc", weights, gradient.reshape(rows.size, fine, width, 3))
                gradient = scale_rows[:, None, None] * gradient
                for axis in range(3):
                    components[axis, local_rows, start : start + width] += gradient[:, :, axis]
                start += width
        union = np.unique(np.concatenate(seen)) if seen else np.empty(0, dtype=np.int64)
        if not np.array_equal(union, rows_union):
            raise ValueError("the spin-orbit projectors were not built from these atoms, grid and lattice")
        result.append(AtomProjectorGradients(atom_projectors.atom_index, rows_union, components))
    return result


@dataclass(frozen=True)
class ProjectorSpinOrbitForceOperator:
    """Columns and gradients of the projector-form spin-orbit atoms as sparse matrices.

    ``overlap`` is ``Phi^H`` of all atoms stacked, ``(N_total, grid)``; ``gradient[c]`` the same for the component ``c`` of
    ``grad_r Phi``.  ``coefficients`` is the sparse real block matrix ``M`` over ``(spin, column)`` of size
    ``(2 N_total, 2 N_total)`` (``sigma * N_total + column``); ``owner`` gives the atom (index into the atoms of the
    calculation) of each column.
    """

    overlap: sp.csr_matrix
    gradient: tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]
    coefficients: sp.csr_matrix
    owner: np.ndarray

    @property
    def column_count(self) -> int:
        return int(self.owner.size)


def build_projector_spin_orbit_force_operator(
    grid,
    atoms: Sequence[Atom],
    potentials: Mapping[str, ParsecPseudopotential],
    specifications: Mapping[str, SpeciesPotential],
    projectors: Sequence[AtomProjectorSpinOrbit],
    lattice_vectors: np.ndarray | None = None,
    k_point: np.ndarray | None = None,
) -> ProjectorSpinOrbitForceOperator:
    """Sparse columns and gradients of ``projectors`` (see :func:`build_projector_spin_orbit_gradients`)."""

    gradients = build_projector_spin_orbit_gradients(
        grid, atoms, potentials, specifications, projectors, lattice_vectors, k_point
    )
    total = sum(atom.column_count for atom in projectors)
    overlap_blocks: list[sp.csr_matrix] = []
    gradient_blocks: list[list[sp.csr_matrix]] = [[], [], []]
    owners: list[np.ndarray] = []
    diagonals: list[sp.csr_matrix] = []
    for atom, gradient in zip(projectors, gradients):
        rows = atom.support_rows
        count = atom.column_count
        columns = np.tile(rows, count)
        row_index = np.repeat(np.arange(count), rows.size)

        def block(values: np.ndarray) -> sp.csr_matrix:  # values: (count, rows)
            return sp.csr_matrix((values.ravel(), (row_index, columns)), shape=(count, grid.size), dtype=complex)

        overlap_blocks.append(block(atom.projectors.conj().T))
        for axis in range(3):
            gradient_blocks[axis].append(block(gradient.components[axis].conj().T))
        owners.append(np.full(count, atom.atom_index, dtype=np.int64))
        diagonals.append(sp.csr_matrix(atom.coefficients))
    # M over (spin, column) with the columns of all atoms: block diagonal over atoms inside each (spin, spin') block
    spin_matrices = []
    for out in range(2):
        row_of_blocks = []
        for into in range(2):
            parts = []
            for atom, matrix in zip(projectors, diagonals):
                n = atom.column_count
                parts.append(matrix[out * n : (out + 1) * n, into * n : (into + 1) * n])
            row_of_blocks.append(sp.block_diag(parts, format="csr") if parts else sp.csr_matrix((0, 0)))
        spin_matrices.append(row_of_blocks)
    coefficients = sp.bmat(spin_matrices, format="csr") if projectors else sp.csr_matrix((0, 0))

    def stack(blocks: list[sp.csr_matrix]) -> sp.csr_matrix:
        if not blocks:
            return sp.csr_matrix((0, grid.size), dtype=complex)
        return sp.csr_matrix(sp.vstack(blocks, format="csr"), dtype=complex)

    return ProjectorSpinOrbitForceOperator(
        overlap=stack(overlap_blocks),
        gradient=tuple(stack(blocks) for blocks in gradient_blocks),  # type: ignore[arg-type]
        coefficients=coefficients,
        owner=np.concatenate(owners) if owners else np.empty(0, dtype=np.int64),
    )


def projector_spin_orbit_forces(
    operator: ProjectorSpinOrbitForceOperator,
    spinors,
    weights: np.ndarray,
    atom_count: int,
    *,
    xp=np,
    sparse=None,
    block_bytes: int = _BLOCK_BYTES,
) -> np.ndarray:
    """``(atoms, 3)`` forces in Ry/bohr of the projector-form spin-orbit term on the spinors ``(2 grid, states)``.

    ``weights`` holds the electrons of each state times the k-point weight.
    """

    weights = np.asarray(weights, dtype=np.float64)
    forces = np.zeros((atom_count, 3), dtype=np.float64)
    occupied = np.flatnonzero(weights != 0.0)
    if operator.column_count == 0 or not occupied.size:
        return forces
    sparse = _sparse_module(xp) if sparse is None else sparse
    overlap = sparse.csr_matrix(operator.overlap)
    gradient = [sparse.csr_matrix(component) for component in operator.gradient]
    coefficients = sparse.csr_matrix(operator.coefficients.astype(np.complex128))
    grid_size = int(spinors.shape[0]) // 2
    columns = operator.column_count
    width = max(1, int(block_bytes // (16 * (2 * grid_size + 2 * columns * 5))))
    per_column = np.zeros((columns, 3))
    for start in range(0, int(occupied.size), width):
        chosen = occupied[start : start + width]
        block = xp.ascontiguousarray(spinors[:, xp.asarray(chosen)]).astype(xp.complex128, copy=False)
        up, down = block[:grid_size], block[grid_size:]
        count = int(chosen.size)
        state_weights = xp.asarray(weights[chosen])
        overlaps = xp.concatenate((overlap @ up, overlap @ down), axis=0)  # (2 columns, count)
        coupled = coefficients @ overlaps
        for axis in range(3):
            slopes = xp.concatenate((gradient[axis] @ up, gradient[axis] @ down), axis=0)
            pair = xp.conj(slopes) * coupled  # (2 columns, count)
            per_spin = pair[:columns] + pair[columns:]
            contribution = 2.0 * (per_spin.real @ state_weights)
            per_column[:, axis] += np.asarray(contribution.get() if hasattr(contribution, "get") else contribution)
    for axis in range(3):
        forces[:, axis] = np.bincount(operator.owner, weights=per_column[:, axis], minlength=atom_count)
    return forces


__all__ = [
    "AtomProjectorGradients",
    "ProjectorSpinOrbitForceOperator",
    "build_projector_spin_orbit_force_operator",
    "build_projector_spin_orbit_gradients",
    "projector_spin_orbit_forces",
]
