"""Spin-orbit coupling of projector-form pseudopotentials: the fully relativistic UPF files (``nc-fr``, ``has_so``).

A fully relativistic UPF file gives, for each ``l >= 1``, projectors ``beta_{ljk}`` of both ``j = l +- 1/2`` and the
nonlocal operator (QE's definition)

    V_NL = sum_{l,j,k} s_{ljk} |p_{ljk}> Pi_{lj} <p_{ljk}| ,    p_{ljk}(r) = sqrt|d_{ljk}| beta_{ljk}(r)/r ,

with the projector ``Pi_{lj}`` onto the angular-spin states of ``j`` acting on the angular and spin part of the
projector,

    Pi_{l+1/2} = (l + 1 + L.sigma)/(2l+1) = w+ + 2 L.S/(2l+1),    Pi_{l-1/2} = (l - L.sigma)/(2l+1) = w- - 2 L.S/(2l+1),

``w+ = (l+1)/(2l+1)``, ``w- = l/(2l+1)``, ``L.sigma = 2 L.S``.  The part with ``w_j`` is the ordinary separable operator
of :func:`~parsec_python.Pseudopotential.upf.kleinman_bylander_channels` (the radial functions there are multiplied by
``sqrt(w_j)``); what is left is

    V_LS = sum_{l,j,k} s_{ljk} a_{lj} sum_{m sigma, m' sigma'} |p_{ljk} Y_lm sigma> <l m sigma| L.S |l m' sigma'> <p_{ljk} Y_lm' sigma'| ,
    a_{l,l+1/2} = + 2/(2l+1),    a_{l,l-1/2} = - 2/(2l+1),

the matrix of ``L.S`` between the complex harmonics ``Y_lm`` (Condon-Shortley) and the spin components, sandwiched between
the projectors of each ``(l, j, k)``.  There is no ``v_ion``/``v_so`` pair here as in the semilocal form of PARSEC
(:mod:`parsec_python.Eigensolvers.perturbative_soc`), no averaging over ``j``: every projector keeps its own ``j``, its own
sign and its own number in the file.

:func:`build_projector_spin_orbit` samples the columns ``p_{ljk}(r) Y_lm(r)`` on the grid (images and Bloch phase of a
periodic cell, the double grid, ``Cubic_Spline`` as the scalar projectors); :func:`spin_orbit_matrix` is the matrix of
``V_LS`` between a set of states of each spin, the ``2n x 2n`` block that
:func:`~parsec_python.Eigensolvers.perturbative_soc.perturbative_spin_orbit_correction` adds to the eigenvalues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..Grid import RealSpaceGrid
from ..models import Atom, SpeciesPotential
from ..Pseudopotential import ParsecPseudopotential, ParsecRadialSpline
from .perturbative_soc import complex_spherical_harmonics


def angular_spin_matrix(angular_momentum: int) -> np.ndarray:
    """``L.S`` between the states ``|sigma, m>`` of one ``l``, ``S = sigma/2`` (so ``2 L.S = L.sigma``).

    The basis is ordered ``sigma`` major: the ``2l+1`` states ``m = -l ... l`` of spin up, then those of spin down.
    ``L.S = Lz Sz + (L+ S- + L- S+)/2`` with ``L+- |l m> = sqrt(l(l+1) - m(m +- 1)) |l m +- 1>``.  Its eigenvalues are
    ``l/2`` (``j = l+1/2``, ``2l+2`` times) and ``-(l+1)/2`` (``j = l-1/2``, ``2l`` times).
    """

    l = int(angular_momentum)
    width = 2 * l + 1
    m = np.arange(-l, l + 1)
    lz = np.diag(m.astype(float))
    raising = np.zeros((width, width))
    for column in range(width - 1):
        raising[column + 1, column] = np.sqrt(l * (l + 1) - m[column] * (m[column] + 1))
    lowering = raising.T
    sz = np.diag([0.5, -0.5])
    s_plus = np.array([[0.0, 1.0], [0.0, 0.0]])
    s_minus = s_plus.T
    return np.kron(sz, lz) + 0.5 * (np.kron(s_minus, raising) + np.kron(s_plus, lowering))


@dataclass(frozen=True)
class SpinOrbitChannel:
    """One projector ``p_{ljk}`` of a fully relativistic UPF potential, ``l >= 1``.

    ``table`` is the radial function ``sqrt|d| beta/r`` of the projector of ``j`` on its own (the channel of the
    scalar operator divided by ``sqrt(w_j)``), ``sign`` the sign of its coupling, ``coefficient`` the ``a_{lj}``
    of ``V_LS`` (``+-2/(2l+1)``), ``position`` the place of the channel in ``kb_channels`` (``radial_projector``'s
    ``(l, index)``).
    """

    angular_momentum: int
    total_angular_momentum: float
    index: int
    sign: float
    coefficient: float
    table: np.ndarray


def uses_projector_spin_orbit(potential: ParsecPseudopotential) -> bool:
    """A potential whose spin-orbit term is given by projectors of both ``j`` (a fully relativistic UPF file)."""

    return bool(getattr(potential, "fully_relativistic", False))


def spin_orbit_channels(potential: ParsecPseudopotential) -> tuple[SpinOrbitChannel, ...]:
    """The projectors with ``l >= 1`` of a fully relativistic UPF potential, in the order of its ``kb_channels``."""

    if not uses_projector_spin_orbit(potential):
        return ()
    channels = []
    for channel in potential.kb_channels:
        l = channel.angular_momentum
        if l < 1 or channel.total_angular_momentum is None:
            continue
        upper = abs(channel.total_angular_momentum - (l + 0.5)) < 1.0e-9
        channels.append(
            SpinOrbitChannel(
                angular_momentum=l,
                total_angular_momentum=float(channel.total_angular_momentum),
                index=channel.index,
                sign=channel.sign,
                coefficient=(2.0 if upper else -2.0) / (2 * l + 1),
                table=np.asarray(channel.values, dtype=float) / np.sqrt(channel.weight),
            )
        )
    return tuple(channels)


def require_semilocal_spin_orbit(atoms, potentials, specifications, what: str) -> None:
    """Stop where a route reads the PARSEC-form ``v_ion``/``v_so`` columns and an atom has projector-form spin-orbit.

    The forces and the devices take the 16 columns of :class:`~parsec_python.Eigensolvers.perturbative_soc.AtomSpinOrbitProjectors`;
    for a fully relativistic UPF species they would find no channels and leave the spin-orbit term out without a word.
    """

    for atom in atoms:
        if specifications[atom.symbol].spin_orbit and uses_projector_spin_orbit(potentials[atom.symbol]):
            raise NotImplementedError(
                f"{what} is not implemented for species {atom.symbol!r}, whose spin-orbit term comes from the "
                f"projectors of a fully relativistic UPF file (Eigensolvers/projector_soc.py)"
            )


def has_spin_orbit_projectors(potential: ParsecPseudopotential) -> bool:
    return bool(spin_orbit_channels(potential))


def spin_orbit_coefficients(channels: Sequence[SpinOrbitChannel]) -> np.ndarray:
    """The ``2N x 2N`` matrix ``M`` of ``V_LS = sum |phi_c sigma> M[c sigma, c' sigma'] <phi_c' sigma'|``.

    The columns ``c`` are the ``2l+1`` complex harmonics of each channel in turn, ``N`` of them; the index of ``M``
    is ``sigma * N + c``.  Channels do not couple: ``M`` is block diagonal over them,
    ``s a L.S`` in each block.
    """

    count = sum(2 * channel.angular_momentum + 1 for channel in channels)
    matrix = np.zeros((2 * count, 2 * count))
    start = 0
    for channel in channels:
        width = 2 * channel.angular_momentum + 1
        block = channel.sign * channel.coefficient * angular_spin_matrix(channel.angular_momentum)
        for spin_out in range(2):
            for spin_in in range(2):
                matrix[
                    spin_out * count + start : spin_out * count + start + width,
                    spin_in * count + start : spin_in * count + start + width,
                ] = block[spin_out * width : (spin_out + 1) * width, spin_in * width : (spin_in + 1) * width]
        start += width
    return matrix


@dataclass(frozen=True)
class AtomProjectorSpinOrbit:
    """The columns ``p_{ljk}(r) Y_lm(r)`` of one atom on the grid and the coefficient matrix of its ``V_LS``.

    ``projectors`` has shape ``(len(support_rows), N)`` (complex, the grid weight ``sqrt(dV)`` included) with
    the columns ordered by channel and ``m = -l ... l``; ``labels[c] = (channel number, l, m)``;
    ``coefficients`` is :func:`spin_orbit_coefficients` of the atom's channels, shared by the atoms of a species.
    """

    atom_index: int
    support_rows: np.ndarray
    projectors: np.ndarray
    coefficients: np.ndarray
    labels: tuple[tuple[int, int, int], ...]

    @property
    def column_count(self) -> int:
        return self.projectors.shape[1]


def build_projector_spin_orbit(
    grid: RealSpaceGrid,
    atoms: Sequence[Atom],
    potentials: Mapping[str, ParsecPseudopotential],
    specifications: Mapping[str, SpeciesPotential],
    lattice_vectors: np.ndarray | None = None,
    k_point: np.ndarray | None = None,
) -> list[AtomProjectorSpinOrbit]:
    """The spin-orbit columns of every atom whose species has ``SO_PSP`` and a fully relativistic UPF potential.

    The columns are sampled like the scalar projectors of the same potential
    (:func:`~parsec_python.V_ion.ionic_potential.build_nonlocal_projectors`,
    :func:`~parsec_python.V_ion.double_grid.build_double_grid_projectors`): the same support radius and radial
    table, ``Cubic_Spline`` when the species has it, the double grid of ``Double_Grid_Order``.  With
    ``lattice_vectors`` the images of an atom are summed; with ``k_point`` each image has the position-dependent
    Bloch factor ``exp(-i k.(r - T))`` of the periodic-``u`` picture, as in the PARSEC-form builder.
    """

    from ..V_ion.double_grid import double_grid_support, interpolate_projector
    from ..V_ion.ionic_potential import _periodic_image_translations, _projector_support_radius, _support_finder

    order = int(getattr(getattr(grid, "settings", None), "double_grid_order", 1) or 1)
    sqrt_dv = np.sqrt(grid.volume_element)
    spacing = float(getattr(grid, "spacing", 0.0))
    k_vector = None if k_point is None else np.asarray(k_point, dtype=float)
    result: list[AtomProjectorSpinOrbit] = []
    species_cache: dict[str, tuple[tuple[SpinOrbitChannel, ...], np.ndarray, list]] = {}
    for atom_index, atom in enumerate(atoms):
        specification = specifications[atom.symbol]
        potential = potentials[atom.symbol]
        if not specification.spin_orbit or not uses_projector_spin_orbit(potential):
            continue
        if atom.symbol not in species_cache:
            channels = spin_orbit_channels(potential)
            splines = [
                ParsecRadialSpline.from_positive_grid(potential.radii, channel.table, grid.settings.stencil_half_width)
                if specification.use_spline
                else None
                for channel in channels
            ]
            species_cache[atom.symbol] = (channels, spin_orbit_coefficients(channels), splines)
        channels, coefficients, splines = species_cache[atom.symbol]
        if not channels:
            continue
        support_radius = _projector_support_radius(potential)
        position = np.asarray(atom.position, dtype=np.float64)
        translations = (
            np.zeros((1, 3)) if lattice_vectors is None else _periodic_image_translations(lattice_vectors, support_radius)
        )
        images = []
        for translation in translations:
            if order > 1:
                support = double_grid_support(grid.coordinates, position + translation, support_radius, order, spacing)
                rows = support.rows
                if not rows.size:
                    continue
                geometry = (support.radius, support.relative, support.weights)
            else:
                rows, relative, radius = _support_finder(grid, position + translation, support_radius)
                if not rows.size:
                    continue
                geometry = (radius, relative, None)
            phase = (
                1.0
                if k_vector is None
                else np.exp(-1j * ((grid.coordinates[rows] - translation) @ k_vector))
            )
            images.append((rows, geometry, phase))
        if not images:
            continue
        union = np.unique(np.concatenate([image[0] for image in images]))
        count = coefficients.shape[0] // 2
        columns = np.zeros((union.size, count), dtype=complex)
        labels: list[tuple[int, int, int]] = []
        start = 0
        for number, channel in enumerate(channels):
            l = channel.angular_momentum
            width = 2 * l + 1
            labels.extend((number, l, m) for m in range(-l, l + 1))
            for rows, (radius, relative, weights), phase in images:
                local = np.searchsorted(union, rows)
                phase_column = phase if np.isscalar(phase) else phase[:, None]
                if weights is None:
                    radial = interpolate_projector(potential, channel.table, radius, splines[number])
                    values = (sqrt_dv * radial)[:, None] * complex_spherical_harmonics(l, relative)
                else:
                    points, fine = radius.shape
                    radial = interpolate_projector(potential, channel.table, radius.reshape(-1), splines[number])
                    harmonics = complex_spherical_harmonics(l, relative.reshape(-1, 3))
                    scaled = (sqrt_dv * radial)[:, None] * harmonics
                    values = np.einsum("pm,pmh->ph", weights, scaled.reshape(points, fine, width))
                columns[local, start : start + width] += phase_column * values
            start += width
        result.append(
            AtomProjectorSpinOrbit(
                atom_index=atom_index,
                support_rows=union,
                projectors=columns,
                coefficients=coefficients,
                labels=tuple(labels),
            )
        )
    return result


def projector_overlaps(atom: AtomProjectorSpinOrbit, wavefunctions: np.ndarray) -> np.ndarray:
    """``<phi_c|psi_n>`` of the atom's columns with the states (grid vectors), shape ``(N, n)``."""

    return atom.projectors.conj().T @ np.asarray(wavefunctions[atom.support_rows, :], dtype=complex)


def spin_orbit_matrix(
    projectors: Sequence[AtomProjectorSpinOrbit],
    wavefunctions_up: np.ndarray,
    wavefunctions_down: np.ndarray | None = None,
) -> np.ndarray:
    """``<psi_i sigma| V_LS |psi_j sigma'>`` between the states of the two spin channels, shape ``(2n, 2n)``.

    The index is ``sigma * n + i``: the up states, then the down states (the order of
    :func:`~parsec_python.Eigensolvers.perturbative_soc.perturbative_spin_orbit_correction`).
    ``wavefunctions_down`` defaults to the up states (a spin-unpolarized ground state).
    """

    down = wavefunctions_up if wavefunctions_down is None else wavefunctions_down
    n_up, n_down = wavefunctions_up.shape[1], down.shape[1]
    matrix = np.zeros((n_up + n_down, n_up + n_down), dtype=complex)
    for atom in projectors:
        count = atom.column_count
        overlaps = np.zeros((2 * count, n_up + n_down), dtype=complex)
        overlaps[:count, :n_up] = projector_overlaps(atom, wavefunctions_up)
        overlaps[count:, n_up:] = projector_overlaps(atom, down)
        matrix += overlaps.conj().T @ (atom.coefficients @ overlaps)
    return 0.5 * (matrix + matrix.conj().T)


__all__ = [
    "AtomProjectorSpinOrbit",
    "SpinOrbitChannel",
    "angular_spin_matrix",
    "build_projector_spin_orbit",
    "has_spin_orbit_projectors",
    "require_semilocal_spin_orbit",
    "projector_overlaps",
    "spin_orbit_channels",
    "spin_orbit_coefficients",
    "spin_orbit_matrix",
    "uses_projector_spin_orbit",
]
