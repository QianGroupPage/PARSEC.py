"""Fock exchange of a periodic cell: pair potentials by FFT, Bloch orbitals and ACE per k-point.

Conventions are those of :mod:`parsec_python.V_xc.exchange_operator`: the
columns of an orbital block are ``q = sqrt(dV) psi`` (``sum |q|**2 = 1``),
energies and potentials are in Rydberg, occupations ``f`` lie in ``[0, 1]``
per spin and a set of orbitals carries the spin weight ``s`` (2 for an
unpolarized set, 1 for one channel of a spin-polarized run).

The box
-------
A periodic grid is an ``n0 x n1 x n2`` box of points along its step vectors
(:class:`GridBox`): Andrew Grieder's grids store it row-major (a reshape),
the Fortran-derived grid of a slab keeps the active points of its index box
(``to_box``).  The box lattice is ``n_i s_i`` (bulk: the cell; slab: ``a1,
a2`` and the height ``n3 h_z`` of the box along z), the reciprocal vectors
of the FFT indices are those of the box lattice.

Pair potentials
---------------
For a Bloch factor ``u_nk`` (``psi_nk = e^{ik.r} u_nk``) and an occupied one
``u_mk'``, the pair density ``conj(psi_mk') psi_nk`` is a Bloch function of
wave vector ``q = k - k'`` with the periodic part ``rho = conj(u_mk') u_nk /
dV`` (e/bohr**3).  Its potential under the exchange kernel is the Bloch
function of the same ``q`` with the periodic part

``w = ifftn(K(q + G) fftn(rho))``                                      (Ry)

with numpy's FFT conventions (``fftn`` unnormalized, ``ifftn`` with ``1/N``):
``fftn(rho)/N`` are the Fourier coefficients of ``rho`` and ``K(q + G)``
(Ry bohr**2, ``8 pi/|q + G|**2`` for the Coulomb kernel ``2/r``) is the
Fourier transform of the kernel, so no further ``1/Omega`` appears; this is
the convention of :func:`parsec_python.Hartree.gspace.solve_hartree_g_space`.
``K`` comes from :class:`parsec_python.Hartree.exchange_kernel.PeriodicExchangeKernel`
(the ``q + G = 0`` element regularized by the treatment of the Coulomb
singularity, ``Exx_Divergence``; a slab's kernel truncated along z,
``Exx_Slab_Coulomb``).  A kernel whose ``shape`` exceeds the box along a
non-periodic axis (the truncated slab kernel on its padded box) gets ``rho``
padded with zeros at the end of that axis and ``w`` cropped.

Exchange operator and energy
----------------------------
With the full Monkhorst-Pack mesh of ``N`` points (weights ``1/N``; or the ``N`` points of a generalized regular
grid, ``Kpoint_Method: generalized``, whose kernel is that of its superlattice),

``(V_x u)_nk = - (1/N) sum_k' sum_m f_mk' u_mk' w[conj(u_mk') u_nk; k - k']``,

and ``E_x = (s/2) sum_k w_k sum_n f_nk Re <u_nk | V_x u_nk>`` with the
weights ``w_k`` of the k-points solved.  The treatment of the Coulomb
singularity lives entirely in the ``q + G = 0`` element of ``K`` (it
multiplies the ``G = 0`` coefficient of a pair density, the overlap of the
two factors): there is no separate energy constant.  Those are the representatives of the
mesh under time reversal (:class:`BlochOrbitalSet`): the finite-difference
Bloch operator satisfies ``H_{-k} = conj(H_k)`` exactly, so the factor at
``-k`` is ``conj(u_k)``, used with the label ``-k`` (never moved by a
reciprocal lattice vector).  Or (``PARSEC_HYBRID_KPOINT_WEDGE``, since
2026-11-19; under ``auto`` for the Fock loop of an insulating start) the
irreducible wedge of the mesh under the operations of the space group that map
the grid, its finite-difference operators and the mesh onto themselves and time reversal
(:class:`MeshStars`; a mesh that time reversal does not keep keeps the pairs,
and the whole space group of a density average on the Fortran-derived
routines is not used for the images): the factor at an image ``k' = M^-T k`` is ``u_k`` with
the grid points permuted (``P_g u_k``, up to a constant phase that drops out
of ``u conj(u)``), as Quantum ESPRESSO's ``exxinit`` rotates the
wavefunctions of the irreducible k-points for the q-sum; the targets of
``V_x`` (the ACE operators, the energies with the wedge's weights) are the
k-points solved, the sources every point of the mesh (since 2026-11-29, ``PARSEC_HYBRID_LITTLE_GROUPS``, one point
of every orbit of the little group of each target where its orbitals are closed under it, the rest by the average
over that group: :mod:`parsec_python.V_xc.bloch_little_groups`).  At the Gamma point
alone the orbitals are real and :class:`PeriodicPairPoisson` serves the
exchange operator of :mod:`parsec_python.V_xc.exchange_operator` unchanged
(``q = 0``).

ACE per k-point
---------------
``W = V_x U`` of the orbital block ``U`` of a k-point: ``M = -U^H W = L L^H``
(Hermitian, symmetrized), ``xi = W L^-H``, ``V_ACE = -xi xi^H``
(:class:`BlochCompressedExchange`), the form of Lin, J. Chem. Theory Comput.
12, 2242 (2016) for complex orbitals.

Numerical modules do not print or open files: everything is returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from time import perf_counter
from typing import Sequence

import numpy as np
from scipy import fft as scipy_fft
from scipy.linalg import solve_triangular

from .exact_exchange import exchange_occupation_threshold


#: Pair densities solved together unless a caller chooses (``Exx_Batch_Size``).
DEFAULT_BATCH_SIZE = 32
#: Two k-points closer than this (bohr^-1) are one point (time-reversal partners, q keys).
K_TOLERANCE = 1.0e-8


def fft_workers() -> int:
    """Threads of the batched FFTs of the pair potentials: ``PARSEC_FFT_WORKERS``, else half the CPUs of the process.

    Half, as the k-point workers take (``acceleration/Parallel/pool.py``): the
    transforms of large batches are bound by memory bandwidth.  The exchange
    runs between the SCF loops of the Fock loop, when no other stage holds the
    cores; the transforms (scipy's pocketfft) are those of numpy, split over
    the batch.
    """

    value = os.environ.get("PARSEC_FFT_WORKERS", "").strip()
    if value:
        return max(1, int(value))
    affinity = getattr(os, "sched_getaffinity", None)
    available = len(affinity(0)) if callable(affinity) else (os.cpu_count() or 1)
    return max(1, available // 2)


# ---------------------------------------------------------------------------
# The box of a periodic grid.
# ---------------------------------------------------------------------------


class GridBox:
    """The FFT box of a periodic grid and the map between grid vectors and the box.

    ``shape`` is ``points_per_axis``; ``lattice`` the box lattice (rows ``n_i
    s_i``, bohr); ``periodic_axes`` the axes along which the grid wraps (a
    slab's third axis does not).  ``to_box``/``from_box`` take a batch of grid
    vectors ``(points, nb)`` to ``(nb, n0, n1, n2)`` and back.
    """

    def __init__(self, grid) -> None:
        self.shape = tuple(int(value) for value in grid.points_per_axis)
        self.size = int(grid.size)
        self.volume_element = float(grid.volume_element)
        index_min = getattr(grid, "index_min", None)
        count = int(np.prod(self.shape))
        if index_min is not None:
            # The Fortran-derived wire/slab grid: the active points of its index box.
            local = np.asarray(grid.integer_coordinates, dtype=np.int64) - np.asarray(index_min, dtype=np.int64)
            self.flat = np.ravel_multi_index(tuple(local.T), self.shape)
        elif self.size == count:
            self.flat = None
        else:
            raise NotImplementedError("the exchange of a periodic cell needs a grid that fills its box")
        modes = getattr(grid, "box_boundary_modes", None) or grid.boundary_modes
        self.periodic_axes = tuple(axis for axis, mode in enumerate(modes) if mode == "wrap")
        self.lattice = np.asarray(grid.step_vectors, dtype=np.float64) * np.asarray(self.shape, dtype=np.float64)[:, None]
        self.reciprocal = 2.0 * np.pi * np.linalg.inv(self.lattice).T

    def to_box(self, vectors: np.ndarray) -> np.ndarray:
        """``(points, nb)`` grid vectors as ``(nb, n0, n1, n2)``."""

        vectors = np.asarray(vectors)
        batch = vectors.shape[1]
        if self.flat is None:
            return np.ascontiguousarray(vectors.T).reshape((batch,) + self.shape)
        box = np.zeros((batch, int(np.prod(self.shape))), dtype=vectors.dtype)
        box[:, self.flat] = vectors.T
        return box.reshape((batch,) + self.shape)

    def from_box(self, box: np.ndarray) -> np.ndarray:
        """``(nb, n0, n1, n2)`` as grid vectors ``(points, nb)``."""

        batch = box.shape[0]
        flat = box.reshape(batch, -1)
        if self.flat is not None:
            flat = flat[:, self.flat]
        return np.ascontiguousarray(flat.T)


# ---------------------------------------------------------------------------
# The kernel.
# ---------------------------------------------------------------------------


def kernel_coefficients(functional, fraction: float) -> tuple[float, float, float | None]:
    """``(alpha, beta, omega)`` of the kernel ``alpha/r + beta erfc(omega r)/r`` of a Fock loop.

    The operator of the loop is ``fraction`` times the exchange of this
    kernel (:class:`parsec_python.SCF.hybrid.HybridDefinition`): one kernel
    of the functional gives ``(1, 0)``, ``(0, 1)`` or ``(1, -1)`` (Coulomb,
    erfc, erf) with ``fraction`` its weight, two kernels (CAM-B3LYP) the
    weighted kernel with ``fraction`` 1 -- the CAM coefficients of libxc
    divided by ``fraction``.
    """

    alpha = float(functional.alpha) / float(fraction)
    beta = float(functional.beta) / float(fraction)
    omega = None if beta == 0.0 else float(functional.omega)
    return alpha, beta, omega


#: ``Exx_Divergence`` -> the ``divergence`` and ``x_gamma_extrapolation`` of the kernel (``None``: its default).
DIVERGENCE_CHOICES = {
    None: (None, None),
    "auto": (None, None),
    "gygi-baldereschi": ("gygi-baldereschi", False),
    "gygi-baldereschi-x": ("gygi-baldereschi", True),
    "none": ("none", False),
}


def periodic_exchange_kernel(
    box: GridBox,
    k_mesh,
    *,
    alpha: float,
    beta: float,
    omega,
    divergence=None,
    auxiliary_exponent=None,
    slab_coulomb: str = "padded",
):
    """The exchange kernel of the run (:class:`parsec_python.Hartree.exchange_kernel.PeriodicExchangeKernel`).

    ``k_mesh`` are the counts of the full Monkhorst-Pack mesh (``(1, 1, 1)`` at
    the Gamma point; a slab's third count is 1).  ``divergence`` is
    ``Exx_Divergence``: ``auto`` (``None``, the kernel's default: Gygi-Baldereschi
    with the extrapolation on the ``1/r`` component of a bulk cell),
    ``gygi-baldereschi`` (Quantum ESPRESSO with ``x_gamma_extrapolation =
    .false.``), ``gygi-baldereschi-x`` (Quantum ESPRESSO's default) or ``none``;
    ``auxiliary_exponent`` (``Exx_Auxiliary_Exponent``, bohr^2) that of the
    Gygi-Baldereschi auxiliary function (``None``: the kernel's).  A slab's
    ``slab_coulomb`` (``Exx_Slab_Coulomb``): ``padded`` (the bulk kernel on the box
    padded to twice its height), ``truncated`` (the Coulomb kernel cut along z) or
    ``periodic`` (the bulk kernel on the unpadded slab box, Quantum ESPRESSO's convention).
    """

    from ..Hartree.exchange_kernel import PeriodicExchangeKernel

    if divergence not in DIVERGENCE_CHOICES:
        raise ValueError(f"unknown treatment of the Coulomb singularity {divergence!r}")
    treatment, extrapolation = DIVERGENCE_CHOICES[divergence]
    slab = tuple(box.periodic_axes) == (0, 1)
    keywords = dict(
        alpha=alpha,
        beta=beta,
        omega=omega,
        periodic_axes=(0, 1, 2) if slab and slab_coulomb == "periodic" else tuple(box.periodic_axes),
    )
    if slab and slab_coulomb != "periodic":
        keywords["slab_coulomb"] = slab_coulomb
    if treatment is not None:
        keywords["divergence"] = treatment
        keywords["x_gamma_extrapolation"] = extrapolation
    if auxiliary_exponent is not None:
        keywords["auxiliary_exponent"] = float(auxiliary_exponent)
    return PeriodicExchangeKernel(box.lattice, box.shape, _mesh_argument(k_mesh), **keywords)


def _mesh_argument(k_mesh):
    """Three counts, or the 3x3 integer superlattice of a generalized grid (``Kpoint_Method: generalized``)."""

    if np.asarray(k_mesh).shape == (3, 3):
        return np.asarray(k_mesh, dtype=np.int64)
    return tuple(int(n) for n in k_mesh)


class PeriodicPairPotentials:
    """``w = ifftn(K(q + G) fftn(rho))`` of batches of pair densities on the box of a periodic grid.

    ``solve(densities, q)`` takes complex grid vectors ``(points, nb)`` of one
    Bloch wave vector ``q`` (bohr^-1) and returns the periodic parts of their
    potentials (Ry).  ``solve_real`` serves real densities at ``q = 0``.
    The kernel values of the q-points met are kept (one array per q).
    ``solves`` and ``seconds`` count the work.
    """

    def __init__(self, box: GridBox, kernel) -> None:
        self.box = box
        self.kernel = kernel
        self.fft_shape = tuple(int(value) for value in getattr(kernel, "shape", box.shape))
        if len(self.fft_shape) != 3 or any(f < b for f, b in zip(self.fft_shape, box.shape)):
            raise ValueError("the kernel's FFT box must hold the grid box")
        for axis, (f, b) in enumerate(zip(self.fft_shape, box.shape)):
            if f != b and axis in box.periodic_axes:
                raise ValueError("a kernel may pad the box along non-periodic axes only")
        self.padded = self.fft_shape != box.shape
        self._values: dict = {}
        self.solves = 0
        self.seconds = 0.0
        describe = getattr(kernel, "describe", None)
        self.description = f"FFT pair potentials on the {'x'.join(str(n) for n in self.fft_shape)} box, " + (
            describe() if callable(describe) else str(getattr(kernel, "description", type(kernel).__name__))
        )

    def kernel_values(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        key = tuple(np.round(q / K_TOLERANCE).astype(np.int64))
        values = self._values.get(key)
        if values is None:
            values = np.asarray(self.kernel.values(q), dtype=np.float64)
            if values.shape != self.fft_shape:
                raise ValueError("the kernel values do not match its FFT box")
            self._values[key] = values
        return values

    def forget(self) -> None:
        """Drop the kept kernel values (one exchange evaluation keeps those it met)."""

        self._values.clear()

    def _padded(self, box: np.ndarray) -> np.ndarray:
        if not self.padded:
            return box
        padded = np.zeros((box.shape[0],) + self.fft_shape, dtype=box.dtype)
        padded[(slice(None),) + tuple(slice(0, n) for n in self.box.shape)] = box
        return padded

    def _cropped(self, box: np.ndarray) -> np.ndarray:
        if not self.padded:
            return box
        return box[(slice(None),) + tuple(slice(0, n) for n in self.box.shape)]

    def solve(self, densities: np.ndarray, q) -> np.ndarray:
        """Potentials of complex pair densities ``(points, nb)`` of Bloch wave vector ``q``."""

        started = perf_counter()
        kernel = self.kernel_values(q)
        box = self._padded(self.box.to_box(np.asarray(densities, dtype=np.complex128)))
        workers = fft_workers()
        transformed = scipy_fft.fftn(box, axes=(1, 2, 3), workers=workers, overwrite_x=True)
        transformed *= kernel[None]
        solved = scipy_fft.ifftn(transformed, axes=(1, 2, 3), workers=workers, overwrite_x=True)
        potentials = self.box.from_box(self._cropped(solved))
        self.solves += densities.shape[1]
        self.seconds += perf_counter() - started
        return potentials

    def solve_real(self, densities: np.ndarray) -> np.ndarray:
        """Potentials of real pair densities ``(points, nb)`` at ``q = 0`` (real: ``K(G) = K(-G)``)."""

        started = perf_counter()
        kernel = self.kernel_values(np.zeros(3))
        half = kernel[..., : self.fft_shape[2] // 2 + 1]
        box = self._padded(self.box.to_box(np.asarray(densities, dtype=np.float64)))
        workers = fft_workers()
        transformed = scipy_fft.rfftn(box, axes=(1, 2, 3), workers=workers)
        transformed *= half[None]
        solved = scipy_fft.irfftn(transformed, s=self.fft_shape, axes=(1, 2, 3), workers=workers, overwrite_x=True)
        potentials = self.box.from_box(self._cropped(solved))
        self.solves += densities.shape[1]
        self.seconds += perf_counter() - started
        return potentials


class PeriodicPairPoisson:
    """The pair solver of a periodic cell at the Gamma point (real orbitals).

    The :class:`parsec_python.V_xc.exchange_operator.PairPoissonSolver` of the
    Fock loop of :mod:`parsec_python.SCF.hybrid`: ``solve_batch(rho)`` returns
    ``ifftn(K(G) fftn(rho))`` of real pair densities ``(points, nb)``, real
    because the kernel is even in ``G``.
    """

    def __init__(self, potentials: PeriodicPairPotentials) -> None:
        self.potentials = potentials
        self.description = potentials.description

    @property
    def solves(self) -> int:
        return self.potentials.solves

    @property
    def seconds(self) -> float:
        return self.potentials.seconds

    def solve_batch(self, densities: np.ndarray) -> np.ndarray:
        densities = np.asarray(densities, dtype=np.float64)
        if densities.ndim != 2 or densities.shape[0] != self.potentials.box.size:
            raise ValueError("pair densities must have shape (grid points, batch)")
        return self.potentials.solve_real(densities)


def periodic_pair_solver(
    grid,
    functional,
    fraction: float,
    *,
    k_mesh=(1, 1, 1),
    divergence=None,
    auxiliary_exponent=None,
    slab_coulomb: str = "padded",
) -> PeriodicPairPotentials:
    """:class:`PeriodicPairPotentials` of a hybrid's kernel on ``grid`` (:func:`kernel_coefficients`).

    ``divergence``, ``auxiliary_exponent`` and ``slab_coulomb``: :func:`periodic_exchange_kernel`.
    """

    box = GridBox(grid)
    alpha, beta, omega = kernel_coefficients(functional, fraction)
    kernel = periodic_exchange_kernel(
        box,
        _mesh_argument(k_mesh),
        alpha=alpha,
        beta=beta,
        omega=omega,
        divergence=divergence,
        auxiliary_exponent=auxiliary_exponent,
        slab_coulomb=slab_coulomb,
    )
    return PeriodicPairPotentials(box, kernel)


# ---------------------------------------------------------------------------
# Bloch orbitals and their exchange.
# ---------------------------------------------------------------------------


def time_reversal_partners(k_points, box_reciprocal) -> np.ndarray:
    """Whether ``-k`` is a point of the mesh other than ``k`` (``2k`` not a reciprocal lattice vector)."""

    k_points = np.atleast_2d(np.asarray(k_points, dtype=np.float64))
    fractions = 2.0 * k_points @ np.linalg.inv(np.asarray(box_reciprocal, dtype=np.float64))
    return ~np.all(np.abs(fractions - np.round(fractions)) < 1.0e-8, axis=1)


@dataclass(frozen=True)
class MeshStars:
    """The points of a uniform mesh as images of the k-points solved (an irreducible wedge) under operations of the
    grid and time reversal (``PARSEC_HYBRID_KPOINT_WEDGE``, :func:`mesh_stars`).

    An operation ``g: f -> M (f - t)`` of the space group (fractional coordinates) that maps the grid onto itself
    commutes with the Hamiltonian, so ``P_g psi_k`` (``(P_g psi)(r) = psi(g^-1 r)``) is an orbital at
    ``k' = M^-T k`` (reciprocal coordinates), and its Bloch factor is ``e^{2 pi i k.t} P_g u_k``: the factor at
    ``k'`` is ``u_k`` with its grid points permuted, up to one constant phase, which drops out of the exchange
    (the source enters as ``u conj(u)``).  ``-k'`` takes the complex conjugate (time reversal).  Each point of the
    mesh is used with the label ``k'`` of its image (never moved by a reciprocal lattice vector, as the partner
    ``-k`` of the time-reversal sets).

    ``sources`` holds ``(rep, operation, conjugate, k')`` (Cartesian ``k'``) for every point of the mesh, each
    once, the identity (``operation`` -1) first: the representative itself, then its partner ``-k`` where that is
    another point of the mesh (``partners``), then the images by the operations.  ``gathers[operation]`` are the
    rows ``P_g u = u[gathers[operation]]`` (int32 below 2^31 grid points, int64 before 2026-11-22: the same
    integers in half the bytes); ``point_counts[rep]`` the points of the mesh the representative stands for (its
    weight times ``mesh_size``).

    ``mirrors[(t, i)] = j``: the image source ``i = (r, g, c, k')`` and the target ``t`` have the mirror source
    ``j = (t, g^-1, c, k'')`` of the target ``r``, a source of the list (``PARSEC_HYBRID_IMAGE_PAIRS``).  The pair
    of the target ``(t, n)`` with ``(i, m)`` and the pair of ``(r, m)`` with ``(j, n)`` have the densities
    ``rho`` and ``P_(g^-1) conj(rho)`` (``P_(g^-1) rho`` where ``c`` conjugates), at ``q`` and ``-R^-1 q``
    (``R^-1 q``): where the pair potentials keep the operation (:func:`image_pair_relation_holds`), the second
    potential is ``P_(g^-1) conj(w)`` (``P_(g^-1) w``) and one transform serves both.  ``mirrors[(r, j)] = i``.

    ``needed[rep]`` are the operations ``(operation, conjugate, steps)`` other than the identity under which the
    density matrix of the representative ``rep`` must be invariant for the images to be the exchange of one density
    matrix of the mesh (:func:`_needed_groups`; a subgroup of its little group): the Bloch factor ``e^{i G.r} P_g u``
    (``conj`` of ``P_g u`` where ``conjugate``) is a factor of the same k-point, ``G`` the reciprocal lattice vector
    ``(R k - k)`` of the box with the integer coordinates ``steps``.  The rows of those that ``gathers`` does not hold
    are ``needed_gathers[operation]`` (``PARSEC_HYBRID_WEDGE_LEVELS``, :mod:`parsec_python.SCF.wedge_levels`).

    ``little_groups`` (``PARSEC_HYBRID_LITTLE_GROUPS``) is the
    :class:`parsec_python.V_xc.bloch_little_groups.LittleGroupPlan` of the targets, ``None`` where it is off or no
    target has a group (:func:`with_little_groups`).
    """

    mesh_size: int
    sources: tuple
    gathers: dict
    point_counts: np.ndarray
    partners: np.ndarray
    mirrors: dict = field(default_factory=dict)
    needed: dict = field(default_factory=dict)
    needed_gathers: dict = field(default_factory=dict)
    # the little groups of the targets (PARSEC_HYBRID_LITTLE_GROUPS, V_xc.bloch_little_groups.LittleGroupPlan), or None
    little_groups: object = None

    def rotated(self, block, operation: int, conjugate: bool):
        """The source columns of ``block`` (rows of the grid, an ``xp`` array) under ``operation``, conjugated."""

        if operation >= 0:
            block = block[self.gathers[operation]]
        return block.conj() if conjugate else block


def _gather_type(points: int):
    """The integer type of the gathers of :class:`MeshStars` on a grid of ``points`` points: int32 below 2^31."""

    return np.int32 if int(points) < 2**31 - 1 else np.int64


def _image_row(symmetry, images, index: int) -> np.ndarray:
    """``images[index]`` of ``symmetry`` as an integer array: through
    :meth:`parsec_python.Grid.space_group.PeriodicGridSymmetry.image_row` where the group has it (a group without its
    table forms the row where it is read), else the row of ``images``."""

    reader = getattr(symmetry, "image_row", None)
    row = reader(int(index)) if reader is not None else images[index]
    return np.asarray(row)


def _generalized_mesh(superlattice, shift):
    """``(size, mesh_index, keeps_mesh)`` of the generalized regular grid ``H^-T (m + t/2)`` (``superlattice`` ``H``,
    columns in lattice coordinates; ``shift`` the bits ``t``): the index of a point among the grid's points (or
    ``None`` off the grid), and whether ``f -> +-R f`` maps every point of the grid onto one (tested on all of them,
    exact integers ``2 n f``)."""

    from ..Grid.generalized_kgrid import grid_labels

    hermite = np.asarray(superlattice, dtype=np.int64)
    bits = tuple(int(round(float(value))) % 2 for value in shift)
    labels = grid_labels(hermite, bits)
    size = int(labels.shape[0])
    modulus = 2 * size
    index = {tuple(int(v) for v in row): position for position, row in enumerate(labels)}
    keys = set(index)

    def mesh_index(fraction):
        scaled = np.asarray(fraction, dtype=np.float64) * modulus
        rounded = np.rint(scaled)
        if np.max(np.abs(scaled - rounded)) > 1.0e-6:
            return None
        return index.get(tuple(int(value) % modulus for value in rounded))

    def keeps_mesh(rotation, conjugate):
        mapped = np.rint(labels.astype(np.float64) @ np.asarray(rotation, dtype=np.float64).T).astype(np.int64)
        if conjugate:
            mapped = -mapped
        return all(tuple(int(v) for v in row) in keys for row in np.mod(mapped, modulus))

    return size, mesh_index, keeps_mesh


def mesh_stars(k_points, weights, counts, shift, reciprocal, symmetry, *, usable=None,
               superlattice=None) -> MeshStars:
    """:class:`MeshStars` of the k-points ``k_points`` (Cartesian, rows) of weights ``weights`` in the mesh
    ``(i + shift)/counts`` (reciprocal coordinates along the rows of ``reciprocal``), or in the generalized regular
    grid of ``superlattice`` ``H`` (``shift`` its bits ``t``: the points ``H^-T (m + t/2)``, ``Kpoint_Method:
    generalized``; ``counts`` unused), under the operations of
    ``symmetry`` (a :class:`parsec_python.Grid.space_group.PeriodicGridSymmetry`: the fractional matrices ``M`` and
    the grid points each operation maps a point to) and time reversal.

    Only operations whose reciprocal rotation, with time reversal where the image is conjugated, maps the whole mesh
    onto itself are used (those of :func:`parsec_python.Grid.kpoints.hybrid_wedge_group`): the exchange operator of
    the mesh commutes with these alone, so only they carry an orbital of the Hamiltonian onto one.  ``symmetry`` may
    hold more (the density average of the Fortran-derived routines takes the whole space group for any mesh).
    ``usable`` (one flag per operation of ``symmetry``, or ``None`` for all): the operations the wedge was reduced
    by beyond the mesh test (those that keep the finite-difference operators of the grid,
    ``PARSEC_HYBRID_KPOINT_WEDGE``); the others are not used for images.
    Raises ``NotImplementedError`` where the images do not make up the mesh, each point once, with the weights given
    (``w = count / N``).
    """

    k_points = np.atleast_2d(np.asarray(k_points, dtype=np.float64))
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    reciprocal = np.asarray(reciprocal, dtype=np.float64)
    if superlattice is not None:
        size, generalized_index, generalized_keeps = _generalized_mesh(superlattice, shift)
        counts = np.asarray([size, 1, 1], dtype=np.int64)
        mesh_name = f"generalized grid of {size} points"
    else:
        counts = np.asarray([int(value) for value in counts], dtype=np.int64)
        shift = np.asarray([float(value) for value in shift], dtype=np.float64)
        size = int(np.prod(counts))
        mesh_name = f"{'x'.join(str(n) for n in counts)} mesh"
    fractions = k_points @ np.linalg.inv(reciprocal)
    matrices = np.asarray(getattr(symmetry, "matrices", np.zeros((0, 3, 3))), dtype=np.float64)
    images = getattr(symmetry, "images", None)
    # the reciprocal rotations M^-T of the operations, with the identity (-1) first
    operations = [(-1, np.eye(3))] + [
        (index, np.linalg.inv(matrix).T)
        for index, matrix in enumerate(matrices)
        if usable is None or bool(usable[index])
    ]

    def mesh_index(fraction):
        steps = fraction * counts - shift
        rounded = np.round(steps)
        if np.max(np.abs(steps - rounded)) > 1.0e-6:
            return None
        return int(np.ravel_multi_index(tuple(int(value) % int(n) for value, n in zip(rounded, counts)), tuple(counts)))

    # f -> +-R f maps the mesh f = (i + s)/n onto itself when n (+-R f) - s is whole for every i: an affine function
    # of i, tested on the corners of one cell of the mesh (Grid.kpoints.mesh_preserving_operations)
    corners = (np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.float64) + shift) / counts

    def keeps_mesh(rotation, conjugate):
        target = (-1.0 if conjugate else 1.0) * (corners @ rotation.T) * counts - shift
        return bool(np.max(np.abs(target - np.round(target))) <= 1.0e-6)

    if superlattice is not None:
        mesh_index, keeps_mesh = generalized_index, generalized_keeps

    admissible = [
        (index, rotation, conjugate)
        for index, rotation in operations
        for conjugate in (False, True)
        if keeps_mesh(rotation, conjugate)
    ]
    covered: dict[int, tuple] = {}
    used: set[int] = set()
    for rep, fraction in enumerate(fractions):
        for index, rotation, conjugate in admissible:
            image = rotation @ fraction
            point = -image if conjugate else image
            found = mesh_index(point)
            if found is None or found in covered:
                continue
            covered[found] = (rep, int(index), bool(conjugate), point @ reciprocal)
            if index >= 0:
                used.add(int(index))
    point_counts = np.bincount([value[0] for value in covered.values()], minlength=k_points.shape[0])
    expected = weights * float(size)
    if len(covered) != size or not np.allclose(point_counts, expected, rtol=0.0, atol=1.0e-8):
        kept = len({index for index, _rotation, _conjugate in admissible if index >= 0})
        raise NotImplementedError(
            "the exchange of a periodic cell on an irreducible wedge needs the images of its k-points under the "
            f"operations of the grid that keep the {mesh_name} ({kept} of "
            f"{len(matrices)}) and time reversal to make up the mesh with the weights of the wedge: {len(covered)} of "
            f"{size} points reached, points per k-point {point_counts.tolist()} against "
            f"{[round(float(value), 6) for value in expected]} from the weights; PARSEC_HYBRID_KPOINT_WEDGE=off keeps "
            "the time-reversal pairs"
        )
    sources = tuple(sorted(covered.values(), key=lambda item: (item[0], item[1] >= 0, item[1], item[2])))
    gathers = {}
    for index in sorted(used):
        mapped = _image_row(symmetry, images, index)
        # (P_g u)[images[i]] = u[i]: the rows of P_g u are those of u at the inverse permutation; int32 below 2^31
        # points (half the bytes of int64, the same integers)
        gather = np.empty(mapped.size, dtype=_gather_type(mapped.size))
        gather[mapped] = np.arange(mapped.size, dtype=gather.dtype)
        gathers[index] = gather
    partners = np.array(
        [any(source[0] == rep and source[1] < 0 and source[2] for source in sources) for rep in range(k_points.shape[0])],
        dtype=bool,
    )
    # the inverse of each operation of the images among them (the same rotation inverted, the inverse permutation of
    # the grid points: (P_b P_a u) = u), then the mirror of every (target, image source) whose (target, a^-1, conj)
    # is a source of the list (its label is then +-R_a^-1 k_t, as the mirror's pair needs)
    rotation_of = {index: rotation for index, rotation in operations}
    inverse: dict[int, int] = {}
    for a in sorted(used):
        row = None  # (the image row of a, formed once: a group without its table computes it where it is read)
        for b in sorted(used):
            if not np.allclose(rotation_of[b] @ rotation_of[a], np.eye(3), rtol=0.0, atol=1.0e-9):
                continue
            if row is None:
                row = _image_row(symmetry, images, a)
            if np.array_equal(gathers[b], row):
                inverse[a] = b
                break
    position = {(item[0], item[1], item[2]): index for index, item in enumerate(sources) if item[1] >= 0}
    mirrors: dict = {}
    for index, (rep, operation, conjugate, _label) in enumerate(sources):
        if operation < 0 or operation not in inverse:
            continue
        for target in range(k_points.shape[0]):
            found = position.get((target, inverse[operation], conjugate))
            if found is not None:
                mirrors[(target, index)] = found
    needed, needed_gathers = _needed_groups(
        fractions, covered, operations, reciprocal, mesh_index, symmetry, images, gathers
    )
    return MeshStars(
        size, sources, gathers, point_counts.astype(np.int64), partners, mirrors, needed, needed_gathers
    )


def _needed_groups(fractions, covered, operations, reciprocal, mesh_index, symmetry, images, gathers) -> tuple[dict, dict]:
    """``(needed, needed_gathers)`` of :class:`MeshStars`: for every representative ``r`` the operations ``h`` under
    which its density matrix must be invariant for the images to be the exchange of one density matrix of the mesh,
    and the rows of those that ``gathers`` does not hold.

    The factor at a point ``k`` of the star of ``r`` is ``P_(g_k) u_r`` for the one operation ``g_k`` of ``covered``.
    The mesh density matrix of these images is invariant under an operation ``g`` (and the wedge's sum of the exchange
    is then the mesh's) where every ``P_r`` is invariant under ``h = g_(g k)^-1 g g_k`` for each ``k`` of its star; it
    must be for every ``g`` of the group generated by the operations ``g_k`` used, whose covariance the wedge's sum
    assumes.  ``needed[r]`` lists those ``h`` other than the identity as ``(operation, conjugate, steps)``
    (``operation`` -1: the identity of the grid, with time reversal where ``conjugate``; ``steps`` the reciprocal
    lattice vector ``h r - r`` of the box).  Often a subgroup of the little group of ``r``: an fcc Mg4 cube on 2x2x2
    needs ``{E, C3, C3^2}`` at Gamma and R and nothing at X and M (little groups of 96 and 32 with time reversal)."""

    def key(rotation, conjugate):
        return tuple(int(value) for value in np.round(rotation).astype(np.int64).ravel()), bool(conjugate)

    def closure(members):
        found = {key(np.eye(3), False): (np.eye(3), False)}
        frontier = list(found.values())
        while frontier:
            fresh = []
            for rotation, conjugate in frontier:
                for other, flip in members:
                    product = (np.round(rotation @ other), conjugate != flip)
                    name = key(*product)
                    if name not in found:
                        found[name] = product
                        fresh.append(product)
            frontier = fresh
        return found

    rotation_of = {int(index): np.round(np.asarray(rotation, dtype=np.float64)) for index, rotation in operations}
    by_rotation = {key(rotation, False)[0]: index for index, rotation in rotation_of.items()}
    inverse_reciprocal = np.linalg.inv(np.asarray(reciprocal, dtype=np.float64))
    # every mesh point: its representative, the operation of its image and its label (reciprocal coordinates)
    points = {
        found: (int(rep), int(index), bool(conjugate), np.asarray(label, dtype=np.float64) @ inverse_reciprocal)
        for found, (rep, index, conjugate, label) in covered.items()
    }
    group = closure([(rotation_of[index], conjugate) for _rep, index, conjugate, _label in points.values()])
    needed: dict = {}
    extra: dict = {}
    for rep, fraction in enumerate(fractions):
        star = [value for value in points.values() if value[0] == rep]
        members = []
        for rotation, conjugate in group.values():
            for _rep, index, flipped, label in star:
                image = (-1.0 if conjugate else 1.0) * (rotation @ label)
                target = mesh_index(image)
                if target is None or target not in points:
                    continue
                _r, index_to, flipped_to, _label = points[target]
                h = np.round(np.linalg.inv(rotation_of[index_to]) @ rotation @ rotation_of[index])
                members.append((h, (flipped_to != conjugate) != flipped))
        # (the group the h generate: the average runs over a whole group)
        found: dict = {}
        for name, (h, h_conjugate) in closure(members).items():
            if name == key(np.eye(3), False):
                continue
            operation = by_rotation.get(key(h, False)[0])
            moved = (-1.0 if h_conjugate else 1.0) * (h @ fraction)
            steps = np.round(moved - fraction)
            if operation is None or np.max(np.abs(moved - fraction - steps)) > 1.0e-6:
                continue
            found[name] = (int(operation), bool(h_conjugate), tuple(int(v) for v in steps))
        needed[rep] = tuple(found[name] for name in sorted(found))
        for operation, _conjugate, _steps in needed[rep]:
            if operation >= 0 and operation not in gathers and operation not in extra:
                mapped = _image_row(symmetry, images, operation)
                gather = np.empty(mapped.size, dtype=_gather_type(mapped.size))
                gather[mapped] = np.arange(mapped.size, dtype=gather.dtype)
                extra[operation] = gather
    return needed, extra


#: ``PARSEC_HYBRID_IMAGE_PAIRS``: ``on`` (default, since 2026-11-21) solves a pair of an image source of a wedge and
#: its mirror pair (:class:`MeshStars`) by one transform where the pair potentials keep the operation; ``off`` solves
#: both, as before, bit for bit.
IMAGE_PAIRS_ENV = "PARSEC_HYBRID_IMAGE_PAIRS"


def image_pairs_setting() -> bool:
    """Whether the mirror pairs of the image sources of a wedge are solved once (``PARSEC_HYBRID_IMAGE_PAIRS``).

    ``on`` (default): the pair ``(t, n | i, m)`` of an image source ``i`` (``P_g u_r``) and the pair
    ``(r, m | j, n)`` of its mirror source ``j`` (``P_(g^-1) u_t``, :attr:`MeshStars.mirrors`) come from one
    transform (the second potential is the first turned by ``g^-1`` and conjugated), where a test of the pair
    potentials shows that they keep the operation to round-off (:func:`image_pair_relation_holds`); the energies are
    those of ``off`` to round-off.  Only pairs of two occupied states have mirrors (the target of the mirror is the
    source column).  ``off``: every pair of an image source is solved, as before."""

    value = os.environ.get(IMAGE_PAIRS_ENV, "on").strip().lower() or "on"
    if value not in ("on", "off"):
        raise ValueError(f"{IMAGE_PAIRS_ENV} must be on or off, got {value!r}")
    return value == "on"


def _wave_vector_key(q) -> tuple:
    """A cache key of a wave vector (Cartesian bohr^-1), far below any mesh spacing."""

    return tuple(np.round(np.asarray(q, dtype=np.float64).reshape(3) / K_TOLERANCE).astype(np.int64).tolist())


def _relation_cache(potentials) -> dict:
    """The tested relations of the mirror pairs of ``potentials`` (kept with them for the run: the kernel is fixed)."""

    found = getattr(potentials, "_image_pair_relations", None)
    if found is None:
        found = {}
        try:
            potentials._image_pair_relations = found
        except AttributeError:  # a stand-in without attributes of its own tests again at every application
            pass
    return found


#: The largest relative deviation of the test of :func:`image_pair_relation_holds` that counts as round-off.
IMAGE_PAIR_RELATION_TOLERANCE = 1.0e-10
#: The seed of its test density (every process and device draws the same one).
IMAGE_PAIR_RELATION_SEED = 20261121


def image_pair_test_density(size: int) -> np.ndarray:
    """The complex test density of :func:`image_pair_relation_holds` (``size`` grid points, a fixed seed)."""

    generator = np.random.default_rng(IMAGE_PAIR_RELATION_SEED)
    return generator.standard_normal(int(size)) + 1j * generator.standard_normal(int(size))


def image_pair_relation_holds(solve, density, q_first, q_mirror, gather, conjugate: bool, xp=np) -> bool:
    """Whether ``solve(P conj(rho), q_mirror) = P conj(solve(rho, q_first))`` (``conjugate``: without the two
    conjugations) holds to round-off for the test density ``density`` (a grid vector, :func:`image_pair_test_density`),
    ``P v = v[gather]`` (the operation ``g^-1`` of a mirror source, :attr:`MeshStars.mirrors`).

    ``solve(rows, q)`` returns the potentials of ``(points, 1)`` densities (the pair solver of the run, on ``xp``).  The
    relation holds where ``K(q_mirror + G)`` is ``K(q_first + G')`` at the turned frequencies, which an isotropic kernel
    with symmetric Nyquist planes gives for operations that permute and flip the axes of the FFT box; a random density
    tests every frequency at once."""

    rho = xp.asarray(density).reshape(-1, 1)
    first = solve(rho.copy(), q_first)
    if conjugate:
        turned = xp.ascontiguousarray(rho[gather])
        expected = first[gather]
    else:
        turned = xp.ascontiguousarray(xp.conj(rho)[gather])
        expected = xp.conj(first)[gather]
    direct = solve(turned, q_mirror)
    scale = float(xp.max(xp.abs(direct)))
    deviation = float(xp.max(xp.abs(direct - expected)))
    return bool(scale > 0.0 and deviation <= IMAGE_PAIR_RELATION_TOLERANCE * scale)


@dataclass(frozen=True)
class BlochOrbitalSet:
    """The Bloch factors of one spin channel (or of both, ``spin_weight`` 2) at the k-points solved.

    ``k_points`` (Cartesian bohr^-1) are the representatives of a uniform
    mesh of ``mesh_size`` points under time reversal, ``weights`` their
    weights (``2/N``, or ``1/N`` where ``partners`` is false: ``-k = k``
    modulo a reciprocal lattice vector).  ``orbitals[t]`` is the ``(points,
    states)`` complex block of k-point ``t`` and ``occupations[t]`` its
    occupations (``[0, 1]`` per spin).  ``stars`` (:class:`MeshStars`) makes
    the k-points an irreducible wedge of the mesh under operations of the grid
    as well (``PARSEC_HYBRID_KPOINT_WEDGE``): the weights are those of the
    stars, and the points of the mesh are the images of the representatives.
    """

    k_points: np.ndarray
    weights: np.ndarray
    orbitals: tuple
    occupations: tuple
    spin_weight: float
    partners: np.ndarray
    mesh_size: int
    stars: MeshStars | None = None

    @property
    def point_counts(self) -> np.ndarray:
        """The points of the mesh each k-point stands for (its share of the norm of the outer DIIS)."""

        if self.stars is not None:
            return np.asarray(self.stars.point_counts, dtype=np.float64)
        return np.where(np.asarray(self.partners, dtype=bool), 2.0, 1.0)

    def mesh_sources(self) -> tuple:
        """``(rep, operation, conjugate, k')`` of every point of the mesh (operation -1: the representative or its
        partner ``-k``; see :class:`MeshStars`)."""

        if self.stars is not None:
            return tuple(self.stars.sources)
        found = []
        for rep, k_point in enumerate(self.k_points):
            found.append((rep, -1, False, np.asarray(k_point, dtype=np.float64)))
            if self.partners[rep]:
                found.append((rep, -1, True, -np.asarray(k_point, dtype=np.float64)))
        return tuple(found)

    def sources(self, occupation_threshold: float | None = None):
        """``(k', occupied columns of u_k', their occupations)`` of every point of the full mesh.

        ``occupation_threshold`` ``None``: :func:`~parsec_python.V_xc.exact_exchange.exchange_occupation_threshold`."""

        if occupation_threshold is None:
            occupation_threshold = exchange_occupation_threshold()
        sources = []
        for rep, operation, conjugate, k_source in self.mesh_sources():
            values = self.occupations[rep]
            occupied = np.flatnonzero(np.asarray(values) > occupation_threshold)
            if not occupied.size:
                continue
            columns = np.ascontiguousarray(self.orbitals[rep][:, occupied])
            if self.stars is not None:
                columns = np.ascontiguousarray(self.stars.rotated(columns, operation, conjugate))
            elif conjugate:
                columns = np.conj(columns)
            weights = np.asarray(values, dtype=np.float64)[occupied]
            sources.append((np.asarray(k_source, dtype=np.float64), columns, weights))
        return sources


def bloch_orbital_set(
    k_points, weights, orbitals, occupations, spin_weight: float, box: GridBox, stars: MeshStars | None = None
) -> BlochOrbitalSet:
    """A :class:`BlochOrbitalSet`, checked to be a time-reversal-reduced uniform mesh, or with ``stars`` the
    irreducible wedge those describe (checked by :func:`mesh_stars`)."""

    k_points = np.atleast_2d(np.asarray(k_points, dtype=np.float64))
    weights = np.asarray(weights, dtype=np.float64)
    if stars is not None:
        expected = np.asarray(stars.point_counts, dtype=np.float64) / float(stars.mesh_size)
        if weights.shape != (k_points.shape[0],) or not np.allclose(weights, expected, rtol=0.0, atol=1.0e-10):
            raise NotImplementedError("the weights of the k-points are not those of the stars of the wedge")
        blocks = tuple(np.asarray(block, dtype=np.complex128) for block in orbitals)
        values = tuple(np.asarray(item, dtype=np.float64) for item in occupations)
        if len(blocks) != k_points.shape[0] or len(values) != k_points.shape[0]:
            raise ValueError("one orbital block and one set of occupations per k-point are needed")
        for block, item in zip(blocks, values):
            if block.ndim != 2 or block.shape[0] != box.size or item.shape != (block.shape[1],):
                raise ValueError("the orbital blocks must have shape (grid points, states) with one occupation per state")
        return BlochOrbitalSet(
            k_points, weights, blocks, values, float(spin_weight), np.asarray(stars.partners, dtype=bool),
            int(stars.mesh_size), stars,
        )
    partners = time_reversal_partners(k_points, box.reciprocal)
    mesh_size = int(np.sum(np.where(partners, 2, 1)))
    expected = np.where(partners, 2.0, 1.0) / float(mesh_size)
    # No two k-points solved may be one point or each other's partner (k_i = +-k_j modulo G).
    fractions = k_points @ np.linalg.inv(np.asarray(box.reciprocal, dtype=np.float64))
    upper = np.triu(np.ones((k_points.shape[0], k_points.shape[0]), dtype=bool), 1)
    doubled = False
    for sign in (1.0, -1.0):
        offsets = fractions[:, None, :] + sign * fractions[None, :, :]
        same = np.all(np.abs(offsets - np.round(offsets)) < 1.0e-8, axis=2)
        doubled = doubled or bool(np.any(same & upper))
    if doubled or weights.shape != (k_points.shape[0],) or not np.allclose(weights, expected, rtol=0.0, atol=1.0e-10):
        raise NotImplementedError(
            "the exchange of a periodic cell needs a uniform Monkhorst-Pack mesh reduced by time reversal only "
            "(weights 2/N, or 1/N for k = -k)"
        )
    blocks = tuple(np.asarray(block, dtype=np.complex128) for block in orbitals)
    values = tuple(np.asarray(item, dtype=np.float64) for item in occupations)
    if len(blocks) != k_points.shape[0] or len(values) != k_points.shape[0]:
        raise ValueError("one orbital block and one set of occupations per k-point are needed")
    for block, item in zip(blocks, values):
        if block.ndim != 2 or block.shape[0] != box.size or item.shape != (block.shape[1],):
            raise ValueError("the orbital blocks must have shape (grid points, states) with one occupation per state")
    return BlochOrbitalSet(k_points, weights, blocks, values, float(spin_weight), partners, mesh_size)


@dataclass(frozen=True)
class BlochExchangeApplication:
    """``W_t = V_x U_t`` of every k-point of an orbital set and what it took.

    ``applied[t]`` has the shape of ``orbitals[t]``; its columns not in
    ``columns[t]`` are zero.  ``energy`` is ``E_x`` (Ry, unscaled, spin
    weight included) of the occupied orbitals,
    ``nan`` where not every occupied column was applied.  ``occupied`` holds
    the occupied columns of every k-point (empty for a set without
    electrons).
    """

    applied: tuple
    columns: tuple
    occupied: tuple
    energy: float
    pair_solves: int
    poisson_seconds: float
    seconds: float
    #: ``(targets with a group, targets, largest leakage, largest change of a density matrix)`` of the little groups
    #: of this application (``PARSEC_HYBRID_LITTLE_GROUPS``), ``None`` without a plan.
    little_groups: tuple | None = None

    @property
    def has_electrons(self) -> bool:
        return any(len(columns) for columns in self.occupied)


def _partial(partial: list, target: int, results: list) -> np.ndarray:
    """The part ``Y = Vt U`` of ``target`` that its little group averages (made on first use, the shape of ``W``)."""

    if partial[target] is None:
        partial[target] = np.zeros_like(results[target])
    return partial[target]


def _little_group_application(orbital_set, potentials, wanted, occupied, relations, budget=None):
    """The :class:`parsec_python.V_xc.bloch_little_groups.LittleGroupApplication` of one host application, or
    ``None`` (no plan or ``PARSEC_HYBRID_LITTLE_GROUPS=off``)."""

    stars = orbital_set.stars
    lazy = None if stars is None else getattr(stars, "little_groups", None)
    if lazy is None:
        return None
    from .bloch_little_groups import (
        LittleGroupApplication,
        little_group_gate,
        little_groups_setting,
        prepare_application,
        resolved_plan,
    )

    if little_groups_setting() == "off":
        return None
    box = potentials.box
    points = None if budget is None else int(np.prod(potentials.fft_shape))
    # (decided before the plan is made: a build that cannot take the groups never makes it)
    may, note = little_group_gate(budget, points, wanted, occupied, orbital_set.mesh_sources())
    if not may:
        return LittleGroupApplication([None] * len(orbital_set.orbitals), None, note=note)
    plan = resolved_plan(lazy)
    if plan is None:
        return None

    def relation(first, second, element) -> bool:
        rotation = tuple(int(value) for value in np.rint(plan.rotations[element]).astype(np.int64).ravel())
        key = ("little group", _wave_vector_key(first), _wave_vector_key(second), rotation)
        if key not in relations:
            relations[key] = image_pair_relation_holds(
                potentials.solve, image_pair_test_density(box.size), first, second, plan.gathers[element], True
            )
        return relations[key]

    return prepare_application(
        lambda block: np,
        plan,
        orbital_set.orbitals,
        orbital_set.occupations,
        wanted,
        occupied,
        orbital_set.mesh_sources(),
        orbital_set.k_points,
        relation,
        lambda block: plan.gathers,
        budget=budget,
        points=points,
    )


def apply_bloch_exchange(
    orbital_set: BlochOrbitalSet,
    potentials: PeriodicPairPotentials,
    *,
    columns: str = "all",
    known: BlochExchangeApplication | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    occupation_threshold: float | None = None,
    pair_symmetry: bool = True,
    image_pairs: bool | None = None,
    little_group_budget=None,
) -> BlochExchangeApplication:
    """``W_t = V_x U_t`` for every k-point ``t`` of ``orbital_set`` (see the module).

    ``columns``: ``"all"`` or ``"occupied"`` (enough for ``E_x``).  ``known``
    is an earlier application to the same orbitals (of the occupied columns):
    its columns are kept and only the others are solved.  Loop order: k-point
    ``t`` of the targets, k-point ``k'`` of the full mesh, batches of
    ``batch_size`` pairs (target column, occupied column of ``k'``).

    ``pair_symmetry``: a pair of two occupied states that are both targets is
    solved once for both.  Target ``(t, n)`` with the source ``(r, m)`` at
    ``+k_r`` and target ``(r, m)`` with the source ``(t, n)`` at ``+k_t`` have
    conjugate densities and opposite ``q``: the second potential is
    ``conj(w)`` (exact: ``K(-q - G) = K(q + G)`` element by element, the
    Nyquist planes of the kernel averaged).  With the source ``(r, m)`` at
    ``-k_r`` (``conj(u)``) and the source ``(t, n)`` at ``-k_t`` the density
    ``u_rm u_tn`` and ``q = k_t + k_r`` are the same: the potential is ``w``.
    ``False`` solves every pair (the reference of the check).  ``image_pairs``
    (``None``: :func:`image_pairs_setting`) extends this to the image sources
    of a wedge whose mirror source is in the list (:attr:`MeshStars.mirrors`):
    the mirror pair gets ``P_(g^-1)`` of the term the identity's partner would
    get, where :func:`image_pair_relation_holds`.  A wedge with the little groups of its targets
    (``MeshStars.little_groups``, ``PARSEC_HYBRID_LITTLE_GROUPS=auto``) solves the pairs of each target with one
    source of every orbit of its group, weighted by the orbit's points, and averages them over the group
    (:mod:`parsec_python.V_xc.bloch_little_groups`); a mirror is solved once only where both of its blocks are kept.
    ``occupation_threshold``
    (``None``: :func:`~parsec_python.V_xc.exact_exchange.exchange_occupation_threshold`)
    is the occupation a source must exceed.  ``little_group_budget`` ``(tolerance, |E_x|)`` (the engine's: the Fock
    loop's tolerance of the unscaled exchange energy and the last build's ``|E_x|``) sets how closed the orbitals must
    be (:func:`parsec_python.V_xc.bloch_little_groups.prepare_application`).
    """

    started = perf_counter()
    if occupation_threshold is None:
        occupation_threshold = exchange_occupation_threshold()
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if columns not in ("all", "occupied"):
        raise ValueError("columns must be 'all' or 'occupied'")
    box = potentials.box
    inverse_volume = 1.0 / box.volume_element
    scale = 1.0 / float(orbital_set.mesh_size)
    count = len(orbital_set.orbitals)
    occupied_columns = []
    results, done_sets, target_lists = [], [], []
    for t, (block, values) in enumerate(zip(orbital_set.orbitals, orbital_set.occupations)):
        occupied = [int(index) for index in np.flatnonzero(values > occupation_threshold)]
        occupied_columns.append(tuple(occupied))
        wanted = list(range(block.shape[1])) if columns == "all" else list(occupied)
        if known is not None:
            if known.applied[t].shape != block.shape or tuple(known.occupied[t]) != tuple(occupied):
                raise ValueError("the known application belongs to another orbital set")
            results.append(known.applied[t].copy())
            done = set(known.columns[t])
        else:
            results.append(np.zeros(block.shape, dtype=np.complex128))
            done = set()
        done_sets.append(done)
        target_lists.append([column for column in wanted if column not in done])
    target_sets = [set(items) for items in target_lists]
    occupied_sets = [set(items) for items in occupied_columns]
    # The points of the full mesh with occupied states: (rep, sign, operation, k'), +k_r with u, -k_r (a partner)
    # with conj(u); on a wedge (orbital_set.stars) also the images of the representatives under the operations of
    # the grid (their rows permuted, conjugated where the sign is negative).
    sources = []
    for source_index, (r, operation, conjugate, k_source) in enumerate(orbital_set.mesh_sources()):
        if occupied_columns[r]:
            sources.append((r, -1 if conjugate else 1, int(operation), np.asarray(k_source, dtype=np.float64), source_index))
    listed = orbital_set.mesh_sources()
    # the mirrors of the image sources (MeshStars.mirrors) whose pair potentials keep the operation
    if image_pairs is None:
        image_pairs = image_pairs_setting()
    mirrors = (
        dict(orbital_set.stars.mirrors) if (pair_symmetry and image_pairs and orbital_set.stars is not None) else {}
    )
    relations = _relation_cache(potentials)
    # the little groups of the targets (PARSEC_HYBRID_LITTLE_GROUPS): the weights of the sources of each column and
    # whether its pairs go to the part the group averages (partial[t]); None: every source, as before
    groups = _little_group_application(
        orbital_set, potentials, target_lists, occupied_columns, relations, little_group_budget
    )
    little_groups = None if groups is None else groups.record
    if groups is not None and not groups.active:
        groups = None
    partial = [None] * count
    identity_sources = {(item[0], bool(item[2])): index for index, item in enumerate(listed) if int(item[1]) < 0}
    covered: set = set()
    pair_solves = 0
    poisson_seconds = 0.0
    potentials.forget()
    for t in range(count):
        targets = target_lists[t]
        if not targets or not sources:
            continue
        block = orbital_set.orbitals[t]
        k_point = np.asarray(orbital_set.k_points[t], dtype=np.float64)
        for r, sign, operation, k_source, source_index in sources:
            columns_r = list(occupied_columns[r])
            source_block = orbital_set.orbitals[r][:, columns_r]
            if orbital_set.stars is not None:
                source_block = orbital_set.stars.rotated(source_block, operation, sign < 0)
            elif sign < 0:
                source_block = np.conj(source_block)
            source_occupations = orbital_set.occupations[r][columns_r]
            q = k_point - k_source
            # the mirror source of an image source (its pairs' partners turned by its operation), or None
            mirror_source = mirrors.get((t, source_index)) if operation >= 0 else None
            if mirror_source is not None:
                _rep, mirror_operation, _conjugate, mirror_label = listed[mirror_source]
                gather = orbital_set.stars.gathers[int(mirror_operation)]
                q_mirror = np.asarray(orbital_set.k_points[r], dtype=np.float64) - np.asarray(mirror_label)
                key = (_wave_vector_key(q), _wave_vector_key(q_mirror), int(mirror_operation), sign < 0)
                if key not in relations:
                    relations[key] = image_pair_relation_holds(
                        potentials.solve, image_pair_test_density(box.size), q, q_mirror, gather, sign < 0
                    )
                if not relations[key]:
                    mirror_source = None
            # (target column n, source position j, mirrored pair or None, weight, averaged)
            pairs = []
            for n in targets:
                weight, averaged = (1.0, False) if groups is None else groups.weight(
                    t, source_index, n, n in occupied_sets[t]
                )
                if weight == 0.0:
                    continue
                for j, m in enumerate(columns_r):
                    if (t, n, r, sign, operation, m) in covered:
                        continue
                    mirror = None
                    if (
                        pair_symmetry
                        and operation < 0
                        and n in occupied_sets[t]
                        and m in target_sets[r]
                        and not (r == t and m == n)
                        and (sign > 0 or orbital_set.partners[t])
                    ):
                        mirror = (r, m, t, sign, -1, n)
                        mirror_index = identity_sources.get((t, sign < 0))
                    elif (
                        mirror_source is not None
                        and n in occupied_sets[t]
                        and m in target_sets[r]
                        and not (r == t and m == n and mirror_source == source_index)
                    ):
                        mirror = (r, m, t, sign, int(listed[mirror_source][1]), n)
                        mirror_index = mirror_source
                    if mirror is not None:
                        # (the mirror's own block: its weight, and none where its source is left out there)
                        mirror_weight = (1.0, False) if groups is None else groups.weight(r, mirror_index, m, True)
                        if mirror_weight[0] == 0.0:
                            mirror = None
                        else:
                            covered.add(mirror)
                            mirror = mirror + mirror_weight
                    pairs.append((n, j, mirror, weight, averaged))
            for begin in range(0, len(pairs), batch_size):
                batch = pairs[begin : begin + batch_size]
                first = np.fromiter((pair[0] for pair in batch), dtype=np.int64, count=len(batch))
                second = np.fromiter((pair[1] for pair in batch), dtype=np.int64, count=len(batch))
                densities = np.conj(source_block[:, second]) * block[:, first]
                densities *= inverse_volume
                solve_started = perf_counter()
                solved = potentials.solve(densities, q)
                poisson_seconds += perf_counter() - solve_started
                contributions = source_block[:, second] * solved
                contributions *= (-scale * source_occupations[second])[None, :]
                for index, (n, _, mirror, weight, averaged) in enumerate(batch):
                    into = results[t] if not averaged else _partial(partial, t, results)
                    if weight == 1.0:
                        into[:, n] += contributions[:, index]
                    else:
                        into[:, n] += weight * contributions[:, index]
                    if mirror is None:
                        continue
                    # W_r[:, m] -= (1/N) f_tn s_tn w', s_tn = u_tn (w' = conj(w)) or conj(u_tn) (w' = w); the mirror
                    # of an image source turns the term by the operation of its mirror source (P_(g^-1))
                    m = mirror[1]
                    if sign > 0:
                        term = block[:, n] * np.conj(solved[:, index])
                    else:
                        term = np.conj(block[:, n]) * solved[:, index]
                    if mirror[4] >= 0:
                        term = term[orbital_set.stars.gathers[mirror[4]]]
                    factor = scale * orbital_set.occupations[t][n]
                    if mirror[6] != 1.0:
                        factor = factor * mirror[6]
                    (results[r] if not mirror[7] else _partial(partial, r, results))[:, m] -= factor * term
                pair_solves += len(batch)
    if groups is not None:
        from .bloch_little_groups import symmetrized

        # W = (1/|H|) sum_h P_h Y D(h)^H of the columns each group averages, added to the sources summed one by one
        for t, item in enumerate(groups.targets):
            if item is None or partial[t] is None:
                continue
            wanted = set(target_lists[t])
            sets = [list(item.closed)]
            if item.occupied_weights is not None:
                sets.append([column for column in occupied_columns[t] if column in wanted])
            for columns_t in sets:
                columns_t = [int(column) for column in columns_t if int(column) in wanted]
                if not columns_t:
                    continue
                results[t][:, columns_t] += symmetrized(
                    np, partial[t][:, columns_t], orbital_set.orbitals[t], columns_t, item.operations,
                    groups.plan.gathers,
                )
    applied = results
    done_columns = [tuple(sorted(done | set(targets))) for done, targets in zip(done_sets, target_lists)]
    complete = all(set(occupied) <= set(done) for occupied, done in zip(occupied_columns, done_columns))
    energy = float("nan")
    if complete:
        energy = 0.0
        for t, (block, values) in enumerate(zip(orbital_set.orbitals, orbital_set.occupations)):
            for column in occupied_columns[t]:
                energy += (
                    orbital_set.weights[t]
                    * values[column]
                    * float(np.vdot(block[:, column], applied[t][:, column]).real)
                )
        energy *= 0.5 * orbital_set.spin_weight
    return BlochExchangeApplication(
        applied=tuple(applied),
        columns=tuple(done_columns),
        occupied=tuple(occupied_columns),
        energy=float(energy),
        pair_solves=pair_solves + (0 if known is None else known.pair_solves),
        poisson_seconds=poisson_seconds + (0.0 if known is None else known.poisson_seconds),
        seconds=perf_counter() - started + (0.0 if known is None else known.seconds),
        little_groups=little_groups,
    )


@dataclass(frozen=True)
class BlochCompressedExchange:
    """``V_ACE = -xi xi^H`` of the orbital block of one k-point (complex ``xi``, ``(points, states)``).

    ``fraction`` scales the operator where it joins a Hamiltonian; the
    methods with ``scaled=False`` give the bare compressed exchange.
    ``asymmetry`` is ``max|M - M^H| / max|M|`` of the block.
    """

    projectors: np.ndarray
    fraction: float = 1.0
    asymmetry: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        size = int(self.projectors.shape[0])
        return (size, size)

    @property
    def rank(self) -> int:
        return int(self.projectors.shape[1])

    def apply(self, vectors: np.ndarray, *, scaled: bool = True) -> np.ndarray:
        """``a_x V_ACE X = -a_x xi (xi^H X)``."""

        xi = self.projectors
        factor = -(self.fraction if scaled else 1.0)
        return factor * (xi @ (xi.conj().T @ vectors))

    def expectation_values(self, vectors: np.ndarray, *, scaled: bool = True) -> np.ndarray:
        """``<x_k|a_x V_ACE|x_k> = -a_x ||xi^H x_k||^2`` for each column (real)."""

        block = vectors[:, None] if np.ndim(vectors) == 1 else vectors
        overlaps = self.projectors.conj().T @ block
        factor = -(self.fraction if scaled else 1.0)
        return factor * np.einsum("ij,ij->j", overlaps.conj(), overlaps).real


#: Where the Cholesky factorization of the exchange matrix ``M = -U^H V_x U`` of a k-point fails, its eigenvalues
#: below this share of the largest are its null space (:func:`ace_range_projectors`), and an eigenvalue below
#: ``-ACE_NEGATIVE_SHARE`` times the largest refuses it (not semidefinite beyond round-off).
ACE_RANGE_CUTOFF = 1.0e-10
ACE_NEGATIVE_SHARE = 1.0e-8


def ace_range_projectors(xp, overlap, applied):
    """``xi = W V_r L_r^-1/2`` of the eigenpairs ``(L_r, V_r)`` of the Hermitian ``overlap`` (``M``) above
    :data:`ACE_RANGE_CUTOFF` of the largest, so that ``xi xi^H = W M^+ W^H``; ``None`` where ``M`` has an eigenvalue
    below ``-ACE_NEGATIVE_SHARE`` of the largest, or none above zero.

    The ACE of a semidefinite ``M`` that is singular (a Cholesky factorization fails): for a pair kernel that is
    positive semidefinite, ``V_x <= 0``, so ``u^H M u = -<U u|V_x|U u> = 0`` gives ``V_x U u = W u = 0``, and
    ``-W M^+ W^H`` is the exchange on the span of ``U`` as ``-W M^-1 W^H`` is where ``M`` is definite.  It happens where
    no occupied state of the mesh has a pair density with a block that the kernel does not take out (an H atom in a
    cell on a 2x2x2 mesh with only its Gamma level filled in one channel: the extrapolated kernel keeps no element at
    ``q = 0`` but the singular one, and ``M`` of the Gamma block has rank one)."""

    values, vectors = xp.linalg.eigh(overlap)
    host = np.asarray(values.get() if hasattr(values, "get") else values, dtype=np.float64)
    top = float(host[-1]) if host.size else 0.0
    if not top > 0.0 or float(host[0]) < -ACE_NEGATIVE_SHARE * top:
        return None
    kept = np.flatnonzero(host > ACE_RANGE_CUTOFF * top)
    index = xp.asarray(kept)
    scaled = vectors[:, index] / xp.sqrt(xp.asarray(host[kept]))[None, :]
    return applied @ scaled


def compress_bloch_exchange(orbitals: np.ndarray, applied: np.ndarray, *, fraction: float = 1.0) -> BlochCompressedExchange:
    """``V_ACE`` of one k-point from ``W = V_x U`` (every column applied); where ``M`` is singular, that of its range
    (:func:`ace_range_projectors`)."""

    orbitals = np.asarray(orbitals, dtype=np.complex128)
    applied = np.asarray(applied, dtype=np.complex128)
    if applied.shape != orbitals.shape:
        raise ValueError("the exchange application does not match the orbitals")
    overlap = -(orbitals.conj().T @ applied)
    scale = float(np.max(np.abs(overlap), initial=0.0))
    asymmetry = float(np.max(np.abs(overlap - overlap.conj().T), initial=0.0)) / scale if scale > 0.0 else 0.0
    overlap = 0.5 * (overlap + overlap.conj().T)
    try:
        lower = np.linalg.cholesky(overlap)
    except np.linalg.LinAlgError as error:
        projectors = ace_range_projectors(np, overlap, applied)
        if projectors is None:
            raise np.linalg.LinAlgError(
                "the exchange matrix M = -U^H V_x U of a k-point is not positive semidefinite; ACE needs orbitals "
                "that overlap the occupied ones"
            ) from error
        return BlochCompressedExchange(np.ascontiguousarray(projectors), float(fraction), asymmetry)
    # xi = W L^-H  <=>  xi^H = L^-1 W^H.
    projectors = solve_triangular(lower, applied.conj().T, lower=True).conj().T
    return BlochCompressedExchange(np.ascontiguousarray(projectors), float(fraction), asymmetry)


def bloch_band_energy(operators: Sequence, orbital_set: BlochOrbitalSet) -> float:
    """``E_x(P, P0) = (s/2) sum_t w_t sum_n f_nt <u_nt|V_ACE_t|u_nt>`` (Ry, unscaled) of ``orbital_set``."""

    total = 0.0
    threshold = exchange_occupation_threshold()
    for t, (operator, block, values) in enumerate(zip(operators, orbital_set.orbitals, orbital_set.occupations)):
        if operator is None:
            continue
        occupied = np.flatnonzero(values > threshold)
        if not occupied.size:
            continue
        expectation = operator.expectation_values(block[:, occupied], scaled=False)
        total += orbital_set.weights[t] * float(np.dot(values[occupied], expectation))
    return 0.5 * orbital_set.spin_weight * total


__all__ = [
    "BlochCompressedExchange",
    "BlochExchangeApplication",
    "BlochOrbitalSet",
    "DEFAULT_BATCH_SIZE",
    "GridBox",
    "IMAGE_PAIRS_ENV",
    "MeshStars",
    "PeriodicPairPoisson",
    "PeriodicPairPotentials",
    "apply_bloch_exchange",
    "bloch_band_energy",
    "bloch_orbital_set",
    "compress_bloch_exchange",
    "fft_workers",
    "image_pair_relation_holds",
    "image_pair_test_density",
    "image_pairs_setting",
    "kernel_coefficients",
    "mesh_stars",
    "periodic_exchange_kernel",
    "periodic_pair_solver",
    "time_reversal_partners",
]
