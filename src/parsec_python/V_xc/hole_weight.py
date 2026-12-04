"""The gradient term of a GGA at unresolved density holes (``PARSEC_GGA_HOLE_WEIGHT``).

The pseudo-density of an atom with valence d or f electrons has a deep hole at its nucleus: the d and f shells
vanish there, and the atomic valence density of the PBE tables of the package at ``r = 0`` is 9e-4 (Cu) to 1e-2
(Ti) of its largest value.  A grid point on such a nucleus samples the bottom of the hole: fcc Cu at h 0.3 bohr has
n ~ 1e-3 e/bohr^3 there and 0.26 one step away.  At that point the reduced gradient
``s = |D n| / (2 k_F n)`` vanishes by the site symmetry and grows on the scale ``|D n| ~ 2 k_F n`` (6e-4 here) for
any asymmetry of the densities of the neighbours that the centred stencil reaches.  PBE's ``df/dsigma`` is zero at
``sigma = 0`` for every density (``mu = beta pi^2 / 3``: the gradient coefficients of exchange and correlation
cancel), so the flux ``2 df/dsigma D n`` of that point grows like ``s^3``, and through ``D^T`` it sets the potential
on the grid points along the axes of the stencil: a potential that depends on the neighbours' densities on a scale
of 1e-4 of their values.  The SCF loop of such a structure can stall there (fcc Cu8, 2 x 2 x 2 primitive cells at
h 0.3, 500 K, PBE, one atom moved 0.05 bohr, the others on grid points: residuals of 2e-6 to 3e-5 Ry from the 30th
step on, the residual largest on the grid points one step from the nuclei on grid points, and the reduced gradient
of such a point wandering between 0.1 and 0.6 from step to step); with the gradient term of those seven points
removed and nothing else changed the five positions measured converge (A100, 2026-11-29).  In the continuum the
region of small ``s`` around the bottom of the hole is about 1e-4 bohr wide; no grid resolves it, and a grid point
that sits in it samples a feature of the functional that the points around it do not see.

``on`` (the default since 2026-11-29) weights the gradient variables of every point by
``w = 1 - (1 - W(q)) V(s)``.  ``q = (n + n_s) / (m + n_s)``, ``m`` the mean density of the six neighbours of the point
along the grid's own axes (wraparound in periodic directions, zero outside a cluster or a confined direction; under
``PARSEC_SYMMETRIC_GRADIENT=on`` the two neighbours along each line of that gradient, so that the weight has the
symmetry of the gradient), ``n_s`` = :data:`DENSITY_SCALE`, ``W`` the C4 step from 0 at :data:`Q_ZERO` to 1 at
:data:`Q_ONE`; ``s`` the reduced gradient of the total density at the point, ``V`` the C4 step from 1 at
:data:`S_LOW` to 0 at :data:`S_HIGH`.  The energy is ``h^3 sum_i f(n_i, w_i sigma_i)`` (every ``sigma`` of a spin
functional alike), and the potential its exact derivative: the flux ``2 (w df/dsigma + c dw/dsigma) D n`` through
``D^T`` (``c = sum_sigma df/dsigma sigma``), the local term ``c dw/dn`` of ``s`` and the term
``sum_i c_i dw_i/dq_i dq_i/dn_j`` of ``q`` through the neighbours.  ``q`` falls below :data:`Q_ONE` only where the
density changes by about a factor of ten within one step (an exponential tail of decay length ``L`` has
``q = 6 / (4 + 2 cosh(h / L))``, above it for every ``L > h / 4``; through ``n_s`` never in the vacuum; the s and
p species of the PBE library keep ``q`` above 0.36 at their nuclei for steps up to 0.45 bohr), and ``V`` keeps
only the points there whose gradient the stencil does not resolve: the bottom of the hole, where ``s`` is zero by
the site symmetry and stays below 1.5 within 1e-4 bohr (Cu) to a few 1e-3 bohr (Au) of a nucleus on a grid point,
not its wall (``s`` of 8 to 400 at 0.01 to 0.1 bohr from the nucleus), whose gradient term the grid resolves as it
resolves the rest of the density.  A structure without such a point keeps its bits (every weight 1: the variables,
the outputs and the extra potential are those of before; cells of Cu, Ni, Ag, Au and Pt with every atom 0.04 to 0.14
bohr from its grid point give the bits of ``off``), and elsewhere only the weighted points and their neighbours
change.  The energy holds no explicit dependence on the positions, so the forces of every route stay the slope of
the energy.

Why the default: the loops of such structures converge where they stalled (the Cu8 cell above) or crawled (an Au55
cuboctahedron with every atom on a grid point: 18 iterations against 135), and the totals move by little: 1e-6 Ry per
atom for a Cu55 cuboctahedron with every atom on a grid point, at most 1.3e-7 Ry for the 8-atom cells measured, and
nothing for structures without a nucleus within a few 1e-3 bohr of a grid point (A100; the switch table of
``acceleration/README.md`` has the numbers).  What it does not do: the energy of a nucleus near a grid point keeps
the feature on the scale of 1e-3 bohr that the stencil's gradient gives it, where the weight turns off (2e-3 to
5e-3 bohr from the grid point for Au; at the grid point under ``off``), so that the slopes of the energy over steps
of 2e-3 bohr miss the force there by up to 2e-4 Ry/bohr as under ``off`` (the force is the derivative of the energy
at any step that resolves it).

``full`` (opt-in): ``V = 1`` at every point, the weight ``W(q)`` alone.  It removes the gradient term of every
point in a hole (``q`` below 0.1: to about 0.15 bohr from a d-shell nucleus at h 0.3 bohr), so that the energy is
smooth at a nucleus on a grid point (the slopes over steps of 1e-3 and 2e-3 bohr follow the force), at the price of
changing the totals and forces of atoms anywhere near grid points: fcc cells with every atom 0.04 to 0.14 bohr from
its grid point, Cu4 +1.6e-5 Ry per atom and up to 3.8e-3 Ry/bohr, Ni4 +4.5e-6, Ag4 +1.7e-6, Au4 +8.7e-7, Pt4 +4.9e-7
Ry per atom (a few per cent of the error of the grid at the steps where it acts, gone at h 0.12 bohr).

``off``: the gradient of the stencil at every point, bit for bit as before, PARSEC 1.5's numerics
(``PARSEC_FORTRAN_NUMERICS=on`` takes ``off``).

Reach: the GGAs whose potential is the derivative of their discrete energy: on the host every grid
(``V_xc.pbe.discrete_gga``, ``discrete_spin_gga_ab``, ``V_xc.pbe_spin.discrete_spin_gga``: PBE, PW91, the libxc
GGAs, the semilocal part of a hybrid and the local, axis and collinear frames of a non-collinear GGA, which
evaluate the spin functional), on the device the evaluators of ``acceleration.V_xc.device_xc``, ``device_libxc``
and ``device_hybrid_xc`` (full grid and orbits; five small kernels compiled with their modules).  Not reached
(they keep the stencil's gradient): the multicollinear frame of a non-collinear GGA, a meta-GGA in either
form of its gradient (its PBE start potential is weighted) and the B3LYP refinement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOLE_WEIGHT_ENV = "PARSEC_GGA_HOLE_WEIGHT"
HOLE_WEIGHT_DEFAULT = "on"
HOLE_WEIGHT_VALUES = ("off", "on", "full")

#: ``q`` at and below which the gradient variables of a point are removed (``w = 0``)
Q_ZERO = 0.02
#: ``q`` from which they are kept whole (``w = 1``)
Q_ONE = 0.1
#: e/bohr^3 added to the density of a point and to the mean of its neighbours in ``q``: points whose neighbourhood
#: holds less density than this (the vacuum of a cluster, slab or wire) keep ``q`` near 1
DENSITY_SCALE = 1.0e-4
#: the reduced gradient ``s`` of the point up to which the weight of ``q`` acts whole (``V = 1``): the bottom of the
#: hole, where ``s`` is zero by the site symmetry and grows with its breaking (0.1 to 0.6 over the floor of Cu8)
S_LOW = 1.5
#: ``s`` from which the point keeps its gradient term (``V = 0``): a point on the wall of the hole, whose gradient the
#: stencil resolves (``s`` of 10 to 100 for a d-shell atom 0.01 to 0.2 bohr from the grid point)
S_HIGH = 6.0
#: the limits of ``V`` under ``full``: ``V = 1`` at every finite ``s`` (the weight of ``q`` alone)
WHOLE_LIMITS = (1.0e300, 2.0e300)
#: ``(3 pi^2)^(1/3)``: ``k_F = KF n^(1/3)``
KF = (3.0 * np.pi ** 2) ** (1.0 / 3.0)


def hole_weight_setting() -> str:
    """``PARSEC_GGA_HOLE_WEIGHT``: ``on`` (the default), ``full`` or ``off`` (the module docstring).  An unknown
    value is an error."""

    from ..fortran_numerics import switch_value

    value = switch_value(HOLE_WEIGHT_ENV, HOLE_WEIGHT_DEFAULT)
    if value not in HOLE_WEIGHT_VALUES:
        raise ValueError(f"{HOLE_WEIGHT_ENV} must be one of {', '.join(HOLE_WEIGHT_VALUES)}, not {value!r}")
    return value


def step(q, xp=np):
    """``W(q)`` (0 at and below :data:`Q_ZERO`, 1 at and above :data:`Q_ONE`, the C4 step of degree 9 between) and
    ``dW/dq``; ``xp`` the array module (NumPy, or CuPy for the device evaluators)."""

    width = Q_ONE - Q_ZERO
    t = xp.clip((q - Q_ZERO) / width, 0.0, 1.0)
    u = 1.0 - t
    weight = t ** 5 * (126.0 - 420.0 * t + 540.0 * t * t - 315.0 * t ** 3 + 70.0 * t ** 4)
    slope = 630.0 * t ** 4 * u ** 4 / width
    return weight, slope


def resolved_limits(setting: str | None = None) -> tuple[float, float]:
    """``(s_low, s_high)`` of ``V`` under ``setting`` (the switch's value where ``None``): ``(S_LOW, S_HIGH)`` under
    ``on``, :data:`WHOLE_LIMITS` under ``full``."""

    setting = hole_weight_setting() if setting is None else setting
    return WHOLE_LIMITS if setting == "full" else (S_LOW, S_HIGH)


def resolved_step(reduced, xp=np, limits: tuple[float, float] = (S_LOW, S_HIGH)):
    """``V(s)`` (1 at and below ``s_low``, 0 at and above ``s_high``, the C4 step between; ``limits`` of
    :func:`resolved_limits`) and ``dV/ds``."""

    low, high = limits
    width = high - low
    t = xp.clip((reduced - low) / width, 0.0, 1.0)
    u = 1.0 - t
    value = 1.0 - t ** 5 * (126.0 - 420.0 * t + 540.0 * t * t - 315.0 * t ** 3 + 70.0 * t ** 4)
    slope = -630.0 * t ** 4 * u ** 4 / width
    return value, slope


def reduced_gradient(density, sigma):
    """``s = sqrt(sigma) / (2 k_F n)`` of the total density and its squared gradient (0 where ``sigma <= 0``, a
    large value where ``n`` is not positive)."""

    n = np.asarray(density, dtype=np.float64)
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    positive = n > 1.0e-20
    reduced = np.full(n.shape, 1.0e30)
    reduced[positive] = np.sqrt(sig[positive]) / (2.0 * KF * np.cbrt(n[positive]) * n[positive])
    return reduced


def _box_of(values: np.ndarray, grid):
    """``(box, modes, back)``: ``values`` on the index box of ``grid`` (zero at the box points without a grid
    point), the ``scipy.ndimage`` mode of each axis, and the map from a box to the grid's vector."""

    values = np.asarray(values, dtype=np.float64)
    if hasattr(grid, "to_box") and hasattr(grid, "from_box"):
        # a confined periodic grid (wire, slab of Fortran's routines): its own box, zero along confined axes
        return grid.to_box(values), tuple(grid.box_boundary_modes), grid.from_box
    if hasattr(grid, "cell") and hasattr(grid, "points_per_axis"):
        shape = tuple(int(value) for value in grid.shape)
        if int(np.prod(shape)) == int(values.size):
            modes = tuple(getattr(grid, "boundary_modes", ("wrap", "wrap", "wrap")))
            return values.reshape(shape), modes, lambda box: np.ascontiguousarray(box.reshape(-1))
    from .pbe import _embed_active, _gather_active

    return _embed_active(values, grid), ("constant",) * 3, (lambda box: _gather_active(box, grid))


def _shifted(box: np.ndarray, axis: int, offset: int, mode: str) -> np.ndarray:
    """``box`` moved by ``offset`` (+-1) along ``axis``: wraparound or zero fill."""

    if mode == "wrap":
        return np.roll(box, offset, axis=axis)
    out = np.zeros_like(box)
    source = [slice(None)] * 3
    target = [slice(None)] * 3
    if offset > 0:
        source[axis] = slice(0, -offset)
        target[axis] = slice(offset, None)
    else:
        source[axis] = slice(-offset, None)
        target[axis] = slice(0, offset)
    out[tuple(target)] = box[tuple(source)]
    return out


def weight_quotient(density, neighbour_mean):
    """``q = (n + n_s) / (m + n_s)`` of the module docstring (NumPy or CuPy arrays)."""

    return (density + DENSITY_SCALE) / (neighbour_mean + DENSITY_SCALE)


def extra_terms(coefficient, slope, density, neighbour_mean, count: int = 6):
    """``(c dw/dq / (m + n_s), c dw/dq (n + n_s) / (K (m + n_s)^2))`` for ``K = count`` neighbours (``slope`` is
    ``dw/dq = W'(q) V(s)``): the extra potential of :meth:`HoleWeight.extra_potential` is the first minus the
    neighbour sum of the second."""

    c = coefficient * slope
    denominator = neighbour_mean + DENSITY_SCALE
    return c / denominator, c * (density + DENSITY_SCALE) / (float(count) * denominator * denominator)


def _line_offsets(grid):
    """The integer offsets of the lines of ``PARSEC_SYMMETRIC_GRADIENT=on`` on ``grid`` (both signs), or ``None``
    where the grid takes the axis gradient: the neighbours of the weight are those of the gradient, so that the
    weight has the symmetry the gradient has."""

    if not (hasattr(grid, "cell") and hasattr(grid, "points_per_axis")):
        return None
    from ..Laplacian.symmetric_gradient import symmetric_gradient_lines

    lines = symmetric_gradient_lines(grid)
    if lines is None:
        return None
    offsets = np.asarray(lines.offsets, dtype=np.int64)
    return np.concatenate([offsets, -offsets])


def neighbour_count(grid) -> int:
    """``K``: the neighbours of a point in :func:`neighbour_sum` (six along the grid's axes, or the two of each line
    of the symmetric gradient)."""

    offsets = _line_offsets(grid)
    return 6 if offsets is None else int(offsets.shape[0])


def neighbour_sum(values: np.ndarray, grid) -> np.ndarray:
    """The sum of ``values`` over the neighbours of every grid point: the six along the grid's own axes, or under
    ``PARSEC_SYMMETRIC_GRADIENT=on`` the two along each line of its gradient (a periodic bulk grid)."""

    box, modes, back = _box_of(values, grid)
    total = np.zeros_like(box)
    offsets = _line_offsets(grid)
    if offsets is not None:
        for offset in offsets:
            total += np.roll(box, tuple(int(v) for v in offset), axis=(0, 1, 2))
        return back(total)
    for axis in range(3):
        total += _shifted(box, axis, 1, modes[axis]) + _shifted(box, axis, -1, modes[axis])
    return back(total)


@dataclass(frozen=True)
class HoleWeight:
    """The weight of ``q`` of one density on one grid (``W(q)`` and ``W'(q)``, the neighbour mean); the factor of the
    reduced gradient, ``V(s)``, is taken where the functional's variables are (:func:`weighted_partials`)."""

    grid: object
    weight: np.ndarray
    slope: np.ndarray
    density: np.ndarray
    neighbour_mean: np.ndarray
    count: int = 6
    limits: tuple = (S_LOW, S_HIGH)

    def extra_potential(self, coefficient: np.ndarray, slope: np.ndarray) -> np.ndarray:
        """``sum_i c_i dw_i/dq_i dq_i/dn_j`` for ``c = sum_sigma (df/dsigma sigma)`` and ``slope = dw/dq`` (Hartree
        units of ``c``).

        ``q_i = (n_i + n_s) / (m_i + n_s)``, ``m_i = (1/K) sum_{k in N(i)} n_k``: ``dq_i/dn_i = 1 / (m_i + n_s)`` and
        ``dq_i/dn_k = -(n_i + n_s) / (K (m_i + n_s)^2)`` for the neighbours ``k`` of ``i``; the neighbour relation is
        symmetric, so the second sum is :func:`neighbour_sum` of ``c dw/dq (n + n_s) / (K (m + n_s)^2)``."""

        local, spread = extra_terms(np.asarray(coefficient, dtype=np.float64), np.asarray(slope, dtype=np.float64),
                                    self.density, self.neighbour_mean, self.count)
        return local - neighbour_sum(spread, self.grid)


def hole_weight(density: np.ndarray, grid) -> HoleWeight | None:
    """The weight of ``q`` of the total density ``density`` on ``grid`` under ``PARSEC_GGA_HOLE_WEIGHT`` ``on`` or
    ``full``, or ``None`` where the switch is off or no point lies below :data:`Q_ONE` (the functional is then
    evaluated as before)."""

    setting = hole_weight_setting()
    if setting == "off":
        return None
    n = np.asarray(density, dtype=np.float64)
    if n.ndim != 1 or n.size != int(getattr(grid, "size", n.size)):
        return None
    count = neighbour_count(grid)
    mean = neighbour_sum(n, grid) / float(count)
    q = weight_quotient(n, mean)
    if not np.any(q < Q_ONE):
        return None
    weight, slope = step(q)
    return HoleWeight(grid=grid, weight=weight, slope=slope, density=n, neighbour_mean=mean, count=count,
                      limits=resolved_limits(setting))


#: the coefficients of the squared gradient of the total density in the gradient variables of each form of
#: ``partials``: one sigma (unpolarized), ``(sigma_uu, sigma_dd, sigma)`` (``pbe_spin``), ``(s_uu, s_ud, s_dd)`` (``ab``)
TOTAL_SIGMA = {"unpolarized": (1.0,), "pbe_spin": (0.0, 0.0, 1.0), "ab": (1.0, 2.0, 1.0)}


def weighted_partials(partials, weights: HoleWeight, form: str, held: dict):
    """``partials`` of a GGA (the density variables, then the gradient variables of ``form``, :data:`TOTAL_SIGMA`)
    as the derivatives of ``f(n, w sigma)``, ``w = 1 - (1 - W(q)) V(s)``, with ``s`` the reduced gradient of the total
    density at the point: the gradient derivatives ``w f_sigma + c dw/ds ds/dsigma``, the density derivatives
    ``f_n + c dw/ds ds/dn``, ``c = sum_sigma f_sigma sigma`` at the unweighted variables.  ``held`` receives ``c`` and
    ``dw/dq`` for :meth:`HoleWeight.extra_potential`.  Where ``V = 0`` (every point but the bottom of a hole) the
    variables, the outputs and the extra potential are those of ``partials`` bit for bit."""

    total_coefficients = TOTAL_SIGMA[form]
    sigma_count = len(total_coefficients)
    q_weight = weights.weight
    q_slope = weights.slope

    def evaluate(*variables):
        densities = [np.asarray(value, dtype=np.float64) for value in variables[: len(variables) - sigma_count]]
        sigmas = [np.asarray(value, dtype=np.float64) for value in variables[len(variables) - sigma_count:]]
        total = densities[0] if len(densities) == 1 else densities[0] + densities[1]
        total_sigma = sum(a * value for a, value in zip(total_coefficients, sigmas) if a != 0.0)
        reduced = reduced_gradient(total, total_sigma)
        value, value_slope = resolved_step(reduced, limits=weights.limits)
        w = 1.0 - (1.0 - q_weight) * value
        dw_ds = -(1.0 - q_weight) * value_slope
        outputs = list(partials(*densities, *(w * sigma for sigma in sigmas)))
        derivatives = [np.asarray(d) for d in outputs[len(outputs) - sigma_count:]]
        c = sum(d * sigma for d, sigma in zip(derivatives, sigmas))
        held["c"] = c
        held["slope"] = q_slope * value
        active = (dw_ds != 0.0) & (total_sigma > 0.0) & (total > 1.0e-20)
        ds_dsigma = np.zeros_like(c)
        ds_dn = np.zeros_like(c)
        ds_dsigma[active] = reduced[active] / (2.0 * total_sigma[active])
        ds_dn[active] = -(4.0 / 3.0) * reduced[active] / total[active]
        through_sigma = c * dw_ds * ds_dsigma
        through_density = c * dw_ds * ds_dn
        outputs[len(outputs) - sigma_count:] = [
            w * d + a * through_sigma if a != 0.0 else w * d for d, a in zip(derivatives, total_coefficients)
        ]
        for index in range(1, 1 + len(densities)):
            outputs[index] = np.asarray(outputs[index]) + through_density
        return tuple(outputs)

    return evaluate


__all__ = [
    "DENSITY_SCALE",
    "HOLE_WEIGHT_DEFAULT",
    "HOLE_WEIGHT_ENV",
    "HOLE_WEIGHT_VALUES",
    "HoleWeight",
    "KF",
    "Q_ONE",
    "Q_ZERO",
    "S_HIGH",
    "S_LOW",
    "TOTAL_SIGMA",
    "WHOLE_LIMITS",
    "hole_weight",
    "hole_weight_setting",
    "extra_terms",
    "neighbour_count",
    "neighbour_sum",
    "reduced_gradient",
    "resolved_limits",
    "resolved_step",
    "step",
    "weight_quotient",
    "weighted_partials",
]
