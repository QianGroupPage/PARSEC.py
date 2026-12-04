"""A smooth floor of ``tau`` for the meta-GGAs of ``z = tau_W/tau`` (TPSS-type) where every orbital is flat.

Where every occupied orbital has a zero gradient at one point (in a cell sampled at the Gamma point alone: the bond
centres of Si, whose occupied levels are all even about them; the bond centre of H2), ``tau`` and
``sigma = |grad n|^2`` vanish there together like ``r^2`` and ``grad n`` like ``r``.  A functional of
``z = tau_W/tau = sigma/(8 n tau)`` (TPSS, revTPSS and the other functionals of ``z``) then has a direction-dependent
limit and derivatives ``vtau = -(z/tau) de/dz`` and ``vsigma ~ (de/dz)/(8 n tau)`` that grow like ``1/r^2``: the flux
``2 vsigma grad n`` of the potential like ``1/r``.  On the grid the points next to such a centre carry spikes of
``vtau`` (+4 at 0.18 bohr from the bond centres of Si at h = 0.25 bohr, +12 at 0.32), and a point on the centre
(h = 0.40) a ratio of round-off (``tau`` and ``sigma`` of 1e-14: spikes of the potential of hundreds of Ry from one
iteration to the next).  The SCF loop of such a cell cycles between two states beside the centres (most of the
weighted residual within 0.5 bohr of them) or diverges.  Functionals of ``alpha = (tau - tau_W)/tau_unif``
(SCAN, r2SCAN) have bounded derivatives there and are not affected.

``PARSEC_META_GGA_TAU_REGULARIZATION`` (:func:`tau_regularization`) feeds such a functional the smooth floor

``tau~ = tau + tau_r exp(-tau/tau_r)``,  ``tau_r = eps tau_unif(n)``  (where ``tau < 40 tau_r``; ``tau`` elsewhere),

per spin channel (``tau_unif`` of the channel's density), with the exact chain rule (``d tau~/d tau = 1 - exp(-x)``,
``d tau~/d n = exp(-x) (1 + x) (5/3) tau_r / n``, ``x = tau/tau_r``): ``tau~ >= tau_r`` where the orbitals are
flat, so ``z -> tau_W/tau_r -> 0`` and ``vsigma`` is bounded by ``(de/dz)/(8 n tau_r)``; ``tau~ = tau`` to
``exp(-40) = 4e-18`` relative where ``tau >= 40 tau_r = 0.12 tau_unif`` (``eps = 3e-3``), which holds wherever
an orbital has a gradient of the size of the density's scale.  The energy changes only beside such centres: TPSS of
Si at Gamma (``main.py``, A100) at h = 0.25 bohr converges in 181 iterations to 1e-6 Ry, 6.5e-5 Ry above the loop
without it, which stalls (1e-2: 64 iterations, 5.7e-4 Ry); at h = 0.40 +1.9e-6 Ry; k-point meshes of Si keep their
bits.  At h = 0.16 bohr the loop still stalls (the filter of the stiffer orbital term).
Which functionals are of ``z`` is probed once per functional (:func:`singular_in_z`: ``vsigma`` at a fixed ``z``
growing like ``1/tau``).
"""

from __future__ import annotations

import numpy as np

TAU_REGULARIZATION_ENV = "PARSEC_META_GGA_TAU_REGULARIZATION"
#: ``eps`` of ``auto``: ``tau_r = eps tau_unif(n)``.
DEFAULT_EPSILON = 3.0e-3
#: the floor is exactly ``tau`` where ``tau >= CUTOFF tau_r`` (``exp(-CUTOFF)`` below round-off)
CUTOFF = 40.0
# (3/10)(3 pi^2)^(2/3) and (3/10)(6 pi^2)^(2/3): tau of the uniform gas, unpolarized and of one channel.
_UNIFORM_TAU = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
_UNIFORM_TAU_CHANNEL = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)


def tau_regularization() -> float | None:
    """``eps`` of ``PARSEC_META_GGA_TAU_REGULARIZATION`` for the functionals of ``z``, ``None`` for ``off``.

    ``auto`` (default): :data:`DEFAULT_EPSILON`; a positive number: that ``eps``; ``off``: the functional sees
    ``tau`` as it is (the bits of before).
    """

    from ..fortran_numerics import switch_value

    # (read through switch_value: PARSEC_FORTRAN_NUMERICS=on gives PARSEC 1.5's functional, off)
    value = switch_value(TAU_REGULARIZATION_ENV, "auto")
    if value == "off":
        return None
    if value == "auto":
        return DEFAULT_EPSILON
    try:
        epsilon = float(value)
    except ValueError as error:
        raise ValueError(f"{TAU_REGULARIZATION_ENV} must be auto, off or a positive number") from error
    if not (np.isfinite(epsilon) and epsilon > 0.0):
        raise ValueError(f"{TAU_REGULARIZATION_ENV} must be auto, off or a positive number")
    return epsilon


def _array_module(array):
    if type(array).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


_SINGULAR: dict = {}


def singular_in_z(evaluator, *, key=None) -> bool:
    """Whether ``vsigma`` of a meta-GGA at a fixed ``z = tau_W/tau`` grows like ``1/tau`` as ``tau -> 0``.

    The probe: densities 0.1 and 0.01, ``z = 0.5``, ``tau = t tau_unif(n)`` for ``t = 1e-4`` and ``1e-6``
    (``sigma = 8 n tau z``); a growth of ``|vsigma|`` by more than ten is a functional of ``z`` (TPSS: a hundred),
    SCAN and r2SCAN stay bounded.  Cached per ``key`` (the functional's label).
    """

    if key is not None and key in _SINGULAR:
        return _SINGULAR[key]
    if not getattr(evaluator, "needs_tau", False):
        result = False
    else:
        rho = np.array([0.1, 0.01, 0.1, 0.01])
        t = np.array([1.0e-4, 1.0e-4, 1.0e-6, 1.0e-6])
        tau = t * _UNIFORM_TAU * rho ** (5.0 / 3.0)
        sigma = 8.0 * rho * tau * 0.5
        lapl = np.zeros_like(rho) if getattr(evaluator, "needs_laplacian", False) else None
        with np.errstate(all="ignore"):
            values = evaluator.unpolarized(rho, sigma, tau, lapl)
        vsigma = np.abs(np.asarray(values[2], dtype=np.float64))
        coarse, fine = vsigma[:2], vsigma[2:]
        result = bool(np.all(np.isfinite(vsigma)) and np.any(fine > 10.0 * np.maximum(coarse, 1.0e-300)))
    if key is not None:
        _SINGULAR[key] = result
    return result


class TauRegularizedMetaGGA:
    """A meta-GGA fed the smooth floor ``tau + tau_r exp(-tau/tau_r)`` of ``tau`` (see the module).

    Same interface as the wrapped evaluator (NumPy or CuPy arrays); the derivatives are those of the energy it
    returns.  ``epsilon`` sets ``tau_r = epsilon tau_unif(n)`` per channel.
    """

    family = "mgga"

    def __init__(self, evaluator, epsilon: float) -> None:
        if not epsilon > 0.0:
            raise ValueError("the tau regularization needs a positive epsilon")
        self.evaluator = evaluator
        self.epsilon = float(epsilon)
        for name in ("needs_tau", "needs_laplacian", "supports_device", "tau_floor", "tau_minimum", "name", "label"):
            if hasattr(evaluator, name):
                setattr(self, name, getattr(evaluator, name))

    def __getattr__(self, name):
        # Only for attributes the instance lacks: never the wrapped evaluator itself or a special name, so that
        # copy, deepcopy and pickle (which look such names up before __init__ has run) do not recurse.
        if name == "evaluator" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self.evaluator, name)

    def _floor(self, xp, density, tau, uniform):
        """``(tau~, d tau~/d tau, d tau~/d n)`` of one channel."""

        safe = xp.where(density > 1.0e-30, density, 1.0e-30)
        scale = self.epsilon * uniform * safe ** (5.0 / 3.0)
        x = tau / scale
        active = x < CUTOFF
        weight = xp.where(active, xp.exp(-xp.minimum(x, CUTOFF)), 0.0)
        floored = xp.where(active, tau + scale * weight, tau)
        by_tau = xp.where(active, 1.0 - weight, 1.0)
        by_density = xp.where(active, weight * (1.0 + x) * (5.0 / 3.0) * scale / safe, 0.0)
        return floored, by_tau, by_density

    def unpolarized(self, rho, sigma, tau, lapl=None):
        xp = _array_module(rho)
        floored, by_tau, by_density = self._floor(xp, rho, tau, _UNIFORM_TAU)
        energy, vrho, vsigma, vtau, vlapl = self.evaluator.unpolarized(rho, sigma, floored, lapl)
        if vtau is None:
            return energy, vrho, vsigma, vtau, vlapl
        return energy, vrho + vtau * by_density, vsigma, vtau * by_tau, vlapl

    def polarized(self, rho_up, rho_down, s_uu, s_ud, s_dd, tau_up, tau_down, lapl_up=None, lapl_down=None):
        xp = _array_module(rho_up)
        up, up_tau, up_density = self._floor(xp, rho_up, tau_up, _UNIFORM_TAU_CHANNEL)
        down, down_tau, down_density = self._floor(xp, rho_down, tau_down, _UNIFORM_TAU_CHANNEL)
        values = list(self.evaluator.polarized(rho_up, rho_down, s_uu, s_ud, s_dd, up, down, lapl_up, lapl_down))
        # (e, v_up, v_down, vs_uu, vs_ud, vs_dd, vt_up, vt_down, vl_up, vl_down)
        if values[6] is not None:
            values[1] = values[1] + values[6] * up_density
            values[6] = values[6] * up_tau
        if values[7] is not None:
            values[2] = values[2] + values[7] * down_density
            values[7] = values[7] * down_tau
        return tuple(values)


def with_tau_regularization(evaluator, *, key=None):
    """``evaluator`` wrapped in :class:`TauRegularizedMetaGGA` where the switch asks and it is a functional of ``z``."""

    epsilon = tau_regularization()
    if evaluator is None or epsilon is None or not getattr(evaluator, "needs_tau", False):
        return evaluator
    if not singular_in_z(evaluator, key=key):
        return evaluator
    return TauRegularizedMetaGGA(evaluator, epsilon)


__all__ = [
    "DEFAULT_EPSILON",
    "TAU_REGULARIZATION_ENV",
    "TauRegularizedMetaGGA",
    "singular_in_z",
    "tau_regularization",
    "with_tau_regularization",
]
