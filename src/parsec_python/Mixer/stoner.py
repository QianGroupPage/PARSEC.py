"""A Stoner term of the LDOS step for two spin channels (``PARSEC_LDOS_STONER``, opt-in).

``Mixing_Preconditioner: ldos`` (:mod:`parsec_python.Mixer.ldos_preconditioner`) models the response of the two
channels by their local densities of states ``D_s`` at the one Fermi level and keeps the Hartree kernel only: the
magnetization residual passes unfiltered.  Near a ferromagnetic instability the exchange-correlation kernel makes the
magnetization mode soft: the output moment answers a change of the input moment by almost as much, so that the
residual of that mode is small against its error and the plain step creeps (the plateau of ferromagnets).  The hybrid
preconditioner of C. Barat, A. Levitt and M. Torrent ("Preconditioning magnetic systems in Kohn-Sham density
functional theory", arXiv:2606.26693, 2026) adds ``- chi0^diag K_xc`` to the LDOS model, ``chi0^diag`` the response of
the eigenvalues and of the Fermi level with the orbitals held fixed.

Here that term is taken in its rigid-band form: every level of a channel moves by the mean of the potential change
over the channel's LDOS, ``chi_S x = -D_s <D_s, x_s>/Q_s + D_s (sum_t <D_t, x_t>)/Q`` (``Q_s = <D_s, 1>``, ``Q = Q_up +
Q_down``; the electron count is kept).  With one Fermi level it has rank one: only the moment moves, ``Delta(x) =
<D_up, x_up>/Q_up - <D_down, x_down>/Q_down``, and ``K_xc chi_S x = Delta(x) phi`` with ``phi_s = sum_t f_st y_t``,
``y_up = -D_up Q_down/Q``, ``y_down = D_down Q_up/Q`` and the local spin kernel ``f_st = dV_xc,s/dn_t`` of the CA local
spin density functional at the channels' valence densities (a model kernel also for gradient functionals).  The step
of ``A = A_H - phi Delta^T`` (``A_H`` the LDOS step's operator) follows from Sherman and Morrison with two LDOS solves:

``x = A_H^-1 R + s z Delta(A_H^-1 R)/(1 - s Delta(z))``, ``z = A_H^-1 phi``,

``1/(1 - s Delta(z))`` the Stoner enhancement of the moment's step.  ``Delta(z)`` reaches 1 at the rigid-band Stoner
criterion and exceeds it in a state that is unstable towards a moment; ``s = 1`` unless the enhancement would pass
``STONER_ENHANCEMENT_CAP`` (10), where ``s`` holds it there.  The step stays invertible, so the fixed point and the
converged state are those of the loop without it.  It does not reach modes that move moments between atoms
(antiferromagnetic order), as the authors note of their term.
"""

from __future__ import annotations

import os

import numpy as np

#: ``PARSEC_LDOS_STONER``: ``off`` (the default) or ``on``.
LDOS_STONER_ENV = "PARSEC_LDOS_STONER"
_VALUES = ("off", "on")
#: The largest Stoner enhancement of the moment's step.
STONER_ENHANCEMENT_CAP = 10.0
#: The density floor (electrons/bohr^3) of the kernel and the relative step of its central differences.
KERNEL_DENSITY_FLOOR = 1.0e-6
KERNEL_RELATIVE_STEP = 1.0e-3


def ldos_stoner_setting() -> str:
    """``PARSEC_LDOS_STONER``: ``off`` (the default) or ``on``; another value is refused."""

    text = os.environ.get(LDOS_STONER_ENV, "off").strip().lower() or "off"
    if text not in _VALUES:
        raise ValueError(f"{LDOS_STONER_ENV}={text!r}: one of " + ", ".join(_VALUES))
    return text


def spin_kernel(up, down) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(f_uu, f_ud, f_du, f_dd)``, ``f_st = dV_xc,s/dn_t`` (Ry bohr^3) of the CA local spin density functional at
    the channel densities ``up``, ``down`` (electrons/bohr^3, floored), by central differences."""

    from ..V_xc.ca_lda_spin import ca_lda_spin

    up = np.maximum(np.asarray(up, dtype=np.float64), KERNEL_DENSITY_FLOOR)
    down = np.maximum(np.asarray(down, dtype=np.float64), KERNEL_DENSITY_FLOOR)
    kernel = []
    for channel in (0, 1):
        given = (up, down)[channel]
        step = KERNEL_RELATIVE_STEP * given
        plus = [up, down]
        minus = [up, down]
        plus[channel] = given + step
        minus[channel] = given - step
        high = ca_lda_spin(plus[0], plus[1], 1.0)
        low = ca_lda_spin(minus[0], minus[1], 1.0)
        kernel.append(((high.potential_up - low.potential_up) / (2.0 * step),
                       (high.potential_down - low.potential_down) / (2.0 * step)))
    # kernel[t] = (dV_up/dn_t, dV_down/dn_t)
    return kernel[0][0], kernel[1][0], kernel[0][1], kernel[1][1]


class StonerTerm:
    """The rigid-band Stoner term of the LDOS step of two channels (module docstring)."""

    def __init__(self, xp=np, cap: float = STONER_ENHANCEMENT_CAP):
        self.xp = xp
        self.cap = float(cap)
        self._kernel = None
        self.last_enhancement = float("nan")
        self.last_strength = float("nan")
        self.capped = 0
        self.steps = 0

    def set_densities(self, densities) -> None:
        """The valence densities of the two channels (full grid; ``None``: no kernel, no term)."""

        if densities is None or len(densities) != 2 or any(values is None for values in densities):
            self._kernel = None
            return
        host = [values.get() if hasattr(values, "get") else np.asarray(values, dtype=np.float64)
                for values in densities]
        self._kernel = tuple(self.xp.asarray(part) for part in spin_kernel(host[0], host[1]))

    @property
    def ready(self) -> bool:
        return self._kernel is not None

    def corrected(self, step, solve, ldos_up, ldos_down):
        """The step of ``A_H - phi Delta^T`` from the LDOS step ``step = A_H^-1 R`` (joined channels) and ``solve``
        (``A_H^-1`` of a joined vector); ``step`` itself where a channel has no states at the Fermi level."""

        xp = self.xp
        if self._kernel is None or ldos_up is None or ldos_down is None:
            return step
        size = ldos_up.size
        q_up = float(xp.sum(ldos_up))
        q_down = float(xp.sum(ldos_down))
        if not (q_up > 0.0 and q_down > 0.0):
            return step
        total = q_up + q_down
        f_uu, f_ud, f_du, f_dd = self._kernel
        y_up = -ldos_up * (q_down / total)
        y_down = ldos_down * (q_up / total)
        phi = xp.concatenate((f_uu * y_up + f_ud * y_down, f_du * y_up + f_dd * y_down))

        def moment(values):
            return float(xp.vdot(ldos_up, values[:size])) / q_up - float(xp.vdot(ldos_down, values[size:])) / q_down

        z = solve(phi)
        strength = moment(z)
        scale = 1.0
        floor = 1.0 / self.cap
        if strength > 0.0 and 1.0 - strength < floor:
            scale = (1.0 - floor) / strength
            self.capped += 1
        denominator = 1.0 - scale * strength
        self.last_strength = strength
        self.last_enhancement = 1.0 / denominator
        self.steps += 1
        return step + (scale * moment(step) / denominator) * z


__all__ = ["LDOS_STONER_ENV", "STONER_ENHANCEMENT_CAP", "StonerTerm", "ldos_stoner_setting", "spin_kernel"]
