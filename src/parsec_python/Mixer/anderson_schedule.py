"""Periodic Pulay steps and an adaptive history depth of the Anderson mixer.

PARSEC's Anderson mixer (``anderson.f90``; :class:`parsec_python.Mixer.AndersonMixer` and the wedge mixer
:class:`parsec_python.acceleration.SCF.SymmetryAndersonMixer`) extrapolates at every iteration from the last
``Memory_Param`` pairs (input potential, residual) and clears its history every ``Restart_Mixing`` iterations.  Two
variants from the literature change only the path to the fixed point, never the fixed point itself: every step is the
input potential plus ``Mixing_Param`` times a residual of an affine combination of iterates of the loop, and the loop
stops on its own residual test.

``PARSEC_ANDERSON_PERIOD`` (periodic Pulay; A. S. Banerjee, P. Suryanarayana, J. E. Pask, Chem. Phys. Lett. 647, 31
(2016)):

* ``off`` (the default): the Anderson extrapolation at every iteration, as in PARSEC 1.5.
* an integer ``k >= 2``: the extrapolation only at the iterations that are multiples of ``k``; the others take the linear
  step ``V_in + Mixing_Param R``.  The history keeps the pairs of every iteration (the linear steps included, as the
  paper's history of consecutive differences does), with ``Memory_Param`` and ``Restart_Mixing`` as before.

``PARSEC_ANDERSON_DEPTH`` (an adaptive depth; M. Chupin, M.-S. Dupuy, G. Legendre, E. Sere, ESAIM: M2AN 55, 2785
(2021), algorithm 4; with the conditioning bound of the Anderson history of M. F. Herbst, A. Levitt, J. Comput. Phys.
459, 111127 (2022)):

* ``off`` (the default): the last ``Memory_Param`` pairs, cleared every ``Restart_Mixing`` iterations.
* ``adaptive``: no periodic clearing (the history starts empty at iteration 1 only, as every loop's does); the
  history holds up to :data:`ADAPTIVE_MAX_DEPTH` pairs (at least
  ``Memory_Param``), of which an extrapolation uses the newest consecutive ones whose residual norm is below
  ``1/delta`` times that of the current residual (:data:`ADAPTIVE_DELTA`, the value of the paper's experiments),
  and of those drops the oldest while the condition number of the least-squares Gram matrix exceeds
  :data:`ADAPTIVE_MAX_CONDITION` (a condition number of ``10^6`` of the matrix of residual differences).

Why both are opt-in (A100, first runs, 2026-11-28; the switch table of ``acceleration/README.md`` has the numbers):
``k = 2`` converges bcc Fe2 at 100 K and 1000 K several times faster in the same states, but is slower on metal cells
and slabs and on many molecules, and fails where ``off`` converges (fcc Ni4 at 1000 K, 2e-4 Ry); ``adaptive`` stops
a bcc Fe2 cube at 2e-4 Ry in a symmetric state 125 mRy above the state of ``off``, and does not converge fcc Ni4 at
2e-4 Ry where ``off`` does.  Neither reaches the density-weighted Anderson mixer of a meta-GGA on the full grid or the
carried history of a Fock loop (:mod:`parsec_python.Mixer.carried`).

Both switches are read through :func:`parsec_python.fortran_numerics.switch_value` (``PARSEC_FORTRAN_NUMERICS=on``
keeps PARSEC 1.5's mixer where the variable is not set) and validated before the SCF; an unknown value is an error.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

PERIOD_SWITCH = "PARSEC_ANDERSON_PERIOD"
DEPTH_SWITCH = "PARSEC_ANDERSON_DEPTH"
#: The values without the variables.
PERIOD_DEFAULT = "off"
DEPTH_DEFAULT = "off"
#: The largest history of ``PARSEC_ANDERSON_DEPTH=adaptive`` (the history size of Herbst and Levitt).
ADAPTIVE_MAX_DEPTH = 10
#: ``delta`` of algorithm 4 of Chupin et al.: a pair whose residual norm is ``1/delta`` times the current one or more
#: leaves the extrapolation (with every older pair).
ADAPTIVE_DELTA = 1.0e-4
#: The largest condition number of the Gram matrix of the residual differences an extrapolation keeps (the square of
#: the bound ``10^6`` on the matrix of the differences).
ADAPTIVE_MAX_CONDITION = 1.0e12


def anderson_period_setting() -> int:
    """``PARSEC_ANDERSON_PERIOD`` as the period of the extrapolation: 1 for ``off``, else the integer ``k >= 2``; any
    other value is an error."""

    from ..fortran_numerics import switch_value

    value = switch_value(PERIOD_SWITCH, PERIOD_DEFAULT) or PERIOD_DEFAULT
    if value == "off":
        return 1
    try:
        period = int(value)
    except ValueError:
        period = 0
    if str(period) != value or period < 2:
        raise ValueError(f"{PERIOD_SWITCH} must be off or an integer of at least 2, got {value!r}")
    return period


def anderson_depth_setting() -> str:
    """``PARSEC_ANDERSON_DEPTH``: ``off`` or ``adaptive``; any other value is an error."""

    from ..fortran_numerics import switch_value

    value = switch_value(DEPTH_SWITCH, DEPTH_DEFAULT) or DEPTH_DEFAULT
    if value not in ("off", "adaptive"):
        raise ValueError(f"{DEPTH_SWITCH} must be off or adaptive, got {value!r}")
    return value


@dataclass(frozen=True)
class AndersonSchedule:
    """What the two switches ask of one Anderson step (module docstring)."""

    period: int = 1
    adaptive: bool = False

    @classmethod
    def current(cls) -> "AndersonSchedule":
        return cls(period=anderson_period_setting(), adaptive=anderson_depth_setting() == "adaptive")

    @property
    def default(self) -> bool:
        return self.period == 1 and not self.adaptive

    def extrapolates(self, iteration: int) -> bool:
        """Whether the step of SCF iteration ``iteration`` extrapolates from the history (else a linear step)."""

        return self.period <= 1 or int(iteration) % self.period == 0

    def clears(self, iteration: int, restart: int) -> bool:
        """Whether the history is cleared before the step of ``iteration``: every ``Restart_Mixing`` iterations,
        under ``adaptive`` at iteration 1 only (where a fresh mixer is empty; a loop that numbers its mixer anew, as
        ``PARSEC_MIXING_STALL`` does after its switch, starts a new history)."""

        if self.adaptive:
            return int(iteration) == 1
        return (int(iteration) - 1) % int(restart) == 0

    def capacity(self, memory: int) -> int:
        """The most pairs the history keeps."""

        return max(int(memory), ADAPTIVE_MAX_DEPTH) if self.adaptive else int(memory)

    def window(self, residual_norms, current_norm: float, memory: int) -> int:
        """How many of the newest history pairs an extrapolation takes, before the conditioning bound: the last
        ``Memory_Param`` (default), or under ``adaptive`` the newest consecutive pairs whose residual norms
        ``residual_norms`` (oldest first) stay below ``current_norm / ADAPTIVE_DELTA``."""

        count = len(residual_norms)
        if not self.adaptive:
            return min(count, int(memory))
        kept = 0
        for norm in reversed(list(residual_norms)):
            if ADAPTIVE_DELTA * float(norm) < float(current_norm):
                kept += 1
            else:
                break
        return kept

    def conditioned(self, gram: np.ndarray, rhs: np.ndarray) -> int:
        """How many of the oldest columns of ``gram`` an adaptive extrapolation drops so that its condition number
        is at most :data:`ADAPTIVE_MAX_CONDITION` (0 when not adaptive)."""

        if not self.adaptive:
            return 0
        size = gram.shape[0]
        drop = 0
        while size - drop > 1:
            block = gram[drop:, drop:]
            values = np.linalg.eigvalsh(0.5 * (block + block.T))
            largest = float(values[-1])
            smallest = float(values[0])
            if largest > 0.0 and smallest > largest / ADAPTIVE_MAX_CONDITION:
                break
            drop += 1
        return drop


def anderson_schedule() -> AndersonSchedule:
    """The schedule of the switches as set now."""

    return AndersonSchedule.current()


def weighted_norm(vector: np.ndarray, weights: np.ndarray | None = None) -> float:
    if weights is None:
        return float(math.sqrt(float(np.dot(vector, vector))))
    return float(math.sqrt(float(np.dot(vector, weights * vector))))


__all__ = [
    "ADAPTIVE_DELTA",
    "ADAPTIVE_MAX_CONDITION",
    "ADAPTIVE_MAX_DEPTH",
    "AndersonSchedule",
    "DEPTH_SWITCH",
    "PERIOD_SWITCH",
    "anderson_depth_setting",
    "anderson_period_setting",
    "anderson_schedule",
    "weighted_norm",
]
