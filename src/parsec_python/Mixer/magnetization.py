"""A mixing parameter of the magnetization of its own (``PARSEC_MAGNETIZATION_MIXING``) and of the rotation of a
non-collinear magnetization (``PARSEC_MAGNETIZATION_ROTATION_MIXING``).

PARSEC mixes the potentials of the two spin channels as one vector with one ``Mixing_Param`` (``spinmix``).  In the
variables ``(V_up + V_down)/2`` and ``(V_up - V_down)/2`` the step of the mixer acts on the response of the charge,
which the Hartree kernel makes stiff, and on the response of the magnetization, which only the exchange-correlation
kernel couples and which is soft near a magnetic instability: there a step of the same size converges slowly.  Several
codes give the magnetization a parameter of its own (VASP's ``AMIX_MAG``, 4 x ``AMIX`` by default; GPAW's ``MixerDif``,
``beta_m``; SPARC's ``MIXING_PARAMETER_MAG``).

Here the residual ``R = V_out - V_in`` of the joined channels is split into its charge part ``(R_up + R_down)/2`` and
its magnetization part ``(R_up - R_down)/2``, and the mixer of ``Mixing_Method`` is given ``V_in + S R`` in place of
``V_out``, with ``S`` the identity on the charge part and ``s`` (the value of the switch) on the magnetization part:
the residual of the preconditioned fixed-point problem ``S (V_out[V] - V) = 0``.  ``S`` is invertible (``s > 0``), so
the fixed point is that of the loop without it, and the stop test still reads ``V_out - V_in``.  For the Anderson mixer
the step is ``alpha`` times the averaged ``S R``: a magnetization parameter ``s * Mixing_Param`` (the history least
squares weigh the magnetization part by ``s^2``).  The same holds for the Broyden and multisecant mixers, whose
inverse Jacobian then starts at ``alpha S``.

A non-collinear loop mixes the potential ``V`` and the exchange-correlation field ``B`` (three components per point).
``PARSEC_MAGNETIZATION_MIXING`` scales the residual of ``B``; ``PARSEC_MAGNETIZATION_ROTATION_MIXING`` scales its part
perpendicular to the input field at each point (the rotation of the moments, the soft mode of a canted or frustrated
state) by its own value, and the parallel part by the first switch's (1 where that is off).  At points where the input
field is below :data:`DIRECTION_FLOOR` of its largest value the whole residual counts as parallel.  This ``S`` depends
on the input field; it is invertible at every input, so the fixed point is unchanged.

Values: ``off`` (the default: the mixer of PARSEC 1.5) or a positive number, the ratio of the magnetization (rotation)
parameter to ``Mixing_Param``.

``PARSEC_MIXING_STALL`` decides when the scaling starts:

* ``off`` (the default): from the first iteration where one of the two switches is set; nothing otherwise.
* ``magnetization``: only after the loop stalls, that is goes :data:`STALL_WINDOW` iterations without halving the norm
  of its residual at the last reset (the anchor: the first residual, then each halving); from then on to its end with
  the ratio of ``PARSEC_MAGNETIZATION_MIXING`` (:data:`STALL_RATIO` where that is off) and the rotation ratio where it
  is set, the history of the mixer starting anew (its next iteration is numbered 1, which clears the history of every
  mixer of ``Mixing_Method``), and a NOTE in the iteration record of the switch.  A loop that halves its residual
  within every window runs bit for bit as under ``off``.  A reset of the mixer by the loop after the switch (the late
  spin-flip route, ``PARSEC_STATES_CLOSE_MULTIPLET``) keeps the scaling and numbers the mixer anew; one before it
  starts the watch anew.  A loop that continues with the mixer of another (an ionic step, the inner loops of a Fock
  loop that carry it), whose iterations start again at 1, starts the watch anew.  The norm is the plain norm of the
  mixer's vector (the orbit multiplicities as weights in a wedge).
* ``broyden`` (:mod:`.stall_broyden`): no scaling (neither switch may be set); from the same stall on, the generalized
  Broyden mixer of the loop's settings takes the steps.

Why all three are opt-in (A100, first runs, 2026-11-28; numbers in the switch table of ``acceleration/README.md``): a
ratio of 4 converges B2 next to an Au atom with spin-orbit coupling, where no frame converged, and shortens several
magnetic loops in the same state, but a magnetic loop can end in another state (fcc Ni4 lower, a bcc Fe2 cube higher)
or not converge where ``off`` does (antiferromagnetic CoO8), after a stall too.

The three switches are read through :func:`parsec_python.fortran_numerics.switch_value` and validated before the SCF.
Loops without two channels or a field (unpolarized, spin-orbit without spin) are unchanged; so are a meta-GGA spin
loop (which joins ``vtau`` to the vector) and the inner loops of a Fock loop that carry the mixer of the loop before
(``Exx_Mixer_History: carry``, :mod:`parsec_python.Mixer.carried`), which keep their mixers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

SWITCH = "PARSEC_MAGNETIZATION_MIXING"
ROTATION_SWITCH = "PARSEC_MAGNETIZATION_ROTATION_MIXING"
STALL_SWITCH = "PARSEC_MIXING_STALL"
DEFAULT = "off"
#: Iterations without halving the anchor residual after which ``PARSEC_MIXING_STALL=magnetization`` starts the scaling.
STALL_WINDOW = 10
#: The factor a residual must reach below the anchor to count as progress (and to become the new anchor).
STALL_PROGRESS = 0.5
#: The ratio of the magnetization parameter after a stall where ``PARSEC_MAGNETIZATION_MIXING`` is off (VASP's
#: default ``AMIX_MAG`` / ``AMIX``).
STALL_RATIO = 4.0
#: Points whose input field is below this fraction of the largest take the whole residual of the field as parallel.
DIRECTION_FLOOR = 1.0e-8


def _ratio(name: str) -> float | None:
    from ..fortran_numerics import switch_value

    value = switch_value(name, DEFAULT) or DEFAULT
    if value == "off":
        return None
    try:
        ratio = float(value)
    except ValueError:
        ratio = float("nan")
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"{name} must be off or a positive number, got {value!r}")
    return ratio


def magnetization_mixing_setting() -> float | None:
    """``PARSEC_MAGNETIZATION_MIXING``: ``None`` (off) or the ratio of the magnetization parameter to
    ``Mixing_Param``."""

    return _ratio(SWITCH)


def rotation_mixing_setting() -> float | None:
    """``PARSEC_MAGNETIZATION_ROTATION_MIXING``: ``None`` (off) or the ratio of the rotation parameter of a
    non-collinear field to ``Mixing_Param``."""

    return _ratio(ROTATION_SWITCH)


def mixing_stall_setting() -> str:
    """``PARSEC_MIXING_STALL``: ``off``, ``magnetization`` or ``broyden`` (:mod:`.stall_broyden`, which takes
    neither magnetization switch); any other value or combination is an error."""

    from ..fortran_numerics import switch_value

    value = switch_value(STALL_SWITCH, DEFAULT) or DEFAULT
    if value not in ("off", "magnetization", "broyden"):
        raise ValueError(f"{STALL_SWITCH} must be off, magnetization or broyden, got {value!r}")
    if value == "broyden" and (magnetization_mixing_setting() is not None or rotation_mixing_setting() is not None):
        raise ValueError(f"{STALL_SWITCH}=broyden does not combine with {SWITCH} or {ROTATION_SWITCH}")
    return value


def _weights_of(mixer, size: int):
    """The orbit multiplicities of the reducer of a wedge mixer (followed through wrappers), else ``None``."""

    current = mixer
    for _ in range(8):
        reducer = getattr(current, "reducer", None)
        weights = getattr(reducer, "weights", None) if reducer is not None else None
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            return weights if weights.shape == (size,) else None
        current = getattr(current, "inner", None) or getattr(current, "mixer", None)
        if current is None:
            return None
    return None


@dataclass
class MagnetizationMixer:
    """A mixer that is given ``V_in + S (V_out - V_in)`` (module docstring).

    ``points`` is ``None`` for the joined spin channels (two halves, up first) or the number of points of a
    non-collinear loop's vector ``[V, B_x, B_y, B_z]``.  ``after_stall``: the scaling starts after a stall
    (``PARSEC_MIXING_STALL=magnetization``); ``switched_at`` is then the iteration it started (``None`` before).
    """

    inner: object
    ratio: float | None
    rotation: float | None = None
    points: int | None = None
    after_stall: bool = False
    switched_at: int | None = field(default=None, init=False)
    _anchor: float = field(default=math.inf, init=False, repr=False)
    _since: int = field(default=0, init=False, repr=False)
    _offset: int = field(default=0, init=False, repr=False)
    _last: int = field(default=0, init=False, repr=False)
    _weights: object = field(default=False, init=False, repr=False)
    _note: tuple = field(default=(), init=False, repr=False)

    def _watch_anew(self) -> None:
        self.switched_at = None
        self._anchor = math.inf
        self._since = 0
        self._offset = 0

    def scaled_residual(self, input_values: np.ndarray, residual: np.ndarray) -> np.ndarray:
        if self.points is None:
            half = residual.size // 2
            if residual.size != 2 * half:
                raise ValueError("the joined spin channels must be two halves of equal size")
            up, down = residual[:half], residual[half:]
            charge = 0.5 * (up + down)
            magnetization = (0.5 * float(self.ratio)) * (up - down)
            return np.concatenate((charge + magnetization, charge - magnetization))
        n = int(self.points)
        if residual.size != 4 * n:
            raise ValueError("a non-collinear vector holds V and three field components per point")
        field_residual = residual[n:].reshape(3, n)
        parallel_ratio = 1.0 if self.ratio is None else float(self.ratio)
        if self.rotation is None:
            scaled = parallel_ratio * field_residual
        else:
            given = input_values[n:].reshape(3, n)
            size = np.sqrt(np.sum(given * given, axis=0))
            floor = DIRECTION_FLOOR * float(np.max(size)) if size.size else 0.0
            directed = size > floor
            unit = np.zeros_like(given)
            unit[:, directed] = given[:, directed] / size[directed]
            along = np.sum(unit * field_residual, axis=0)
            parallel = unit * along
            perpendicular = field_residual - parallel
            perpendicular[:, ~directed] = 0.0
            parallel[:, ~directed] = field_residual[:, ~directed]
            scaled = parallel_ratio * parallel + float(self.rotation) * perpendicular
        return np.concatenate((residual[:n], scaled.reshape(-1)))

    def mix(self, input_potential, output_potential, *, iteration: int | None = None):
        given = np.asarray(input_potential, dtype=np.float64)
        residual = np.asarray(output_potential, dtype=np.float64) - given
        if not self.after_stall:
            return self.inner.mix(
                input_potential, given + self.scaled_residual(given, residual), iteration=iteration
            )
        if iteration is None:
            iteration = self._last + 1
        if iteration <= self._last:
            # a new loop with a carried mixer
            self._watch_anew()
        self._last = int(iteration)
        if self.switched_at is None:
            if self._weights is False:
                self._weights = _weights_of(self.inner, given.size)
            weights = self._weights
            norm = float(np.sqrt(np.dot(residual, residual if weights is None else weights * residual)))
            if norm < STALL_PROGRESS * self._anchor:
                self._anchor = norm
                self._since = 0
            else:
                self._since += 1
            if self._since < STALL_WINDOW:
                return self.inner.mix(input_potential, output_potential, iteration=iteration)
            self.switched_at = int(iteration)
            self._offset = int(iteration) - 1
            parts = []
            if self.ratio is not None:
                parts.append(f"its magnetization part by {self.ratio:g}")
            if self.rotation is not None:
                parts.append(f"its part across the input field by {self.rotation:g}")
            self._note = (
                f" NOTE: from iteration {self.switched_at} on the mixer is given the residual with "
                + " and ".join(parts)
                + f" ({STALL_WINDOW} iterations without halving the residual; {STALL_SWITCH}=magnetization)",
            )
        return self.inner.mix(
            input_potential, given + self.scaled_residual(given, residual), iteration=int(iteration) - self._offset
        )

    def reset(self) -> None:
        self.inner.reset()
        if self.switched_at is None:
            self._watch_anew()
        else:
            # the scaling stays to the end of the loop; the next step of the inner mixer is its first
            self._offset = self._last

    def take_note(self) -> tuple[str, ...]:
        """The NOTE of the switch for the iteration record, once; empty otherwise."""

        note, self._note = self._note, ()
        return note

    def __getattr__(self, name):
        # names the wrapper lacks (settings, safeguard counters, set_weights, reducer of an inner mixer)
        if name == "inner" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)


def magnetization_mixer(mixer, *, channels: int = 1, points: int | None = None):
    """``mixer`` itself, or wrapped in :class:`MagnetizationMixer` where a switch asks for it: ``channels=2`` for the
    joined spin channels, ``points`` for a non-collinear vector of that many points.  Other loops keep their mixer."""

    ratio = magnetization_mixing_setting()
    rotation = rotation_mixing_setting() if points is not None else None
    stall = mixing_stall_setting()
    after_stall = stall == "magnetization"
    if points is None and channels != 2:
        return mixer
    if stall == "broyden":
        # PARSEC_MIXING_STALL=broyden (Mixer/stall_broyden.py)
        from .stall_broyden import StallBroydenMixer

        return StallBroydenMixer(mixer)
    if after_stall:
        if ratio is None and rotation is None:
            ratio = STALL_RATIO
    elif ratio is None and rotation is None:
        return mixer
    return MagnetizationMixer(mixer, ratio, rotation, None if points is None else int(points), after_stall)


__all__ = [
    "DIRECTION_FLOOR",
    "MagnetizationMixer",
    "ROTATION_SWITCH",
    "STALL_PROGRESS",
    "STALL_RATIO",
    "STALL_SWITCH",
    "STALL_WINDOW",
    "SWITCH",
    "magnetization_mixer",
    "mixing_stall_setting",
    "magnetization_mixing_setting",
    "rotation_mixing_setting",
]
