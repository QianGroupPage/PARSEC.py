"""The generalized Broyden mixer from the iteration where an Anderson loop stalls (``PARSEC_MIXING_STALL=broyden``).

Spin loops whose levels at the Fermi level are a partly filled degenerate shell at a smearing far below the splitting
a broken symmetry gives it (an isolated Fe atom at 100 K, small transition-metal cells at the Gamma point alone) have
several self-consistent states close together and slow directions between them.  There PARSEC's Anderson mixer
(``anderson.f90``: the last ``Memory_Param`` pairs, cleared every ``Restart_Mixing`` iterations) can stay at a residual
floor for hundreds of iterations near a state that ``Mixing_Method: broyden`` (``genbro.f90``) converges from the
start: an Fe atom (PBE, 100 K, 1e-6 Ry) 389 iterations against none in 1000, fcc Ni4 at the Gamma point 437 against
none in 1000 (A100, first runs, 2026-11-28).  From the start, though, Broyden fails rock-salt CoO8 AFM, which Anderson
converges, and lengthens loops that Anderson converges quickly (an Fe2 dimer 21 -> 28, the Mn atom 24 -> 28
iterations); ``broyden`` therefore keeps Anderson where it makes progress and takes Broyden only where it does not:
at 1e-6 Ry the Fe atom in 320-392 iterations to the lowest of its states and Ni4 in 419-635, Ni4 at 2e-4 Ry in 73
instead of 235-244 and Fe16 with LDA+U there in 220-248 instead of 352-355 (repeats at 8 and 16 threads), the loops
that never stall bit for bit; at 2e-4 Ry the Fe atom only sits on a residual floor of 2e-4 to 1e-3 Ry, which it
crosses by chance.  It is opt-in: rock-salt CoO8 AFM (``off``: 85 iterations at 2e-4 Ry) and a bcc Fe2 cube at 100 K
(``off``: 220 at 1e-6 Ry) do not converge with it, and Fe16 with LDA+U at 1e-6 Ry takes longer or does not converge
(README switch table).

``broyden``: the loop's Anderson mixer runs bit for bit as under ``off`` while the norm of the mixer's residual
halves within every :data:`~parsec_python.Mixer.magnetization.STALL_WINDOW` iterations (the watch of
``PARSEC_MIXING_STALL=magnetization``: the anchor is the first residual, then each halving); from the iteration where
it goes that many without halving, to the loop's end, a generalized Broyden mixer of the same ``Mixing_Param``,
``Memory_Param`` and ``Restart_Mixing`` takes the steps, with a history of its own that starts at that iteration (its
next step is numbered 1), and the iteration record gets a NOTE.  On a symmetry wedge it takes the orbit multiplicities
as inner-product weights, as ``Mixing_Method: broyden`` does there.  A reset of the mixer by the loop after the switch
(the late spin-flip route, ``PARSEC_STATES_CLOSE_MULTIPLET``) keeps Broyden and numbers it anew; one before it starts
the watch anew; so does a loop that continues with the mixer of another (an ionic step), whose iterations start
again at 1.  The fixed point is that of the loop: only the path to it changes, in loops that stall.

Only where ``Mixing_Method`` is ``anderson`` without ``Mixing_Preconditioner`` (other mixers stay as they are, without
a switch), and on the vectors :func:`~.schemes.scheme_mixer` wraps: the joined channels of the spin loops and the
vector of a non-collinear loop.  Not reached: a meta-GGA spin loop, which builds its mixer through the meta-GGA's own
path (``SCF/meta_gga.py``, ``vtau`` joined to the vector).  After the switch the Broyden mixer keeps every pair since
its last restart (up to ``Restart_Mixing``), more vectors than Anderson's ``Memory_Param``.  It does not combine with
``PARSEC_MAGNETIZATION_MIXING`` or ``PARSEC_MAGNETIZATION_ROTATION_MIXING`` (refused before the SCF).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from .magnetization import STALL_PROGRESS, STALL_SWITCH, STALL_WINDOW, _weights_of

#: The value of ``PARSEC_MIXING_STALL`` this module serves.
VALUE = "broyden"


def _broyden_like(mixer):
    """A fresh generalized Broyden mixer for the vectors ``mixer`` mixes, with its settings (``Mixing_Param``,
    ``Memory_Param``, ``Restart_Mixing``) and, on a wedge, its orbit weights; ``None`` where ``mixer`` is not a plain
    Anderson mixer of the full grid or of a wedge."""

    from .anderson import AndersonMixer
    from .factory import make_mixer

    transparent = getattr(type(mixer), "transparent_inner", None)
    if transparent is not None:
        # the class rule of a 3-D cell (Mixer/metal_class.py): its plain mixer while it keeps no filter
        mixer = transparent(mixer)
        if mixer is None:
            return None
    settings = getattr(mixer, "settings", None)
    if settings is None or getattr(settings, "method", None) != "anderson":
        return None
    if getattr(settings, "preconditioner", "none") != "none" or getattr(mixer, "set_weights", None) is not None:
        return None
    broyden = replace(settings, method="broyden", regularization=0.0, safeguard=False)
    if type(mixer) is AndersonMixer:
        return make_mixer(broyden)
    reducer = getattr(mixer, "reducer", None)
    weights = getattr(reducer, "weights", None) if reducer is not None else None
    if type(mixer).__name__ == "SymmetryAndersonMixer" and weights is not None:
        from ..acceleration.SCF.symmetry_fields import SymmetryWeightedMixer

        return SymmetryWeightedMixer(reducer, make_mixer(broyden, weights=np.asarray(weights, dtype=np.float64)))
    return None


@dataclass
class StallBroydenMixer:
    """The loop's mixer ``inner`` until it stalls, then a generalized Broyden mixer (module docstring).

    ``switched_at`` is the iteration from which Broyden takes the steps (``None`` before); ``broyden`` that mixer.
    """

    inner: object
    switched_at: int | None = field(default=None, init=False)
    broyden: object = field(default=None, init=False)
    _anchor: float = field(default=math.inf, init=False, repr=False)
    _since: int = field(default=0, init=False, repr=False)
    _offset: int = field(default=0, init=False, repr=False)
    _last: int = field(default=0, init=False, repr=False)
    _weights: object = field(default=False, init=False, repr=False)
    _note: tuple = field(default=(), init=False, repr=False)
    _unsupported: bool = field(default=False, init=False, repr=False)

    def _watch_anew(self) -> None:
        self.switched_at = None
        self.broyden = None
        self._anchor = math.inf
        self._since = 0
        self._offset = 0

    def mix(self, input_potential, output_potential, *, iteration: int | None = None):
        if iteration is None:
            iteration = self._last + 1
        if iteration <= self._last:
            # a new loop with a carried mixer
            self._watch_anew()
        self._last = int(iteration)
        if self.switched_at is None:
            if not self._unsupported:
                given = np.asarray(input_potential, dtype=np.float64)
                residual = np.asarray(output_potential, dtype=np.float64) - given
                if self._weights is False:
                    self._weights = _weights_of(self.inner, given.size)
                weights = self._weights
                norm = float(np.sqrt(np.dot(residual, residual if weights is None else weights * residual)))
                if norm < STALL_PROGRESS * self._anchor:
                    self._anchor = norm
                    self._since = 0
                else:
                    self._since += 1
                if self._since >= STALL_WINDOW:
                    self.broyden = _broyden_like(self.inner)
                    transparent = getattr(type(self.inner), "transparent_inner", None)
                    if self.broyden is None:
                        self._unsupported = True
                        if transparent is not None and transparent(self.inner) is None:
                            # the class rule of a bulk cell keeps Kerker's filter (Mixer/metal_class.py)
                            self._note = (
                                f" NOTE: from iteration {int(iteration)} on the loop stalls ({STALL_WINDOW} iterations"
                                " without halving the residual), but the generalized Broyden mixer does not take the"
                                " steps while the class rule of the bulk cell filters the residual by Kerker's form"
                                f" ({STALL_SWITCH}={VALUE})",
                            )
                    else:
                        self.switched_at = int(iteration)
                        self._offset = int(iteration) - 1
                        self._note = (
                            f" NOTE: from iteration {self.switched_at} on the generalized Broyden mixer takes the steps"
                            f" ({STALL_WINDOW} iterations without halving the residual; {STALL_SWITCH}={VALUE})",
                        )
                        retire = getattr(type(self.inner), "retire", None)
                        if retire is not None:
                            # the class checks of the mixer it replaces end
                            retire(self.inner, "the generalized Broyden mixer takes the steps "
                                               f"({STALL_SWITCH}={VALUE})")
            if self.switched_at is None:
                return self.inner.mix(input_potential, output_potential, iteration=iteration)
        return self.broyden.mix(input_potential, output_potential, iteration=int(iteration) - self._offset)

    def reset(self) -> None:
        self.inner.reset()
        if self.switched_at is None:
            self._watch_anew()
        else:
            # Broyden stays to the end of the loop; its next step is its first
            self.broyden.reset()
            self._offset = self._last

    def take_note(self) -> tuple[str, ...]:
        """The NOTE of the switch for the iteration record, once; empty otherwise."""

        note, self._note = self._note, ()
        return note

    def __getattr__(self, name):
        # names the wrapper lacks (settings, safeguard counters, reducer of the inner mixer)
        if name == "inner" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)


__all__ = ["StallBroydenMixer", "VALUE"]
