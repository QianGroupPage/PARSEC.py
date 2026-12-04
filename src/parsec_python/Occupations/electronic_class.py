"""The class of an electronic state, measured from its own occupations and levels: gapped or metallic, with the
numbers behind the verdict.

A state counts as metallic where a state of some channel is partly filled, ``tolerance <= f <= 1 - tolerance``
(``f`` per spin orbital, 0 to 1), and as gapped where every state is filled to 0 or 1 within ``tolerance``.  With
Fermi-Dirac occupations a level ``x kT`` from the Fermi level has ``min(f, 1 - f) ~ exp(-x)``: the default ``1e-6``
counts every level within 13.8 kT of it (``Grid.kpoints.HYBRID_WEDGE_FRACTIONAL_TOLERANCE``, the class of the
deferred hybrid wedge).  A metal's levels at the Fermi level are partly filled at any smearing unless its mesh puts
none within that window; an insulator is gapped where its gap exceeds about twice that window around a Fermi level
in the gap (0.17 Ry at 1000 K, 0.014 Ry at the default 80 K).  The verdict is the state's: a run that changes its
state (a magnetic order that opens a gap, a level pulled across the Fermi level) changes its class, so a caller
measures it on the state it acts on.

:func:`electronic_class` returns the verdict with its numbers (:class:`ElectronicClass`): per channel the partly
filled states, the largest ``min(f, 1 - f)``, the electrons per cell in partly filled states
(``sum_k w_k sum_n min(f, 1 - f)``), the highest filled and lowest empty level (``f >= 1/2`` and ``f < 1/2``) and the
gap between them; callers keep their own tolerance.  Units Ry.  Nothing here prints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The default tolerance of a partly filled state (the class of :data:`parsec_python.Grid.kpoints.HYBRID_WEDGE_FRACTIONAL_TOLERANCE`).
DEFAULT_TOLERANCE = 1.0e-6
#: kT per kelvin in Ry.
KELVIN_RY = 6.33327186e-06


@dataclass(frozen=True)
class ChannelNumbers:
    """The occupation numbers of one spin channel (or of the unpolarized orbitals) over the mesh."""

    partly_filled: int
    largest_fraction: float
    fractional_electrons: float
    highest_filled: float
    lowest_empty: float

    @property
    def gap(self) -> float:
        """The lowest empty minus the highest filled level (Ry; ``inf`` where one side holds no level)."""

        return float(self.lowest_empty - self.highest_filled)


@dataclass(frozen=True)
class ElectronicClass:
    """The verdict of :func:`electronic_class`: ``kind`` is ``"gapped"`` or ``"metallic"``."""

    kind: str
    tolerance: float
    channels: tuple
    kelvin: float | None = None
    electrons_per_state: float = 1.0

    @property
    def gapped(self) -> bool:
        return self.kind == "gapped"

    @property
    def partly_filled(self) -> int:
        return int(sum(channel.partly_filled for channel in self.channels))

    @property
    def largest_fraction(self) -> float:
        return float(max((channel.largest_fraction for channel in self.channels), default=0.0))

    @property
    def fractional_electrons(self) -> float:
        """Electrons per cell in partly filled states, ``sum_k w_k sum_n min(f, 1 - f)`` times the electrons a
        state holds (2 without spin), summed over the channels."""

        return float(self.electrons_per_state * sum(channel.fractional_electrons for channel in self.channels))

    @property
    def gap(self) -> float:
        """The lowest empty level of any channel minus the highest filled level of any channel (Ry)."""

        lowest = min((channel.lowest_empty for channel in self.channels), default=float("inf"))
        highest = max((channel.highest_filled for channel in self.channels), default=float("-inf"))
        return float(lowest - highest)

    def describe(self) -> str:
        """One line: the verdict and its numbers."""

        gap = self.gap
        if np.isfinite(gap):
            smearing = (
                f" = {gap / (KELVIN_RY * self.kelvin):.1f} kT"
                if self.kelvin is not None and self.kelvin > 0.0
                else ""
            )
            gap_text = f"gap {gap:.4e} Ry{smearing}"
        else:
            gap_text = "no gap measured"
        if self.gapped:
            return f"gapped (no state with {self.tolerance:g} <= f <= 1 - {self.tolerance:g}; {gap_text})"
        return (
            f"metallic ({self.partly_filled} partly filled states with {self.tolerance:g} <= f <= 1 - "
            f"{self.tolerance:g}, {self.fractional_electrons:.3e} electrons per cell in partly filled states, largest "
            f"min(f, 1 - f) {self.largest_fraction:.3e})"
        )


def _channel(values, levels, weights, tolerance: float) -> ChannelNumbers:
    f = np.asarray(values, dtype=np.float64).reshape(-1)
    if not f.size:
        return ChannelNumbers(0, 0.0, 0.0, float("-inf"), float("inf"))
    fraction = np.minimum(f, 1.0 - f)
    partly = int(np.count_nonzero((f >= tolerance) & (f <= 1.0 - tolerance)))
    largest = max(float(np.max(fraction)), 0.0)
    if weights is None:
        each = np.ones(f.size)
    else:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if f.size % weights.size:
            raise ValueError("the occupations of a channel do not split evenly over the k-points")
        each = np.repeat(weights, f.size // weights.size)
    fractional = float(np.dot(each, np.clip(fraction, 0.0, None)))
    highest, lowest = float("-inf"), float("inf")
    if levels is not None:
        e = np.asarray(levels, dtype=np.float64).reshape(-1)
        if e.size != f.size:
            raise ValueError("levels and occupations differ in length")
        filled = e[f >= 0.5]
        empty = e[f < 0.5]
        highest = float(np.max(filled)) if filled.size else float("-inf")
        lowest = float(np.min(empty)) if empty.size else float("inf")
    return ChannelNumbers(partly, largest, fractional, highest, lowest)


def electronic_class(
    occupations,
    eigenvalues=None,
    k_weights=None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    kelvin: float | None = None,
    electrons_per_state: float = 1.0,
) -> ElectronicClass:
    """The :class:`ElectronicClass` of a state.

    ``occupations``: one array per spin channel (a sequence), or one array; each pooled over the k-points (k-major)
    with values per spin orbital in ``[0, 1]``.  ``eigenvalues`` the levels in the same layout (``None``: no gap).
    ``k_weights`` the weights of the k-points (``None``: every listed state weighs 1).  ``tolerance`` the bound of a
    partly filled state, between 0 and 1/2; ``kelvin`` the Fermi temperature (for the gap in kT only);
    ``electrons_per_state`` what one listed state holds (2 for unpolarized orbitals)."""

    tolerance = float(tolerance)
    if not 0.0 < tolerance < 0.5:
        raise ValueError("the tolerance of a partly filled state must lie between 0 and 1/2")
    if isinstance(occupations, np.ndarray):
        occupations = [occupations]
        eigenvalues = None if eigenvalues is None else [eigenvalues]
    occupations = list(occupations)
    levels = [None] * len(occupations) if eigenvalues is None else list(eigenvalues)
    if len(levels) != len(occupations):
        raise ValueError("one array of levels per channel of occupations")
    channels = tuple(_channel(values, level, k_weights, tolerance) for values, level in zip(occupations, levels))
    kind = "metallic" if any(channel.partly_filled for channel in channels) else "gapped"
    return ElectronicClass(kind, tolerance, channels, None if kelvin is None else float(kelvin),
                           float(electrons_per_state))


def result_class(result, *, tolerance: float = DEFAULT_TOLERANCE, kelvin: float | None = None) -> ElectronicClass:
    """:func:`electronic_class` of a result of an SCF loop (:class:`parsec_python.models.SinglePointResult` or
    :class:`parsec_python.models.SpinPolarizedSinglePointResult`; pooled levels of a k-point run with its
    ``k_weights``)."""

    weights = getattr(result, "k_weights", None)
    if hasattr(result, "occupations_up"):
        return electronic_class(
            [result.occupations_up, result.occupations_down],
            [result.eigenvalues_up, result.eigenvalues_down],
            weights,
            tolerance=tolerance,
            kelvin=kelvin,
            electrons_per_state=1.0,
        )
    return electronic_class(
        [result.occupations], [result.eigenvalues], weights, tolerance=tolerance, kelvin=kelvin,
        electrons_per_state=2.0,
    )


__all__ = [
    "DEFAULT_TOLERANCE",
    "ChannelNumbers",
    "ElectronicClass",
    "electronic_class",
    "result_class",
]
