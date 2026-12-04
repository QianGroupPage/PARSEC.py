"""The density of states at the Fermi level of a state, measured from its own levels.

Two measures, both per cell in states/Ry with the spin degeneracy and the k-point weights of every loop included
(the ratio ``N_e / sum_i c_i f_i`` of the electron count to the occupation sum carries them, so a caller hands the
pooled levels of its loop and their count weights ``c_i`` as they are: k-point weights, the partners of a weighted
sector state, or none):

* at the SCF's own smearing, ``D_T = N_e sum_i c_i f_i (1 - f_i)/kT / sum_i c_i f_i``: the long-wavelength limit
  ``-chi0(G -> 0)`` of the intraband response of the state at its temperature.  It is about 0 for a gap wide against
  ``kT`` and for a Gamma-point cell whose Fermi level lies between two shells of levels, and noisy where a few levels
  of a coarse mesh sit at the Fermi level;
* the mean over the window ``w`` below the Fermi level, ``D_M = N_e sum_i c_i (f(e_i; mu) - f(e_i; mu - w))/w /
  sum_i c_i f_i`` (``w`` = :data:`MATERIAL_WINDOW_RY`, at most 0.8 of the occupied band width): the material's density
  of states near the Fermi level, smooth over the discrete levels of a cell or a mesh, from the occupied levels only.
  An eigensolver holds few levels above the Fermi level, so a smearing that reaches far above it (the width ``max(kT,
  min(100 kT, 0.2 Ry))`` of DFTK's LDOS model) weighs a truncated spectrum: bcc Na128 at the Gamma point at 500 K with
  5.6 mRy of levels above the Fermi level gives 1.0 state/Ry per atom at that width, 5.8 from the window, 6.3 for
  free electrons.

No occupied band, no material measure.  ``D_M`` averages over the occupied band, so its window is capped by the band's
own width; where that cap falls inside the smearing (``0.8 (mu - e_min) <= 4 kT``, the width of the Fermi function,
whose weight of one level the thermal measure peaks at ``1/(4 kT)``) the state has no occupied band to average over
and the window is 0: the measure would be the thermal one again, and the thermal one of a single level at the Fermi
level is ``1/(2 kT)``, a number of the smearing and not of a spectrum.  That is the Gamma point of a half-filled band
(one atom in a cell, one level at the Fermi level carrying its fractional electron, the next level far above): the
levels of such a state do not resolve a Fermi surface, and no density of states can be read from them.  A window of 0
makes :func:`level_weights` return no weights and both measures of :func:`fermi_level_dos` over it 0.

Fermi-Dirac occupations here are exactly 0 and 1 beyond 36.7 kT, as those of the SCF.  The class of a state by its
partly filled levels is :mod:`parsec_python.Occupations.electronic_class`; these are the numbers of its screening.
"""

from __future__ import annotations

import numpy as np

#: The window (Ry) below the Fermi level over which the material's density of states is averaged.
MATERIAL_WINDOW_RY = 0.1
#: The width of the Fermi function in units of ``kT``: the weight ``f (1 - f)/kT`` of one level in the thermal measure
#: peaks at ``1/(4 kT)``, so a window of ``4 kT`` reproduces that measure and a narrower one measures the smearing
#: rather than the spectrum (module docstring).
SMEARING_WIDTHS_KT = 4.0
_FERMI_CUTOFF = 36.7


def fermi_function(values, level: float, thermal: float) -> np.ndarray:
    """Fermi-Dirac occupations in [0, 1] at ``level`` and ``kT = thermal`` (Ry), exactly 0 and 1 beyond 36.7 kT."""

    scaled = (np.asarray(values, dtype=np.float64) - float(level)) / float(thermal)
    result = np.empty_like(scaled)
    result[scaled >= _FERMI_CUTOFF] = 0.0
    result[scaled <= -_FERMI_CUTOFF] = 1.0
    middle = np.abs(scaled) < _FERMI_CUTOFF
    result[middle] = 1.0 / (np.exp(scaled[middle]) + 1.0)
    return result


def material_window(eigenvalues, fermi_level: float, thermal: float) -> float:
    """The window ``w`` (Ry) of the material's density of states below the Fermi level: :data:`MATERIAL_WINDOW_RY`, at
    most 0.8 of the occupied band width; 0 where that width leaves the window inside the smearing
    (:data:`SMEARING_WIDTHS_KT` ``kT``), which is a state with no occupied band to average over (module
    docstring)."""

    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    span = float(fermi_level) - float(values.min()) if values.size else 0.0
    window = min(MATERIAL_WINDOW_RY, 0.8 * span)
    return window if window > SMEARING_WIDTHS_KT * float(thermal) else 0.0


def level_weights(eigenvalues, fermi_level: float, thermal: float, window: float | None = None):
    """The weights (1/Ry) of every level in the density of states: ``f (1 - f)/kT`` at the Fermi level
    (``window=None``), or ``(f(e; mu) - f(e; mu - w))/w``, the mean over the window ``w`` below the Fermi level;
    ``None`` without a smeared Fermi level (``kT`` 0, no finite Fermi level, no levels) and for a window that is not
    positive (:func:`material_window` of a state with no occupied band)."""

    if not thermal > 0.0 or not np.isfinite(fermi_level):
        return None
    if window is not None and not float(window) > 0.0:
        return None
    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return None
    occupations = fermi_function(values, fermi_level, thermal)
    if window is None:
        return occupations * (1.0 - occupations) / float(thermal)
    return (occupations - fermi_function(values, float(fermi_level) - float(window), thermal)) / float(window)


def fermi_level_dos(eigenvalues, fermi_level: float, thermal: float, electrons: float, count_weights=None,
                    window: float | None = None) -> float:
    """States/Ry per cell at the Fermi level, ``N_e sum c g / sum c f`` with the weights ``g`` of
    :func:`level_weights` (``window=None``: ``D_T``; ``w``: ``D_M`` over the window ``w``) and the occupations ``f``
    at ``kT`` (module docstring); 0 without a smeared Fermi level and over a window that is not positive."""

    weights = level_weights(eigenvalues, fermi_level, thermal, window)
    if weights is None:
        return 0.0
    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    counts = np.ones_like(values) if count_weights is None else np.asarray(count_weights, dtype=np.float64).reshape(-1)
    occupied = float(np.dot(counts, fermi_function(values, fermi_level, thermal)))
    if not occupied > 0.0:
        return 0.0
    return float(electrons) * float(np.dot(counts, weights)) / occupied


def material_dos(eigenvalues, fermi_level: float, thermal: float, electrons: float, count_weights=None) -> float:
    """``D_M``: :func:`fermi_level_dos` over the window of :func:`material_window`; 0 without levels or a finite
    Fermi level, and where the state has no occupied band to average over (no window)."""

    if not np.size(eigenvalues) or not np.isfinite(fermi_level):
        return 0.0
    window = material_window(eigenvalues, fermi_level, thermal)
    return fermi_level_dos(eigenvalues, fermi_level, thermal, electrons, count_weights, window=window)


__all__ = [
    "MATERIAL_WINDOW_RY",
    "SMEARING_WIDTHS_KT",
    "fermi_function",
    "fermi_level_dos",
    "level_weights",
    "material_dos",
    "material_window",
]
