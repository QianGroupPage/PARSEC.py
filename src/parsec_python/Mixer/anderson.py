"""PARSEC-style effective-potential residuals and Anderson mixing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import MixingSettings
from .anderson_schedule import anderson_schedule, weighted_norm

#: ``twomach_eps`` of PARSEC 1.5 (``math/const.F90:32``): the electrons below
#: which ``getsre.f90`` takes a spin channel for empty.
EMPTY_CHANNEL_ELECTRONS = 4.440892098500626161694526672363e-16


def _weighted_norm(vector: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Return the norm used by the corresponding Anderson least-squares metric."""
    if weights is None:
        return float(np.linalg.norm(vector))
    return float(np.sqrt(np.dot(vector, weights * vector)))


def safeguard_anderson_candidate(
    input_potential: np.ndarray,
    residual: np.ndarray,
    candidate: np.ndarray,
    settings: MixingSettings,
    *,
    previous_residual_norm: float | None,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool, bool]:
    """Apply a fixed-point-preserving trust region to an Anderson proposal.

    A sudden residual growth discards stale history and takes one damped
    linear-mixing step.  Otherwise, only an Anderson displacement much larger
    than the matching linear step is clipped.  The operations change the path
    to self-consistency, never the Kohn--Sham fixed point.
    """
    residual_norm = _weighted_norm(residual, weights)
    reset_history = bool(
        previous_residual_norm is not None
        and residual_norm > settings.growth_trigger * previous_residual_norm
    )
    if reset_history:
        candidate = (
            input_potential
            + settings.parameter * settings.backoff * residual
        )

    step = candidate - input_potential
    maximum_step_norm = settings.step_limit * settings.parameter * residual_norm
    step_norm = _weighted_norm(step, weights)
    clipped = bool(step_norm > maximum_step_norm > 0.0)
    if clipped:
        candidate = input_potential + step * (maximum_step_norm / step_norm)
    return candidate, residual_norm, reset_history, clipped


@dataclass(frozen=True)
class ResidualMetrics:
    weighted: float
    plain: float
    residual: np.ndarray


def potential_residual_metrics(
    input_potential: np.ndarray,
    output_potential: np.ndarray,
    density: np.ndarray,
    volume_element: float,
    electron_count: float,
) -> ResidualMetrics:
    """Evaluate PARSEC's weighted and plain SCF residual norms."""
    input_potential = np.asarray(input_potential, dtype=float)
    output_potential = np.asarray(output_potential, dtype=float)
    density = np.asarray(density, dtype=float)
    if input_potential.shape != output_potential.shape or density.shape != input_potential.shape:
        raise ValueError("potential and density arrays must have identical shapes")
    if electron_count <= 0 or volume_element <= 0:
        raise ValueError("electron count and volume element must be positive")
    residual = output_potential - input_potential
    plain = float(np.sqrt(volume_element * np.dot(residual, residual)))
    weighted = float(
        np.sqrt(
            volume_element
            * np.dot(density, residual * residual)
            / electron_count
        )
    )
    return ResidualMetrics(weighted=weighted, plain=plain, residual=residual)


@dataclass(frozen=True)
class SpinResidualMetrics:
    """SCF residual norms of the two spin channels, up first.

    PARSEC tests the larger of the two channels (``maxval`` in
    ``parsec.F90``); ``weighted`` and ``plain`` are those maxima.
    """

    weighted_by_spin: tuple[float, float]
    plain_by_spin: tuple[float, float]

    @property
    def weighted(self) -> float:
        return max(self.weighted_by_spin)

    @property
    def plain(self) -> float:
        return max(self.plain_by_spin)


def spin_potential_residual_metrics(
    input_potentials: tuple[np.ndarray, np.ndarray],
    output_potentials: tuple[np.ndarray, np.ndarray],
    densities: tuple[np.ndarray, np.ndarray],
    volume_element: float,
    electrons: tuple[float, float],
) -> SpinResidualMetrics:
    """Evaluate PARSEC's residual norms for each spin channel (``getsre.f90``).

    With ``R_s = V_out,s - V_in,s`` the plain norm of a channel is
    ``sqrt(h^3 sum R_s^2)`` and the weighted one
    ``sqrt(h^3 sum rho_s R_s^2 / N_s)``, with the density and the electrons
    ``N_s`` of that channel.  A channel without electrons
    (``N_s < 2 eps``) has both norms zero, as in PARSEC 1.5
    (``scf/getsre.f90:87-97``; the previous tree zeroed only the weighted
    norm, and only for ``N_s == 0``), so that an empty channel does not hold
    up ``Use_Plain_SRE``.
    """

    if volume_element <= 0:
        raise ValueError("volume element must be positive")
    weighted: list[float] = []
    plain: list[float] = []
    for input_potential, output_potential, density, count in zip(
        input_potentials, output_potentials, densities, electrons
    ):
        input_potential = np.asarray(input_potential, dtype=float)
        output_potential = np.asarray(output_potential, dtype=float)
        density = np.asarray(density, dtype=float)
        if (
            input_potential.shape != output_potential.shape
            or density.shape != input_potential.shape
        ):
            raise ValueError("potential and density arrays must have identical shapes")
        residual = output_potential - input_potential
        if count < EMPTY_CHANNEL_ELECTRONS:
            # getsre.f90 of PARSEC 1.5: "recognized empty spin channel".
            plain.append(0.0)
            weighted.append(0.0)
            continue
        plain.append(float(np.sqrt(volume_element * np.dot(residual, residual))))
        weighted.append(
            float(
                np.sqrt(
                    volume_element * np.dot(density, residual * residual) / count
                )
            )
        )
    return SpinResidualMetrics(
        weighted_by_spin=(weighted[0], weighted[1]),
        plain_by_spin=(plain[0], plain[1]),
    )


@dataclass
class AndersonMixer:
    """Potential mixer matching ``anderson.f90`` for a scalar calculation."""

    settings: MixingSettings = field(default_factory=MixingSettings)
    _inputs: list[np.ndarray] = field(default_factory=list, init=False)
    _residuals: list[np.ndarray] = field(default_factory=list, init=False)
    _calls: int = field(default=0, init=False)
    _previous_residual_norm: float | None = field(default=None, init=False)
    safeguard_resets: int = field(default=0, init=False)
    safeguard_clips: int = field(default=0, init=False)

    def _clear_history(self) -> None:
        self._inputs.clear()
        self._residuals.clear()

    def reset(self) -> None:
        self._clear_history()
        self._calls = 0
        self._previous_residual_norm = None
        self.safeguard_resets = 0
        self.safeguard_clips = 0

    def mix(
        self,
        input_potential: np.ndarray,
        output_potential: np.ndarray,
        *,
        iteration: int | None = None,
    ) -> np.ndarray:
        input_potential = np.asarray(input_potential, dtype=float)
        output_potential = np.asarray(output_potential, dtype=float)
        if (
            input_potential.ndim != 1
            or input_potential.shape != output_potential.shape
        ):
            raise ValueError(
                "input and output potentials must be identical one-dimensional vectors"
            )

        if iteration is None:
            iteration = self._calls + 1
        if iteration < 1:
            raise ValueError("SCF iteration numbers start at one")
        # PARSEC_ANDERSON_PERIOD / PARSEC_ANDERSON_DEPTH (Mixer/anderson_schedule.py); off: anderson.f90
        schedule = anderson_schedule()
        if schedule.clears(iteration, self.settings.restart):
            self._clear_history()

        residual = output_potential - input_potential
        previous_inputs = self._inputs[-self.settings.memory :]
        previous_residuals = self._residuals[-self.settings.memory :]
        if schedule.adaptive and self._residuals:
            count = schedule.window(
                [weighted_norm(previous) for previous in self._residuals],
                weighted_norm(residual),
                self.settings.memory,
            )
            previous_inputs = self._inputs[len(self._inputs) - count :] if count else []
            previous_residuals = self._residuals[len(self._residuals) - count :] if count else []
        if not previous_residuals or not schedule.extrapolates(iteration):
            mixed = input_potential + self.settings.parameter * residual
        else:
            residual_differences = np.column_stack(
                [residual - previous for previous in previous_residuals]
            )
            gram = residual_differences.T @ residual_differences
            rhs = residual_differences.T @ residual
            drop = schedule.conditioned(gram, rhs)
            if drop:
                gram, rhs = gram[drop:, drop:], rhs[drop:]
                previous_inputs, previous_residuals = previous_inputs[drop:], previous_residuals[drop:]
            if self.settings.regularization:
                scale = max(float(np.trace(gram)) / max(gram.shape[0], 1), 1.0)
                gram = gram + self.settings.regularization * scale * np.eye(gram.shape[0])
            try:
                coefficients = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]

            average_input = input_potential.copy()
            average_residual = residual.copy()
            for coefficient, previous_input, previous_residual in zip(
                coefficients, previous_inputs, previous_residuals
            ):
                average_input += coefficient * (previous_input - input_potential)
                average_residual += coefficient * (previous_residual - residual)
            mixed = average_input + self.settings.parameter * average_residual

        if self.settings.safeguard:
            mixed, residual_norm, reset_history, clipped = (
                safeguard_anderson_candidate(
                    input_potential,
                    residual,
                    mixed,
                    self.settings,
                    previous_residual_norm=self._previous_residual_norm,
                )
            )
            if reset_history:
                self._clear_history()
                self.safeguard_resets += 1
            if clipped:
                self.safeguard_clips += 1
            self._previous_residual_norm = residual_norm

        self._inputs.append(input_potential.copy())
        self._residuals.append(residual.copy())
        if len(self._inputs) > schedule.capacity(self.settings.memory):
            self._inputs.pop(0)
            self._residuals.pop(0)
        self._calls = iteration
        return mixed


__all__ = [
    "AndersonMixer",
    "ResidualMetrics",
    "SpinResidualMetrics",
    "potential_residual_metrics",
    "safeguard_anderson_candidate",
    "spin_potential_residual_metrics",
]
