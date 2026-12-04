"""The residual norm that the collinear spin loops with one joined residual test (``PARSEC_SPIN_SRE_TEST``).

PARSEC 1.5 evaluates the weighted and plain SCF residual norms of each spin channel (``getsre.f90``: the weighted
one ``sqrt(h^3 sum rho_s R_s^2 / N_s)`` with the density and the electrons of the channel) and tests the larger of
the two (``maxval(elec_st%sre)``, ``parsec.F90:1958-1964``); the eigensolver tolerance of ``Dynamic_Diag_Tol`` takes
the smaller (``minval``, ``parsec.F90:1665-1675``).  The loop of :func:`parsec_python.SCF.spin_polarized.run_spin_scf`
does so.  Four loops of this package test instead one norm of the joined vector ``(V_up, V_down)`` with all the
electrons: the collinear k-point loop (:func:`parsec_python.SCF.kpoints.run_scf_kpoints_spin_polarized`, also the
1x1x1 run of a spin cell at the Gamma point on the reference command line),
:func:`parsec_python.SCF.spin_polarized.run_scf_spin_polarized` and the two self-consistent spin-orbit loops with
collinear spin (:mod:`parsec_python.SCF.self_consistent_soc_spin_polarized`,
:func:`parsec_python.SCF.kpoints_soc.run_self_consistent_soc_kpoints_spin_polarized`).  The joined weighted norm is
``sqrt((N_up w_up^2 + N_down w_down^2) / N)``, at most the larger channel's (up to ``sqrt(N / N_s)`` below it), and
the joined plain norm ``sqrt(p_up^2 + p_down^2)``, at least the larger channel's.

``PARSEC_SPIN_SRE_TEST`` (read through :func:`parsec_python.fortran_numerics.switch_value`):

* ``joined`` (the default): the one norm of the joined vector, as before, bit for bit;
* ``max``: PARSEC 1.5's test in those loops: the larger of the per-channel norms is tested, reported and fed to the
  later-SCF filter degree, and ``Dynamic_Diag_Tol`` takes the per-channel weighted norms (the smaller, as
  :func:`parsec_python.Eigensolvers.eigval.dynamic_diagonalization_tolerance` does).  The electrons of a channel are
  the integral of its density.  ``PARSEC_FORTRAN_NUMERICS=on`` gives ``max``.

A100, first runs, PBE, the 1x1x1 k-point loop of ferromagnetic cubes at the Gamma point at 1500 K (iterations
``joined`` -> ``max``): bcc Fe2 to 1e-6 Ry 24 -> 25 (energies 1e-10 Ry apart), fcc Ni4 57 -> 64 (5.5e-9), fcc Ni32
63 -> 66 (4.8e-7), bcc Fe16 to 2e-4 Ry 33 -> 44 (9.9e-6).  ``joined`` gives the energies and iterations of before to
the last digit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..Mixer import potential_residual_metrics, spin_potential_residual_metrics

SWITCH = "PARSEC_SPIN_SRE_TEST"
#: The value without the variable.
DEFAULT = "joined"


def spin_sre_test_setting() -> str:
    """``PARSEC_SPIN_SRE_TEST``: ``joined`` (the default) or ``max``; any other value is an error (module docstring)."""

    from ..fortran_numerics import switch_value

    value = switch_value(SWITCH, DEFAULT) or DEFAULT
    if value not in ("joined", "max"):
        raise ValueError(f"{SWITCH} must be joined or max, got {value!r}")
    return value


@dataclass(frozen=True)
class SpinLoopResidual:
    """The norms a joined spin loop tests: ``weighted`` and ``plain`` (Ry), ``residual`` the joined ``V_out - V_in``
    and ``tolerance_residuals`` the weighted norms ``Dynamic_Diag_Tol`` reads."""

    weighted: float
    plain: float
    residual: np.ndarray
    tolerance_residuals: tuple[float, ...]


def spin_loop_residual_metrics(
    input_combined: np.ndarray,
    output_combined: np.ndarray,
    density_combined: np.ndarray,
    volume_element: float,
    electron_count: float,
) -> SpinLoopResidual:
    """The norms of the joined channels ``(up, down)`` (each array the up half first) under ``PARSEC_SPIN_SRE_TEST``.

    ``joined``: :func:`parsec_python.Mixer.potential_residual_metrics` of the joined arrays, unchanged.  ``max``: the
    larger of the norms of :func:`parsec_python.Mixer.spin_potential_residual_metrics` with the electrons of each
    channel from its density.
    """

    joined = potential_residual_metrics(
        input_combined, output_combined, density_combined, volume_element, electron_count
    )
    if spin_sre_test_setting() == "joined":
        return SpinLoopResidual(joined.weighted, joined.plain, joined.residual, (joined.weighted,))
    half = int(np.asarray(input_combined).shape[0]) // 2
    densities = (np.asarray(density_combined[:half]), np.asarray(density_combined[half:]))
    per_channel = spin_potential_residual_metrics(
        (input_combined[:half], input_combined[half:]),
        (output_combined[:half], output_combined[half:]),
        densities,
        volume_element,
        tuple(float(volume_element * np.sum(values)) for values in densities),
    )
    return SpinLoopResidual(
        per_channel.weighted, per_channel.plain, joined.residual, tuple(per_channel.weighted_by_spin)
    )


__all__ = ["SpinLoopResidual", "spin_loop_residual_metrics", "spin_sre_test_setting"]
