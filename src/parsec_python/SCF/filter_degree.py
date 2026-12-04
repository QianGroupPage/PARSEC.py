"""The later-SCF Chebyshev degree of a loop near convergence, and its restoration where the loop stalls.

PARSEC lowers the polynomial degree of the later-SCF subspace filter by one per iteration, down to
``max(10, Chebyshev_Degree_Delta + 1)``, once the iteration is beyond ``Chebyshev_Degree_Decrease_After`` and the
weighted residual (the larger of the spin channels) is below ``Convergence_Criterion_Approach``
(:attr:`parsec_python.models.SCFSettings.approach_criterion`; ``parsec.F90`` l.1942-1952 of PARSEC 1.5).  The degree
is never raised again within the loop.  That saves Hamiltonian applications in a loop that goes on converging; in a
loop that does not, the filter one degree lower leaves the subspace of every step less converged, and the output
potential then depends on the subspaces of the steps before, not only on the input potential the mixer gave.
Anderson's secant step, which assumes the second, loses the slow directions of the residual (it needs residual
differences accurate to about ``alpha * delta`` of the residual along a direction whose fixed-point Jacobian is
``1 - delta``, a few per cent for such a direction).

``PARSEC_FILTER_DEGREE_STALL``:

* ``off`` (the default): the degree stays lowered, as in PARSEC 1.5.
* ``auto`` (opt-in): once the loop has lowered the degree, a loop that goes :data:`STALL_WINDOW` iterations without
  halving (:data:`STALL_PROGRESS`) the residual at the last reset (the anchor: the residual of the first drop, then of
  each halving), while the smallest residual since the drop is still in the decade below the approach criterion (at
  least :data:`STALL_DECADE` times it, where the degree is lowered), takes the starting degree back, keeps it to its
  end and prints a NOTE in its next iteration record (every loop that lowers the degree; no NOTE where PARSEC's
  spectral-width floor of the last SUBSPACE pass already kept the lowered degree at the restored one, so that the
  restoration changes nothing).  A loop that halves its residual within every window never meets the test and runs
  bit for bit as under ``off``; a loop that converges more slowly than that does meet it, and its path changes.

The degree is that of the SUBSPACE steps that follow the first solve of CHEBFF and CHEBDAV alike (and of ARPACK and
DIAGLA under ``Chebyshev_Filtering``).

Why ``auto`` is not the default (A100, first runs, ``auto`` against ``off`` side by side, 2026-11-23).  It rescues loops
that stall where the degree was lowered: the broken-symmetry O2 pair of the consistency matrix (``w_o2_broken``: an
open-shell singlet, pi*_x up and pi*_y down, whose orientation about the bond only the grid fixes; criterion 1e-6 Ry):
under ``off`` the matrix input and its starts with atom 1 moved by 1, 3, 5 and 7 x 1e-7 bohr converged 2 of 5 within
400 iterations (80, 312), under ``auto`` these and a start moved by 2 x 1e-7 6 of 6 (159, 209, 187, 80, 159, 177; the
start of 80 never stalls); at 1e-9 Ry not converged -> 229; at ``Expansion_Order: 12`` 400 -> 223.  It also shortens
some slow loops (Co4 at 300 K 251 -> 225 iterations, a bcc Fe2 k-point list at 1000 K 129 -> 110, SCF 245 -> 211 s,
the AuH spin-orbit cluster at 5e-3 Ry 64 -> 54).  But it lengthens others that converge without it: bcc Fe2 at 300 K
301 -> 345 iterations (SCF 21.8 -> 23.7 s, the same energy), and it costs the SCAN CH4 and NH3 runs of
``examples/0d_meta_gga``, which converge under neither value in 200 iterations, 7 to 9 % of SCF time.  Replayed on
the residual histories of 47,297 SCF loops of A100 runs, it would act in 396, of which 181 converged under ``off``.
Loops whose residual halves within the window (Mn2 antiferromagnetic on one process and on two MPI ranks, Ni32 at
1000 K, the O2 triplet, C7N, Si8, H2O, CH4) run bit for bit as under ``off``.

``PARSEC_APPROACH_CRITERION`` (:func:`approach_factor`): the default of ``Convergence_Criterion_Approach``, the weighted
residual below which the degree is lowered, as a multiple of the criterion of the loop (an input that writes the
label keeps its value under every setting):

* ``off`` (the default): 100 times, the rule of PARSEC 1.4 and of this port before 2026-11-28, bit for bit.  The
  Fortran reference outputs of the examples come from PARSEC 1.4_DEV, whose headers print the "convergence
  indicator" at 100 times the criterion; ``PARSEC_FORTRAN_NUMERICS=on`` keeps ``off`` for that reason.
* ``auto`` (opt-in): 10 times the criterion.
* ``fortran`` (opt-in): 2 times, PARSEC 1.5's own default (``usrinputfile.F90``).

Under ``off`` a loop at the default criterion of 2e-4 Ry lowers its degree once the residual is below 2e-2 Ry, which a
magnetic metal may reach within five iterations, long before it converges; the loop that follows depends on the
subspaces of the lowered filter.  The trade-off of ``auto`` (A100, first runs, one GPU each, 2e-4 Ry unless said):
bcc Fe2 from antiparallel moments (PBE, 1000 K, 3x3x3 mesh) ends in one of two antiferromagnetic states 29.1 mRy apart
(free energy) by the round-off of two Rayleigh-Ritz routes equal in exact arithmetic under ``off`` (74 iterations to
the lower, 126 to the higher; each a self-consistent state, the 2e-4 stops within 6.3e-6 Ry of it), under ``auto``
both routes take 33 iterations to the higher one, which 1e-5 and 1e-6 Ry reach under ``off``; the bcc Fe2 cube at
Gamma and 100 K converges in 208 iterations instead of none in 300 (fcc Fe4 and the Fe atom converge under neither);
XPS final states 3 to 5 % faster (C 1s 7.78 -> 7.41 s, water 16.21 -> 15.75 s), a hBN sheet with PBE and a 6x6x1 mesh
21 -> 15 iterations (PBE0 37 -> 32); but nanodiamonds with the later degree 15 2 to 9 % slower (C795H300 to C2455H636:
+3.0, +3.5, +2.4, +8.8 %), no state change and the same time in 64 runs of 16 magnetic inputs at 2e-4 and 1e-6 Ry,
and 158 of the 262 stored example outputs would take another degree schedule.  It is not an accuracy fix (both ends of
the Fe2 case are self-consistent; every 2e-4 stop of 40 inputs lies within 8.7e-6 Ry of the converged end of its
path), so it stays opt-in.  ``PARSEC_FILTER_DEGREE_STALL=auto`` measures its decade against the approach criterion:
under ``auto`` or ``fortran`` its window moves with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

SWITCH = "PARSEC_FILTER_DEGREE_STALL"
#: The value without the variable.
DEFAULT = "off"
#: Iterations without halving the residual at the last reset (the anchor) after which the degree returns.
STALL_WINDOW = 20
#: The factor a residual must reach below the anchor to count as progress (and to become the new anchor).
STALL_PROGRESS = 0.5
#: The smallest weighted residual since the drop must be at least this times the approach criterion for the degree to
#: return (the decade below the criterion, where the degree is lowered).
STALL_DECADE = 0.1


def filter_degree_stall_setting() -> str:
    """The value of ``PARSEC_FILTER_DEGREE_STALL`` (``auto`` or ``off``); any other value is an error.  Read through
    :func:`~parsec_python.fortran_numerics.switch_value`: ``PARSEC_FORTRAN_NUMERICS=on`` gives PARSEC 1.5's ``off``
    where the variable is not set."""

    from ..fortran_numerics import switch_value

    value = switch_value(SWITCH, DEFAULT) or DEFAULT
    if value not in ("auto", "off"):
        raise ValueError(f"{SWITCH} must be auto or off, got {value!r}")
    return value


APPROACH_SWITCH = "PARSEC_APPROACH_CRITERION"
#: The value without the variable.
APPROACH_DEFAULT = "off"
#: ``Convergence_Criterion_Approach`` of a loop that does not write it, in units of the loop's criterion.
APPROACH_FACTORS = {"off": 100.0, "auto": 10.0, "fortran": 2.0}


def approach_criterion_setting() -> str:
    """The value of ``PARSEC_APPROACH_CRITERION`` (``off``, ``auto`` or ``fortran``); any other value is an error.
    Read through :func:`~parsec_python.fortran_numerics.switch_value`: ``PARSEC_FORTRAN_NUMERICS=on`` gives ``off``
    (the 100 times of PARSEC 1.4_DEV, whose outputs are the Fortran references of the examples) where the variable is
    not set."""

    from ..fortran_numerics import switch_value

    value = switch_value(APPROACH_SWITCH, APPROACH_DEFAULT) or APPROACH_DEFAULT
    if value not in APPROACH_FACTORS:
        raise ValueError(f"{APPROACH_SWITCH} must be auto, off or fortran, got {value!r}")
    return value


def approach_factor() -> float:
    """The default ``Convergence_Criterion_Approach`` of a loop as a multiple of its criterion (module docstring):
    100 (``off``, the default), 10 (``auto``) or 2 (``fortran``)."""

    return APPROACH_FACTORS[approach_criterion_setting()]


@dataclass
class LaterFilterDegree:
    """The later-SCF filter degree of one SCF loop (module docstring).

    ``degree`` is the degree of the next iteration and ``minimum`` the lowest the loop goes to;
    :meth:`after_iteration` updates the degree from the weighted residual of the iteration just finished.
    ``restore`` is whether the stall test runs (``PARSEC_FILTER_DEGREE_STALL=auto``); ``restored_at`` the iteration
    after which it gave the starting degree back (``None`` while it has not).  :meth:`take_note` hands the NOTE of a
    restoration to the next iteration record a loop builds, once.
    """

    degree: int
    minimum: int
    restore: bool = True
    initial: int = field(init=False)
    lowered: bool = field(default=False, init=False)
    restored_at: int | None = field(default=None, init=False)
    lowest: int | None = field(default=None, init=False)
    _anchor: float = field(default=math.inf, init=False)
    _best: float = field(default=math.inf, init=False)
    _since_anchor: int = field(default=0, init=False)
    _note_taken: bool = field(default=False, init=False)
    #: The highest occupied level of the last iteration (:meth:`note_levels`; PARSEC_FILTER_DEGREE_PLAN=rate, which
    #: gives the later filter the degree of each column's Ritz value), ``None`` before the first.
    occupied_level: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.degree = int(self.degree)
        self.initial = self.degree

    @classmethod
    def for_loop(cls, degree: int, minimum: int) -> "LaterFilterDegree":
        """The schedule of a loop that starts at ``degree`` and lowers it to ``minimum`` (the switch read here, and
        ``PARSEC_APPROACH_CRITERION`` validated, so that a loop built through the API refuses an unknown value too)."""

        approach_criterion_setting()
        return cls(degree=degree, minimum=minimum, restore=filter_degree_stall_setting() == "auto")

    def after_iteration(self, iteration: int, residual: float, approach: float, decrease_after: int) -> int:
        """The degree of the iteration after ``iteration``, whose weighted residual is ``residual`` (Ry), in a loop
        with the approach criterion ``approach`` (Ry) and ``Chebyshev_Degree_Decrease_After`` ``decrease_after``."""

        if self.restored_at is not None:
            return self.degree
        if self.restore and self.lowered:
            self._best = min(self._best, float(residual))
            if residual < STALL_PROGRESS * self._anchor:
                self._anchor = float(residual)
                self._since_anchor = 0
            else:
                self._since_anchor += 1
                if self._since_anchor >= STALL_WINDOW and self._best >= STALL_DECADE * approach:
                    self.restored_at = int(iteration)
                    self.lowest = self.degree
                    self.degree = max(self.degree, self.initial)
                    return self.degree
        if iteration > decrease_after and residual < approach and self.degree > self.minimum:
            if not self.lowered:
                self.lowered = True
                self._anchor = self._best = float(residual)
                self._since_anchor = 0
            self.degree -= 1
        return self.degree

    def note_levels(self, eigenvalues, occupations) -> None:
        """Record the highest occupied level of the iteration just finished (one array of levels and of the
        occupations of one state each, or one per channel, sector or k-point), which the next later filter's plan
        reads (:func:`parsec_python.Eigensolvers.filter_plan.occupied_level`)."""

        from ..Eigensolvers.filter_plan import occupied_level

        self.occupied_level = occupied_level(eigenvalues, occupations)

    def plan_fields(self) -> dict:
        """The fields of the later filter's settings that carry :attr:`occupied_level` under
        ``PARSEC_FILTER_DEGREE_PLAN=rate`` (empty otherwise: the settings of before)."""

        from ..Eigensolvers.filter_plan import plan_level

        return plan_level(self.occupied_level)

    def take_note(self) -> tuple[str, ...]:
        """The NOTE of a restoration for the next iteration record, once; empty otherwise, and empty where PARSEC's
        spectral-width floor of the last SUBSPACE pass (``Eigensolvers.subspace.last_spectral_width_floor``) already
        kept the lowered degree at the restored one (the restoration then changes nothing)."""

        if self.restored_at is None or self._note_taken:
            return ()
        self._note_taken = True
        from ..Eigensolvers.subspace import last_spectral_width_floor

        floor = last_spectral_width_floor()
        lowered = max(int(self.lowest), floor)
        if lowered >= max(self.degree, floor):
            return ()
        return (
            f" NOTE: the later-SCF Chebyshev degree returns to {self.degree} (lowered to {lowered})"
            f" after iteration {self.restored_at}: {STALL_WINDOW} iterations without halving the weighted SRE"
            f" ({SWITCH}=auto).",
        )


__all__ = [
    "APPROACH_DEFAULT",
    "APPROACH_FACTORS",
    "APPROACH_SWITCH",
    "DEFAULT",
    "LaterFilterDegree",
    "STALL_DECADE",
    "STALL_PROGRESS",
    "STALL_WINDOW",
    "SWITCH",
    "approach_criterion_setting",
    "approach_factor",
    "filter_degree_stall_setting",
]
