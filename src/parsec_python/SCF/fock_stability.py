"""Two safeguards of the stop of a Fock loop (:func:`parsec_python.SCF.hybrid.run_hybrid_scf`).

The bias of ``dexx`` (``PARSEC_FOCK_DEXX_FLOOR``).  The loop stops when
``dexx = a_x [2 E_x(P, P0) - E_x(P0) - E_x(P)]`` falls below ``Exx_Tolerance``,
with ``E_x(P, P0)`` evaluated with the ACE ``V_ACE = -W M_s^-1 W^T`` of the
orbitals ``Phi`` of ``P0`` (``W = V_x Phi``, ``M = -Phi^T W``).  Where the pair
kernel of the discretization is not symmetric (the multipole boundary of a
finite-difference Poisson solve: ``max|M - M^T|/max|M|`` in the ACE line of
``parsec.out``), ``M`` is not symmetric either, the operator is built from its
symmetric part ``M_s``, and on the orbitals of ``P0`` it gives
``Phi^T V_ACE Phi = -(M_s + A^T M_s^-1 A)`` with ``A = (M - M^T)/2``, while the
pair sums of ``E_x`` see ``M_s`` only.  At ``P = P0`` the estimate is then not
0 but ``-a_x w sum_j f_j (A^T M_s^-1 A)_jj <= 0``: dexx has a negative floor,
second order in the asymmetry, which passes any tolerance below it.  Measured
(the host loop, a spin H3 chain with Hartree-Fock in a sphere of 6 bohr, h 0.5
bohr, multipole order 4, asymmetry 3.4e-5): the floor of the last operator
-6.7e-9 Ry, the last dexx -4.2e-9 Ry, which ended a loop asked for 1e-10; on
the A100 a loop asked for 1e-12 stopped at -1.2e-9 Ry on its spin-symmetric
saddle.  With ``auto`` (the default) every plain operator carries its own
estimate at its orbitals, ``bias = a_x [2 E_x^ACE(P0, P0) - 2 E_x(P0)]``
(:func:`operator_bias`, one more expectation value of the occupied orbitals),
and the estimate of the next step is ``dexx - bias`` (exactly 0 at the fixed
point; terms of order ``|A| |P - P0|`` remain, of either sign), tested as
before (below the tolerance).  In the inputs of ``examples`` the asymmetry is
at most 4e-10 and the bias at the level of round-off, so nothing there
changes.  ``off``: the uncorrected estimate, as before.

Spin-symmetric states (``PARSEC_FOCK_SPIN_STABILITY``).  In a spin-polarized
loop the state whose two channels are equal is stationary for every
functional that treats the channels alike, and the loop keeps it exactly:
from such a start (a semilocal start that lost its moment, an
``Initial_Spin_Polarization`` of 0) nothing but round-off breaks the
symmetry.  With a partly filled level the state can be a saddle of exact
exchange (which penalizes fractional occupations): an H3 chain with
Hartree-Fock at 6000 K, whose PBE start ends without a moment, converged on
the host at the default ``Exx_Tolerance`` to the spin-symmetric state 0.206 Ry
above the doublet (moment 1) that a loop reaches when round-off grows long
enough.  With ``auto`` (the default) a converged spin-polarized loop whose
channels hold the same occupations (sorted, within ``SYMMETRIC_SPREAD``) and a
partly filled level (``min(f, 1 - f)`` above ``FRACTIONAL_LEVEL``) is tested:
the next operator is that of the converged orbitals with ``PROBE_SHARE`` of
the electrons of each partly filled level of the down channel moved to the
same level of the up channel (a small spin-breaking displacement of the
density matrix, the direction in which exact exchange lowers the energy of a
fractional pair), and the loop goes on with plain steps (no outer DIIS, which
can be drawn to a saddle).  The moments of the outputs decide.  The ratios of
the displaced moment (less that of the symmetric state) from step to step
tend to the factor of the slowest mode, which a stable state holds below 1;
the first steps also carry faster modes, so the ratios rise towards it.
Where, from the second step on, the last ratio is at most ``STEP_RATIO`` and
its linear continuation (twice it less the one before) at most
``PREDICTED_RATIO``, the state is stable at once and the next operator is that
of copies of its occupied orbitals (kept for that), which brings the loop back
to the symmetric state and, where the copies hold every level the exact
exchange counts, ends it there (a plain operator of that state); a step that
raises the moment, and ratios near 1, which a slowly unstable saddle shows as
well as a marginally stable state (an H3 chain at 33000 K: 0.87, 1.00, 1.02,
and it lies 8.2e-4 Ry above the state its displacement grows to), leave the
verdict to the end of the continuation: the state it converges to is kept
where it is lower in ``E - TS`` (:func:`free_energy`), else the copies bring
the loop back.  The continued state counts as converged only where the
magnitude of its estimated exchange error is below ``Exx_Tolerance`` (the
stop test of the loop is one-sided, and the estimate of a spin-polarized loop
can turn negative): a continuation that stops on a negative estimate of a
larger magnitude goes on with plain steps for up to ``SETTLE_ITERATIONS``
more outer iterations until it is below, and the copies bring the loop back
where it does not get there.  A structure whose loop starts from the orbitals of one found
stable with a decay ratio of at most ``CARRY_RATIO`` (the steps of a
relaxation or of dynamics) is not tested again; one found stable only
marginally is.  A mesh of several k-points is tested under
``PARSEC_FOCK_SPIN_STABILITY_MESH=auto`` (an opt-in since 2026-11-28): its
levels, moments and electrons count with the weights of the k-points, and the
displacement moves the same share of every partly filled down level of every
k-point (``off``: the loops of such meshes are not tested, as before; a cell
with a single k-point, such as the Gamma point of a spin-polarized cell, which
runs as a mesh of one point, is tested either way).  Not tested: loops with
the occupations of ``occup.in``, without a Fermi temperature, and states with
integer occupations (an instability of a closed shell, such as a stretched
bond, needs a rotation of the orbitals, which the sectors of the symmetry may
not hold; Hartree-Fock of O2 and CH2 from no moment ends in closed-shell
singlets above their triplets, states that a displacement of a share of an
electron does not leave: those are the spin-flip test's, below).  ``off``: no
test, as before.

Spin-symmetric states with integer occupations (``PARSEC_FOCK_SPIN_FLIP``,
with ``PARSEC_FOCK_SPIN_STABILITY=auto``).  A closed shell is tested
against moving one electron from a filled level ``i`` of the down channel to an
empty level ``a`` of the up channel.  The estimate in the frozen orbitals
(:func:`spin_flip_estimate`) is ``e_a - e_i - a_x J_ia`` over the three highest
filled and three lowest empty levels, ``J_ia = (ii|aa)``: for Hartree-Fock the
energy of the flipped state less that of the closed shell (the triplet of a
single excitation); a hybrid's empty levels carry only the share ``a_x`` of the
Hartree-Fock shift ``J_ia`` (C6H6 with PBE0: ``e_a - e_i`` 0.51 Ry, ``J_ia``
0.58 Ry, stable).  Where it lies below the threshold of the switch the next
operator is that of the copies of the occupied orbitals with that electron moved
(:func:`flipped_natural`), and the test goes on as above: plain steps, the state
it ends in kept where it is lower in ``E - TS``, else the copies bring the loop
back.  ``auto`` (the default since 2026-11-29; an opt-in before): below zero, at
single points.  ``margin`` (an opt-in): below :data:`FLIP_MARGIN` per electron
moved (the orbital relaxation the frozen orbitals leave out: CH2 with
Hartree-Fock +0.048 Ry, the relaxed triplet 0.13 Ry below; the band holds
states the continuation does not leave too, at a cost of several times the
run).  ``ionic`` (an opt-in): as ``margin``, also in the structures of a
relaxation or of molecular dynamics (``SinglePointInput.ionic_loop``), where
the other values keep the closed shell and name the estimate in a NOTE where
they would have tried the flip: a flip there leaves the closed-shell surface for
the rest of the run, which never tests a magnetic state for a lower
spin-symmetric one (H2 with Hartree-Fock relaxed from 3.5 bohr: the triplet,
0.272 Ry above the closed shell's minimum).  On a bulk cell's mesh (not slabs
or wires) the flip moves one electron per cell (fewer where the channels hold
less) out of the highest filled levels of the down channel into the lowest
empty levels of the up channel, a level of a k-point of weight ``w`` holding
``w`` electrons per cell, with the estimate of the frozen orbitals for many
levels (the band change and ``a_x`` times the Hartree energy of the moved
density and the exchange of each channel's moved shares,
:func:`_bloch_flip_estimate`).  (A single level of one k-point moves only ``w``
electrons, and the exchange it gains is second order in them: an H atom in a
cell on a 2x2x2 mesh with Hartree-Fock went back to its closed shell from such a
flip, 0.208 Ry above the doublet of the whole flip.)  An ACE whose exchange
matrix of a k-point is singular, as a channel emptied of all but one star can
leave it, takes the range of the matrix
(:func:`parsec_python.V_xc.bloch_exchange.ace_range_projectors`).  Taken:
clusters on the full grid, in abelian sectors and the states of weighted sectors
that stand for themselves, and the meshes of bulk cells.  The MPI full-SCF
runner takes the test where its Fock loop holds the orbitals in one process (O2
from no moment, which its spin-sector guard moves to the full grid of one
device); the channels of its distributed exchange (``MPIFockEngine``, the
orbitals of the sectors on the ranks) end the test with the note that the
orbitals of the channel are not held.

Units Ry.  Nothing here prints or opens files.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

#: ``PARSEC_FOCK_DEXX_FLOOR``: ``auto`` (default) or ``off`` (see the module).
FOCK_DEXX_FLOOR_ENV = "PARSEC_FOCK_DEXX_FLOOR"
#: ``PARSEC_FOCK_SPIN_STABILITY``: ``auto`` (default) or ``off`` (see the module).
FOCK_SPIN_STABILITY_ENV = "PARSEC_FOCK_SPIN_STABILITY"
#: ``PARSEC_FOCK_SPIN_STABILITY_MESH``: ``off`` (default) or ``auto`` (since 2026-11-28, an opt-in): whether the test
#: of ``PARSEC_FOCK_SPIN_STABILITY`` also takes the loops of meshes of several k-points (see the module).
FOCK_SPIN_STABILITY_MESH_ENV = "PARSEC_FOCK_SPIN_STABILITY_MESH"
#: ``PARSEC_FOCK_SPIN_FLIP``: ``auto`` (default since 2026-11-29), ``margin``, ``ionic`` or ``off``: the spin-flip test
#: of a converged spin-symmetric state with integer occupations (see the module and :func:`spin_flip_estimate`).
FOCK_SPIN_FLIP_ENV = "PARSEC_FOCK_SPIN_FLIP"
#: Its values: ``auto`` tries the flip at single points where the estimate is below zero, ``margin`` where it is below
#: :data:`FLIP_MARGIN` per electron moved, ``ionic`` as ``margin`` in every structure of a relaxation or of molecular
#: dynamics as well, ``off`` never.
FOCK_SPIN_FLIP_VALUES = ("auto", "margin", "ionic", "off")
#: The highest occupied levels of the down channel and the lowest empty levels of the up channel whose pairs the
#: spin-flip estimate takes (a degenerate highest or lowest level split by the sectors of a symmetry among them).
FLIP_CANDIDATES = 3
#: The spin-flip test of ``PARSEC_FOCK_SPIN_FLIP=margin`` (and ``ionic``) starts where the estimate lies below this
#: (Ry per electron moved): the orbital relaxation of the flipped state, which the frozen orbitals of the estimate
#: leave out (CH2 with Hartree-Fock: estimate +0.048 Ry, the relaxed triplet 0.13 Ry below the closed shell; a test
#: that finds no lower state goes back to the closed shell).  ``auto`` starts it below zero only: in the frozen
#: orbitals a lower state for Hartree-Fock (variationally an upper bound of the flipped state's energy), for a hybrid a
#: strong indication, while the band up to this margin holds states that a continuation does not leave (pentacene
#: with PBE0 at +0.067 Ry, 2.7 times the run) as well as lower ones (O2 in a cell with PBE0 on a 2x2x2 mesh at
#: +0.019 Ry, the triplet 0.082 Ry lower).
FLIP_MARGIN = 0.1
#: The electrons per cell that the spin-flip test of a periodic cell's mesh moves at most (fewer where the down channel
#: holds fewer, or the empty levels of the up channel's block have less room): one, the flip of a cluster.
MESH_FLIP_ELECTRONS = 1.0
#: Levels of one k-point within this (Ry) of each other are one level to the flip of a mesh, which moves their shares
#: alike (the partners of a degenerate level, split by the convergence of the eigensolver).
FLIP_LEVEL_WIDTH = 1.0e-3
#: The empty bands of the up channel (the n-th empty level of every k-point from the bottom) into which the flip of a
#: mesh may move a filled band of the down channel (one of the ``FLIP_CANDIDATES`` highest), besides the levels by
#: their energies.
FLIP_EMPTY_BANDS = 6

#: Largest difference of the sorted occupations of the two channels of a spin-symmetric state.  At the stop of a
#: loop that approached a saddle the channels differ by about sqrt(dexx / K) (1e-3 at 1e-6 Ry; the H3 chain on the
#: host 2.4e-3); a magnetic state differs by order 1.
SYMMETRIC_SPREAD = 2.0e-2
#: ``min(f, 1 - f)`` above which a level counts as partly filled (the fractional report of the Fock loop).
FRACTIONAL_LEVEL = 1.0e-2
#: Share of the electrons of a partly filled down level moved to the up level by the displacement of the test
#: (H3 at 6000 K: 0.05 of an electron from 0.5 / 0.5; small enough to stay near the state, large enough to grow
#: out of round-off in two or three steps where the state is unstable).
PROBE_SHARE = 0.1
#: Free energy (Ry) by which the continued state must lie below the symmetric one to replace it, and within which
#: the two count as one state (far below chemical accuracy, far above the noise of converged totals).
MARGIN = 1.0e-6
#: Outer iterations the loop is given to go back to the symmetric state from the copies of its orbitals.
RETURN_ITERATIONS = 20
#: Outer iterations the continuation of the test is given at most, from where it first stops on an estimated exchange
#: error whose magnitude is not below ``Exx_Tolerance`` (a negative one, which passes the one-sided stop test of the
#: loop), to bring that magnitude below the tolerance with plain steps (where its own budget ends later, that one).
SETTLE_ITERATIONS = 10
#: The largest ratio of the displaced moment from one step of the test to the next (from the second step on) and the
#: largest linear continuation of the ratios (twice the last less the one before) with which a state is stable at once.
#: Chosen on a ladder of states near the boundary of stability (H3 chains with two tables from 24000 to 60000 K, O2
#: with PBE0 from no moment at 15000 and 30000 K): every state that the continuation took to a lower one shows a
#: ratio above 0.9 at its second step (0.93 to 1.38), every one stable with these thresholds is stable at the end of
#: the continuation as well.
STEP_RATIO = 0.9
PREDICTED_RATIO = 0.95
#: A structure whose Fock loop starts from the orbitals of a structure found stable with a decay ratio at most this
#: (a relaxation or dynamics step), or taken over from such a structure, is not tested again; a state found stable
#: with a larger ratio is tested again.
CARRY_RATIO = 0.5
#: Boltzmann's constant in Ry/K.
KELVIN_RY = 6.33327186e-06


def _setting(name: str) -> str:
    value = os.environ.get(name, "auto").strip().lower() or "auto"
    if value not in ("auto", "off"):
        raise ValueError(f"{name} must be auto or off, got {value!r}")
    return value


def dexx_floor_setting() -> str:
    """``auto`` (default) or ``off``, from ``PARSEC_FOCK_DEXX_FLOOR``; another value is an error."""

    return _setting(FOCK_DEXX_FLOOR_ENV)


def spin_stability_setting() -> str:
    """``auto`` (default) or ``off``, from ``PARSEC_FOCK_SPIN_STABILITY``; another value is an error.

    ``PARSEC_FOCK_SPIN_STABILITY_MESH`` is read and checked here too (:func:`mesh_stability_setting`), so that every
    preparation that checks this switch refuses a value of either that it does not know before the SCF."""

    mesh_stability_setting()
    spin_flip_setting()
    return _setting(FOCK_SPIN_STABILITY_ENV)


def spin_flip_setting() -> str:
    """``auto`` (default since 2026-11-29), ``margin``, ``ionic`` or ``off``, from ``PARSEC_FOCK_SPIN_FLIP``; another
    value is an error.

    With ``PARSEC_FOCK_SPIN_STABILITY=auto`` a converged spin-symmetric state of a cluster or of a bulk cell's mesh with
    integer occupations is tested against a spin flip (:func:`spin_flip_estimate`): ``auto`` at single points where
    the estimate is below zero; ``margin`` (an opt-in) where it is below :data:`FLIP_MARGIN` per electron moved;
    ``ionic`` (an opt-in) as ``margin`` also in the structures of a relaxation or of molecular dynamics, where
    ``auto`` and ``margin`` keep the closed shell and name the estimate in a NOTE where they would have tried the flip
    at a single point (a flip in an ionic loop leaves the closed-shell surface for the rest of the run); ``off``: no
    such test, as before."""

    value = os.environ.get(FOCK_SPIN_FLIP_ENV, "auto").strip().lower() or "auto"
    if value not in FOCK_SPIN_FLIP_VALUES:
        raise ValueError(f"{FOCK_SPIN_FLIP_ENV} must be one of {', '.join(FOCK_SPIN_FLIP_VALUES)}, got {value!r}")
    return value


def mesh_stability_setting() -> str:
    """``off`` (default) or ``auto``, from ``PARSEC_FOCK_SPIN_STABILITY_MESH``; another value is an error.

    ``auto`` (an opt-in): the test of a converged spin-symmetric state (``PARSEC_FOCK_SPIN_STABILITY=auto``) also
    takes a loop on a mesh of several k-points, its levels counted with the weights of the k-points; ``off``: such a
    loop is not tested, as before (:func:`tested_result`).  Off by default: on the meshes of spin-polarized metals it
    cost 32-71 % of a first run and found states only 0.17-1.9 mRy lower, small moments of non-magnetic metals that
    denser meshes do not keep (fcc Mg on 4x4x4); only an atom in a box gained much (0.235 Ry)."""

    value = os.environ.get(FOCK_SPIN_STABILITY_MESH_ENV, "off").strip().lower() or "off"
    if value not in ("auto", "off"):
        raise ValueError(f"{FOCK_SPIN_STABILITY_MESH_ENV} must be auto or off, got {value!r}")
    return value


def tested_result(result) -> bool:
    """Whether the test takes the converged loop of ``result``: a cluster or a cell with one k-point
    (:func:`single_point`), and a mesh of several k-points under ``PARSEC_FOCK_SPIN_STABILITY_MESH=auto``."""

    return single_point(result) or mesh_stability_setting() == "auto"


def operator_bias(engine, operator, sets, fraction: float) -> float:
    """``a_x [2 E_x^ACE(P0, P0) - 2 E_x(P0)]`` (Ry): the estimate ``dexx`` of the operator at its own orbitals.

    ``sets`` are the orbitals the operator was built from (before the engine drops them).
    """

    cross = float(engine.cross_energy(operator, sets))
    return float(fraction) * (2.0 * cross - 2.0 * float(operator.reference_energy))


def _partner(orbital_set) -> np.ndarray:
    partner = getattr(orbital_set, "partner_occupations", None)
    values = partner() if callable(partner) else orbital_set.occupations
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _levels(orbital_set) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(per partner, counted, weight)`` of every level of a channel, flat.

    The Bloch factors of a periodic cell (:class:`parsec_python.V_xc.bloch_exchange.BlochOrbitalSet`) hold one
    occupation array per k-point and the weights of the k-points; the orbitals of a cluster or a Gamma-point cell one
    array, the occupation of each partner of a state of a weighted sector beside it.
    """

    occupations = orbital_set.occupations
    if isinstance(occupations, (tuple, list)):
        weights = np.asarray(getattr(orbital_set, "weights", np.ones(len(occupations))), dtype=np.float64)
        flat = [np.ravel(np.asarray(values, dtype=np.float64)) for values in occupations]
        values = np.concatenate(flat) if flat else np.zeros(0)
        weight = np.concatenate([np.full(item.size, weights[t]) for t, item in enumerate(flat)]) if flat else values
        return values, values, weight
    counted = np.asarray(occupations, dtype=np.float64).reshape(-1)
    return _partner(orbital_set), counted, np.ones_like(counted)


def channel_electrons(sets) -> list[float]:
    """The electrons of each channel (a state of a weighted sector counts its partners, a k-point its weight)."""

    electrons = []
    for orbital_set in sets:
        _partners, counted, weight = _levels(orbital_set)
        electrons.append(float(np.dot(weight, counted)))
    return electrons


def entropy(sets) -> float:
    """``-sum (f ln f + (1 - f) ln (1 - f))`` over the partners of every state of every channel (k-points by weight)."""

    total = 0.0
    for orbital_set in sets:
        partner, counted, weight = _levels(orbital_set)
        inside = (partner > 0.0) & (partner < 1.0)
        if not np.any(inside):
            continue
        f = partner[inside]
        # the partners of a state of a weighted sector: its counted occupation over that of one partner
        partners = counted[inside] / f if counted.size == partner.size else np.ones_like(f)
        total -= float(np.dot(weight[inside] * partners, f * np.log(f) + (1.0 - f) * np.log1p(-f)))
    return total


def free_energy(total_energy: float, sets, temperature_kelvin: float) -> float:
    """``E - TS`` (Ry) of a converged loop: its total energy and the occupations of its orbitals ``sets``."""

    if not temperature_kelvin > 0.0:
        return float(total_energy)
    return float(total_energy) - KELVIN_RY * float(temperature_kelvin) * entropy(sets)


def single_point(result) -> bool:
    """Whether ``result`` is a cluster or a cell with a single k-point, whichever it is (the Gamma point of a
    spin-polarized cell runs as a mesh of one point): the results the test takes.  A mesh of several k-points is not
    tested (the cost on metals, whose levels at the Fermi level are partly filled, is not measured)."""

    points = getattr(result, "k_points", None)
    return points is None or len(np.atleast_2d(np.asarray(points, dtype=np.float64))) == 1


@dataclass(frozen=True)
class SymmetricState:
    """What made a converged state spin-symmetric with a partly filled level."""

    spread: float
    fractional: float
    moment: float


def symmetric_state(sets) -> SymmetricState | None:
    """The spin-symmetric state of two channels ``sets`` with a partly filled level, or ``None``."""

    if len(sets) != 2:
        return None
    up, down = (_levels(orbital_set)[0] for orbital_set in sets)
    if up.size != down.size or not up.size:
        return None
    spread = float(np.max(np.abs(np.sort(up) - np.sort(down))))
    fractional = float(max(np.max(np.minimum(up, 1.0 - up)), np.max(np.minimum(down, 1.0 - down))))
    if spread > SYMMETRIC_SPREAD or fractional <= FRACTIONAL_LEVEL:
        return None
    electrons = channel_electrons(sets)
    return SymmetricState(spread=spread, fractional=fractional, moment=electrons[0] - electrons[1])


def integer_symmetric_state(sets) -> SymmetricState | None:
    """The spin-symmetric state of two channels ``sets`` with integer occupations (every ``min(f, 1 - f)`` at most
    ``FRACTIONAL_LEVEL``), or ``None``."""

    if len(sets) != 2:
        return None
    up, down = (_levels(orbital_set)[0] for orbital_set in sets)
    if up.size != down.size or not up.size:
        return None
    spread = float(np.max(np.abs(np.sort(up) - np.sort(down))))
    fractional = float(max(np.max(np.minimum(up, 1.0 - up)), np.max(np.minimum(down, 1.0 - down))))
    if spread > SYMMETRIC_SPREAD or fractional > FRACTIONAL_LEVEL:
        return None
    electrons = channel_electrons(sets)
    return SymmetricState(spread=spread, fractional=fractional, moment=electrons[0] - electrons[1])


@dataclass(frozen=True)
class FlipEstimate:
    """The spin-flip estimate of a spin-symmetric state with integer occupations (:func:`spin_flip_estimate`).

    ``value = gap - fraction coulomb`` (Ry), the smallest over the candidate pairs; ``occupied`` the state ``i`` of the
    down channel and ``empty`` the state ``a`` of the up channel of that pair; ``gap = e_a - e_i``; ``coulomb = J_ia``;
    ``fraction`` the share of exact exchange ``a_x`` the estimate takes.  On a mesh of k-points ``occupied`` and
    ``empty`` list the ``(k-point, state, share)`` moved (electrons per point of the mesh), ``moved`` the electrons
    per cell the flip moves (one for a cluster), ``gap`` the change of the sum of the levels and ``coulomb`` the second
    order ``E_H(drho) + E_x[D_a] + E_x[D_i]`` of the frozen orbitals, whose three terms ``terms`` holds.
    """

    value: float
    occupied: object
    empty: object
    gap: float
    coulomb: float
    fraction: float = 1.0
    moved: float = 1.0
    terms: tuple = ()


def _sector_of(orbital_set, state: int):
    """``(sector, local position)`` of channel state ``state`` in the sectors of a device channel."""

    for sector in orbital_set.sectors:
        where = np.flatnonzero(np.asarray(sector.states) == int(state))
        if where.size:
            return sector, int(where[0])
    raise ValueError(f"state {state} is in no sector of the channel")


def _device_channel(orbital_set) -> bool:
    return getattr(orbital_set, "sectors", None) is not None


def _bloch_channel(orbital_set) -> bool:
    """Whether ``orbital_set`` holds the Bloch factors of the k-points of a periodic cell (one block per k-point)."""

    return isinstance(getattr(orbital_set, "orbitals", None), (tuple, list)) and not _device_channel(orbital_set)


def _check_flip_channel(orbital_set) -> None:
    """Refuse the channels the spin-flip test does not take (``NotImplementedError`` with the reason)."""

    if _device_channel(orbital_set) or _bloch_channel(orbital_set):
        return
    if getattr(orbital_set, "orbitals", None) is None:
        raise NotImplementedError("the orbitals of the channel are not held")


def _solved_levels(channel, orbital_set) -> tuple[np.ndarray, np.ndarray]:
    """``(levels, weights)`` of the states of a channel's orbitals: the result lists every partner of a state of the
    weighted sectors of a point group (``sector_states``: its weight, the partners it stands for, in the order of the
    states), the orbitals the states solved; weights one elsewhere."""

    levels = np.asarray(channel.eigenvalues, dtype=np.float64).reshape(-1)
    if getattr(orbital_set, "weighting", None) is None:
        return levels, np.ones(levels.size, dtype=np.int64)
    solved = getattr(channel, "sector_states", None)
    weights = None if solved is None else np.asarray(solved[2], dtype=np.int64).reshape(-1)
    if weights is None or np.any(weights < 1) or int(weights.sum()) != levels.size:
        raise NotImplementedError("the levels of the weighted sectors do not list each state's partners in order")
    return levels[np.cumsum(weights) - weights], weights


def _full_columns(orbital_set, states) -> np.ndarray:
    """The columns ``q`` (``sum q^2 = 1``) of channel states ``states`` on the full grid, on the host."""

    if not _device_channel(orbital_set):
        orbitals = getattr(orbital_set, "orbitals")
        download = getattr(orbitals, "get", None)
        host = orbitals[:, list(states)]
        return np.asarray(host.get() if callable(download) else host, dtype=np.float64)
    from ..acceleration.backends.cupy import require_cupy

    cp, _ = require_cupy()
    columns = []
    for state in states:
        sector, position = _sector_of(orbital_set, state)
        with cp.cuda.Device(int(sector.device)):
            full = sector.full_columns(cp, np.array([position], dtype=np.int64))
            columns.append(cp.asnumpy(full).reshape(-1))
    return np.column_stack(columns)


def _coulomb_solver(system):
    """The host solver of the Coulomb potentials (``2/r``, Ry) of densities on the cluster grid of ``system``."""

    from ..Grid import RealSpaceGrid

    if not isinstance(system.grid, RealSpaceGrid):
        raise NotImplementedError("a periodic cell is not taken")
    from ..Hartree.kronecker import KroneckerPoisson
    from ..V_xc.exact_exchange import pair_hartree_settings

    settings = pair_hartree_settings(system.input.hartree)
    return KroneckerPoisson(system.grid, multipole_order=settings.multipole_order)


class _WeightedPlans:
    """The weighted sum of the potentials of several host plans (``solve_batch`` of each, times its weight)."""

    def __init__(self, parts) -> None:
        self.parts = tuple(parts)

    def solve_batch(self, densities):
        total = None
        for weight, host in self.parts:
            values = host.solve_batch(densities)
            values = values if float(weight) == 1.0 else float(weight) * values
            total = values if total is None else total + values
        return total


def _engine_pair_solver(engine):
    """The host plans of the Fock loop's own pair solver (the device engine's
    :class:`~parsec_python.acceleration.Hamiltonian.exchange_device.DevicePairSolvers`, its ``parts``), made for the
    exchange already: the estimate takes the pair kernel of the exchange (the Coulomb kernel, the screened one of
    HSE, the weighted sum of the two kernels of CAM-B3LYP) and builds no solver of its own (seconds on the grids of
    larger clusters); ``None`` where the engine has none."""

    solvers = getattr(engine, "solvers", None)
    parts = getattr(solvers, "parts", None) if solvers is not None else None
    if not parts or not all(callable(getattr(host, "solve_batch", None)) for _weight, host in parts):
        return None
    if len(parts) == 1 and float(parts[0][0]) == 1.0:
        return parts[0][1]
    return _WeightedPlans(parts)


def spin_flip_estimate(
    system, sets, result, candidates: int = FLIP_CANDIDATES, fraction: float = 1.0, engine=None, terms=(),
    margin: float = FLIP_MARGIN,
) -> FlipEstimate:
    """``min e_a(up) - e_i(down) - a_x J_ia`` over the highest ``candidates`` occupied levels ``i`` of the down channel
    and the lowest ``candidates`` empty levels ``a`` of the up channel of a converged spin-symmetric state with integer
    occupations (``result`` its last inner loop, ``sets`` its orbital sets, ``fraction`` the share ``a_x`` of exact
    exchange).

    For Hartree-Fock (``a_x = 1``) this is the energy of the state with the electron of ``i`` (down) moved to ``a``
    (up) in the frozen orbitals less that of the closed shell (the triplet of a single excitation: the electron leaves
    the Coulomb field of its own orbital, ``J_ia = (ii|aa)``, and gains no exchange with the other spin), a level ``a``
    of Hartree-Fock lying ``J_ia`` higher than the level an added electron would see.  A hybrid's empty levels carry
    that shift with its share ``a_x`` of exact exchange only (the semilocal part has no such shift): ``a_x J_ia``
    (C6H6 with PBE0: ``e_a - e_i`` 0.51 Ry, ``J_ia`` 0.58 Ry, so ``-J_ia`` would call the closed shell unstable;
    it is stable).  Below :data:`FLIP_MARGIN`: the closed shell may lie above a state with one more unpaired pair of
    electrons, which the Fock loop then looks for (:meth:`SpinStabilityTest.start_flip`).  ``J`` from the potential
    of ``|phi_i|^2`` on the cluster grid with the pair kernel of the exchange: the host plans of the ``engine``'s pair
    solver where it has them (:func:`_engine_pair_solver`; the screened kernel of HSE, the Coulomb kernel of PBE0
    and Hartree-Fock), else a Coulomb solver of its own (:class:`parsec_python.Hartree.kronecker.KroneckerPoisson`,
    the multipole order of the pair solves).  In the weighted sectors of a point group the states that stand for themselves
    (one-dimensional representations) only.  A periodic cell with k-points: :func:`_bloch_flip_estimate`, whose
    exchange of the moved levels the Fock loop's ``engine`` forms.  ``NotImplementedError`` (with the reason) where
    neither applies.
    """

    channels = getattr(result, "spin", None)
    if getattr(result, "k_points", None) is not None:
        return _bloch_flip_estimate(system, sets, result, candidates, fraction, engine, terms, margin)
    if channels is None or len(channels) != 2:
        raise NotImplementedError("the result holds no two channels")
    for orbital_set in sets:
        _check_flip_channel(orbital_set)
    up_levels, up_weights = _solved_levels(channels[0], sets[0])
    down_levels, down_weights = _solved_levels(channels[1], sets[1])
    up = _levels(sets[0])[0]
    down = _levels(sets[1])[0]
    if up.size != up_levels.size or down.size != down_levels.size:
        raise NotImplementedError("the levels of the result do not match its orbitals")
    # (a state of the weighted sectors of a point group that stands for several partners cannot take one electron
    # alike: only the states that stand for themselves are flipped)
    filled = np.flatnonzero((down >= 0.5) & (down_weights == 1))
    empty = np.flatnonzero((up < 0.5) & (up_weights == 1))
    if not filled.size or not empty.size:
        raise NotImplementedError(
            "no pair of an occupied and an empty state that stand for themselves (the partners of a state of the "
            "weighted sectors of a point group are not flipped one by one)"
            if np.any(down_weights > 1) or np.any(up_weights > 1)
            else "the block of the up channel holds no empty state"
        )
    occupied = filled[np.argsort(-down_levels[filled], kind="stable")][: int(candidates)]
    vacant = empty[np.argsort(up_levels[empty], kind="stable")][: int(candidates)]
    left = _full_columns(sets[1], occupied)
    right = _full_columns(sets[0], vacant)
    left = left / np.linalg.norm(left, axis=0)
    right = right / np.linalg.norm(right, axis=0)
    solver = _engine_pair_solver(engine)
    if solver is None:
        solver = _coulomb_solver(system)
    potentials = np.asarray(solver.solve_batch(left * left / float(system.grid.volume_element)), dtype=np.float64)
    coulomb = (right * right).T @ potentials  # (a, i), Ry
    gaps = up_levels[vacant][:, None] - down_levels[occupied][None, :]
    values = gaps - float(fraction) * coulomb
    a, i = np.unravel_index(int(np.argmin(values)), values.shape)
    return FlipEstimate(
        value=float(values[a, i]),
        occupied=int(occupied[i]),
        empty=int(vacant[a]),
        gap=float(gaps[a, i]),
        coulomb=float(coulomb[a, i]),
        fraction=float(fraction),
    )


def _host_column(block, column: int) -> np.ndarray:
    values = block[:, int(column)]
    download = getattr(values, "get", None)
    return np.asarray(values.get() if callable(download) else values)


def _periodic_coulomb(box, density: np.ndarray, terms=()) -> np.ndarray:
    """The Coulomb potential (Ry, ``8 pi rho(G)/G^2``, ``G = 0`` left out) of a periodic density on the box (C order).

    ``terms`` (``HybridDefinition.terms``: ``(kernel, fraction, omega)``): the pair kernel of the exchange instead, the
    one term's (``erfc``: ``1 - exp(-G^2/4 w^2)`` times the Coulomb kernel, ``erf``: ``exp(-G^2/4 w^2)`` times it) or
    the sum of several weighted by their fractions (the pair solver of a hybrid with two kernels)."""

    shape = tuple(int(n) for n in box.shape)
    transformed = np.fft.fftn(np.asarray(density, dtype=np.float64).reshape(shape)) / float(np.prod(shape))
    reciprocal = np.asarray(box.reciprocal, dtype=np.float64)
    m = np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij")
    g = sum(m[d][..., None] * reciprocal[d][None, None, None, :] for d in range(3))
    squared = np.sum(g * g, axis=-1)
    squared.flat[0] = 1.0
    factor = np.ones_like(squared) if len(terms) < 1 else np.zeros_like(squared)
    for kernel, weight, omega in terms:
        weight = 1.0 if len(terms) == 1 else float(weight)
        if kernel == "coulomb":
            factor += weight
        elif kernel in ("erfc", "erf"):
            damped = np.exp(-squared / (4.0 * float(omega) ** 2))
            factor += weight * ((1.0 - damped) if kernel == "erfc" else damped)
        else:
            raise NotImplementedError(f"the pair kernel {kernel!r} of the exchange is not taken")
    transformed *= 8.0 * np.pi * factor / squared
    transformed.flat[0] = 0.0
    return np.real(np.fft.ifftn(transformed) * float(np.prod(shape))).reshape(-1)


def _ordered(groups, down: bool) -> list:
    """``groups`` in the order the flip takes them: from the highest (down) or the lowest (up) level."""

    return sorted(groups, key=lambda item: (-item[0] if down else item[0], item[1][0][0], item[1][0][1]))


def _flip_groups(levels, occupations, weights, down: bool) -> list:
    """The levels of one channel that the flip of a mesh may move, per k-point from the Fermi level outward.

    ``[[(energy, [(k-point, state, room, level)]), ...] per k-point]``: the filled levels of the down channel (``f >=
    0.5``, room ``f``) from the highest, or the empty levels of the up channel (``f < 0.5``, room ``1 - f``) from the
    lowest; the levels of one k-point within :data:`FLIP_LEVEL_WIDTH` of each other form one group (the partners of a
    degenerate level, which the flip moves alike)."""

    by_point = []
    for t, (values, numbers) in enumerate(zip(levels, occupations)):
        groups = []
        numbers = np.asarray(numbers, dtype=np.float64)
        chosen = np.flatnonzero(numbers >= 0.5) if down else np.flatnonzero(numbers < 0.5)
        if chosen.size and float(weights[t]) > 0.0:
            chosen = chosen[np.argsort(values[chosen], kind="stable")]
            current: list = []
            for n in chosen:
                if current and float(values[n]) - float(values[current[-1]]) > FLIP_LEVEL_WIDTH:
                    groups.append(current)
                    current = []
                current.append(int(n))
            groups.append(current)
        found = []
        for members in groups:
            energy = float(np.mean([levels[t][n] for n in members]))
            rooms = [
                (t, n, float(occupations[t][n]) if down else 1.0 - float(occupations[t][n]), float(levels[t][n]))
                for n in members
            ]
            found.append((energy, rooms))
        by_point.append(_ordered(found, down))
    return by_point


def _flip_moves(groups, weights, amount: float) -> tuple[list, float]:
    """``(moves, band)``: the shares ``(k-point, state, share)`` (electrons per point of the mesh) that move ``amount``
    electrons per cell out of (or into) ``groups`` in their order, a group's levels by their room alike, and
    ``sum w share e`` of them."""

    moves, band, left = [], 0.0, float(amount)
    for _energy, rooms in groups:
        if left <= 1.0e-14:
            break
        capacity = sum(float(weights[t]) * room for t, _n, room, _level in rooms)
        if capacity <= 0.0:
            continue
        take = min(left, capacity)
        for t, n, room, level in rooms:
            share = room * take / capacity
            if share > 0.0:
                moves.append((int(t), int(n), float(share)))
                band += float(weights[t]) * share * level
        left -= take
    return moves, band


def _star_density(orbital_set, t: int, column: np.ndarray) -> np.ndarray:
    """``sum |u|^2`` of the points of the mesh that k-point ``t`` stands for (its star, or ``k`` and ``-k``), ``u`` the
    normalized factor ``column`` turned onto each (rows of the grid)."""

    density = np.abs(column) ** 2
    stars = getattr(orbital_set, "stars", None)
    if stars is None:
        return density * float(orbital_set.point_counts[t])
    total = np.zeros_like(density)
    for rep, operation, _conjugate, _label in stars.sources:
        if rep != t:
            continue
        total += density if operation < 0 else density[stars.gathers[operation]]
    return total


def _moved_sets(engine, sets, moves_up, moves_down):
    """The orbital sets of the moved levels alone (each with its share as occupation), from the engine."""

    natural = []
    for orbital_set, moves in zip(sets, (moves_up, moves_down)):
        by_point: dict = {}
        for t, n, share in moves:
            by_point.setdefault(t, []).append((n, share))
        channel = {}
        for t, items in by_point.items():
            block = orbital_set.orbitals[t]
            columns = [n for n, _share in items]
            xp = _array_module(block)
            if xp is np:
                phi = np.array(block[:, columns], dtype=np.complex128)
            else:
                with xp.cuda.Device(int(block.device.id)):
                    phi = xp.array(block[:, xp.asarray(columns)], dtype=xp.complex128, copy=True)
            channel[t] = (phi, np.array([share for _n, share in items], dtype=np.float64))
        natural.append(channel)
    # (the up channel's moved levels are empty states of the block: none of them is among the empty columns that
    # natural_sets adds, which are orthogonalized against them)
    return engine.natural_sets(sets, natural)


def _array_module(array):
    from .fock_diis import array_module

    return array_module(array)


def _bloch_flip_estimate(
    system, sets, result, candidates: int, fraction: float, engine=None, terms=(), margin: float = FLIP_MARGIN
) -> FlipEstimate:
    """:func:`spin_flip_estimate` of a periodic cell with k-points (the Bloch factors of each channel's k-points).

    The flip moves ``x = min(MESH_FLIP_ELECTRONS, N_down, H_up)`` electrons per cell (``N_down`` the electrons of the
    down channel, ``H_up`` the empty room of the up channel's block): out of the filled levels of the down channel from
    the highest and into the empty levels of the up channel from the lowest (:func:`_flip_groups`; a level of a
    k-point of weight ``w`` holds ``w`` electrons per cell), the levels it reaches last only in part.  One electron per
    cell is the flip of a cluster; a single level of one k-point would move ``w`` only, and the exchange it gains,
    second order in the electrons moved, does not pay the first-order cost of the gap where ``w`` is small (an H
    atom in a cell on a 2x2x2 mesh: Hartree-Fock gap 0.29 Ry and ``J`` 0.43 Ry of the levels of two k-points, so
    ``x gap - x^2 J`` is positive for every ``x`` below 0.68; the doublet, 0.208 Ry lower, has every down electron
    moved).  The estimate in the frozen orbitals is that of the cluster's flip for many levels,

    ``sum_a w_a s_a e_a - sum_i w_i s_i e_i + a_x [E_H(drho) + E_x[D_a] + E_x[D_i]]``,

    ``s`` the shares moved, ``D`` the density matrices of the moved shares of each channel (``E_x[D] <= 0`` their
    exchange of the mesh, formed by the ``engine``), ``drho`` the moved density (the levels' stars; neutral, so the
    Hartree energy of the cell's kernel without ``G = 0`` is that of the mesh).  Both second-order terms take the pair
    kernel of the exchange (``terms``, :func:`_periodic_coulomb`; the screened one of HSE), and ``a_x`` scales them as
    the cluster's estimate scales its ``J``: for one level of a cluster the second order is
    ``(J_aa + J_ii)/2 - J_ia - J_aa/2 - J_ii/2 = -J_ia``, the estimate of the cluster.

    Two flips are estimated so, the one whose estimate lies farthest below its margin (``margin`` per electron
    moved: :data:`FLIP_MARGIN`, or zero under ``PARSEC_FOCK_SPIN_FLIP=auto``) returned: the levels by their energies, and the flip of one band into another (the ``n``-th filled level of
    every k-point from the top into the ``m``-th empty one from the bottom, ``n`` among the ``FLIP_CANDIDATES``
    highest and ``m`` the ``FLIP_EMPTY_BANDS`` lowest) whose levels less ``a_x`` times the Hartree integral of the two
    moved densities are lowest, the cluster's choice of its pair.  (O2 in a cell of 12 bohr with Hartree-Fock on a
    2x2x2 mesh: the lowest empty levels by energy hold little exchange among themselves, -0.15 Ry against -0.61 Ry of
    the filled pi* level they would take, and their estimate is +0.73 Ry.)  Without an ``engine`` (or an exchange it
    cannot form) ``NotImplementedError``."""

    from ..V_xc.bloch_exchange import GridBox

    for orbital_set in sets:
        if not _bloch_channel(orbital_set):
            raise NotImplementedError("the orbitals of a periodic cell are not the Bloch factors of its k-points")
    if engine is None:
        raise NotImplementedError("the exchange of the moved levels needs the engine of the Fock loop")
    pooled = (getattr(result, "eigenvalues_up", None), getattr(result, "eigenvalues_down", None))
    if pooled[0] is None or pooled[1] is None:
        raise NotImplementedError("the result holds no levels of two channels")
    box = GridBox(system.grid)
    if getattr(box, "flat", None) is not None or tuple(box.periodic_axes) != (0, 1, 2):
        raise NotImplementedError("only a bulk cell is taken")
    levels = []
    for orbital_set, values in zip(sets, pooled):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        sizes = [int(np.shape(block)[1]) for block in orbital_set.orbitals]
        if sum(sizes) != values.size:
            raise NotImplementedError("the levels of the result do not match its orbitals")
        levels.append(np.split(values, np.cumsum(sizes)[:-1]))
    weights = np.asarray(sets[0].weights, dtype=np.float64)
    by_point_down = _flip_groups(levels[1], sets[1].occupations, weights, True)
    by_point_up = _flip_groups(levels[0], sets[0].occupations, weights, False)
    every_down = _ordered([group for groups in by_point_down for group in groups], True)
    every_up = _ordered([group for groups in by_point_up for group in groups], False)
    if not every_down or not every_up:
        raise NotImplementedError("the blocks of the up channel hold no empty state")
    # The flips compared: the levels by their energies, and one band into another (the n-th filled level of every
    # k-point from the top, the n-th empty one from the bottom: a molecular level of a crystal, whose empty partner
    # may lie above levels of other states of the cell)
    candidates = [(every_down, every_up)]
    for d in range(FLIP_CANDIDATES):
        band_down = _ordered([groups[d] for groups in by_point_down if len(groups) > d], True)
        for u in range(FLIP_EMPTY_BANDS):
            band_up = _ordered([groups[u] for groups in by_point_up if len(groups) > u], False)
            if band_down and band_up:
                candidates.append((band_down, band_up))
    volume = float(system.grid.volume_element)
    mesh = float(sets[0].mesh_size)
    densities: dict = {}

    def density(spin: int, moves) -> np.ndarray:
        """The density (electrons per grid point, per cell) of the shares ``moves`` of channel ``spin``."""

        total = np.zeros(box.size, dtype=np.float64)
        for t, n, share in moves:
            key = (spin, t, n)
            if key not in densities:
                column = _host_column(sets[spin].orbitals[t], n)
                column = column / np.linalg.norm(column)
                densities[key] = _star_density(sets[spin], t, column) / mesh
            total += share * densities[key]
        return total

    def capacity(groups) -> float:
        return sum(float(weights[t]) * room for _e, rooms in groups for t, _n, room, _level in rooms)

    flips = []
    potentials: dict = {}
    for down_groups, up_groups in candidates:
        amount = min(MESH_FLIP_ELECTRONS, capacity(down_groups), capacity(up_groups))
        moves_down, band_down = _flip_moves(down_groups, weights, amount)
        moves_up, band_up = _flip_moves(up_groups, weights, amount)
        key = tuple(moves_down)
        if key not in potentials:
            potentials[key] = _periodic_coulomb(box, density(1, moves_down) / volume, terms)
        # (the ranking of the bands: the levels less a_x times the Hartree integral of the two moved densities, the
        # estimate of one level of a cluster)
        proxy = (band_up - band_down) - float(fraction) * float(np.dot(density(0, moves_up), potentials[key]))
        flips.append((proxy, amount, moves_down, moves_up, band_up - band_down))
    chosen = [flips[0]]
    best = min(flips[1:], key=lambda item: item[0], default=None)
    if best is not None and (best[2], best[3]) != (flips[0][2], flips[0][3]):
        chosen.append(best)
    found = None
    for _proxy, amount, moves_down, moves_up, gap in chosen:
        # the Hartree energy of the moved density, and the exchange of each channel's moved shares alone
        change = density(0, moves_up) - density(1, moves_down)
        hartree = 0.5 * float(np.dot(change, _periodic_coulomb(box, change / volume, terms)))
        moved_sets = _moved_sets(engine, sets, moves_up, moves_down)
        if moved_sets is None:
            raise NotImplementedError("the engine holds no orbital sets of the moved levels")
        try:
            applications = engine.exchange(moved_sets)
            exchange_up, exchange_down = (float(application.energy) for application in applications)
        finally:
            engine.drop_orbitals(moved_sets)
        if not (np.isfinite(exchange_up) and np.isfinite(exchange_down)):
            raise NotImplementedError("the exchange of the moved levels could not be formed")
        second = hartree + exchange_up + exchange_down
        estimate = FlipEstimate(
            value=float(gap + float(fraction) * second),
            occupied=tuple(moves_down),
            empty=tuple(moves_up),
            gap=float(gap),
            coulomb=float(second),
            fraction=float(fraction),
            moved=float(amount),
            terms=(float(hartree), float(exchange_up), float(exchange_down)),
        )
        # (the flip whose estimate lies farthest below its margin: ``margin`` per electron moved)
        if found is None or estimate.value - margin * estimate.moved < found.value - margin * found.moved:
            found = estimate
    return found


def _block_position(orbital_set, state: int) -> tuple:
    """``(key, index)`` of channel state ``state`` among the copied occupied columns (:meth:`occupied_blocks`)."""

    from .fock_diis import window_occupation_floor

    if _device_channel(orbital_set):
        sector, position = _sector_of(orbital_set, state)
        partner = np.asarray(orbital_set.partner_occupations(), dtype=np.float64)
        kept = np.flatnonzero(partner[np.asarray(sector.states)] > window_occupation_floor())
        where = np.flatnonzero(kept == position)
        key = sector.representation
    else:
        kept = np.flatnonzero(np.asarray(orbital_set.occupations) > window_occupation_floor())
        where = np.flatnonzero(kept == int(state))
        key = None
    if not where.size:
        raise ValueError(f"state {state} is not among the occupied columns")
    return key, int(where[0])


def _state_column(orbital_set, state: int) -> tuple:
    """``(key, column)``: a copy of channel state ``state`` in the rows of its block (its sector's device, F order)."""

    if not _device_channel(orbital_set):
        return None, np.array(orbital_set.orbitals[:, [int(state)]], dtype=np.float64)
    from ..acceleration.backends.cupy import require_cupy

    cp, _ = require_cupy()
    sector, position = _sector_of(orbital_set, state)
    with cp.cuda.Device(int(sector.device)):
        column = cp.array(sector.columns(cp, np.array([position], dtype=np.int64)), dtype=cp.float64, order="F",
                          copy=True)
    return sector.representation, column


def flipped_natural(blocks, sets, estimate: FlipEstimate) -> list:
    """The natural orbitals (per channel ``{key: (Phi, n)}``) of the state with the electron of ``estimate.occupied``
    (down) moved to ``estimate.empty`` (up): the copied occupied columns of each channel (``blocks``), the down column
    emptied and the up one added with occupation one.  On a mesh the shares of ``estimate.occupied`` leave their down
    levels and those of ``estimate.empty`` join their up levels (an empty level copied already takes its share there,
    the others are added as columns)."""

    from .fock_diis import array_module, window_occupation_floor

    up, down = (_copy_natural(channel) for channel in blocks)
    if _bloch_channel(sets[0]):
        # a mesh: the shares of the levels of estimate.occupied (down) moved to those of estimate.empty (up)
        floor = window_occupation_floor()
        for t, n, share in estimate.occupied:
            kept = np.flatnonzero(np.asarray(sets[1].occupations[t]) > floor)
            where = np.flatnonzero(kept == int(n))
            if not where.size or t not in down:
                raise ValueError("a down level of the flip is not among the occupied columns")
            phi, values = down[t]
            values = np.array(values, dtype=np.float64)
            values[int(where[0])] = max(0.0, float(values[int(where[0])]) - float(share))
            down[t] = (phi, values)
        added: dict = {}
        for t, n, share in estimate.empty:
            kept = np.flatnonzero(np.asarray(sets[0].occupations[t]) > floor)
            where = np.flatnonzero(kept == int(n))
            if where.size and t in up:
                # (an empty level above the floor of the window is a copied column already: it takes the share)
                phi, values = up[t]
                values = np.array(values, dtype=np.float64)
                values[int(where[0])] = min(1.0, float(values[int(where[0])]) + float(share))
                up[t] = (phi, values)
            else:
                added.setdefault(int(t), []).append((int(n), float(share)))
        for t, items in added.items():
            stored = sets[0].orbitals[t]
            columns = [n for n, _share in items]
            xp = array_module(stored)
            if xp is np:
                column = np.array(stored[:, columns], dtype=np.complex128)
            else:
                with xp.cuda.Device(int(stored.device.id)):
                    column = xp.array(stored[:, xp.asarray(columns)], dtype=xp.complex128, copy=True)
            shares = np.array([share for _n, share in items], dtype=np.float64)
            if t in up:
                phi, values = up[t]
                xp = array_module(phi)
                if xp is np:
                    joined = np.hstack([phi, column])
                else:
                    with xp.cuda.Device(int(phi.device.id)):
                        joined = xp.asfortranarray(xp.concatenate([phi, column], axis=1))
                up[t] = (joined, np.concatenate([np.asarray(values, dtype=np.float64), shares]))
            else:
                up[t] = (column, shares)
        return [up, down]
    key, index = _block_position(sets[1], estimate.occupied)
    phi, values = down[key]
    values = np.array(values, dtype=np.float64)
    values[index] = 0.0
    down[key] = (phi, values)
    key, column = _state_column(sets[0], estimate.empty)
    share = 1.0
    if key in up:
        phi, values = up[key]
        xp = array_module(phi)
        if xp is np:
            joined = np.hstack([phi, column])
        else:
            with xp.cuda.Device(int(phi.device.id)):
                joined = xp.asfortranarray(xp.concatenate([phi, column], axis=1))
        up[key] = (joined, np.concatenate([np.asarray(values, dtype=np.float64), [share]]))
    else:
        up[key] = (column, np.array([share]))
    return [up, down]


def _copy_natural(blocks, occupations=None) -> dict:
    """``{key: (Phi, n)}`` of the copied occupied blocks of one channel (``occupations`` by key replaces ``n``)."""

    natural = {}
    for key, block in blocks.items():
        size = int(np.asarray(block.occupations).size)
        phi = type(block).combine([(block, np.eye(size))])
        values = np.asarray(block.occupations if occupations is None else occupations[key], dtype=np.float64)
        natural[key] = (phi, np.array(values, dtype=np.float64))
    return natural


def _is_bloch_block(block) -> bool:
    """Whether ``block`` holds the Bloch factors of one k-point (:class:`.hybrid_periodic.BlochOccupiedBlock` of the
    host loop, ``acceleration.SCF.hybrid_periodic.DeviceBlochOccupiedBlock`` of the device's), whose ``weight`` is the
    number of points of the mesh it stands for."""

    return type(block).__name__ in ("BlochOccupiedBlock", "DeviceBlochOccupiedBlock")


def displaced_occupations(blocks) -> tuple[list, float] | None:
    """The occupations of the displacement of the test, per channel and key, and the electrons moved.

    ``blocks`` are the copied occupied blocks of the two channels (per channel ``{key: block}``, occupations per
    partner).  The levels of a key are paired in their order (the sector bases of the two channels of a
    spin-symmetric state); a key with blocks of other sizes in the two channels moves nothing.  ``None`` where
    nothing moves.
    """

    up, down = blocks
    moved_up, moved_down = {}, {}
    moved = 0.0
    for key in up:
        first = np.asarray(up[key].occupations, dtype=np.float64)
        moved_up[key] = first.copy()
    for key in down:
        moved_down[key] = np.asarray(down[key].occupations, dtype=np.float64).copy()
    # The Bloch factors of a mesh of several k-points (PARSEC_FOCK_SPIN_STABILITY_MESH): one block per k-point, which
    # stands for ``weight`` points of the mesh; the electrons moved count with the weights of the k-points.
    bloch = {key: float(block.weight) for key, block in up.items() if _is_bloch_block(block)}
    mesh_points = float(sum(bloch.values())) if len(bloch) > 1 and len(bloch) == len(up) else 0.0
    for key in set(up) & set(down):
        first, second = moved_up[key], moved_down[key]
        if first.size != second.size:
            continue
        partly = (np.minimum(first, 1.0 - first) > FRACTIONAL_LEVEL) & (np.minimum(second, 1.0 - second) > FRACTIONAL_LEVEL)
        shift = np.where(partly, PROBE_SHARE * np.minimum(second, 1.0 - first), 0.0)
        partners = bloch[key] / mesh_points if mesh_points > 0.0 else float(getattr(up[key], "partners", 1.0))
        moved += partners * float(shift.sum())
        moved_up[key] = first + shift
        moved_down[key] = second - shift
    if moved <= 0.0:
        return None
    return [moved_up, moved_down], moved


class SpinStabilityTest:
    """The test of a converged spin-symmetric state of a spin-polarized Fock loop (see the module).

    :func:`parsec_python.SCF.hybrid.run_hybrid_scf` asks :meth:`start` when its loop converged; where it returns
    the orbital sets of the displaced density matrix the loop goes on from their operator and reports the output of
    every step to :meth:`observe`.  Where that says ``"stable"`` (the displacement decayed), or where :meth:`decide`
    says ``"return"`` at the end of a growing displacement that found no lower state, the loop goes on from the
    operator of the copies of the symmetric state's orbitals (:meth:`return_sets`) and ends there.  ``text`` is the
    note of the summary, ``ratio`` the decay ratio of a stable verdict (``None`` otherwise), which a structure that
    starts from these orbitals reads (:meth:`skip`).
    """

    def __init__(self, scf, *, enabled: bool, ionic: bool = False) -> None:
        temperature = float(getattr(scf, "fermi_temperature_kelvin", 0.0) or 0.0)
        self.temperature = temperature
        free = bool(
            enabled and getattr(scf, "spin_polarized", False) and getattr(scf, "fixed_occupations", None) is None
        )
        self.armed = bool(free and temperature > 0.0)
        # PARSEC_FOCK_SPIN_FLIP: a spin-symmetric state with integer occupations is tested against a spin flip (at any
        # temperature: a closed shell needs none); in an ionic loop (``ionic``: a relaxation or molecular dynamics)
        # only under ``ionic``, the other values name the estimate where they would have tried it
        self.flip_setting = spin_flip_setting()
        self.flip_armed = bool(free and self.flip_setting != "off")
        self.flip_acts = bool(self.flip_setting == "ionic" or not ionic)
        self.flip_threshold = 0.0 if self.flip_setting == "auto" else FLIP_MARGIN
        self.flip_estimate = None
        self.phase = "armed" if (self.armed or self.flip_armed) else "off"
        settings = getattr(scf, "exact_exchange", None)
        self.tolerance = float(getattr(settings, "tolerance", 0.0) or 0.0)
        self.text = ""
        self.note = ""
        self.kept_free = None
        self.kept_total = None
        self.kept_moment = None
        self.kept_blocks = None
        self.kept_iteration = None
        self.moments: list[float] = []
        self.start_iteration = None
        self.returned = False
        self.growing = False
        self.tail = 0.0
        self.ratio = None
        self.carried_ratio = None
        # The first stop of the continuation on an estimated exchange error whose magnitude is not below the
        # tolerance: (outer iteration, estimate), and the last outer iteration it is given to go below (decide).
        self.unsettled = None
        self.settle_limit = None

    @property
    def probing(self) -> bool:
        return self.phase == "probing"

    @property
    def waiting(self) -> bool:
        """Whether a converged state is still to be looked at (tested, or noted as not tested again)."""

        return self.phase in ("armed", "skipped")

    @property
    def return_plain(self) -> bool:
        """Whether the operator of the copies stands for the plain ACE of the symmetric state's orbitals and may end
        the loop: the copies (those of the window of the outer DIIS) leave out the levels at or below
        :func:`~parsec_python.SCF.fock_diis.window_occupation_floor`, the thermal tail of a gap, and the operator may
        end the loop where none of them holds more than the limit at which the window of the outer DIIS leaves such a
        level out (:func:`~parsec_python.SCF.fock_diis.tail_limit` of ``Exx_Tolerance``); else one plain step more."""

        from .fock_diis import tail_limit

        return self.tail <= tail_limit(self.tolerance)

    def skip(self, ratio: float) -> None:
        """The orbitals that start this loop come from a structure found stable with decay ratio ``ratio`` (at most
        ``CARRY_RATIO``): its spin-symmetric state is not tested again."""

        if self.phase == "armed":
            self.phase = "skipped"
            self.carried_ratio = float(ratio)

    def start(self, engine, sets, total_energy: float, outer: int, *, result=None, system=None):
        """The orbital sets of the displaced density matrix of a converged spin-symmetric state, or ``None``.

        ``None`` also where the state is not one (no test), where it is not tested again (:meth:`skip`) or where the
        copies of its orbitals do not fit (``text`` says so).  A spin-symmetric state with integer occupations goes to
        the spin-flip test under ``PARSEC_FOCK_SPIN_FLIP=auto`` (:meth:`start_flip`, with the loop's last inner
        ``result`` and its ``system``).
        """

        if not self.waiting:
            return None
        state = symmetric_state(sets)
        if state is None and self.phase == "armed" and self.flip_armed and result is not None and system is not None:
            return self.start_flip(engine, sets, total_energy, outer, result, system)
        if result is not None and not tested_result(result):
            # a mesh of several k-points without PARSEC_FOCK_SPIN_STABILITY_MESH=auto: the spin-flip test only
            self.phase = "done"
            return None
        if not self.armed and self.phase == "armed":
            return None
        if self.phase == "skipped":
            self.phase = "done"
            if state is not None:
                self.ratio = self.carried_ratio
                self.text = (
                    f"the spin-symmetric state of outer iteration {outer} was not tested again: the orbitals of this "
                    "Fock loop come from the structure before, whose spin-symmetric state was found stable or, not "
                    f"tested again, was taken over from such a structure (decay ratio {self.carried_ratio:.2f} at the "
                    "test)"
                )
            return None
        if state is None:
            return None
        self.phase = "done"
        try:
            blocks = engine.occupied_blocks(sets)
        except MemoryError:  # cupy.cuda.memory.OutOfMemoryError is one
            blocks = None
        if blocks is None:
            self.text = (
                f"the converged state of outer iteration {outer} is spin-symmetric with a partly filled level "
                f"(largest min(f, 1 - f) = {state.fractional:.3f}); its stability against a spin transfer was not "
                "tested: the copies of its orbitals do not fit the device memory"
            )
            return None
        displaced = displaced_occupations(blocks)
        if displaced is None:
            return None
        occupations, moved = displaced
        try:
            natural = [_copy_natural(channel, values) for channel, values in zip(blocks, occupations)]
            displaced_sets = engine.natural_sets(sets, natural)
        except MemoryError:
            displaced_sets = None
        if displaced_sets is None:
            self.text = (
                f"the converged state of outer iteration {outer} is spin-symmetric with a partly filled level "
                f"(largest min(f, 1 - f) = {state.fractional:.3f}); its stability against a spin transfer was not "
                "tested: the displaced orbitals do not fit"
            )
            return None
        from ..V_xc.exact_exchange import exchange_occupation_threshold
        from .fock_diis import window_occupation_floor

        cut, floor = exchange_occupation_threshold(), window_occupation_floor()
        self.tail = max(
            (float(np.max(values[(values > cut) & (values <= floor)], initial=0.0)) for values in
             (_levels(item)[0] for item in sets)),
            default=0.0,
        )
        self.phase = "probing"
        self.kept_blocks = blocks
        self.kept_free = free_energy(total_energy, sets, self.temperature)
        self.kept_total = float(total_energy)
        self.kept_moment = state.moment
        self.kept_iteration = int(outer)
        self.start_iteration = int(outer)
        self.moments = [state.moment + 2.0 * moved]
        self.note = (
            f"spin-symmetric state with a partly filled level (largest min(f, 1 - f) = {state.fractional:.3f}): "
            f"stability test, the next operator moves {moved:.3f} electrons of those levels from the down to the up "
            "channel; plain steps from here"
        )
        return displaced_sets

    def start_flip(self, engine, sets, total_energy: float, outer: int, result, system):
        """The orbital sets of the state with one electron moved from the down to the up channel, or ``None``.

        A converged spin-symmetric state with integer occupations (:func:`integer_symmetric_state`) whose spin-flip
        estimate (:func:`spin_flip_estimate`) is below :data:`FLIP_MARGIN`: the next operator is that of the copies of its
        occupied orbitals with the electron of the pair's down level moved to its up level, and the test goes on as for
        a partly filled level (plain steps; :meth:`observe`, :meth:`decide`: the state it ends in is kept where it is
        lower in ``E - TS``, else the copies bring the loop back).  ``None`` (``text`` says why) where the estimate is
        not negative, where the state is not one the test takes, or where the copies do not fit.
        """

        state = integer_symmetric_state(sets)
        if state is None:
            return None
        self.phase = "done"
        prefix = f"the converged state of outer iteration {outer} is spin-symmetric with integer occupations"
        try:
            from .hybrid import hybrid_definition

            definition = hybrid_definition(system.input.scf)
            estimate = spin_flip_estimate(
                system, sets, result, fraction=definition.fraction, engine=engine, terms=definition.terms,
                margin=float(self.flip_threshold),
            )
        except (NotImplementedError, ValueError) as error:
            self.text = f"{prefix}; its stability against a spin flip was not tested: {error}"
            return None
        except MemoryError:  # cupy.cuda.memory.OutOfMemoryError is one
            self.text = f"{prefix}; its stability against a spin flip was not tested: the orbitals do not fit"
            return None
        self.flip_estimate = estimate
        if isinstance(estimate.occupied, tuple):
            # a mesh: x electrons per cell from the highest down levels to the lowest up levels
            hartree, exchange_up, exchange_down = estimate.terms
            down_points = sorted({t + 1 for t, _n, _share in estimate.occupied})
            up_points = sorted({t + 1 for t, _n, _share in estimate.empty})
            described = (
                f"sum w s e_a(up) - sum w s e_i(down) + a_x (E_H(drho) + E_x[D_a] + E_x[D_i]) = "
                f"{estimate.value:+.6f} Ry (x {estimate.moved:g} electrons per cell from {len(estimate.occupied)} "
                f"levels of k-points {down_points} of the down channel to {len(estimate.empty)} of k-points "
                f"{up_points} of the up channel; levels {estimate.gap:+.6f} Ry, a_x {estimate.fraction:g}, E_H "
                f"{hartree:.6f} Ry, E_x {exchange_up:.6f} and {exchange_down:.6f} Ry)"
            )
        else:
            described = (
                f"e_a(up) - e_i(down) - a_x J_ia = {estimate.value:+.6f} Ry (e_a - e_i {estimate.gap:.6f} Ry, a_x "
                f"{estimate.fraction:g}, J_ia {estimate.coulomb:.6f} Ry; i state {estimate.occupied + 1} of the down "
                f"channel, a state {estimate.empty + 1} of the up channel)"
            )
        # (below zero under auto; under margin and ionic the margin of the orbital relaxation per electron moved: one
        # for a cluster, x per cell on a mesh)
        margin = float(self.flip_threshold) * float(estimate.moved)
        if not estimate.value < margin:
            if self.flip_acts:
                self.text = (
                    f"{prefix}; by its spin-flip estimate it is stable against a spin flip: {described}, not below "
                    f"{margin:g} Ry"
                )
            return None
        if not self.flip_acts:
            # a structure of a relaxation or of molecular dynamics: the closed shell is kept (a flip would leave its
            # surface for the rest of the run, which never tests a magnetic state for a lower spin-symmetric one)
            self.text = (
                f"{prefix}; its spin-flip estimate {described} is below {margin:g} Ry: a single point would try the "
                f"flip; in a relaxation or molecular dynamics the closed shell is kept ({FOCK_SPIN_FLIP_ENV}="
                f"{self.flip_setting}; ionic tries it there)"
            )
            return None
        try:
            blocks = engine.occupied_blocks(sets)
            natural = None if blocks is None else flipped_natural(blocks, sets, estimate)
            flipped = None if natural is None else engine.natural_sets(sets, natural)
        except MemoryError:
            flipped = None
        except (NotImplementedError, ValueError) as error:
            self.text = f"{prefix}; {described}: the spin flip was not tried ({error})"
            return None
        if flipped is None:
            self.text = f"{prefix}; {described}: the spin flip was not tried, the copies of its orbitals do not fit"
            return None
        from ..V_xc.exact_exchange import exchange_occupation_threshold
        from .fock_diis import window_occupation_floor

        cut, floor = exchange_occupation_threshold(), window_occupation_floor()
        self.tail = max(
            (float(np.max(values[(values > cut) & (values <= floor)], initial=0.0)) for values in
             (_levels(item)[0] for item in sets)),
            default=0.0,
        )
        self.phase = "probing"
        self.kept_blocks = blocks
        self.kept_free = free_energy(total_energy, sets, self.temperature)
        self.kept_total = float(total_energy)
        self.kept_moment = state.moment
        self.kept_iteration = int(outer)
        self.start_iteration = int(outer)
        self.moments = [state.moment + 2.0 * float(estimate.moved)]
        moved = "those electrons" if isinstance(estimate.occupied, tuple) else "that electron"
        self.note = (
            f"spin-symmetric state with integer occupations, spin-flip estimate {described}: spin-flip test, the next "
            f"operator moves {moved} from the down to the up channel; plain steps from here"
        )
        return flipped

    def _moments_text(self) -> str:
        shown = self.moments[:4]
        return " -> ".join(f"{value:.3f}" for value in shown) + (" -> ..." if len(self.moments) > 4 else "")

    def observe(self, sets, outer: int) -> str | None:
        """The moment of the output of a step of the test; ``"stable"`` once the displacement decays clearly.

        The displacement is the moment less that of the symmetric state, the ratios those of successive
        displacements.  Stable, from the second step on: the last ratio at most ``STEP_RATIO`` and its linear
        continuation ``2 r_k - r_(k-1)`` at most ``PREDICTED_RATIO``.  A step that raises the displacement marks it as
        growing; growing or not, without that verdict the test goes on to the end of the loop (:meth:`decide`).  After
        ``"stable"`` the loop goes back to the symmetric state (``note``, :meth:`return_sets`).
        """

        electrons = channel_electrons(sets)
        self.moments.append(electrons[0] - electrons[1])
        if self.returned:
            return None
        amplitudes = [abs(value - self.kept_moment) for value in self.moments]
        if amplitudes[-1] > amplitudes[-2]:
            self.growing = True
        if self.growing or len(amplitudes) < 3 or not all(value > 0.0 for value in amplitudes[-3:-1]):
            return None
        ratio = amplitudes[-1] / amplitudes[-2]
        previous = amplitudes[-2] / amplitudes[-3]
        if ratio > STEP_RATIO or 2.0 * ratio - previous > PREDICTED_RATIO:
            return None
        self.returned = True
        self.ratio = float(ratio)
        self.text = (
            f"the spin-symmetric state of outer iteration {self.kept_iteration} is stable against a spin transfer "
            f"(moments of the steps {self._moments_text()}, decay ratios {previous:.2f} and {ratio:.2f} at outer "
            f"iteration {outer}): the loop went back to it from the copies of its orbitals"
        )
        self.note = "the operator of the copied orbitals of the spin-symmetric state (stable: the end of its test)"
        return "stable"

    def decide(self, sets, total_energy: float, converged: bool, outer: int, error: float | None = None):
        """``"keep"`` (the loop ends with this state), ``"return"`` (back to the symmetric state) or ``"continue"``.

        Asked at the end of the loop.  After a return: ``"keep"`` (``text`` says whether the loop converged there
        again).  Otherwise the displacement grew: a converged state lower in ``E - TS`` by more than ``MARGIN`` is
        kept; else the copies of the symmetric state's orbitals build the next operator (:meth:`return_sets`) and the
        loop is given ``RETURN_ITERATIONS``.  ``error`` (the estimated exchange error of the last step): the continued
        state counts as converged only where its magnitude is below ``Exx_Tolerance`` as well, a two-sided test (the
        stop test of the loop is one-sided, and an estimate that turns negative, as on the meshes of spin-polarized
        metals, would end the continuation on a state that has not converged).  A continuation that stops on such an
        estimate goes on with plain steps (``"continue"``; the loop runs at least to ``settle_limit``, which is
        ``SETTLE_ITERATIONS`` after that first stop) until the magnitude is below the tolerance; where it still is not
        at ``settle_limit``, the copies bring the loop back to the symmetric state.
        """

        unsettled = bool(converged and error is not None and not self.returned and not abs(float(error)) < self.tolerance)
        if unsettled:
            if self.unsettled is None:
                self.unsettled = (int(outer), float(error))
                self.settle_limit = int(outer) + SETTLE_ITERATIONS
            if outer < self.settle_limit:
                return "continue"
            converged = False

        if self.returned:
            self.phase = "done"
            self.kept_blocks = None
            if converged:
                self.text += f"; it ends there after outer iteration {outer}"
            else:
                self.text += f"; the loop did not converge on it again within {RETURN_ITERATIONS} outer iterations"
            return "keep"
        free = free_energy(total_energy, sets, self.temperature)
        below = self.kept_free - free
        electrons = channel_electrons(sets)
        moment = electrons[0] - electrons[1]
        steps = f"moments of the steps {self._moments_text()}"
        settled = (
            ""
            if self.unsettled is None or unsettled
            else (
                f"; the continuation first stopped at outer iteration {self.unsettled[0]} on an estimated exchange "
                f"error of {self.unsettled[1]:.1E} Ry, whose magnitude was not below the tolerance, and went on with "
                "plain steps"
            )
        )
        if converged and below > MARGIN:
            self.phase = "done"
            self.kept_blocks = None
            self.text = (
                f"the spin-symmetric state of outer iteration {self.kept_iteration} was unstable ({steps}): the loop "
                f"went on to a state {below:.6f} Ry lower in E - TS (total {total_energy - self.kept_total:+.6f} Ry), "
                f"moment {moment:.3f}{settled}"
            )
            return "keep"
        self.returned = True
        self.text = (
            f"the stability test of the spin-symmetric state of outer iteration {self.kept_iteration} "
            + (
                f"found no lower state ({steps}; E - TS {-below:+.1E} Ry from it{settled})"
                if converged
                else (
                    f"ended on an estimated exchange error of {float(error):.1E} Ry, whose magnitude is not below the "
                    f"tolerance ({steps}; first at outer iteration {self.unsettled[0]}, {self.unsettled[1]:.1E} Ry, "
                    f"then {outer - self.unsettled[0]} more outer iterations of plain steps)"
                    if unsettled
                    else f"did not converge ({steps}{settled})"
                )
            )
            + ": the loop went back to the symmetric state from the copies of its orbitals"
        )
        self.note = "the operator of the copied orbitals of the spin-symmetric state (the end of its stability test)"
        return "return"

    def abandon(self, reason: str) -> None:
        """End the test where a build does not fit: ``reason`` joins ``text``."""

        self.phase = "done"
        self.kept_blocks = None
        self.text = (self.text + "; " if self.text else "the stability test of a spin-symmetric state: ") + reason

    def return_sets(self, engine, sets):
        """The orbital sets of the symmetric state from its copies (the empty states of ``sets``), or ``None``."""

        blocks, self.kept_blocks = self.kept_blocks, None
        try:
            natural = [_copy_natural(channel) for channel in blocks]
            return engine.natural_sets(sets, natural)
        except MemoryError:
            return None


__all__ = [
    "CARRY_RATIO",
    "PREDICTED_RATIO",
    "SETTLE_ITERATIONS",
    "STEP_RATIO",
    "FOCK_DEXX_FLOOR_ENV",
    "FOCK_SPIN_STABILITY_ENV",
    "FOCK_SPIN_STABILITY_MESH_ENV",
    "SpinStabilityTest",
    "SymmetricState",
    "dexx_floor_setting",
    "displaced_occupations",
    "entropy",
    "free_energy",
    "mesh_stability_setting",
    "operator_bias",
    "spin_stability_setting",
    "single_point",
    "symmetric_state",
    "tested_result",
]
