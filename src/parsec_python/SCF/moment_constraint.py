"""Constrained local moments in the first iterations of a collinear spin loop (``PARSEC_SPIN_CONSTRAINED_START``).

The first iterations of a spin loop from the atomic densities move the moments of the atoms far: an
antiferromagnetic start can lose its pattern, a weakly polarized start its moments, before the mixer has a history
that keeps them (rock-salt FeO8 with the labels of AFM-I: a net moment between -2 and +2 in the first twelve
iterations).  Under ``auto`` the loop holds, during its first iterations, the moment of every atom whose species
starts with an ``Initial_Spin_Polarization`` ``p`` at the sign of ``p`` and at least at a floor, by a penalty on the
local moments in the spirit of the constrained magnetic moments of Ma and Dudarev (Phys. Rev. B 91, 054420 (2015)) and
of ABINIT (Gonze et al., J. Chem. Theory Comput. 18, 6099 (2022)), and releases it afterwards, so that the state it
converges to is a state of the unconstrained functional:

* the moment of atom ``I`` is ``M_I = int w_I (n_up - n_down)``, with ``w_I`` a smooth sphere about the atom (radius
  the smaller of :data:`RADIUS` and half the distance to the nearest other atom, flat to :data:`FLAT` of it, then a
  cosine step to zero);
* the penalty ``E_c = LAMBDA sum_I max(0, m_I - s_I M_I)^2`` (``s_I`` the sign of ``p``, ``m_I`` the floor
  ``min(FLOOR_FRACTION |p| Z_I, FLOOR_CAP)`` with ``Z_I`` the valence charge of the pseudopotential) adds
  ``+- sum_I g_I w_I`` to the output potentials of the up and the down channel that the mixer takes
  (``g_I = dE_c / dM_I``), not to the residual or the energies the iteration reports;
* the loop holds the penalty for at least :data:`MINIMUM` iterations and releases it after the first iteration from
  there where no atom is below its floor and the weighted residual is below :data:`RELEASE_RESIDUAL`, at the latest
  after :data:`WINDOW` iterations; at the release the history of the mixer starts again (it holds outputs of the
  penalized functional), and no iteration converges before it.

The penalty steers the path, not the end: the converged state is a self-consistent state of the plain functional, but
the one in the basin of the start's pattern, which need not be the lowest (bcc Cr16 with LDA+U and the labels of the
B2 pattern: the labelled order lies 0.31 Ry above the lowest state found).  ``off`` (the default): the loop as before,
bit for bit.

Units Ry, bohr; moments in bohr magnetons (electrons).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

SWITCH = "PARSEC_SPIN_CONSTRAINED_START"
_SETTINGS = ("auto", "off")
#: The value of :data:`SWITCH` where none is named.
DEFAULT = "off"
#: The largest radius (bohr) of the sphere of an atom's moment, and the fraction of it where the weight is still one.
RADIUS = 2.0
FLAT = 0.75
#: The strength of the penalty (Ry per bohr magneton squared): a moment one bohr magneton below its floor shifts the
#: channel potentials in its sphere by 0.2 Ry against each other.
LAMBDA = 0.1
#: The floor of an atom's moment: this fraction of ``|p| Z`` (the moment of a start polarization ``p`` of the valence
#: charge ``Z``), at most :data:`FLOOR_CAP` bohr magnetons.
FLOOR_FRACTION = 0.5
FLOOR_CAP = 1.0
#: The penalty is held for at least MINIMUM iterations and at most WINDOW; it is released from MINIMUM on at the first
#: iteration where no atom is below its floor and the weighted residual is below RELEASE_RESIDUAL (Ry).
MINIMUM = 3
WINDOW = 12
RELEASE_RESIDUAL = 1.0e-2


def spin_constrained_start_setting() -> str:
    """``PARSEC_SPIN_CONSTRAINED_START``: ``auto`` holds the local moments of the atoms with a start polarization in
    the first iterations of a collinear spin loop (this module); ``off`` (the default) keeps the loop as before.
    Another value is an error before the SCF."""

    text = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be auto or off, not {text!r}")
    return text


def _world_size() -> int:
    """The ranks of an MPI run of this process (1 where mpi4py was not imported)."""

    import sys

    module = sys.modules.get("mpi4py.MPI")
    if module is None:
        return 1
    try:
        return int(module.COMM_WORLD.Get_size())
    except Exception:  # pragma: no cover - an MPI library that does not answer
        return 1


def sphere_weights(coordinates, position, radius: float, lattice_vectors=None) -> tuple[np.ndarray, np.ndarray]:
    """``(points, weights)`` of the smooth sphere of ``radius`` about ``position`` on the grid ``coordinates`` (the
    nearest image of the atom in a periodic cell: the sphere is smaller than half of every cell vector here)."""

    from itertools import product

    coordinates = np.asarray(coordinates, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64).reshape(3)
    best = np.full(coordinates.shape[0], np.inf)
    shifts = [np.zeros(3)]
    if lattice_vectors is not None:
        vectors = np.asarray(lattice_vectors, dtype=np.float64)
        shifts = [np.asarray(cell, dtype=np.float64) @ vectors for cell in product((-1, 0, 1), repeat=3)]
    for shift in shifts:
        distance = np.sqrt(np.sum((coordinates - (position + shift)) ** 2, axis=1))
        np.minimum(best, distance, out=best)
    points = np.flatnonzero(best < radius)
    x = best[points] / float(radius)
    weights = np.where(x <= FLAT, 1.0, 0.5 * (1.0 + np.cos(np.pi * (x - FLAT) / (1.0 - FLAT))))
    return points.astype(np.int64), weights.astype(np.float64)


def _nearest_distances(positions, lattice_vectors=None) -> np.ndarray:
    from itertools import product

    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    shifts = [np.zeros(3)]
    if lattice_vectors is not None:
        vectors = np.asarray(lattice_vectors, dtype=np.float64)
        shifts = [np.asarray(cell, dtype=np.float64) @ vectors for cell in product((-1, 0, 1), repeat=3)]
    nearest = np.full(len(positions), np.inf)
    for index, position in enumerate(positions):
        for other, partner in enumerate(positions):
            for shift in shifts:
                if other == index and not np.any(shift):
                    continue
                nearest[index] = min(nearest[index], float(np.linalg.norm(partner + shift - position)))
    return nearest


@dataclass
class MomentConstraint:
    """The penalty of one spin loop (the module text): the spheres, signs and floors of the constrained atoms."""

    points: list
    weights: list
    signs: np.ndarray
    floors: np.ndarray
    volume_element: float
    size: int
    to_internal: object = None
    to_public: object = None
    active: bool = True
    released_at: int | None = None
    held: int = 0
    # the moments of the constrained atoms and their penalty after every held iteration
    log: list = field(default_factory=list)

    @classmethod
    def for_loop(cls, system, *, warm_start=None, exchange_term=None, adapter=None) -> "MomentConstraint | None":
        """The constraint of a loop on ``system`` under ``auto``: ``None`` under ``off``, for a warm start (a later
        structure or a restart), with ``occup.in``, a hybrid's inner loop, on the ranks of an MPI run, or where no
        species starts with a polarization."""

        if spin_constrained_start_setting() != "auto" or warm_start is not None or exchange_term is not None:
            return None
        if _world_size() > 1:
            # (the ranks of an MPI run keep the loop of off: not measured there)
            return None
        reference = getattr(system, "reference", system)
        settings = reference.input.scf
        if settings.fixed_occupations is not None:
            return None
        specifications = reference.input.pseudopotentials
        atoms = tuple(reference.atoms)
        starts = np.asarray(
            [float(getattr(specifications.get(atom.symbol), "initial_spin_polarization", 0.0) or 0.0)
             for atom in atoms],
            dtype=np.float64,
        )
        chosen = np.flatnonzero(starts != 0.0)
        if chosen.size == 0:
            return None
        grid = reference.grid
        lattice = getattr(getattr(reference.input, "periodic_cell", None), "lattice_vectors", None)
        positions = np.asarray([atom.position for atom in atoms], dtype=np.float64)
        nearest = _nearest_distances(positions, lattice) if len(atoms) > 1 else np.full(1, np.inf)
        if lattice is not None:
            # (the sphere must not reach its own image)
            lengths = np.linalg.norm(np.asarray(lattice, dtype=np.float64), axis=1)
            nearest = np.minimum(nearest, float(np.min(lengths)))
        points, weights, floors = [], [], []
        pseudopotentials = reference.pseudopotentials
        for index in chosen:
            radius = min(RADIUS, 0.5 * float(nearest[index]))
            found, values = sphere_weights(grid.coordinates, positions[index], radius, lattice)
            points.append(found)
            weights.append(values)
            charge = float(getattr(pseudopotentials[atoms[index].symbol], "ionic_charge", 0.0))
            floors.append(min(FLOOR_FRACTION * abs(float(starts[index])) * charge, FLOOR_CAP))
        reduced = adapter is not None
        return cls(
            points=points,
            weights=weights,
            signs=np.sign(starts[chosen]),
            floors=np.asarray(floors, dtype=np.float64),
            volume_element=float(grid.volume_element),
            size=int(grid.size),
            to_internal=(adapter.from_full if reduced else None),
            to_public=(adapter.to_full if reduced else None),
        )

    def moments(self, densities) -> np.ndarray:
        """``M_I`` of the constrained atoms from the channel densities (full grid or the fields of the sectors)."""

        up, down = (np.asarray(self.to_public(values) if self.to_public is not None else values, dtype=np.float64)
                    .reshape(-1) for values in densities)
        moment = up - down
        return np.asarray([float(np.dot(w, moment[p])) * self.volume_element
                           for p, w in zip(self.points, self.weights)])

    def outputs_for_mixer(self, outputs, densities):
        """The output potentials of both channels the mixer takes while the penalty is held: ``outputs`` with
        ``+- sum_I g_I w_I`` (the arrays given where it is not held)."""

        if not self.active:
            return outputs
        moments = self.moments(densities)
        deficit = np.maximum(0.0, self.floors - self.signs * moments)
        # dE_c/dM_I = -2 lambda s_I deficit_I
        slopes = -2.0 * LAMBDA * self.signs * deficit
        self.log.append((moments.copy(), float(LAMBDA * np.sum(deficit ** 2))))
        self.held += 1
        if not np.any(slopes):
            return outputs
        field_values = np.zeros(self.size, dtype=np.float64)
        for p, w, g in zip(self.points, self.weights, slopes):
            if g:
                field_values[p] += g * w
        if self.to_internal is not None:
            field_values = self.to_internal(field_values)
        return [outputs[0] + field_values, outputs[1] - field_values]

    def holds(self) -> bool:
        """Whether the penalty is held in this iteration (no iteration converges then)."""

        return self.active

    def after_iteration(self, iteration: int, residual: float, mixer) -> bool:
        """Release the penalty after ``iteration`` where the module text says so (the history of ``mixer`` starts
        again); whether it was released here."""

        if not self.active:
            return False
        below = bool(self.log) and bool(np.any(self.signs * self.log[-1][0] < self.floors))
        if int(iteration) >= WINDOW or (int(iteration) >= MINIMUM and not below and float(residual) < RELEASE_RESIDUAL):
            self.active = False
            self.released_at = int(iteration)
            reset = getattr(mixer, "reset", None)
            if callable(reset):
                reset()
            return True
        return False

    def note_lines(self) -> tuple[str, ...]:
        """The text of the NOTE of a release."""

        if not self.log:
            return ()
        moments = self.log[-1][0]
        shown = " ".join(f"{value:+.2f}" for value in moments[:12]) + (" ..." if moments.size > 12 else "")
        return (
            f"{self.signs.size} atom(s) held at the signs of their start polarizations with moments of at least "
            + " ".join(f"{value:.2f}" for value in np.unique(self.floors)[:4])
            + f" bohr magnetons (penalty {LAMBDA:g} Ry per bohr magneton squared, spheres of at most {RADIUS:g} bohr)",
            f"moments at the release (bohr magnetons): {shown}",
        )


def constraint_record(constraint: MomentConstraint):
    """The NOTE of the release of the penalty (route ``spin_constrained``)."""

    from parsec_python.models import SpinSectorFallbackRecord

    return SpinSectorFallbackRecord(
        stage=f"iteration {constraint.released_at}",
        largest_fractional_occupation=0.0,
        tolerance=0.0,
        multiplets=constraint.note_lines(),
        reason=(f"{SWITCH}=auto: the local moments were held for the first {constraint.held} iteration(s) and are "
                f"free from iteration {int(constraint.released_at) + 1} on (the mixer starts again there)"),
        measure="",
        route="spin_constrained",
    )


__all__ = [
    "DEFAULT",
    "MomentConstraint",
    "SWITCH",
    "constraint_record",
    "spin_constrained_start_setting",
    "sphere_weights",
]
