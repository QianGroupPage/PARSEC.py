"""The stability test of the state of a collinear spin run in the symmetry sectors (``PARSEC_SPIN_SECTOR_STABILITY``).

The sectors of a spin-polarized cluster or Gamma cell (``Spin_Symmetry_Sectors``, :mod:`.spin_sectors`) hold the
channel densities and potentials in the symmetric form of the point group ``G`` of the atoms on the grid.  A loop in
them converges to a self-consistent state of that symmetry, a stationary point of the free energy that need not be a
minimum: the symmetric ensemble of a partly filled degenerate level (a half-filled e_g pair of bcc Mn2 with
antiparallel start moments, the doublet of charged fcc Cr4) lies above a state that splits it, and an
antiferromagnetic dimer can keep a symmetric moment pattern above one that breaks it.  The guard of the sectors
leaves them for the full grid where a level is partly filled (tests 1 and 3 of :mod:`.spin_sectors`), and the full
grid then starts again from the atomic densities; where the partners lie in one sector the guard keeps the state with
a note (``PARSEC_SPIN_GUARD_DOUBLETS``).

Under ``auto`` the loop in the sectors goes on where tests 1 and 3 would stop it, and where one of them would have
stopped it, where the doublet note would be printed, or where the species start with polarizations of opposite sign
(antiferromagnetic labels), its converged state is tested on the full grid, as the stability test of the
non-collinear k-point sectors does (:mod:`.noncollinear_stability`, ``PARSEC_NONCOLLINEAR_SECTOR_STABILITY``):

* ``x = (V_up, V_down)`` is the input of the last step of the loop, averaged over ``G`` (:class:`OrbitSymmetry`: the
  average over the orbits of the grid points under the operations of test 2 of the guard, ``atom_group_images``),
  and ``F`` one SCF step of both channels on the full grid (:class:`FullGridSpinStep`: the levels and orbitals of each
  channel from :data:`PASSES` SUBSPACE steps of its eigensolver started from the orbitals of the sectors on the full
  grid, one Fermi level, the densities, the Hartree and exchange-correlation potentials).  ``F`` commutes with ``G``,
  so its Jacobian ``J`` maps the perturbations that break ``G`` onto themselves; the state is a minimum along them
  where every eigenvalue of ``J`` on them is below 1 (Herbst and Levitt 2022: the Hessian of the free energy at a
  self-consistent state has the inertia of ``1 - K chi_0``), and the free energy goes down along a direction that
  breaks ``G`` where one is above 1.  :func:`response_stability` takes Arnoldi steps on ``J`` with the adaptive stop
  of the non-collinear test (``noncollinear_stability.MINIMUM_STEPS``, ``WINDOW``, ``CONVERGENCE``, ``CLEAR``,
  ``STEPS``) and its bound :data:`BOUND`; the first direction is the part that breaks ``G`` of a seeded random field
  times the density of each channel (:func:`first_direction`).
* An unstable state: the free energy of one SCF step (the Mermin free energy of its density matrix, an upper bound of
  the lowest free energy) along the top Ritz vector (``noncollinear_stability.line_search``) and at the flip patterns
  of the top Ritz vectors (:func:`flip_pattern`: the moments of one of the two groups of atoms that a soft mode moves
  against each other turned over); where no point lies ``GAIN`` below the state of the sectors that state is kept,
  else the loop on the full grid continues from the lowest point with the orbitals of the step there, stopped by
  ``noncollinear_stability.ContinuationWatch`` where its free energy has not been ``GAIN`` below the sectors' for
  ``CONTINUATION_WINDOW`` iterations, and a converged state below that of the sectors is the result (an unconverged
  one never replaces anything).
* A stable state is kept.
* Where a guard test was put aside, the result of ``off`` is that of the guard's route (the full grid from the atomic
  densities, or the abelian sectors): that route runs after the test as under ``off``, and its result is kept unless
  the continuation converged to a state with a lower free energy (by ``CONTINUATION_MARGIN``), or that route did not
  converge where the continuation did.  So the result is never above that of ``off`` and never unconverged where
  that of ``off`` converged; such a run costs ``off`` plus the loop in the sectors and the test.
* A loop in the sectors that does not converge, a test that cannot be made, and a test or loop on the full grid that
  does not fit beside the sectors in device memory go the guard's route of ``off``.
* The NOTE of a continued state gives the moments of the atoms by label before and after, and says where they no
  longer follow the signs of the start polarizations of the labels (:func:`labelled_moments`).
* With LDA+U (the opt-in spin sectors of ``PARSEC_LDAU_SPIN_SECTORS``) the occupation matrices of both channels follow
  the potentials in the input of a step (:class:`CombinedSymmetry`, :class:`HubbardAverage`), and the response to the
  perturbations that keep the group is measured as well (:class:`WithinSymmetry`, reported in the NOTE).  Under
  ``PARSEC_SPIN_STABILITY_LDAU=auto`` (:func:`spin_stability_ldau_setting`, the default) an unstable state is followed
  as without LDA+U: the free energy of one step counts the term of the occupation matrices of its orbitals
  (:meth:`FullGridSpinStep.hubbard_energy`), a flip pattern exchanges the matrices of the two channels on the atoms it
  turns over (:func:`combined_flip_pattern`), and the loop on the full grid continues with the matrices of the lowest
  point in the input of its first iteration (``SCFWarmStart.hubbard_occupations``); ``off``: no line search, an
  unstable state is kept with a NOTE, as before.

``off`` (the default): tests 1 and 3 send the run to the full grid and the note keeps a doublet, bit for bit as
before.  The driver side is :meth:`parsec_python.acceleration.driver._SpinSectorFallback.run`.

Units Ry, bohr.  Nothing here prints or opens files.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .noncollinear_stability import (
    CLEAR,
    CONTINUATION_WINDOW,
    CONVERGENCE,
    GAIN,
    KICK,
    LINE_FIRST,
    LINE_LARGEST,
    LINE_PASSES,
    MINIMUM_STEPS,
    NEAR,
    PATTERN_PASSES,
    PATTERN_VECTORS,
    STEPS,
    WINDOW,
    ContinuationWatch,
    LineReport,
    flip_pattern as _vector_flip_pattern,
    line_search,
    nearest_atoms,
)

SWITCH = "PARSEC_SPIN_SECTOR_STABILITY"
_SETTINGS = ("auto", "off")
#: The value of :data:`SWITCH` where none is named.
DEFAULT = "off"
#: SUBSPACE steps of the eigensolver of each channel per probe, from the states at the centre.
PASSES = 1
#: SUBSPACE steps at the centre after the orbitals of the sectors were taken over (the columns the sectors did not list
#: start random), and the most by which a level of the full grid there may differ from that of the sectors (Ry).
CENTRE_PASSES = 3
CENTRE_LEVEL_TOLERANCE = 1.0e-4
#: The largest eigenvalue of the response from which the state is unstable (1 and the accuracy of one step per probe).
BOUND = 1.02
#: The free energy (Ry) by which the converged state of the loop on the full grid must lie below that of the sectors to
#: replace it.
CONTINUATION_MARGIN = 1.0e-6
#: Whether test 1 of the guard (a partly filled multiplet of the start Hamiltonian) puts its report aside too, so
#: that the loop converges in the sectors and its state is tested (else it sends the run to the full grid as before).
DEFER_START = True
#: The seed of the random part of the first direction.
SEED = 20261127
#: The moment (bohr magnetons) of an atom from which its sign counts in :func:`labelled_moments`.
MOMENT_THRESHOLD = 0.1
#: Boltzmann's constant in Ry/K.
KELVIN_RY = 6.33327186e-06


def spin_sector_stability_setting() -> str:
    """``PARSEC_SPIN_SECTOR_STABILITY``: ``auto`` tests the converged state of a collinear spin run in the sectors on
    the full grid where tests 1 or 3 of the guard would leave them, where the doublet note would be printed, or where
    the species start with polarizations of opposite sign, and continues on the full grid from an unstable state (this
    module); ``off`` (the default) keeps the guard as before, bit for bit.  Another value is an error before the
    SCF (this also checks :data:`LDAU_SWITCH` and ``PARSEC_SPIN_STABILITY_KPOINTS``)."""

    text = os.environ.get(SWITCH, DEFAULT).strip().lower() or DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{SWITCH} must be auto or off, not {text!r}")
    spin_stability_ldau_setting()
    from .kpoint_spin_stability import spin_stability_kpoints_setting

    spin_stability_kpoints_setting()
    return text


#: Whether the stability tests of the collinear spin loops follow an unstable state with LDA+U (line search, flip
#: patterns, continuation with the occupation matrices) and whether the test of the full grid takes LDA+U runs.
LDAU_SWITCH = "PARSEC_SPIN_STABILITY_LDAU"
LDAU_DEFAULT = "auto"


def hubbard_line_search(projectors) -> bool:
    """Whether the tests follow an unstable state of the LDA+U ``projectors`` (``HubbardProjectors``; ``None``: no
    LDA+U) with the line search, the flip patterns and the continuation: under ``PARSEC_SPIN_STABILITY_LDAU=auto`` and
    where every ``J`` is zero.  With ``J`` the energy of the term (``hubbard_terms``, ``calcden.f90z`` of PARSEC 1.5) is
    not the integral of its potential matrices (NiO-like ``U`` 6.4 eV, ``J`` 0.9 eV: ``dE_U/dN - D`` up to 0.057 Ry), so
    the free energy of one step is not stationary at a self-consistent state and its line would gain to first order."""

    if projectors is None:
        return True
    if spin_stability_ldau_setting() != "auto":
        return False
    return not bool(np.any(np.asarray(getattr(projectors, "hubbard_j", 0.0), dtype=np.float64) != 0.0))


def spin_stability_ldau_setting() -> str:
    """``PARSEC_SPIN_STABILITY_LDAU``: what the opt-in stability tests of the collinear spin loops
    (``PARSEC_SPIN_SECTOR_STABILITY``, ``PARSEC_SPIN_FULL_GRID_STABILITY``) do with LDA+U.  ``auto`` (the default; it
    acts only where one of those tests runs): an unstable state with LDA+U gets the line search and flip patterns and is
    continued as one without it, the occupation matrices of both channels in the input of every step and of the first
    iteration of the continuation, and the test of the full grid takes LDA+U runs (:mod:`.full_grid_stability`).
    ``off``: the test of the sectors makes no line search with LDA+U (an unstable state is kept with a NOTE) and the
    test of the full grid declines LDA+U, as before.  Another value is an error before the SCF."""

    text = os.environ.get(LDAU_SWITCH, LDAU_DEFAULT).strip().lower() or LDAU_DEFAULT
    if text not in _SETTINGS:
        raise ValueError(f"{LDAU_SWITCH} must be auto or off, not {text!r}")
    return text


class OrbitSymmetry:
    """The average of fields of ``channels`` channels (one array, channel after channel) over a group of grid
    operations: the average over the orbits of the grid points, which the row maps of generators of the group give
    (``rows[i]`` the grid row of the image of point ``i``; :func:`.spin_sectors.atom_group_images`).  For a group that
    acts on the points by permutations the average over the group is that over the orbits."""

    def __init__(self, size: int, generators, channels: int = 2) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        size = int(size)
        rows = [np.asarray(item, dtype=np.int64).reshape(-1) for item in generators]
        for item in rows:
            if item.size != size:
                raise ValueError("a row map of the group does not match the grid")
        self.size = size
        self.channels = int(channels)
        self.generators = len(rows)
        if rows:
            start = np.concatenate([np.arange(size, dtype=np.int64)] * len(rows))
            end = np.concatenate(rows)
            graph = coo_matrix((np.ones(start.size, dtype=np.int8), (start, end)), shape=(size, size)).tocsr()
            count, labels = connected_components(graph, directed=True, connection="weak")
        else:
            count, labels = size, np.arange(size)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.orbits = int(count)
        self.counts = np.bincount(self.labels, minlength=self.orbits).astype(np.float64)

    def _one(self, values: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.labels, weights=values, minlength=self.orbits)
        return (sums / self.counts)[self.labels]

    def symmetric(self, combined: np.ndarray) -> np.ndarray:
        """The average over the group of every channel of ``combined``."""

        combined = np.asarray(combined, dtype=np.float64).reshape(self.channels, self.size)
        return np.concatenate([self._one(row) for row in combined])

    def breaking(self, combined: np.ndarray) -> np.ndarray:
        """The part of ``combined`` that breaks the group."""

        combined = np.asarray(combined, dtype=np.float64).reshape(-1)
        return combined - self.symmetric(combined)


class HubbardAverage:
    """The average over the group of :class:`OrbitSymmetry` (the row maps of its generators) of the LDA+U occupation
    matrices ``(channels, atoms, 5, 5)`` of the atoms of ``projectors`` (``HubbardProjectors``).

    A generator moves the projector columns of an atom ``a`` onto those of an atom ``b``, ``P_g phi_a = phi_b D``
    (``D`` the 5 x 5 least-squares solution on the columns of ``b``, orthogonal for an operation of the atoms), and an
    occupation matrix with it, ``N_b <- D N_a D^T``; the average over the generated group is the limit of repeated
    averages over the generators and the identity (the fixed points are the invariant matrices)."""

    #: The largest deviation of a ``D`` from an orthogonal matrix (else the operation does not carry the projectors).
    TOLERANCE = 1.0e-6

    def __init__(self, projectors, generators, *, iterations: int = 500, tolerance: float = 1.0e-13) -> None:
        import scipy.sparse as sp

        from parsec_python.Hamiltonian.hubbard import HUBBARD_ORBITALS

        columns = sp.csc_matrix(projectors.projectors)
        atoms = int(projectors.atom_count)
        size = HUBBARD_ORBITALS
        gram = (columns.T @ columns).toarray()
        self.atoms = atoms
        self.maps = []
        for rows in generators:
            rows = np.asarray(rows, dtype=np.int64).reshape(-1)
            moved = sp.csc_matrix((columns.data, rows[columns.indices], columns.indptr), shape=columns.shape)
            overlaps = (columns.T @ moved).toarray()
            images = np.empty(atoms, dtype=np.int64)
            matrices = np.empty((atoms, size, size))
            for a in range(atoms):
                block = overlaps[:, size * a:size * (a + 1)]
                weights = [float(np.linalg.norm(block[size * b:size * (b + 1)])) for b in range(atoms)]
                b = int(np.argmax(weights))
                local = gram[size * b:size * (b + 1), size * b:size * (b + 1)]
                matrix = np.linalg.solve(local, block[size * b:size * (b + 1)])
                if float(np.max(np.abs(matrix.T @ matrix - np.eye(size)))) > self.TOLERANCE:
                    raise ValueError("an operation of the group does not carry the LDA+U projectors onto each other")
                images[a] = b
                matrices[a] = matrix
            self.maps.append((images, matrices))
        self.iterations = int(iterations)
        self.tolerance = float(tolerance)

    def _moved(self, matrices, images, rotations):
        moved = np.empty_like(matrices)
        moved[:, images] = np.einsum("amk,cakl,anl->camn", rotations, matrices, rotations)
        return moved

    def symmetric(self, matrices) -> np.ndarray:
        values = np.asarray(matrices, dtype=np.float64)
        if not self.maps:
            return values.copy()
        for _ in range(self.iterations):
            total = values.copy()
            for images, rotations in self.maps:
                total += self._moved(values, images, rotations)
            updated = total / (1 + len(self.maps))
            change = float(np.max(np.abs(updated - values), initial=0.0))
            values = updated
            if change <= self.tolerance:
                break
        return values


class CombinedSymmetry:
    """:class:`OrbitSymmetry` of the channel potentials followed by :class:`HubbardAverage` of the occupation matrices
    of both channels, on one array (the input of a step with LDA+U, :class:`FullGridSpinStep`)."""

    def __init__(self, orbit: OrbitSymmetry, average: HubbardAverage) -> None:
        self.orbit = orbit
        self.average = average
        self.size = orbit.size
        self.orbits = orbit.orbits
        self.generators = orbit.generators

    def symmetric(self, combined: np.ndarray) -> np.ndarray:
        values = np.asarray(combined, dtype=np.float64).reshape(-1)
        cut = self.orbit.channels * self.size
        matrices = values[cut:].reshape(self.orbit.channels, self.average.atoms, 5, 5)
        return np.concatenate([self.orbit.symmetric(values[:cut]), self.average.symmetric(matrices).reshape(-1)])

    def breaking(self, combined: np.ndarray) -> np.ndarray:
        combined = np.asarray(combined, dtype=np.float64).reshape(-1)
        return combined - self.symmetric(combined)


class WithinSymmetry:
    """The perturbations that keep the group of ``symmetry`` (its symmetric part) as the space of
    :func:`response_stability`: a state that is a saddle within the symmetry it keeps (an order of the moments that
    the operations allow, the collapse of an order) shows there."""

    def __init__(self, symmetry) -> None:
        self.inner = symmetry
        self.orbits = symmetry.orbits
        self.generators = symmetry.generators

    def symmetric(self, combined: np.ndarray) -> np.ndarray:
        return np.asarray(combined, dtype=np.float64).reshape(-1).copy()

    def breaking(self, combined: np.ndarray) -> np.ndarray:
        return self.inner.symmetric(combined)


@dataclass
class SpinStabilityReport:
    """What :func:`response_stability` found: ``largest`` the largest real part of the Ritz values of the response
    after the last probe, ``history`` that after every probe, ``ritz`` the real parts of the last Ritz values (largest
    first), ``probes`` the probes made, ``seconds`` the time, ``vector`` the Ritz vector of the largest Ritz value
    (largest entry 1) and ``others`` those of the next ones (up to ``PATTERN_VECTORS`` in all), ``centre`` the
    symmetric input they belong to; ``converged`` whether the largest Ritz value settled within the probes."""

    largest: float
    history: tuple[float, ...]
    ritz: tuple[float, ...]
    probes: int
    seconds: float
    orbits: int = 0
    generators: int = 0
    bound: float = BOUND
    passes: int = PASSES
    vector: np.ndarray | None = None
    centre: np.ndarray | None = None
    others: tuple = ()
    converged: bool = True
    # the largest difference (Ry) of the levels of the full grid at the centre from those of the sectors, up to the
    # Fermi level plus a window
    centre_deviation: float = 0.0

    @property
    def unstable(self) -> bool:
        return not self.largest < self.bound

    def text(self) -> str:
        return (
            f"largest eigenvalue {self.largest:.4f} of the SCF response to perturbations of the channel potentials "
            f"that break the point group of the sectors (unstable from {self.bound:g}; {self.probes} probes of "
            f"{self.passes} eigensolver step(s) of both channels on the full grid, Ritz values "
            + " ".join(f"{value:.3f}" for value in self.ritz[:4])
            + ("" if self.converged else "; not converged within the probes")
            + f"; the levels of the full grid at the state of the sectors within {self.centre_deviation:.1e} Ry of"
            f" theirs; {self.seconds:.2f} s)"
        )


def first_direction(symmetry: OrbitSymmetry, densities, seed: int = SEED) -> np.ndarray:
    """The part that breaks the group of a seeded random field times the density of each channel, and of the same
    field on the moment density (one array of both channels; zero where nothing breaks the group)."""

    densities = [np.asarray(item, dtype=np.float64).reshape(-1) for item in densities]
    scale = max(max(float(np.max(np.abs(item), initial=0.0)) for item in densities), 1.0e-30)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(densities), densities[0].size))
    field = np.concatenate([noise[index] * densities[index] / scale for index in range(len(densities))])
    if len(densities) == 2:
        moment = (densities[0] - densities[1]) / scale
        common = rng.standard_normal(moment.size) * np.abs(moment)
        field = field + np.concatenate([common, -common])
    return symmetry.breaking(field)


def within_direction(symmetry: OrbitSymmetry, densities, seed: int = SEED + 1) -> np.ndarray:
    """The symmetric part of the seeded field of :func:`first_direction` (a perturbation that keeps the group), the
    common shift of the channel potentials taken out."""

    densities = [np.asarray(item, dtype=np.float64).reshape(-1) for item in densities]
    scale = max(max(float(np.max(np.abs(item), initial=0.0)) for item in densities), 1.0e-30)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(densities), densities[0].size))
    field = np.concatenate([noise[index] * densities[index] / scale for index in range(len(densities))])
    if len(densities) == 2:
        moment = (densities[0] - densities[1]) / scale
        common = rng.standard_normal(moment.size) * np.abs(moment)
        field = field + np.concatenate([common, -common])
    field = symmetry.symmetric(field)
    return field - float(np.mean(field))


def response_stability(output, base: np.ndarray, symmetry: OrbitSymmetry, start: np.ndarray, *,
                       kick: float | None = None, steps: int | None = None,
                       reference: np.ndarray | None = None) -> SpinStabilityReport:
    """The largest eigenvalue of the response of one SCF step to perturbations that break the group of ``symmetry``
    at the input ``base`` (averaged over the group here) by Arnoldi steps from ``start`` (the plain inner product of
    the grid): ``output(x)`` is the output of one SCF step at the input ``x`` (the layout of ``base``), ``reference``
    that at the centre (its part that breaks the group, the noise of the eigensolver there, is taken from every
    probe; ``None``: none).  The steps stop at the first Ritz value from ``CLEAR`` (a Ritz value of the response is a
    lower bound of its largest eigenvalue), after at least ``MINIMUM_STEPS`` probes once the largest Ritz value moved
    by less than ``CONVERGENCE`` over the last ``WINDOW`` (a tenth of it from ``NEAR`` of the bound), or after
    ``steps`` (the report says it did not converge): the rules of
    :func:`.noncollinear_stability.sector_state_stability`."""

    started = time.perf_counter()
    kick = KICK if kick is None else float(kick)
    steps = STEPS if steps is None else int(steps)
    centre = symmetry.symmetric(base)
    noise = 0.0 if reference is None else symmetry.breaking(reference)
    start = symmetry.breaking(start)
    norm = float(np.linalg.norm(start))
    if not norm > 0.0:
        return SpinStabilityReport(float("-inf"), (), (), 0, time.perf_counter() - started, symmetry.orbits,
                                   symmetry.generators, centre=centre)
    basis = [start / norm]
    hessenberg = np.zeros((steps + 1, steps), dtype=np.float64)
    history: list[float] = []
    ritz = np.zeros(0)
    top = None
    following: list = []
    probes = 0
    converged = False
    for step in range(steps):
        direction = basis[step]
        size = float(kick) / max(float(np.max(np.abs(direction), initial=0.0)), 1.0e-30)
        result = np.asarray(output(centre + size * direction), dtype=np.float64).reshape(-1)
        probes += 1
        response = (symmetry.breaking(result) - noise) / size
        for _ in range(2):
            # (Gram-Schmidt twice)
            for row in range(step + 1):
                projection = float(np.dot(basis[row], response))
                hessenberg[row, step] += projection
                response = response - projection * basis[row]
        length = float(np.linalg.norm(response))
        hessenberg[step + 1, step] = length
        values, vectors = np.linalg.eig(hessenberg[: step + 1, : step + 1])
        order = np.argsort(values.real)[::-1]
        ritz = values.real[order]
        top = vectors[:, order[0]].real
        following = [vectors[:, index].real for index in order[1:PATTERN_VECTORS]]
        history.append(float(ritz[0]))
        if length <= 1.0e-12 * max(1.0, float(np.max(np.abs(hessenberg[: step + 1, : step + 1])))):
            converged = True
            break
        if ritz[0] >= CLEAR:
            converged = True
            break
        settled = CONVERGENCE if ritz[0] < NEAR * BOUND else 0.1 * CONVERGENCE
        if (
            len(history) >= max(MINIMUM_STEPS, WINDOW + 1)
            and max(history[-WINDOW - 1:]) - min(history[-WINDOW - 1:]) < settled
        ):
            converged = True
            break
        basis.append(response / length)
    vector = None
    others = []
    if top is not None:
        vector = np.zeros_like(centre)
        for weight, column in zip(top, basis):
            vector += float(weight) * column
        vector /= max(float(np.max(np.abs(vector))), 1.0e-300)
        for coefficients in following:
            other = np.zeros_like(centre)
            for weight, column in zip(coefficients, basis):
                other += float(weight) * column
            largest_entry = float(np.max(np.abs(other)))
            if largest_entry > 0.0:
                others.append(other / largest_entry)
    return SpinStabilityReport(
        largest=history[-1] if history else float("-inf"),
        history=tuple(history),
        ritz=tuple(float(value) for value in ritz),
        probes=probes,
        seconds=time.perf_counter() - started,
        orbits=symmetry.orbits,
        generators=symmetry.generators,
        vector=vector,
        centre=centre,
        others=tuple(others),
        converged=converged,
    )


def flip_pattern(centre: np.ndarray, vector: np.ndarray, labels: np.ndarray, atoms: int):
    """The collinear form of :func:`.noncollinear_stability.flip_pattern`: the moments of one of the two groups of
    atoms into which the change of the exchange field ``(dV_up - dV_down) / 2`` of the Ritz vector ``vector`` splits
    them turned over (``V_up`` and ``V_down`` exchanged on the grid points nearest to them), the smaller group (else
    the one the field change lowers); ``(input, turned atoms)`` or ``None``."""

    centre = np.asarray(centre, dtype=np.float64).reshape(2, -1)
    vector = np.asarray(vector, dtype=np.float64).reshape(2, -1)
    points = centre.shape[1]

    def as_field(pair):
        # (V, 0, 0, B) with V the mean of the channels and B half their difference
        return np.concatenate([0.5 * (pair[0] + pair[1]), np.zeros(2 * points), 0.5 * (pair[0] - pair[1])])

    found = _vector_flip_pattern(as_field(centre), as_field(vector), labels, atoms)
    if found is None:
        return None
    start, flipped = found
    potential = start[:points]
    field = start[3 * points:]
    return np.concatenate([potential + field, potential - field]), flipped


def combined_flip_pattern(centre: np.ndarray, vector: np.ndarray, labels: np.ndarray, atoms: int, points: int,
                          hubbard_atoms=None):
    """:func:`flip_pattern` of an input that holds the LDA+U occupation matrices ``(2, atoms, 5, 5)`` of both channels
    after the two channel potentials of ``points`` points (the layout of :class:`CombinedSymmetry`): the potentials as
    there, and the matrices of the two channels exchanged on every LDA+U atom it turns over (``hubbard_atoms[k]``: the
    atom of the ``k``-th LDA+U atom, ``HubbardProjectors.atom_indices``).  Without matrices (``hubbard_atoms`` ``None``)
    :func:`flip_pattern` itself."""

    centre = np.asarray(centre, dtype=np.float64).reshape(-1)
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if hubbard_atoms is None:
        return flip_pattern(centre, vector, labels, atoms)
    cut = 2 * int(points)
    found = flip_pattern(centre[:cut], vector[:cut], labels, atoms)
    if found is None:
        return None
    start, flipped = found
    matrices = centre[cut:].reshape(2, len(hubbard_atoms), 5, 5).copy()
    for index, atom in enumerate(hubbard_atoms):
        if bool(flipped[int(atom)]):
            matrices[:, index] = matrices[::-1, index].copy()
    return np.concatenate([start, matrices.reshape(-1)]), flipped


def labelled_moments(coordinates, positions, labels, starts, densities, volume_element: float, lattice_vectors=None,
                     threshold: float = MOMENT_THRESHOLD) -> tuple[str, bool]:
    """The moments of the atoms (bohr magnetons: ``up - down`` summed over the grid points nearest to each atom,
    :func:`.noncollinear_stability.nearest_atoms`) by label, as text, and whether they keep the order of the labels:
    every atom whose label starts with a nonzero ``Initial_Spin_Polarization`` (``starts``, one per atom) has a moment
    of at least ``threshold`` whose sign is that of its start, or the opposite for every such atom (an order turned as
    a whole is the same order).  A label of at most four atoms lists them, a larger one its range and mean."""

    partition = nearest_atoms(coordinates, positions, lattice_vectors)
    up, down = (np.asarray(item, dtype=np.float64).reshape(-1) for item in densities)
    moments = np.bincount(partition, weights=up - down, minlength=len(positions)) * float(volume_element)
    starts = np.asarray(starts, dtype=np.float64)
    parts = []
    for label in dict.fromkeys(labels):
        chosen = np.array([index for index, name in enumerate(labels) if name == label], dtype=np.int64)
        values = moments[chosen]
        start = float(starts[chosen[0]])
        if values.size <= 4:
            shown = " ".join(f"{value:+.2f}" for value in values)
        else:
            shown = (f"{values.size} atoms from {float(np.min(values)):+.2f} to {float(np.max(values)):+.2f}, "
                     f"mean {float(np.mean(values)):+.2f}")
        parts.append(f"{label} (start {start:+g}) {shown}")
    expected = np.sign(starts)
    read = expected != 0.0
    found = np.where(np.abs(moments) >= threshold, np.sign(moments), 0.0)
    kept = (not np.any(read)) or any(bool(np.all(found[read] == sign * expected[read])) for sign in (1.0, -1.0))
    return "; ".join(parts), bool(kept)


def spin_free_energy(total: float, occupations, temperature: float) -> float:
    """``E - TS`` of the two channels' occupations (one electron per state at most) at the Fermi temperature."""

    energy = float(total)
    if not temperature > 0.0:
        return energy
    entropy = 0.0
    for values in occupations:
        f = np.asarray(values, dtype=np.float64).reshape(-1)
        clipped = np.clip(f, 1.0e-300, 1.0 - 1.0e-16)
        terms = clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped)
        entropy += float(np.sum(np.where((f <= 0.0) | (f >= 1.0), 0.0, terms)))
    return energy + KELVIN_RY * float(temperature) * entropy


def host_states(states):
    """Host copies of the device subspace states of both channels of a loop (``CuPyEigvalDeviceState``, the eigensolver
    states of its result), ``None`` where one is missing: what a result keeps of its eigensolvers when its system goes
    (:func:`adopt_states`)."""

    from dataclasses import replace

    if states is None or any(state is None or getattr(state, "subspace", None) is None for state in states):
        return None
    from ..backends.cupy import require_cupy

    cp, _ = require_cupy()
    return tuple(
        replace(state, subspace=replace(
            state.subspace, vectors=np.asfortranarray(cp.asnumpy(state.subspace.vectors)),
            eigenvalues=np.asarray(cp.asnumpy(state.subspace.eigenvalues)), ritz_workspace=None,
        ))
        for state in states
    )


def adopt_states(system, states):
    """The persistent eigensolvers of both channels of the full-grid ``system`` (``backends.cupy_runtime.
    CuPySCFEigensolver``, made where they have not solved yet) hold device copies of ``states`` (of
    :func:`host_states`) in place of theirs; returns the states they hold, ``None`` where the system has no such
    eigensolvers.  Every later reader of the device state (the nonlocal forces, a warm start of the next structure)
    then reads the orbitals of ``states``."""

    from dataclasses import replace

    from parsec_python.SCF.single_point import eigval_settings_for, preconditioner_neighbors

    from ..backends.cupy import require_cupy
    from ..Eigensolvers.eigval import CuPyEigvalSolver

    for_channel = getattr(getattr(system, "eigenproblem_solver", None), "for_spin_channel", None)
    if not callable(for_channel) or states is None:
        return None
    channels = [for_channel(spin) for spin in range(len(states))]
    if not all(hasattr(channel, "operator") and hasattr(channel, "solver") for channel in channels):
        return None
    cp, _ = require_cupy()
    eigensolver = system.input.eigensolver
    held = []
    for channel, state in zip(channels, states):
        if channel.solver is None:
            channel.solver = CuPyEigvalSolver(
                channel.operator,
                settings=eigval_settings_for(
                    eigensolver, eigensolver.filter_degree, neighbors=preconditioner_neighbors(system, eigensolver)
                ),
                retain_vectors_on_device=True,
                compute_subspace_residuals=False,
            )
        channel.solver._state = None
        channel.solver._state = replace(state, subspace=replace(
            state.subspace, vectors=cp.asarray(state.subspace.vectors, dtype=cp.float64, order="F"),
            eigenvalues=cp.asarray(state.subspace.eigenvalues, dtype=cp.float64),
        ))
        held.append(channel.solver.device_state)
    return tuple(held)


class FullGridSpinStep:
    """One SCF step of both spin channels on a prepared full-grid accelerated system (a semilocal functional,
    Fermi-Dirac occupations): the levels of each channel from SUBSPACE steps of its eigensolver from the states it
    holds, one Fermi level, the densities, the Hartree potential of their sum and the exchange-correlation potentials.
    :meth:`take_orbitals` gives each channel's eigensolver the orbitals of the sectors on the full grid (completed by
    random columns to its working states, orthonormalized and rotated to Ritz vectors), :meth:`keep_centre` saves the
    states and :meth:`restore` puts them back before a probe."""

    def __init__(self, system, states: int, hartree_potential) -> None:
        from parsec_python.SCF.single_point import eigval_settings_for, preconditioner_neighbors
        from parsec_python.SCF.spin_polarized import _channel_solvers

        self.system = system
        self.states = int(states)
        self.settings = system.input.scf
        eigensolver = system.input.eigensolver
        self.eigval_settings = eigval_settings_for(
            eigensolver, eigensolver.filter_degree, neighbors=preconditioner_neighbors(system, eigensolver)
        )
        self.solvers = _channel_solvers(system.eigenproblem_solver)
        for channel in self.solvers:
            if not (hasattr(channel, "operator") and hasattr(channel, "solver")):
                # (the persistent device eigensolver of one GPU, backends.cupy_runtime.CuPySCFEigensolver)
                raise NotImplementedError(
                    f"the eigensolver of the full grid ({type(channel).__name__}) takes no orbitals from outside"
                )
        self.ionic_potential = np.asarray(system.ionic_potential, dtype=np.float64)
        self.hartree_potential = np.asarray(hartree_potential, dtype=np.float64)
        self.volume_element = float(system.grid.volume_element)
        self.temperature = float(self.settings.fermi_temperature_kelvin)
        self._centre = None
        self.last = None
        # LDA+U (the opt-in spin sectors of PARSEC_LDAU_SPIN_SECTORS): the occupation matrices of both channels
        # ``(2, atoms, 5, 5)`` follow the channel potentials in the input and the output of a step, as the loop takes
        # the term of an iteration from the orbitals of the one before (calcden.f90z)
        self.points = int(system.grid.size)
        self.hubbard = getattr(system, "hubbard", None)
        self.hubbard_device = getattr(system, "hubbard_device", None)
        if self.hubbard is not None and self.hubbard_device is None:
            raise NotImplementedError("LDA+U on a full grid whose device Hamiltonians do not hold the term")

    def hubbard_terms(self, combined):
        """The LDA+U terms (``HubbardTerms``) of the occupation matrices in ``combined`` (``None`` without LDA+U)."""

        if self.hubbard is None:
            return None
        from parsec_python.Hamiltonian.hubbard import HUBBARD_ORBITALS, hubbard_terms

        matrices = np.asarray(combined, dtype=np.float64).reshape(-1)[2 * self.points:]
        matrices = matrices.reshape(2, -1, HUBBARD_ORBITALS, HUBBARD_ORBITALS)
        return hubbard_terms(self.hubbard, [matrices[0], matrices[1]])

    def hubbard_energy(self, terms, matrices) -> float:
        """The LDA+U part of the free energy of the density matrix of one step: ``E_U[N_out] - Tr(D_in N_out)``, with
        ``N_out`` the occupation matrices of its orbitals (``matrices``, one ``(atoms, 5, 5)`` per channel) and ``D_in``
        the potential matrices of its input (``terms``), whose term the levels of the step hold (their band energy
        counts ``Tr(D_in N_out)``).  ``HubbardTerms.energy`` is ``E_U[N] - Tr(D[N] N)`` (``etot_plusu``), so ``E_U[N_out]``
        is the energy of the terms of ``N_out`` plus their ``band_energy``; at a self-consistent state the sum is the
        loop's ``etot_plusu``."""

        from parsec_python.Hamiltonian.hubbard import hubbard_terms

        found = hubbard_terms(self.hubbard, [np.asarray(item, dtype=np.float64) for item in matrices])
        applied = 0.0
        if terms is not None:
            applied = float(
                2.0 / found.spin_count * np.einsum("samk,samk->", terms.potentials, found.occupations)
            )
        return float(found.energy + found.band_energy - applied)

    def _channel_solver(self, spin: int):
        """The persistent eigensolver of channel ``spin`` (made here before its first solve)."""

        from ..Eigensolvers.eigval import CuPyEigvalSolver

        channel = self.solvers[spin]
        if channel.solver is None:
            channel.solver = CuPyEigvalSolver(
                channel.operator,
                settings=self.eigval_settings,
                retain_vectors_on_device=True,
                compute_subspace_residuals=False,
            )
        return channel.solver

    def _operator(self, potential, spin: int = 0, terms=None):
        if self.hubbard is None:
            bound = self.system.hamiltonian(np.asarray(potential, dtype=np.float64))
        else:
            from parsec_python.Hamiltonian.hubbard import hubbard_operator

            bound = self.system.hamiltonian(
                np.asarray(potential, dtype=np.float64), hubbard_operator(self.hubbard, terms, spin)
            )
        factory = getattr(bound, "as_eigensolver_operator", bound.as_linear_operator)
        return factory()

    def take_orbitals(self, orbitals, potentials, seed: int = SEED, terms=None) -> None:
        """The orbitals of the sectors on the full grid (``orbitals``: one host or device ``(n, states)`` array per
        channel) as the states of each channel's eigensolver at the potentials of the sectors (``potentials``; with
        LDA+U the terms ``terms`` of the sectors' occupation matrices)."""

        from ..backends.cupy import require_cupy
        from ..Eigensolvers.eigval import CuPyEigvalDeviceState
        from ..Eigensolvers.subspace import DeviceSubspaceState

        cp, _ = require_cupy()
        rng = np.random.default_rng(seed)
        for spin in range(2):
            solver = self._channel_solver(spin)
            solver.update_settings(self.eigval_settings)
            working = solver._working_state_count(self.states)
            given = cp.asarray(orbitals[spin], dtype=cp.float64)
            count = min(int(given.shape[1]), working)
            block = cp.empty((given.shape[0], working), dtype=cp.float64, order="F")
            block[:, :count] = given[:, :count]
            if working > count:
                block[:, count:] = cp.asarray(rng.standard_normal((given.shape[0], working - count)))
            del given
            block, _ = cp.linalg.qr(block)
            operator = self._operator(potentials[spin], spin, terms)
            projected = block.T @ operator.apply(block)
            values, rotation = cp.linalg.eigh(0.5 * (projected + projected.T))
            block = cp.asfortranarray(block @ rotation)
            subspace = DeviceSubspaceState(
                operator_dimension=int(block.shape[0]), working_states=working, eigenvalues=values, vectors=block,
                filter_lower_bound=None, first_filter=True, filters_completed=0,
            )
            solver._state = CuPyEigvalDeviceState(
                operator_dimension=int(block.shape[0]), requested_states=self.states, working_states=working,
                initial_method=solver.settings.initial_method, subspace=subspace, solves_completed=1,
            )

    def keep_centre(self) -> None:
        """Save copies of the present states of both channels (the states at the centre), on the host: the device
        holds the states of the probe only (beside the sectors, whose state the run may keep)."""

        from dataclasses import replace

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        kept = []
        for spin in range(2):
            state = self._channel_solver(spin).device_state
            kept.append(replace(state, subspace=replace(
                state.subspace, vectors=np.asfortranarray(cp.asnumpy(state.subspace.vectors)),
                eigenvalues=np.asarray(cp.asnumpy(state.subspace.eigenvalues)), ritz_workspace=None, first_filter=True,
            )))
        self._centre = kept

    def restore(self) -> None:
        """Put device copies of the saved states back into both channels' eigensolvers."""

        from dataclasses import replace

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        for spin in range(2):
            state = self._centre[spin]
            solver = self._channel_solver(spin)
            # (the state of the probe before goes first)
            solver._state = None
            solver._state = replace(state, subspace=replace(
                state.subspace, vectors=cp.asarray(state.subspace.vectors, dtype=cp.float64, order="F"),
                eigenvalues=cp.asarray(state.subspace.eigenvalues, dtype=cp.float64),
            ))

    def states_now(self):
        """Host copies of the present states of both channels (for a loop that continues from them,
        :meth:`adopt`)."""

        from dataclasses import replace

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        copies = []
        for spin in range(2):
            state = self._channel_solver(spin).device_state
            copies.append(replace(state, subspace=replace(
                state.subspace, vectors=np.asfortranarray(cp.asnumpy(state.subspace.vectors)),
                eigenvalues=np.asarray(cp.asnumpy(state.subspace.eigenvalues)), ritz_workspace=None,
            )))
        return tuple(copies)

    def adopt(self, states):
        """Both channels' eigensolvers hold ``states`` (of :meth:`states_now`) on the device; returns the states they
        hold, those a loop that continues from them is handed."""

        from dataclasses import replace

        from ..backends.cupy import require_cupy

        cp, _ = require_cupy()
        held = []
        for spin, state in enumerate(states):
            solver = self._channel_solver(spin)
            solver._state = None
            solver._state = replace(state, subspace=replace(
                state.subspace, vectors=cp.asarray(state.subspace.vectors, dtype=cp.float64, order="F"),
                eigenvalues=cp.asarray(state.subspace.eigenvalues, dtype=cp.float64),
            ))
            held.append(solver.device_state)
        return tuple(held)

    def __call__(self, combined, passes: int, energy: bool = False):
        """``(outputs, densities, free energy or None)`` of one step at the input ``combined`` (``V_up`` then
        ``V_down``), each pair as one array; ``passes`` SUBSPACE steps per channel from the states held."""

        from parsec_python.Energy import spin_total_energy
        from parsec_python.SCF.spin_polarized import _spin_occupations

        given = np.asarray(combined, dtype=np.float64).reshape(-1)
        terms = self.hubbard_terms(given)
        combined = given[: 2 * self.points].reshape(2, -1)
        levels = []
        vectors = []
        for spin in range(2):
            solver = self._channel_solver(spin)
            operator = self._operator(combined[spin], spin, terms)
            solution = None
            for _ in range(int(passes)):
                solution = self.solvers[spin](operator, self.states, settings=self.eigval_settings,
                                              state=solver.device_state)
            levels.append(np.asarray(solution.eigenvalues, dtype=np.float64))
            vectors.append(solution.vectors)
        # (one Fermi level of the levels in ascending order, the occupations back in the order of the orbitals: a
        # SUBSPACE step need not return its levels sorted)
        orders = [np.argsort(values, kind="stable") for values in levels]
        filled = _spin_occupations([values[order] for values, order in zip(levels, orders)], self.system,
                                   self.settings)
        occupations = []
        for order, values in zip(orders, filled.occupations):
            placed = np.empty(order.size, dtype=np.float64)
            placed[order] = np.asarray(values, dtype=np.float64)
            occupations.append(placed)
        builder = self.system.orbital_density_builder
        densities = [
            np.asarray(builder(vectors[spin], 0.5 * occupations[spin], self.volume_element), dtype=np.float64)
            for spin in range(2)
        ]
        hartree = self.system.solve_hartree(densities[0] + densities[1], initial_potential=self.hartree_potential)
        xc = self.system.evaluate_spin_xc(densities[0], densities[1])
        outputs = [self.ionic_potential + hartree.potential + xc.potentials[spin] for spin in range(2)]
        hubbard_out = None
        if self.hubbard is not None:
            # (the occupation matrices of the orbitals of this step: the term of the next)
            hubbard_out = [
                np.asarray(self.hubbard_device.occupation_matrices(vectors[spin], occupations[spin]),
                           dtype=np.float64)
                for spin in range(2)
            ]
            outputs += [matrices.reshape(-1) for matrices in hubbard_out]
        free = None
        if energy:
            extra = {}
            if getattr(self.system, "alpha_z_energy", 0.0):
                extra["alpha_z_energy"] = self.system.alpha_z_energy
            if hubbard_out is not None:
                # (PARSEC_SPIN_STABILITY_LDAU=auto: the term of the occupation matrices of these orbitals)
                extra["hubbard_energy"] = self.hubbard_energy(terms, hubbard_out)
            energies = spin_total_energy(
                levels, occupations, densities, [combined[0], combined[1]], self.ionic_potential, hartree.potential,
                list(xc.potentials), xc.total_energy, self.system.ion_ion_energy, self.volume_element, **extra,
            )
            free = spin_free_energy(energies.total, occupations, self.temperature)
        self.last = (levels, occupations, float(filled.fermi_level))
        return np.concatenate(outputs), np.concatenate(densities), free


@dataclass
class StabilityOutcome:
    """What :func:`test_sector_state` decided: ``report`` of the test, ``line`` of the line search (``None`` for a
    stable state), and for a continuation the input ``start`` (``(V_up, V_down)``) and the states of both channels
    there (``states``); ``seconds`` the whole time, ``setup`` that of the orbitals taken over and the centre passes."""

    report: SpinStabilityReport
    line: LineReport | None = None
    start: tuple | None = None
    states: tuple | None = None
    seconds: float = 0.0
    setup: float = 0.0
    # (with LDA+U: the response to the perturbations that keep the group, :class:`WithinSymmetry`)
    within: SpinStabilityReport | None = None
    # (with LDA+U under PARSEC_SPIN_STABILITY_LDAU=auto: the occupation matrices (2, atoms, 5, 5) of the start of a
    # continuation, the input of its first iteration)
    hubbard_start: np.ndarray | None = None

    @property
    def continues(self) -> bool:
        return self.start is not None


def test_sector_state(step: FullGridSpinStep, symmetry: OrbitSymmetry, centre, densities, orbitals, levels,
                      fermi_level: float, labels=None, *, search: bool = True, hubbard=None,
                      within: bool = True) -> StabilityOutcome:
    """The stability test of the converged state of the sectors (the module text) with ``step`` on the full grid:
    ``centre`` the input ``(V_up, V_down)`` of the last step of the sectors, ``densities`` their channel densities,
    ``orbitals`` and ``levels`` their orbitals (full grid) and levels per channel, ``labels()`` the nearest atom of
    every grid point and the number of atoms (the partition of the flip patterns; ``None``: no patterns).  ``search``
    false: no line search of an unstable state.

    ``hubbard``: the occupation matrices ``(2, atoms, 5, 5)`` of the sectors' last step with LDA+U (``symmetry`` a
    :class:`CombinedSymmetry`): they follow the potentials in the input of the steps, and the response to the
    perturbations that keep the group is measured too (:class:`WithinSymmetry`, ``outcome.within``; ``within`` false:
    not, the test of the full grid, whose group is the identity).  The line search and the flip patterns
    (:func:`combined_flip_pattern`) take them along under ``PARSEC_SPIN_STABILITY_LDAU=auto``, and the start of a
    continuation holds them (``outcome.hubbard_start``); ``off``: no line search."""

    started = time.perf_counter()
    parts = [np.asarray(item, dtype=np.float64).reshape(-1) for item in centre]
    hubbard_atoms = None
    if hubbard is not None:
        parts.append(np.asarray(hubbard, dtype=np.float64).reshape(-1))
        if hubbard_line_search(step.hubbard):
            hubbard_atoms = tuple(int(atom) for atom in step.hubbard.atom_indices)
        else:
            # (PARSEC_SPIN_STABILITY_LDAU=off, or a J of LDA+U: no line search)
            search = False
    base = symmetry.symmetric(np.concatenate(parts))
    points = step.points if hubbard is not None else base.size // 2
    pair = base[: 2 * points].reshape(2, -1)
    step.take_orbitals(orbitals, pair, terms=step.hubbard_terms(base) if hubbard is not None else None)
    del orbitals
    window = float(fermi_level) + 3.0e-2

    def deviation_now():
        found, _, _ = step.last
        largest = 0.0
        for given, now in zip(levels, found):
            given = np.sort(np.asarray(given, dtype=np.float64))
            now = np.sort(np.asarray(now, dtype=np.float64))
            count = min(given.size, now.size)
            shown = given[:count] <= window
            largest = max(largest, float(np.max(np.abs(given[:count] - now[:count])[shown], initial=0.0)))
        return largest

    reference = step(base, CENTRE_PASSES)[0]
    deviation = deviation_now()
    step.keep_centre()
    setup = time.perf_counter() - started

    def output(probe):
        step.restore()
        return step(probe, PASSES)[0]

    extra = base.size - 2 * points
    start = first_direction(symmetry.orbit if hubbard is not None else symmetry, densities)
    if extra:
        start = np.concatenate([start, np.zeros(extra)])
    report = response_stability(output, base, symmetry, start, reference=reference)
    report.centre_deviation = deviation
    outcome = StabilityOutcome(report=report, setup=setup)
    if hubbard is not None and within:
        # (the response within the symmetry of the sectors: the seeded field of the first direction kept symmetric)
        inside = within_direction(symmetry.orbit, densities)
        inside = np.concatenate([inside, np.zeros(extra)])
        outcome.within = response_stability(output, base, WithinSymmetry(symmetry), inside, reference=reference)
    if search and report.unstable and report.vector is not None:
        direction = np.asarray(report.vector, dtype=np.float64)

        def free_energy(shift):
            return step(report.centre + float(shift) * direction, LINE_PASSES, energy=True)[2]

        step.restore()
        line = line_search(free_energy, restart=step.restore)
        best_states = None
        if line.pays:
            # the states of the lowest point of the line, from the centre's
            step.restore()
            step(report.centre + line.shift * direction, LINE_PASSES)
            best_states = step.states_now()
        if labels is not None:
            partition, atoms = labels()
            patterns = []
            for candidate in (direction, *report.others):
                found_pattern = combined_flip_pattern(report.centre, candidate, partition, atoms, points,
                                                      hubbard_atoms)
                if found_pattern is not None and not any(
                    np.array_equal(found_pattern[1], other[1]) for other in patterns
                ):
                    patterns.append(found_pattern)
            from dataclasses import replace

            started_pattern = time.perf_counter()
            for start_point, flipped in patterns:
                step.restore()
                value = step(start_point, PATTERN_PASSES, energy=True)[2]
                if line.pattern is None or value < line.pattern:
                    line = replace(line, pattern=float(value), flipped=int(np.count_nonzero(flipped)),
                                   start=start_point)
                    if line.from_pattern and line.pays:
                        best_states = step.states_now()
            if patterns:
                line = replace(line, seconds=line.seconds + time.perf_counter() - started_pattern,
                               patterns=len(patterns))
        outcome.line = line
        if line.pays:
            start = line.start if line.from_pattern else report.centre + line.shift * direction
            start = np.asarray(start, dtype=np.float64).reshape(-1)
            outcome.start = (start[:points].copy(), start[points:2 * points].copy())
            if hubbard is not None:
                # (the occupation matrices of that point: the input of the first iteration of the continuation)
                outcome.hubbard_start = start[2 * points:].reshape(2, -1, 5, 5).copy()
            outcome.states = best_states
    outcome.seconds = time.perf_counter() - started
    return outcome


__all__ = [
    "BOUND",
    "CENTRE_LEVEL_TOLERANCE",
    "CENTRE_PASSES",
    "CONTINUATION_MARGIN",
    "CONTINUATION_WINDOW",
    "ContinuationWatch",
    "DEFAULT",
    "FullGridSpinStep",
    "GAIN",
    "LINE_FIRST",
    "LDAU_SWITCH",
    "LINE_LARGEST",
    "LineReport",
    "MOMENT_THRESHOLD",
    "OrbitSymmetry",
    "PASSES",
    "SWITCH",
    "SpinStabilityReport",
    "StabilityOutcome",
    "adopt_states",
    "combined_flip_pattern",
    "first_direction",
    "host_states",
    "flip_pattern",
    "hubbard_line_search",
    "labelled_moments",
    "line_search",
    "nearest_atoms",
    "response_stability",
    "spin_free_energy",
    "spin_sector_stability_setting",
    "spin_stability_ldau_setting",
    "test_sector_state",
]
