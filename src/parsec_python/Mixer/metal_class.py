"""The mixing preconditioner of a 3-D periodic cell by the class of its electronic state.

``PARSEC_BULK_METAL_PRECONDITIONER`` (PARSEC.py; Fortran PARSEC has no preconditioner of its mixers), read where
``Mixing_Preconditioner`` is ``auto`` (the default) for ``Boundary_Conditions: bulk``.

Why.  Near the fixed point the potential residual of an input ``V* + e`` is ``R = -eps e`` with the dielectric
operator ``eps = 1 - v_c chi0`` of the SCF's own response (:mod:`parsec_python.Mixer.preconditioner`).  A metal
screens a long wavelength ``G`` by ``eps(G) = 1 + q^2/G^2`` with its Thomas-Fermi wavevector ``q`` (``q^2 = 8 pi
D/V``, ``D`` the density of states at the Fermi level per cell in states/Ry, ``V`` the volume).  The plain step
``V_in + alpha R`` (``alpha`` = ``Mixing_Param``) multiplies the error of a mode by ``1 - alpha eps(G)``, which
grows instead of shrinking where ``alpha eps(G) > 2``; at the cell's smallest wavevector ``G_min``, ``eps`` reaches
``1 + q^2/G_min^2``, which grows with the square of the cell edge: the charge sloshing of large and long metal cells,
whose iterations grow with the cell and which diverge in the longest ones.  Kerker's filter ``P(G) = G^2/(G^2 +
q0^2)`` is ``eps^-1`` of that metal and removes it, but where part of the cell does not screen (vacuum, an
insulating layer) or nothing screens (a gap wide against the smearing), the true ``eps`` stays bounded there and the
filter damps those modes by up to ``P(G_min)``: slabs in a 3-D cell, interfaces, insulators and molecules converge
more slowly with it.

The class.  The run measures, from the levels of every iteration (pooled over k-points and spin channels with one
Fermi level, with their count weights), the density of states at the Fermi level at its own smearing, ``D_T``, and
the material's, ``D_M``, the mean over the 0.1 Ry below the Fermi level
(:mod:`parsec_python.Occupations.fermi_level_dos`), and takes ``q = (8 pi min(D_T, D_M)/V)^1/2``: a cell screens no
more than its material does, and not at all where its own occupations leave no level at the Fermi level, nor where
its levels hold no occupied band whose density of states could be read (``D_M`` 0).  The last is the Gamma point of a
half-filled band: one atom's cell has a single level at the Fermi level carrying its fractional electron, the
smearing's own ``D_T = 1/(2 kT)`` is then the only number the levels give, and Kerker's filter at the ``q`` of such a
number lies above every wavevector a small cell holds and damps all of them instead of the longest ones alone.
``G_min`` is the smallest wavevector of the cell: of the grid's
cell, or, where the grid is the supercell that stands for a k-point mesh (``SCF/kpoint_supercell.py``), of the cell
it repeats (``MixingSettings.class_cell_repeats``), so that the k-point route and the supercell route of a mesh take
the same decision.

Where the plain step is stable at the cell's longest wavelength, ``alpha (1 + q^2/G_min^2) <= 2`` (a gapped state, a
small metal cell, a Gamma-point cell between two shells), the cell mixes without a filter, bit for bit as without the
rule, and no further work is done (the FFT box of the grid is built at the first check that needs an LDOS).  Where it
is not, the run builds the local density of states ``D(r)`` of the weights of ``D_M`` (one density of the states,
scaled to the mean ``q^2/(8 pi)``) and estimates the extreme
eigenvalues of the LDOS model of the response (M. F. Herbst and A. Levitt, J. Phys.: Condens. Matter 33, 085503
(2021)), ``chi0 x = -D x + D <D, x>/<D, 1>``, without the filter (``A_0 = 1 + v_c^1/2 (-chi0) v_c^1/2``) and with
Kerker's filter at ``q0 = q`` (``A_K = P^1/2 A_0 P^1/2``, similar to ``P eps``), by 30 Lanczos steps on the box of the
wavevectors below ``3 q`` (the Fourier truncation of the LDOS; NumPy and SciPy on the host, for which a first run
compiles no kernels: on the device the check took some 4 s of compilation in a first run); their ratios ``kappa_0``
and ``kappa_K`` are the model's condition numbers of the plain and of the filtered fixed-point problem.
The cell takes Kerker's filter at ``q0 = q`` where ``2 kappa_K <= kappa_0`` (a homogeneous metal: ``kappa_K`` close
to 1), and none otherwise (vacuum or an insulating layer in the cell, whose unscreened modes the filter damps: a
large ``kappa_K``).

The class is checked again during the SCF: the numbers of the levels are followed at every iteration, and where the
stability of the plain step changes or ``q^2`` leaves a factor of 2 of the value of the last check, the check is
repeated (at most six checks, at most two changes of the decision, at least three iterations apart); a change clears
the history of the mixer (its residuals were those of the other fixed-point problem).  The filter is invertible, so
the converged state is that of the plain mixer; the SCF test still reads ``V_out - V_in``.  With two spin channels the
filter acts on the charge part of the residual only (one Fermi level), as ``Mixing_Preconditioner: kerker`` does.
Under ``PARSEC_MIXING_STALL=broyden`` a stall while the filter acts prints a NOTE that the Broyden mixer does not take
the steps; where it takes them (no filter at the stall), the class checks end with a NOTE.

Losses (README): fcc Pt32 on a 2x2x2 mesh (9 -> 15 iterations to 1e-6, a filter the model's ratio 3.4 chose); bcc Fe16
with spin at the Gamma point, which the plain mixer converges at its 260th iteration and the rule not in 600 (two
Kerker episodes; a filter dropped after them does not recover it, nor does a margin that keeps the gains of fcc Ni32
and Pd32 with spin exclude it).

Values: ``auto`` (the rule above) and ``off`` (no preconditioner, the mixing before the rule).  Inert: an explicit
``Mixing_Preconditioner`` (``none``, ``kerker``, ``ldos``), clusters, slabs and wires, ``Fermi_Temp`` 0 and
``occup.in`` (no smeared Fermi level), the combinations ``Mixing_Preconditioner`` refuses (meta-GGAs, hybrids,
spin-orbit coupling, non-collinear magnetism, FDET), and the MPI full-SCF route of Gamma-point cells (its density
builder gives one density per solve).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time

import numpy as np

from ..Occupations.fermi_dirac import BOLTZMANN_RYDBERG_PER_KELVIN
from ..Occupations.fermi_level_dos import fermi_level_dos, level_weights, material_dos, material_window

#: ``PARSEC_BULK_METAL_PRECONDITIONER``: ``auto`` (the class rule) or ``off``.
BULK_METAL_PRECONDITIONER_ENV = "PARSEC_BULK_METAL_PRECONDITIONER"
_VALUES = ("auto", "off")
#: The value without the variable.
DEFAULT_BULK_METAL_PRECONDITIONER = "auto"
#: The plain step is unstable at a mode where ``alpha eps > STABILITY_LIMIT`` (the error grows).
STABILITY_LIMIT = 2.0
#: The filter must divide the model's condition number by at least this factor.
CONDITION_MARGIN = 2.0
#: Lanczos steps of each condition estimate.
LANCZOS_STEPS = 30
#: Rechecks: ``q^2`` of the levels leaves this factor of the last check.
RECHECK_FACTOR = 2.0
MAX_CHECKS = 6
MAX_CHANGES = 2
RECHECK_SPACING = 3
#: The model of a check holds the wavevectors below this multiple of the Thomas-Fermi wavevector (the filter acts
#: below it; the LDOS couples them over twice it).
COARSE_CUTOFF_FACTOR = 3.0


def bulk_metal_preconditioner_setting() -> str:
    """``PARSEC_BULK_METAL_PRECONDITIONER``: ``auto`` (the default) or ``off``; another value is refused."""

    text = os.environ.get(BULK_METAL_PRECONDITIONER_ENV, DEFAULT_BULK_METAL_PRECONDITIONER).strip().lower()
    text = text or DEFAULT_BULK_METAL_PRECONDITIONER
    if text not in _VALUES:
        raise ValueError(f"{BULK_METAL_PRECONDITIONER_ENV}={text!r}: one of " + ", ".join(_VALUES))
    return text


def smallest_wavevector(lattice_vectors) -> float:
    """The length (bohr^-1) of the shortest nonzero reciprocal lattice vector of the rows ``lattice_vectors``."""

    lattice = np.asarray(lattice_vectors, dtype=np.float64)
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    best = math.inf
    for m1 in range(-2, 3):
        for m2 in range(-2, 3):
            for m3 in range(-2, 3):
                if m1 == m2 == m3 == 0:
                    continue
                vector = m1 * reciprocal[0] + m2 * reciprocal[1] + m3 * reciprocal[2]
                best = min(best, float(np.linalg.norm(vector)))
    return best


@dataclass(frozen=True)
class ScreeningNumbers:
    """The screening numbers of a 3-D cell's state that decide the mixer's filter (:func:`screening_numbers`).

    ``thermal_dos`` and ``material_dos``: ``D_T`` and ``D_M`` (states/Ry per cell, spin degeneracy and k-point weights
    included; :mod:`parsec_python.Occupations.fermi_level_dos`); ``thomas_fermi`` ``q`` (bohr^-1) of
    ``min(D_T, D_M)``; ``smallest_wavevector`` ``G_min`` (bohr^-1) of the cell; ``plain_step`` ``alpha (1 +
    q^2/G_min^2)``.
    """

    thermal_dos: float
    material_dos: float
    volume: float
    thomas_fermi: float
    smallest_wavevector: float
    mixing_parameter: float
    thermal: float

    @property
    def screening(self) -> float:
        """``q^2/G_min^2``."""

        return self.thomas_fermi**2 / self.smallest_wavevector**2

    @property
    def plain_step(self) -> float:
        """``alpha eps(G_min)`` of the homogeneous model: the plain step's factor at the cell's longest wavelength."""

        return self.mixing_parameter * (1.0 + self.screening)

    @property
    def unstable(self) -> bool:
        """Whether the plain step is unstable at the cell's longest wavelength (``plain_step > 2``)."""

        return self.plain_step > STABILITY_LIMIT


def screening_numbers(eigenvalues, fermi_level: float, thermal: float, electrons: float, lattice_vectors,
                      count_weights=None, mixing_parameter: float = 0.3, cell_lattice=None) -> ScreeningNumbers:
    """The screening numbers (:class:`ScreeningNumbers`) of a 3-D cell's state from its pooled levels (k-points and
    spin channels that share the Fermi level), their count weights, the SCF's ``kT`` (Ry) and the lattice of its grid
    (rows, bohr); ``G_min`` from ``cell_lattice`` where given (the cell of the supercell that stands for its k-point
    mesh), else from ``lattice_vectors``."""

    lattice = np.asarray(lattice_vectors, dtype=np.float64)
    volume = abs(float(np.linalg.det(lattice)))
    dos_t = fermi_level_dos(eigenvalues, fermi_level, thermal, electrons, count_weights)
    dos_m = material_dos(eigenvalues, fermi_level, thermal, electrons, count_weights)
    q = math.sqrt(8.0 * np.pi * min(dos_t, dos_m) / volume)
    cell = lattice if cell_lattice is None else np.asarray(cell_lattice, dtype=np.float64)
    return ScreeningNumbers(dos_t, dos_m, volume, q, smallest_wavevector(cell), float(mixing_parameter),
                            float(thermal))


class LdosModel:
    """The LDOS model of the response on the FFT box of a 3-D cell and the condition numbers of its fixed-point
    problem without and with Kerker's filter (module docstring).

    ``box`` is a :class:`parsec_python.Mixer.ldos_preconditioner.GridBox` of a 3-D periodic grid, ``xp`` the array
    module (NumPy or CuPy).
    """

    def __init__(self, box, xp=np):
        from .ldos_preconditioner import box_filter

        self.box = box
        self.xp = xp
        squared = box_filter(box.lattice, box.shape, lambda g2: g2)
        root = np.zeros_like(squared)
        positive = squared > 0.0
        root[positive] = np.sqrt(8.0 * np.pi / squared[positive])
        self._squared = squared
        self._coulomb_root = root if xp is np else xp.asarray(root)
        self._flat = box.flat if xp is np else xp.asarray(box.flat)
        self._size = int(np.prod(box.shape))
        if xp is np:
            try:
                import scipy.fft as transforms

                self._forward = lambda values: transforms.rfftn(values, workers=-1)
                self._backward = lambda values: transforms.irfftn(values, s=box.shape, workers=-1)
            except Exception:  # pragma: no cover - SciPy is a dependency
                self._forward = np.fft.rfftn
                self._backward = lambda values: np.fft.irfftn(values, s=box.shape)
        else:
            self._forward = xp.fft.rfftn
            self._backward = lambda values: xp.fft.irfftn(values, s=box.shape)

    def kerker_root(self, wavevector: float):
        """``P(G)^1/2`` of Kerker's filter at ``q0 = wavevector`` on the rfft coefficients (1 at ``G = 0``)."""

        q0_squared = float(wavevector) ** 2
        values = np.sqrt(self._squared / (self._squared + q0_squared))
        values[0, 0, 0] = 1.0
        return values if self.xp is np else self.xp.asarray(values)

    def box_field(self, values):
        xp = self.xp
        full = xp.zeros(self._size, dtype=xp.float64)
        full[self._flat] = xp.asarray(values, dtype=xp.float64)
        return full.reshape(self.box.shape)

    def extremes(self, field, filter_root=None, steps: int = LANCZOS_STEPS) -> tuple[float, float]:
        """The smallest and the largest eigenvalue (Lanczos estimates) of ``Q (1 + S (-chi0) S) Q`` with ``S =
        v_c^1/2`` and ``Q = filter_root`` (``None``: 1), for the LDOS ``field`` on the box (:meth:`box_field`)."""

        xp = self.xp
        total = float(xp.sum(field))
        coulomb = self._coulomb_root
        shape = self.box.shape

        def apply(vector):
            transformed = self._forward(vector.reshape(shape))
            if filter_root is not None:
                transformed = transformed * filter_root
            potential = self._backward(transformed * coulomb)
            response = field * potential
            if total > 0.0:
                response = response - field * (float(xp.sum(field * potential)) / total)
            result = transformed + coulomb * self._forward(response)
            if filter_root is not None:
                result = result * filter_root
            return self._backward(result).reshape(-1)

        # a fixed start vector (every MPI rank and every run of the same state takes the same decision)
        start = np.random.default_rng(20261129).standard_normal(self._size)
        vector = xp.asarray(start / np.linalg.norm(start))
        previous = xp.zeros_like(vector)
        alphas, betas = [], []
        beta = 0.0
        for _ in range(int(steps)):
            work = apply(vector)
            alpha = float(xp.dot(work, vector))
            work = work - alpha * vector - beta * previous
            alphas.append(alpha)
            beta = float(xp.linalg.norm(work))
            if beta <= 1.0e-12 * max(1.0, abs(alpha)):
                break
            betas.append(beta)
            previous, vector = vector, work / beta
        count = len(alphas)
        matrix = np.diag(alphas) + np.diag(betas[: count - 1], 1) + np.diag(betas[: count - 1], -1)
        values = np.linalg.eigvalsh(matrix)
        return float(values[0]), float(values[-1])

    def conditions(self, field, wavevector: float) -> tuple[float, float]:
        """``(kappa_0, kappa_K)``: the model's condition numbers without and with Kerker's filter at ``q0 =
        wavevector``."""

        low, high = self.extremes(field)
        plain = high / max(low, 1.0e-300)
        low, high = self.extremes(field, self.kerker_root(wavevector))
        return plain, high / max(low, 1.0e-300)

    @classmethod
    def coarse(cls, box, values, cutoff: float):
        """``(model, field)``: the model on the box of the wavevectors below ``cutoff`` (bohr^-1) of ``box`` and the
        Fourier truncation of ``values`` (one value per grid point, host) to it.  The model reads the long
        wavelengths only, so the box needs only ``2 ceil(cutoff |a_i|/(2 pi)) + 2`` points along its edge ``a_i``
        (at most those of the grid): NumPy and SciPy on the host, no device kernels to compile."""

        from .ldos_preconditioner import GridBox

        shape = tuple(int(value) for value in box.shape)
        lengths = np.linalg.norm(np.asarray(box.lattice, dtype=np.float64), axis=1)
        reduced = tuple(
            min(count, max(4, 2 * int(math.ceil(float(cutoff) * float(length) / (2.0 * np.pi))) + 2))
            for count, length in zip(shape, lengths)
        )
        full = np.zeros(int(np.prod(shape)), dtype=np.float64)
        full[np.asarray(box.flat)] = np.asarray(values, dtype=np.float64)
        try:
            import scipy.fft as transforms

            transform = transforms.rfftn(full.reshape(shape), workers=-1)
        except Exception:  # pragma: no cover - SciPy is a dependency
            transform = np.fft.rfftn(full.reshape(shape))
        if reduced != shape:
            indices = [np.rint(np.fft.fftfreq(m, d=1.0 / m)).astype(np.int64) % n
                       for m, n in zip(reduced[:2], shape[:2])]
            indices.append(np.arange(reduced[2] // 2 + 1, dtype=np.int64))
            transform = transform[np.ix_(*indices)]
        coarse_box = GridBox(reduced, np.asarray(box.lattice, dtype=np.float64), tuple(box.periodic),
                             np.arange(int(np.prod(reduced)), dtype=np.int64))
        model = cls(coarse_box, np)
        scale = float(np.prod(reduced)) / float(np.prod(shape))
        field = model._backward(transform) * scale
        return model, field

    def smoothed_range(self, field, wavevector: float) -> tuple[float, float]:
        """The smallest and the largest value, relative to the mean, of ``field`` low-passed by ``q0^2/(G^2 + q0^2)``
        (the variation of the LDOS on the scale of the screening length; a diagnostic)."""

        xp = self.xp
        q0_squared = float(wavevector) ** 2
        low_pass = q0_squared / (self._squared + q0_squared)
        smooth = self._backward(self._forward(field) * (low_pass if xp is np else xp.asarray(low_pass)))
        mean = float(xp.mean(field))
        if not mean > 0.0:
            return 0.0, 0.0
        return float(xp.min(smooth)) / mean, float(xp.max(smooth)) / mean


@dataclass
class Decision:
    """One check of the class: the numbers and whether the filter acts (``wavevector`` its q0, ``None``: no
    filter)."""

    iteration: int
    numbers: ScreeningNumbers
    plain_condition: float | None
    filtered_condition: float | None
    wavevector: float | None
    smoothed: tuple | None = None
    #: seconds of the LDOS (the density of the check's weights) and of the model
    seconds: tuple | None = None

    def text(self) -> str:
        n = self.numbers
        head = (f"{n.thermal_dos:.4g} / {n.material_dos:.4g} states/Ry per cell at the Fermi level (kT / material "
                f"width), Thomas-Fermi wavevector {n.thomas_fermi:.3g}/bohr, smallest wavevector of the cell "
                f"{n.smallest_wavevector:.3g}/bohr, plain step at it {n.plain_step:.3g}")
        if self.plain_condition is None:
            return head + f" (stable, <= {STABILITY_LIMIT:g}): no filter"
        tail = (f"; condition of the LDOS model {self.plain_condition:.3g} without and {self.filtered_condition:.3g} "
                f"with Kerker's filter at that wavevector")
        if self.smoothed is not None:
            tail += f" (LDOS on the screening length {self.smoothed[0]:.2g}..{self.smoothed[1]:.2g} of its mean)"
        if self.seconds is not None:
            tail += f" [LDOS {self.seconds[0]:.2f} s, model {self.seconds[1]:.2f} s]"
        if self.wavevector is None:
            return head + tail + ": no filter"
        return head + tail + f": Kerker's filter, q0 {self.wavevector:.3g}/bohr"


class BulkMetalClass:
    """The class check of the mixing preconditioner of a 3-D cell (module docstring).

    It is the LDOS target of its SCF loop (:func:`parsec_python.Mixer.ldos_preconditioner.refresh_ldos`):
    :meth:`state_weights` is handed the pooled levels of every iteration and returns the weights of an LDOS only
    where a check needs one; :meth:`set_fields` takes that LDOS and decides.  ``filter`` is the Kerker filter in force
    (``None``: none).
    """

    reads_ldos = True

    def __init__(self, grid, electrons: float, temperature_kelvin: float, mixing_parameter: float,
                 cell_repeats=(1, 1, 1)):
        self.grid = grid
        # the lattice the grid's axes span (n_i steps s_i), and that of the cell where the grid is the supercell of
        # a k-point mesh (cell_repeats: the mesh; its states repeat the cell, so its longest wavelength is the cell's)
        shape = np.asarray(grid.points_per_axis, dtype=np.float64)
        self.lattice = np.asarray(grid.step_vectors, dtype=np.float64) * shape[:, None]
        repeats = np.asarray(tuple(int(value) for value in cell_repeats), dtype=np.float64)
        self.cell_lattice = None if np.all(repeats == 1.0) else self.lattice / repeats[:, None]
        self.electrons = float(electrons)
        self.thermal = BOLTZMANN_RYDBERG_PER_KELVIN * float(temperature_kelvin)
        self.mixing_parameter = float(mixing_parameter)
        self.filter = None
        self.decisions: list[Decision] = []
        self.changes = 0
        self.changed = False
        #: set where a mixer that replaced this one's took over (PARSEC_MIXING_STALL=broyden): no further checks
        self.retired = False
        self._box = None
        self._started = 0.0
        self._field_seconds = 0.0
        self._calls = 0
        self._pending = None
        self._notes: list[str] = []

    @property
    def box(self):
        """The FFT box of the grid (:class:`parsec_python.Mixer.ldos_preconditioner.GridBox`), built at the first
        check that needs an LDOS."""

        if self._box is None:
            from .ldos_preconditioner import GridBox

            self._box = GridBox.for_grid(self.grid)
        return self._box

    @property
    def size(self) -> int:
        return int(self.grid.size)

    def _model_box(self, values):
        """``(box, values)`` of the LDOS model: the grid's box, or, where the grid is the supercell of a k-point mesh
        (:attr:`cell_lattice`), the cell's box with ``values`` averaged over the cell's translations (the model of the
        k-point route of the same mesh)."""

        from .ldos_preconditioner import GridBox

        box = self.box
        if self.cell_lattice is None:
            return box, values
        shape = np.asarray(box.shape, dtype=np.int64)
        repeats = np.rint(np.linalg.norm(self.lattice, axis=1) / np.linalg.norm(self.cell_lattice, axis=1))
        repeats = repeats.astype(np.int64)
        if np.any(shape % repeats):
            return box, values
        cell_shape = tuple(int(value) for value in shape // repeats)
        full = np.zeros(int(np.prod(shape)), dtype=np.float64)
        full[np.asarray(box.flat)] = np.asarray(values, dtype=np.float64)
        folded = full.reshape(int(repeats[0]), cell_shape[0], int(repeats[1]), cell_shape[1], int(repeats[2]),
                              cell_shape[2]).mean(axis=(0, 2, 4))
        cell_box = GridBox(cell_shape, self.cell_lattice, (True, True, True),
                           np.arange(int(np.prod(cell_shape)), dtype=np.int64))
        return cell_box, folded.reshape(-1)

    def retire(self, reason: str) -> None:
        """No further checks: another mixer takes the steps from here (``reason`` goes into the NOTE)."""

        if not self.retired:
            self.retired = True
            self._notes.append(
                f" NOTE: mixing of the bulk cell by its class ({BULK_METAL_PRECONDITIONER_ENV}=auto): "
                "no further checks, " + reason
            )

    def _due(self, numbers: ScreeningNumbers) -> bool:
        if self.retired:
            return False
        if not self.decisions:
            return True
        if len(self.decisions) >= MAX_CHECKS or self.changes >= MAX_CHANGES:
            return False
        last = self.decisions[-1]
        if self._calls - last.iteration < RECHECK_SPACING:
            return False
        if numbers.unstable != last.numbers.unstable:
            return True
        if not numbers.unstable:
            return False
        reference = last.numbers.thomas_fermi ** 2
        current = numbers.thomas_fermi ** 2
        return current > RECHECK_FACTOR * reference or current < reference / RECHECK_FACTOR

    def state_weights(self, eigenvalues, fermi_level: float, count_weights=None, *, multiply: bool = False):
        """The weights of the material's LDOS where a check needs one (``None`` otherwise); a check of a cell whose
        plain step is stable decides at once."""

        self._calls += 1
        numbers = screening_numbers(eigenvalues, fermi_level, self.thermal, self.electrons, self.lattice, count_weights,
                                    self.mixing_parameter, self.cell_lattice)
        if not self._due(numbers):
            return None
        weights = None
        if numbers.unstable:
            weights = level_weights(eigenvalues, fermi_level, self.thermal,
                                    material_window(eigenvalues, fermi_level, self.thermal))
            if weights is not None and not np.any(weights > 0.0):
                weights = None
        if weights is None:
            self._decide(numbers, None, None, None)
            return None
        if multiply and count_weights is not None:
            weights = weights * np.asarray(count_weights, dtype=np.float64).reshape(-1)
        self._pending = numbers
        self._started = time.perf_counter()
        return weights

    def set_fields(self, fields) -> None:
        """The LDOS of each channel (full grid) of a due check: the model decides."""

        numbers, self._pending = self._pending, None
        if numbers is None:
            return
        # (the seconds of the LDOS of the check, the density of the states with its weights)
        self._field_seconds = time.perf_counter() - self._started
        total = None
        for values in fields:
            if values is None:
                continue
            host = values.get() if hasattr(values, "get") else np.asarray(values, dtype=np.float64)
            if host.shape != (self.size,):
                raise ValueError("the LDOS does not match the grid of the class check")
            part = np.maximum(host, 0.0)
            total = part if total is None else total + part
        if total is None or not float(np.sum(total)) > 0.0:
            self._decide(numbers, None, None, None)
            return
        wavevector = numbers.thomas_fermi
        # the shape of the material's LDOS with the mean of q^2 = 8 pi D/V, on the box of the long wavelengths (of the
        # cell where the grid is the supercell of a k-point mesh: the LDOS averaged over the cell's translations)
        target = wavevector**2 / (8.0 * np.pi)
        box, values = self._model_box(total * (target / float(np.mean(total))))
        model, field = LdosModel.coarse(box, values, COARSE_CUTOFF_FACTOR * wavevector)
        plain, filtered = model.conditions(field, wavevector)
        smoothed = model.smoothed_range(field, wavevector)
        chosen = wavevector if CONDITION_MARGIN * filtered <= plain else None
        model_seconds = time.perf_counter() - self._started - self._field_seconds
        self._decide(numbers, plain, filtered, chosen, smoothed, (self._field_seconds, model_seconds))

    def _decide(self, numbers, plain, filtered, wavevector, smoothed=None, seconds=None) -> None:
        from .preconditioner import KerkerPreconditioner

        decision = Decision(self._calls, numbers, plain, filtered, wavevector, smoothed, seconds)
        before = None if self.filter is None else self.filter.wavevector
        first = not self.decisions
        self.decisions.append(decision)
        if (wavevector is None) != (before is None) or (
            wavevector is not None and before is not None and abs(math.log(wavevector / before)) > 0.5 * math.log(2.0)
        ):
            self.filter = None if wavevector is None else KerkerPreconditioner.for_grid(self.grid, wavevector)
            if not first:
                self.changes += 1
                self.changed = True
        self._notes.append(
            f" NOTE: mixing of the bulk cell by its class ({BULK_METAL_PRECONDITIONER_ENV}=auto), check at iteration "
            f"{decision.iteration}: " + decision.text()
        )

    def take_note(self) -> tuple[str, ...]:
        notes, self._notes = tuple(self._notes), []
        return notes


def _mixer_base():
    from .preconditioner import PreconditionedMixer

    return PreconditionedMixer


class BulkMetalMixer(_mixer_base()):
    """The mixer of a 3-D cell under the class rule: ``inner`` itself while :class:`BulkMetalClass` keeps no filter
    (the same arguments, bit for bit), the residual through Kerker's filter while it keeps one.  A change of the
    decision after the first clears the history of ``inner``."""

    def mix(self, input_potential, output_potential, *, iteration: int | None = None):
        target = self.preconditioner
        if target.changed:
            target.changed = False
            self.inner.reset()
        if target.filter is None:
            return self.inner.mix(input_potential, output_potential, iteration=iteration)
        from .preconditioner import PreconditionedMixer

        filtered = PreconditionedMixer(self.inner, target.filter, adapter=self.adapter, channels=self.channels)
        return self.inner.mix(
            input_potential, filtered.preconditioned_output(input_potential, output_potential), iteration=iteration
        )

    def take_note(self) -> tuple[str, ...]:
        return self.preconditioner.take_note()

    def transparent_inner(self):
        """``inner`` while no filter acts (a wrapper that replaces the plain mixer may take it), else ``None``."""

        return self.inner if self.preconditioner.filter is None else None

    def retire(self, reason: str) -> None:
        """A wrapper replaced this mixer for the rest of the loop: the class checks end
        (:meth:`BulkMetalClass.retire`)."""

        self.preconditioner.retire(reason)


def bulk_metal_mixer(mixer, system, *, adapter=None, channels: int = 1):
    """``mixer`` under the class rule (:class:`BulkMetalMixer`) where the input asks for it
    (``system.input.mixing.class_rule``), else ``mixer`` itself."""

    settings = system.input.mixing
    if getattr(settings, "class_rule", "none") != "bulk_metal":
        return mixer
    from .preconditioner import bulk_periodic_grid

    if not bulk_periodic_grid(system.grid):
        return mixer
    if getattr(getattr(system, "orbital_density_builder", None), "builds_once_per_solve", False):
        # the MPI full-SCF route of Gamma-point cells: one density per solve, no LDOS for the check
        return mixer
    scf = system.input.scf
    temperature = float(getattr(scf, "fermi_temperature_kelvin", 0.0))
    if getattr(scf, "fixed_occupations", None) is not None or not temperature > 0.0:
        return mixer
    target = BulkMetalClass(system.grid, float(system.electron_count), temperature, float(settings.parameter),
                            getattr(settings, "class_cell_repeats", (1, 1, 1)))
    return BulkMetalMixer(mixer, target, adapter=adapter, channels=channels)


__all__ = [
    "BULK_METAL_PRECONDITIONER_ENV",
    "BulkMetalClass",
    "BulkMetalMixer",
    "Decision",
    "LdosModel",
    "ScreeningNumbers",
    "bulk_metal_mixer",
    "bulk_metal_preconditioner_setting",
    "screening_numbers",
    "smallest_wavevector",
]
