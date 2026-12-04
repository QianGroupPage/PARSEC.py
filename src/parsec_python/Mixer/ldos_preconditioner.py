"""The LDOS preconditioner of the potential residual, and the Kerker filter of grids with vacuum.

``Mixing_Preconditioner: ldos`` (PARSEC.py; Fortran PARSEC has no
preconditioner of its mixers) and ``Mixing_Preconditioner: kerker`` on a
slab, a wire or a cluster.  The Kerker filter of a 3-D periodic cell stays
that of :mod:`parsec_python.Mixer.preconditioner`.

Why.  PARSEC mixes the effective potential.  Near the fixed point the
residual of an input ``V* + e`` is ``R = -(1 - K chi0) e = -eps e``
(:mod:`parsec_python.Mixer.preconditioner`), and the Newton step is
``x = eps^-1 R``.  Kerker's filter models ``chi0`` by a uniform metal and
so damps the long-wavelength residual everywhere, also in the vacuum of a
slab or around a cluster and in the gapped part of an interface, where the
true ``eps`` is close to 1.  The LDOS preconditioner of M. F. Herbst and
A. Levitt (J. Phys.: Condens. Matter 33, 085503 (2021), the default mixing of
DFTK) models ``chi0`` by the local density of states at the Fermi level,

``chi0 x = -D x + D <D, x>/<D, 1>``,

``D(r) = sum_i w_i delta_s(e_i - mu) |psi_i(r)|^2`` (the occupation weights
``w_i`` of the states: spin degeneracy, k-point weights, the partners of a
weighted sector state), and keeps the Hartree kernel ``K = v_c``.  The
second term keeps the electron count (the Fermi level moves).  ``D``
vanishes where no state at the Fermi level lives, so the vacuum and the
gapped regions keep the identity, and a metal gets a Kerker-like filter
whose screening is that of its own states; the model has no parameter.  An
insulator or a molecule whose gap is wide against the smearing has ``D``
close to 0 everywhere, and its residual passes almost unchanged.

The step.  With ``A = 1 - v_c chi0`` the step is ``x = A^-1 R``.  Writing
``x = R + u``, ``A u = v_c chi0 R``: the residual passes and only the
correction ``u``, the potential of the screening charge, is solved for.
With two spin channels and one Fermi level the Hartree kernel acts on the
total density only, so both channels take the same correction:
``x_s = R_s + u``, ``(1 - v_c chi0[D_up + D_down]) u = v_c c`` with
``c = sum_s (-D_s R_s) + (D_up + D_down) sum_s <D_s, R_s>/<D_up + D_down, 1>``
(the magnetization residual passes unfiltered, as the Kerker filter of
two channels leaves it).  ``A`` is similar to ``1 + v_c^1/2 (-chi0)
v_c^1/2``, whose spectrum is real and at least 1 (``-chi0`` is positive
semidefinite by the Cauchy-Schwarz inequality): GMRES converges quickly,
and the step is invertible, so the fixed point ``R = 0`` (``u = 0``) and
with it the converged result are those of the loop without the
preconditioner.  The solve stops at a residual of ``1e-6`` relative to its
right-hand side or after 20 Krylov vectors (one cycle; DFTK's ``chi0Mixing``
stops at ``1e-2``).  A strongly screened mode has a step far smaller than its
residual (``x ~ R/eps``) and a right-hand side far larger (``|v_c chi0 R| ~
eps |R|``), so a loose solve leaves an error larger than the step itself, and
the history of the mixer, which sees the preconditioned residual, loses that
mode: an Al(001) slab of 13 layers with vacuum took 104 iterations to 1e-6 at
``1e-2``, 39 at ``1e-6`` and 40 at ``1e-8`` (34 without the preconditioner);
the step costs some 10 Krylov vectors of FFTs then.

The smearing of ``D``.  ``delta_s(e - mu) = f (1 - f)/s`` is the derivative of
Fermi-Dirac occupations ``f`` of width ``s = max(kT, min(100 kT, 0.2 Ry))``
with the ``Fermi_Temp`` of the run (the width rule of DFTK's ``LdosModel``,
0.1 Ha; DFTK takes a Gaussian); ``PARSEC_LDOS_TEMPERATURE`` sets ``s`` in
Kelvin.  At ``s = kT`` the weights are those of the occupations of the SCF; at a
broader width the Fermi level ``mu`` of the width is found first for the same
electron count, so that the levels of a gap wide against ``s`` keep weights
close to 0 wherever the SCF placed its level in the gap (a Gaussian at the SCF's
level weighs an edge level fully).  The broad width is what makes ``D`` of a
metal smooth with the few levels of a Gamma-point cell or a cluster.  At
``Fermi_Temp`` 0 and with the occupations of ``occup.in`` there is no Fermi
level to smear: ``D = 0``, the identity (DFTK: none at zero temperature).

The Coulomb kernel and the box.  ``v_c`` is ``8 pi/G^2`` (Ry; 0 at
``G = 0``) on the index box of the grid by a real FFT: exact along the
periodic axes of a cell, slab or wire, and periodic through the vacuum of the
box along the confined axes of a slab, a wire and a cluster, as a plane-wave
code computes a slab with vacuum.  ``chi0 x`` has no net charge, so its
periodic images interact as dipoles; for a preconditioner that is enough
(the fixed point does not depend on it).  The Kerker filter of a slab, wire
or cluster, ``P(G) = (G^2 + q0^2/eps)/(G^2 + q0^2)`` with ``P(0) = 1``, is
the same filter on that box: the real-space Kerker form ``(-lap + q0^2)^-1
(-lap)`` of S. Kumar, Q. Xu and P. Suryanarayana (Chem. Phys. Lett. 739,
136983 (2020)) with periodic vacuum, solved by the FFT instead of an
iterative Helmholtz solve.  On an oblique box the Nyquist indices take the
mean of the filter at their aliases, as in
:func:`parsec_python.Mixer.preconditioner.kerker_filter`.

Where it runs.  The FFTs and the Krylov vectors live on the device when CuPy
is importable and a device is present (``PARSEC_LDOS_DEVICE=auto``), on the
host otherwise (``host``): up to 21 Krylov vectors of the grid size beside the LDOS fields and two arrays of the
FFT box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import os
import time

import numpy as np

from ..Grid.cell import reciprocal_lattice

#: ``PARSEC_LDOS_TEMPERATURE``: the width of the smearing of the LDOS, ``auto``
#: (``max(kT, min(100 kT, 0.2 Ry))``) or a positive number of Kelvin.
LDOS_TEMPERATURE_ENV = "PARSEC_LDOS_TEMPERATURE"
#: ``PARSEC_LDOS_DEVICE``: ``auto`` (the device where CuPy finds one) or ``host``.
LDOS_DEVICE_ENV = "PARSEC_LDOS_DEVICE"
_DEVICE_VALUES = ("auto", "host")
BOLTZMANN_RYDBERG_PER_KELVIN = 6.33327186e-6
#: DFTK's cap of the LDOS width, 0.1 Ha.
LDOS_WIDTH_CAP_RY = 0.2
LDOS_WIDTH_FACTOR = 100.0
#: GMRES of the step: the relative residual (DFTK's chi0Mixing takes 1e-2, too loose for strongly screened modes,
#: module docstring) and the Krylov dimension of its one cycle (DFTK: 20).
LDOS_RELATIVE_TOLERANCE = 1.0e-6
LDOS_KRYLOV_DIMENSION = 20
#: Below this largest LDOS value (states/(Ry bohr^3)) the step is the identity (DFTK: sqrt(eps)).
LDOS_FLOOR = math.sqrt(np.finfo(np.float64).eps)

#: Diagnostics of the preconditioners of this process: steps, Krylov vectors, steps that stopped at the
#: dimension of the space, seconds, LDOS refreshes and the last relative residual (read by benchmarks).
RECORD: dict = {}


def _reset_record() -> None:
    RECORD.clear()
    RECORD.update(steps=0, krylov=0, unconverged=0, seconds=0.0, refreshes=0, identity=0, last_residual=float("nan"),
                  width_ry=float("nan"), total_dos=float("nan"))


_reset_record()


def ldos_temperature_setting() -> float | None:
    """``PARSEC_LDOS_TEMPERATURE``: ``None`` for ``auto`` (the default), else the width in Kelvin."""

    text = os.environ.get(LDOS_TEMPERATURE_ENV, "auto").strip().lower()
    if text in ("", "auto"):
        return None
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{LDOS_TEMPERATURE_ENV}={text!r}: auto or a positive number of Kelvin")
    return value


def ldos_device_setting() -> str:
    """``PARSEC_LDOS_DEVICE``: ``auto`` (the default) or ``host``."""

    text = os.environ.get(LDOS_DEVICE_ENV, "auto").strip().lower() or "auto"
    if text not in _DEVICE_VALUES:
        raise ValueError(f"{LDOS_DEVICE_ENV}={text!r}: one of " + ", ".join(_DEVICE_VALUES))
    return text


def ldos_width(temperature_kelvin: float, fixed_occupations: bool = False) -> float:
    """The width ``s`` (Ry) of the smearing of the LDOS; 0 where the run has no smeared Fermi level."""

    if fixed_occupations or not np.isfinite(temperature_kelvin) or temperature_kelvin <= 0.0:
        return 0.0
    thermal = BOLTZMANN_RYDBERG_PER_KELVIN * float(temperature_kelvin)
    setting = ldos_temperature_setting()
    if setting is not None:
        return BOLTZMANN_RYDBERG_PER_KELVIN * setting
    return max(thermal, min(LDOS_WIDTH_FACTOR * thermal, LDOS_WIDTH_CAP_RY))


_FERMI_CUTOFF = 36.7


def _fermi(values: np.ndarray, level: float, thermal: float) -> np.ndarray:
    """Fermi-Dirac occupations in [0, 1] (exactly 0 and 1 beyond 36.7 kT, as the occupations of the SCF)."""

    scaled = (values - float(level)) / float(thermal)
    result = np.empty_like(scaled)
    result[scaled >= _FERMI_CUTOFF] = 0.0
    result[scaled <= -_FERMI_CUTOFF] = 1.0
    middle = np.abs(scaled) < _FERMI_CUTOFF
    result[middle] = 1.0 / (np.exp(scaled[middle]) + 1.0)
    return result


def ldos_state_weights(eigenvalues, fermi_level: float, width: float, thermal: float, count_weights=None):
    """``-df/de`` (1/Ry) of every level at the width ``width``; ``None`` where all are 0.

    ``eigenvalues`` are the levels of the loop (pooled over k-points and spin channels where they share the Fermi
    level ``fermi_level`` of the SCF smearing ``thermal`` = kT, Ry), ``count_weights`` their weights in the electron
    count (k-point weights, the partners of a weighted sector state; ``None``: equal).  At ``width == thermal`` the
    weights are ``f (1 - f)/kT`` of the occupations of the SCF; at a broader width the Fermi level of that width is
    found first for the same electron count, so that the levels of a gap wide against the width keep weights close to
    0 wherever the SCF placed its Fermi level in the gap.
    """

    if not width > 0.0 or not thermal > 0.0 or not np.isfinite(fermi_level):
        return None
    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return None
    counts = np.ones_like(values) if count_weights is None else np.asarray(count_weights, dtype=np.float64).reshape(-1)
    level = float(fermi_level)
    if width > thermal * (1.0 + 1.0e-12):
        target = float(np.dot(counts, _fermi(values, level, thermal)))
        lower = float(values.min()) - 40.0 * width
        upper = float(values.max()) + 40.0 * width
        tolerance = 1.0e-12 * max(1.0, abs(target))
        for _ in range(200):
            level = 0.5 * (lower + upper)
            count = float(np.dot(counts, _fermi(values, level, width)))
            if abs(count - target) <= tolerance:
                break
            if count < target:
                lower = level
            else:
                upper = level
    occupations = _fermi(values, level, width)
    weights = occupations * (1.0 - occupations) / float(width)
    if not np.any(weights > 0.0):
        return None
    return weights


def _cupy_or_none():
    if ldos_device_setting() == "host":
        return None
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
        return cupy
    except Exception:
        return None


def _module_of(values):
    if type(values).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


class _HostFFT:
    """``rfftn``/``irfftn`` of NumPy arrays with SciPy's threads where SciPy is there."""

    def __init__(self):
        try:
            import scipy.fft as transforms

            self._forward = lambda values: transforms.rfftn(values, workers=-1)
            self._backward = lambda values, shape: transforms.irfftn(values, s=shape, workers=-1)
        except Exception:  # pragma: no cover - SciPy is a dependency
            self._forward = np.fft.rfftn
            self._backward = lambda values, shape: np.fft.irfftn(values, s=shape)

    def forward(self, values):
        return self._forward(values)

    def backward(self, values, shape):
        return self._backward(values, shape)


class _DeviceFFT:
    def __init__(self, cupy):
        self.cupy = cupy

    def forward(self, values):
        return self.cupy.fft.rfftn(values)

    def backward(self, values, shape):
        return self.cupy.fft.irfftn(values, s=shape)


def _fft_indices(count: int, half: bool) -> np.ndarray:
    if half:
        return np.arange(count // 2 + 1, dtype=np.float64)
    return np.rint(np.fft.fftfreq(count, d=1.0 / count))


def box_filter(lattice_vectors: np.ndarray, shape, function) -> np.ndarray:
    """``function(G^2)`` on the ``rfftn`` coefficients of a ``shape`` box spanned by the rows of ``lattice_vectors``.

    On an oblique box the Nyquist indices of an even count hold the mean over their aliases ``+-n/2`` (so that the
    filter stays even in the index and the filtered field real); the value at ``G = 0`` is ``function(0)``.
    """

    lattice = np.asarray(lattice_vectors, dtype=np.float64)
    shape = tuple(int(value) for value in shape)
    reciprocal = reciprocal_lattice(lattice)
    metric = reciprocal @ reciprocal.T
    axes = [_fft_indices(count, half=(axis == 2)) for axis, count in enumerate(shape)]
    orthogonal = np.allclose(metric - np.diag(np.diag(metric)), 0.0, atol=1.0e-12 * np.max(np.abs(metric)))
    choices = []
    for count, index in zip(shape, axes):
        variants = [index]
        if not orthogonal and count % 2 == 0:
            alias = index.copy()
            nyquist = np.abs(np.abs(index) - count // 2) < 0.5
            alias[nyquist] = -index[nyquist]
            variants.append(alias)
        choices.append(variants)
    total = np.zeros(tuple(len(axis) for axis in axes), dtype=np.float64)
    combinations = list(itertools.product(*choices))
    for m1, m2, m3 in combinations:
        m1g = m1[:, None, None]
        m2g = m2[None, :, None]
        m3g = m3[None, None, :]
        squared = (
            metric[0, 0] * m1g * m1g
            + metric[1, 1] * m2g * m2g
            + metric[2, 2] * m3g * m3g
            + 2.0 * metric[0, 1] * m1g * m2g
            + 2.0 * metric[0, 2] * m1g * m3g
            + 2.0 * metric[1, 2] * m2g * m3g
        )
        total += function(squared)
    return total if len(combinations) == 1 else total / float(len(combinations))


def _coulomb_kernel(squared: np.ndarray) -> np.ndarray:
    """``8 pi/G^2`` (Ry), 0 at ``G = 0``."""

    kernel = np.zeros_like(squared)
    positive = squared > 0.0
    kernel[positive] = 8.0 * np.pi / squared[positive]
    return kernel


@dataclass
class GridBox:
    """The points of a grid in the index box of an FFT.

    ``shape`` counts the box points along the three grid axes, ``lattice`` its
    edges (rows ``n_i s_i`` with the step vectors ``s_i`` of the grid),
    ``periodic`` which axes the grid wraps, ``flat`` the box index of every
    grid point (grid order).  A 3-D cell fills its box; a slab, a wire or a
    cluster leaves the box points beyond its domain at zero.
    """

    shape: tuple[int, int, int]
    lattice: np.ndarray
    periodic: tuple[bool, bool, bool]
    flat: np.ndarray

    @classmethod
    def for_grid(cls, grid) -> "GridBox":
        from .preconditioner import bulk_periodic_grid

        integer = np.asarray(grid.integer_coordinates, dtype=np.int64)
        if getattr(grid, "is_confined_periodic", False):
            periodic = tuple(axis < int(grid.periodicity) for axis in range(3))
            shape = tuple(int(value) for value in grid.points_per_axis)
            origin = np.asarray(grid.index_min, dtype=np.int64)
            steps = np.asarray(grid.step_vectors, dtype=np.float64)
        elif tuple(getattr(grid, "boundary_modes", ())) == ("wrap", "wrap", "constant"):
            periodic = (True, True, False)
            shape = tuple(int(value) for value in grid.points_per_axis)
            origin = integer.min(axis=0)
            origin[:2] = 0
            steps = np.asarray(grid.step_vectors, dtype=np.float64)
        elif bulk_periodic_grid(grid):
            periodic = (True, True, True)
            shape = tuple(int(value) for value in grid.points_per_axis)
            origin = np.zeros(3, dtype=np.int64)
            steps = np.asarray(grid.step_vectors, dtype=np.float64)
        elif getattr(grid, "cell", None) is None and hasattr(grid, "index_min"):
            periodic = (False, False, False)
            origin = np.asarray(grid.index_min, dtype=np.int64)
            shape = tuple(int(value) for value in (np.asarray(grid.index_max) - origin + 1))
            steps = float(grid.spacing) * np.eye(3)
        else:
            raise NotImplementedError(
                f"the mixing preconditioner has no box for a grid of type {type(grid).__name__}"
            )
        local = integer - origin[None, :]
        for axis in range(3):
            if periodic[axis]:
                local[:, axis] %= shape[axis]
        if np.any(local < 0) or np.any(local >= np.asarray(shape)[None, :]):
            raise ValueError("the grid points do not fit the box of the mixing preconditioner")
        flat = np.ravel_multi_index(tuple(local.T), shape).astype(np.int64)
        lattice = steps * np.asarray(shape, dtype=np.float64)[:, None]
        return cls(shape, lattice, periodic, flat)

    @property
    def size(self) -> int:
        return int(self.flat.size)


class BoxOperator:
    """A filter ``F(G)`` of point values through the box (``apply`` keeps the array module of the argument)."""

    def __init__(self, box: GridBox, filter_values: np.ndarray, xp=np):
        self.box = box
        self.xp = xp
        self._fft = _HostFFT() if xp is np else _DeviceFFT(xp)
        self._filter = filter_values if xp is np else xp.asarray(filter_values)
        self._flat = box.flat if xp is np else xp.asarray(box.flat)

    def apply_native(self, values):
        """``F`` of ``values`` (an array of ``self.xp``, one value per grid point)."""

        xp = self.xp
        full = xp.zeros(int(np.prod(self.box.shape)), dtype=xp.float64)
        full[self._flat] = values
        transform = self._fft.forward(full.reshape(self.box.shape))
        transform *= self._filter
        return self._fft.backward(transform, self.box.shape).reshape(-1)[self._flat]


#: The dipole terms of the Coulomb operator of a slab and of a cluster in a cubic box (:class:`BoxCoulomb`).
DIPOLE_CORRECTION = True


class BoxCoulomb(BoxOperator):
    """``v_c`` of point values (Ry) through the box: ``8 pi/G^2``, and the dipole term of an open axis.

    The periodic solution of a neutral charge with a dipole ``p`` across the open axis of a slab carries a
    compensating uniform field through the box; the isolated slab has none, and its potential jumps by ``8 pi p/A``
    across the charge.  The two differ by the linear term ``(8 pi/(A L)) p z`` (Ry, ``z`` across the box of height
    ``L`` and area ``A``, its cut at the edge of the box in the vacuum), which is added.  A cluster in a cubic box:
    the field of the periodic images of a dipole vanishes at the centre of a cubic lattice (Lorentz), and the
    periodic solution with ``G = 0`` omitted differs from the isolated one by the uniform field of tin-foil
    boundaries, ``(8 pi/(3 V)) p . r`` (Ry), which is added.  A wire and a cluster in a box that is not cubic keep
    the periodic solution.
    """

    def __init__(self, box: GridBox, xp=np, *, dipole: bool | None = None):
        super().__init__(box, box_filter(box.lattice, box.shape, _coulomb_kernel), xp)
        dipole = DIPOLE_CORRECTION if dipole is None else bool(dipole)
        self._coordinates = None
        self._scale = 0.0
        if not dipole:
            return
        local = np.stack(np.unravel_index(box.flat, box.shape), axis=1).astype(np.float64)
        steps = box.lattice / np.asarray(box.shape, dtype=np.float64)[:, None]
        volume = abs(float(np.linalg.det(box.lattice)))
        element = volume / float(np.prod(box.shape))
        positions = local @ steps
        if box.periodic == (True, True, False):
            normal = np.cross(box.lattice[0], box.lattice[1])
            normal = normal / np.linalg.norm(normal)
            heights = positions @ normal
            coordinates = (heights - 0.5 * (heights.min() + heights.max()))[None, :]
            self._scale = 8.0 * np.pi * element / volume
        elif box.periodic == (False, False, False) and len(set(box.shape)) == 1 and np.allclose(
            steps, steps[0, 0] * np.eye(3), rtol=0.0, atol=1.0e-12 * abs(steps[0, 0])
        ):
            centred = positions - 0.5 * (positions.min(axis=0) + positions.max(axis=0))[None, :]
            coordinates = centred.T
            self._scale = 8.0 * np.pi * element / (3.0 * volume)
        else:
            return
        self._coordinates = coordinates if xp is np else xp.asarray(coordinates)

    def apply_native(self, values):
        potential = super().apply_native(values)
        if self._coordinates is not None:
            moments = self._coordinates @ values
            potential = potential + self._scale * (moments @ self._coordinates)
        return potential


class BoxKerkerPreconditioner:
    """The Kerker filter of a slab, wire or cluster on its box (module docstring); the interface of
    :class:`parsec_python.Mixer.preconditioner.KerkerPreconditioner`."""

    def __init__(self, box: GridBox, wavevector: float, dielectric_constant: float = float("inf"), xp=np):
        q0_squared = float(wavevector) ** 2
        floor = 0.0 if np.isinf(dielectric_constant) else q0_squared / float(dielectric_constant)
        values = box_filter(box.lattice, box.shape, lambda g2: (g2 + floor) / (g2 + q0_squared))
        values[0, 0, 0] = 1.0
        self.box = box
        self.wavevector = float(wavevector)
        self.dielectric_constant = float(dielectric_constant)
        self.operator = BoxOperator(box, values, xp)

    @property
    def size(self) -> int:
        return self.box.size

    def _filtered(self, field):
        xp = self.operator.xp
        given = field if xp is np else xp.asarray(field)
        result = self.operator.apply_native(given)
        return result if _module_of(field) is xp else _to_module(result, _module_of(field))

    def apply(self, residual, channels: int = 1):
        xp = _module_of(residual)
        residual = xp.asarray(residual, dtype=xp.float64)
        if residual.shape != (channels * self.size,) or channels not in (1, 2):
            raise ValueError("the residual does not match the grid of the Kerker preconditioner")
        if channels == 1:
            return self._filtered(residual)
        up, down = residual[: self.size], residual[self.size :]
        charge = 0.5 * (up + down)
        change = self._filtered(charge) - charge
        return xp.concatenate((up + change, down + change))


def _to_module(values, xp):
    if xp is np:
        return values.get() if hasattr(values, "get") else np.asarray(values)
    return xp.asarray(values)


def _gmres(operator, rhs, xp, tolerance: float, dimension: int):
    """GMRES of one cycle: ``(x, Krylov vectors, relative residual)`` of ``operator(x) = rhs``.

    The Krylov basis is one array of ``dimension + 1`` rows; each new vector is orthogonalized by classical
    Gram-Schmidt applied twice (two matrix-vector products and one transfer of the overlaps each), which keeps the
    basis orthogonal to rounding at a few synchronizations per vector.
    """

    beta = float(xp.linalg.norm(rhs))
    if beta == 0.0:
        return xp.zeros_like(rhs), 0, 0.0
    basis = xp.empty((dimension + 1, rhs.size), dtype=xp.float64)
    basis[0] = rhs / beta
    hessenberg = np.zeros((dimension + 1, dimension))
    coefficients = np.zeros(0)
    relative = 1.0
    count = 0
    for column in range(dimension):
        vector = operator(basis[column])
        block = basis[: column + 1]
        for _ in range(2):  # Gram-Schmidt twice (reorthogonalized)
            overlaps = block @ vector
            vector = vector - overlaps @ block
            hessenberg[: column + 1, column] += overlaps.get() if hasattr(overlaps, "get") else np.asarray(overlaps)
        norm = float(xp.linalg.norm(vector))
        hessenberg[column + 1, column] = norm
        count = column + 1
        target = np.zeros(count + 1)
        target[0] = beta
        coefficients, *_ = np.linalg.lstsq(hessenberg[: count + 1, :count], target, rcond=None)
        relative = float(np.linalg.norm(hessenberg[: count + 1, :count] @ coefficients - target)) / beta
        if relative <= tolerance or norm <= 1.0e-14 * beta:
            break
        basis[column + 1] = vector / norm
    return xp.asarray(coefficients, dtype=xp.float64) @ basis[:count], count, relative


class LdosPreconditioner:
    """The step ``x = (1 - v_c chi0)^-1 R`` of the LDOS model (module docstring).

    ``apply(residual, channels)`` has the interface of the Kerker filters;
    :meth:`set_fields` takes the LDOS of each channel (full-grid values, or
    ``None`` for a channel without states at the Fermi level) before each
    mixing step.  Without an LDOS the step is the identity.
    """

    def __init__(self, box: GridBox, width: float, xp=np, *, thermal: float | None = None,
                 tolerance: float | None = None, dimension: int | None = None):
        self.box = box
        self.width = float(width)
        # kT of the SCF (Ry): the occupations whose electron count the LDOS keeps
        self.thermal = float(width) if thermal is None else float(thermal)
        self.xp = xp
        self.tolerance = float(LDOS_RELATIVE_TOLERANCE if tolerance is None else tolerance)
        self.dimension = int(LDOS_KRYLOV_DIMENSION if dimension is None else dimension)
        self.coulomb = BoxCoulomb(box, xp)
        self._channels = None
        self._total = None
        self._sum = 0.0
        # PARSEC_LDOS_STONER=on (Mixer/stoner.py): the rigid-band Stoner term of two channels; None without it
        self.stoner = None
        RECORD["width_ry"] = self.width

    @property
    def size(self) -> int:
        return self.box.size

    def state_weights(self, eigenvalues, fermi_level: float, count_weights=None, *, multiply: bool = False):
        """The LDOS weights of the pooled levels of a loop (:func:`ldos_state_weights`; ``None``: none at the
        Fermi level), times ``count_weights`` with ``multiply`` (the partners of weighted sector states, which the
        density builder takes with the occupations)."""

        weights = ldos_state_weights(eigenvalues, fermi_level, self.width, self.thermal, count_weights)
        if weights is not None and multiply and count_weights is not None:
            weights = weights * np.asarray(count_weights, dtype=np.float64).reshape(-1)
        return weights

    def set_fields(self, fields) -> None:
        """The LDOS of each channel (states/(Ry bohr^3), full grid; ``None``: zero)."""

        xp = self.xp
        RECORD["refreshes"] += 1
        channels = []
        for values in fields:
            if values is None:
                channels.append(None)
                continue
            host = values.get() if hasattr(values, "get") else np.asarray(values, dtype=np.float64)
            if host.shape != (self.size,):
                raise ValueError("the LDOS does not match the grid of the preconditioner")
            channels.append(xp.asarray(np.maximum(host, 0.0), dtype=xp.float64))
        present = [values for values in channels if values is not None]
        total = None
        if present:
            total = present[0]
            for values in present[1:]:
                total = total + values
            if float(xp.max(total)) < LDOS_FLOOR:
                total = None
        self._channels = channels if total is not None else None
        self._total = total
        self._sum = 0.0 if total is None else float(xp.sum(total))
        RECORD["total_dos"] = self._sum

    def _response(self, values):
        """``chi0[D] x`` of the total LDOS ``D``."""

        total = self._total
        return -total * values + total * (float(self.xp.vdot(total, values)) / self._sum)

    def _operator(self, values):
        return values - self.coulomb.apply_native(self._response(values))

    def set_spin_densities(self, densities) -> None:
        """The valence densities of the two channels (full grid) for the kernel of the opt-in Stoner term
        (``PARSEC_LDOS_STONER``, :mod:`parsec_python.Mixer.stoner`); nothing without it."""

        if self.stoner is not None:
            self.stoner.set_densities(densities)

    def apply(self, residual, channels: int = 1):
        given_module = _module_of(residual)
        residual = given_module.asarray(residual, dtype=given_module.float64)
        if residual.shape != (channels * self.size,) or channels not in (1, 2):
            raise ValueError("the residual does not match the grid of the LDOS preconditioner")
        if self._total is None:
            RECORD["identity"] += 1
            return residual
        started = time.perf_counter()
        xp = self.xp
        values = residual if given_module is xp else _to_module(residual, xp)
        step = self._step(values, channels)
        if channels == 2 and self.stoner is not None and self.stoner.ready and len(self._channels) == 2:
            # PARSEC_LDOS_STONER=on: the rigid-band Stoner term of the moment (Mixer/stoner.py)
            step = self.stoner.corrected(step, lambda vector: self._step(vector, 2), *self._channels)
            RECORD["stoner_enhancement"] = self.stoner.last_enhancement
            RECORD["stoner_capped"] = self.stoner.capped
        RECORD["seconds"] += time.perf_counter() - started
        return step if given_module is xp else _to_module(step, given_module)

    def _step(self, values, channels: int):
        """``(1 - v_c chi0)^-1`` of ``values`` (an array of ``self.xp``; module docstring)."""

        xp = self.xp
        size = self.size
        if channels == 1:
            charge = self._response(values)
        else:
            parts = [values[:size], values[size:]]
            charge = xp.zeros(size, dtype=xp.float64)
            shift = 0.0
            if len(self._channels) != 2:
                raise ValueError("the LDOS of two spin channels is needed for their joined residual")
            for density, part in zip(self._channels, parts):
                if density is None:
                    continue
                charge = charge - density * part
                shift += float(xp.vdot(density, part))
            charge = charge + self._total * (shift / self._sum)
        rhs = self.coulomb.apply_native(charge)
        correction, count, relative = _gmres(self._operator, rhs, xp, self.tolerance, self.dimension)
        if channels == 1:
            step = values + correction
        else:
            step = xp.concatenate((values[:size] + correction, values[size:] + correction))
        RECORD["steps"] += 1
        RECORD["krylov"] += int(count)
        RECORD["unconverged"] += int(relative > self.tolerance)
        RECORD["last_residual"] = float(relative)
        return step


def _array_module_for(system):
    """The array module of the preconditioner of ``system``: CuPy where the run's backend is CuPy, or where
    a reference system runs beside a device (``PARSEC_LDOS_DEVICE=auto``); NumPy otherwise."""

    selected = getattr(getattr(system, "backend_info", None), "selected", None)
    if selected is not None and selected != "cupy":
        return np
    cupy = _cupy_or_none()
    return np if cupy is None else cupy


def box_preconditioner(system, name: str):
    """The preconditioner ``name`` (``ldos``, or ``kerker`` of a slab, wire or cluster) of ``system``."""

    settings = system.input.mixing
    box = GridBox.for_grid(system.grid)
    xp = _array_module_for(system)
    if name == "kerker":
        return BoxKerkerPreconditioner(box, settings.kerker_wavevector, settings.kerker_dielectric_constant, xp)
    if name == "ldos":
        scf = system.input.scf
        temperature = float(getattr(scf, "fermi_temperature_kelvin", 0.0))
        width = ldos_width(temperature, getattr(scf, "fixed_occupations", None) is not None)
        _reset_record()
        preconditioner = LdosPreconditioner(
            box, width, xp, thermal=BOLTZMANN_RYDBERG_PER_KELVIN * temperature if width else 0.0
        )
        from .stoner import StonerTerm, ldos_stoner_setting

        if ldos_stoner_setting() == "on":
            preconditioner.stoner = StonerTerm(xp)
        return preconditioner
    raise ValueError(f"unknown mixing preconditioner {name!r}")


def ldos_target(mixer):
    """``(preconditioner, adapter)`` of a mixer whose preconditioner reads the LDOS, else ``None``.

    An outer wrapper that holds the preconditioned mixer as ``inner`` (the magnetization scheme of
    :func:`parsec_python.Mixer.schemes.scheme_mixer`) is followed to it."""

    from .preconditioner import PreconditionedMixer

    for _ in range(8):
        if isinstance(mixer, PreconditionedMixer):
            break
        mixer = getattr(mixer, "inner", None)
        if mixer is None:
            return None
    else:
        return None
    preconditioner = mixer.preconditioner
    # (the class check of a 3-D cell, Mixer/metal_class.py, reads the LDOS of its checks too)
    if not isinstance(preconditioner, LdosPreconditioner) and not getattr(preconditioner, "reads_ldos", False):
        return None
    return preconditioner, mixer.adapter


def refresh_ldos(mixer, fields_of, densities=None) -> None:
    """Hand the LDOS of a loop's states to the preconditioner of ``mixer`` (nothing for other mixers).

    ``fields_of(preconditioner)`` returns the LDOS of each spin channel in the loop's representation (``None`` for a
    channel without states at the Fermi level): the loop's density builder with the weights of
    :meth:`LdosPreconditioner.state_weights` in place of the occupations.  The adapter of the mixer (a symmetry-reduced
    loop) brings them to the full grid.  ``densities`` (the two channel densities of a spin loop, its representation)
    are the kernel of the opt-in Stoner term (``PARSEC_LDOS_STONER``).
    """

    target = ldos_target(mixer)
    if target is None:
        return
    preconditioner, adapter = target
    fields = fields_of(preconditioner)
    preconditioner.set_fields(
        [None if values is None else (values if adapter is None else adapter.to_full(values)) for values in fields]
    )
    if densities is not None and getattr(preconditioner, "stoner", None) is not None:
        preconditioner.set_spin_densities(
            [values if adapter is None else adapter.to_full(values) for values in densities]
        )


__all__ = [
    "BoxKerkerPreconditioner",
    "GridBox",
    "LDOS_DEVICE_ENV",
    "LDOS_TEMPERATURE_ENV",
    "LdosPreconditioner",
    "RECORD",
    "box_filter",
    "box_preconditioner",
    "ldos_device_setting",
    "ldos_state_weights",
    "ldos_target",
    "ldos_temperature_setting",
    "ldos_width",
    "refresh_ldos",
]
