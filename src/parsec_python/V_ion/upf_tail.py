"""The tail of the local potential of a UPF table in a 3-D periodic cell, summed in reciprocal space.

Quantum ESPRESSO integrates the ``PP_LOCAL`` table of a UPF file out to ``rcut = 10`` bohr (``upflib``) and takes
``-2 Z/r`` beyond it; ABINIT and the PseudoDojo validation read the table as written as well.  The ONCVPSP tables
carry ``r V + 2 Z`` of 1e-6 to 3e-3 out to the end of the file (generation noise and, for the PseudoDojo Cu and Zn
tables, a rise over the last bohr).  In a crystal that tail acts through the density around every atom: 9 to 20
meV/atom for the PseudoDojo Fe, Co and Ni tables, -3 meV/atom for GaAs with the fully relativistic tables.

The reader (:func:`parsec_python.Pseudopotential.upf.read_upf_pseudopotential`) splits the local potential at a radius
``r_s`` beyond the core (:func:`parsec_python.Pseudopotential.upf._local_tail_split`): the table is ``-2 Z/r`` from
``r_s`` on, so that every real-space route (the Ewald split over the images, the local filter, the cubic spline and
its hand-over to ``-2 Z/r``, the forces, clusters, wires and slabs) works on a table with a Coulomb tail, and the
rest,

``t(r) = V_file(r) + 2 Z/r``  for ``r_s <= r <= r(msh) = 10`` bohr, 0 elsewhere,

is kept at the radii of the file.  A 3-D periodic cell adds its periodic sum

``T(r) = (1/Omega) sum_G sum_a t_a(|G|) exp(iG.(r - R_a))``,   ``t(q) = 4 pi int r (r V + 2 Z) j0(q r) dr``

over the frequencies of the grid's FFT box (``G = 0`` included: the mean of the tail, which acts through the mean
density), with the integral of Quantum ESPRESSO (``simpson`` with ``PP_RAB`` over the radii ``1 ... msh``) times the
mask ``F(q)`` of the local filter of the grid (always, also under ``PARSEC_LOCAL_FILTER=off``).  A cluster, wire or
slab adds the same band-limited tail in real space,

``T(r) = sum_a sum_L T_a(|r - R_a - L|)``,   ``T_a(r) = (1/2 pi^2 r) int q t(q) F(q) sin(q r) dq``,

over the atoms and their images ``L`` along the periodic directions (:func:`real_space_tail_potential`): the mask
smooths the step of the tail at 10 bohr, so ``T_a`` is zero to 1e-14 Ry from 10 bohr plus 22 grid steps on (12.7 bohr
at h 0.12).  The forces are the exact derivatives (:func:`upf_tail_forces`, :func:`real_space_tail_forces`).  The
potential then holds the file's local potential to 10 bohr as Quantum ESPRESSO does, in every boundary condition:
the isolated Ni, Zn and Cu atoms of the PseudoDojo agree with a 30-bohr box of Quantum ESPRESSO within 0.15, 0.05 and
0.05 meV, and the tail of a bulk cell and of the same crystal as a cluster within 0.002 meV per atom (Cu, 106 meV per
atom of tail).

``PARSEC_UPF_LOCAL_TAIL`` (``auto``, the default; ``off`` leaves the tail out, the table ``-2 Z/r`` from ``r_s``).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

UPF_LOCAL_TAIL_ENV = "PARSEC_UPF_LOCAL_TAIL"
UPF_LOCAL_TAIL_DEFAULT = "auto"
#: Step (1/bohr) of the table of ``t(q)`` that the frequencies of the grid interpolate (linearly); ``t(q)`` of a tail
#: that ends at 10 bohr oscillates with the period ``2 pi/10``, so the interpolation error is about 3e-4 of ``t``.
_Q_STEP = 0.005
_STRUCTURE_FACTOR_ELEMENTS = 4_000_000


def upf_local_tail_setting() -> str:
    from ..fortran_numerics import switch_value

    value = switch_value(UPF_LOCAL_TAIL_ENV, UPF_LOCAL_TAIL_DEFAULT)
    if value not in ("auto", "off"):
        raise ValueError(f"{UPF_LOCAL_TAIL_ENV} must be auto or off, not {value!r}")
    return value


def has_local_tail(potential) -> bool:
    values = getattr(potential, "local_tail_values", None)
    return values is not None and bool(np.any(np.asarray(values) != 0.0))


def tail_form_factor(potential, q: np.ndarray) -> np.ndarray:
    """``t(q) = 4 pi int r (r V + 2 Z) j0(q r) dr`` of the tail of ``potential`` (Ry bohr^3) at ``q`` (1/bohr)."""

    q = np.asarray(q, dtype=np.float64)
    radii = np.asarray(potential.local_tail_radii, dtype=np.float64)
    weighted = 4.0 * np.pi * np.asarray(potential.local_tail_weights) * radii * np.asarray(potential.local_tail_values)
    keep = weighted != 0.0
    radii, weighted = radii[keep], weighted[keep]
    flat = q.reshape(-1)
    result = np.empty(flat.size, dtype=np.float64)
    for start in range(0, flat.size, 2048):
        block = flat[start : start + 2048]
        argument = np.outer(block, radii)
        with np.errstate(divide="ignore", invalid="ignore"):
            bessel = np.where(argument > 1.0e-8, np.sin(argument) / np.where(argument > 0.0, argument, 1.0), 1.0)
        result[start : start + 2048] = bessel @ weighted
    return result.reshape(q.shape)


def _confined(grid) -> bool:
    """A wire or slab grid (Fortran's confined grids, Andrew Grieder's slab grid): no 3-D series (they keep the split
    table, as clusters do)."""

    return bool(getattr(grid, "is_confined_periodic", False)) or "Slab" in type(grid).__name__


def _tail_species(atoms, potentials, grid=None) -> list[str]:
    """The species with a tail; none under ``PARSEC_UPF_LOCAL_TAIL=off`` and, for the reciprocal-space series of a 3-D
    cell, none on a wire or slab grid (they take :func:`real_space_tail_potential`)."""

    if upf_local_tail_setting() == "off" or (grid is not None and _confined(grid)):
        return []
    return [symbol for symbol in dict.fromkeys(atom.symbol for atom in atoms) if has_local_tail(potentials[symbol])]


def _box(grid, lattice_vectors):
    n = np.asarray(grid.points_per_axis, dtype=np.int64)
    lattice = np.asarray(lattice_vectors, dtype=np.float64)
    inverse = np.linalg.inv(lattice)
    half = (n - 1) // 2
    frequencies = [np.arange(-m, m + 1, dtype=np.int64) for m in half]
    metric = (2.0 * np.pi) ** 2 * (inverse.T @ inverse)
    m0, m1, m2 = (frequencies[0][:, None, None], frequencies[1][None, :, None], frequencies[2][None, None, :])
    g_squared = (
        metric[0, 0] * m0**2 + metric[1, 1] * m1**2 + metric[2, 2] * m2**2
        + 2.0 * (metric[0, 1] * m0 * m1 + metric[0, 2] * m0 * m2 + metric[1, 2] * m1 * m2)
    )
    return n, lattice, inverse, frequencies, (m0, m1, m2), np.sqrt(np.maximum(g_squared, 0.0))


def _species_factor(grid, potential, norms: np.ndarray) -> np.ndarray:
    """``t(|G|)`` on the box, times the mask of the local filter where the species' table is filtered."""

    largest = float(np.max(norms)) if norms.size else 0.0
    q = _Q_STEP * np.arange(int(math.ceil(largest / _Q_STEP)) + 2)
    table = tail_form_factor(potential, q)
    factor = np.interp(norms, q, table)
    # always the mask of the grid (also with PARSEC_LOCAL_FILTER=off): the band limit that the real-space routes of
    # clusters, wires and slabs need for the step of the tail at 10 bohr (real_space_tail_table), the same here
    from ..Pseudopotential.local_filter import filter_mask, filter_step, local_mask

    centre, width = local_mask()
    return factor * filter_mask(norms, filter_step(grid), centre, width)


def _structure_factor(xp, fractional: np.ndarray, frequencies, shape):
    """``sum_a exp(-2 pi i m.f_a)`` on the box (one matrix product per block of atoms)."""

    structure = xp.zeros(shape, dtype=np.complex128)
    block = max(1, _STRUCTURE_FACTOR_ELEMENTS // (shape[1] * shape[2]))
    for start in range(0, len(fractional), block):
        stop = min(start + block, len(fractional))
        phases = [
            xp.exp(-2.0j * np.pi * xp.outer(xp.asarray(fractional[start:stop, axis]), xp.asarray(frequencies[axis])))
            for axis in range(3)
        ]
        yz = (phases[1][:, :, None] * phases[2][:, None, :]).reshape(stop - start, -1)
        structure += (phases[0].T @ yz).reshape(shape)
    return structure


def _device():
    """``(cupy, device id)`` where the run may use a device (the convention of the device builders of periodic cells:
    ``PARSEC_DEVICE`` not ``cpu``; ``PARSEC_UPF_TAIL_DEVICE=off`` keeps the host), else ``(None, None)``."""

    import os

    if os.environ.get("PARSEC_UPF_TAIL_DEVICE", "auto").strip().lower() == "off":
        return None, None
    try:
        from ..acceleration.V_ion.periodic_device import _cupy, device_id

        cp = _cupy()
        if cp is None:
            return None, None
        return cp, device_id(cp)
    except Exception:  # noqa: BLE001 - no usable device: the host
        return None, None


def _on_device_or_host(work):
    """``work(xp)`` with CuPy on the run's device where it has one (the result brought to the host), else NumPy."""

    cp, device = _device()
    if cp is not None:
        try:
            with cp.cuda.Device(device):
                result = work(cp)
                return cp.asnumpy(result)
        except Exception:  # noqa: BLE001 - e.g. device memory: the same sums on the host
            pass
    return work(np)


def _tail_field(xp, grid, atoms, potentials, symbols, lattice_vectors):
    n, lattice, inverse, frequencies, (m0, m1, m2), norms = _box(grid, lattice_vectors)
    volume = abs(float(np.linalg.det(lattice)))
    shape = tuple(int(f.size) for f in frequencies)
    coefficients = xp.zeros(shape, dtype=np.complex128)
    for symbol in symbols:
        positions = np.array([np.asarray(atom.position, dtype=np.float64) for atom in atoms if atom.symbol == symbol])
        structure = _structure_factor(xp, positions @ inverse, frequencies, shape)
        coefficients += xp.asarray(_species_factor(grid, potentials[symbol], norms)) * structure
        del structure
    coefficients /= volume
    shifts = np.asarray(getattr(grid, "shift", np.zeros(3)), dtype=float)
    if np.any(shifts != 0.0):
        coefficients *= xp.asarray(
            np.exp(2.0j * np.pi * (m0 * shifts[0] / n[0] + m1 * shifts[1] / n[1] + m2 * shifts[2] / n[2]))
        )
    spectrum = xp.zeros(tuple(int(v) for v in n), dtype=np.complex128)
    index = [xp.asarray(np.mod(frequencies[axis], n[axis])) for axis in range(3)]
    spectrum[xp.ix_(index[0], index[1], index[2])] = coefficients
    del coefficients
    return (xp.fft.ifftn(spectrum) * spectrum.size).real


def upf_tail_potential(
    grid,
    atoms: Sequence,
    potentials: Mapping,
    specifications: Mapping,
    lattice_vectors: np.ndarray,
) -> np.ndarray | None:
    """``T(r)`` on the grid points (Ry, flat in the grid's order), or ``None`` where no species has a tail.  On the
    run's device where it has one (the same sums; 1.5 s on 16 host threads for 256 Ni atoms at h 0.12)."""

    symbols = _tail_species(atoms, potentials, grid)
    if not symbols:
        return None
    field = _on_device_or_host(lambda xp: _tail_field(xp, grid, atoms, potentials, symbols, lattice_vectors))
    return _to_rows(grid, np.asarray(field))


def _lookup(grid, n):
    lookup = getattr(grid, "lookup", None)
    if lookup is None:
        return None
    lookup = np.asarray(lookup)
    if lookup.shape != tuple(int(v) for v in n) or np.array_equal(lookup.reshape(-1), np.arange(lookup.size)):
        return None
    return lookup


def _to_rows(grid, field: np.ndarray) -> np.ndarray:
    """The field on the index box ``(i, j, k)`` as the grid's rows (``grid.lookup``; C order where it is the identity)."""

    lookup = _lookup(grid, field.shape)
    if lookup is None:
        return field.reshape(-1)
    rows = np.empty(field.size, dtype=field.dtype)
    rows[lookup.reshape(-1)] = field.reshape(-1)
    return rows


def _to_box(grid, values: np.ndarray, n) -> np.ndarray:
    lookup = _lookup(grid, n)
    if lookup is None:
        return values.reshape(tuple(int(v) for v in n))
    return values[lookup]


def add_upf_tail(potential_on_grid, grid, atoms, potentials, specifications, lattice_vectors):
    """``potential_on_grid + T`` (the same object where no species has a tail)."""

    tail = upf_tail_potential(grid, atoms, potentials, specifications, lattice_vectors)
    if tail is None:
        return potential_on_grid
    if hasattr(potential_on_grid, "get") and not isinstance(potential_on_grid, np.ndarray):
        import cupy as cp

        return potential_on_grid + cp.asarray(tail)
    return np.asarray(potential_on_grid) + tail


def upf_tail_forces(
    grid,
    atoms: Sequence,
    potentials: Mapping,
    specifications: Mapping,
    lattice_vectors: np.ndarray,
    density: np.ndarray,
) -> np.ndarray | None:
    """``-d/dR_a [dV sum_r rho(r) T(r)]`` (Ry/bohr, ``(atoms, 3)``), or ``None`` where no species has a tail.

    With ``rho(G) = (1/N) sum_r rho(r) exp(-iG.r)`` and ``dV N = Omega``:
    ``F_a = -sum_G G t_a(|G|) Im[exp(-iG.R_a) conj(rho(G))]``.
    """

    symbols = _tail_species(atoms, potentials, grid)
    if not symbols:
        return None
    rho = np.asarray(density.get() if hasattr(density, "get") and not isinstance(density, np.ndarray) else density)
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    return _on_device_or_host(lambda xp: _tail_forces(xp, grid, atoms, potentials, symbols, lattice_vectors, rho))


def _tail_forces(xp, grid, atoms, potentials, symbols, lattice_vectors, rho):
    n, lattice, inverse, frequencies, (m0, m1, m2), norms = _box(grid, lattice_vectors)
    spectrum = xp.fft.fftn(xp.asarray(_to_box(grid, rho, n))) / rho.size
    index = [xp.asarray(np.mod(frequencies[axis], n[axis])) for axis in range(3)]
    rho_g = spectrum[xp.ix_(index[0], index[1], index[2])]
    del spectrum
    shifts = np.asarray(getattr(grid, "shift", np.zeros(3)), dtype=float)
    if np.any(shifts != 0.0):
        # the points are at (i + s)/n: rho(G) of the true positions carries exp(-2 pi i m.s/n)
        rho_g = rho_g * xp.asarray(
            np.exp(-2.0j * np.pi * (m0 * shifts[0] / n[0] + m1 * shifts[1] / n[1] + m2 * shifts[2] / n[2]))
        )
    reciprocal = 2.0 * np.pi * inverse.T  # rows b_i
    forces = np.zeros((len(atoms), 3))
    shape = tuple(int(f.size) for f in frequencies)
    steps = [xp.asarray(f.astype(np.float64)) for f in frequencies]
    for symbol in symbols:
        chosen = [index for index, atom in enumerate(atoms) if atom.symbol == symbol]
        # A(G) = t(|G|) conj(rho(G)); S_k(a) = sum_G m_k A(G) exp(-2 pi i m.f_a), F_a = -sum_k Im S_k(a) b_k,
        # contracted one axis at a time (two matrix products of the box by the atoms' phases)
        weights = (xp.asarray(_species_factor(grid, potentials[symbol], norms)) * xp.conj(rho_g)).reshape(
            shape[0] * shape[1], shape[2]
        )
        block = max(1, _STRUCTURE_FACTOR_ELEMENTS // max(shape[0] * shape[1], 1))
        for start in range(0, len(chosen), block):
            rows = chosen[start : start + block]
            fractional = np.array([np.asarray(atoms[index].position, dtype=np.float64) for index in rows]) @ inverse
            phases = [xp.exp(-2.0j * np.pi * xp.outer(xp.asarray(fractional[:, axis]), steps[axis])) for axis in range(3)]
            last = (weights @ phases[2].T).reshape(shape[0], shape[1], -1)  # (m0, m1, a)
            last_m2 = (weights @ (phases[2] * steps[2][None, :]).T).reshape(shape[0], shape[1], -1)
            middle = xp.einsum("ija,aj->ia", last, phases[1])  # (m0, a)
            middle_m1 = xp.einsum("ija,aj->ia", last, phases[1] * steps[1][None, :])
            middle_m2 = xp.einsum("ija,aj->ia", last_m2, phases[1])
            sums = xp.stack([
                xp.einsum("ia,ai->a", middle, phases[0] * steps[0][None, :]),
                xp.einsum("ia,ai->a", middle_m1, phases[0]),
                xp.einsum("ia,ai->a", middle_m2, phases[0]),
            ], axis=1)
            imaginary = xp.imag(sums)
            imaginary = imaginary.get() if hasattr(imaginary, "get") and not isinstance(imaginary, np.ndarray) else imaginary
            forces[rows] = -(np.asarray(imaginary) @ reciprocal)
    return xp.asarray(forces)


# ------------------------------------------------------------------------------------------- real space (0-D, 1-D, 2-D)
#: Step (bohr) of the radial table of the band-limited tail that the real-space sums interpolate linearly; the
#: tail is band-limited to 2.6 q0 (q0 = pi/h), so the interpolation error is (dr q)^2/8 ~ 1e-5 of the tail at h 0.12.
_RADIAL_STEP = 2.5e-4
#: |tail| (Ry) below which the table is cut: the reach of the real-space sums.
_REACH_TOLERANCE = 1.0e-14
_TABLES: dict = {}

_POTENTIAL_KERNEL = r"""
extern "C" __global__ void upf_tail_potential(const double* points, const long n, const double* centres,
                                              const int* kinds, const int m, const double* tables, const int nr,
                                              const double dr, const double* reach, double* out) {
  __shared__ double lo[3][256], hi[3][256];
  __shared__ double box[6];
  const int tid = threadIdx.x;
  const long i = (long)blockDim.x * blockIdx.x + tid;
  const bool active = i < n;
  double x = 0.0, y = 0.0, z = 0.0;
  if (active) { x = points[3 * i]; y = points[3 * i + 1]; z = points[3 * i + 2]; }
  // the bounding box of the block's points: a centre farther than its reach from it adds nothing to the block
  lo[0][tid] = active ? x : 1e300; lo[1][tid] = active ? y : 1e300; lo[2][tid] = active ? z : 1e300;
  hi[0][tid] = active ? x : -1e300; hi[1][tid] = active ? y : -1e300; hi[2][tid] = active ? z : -1e300;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      for (int a = 0; a < 3; ++a) { lo[a][tid] = fmin(lo[a][tid], lo[a][tid + s]); hi[a][tid] = fmax(hi[a][tid], hi[a][tid + s]); }
    }
    __syncthreads();
  }
  if (tid == 0) { for (int a = 0; a < 3; ++a) { box[a] = lo[a][0]; box[3 + a] = hi[a][0]; } }
  __syncthreads();
  double sum = 0.0;
  for (int c = 0; c < m; ++c) {
    const double cx = centres[3 * c], cy = centres[3 * c + 1], cz = centres[3 * c + 2];
    const double r = reach[kinds[c]];
    const double ex = fmax(fmax(box[0] - cx, cx - box[3]), 0.0);
    const double ey = fmax(fmax(box[1] - cy, cy - box[4]), 0.0);
    const double ez = fmax(fmax(box[2] - cz, cz - box[5]), 0.0);
    if (ex * ex + ey * ey + ez * ez >= r * r) continue;
    const double dx = x - cx, dy = y - cy, dz = z - cz;
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= r * r) continue;
    const double t0 = sqrt(d2) / dr;
    const int k = (int)t0;
    const double f = t0 - k;
    const double* t = tables + (long)kinds[c] * nr;
    sum += t[k] + f * (t[k + 1] - t[k]);
  }
  if (active) out[i] += sum;
}
"""

_FORCE_KERNEL = r"""
extern "C" __global__ void upf_tail_forces(const double* points, const long n, const double* rho,
                                           const double* centres, const int* kinds, const int m,
                                           const double* tables, const int nr, const double dr,
                                           const double* reach, double* forces) {
  __shared__ double sx[256], sy[256], sz[256];
  __shared__ double box[6];
  const int tid = threadIdx.x;
  const long i = (long)blockDim.x * blockIdx.x + tid;
  const bool active = i < n;
  double x = 0.0, y = 0.0, z = 0.0, w = 0.0;
  if (active) { x = points[3 * i]; y = points[3 * i + 1]; z = points[3 * i + 2]; w = rho[i]; }
  // the bounding box of the block's points (a centre farther than its reach from it adds nothing to the block)
  sx[tid] = active ? x : 1e300; sy[tid] = active ? y : 1e300; sz[tid] = active ? z : 1e300;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) { sx[tid] = fmin(sx[tid], sx[tid + s]); sy[tid] = fmin(sy[tid], sy[tid + s]); sz[tid] = fmin(sz[tid], sz[tid + s]); }
    __syncthreads();
  }
  if (tid == 0) { box[0] = sx[0]; box[1] = sy[0]; box[2] = sz[0]; }
  __syncthreads();
  sx[tid] = active ? x : -1e300; sy[tid] = active ? y : -1e300; sz[tid] = active ? z : -1e300;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) { sx[tid] = fmax(sx[tid], sx[tid + s]); sy[tid] = fmax(sy[tid], sy[tid + s]); sz[tid] = fmax(sz[tid], sz[tid + s]); }
    __syncthreads();
  }
  if (tid == 0) { box[3] = sx[0]; box[4] = sy[0]; box[5] = sz[0]; }
  __syncthreads();
  for (int c = 0; c < m; ++c) {
    const double cx = centres[3 * c], cy = centres[3 * c + 1], cz = centres[3 * c + 2];
    const double r = reach[kinds[c]];
    const double ex = fmax(fmax(box[0] - cx, cx - box[3]), 0.0);
    const double ey = fmax(fmax(box[1] - cy, cy - box[4]), 0.0);
    const double ez = fmax(fmax(box[2] - cz, cz - box[5]), 0.0);
    if (ex * ex + ey * ey + ez * ez >= r * r) continue;  // the same for every thread of the block
    double fx = 0.0, fy = 0.0, fz = 0.0;
    if (active && w != 0.0) {
      const double dx = x - cx, dy = y - cy, dz = z - cz;
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < r * r && d2 > 0.0) {
        const double d = sqrt(d2);
        const double s = d / dr;
        const int k = (int)s;
        const double* t = tables + (long)kinds[c] * nr;
        const double g = w * (t[k + 1] - t[k]) / dr / d;
        fx = g * dx; fy = g * dy; fz = g * dz;
      }
    }
    sx[tid] = fx; sy[tid] = fy; sz[tid] = fz;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
      if (tid < s) { sx[tid] += sx[tid + s]; sy[tid] += sy[tid + s]; sz[tid] += sz[tid + s]; }
      __syncthreads();
    }
    if (tid == 0) { atomicAdd(&forces[3 * c], sx[0]); atomicAdd(&forces[3 * c + 1], sy[0]); atomicAdd(&forces[3 * c + 2], sz[0]); }
    __syncthreads();
  }
}
"""


def real_space_tail_table(potential, step: float) -> tuple[float, np.ndarray, float]:
    """``(dr, table, reach)``: the tail band-limited with the mask of the local filter of a grid of longest step
    ``step``, ``T(r) = (1/2 pi^2 r) int q t(q) F(q) sin(q r) dq`` (Ry) at ``r = j dr``, zero from ``reach`` on.

    The same ``t(q) F(q)`` as the reciprocal-space series of a 3-D cell: the file's tail (``r_s`` to ``r(msh)``, QE's
    integral) with its step at 10 bohr smoothed by the mask, which ends at 2.6 q0.  The transform is the sine series
    of ``r T(r)`` on ``[0, L]`` (``q_k = k pi/L``, one DST), exact while ``r T`` vanishes beyond ``L/2``."""

    from scipy.fft import dst

    from ..Pseudopotential.local_filter import MASK_FLOOR, filter_mask, local_mask

    centre, width = local_mask()
    key = (id(potential), float(step), centre, width)
    cached = _TABLES.get(key)
    if cached is not None and cached[0] is potential:
        return cached[1]
    ringing = 14.0 / (width * np.pi / float(step))
    support = TAIL_RADIUS + ringing
    length = 2.0 * support + 2.0
    count = int(math.ceil(length / _RADIAL_STEP))
    dr = length / count
    q = (np.pi / length) * np.arange(1, count)
    mask = filter_mask(q, float(step), centre, width)
    kept = int(np.flatnonzero(mask > MASK_FLOOR)[-1]) + 1 if np.any(mask > MASK_FLOOR) else 0
    coefficients = np.zeros(count - 1)
    qk = q[:kept]
    coefficients[:kept] = (np.pi / length) * qk * tail_form_factor(potential, qk) * mask[:kept] / (2.0 * np.pi**2)
    weighted = dst(coefficients, type=1) / 2.0  # r T(r) at r_j = j dr, j = 1 ... count - 1
    radii = dr * np.arange(1, count)
    table = np.empty(count)
    table[0] = float(np.sum(coefficients * q))
    table[1:] = weighted / radii
    significant = np.flatnonzero(np.abs(table) > _REACH_TOLERANCE)
    last = int(significant[-1]) if significant.size else 0
    last = min(last + 1, count - 2)
    table = table[: last + 2].copy()
    table[last + 1 :] = 0.0
    reach = float(dr * last)
    result = (float(dr), table, reach)
    _TABLES[key] = (potential, result)
    if len(_TABLES) > 64:
        _TABLES.pop(next(iter(_TABLES)))
    return result


#: The radius (bohr) of QE's cut of the table (``rcut``), where the file's tail ends.
TAIL_RADIUS = 10.0


def _centre_translations(grid, lattice_vectors, position: np.ndarray, reach: float) -> np.ndarray:
    """The translations of an atom's images that reach the grid: none for a cluster, the periodic directions of a
    wire or slab (Fortran's confined grids, Andrew Grieder's slab grid)."""

    if getattr(grid, "is_confined_periodic", False):
        return np.asarray(grid.image_translations(position, reach), dtype=np.float64).reshape(-1, 3)
    if lattice_vectors is None:
        return np.zeros((1, 3))
    from .ionic_potential import _periodic_image_translations

    dimensions = 2 if "Slab" in type(grid).__name__ else 3
    return _periodic_image_translations(np.asarray(lattice_vectors, dtype=np.float64), reach, dimensions)


def _real_space_setup(grid, atoms, potentials, lattice_vectors):
    """``(centres, owners, kinds, tables, dr, reaches)`` of the real-space sums, or ``None`` without a tail."""

    if upf_local_tail_setting() == "off":
        return None
    symbols = [symbol for symbol in dict.fromkeys(atom.symbol for atom in atoms) if has_local_tail(potentials[symbol])]
    if not symbols:
        return None
    from ..Pseudopotential.local_filter import filter_step

    step = filter_step(grid)
    entries = [real_space_tail_table(potentials[symbol], step) for symbol in symbols]
    dr = entries[0][0]
    size = max(entry[1].size for entry in entries)
    tables = np.zeros((len(symbols), size))
    for index, entry in enumerate(entries):
        if abs(entry[0] - dr) > 1e-15 * dr:
            raise ValueError("the radial steps of the UPF tails differ")
        tables[index, : entry[1].size] = entry[1]
    reaches = np.array([entry[2] for entry in entries])
    centres, owners, kinds = [], [], []
    for index, atom in enumerate(atoms):
        if atom.symbol not in symbols:
            continue
        kind = symbols.index(atom.symbol)
        position = np.asarray(atom.position, dtype=np.float64)
        for translation in _centre_translations(grid, lattice_vectors, position, reaches[kind]):
            centres.append(position + translation)
            owners.append(index)
            kinds.append(kind)
    return (np.asarray(centres, dtype=np.float64).reshape(-1, 3), np.asarray(owners, dtype=np.int64),
            np.asarray(kinds, dtype=np.int32), tables, dr, reaches)


def _host_tail_potential(points, centres, kinds, tables, dr, reaches):
    out = np.zeros(points.shape[0])
    for centre, kind in zip(centres, kinds):
        d = np.sqrt(np.sum((points - centre) ** 2, axis=1))
        inside = np.flatnonzero(d < reaches[kind])
        s = d[inside] / dr
        k = s.astype(np.int64)
        t = tables[kind]
        out[inside] += t[k] + (s - k) * (t[k + 1] - t[k])
    return out


def _host_tail_forces(points, rho, centres, kinds, tables, dr, reaches):
    forces = np.zeros((centres.shape[0], 3))
    for index, (centre, kind) in enumerate(zip(centres, kinds)):
        relative = points - centre
        d = np.sqrt(np.sum(relative**2, axis=1))
        inside = np.flatnonzero((d < reaches[kind]) & (d > 0.0))
        k = (d[inside] / dr).astype(np.int64)
        t = tables[kind]
        g = rho[inside] * (t[k + 1] - t[k]) / dr / d[inside]
        forces[index] = g @ relative[inside]
    return forces


def _device_kernels(cp):
    module = getattr(_device_kernels, "_cache", None)
    if module is None:
        module = (cp.RawKernel(_POTENTIAL_KERNEL, "upf_tail_potential"), cp.RawKernel(_FORCE_KERNEL, "upf_tail_forces"))
        _device_kernels._cache = module
    return module


def real_space_tail_potential(grid, atoms, potentials, specifications, lattice_vectors=None) -> np.ndarray | None:
    """The band-limited tail of every UPF species summed over its atoms (and their images along the periodic
    directions of a wire or slab) at the grid points (Ry), or ``None`` without a tail (:func:`real_space_tail_table`).

    The grid points within the reach of a centre (10 bohr plus the ringing of the mask, 12.7 bohr at h 0.12) take the
    linearly interpolated table; one kernel on the run's device (all centres per point), the same sums on the host."""

    setup = _real_space_setup(grid, atoms, potentials, lattice_vectors)
    if setup is None:
        return None
    centres, _, kinds, tables, dr, reaches = setup
    points = np.ascontiguousarray(np.asarray(grid.coordinates, dtype=np.float64))

    def work(xp):
        if xp is np:
            return _host_tail_potential(points, centres, kinds, tables, dr, reaches)
        potential_kernel, _ = _device_kernels(xp)
        out = xp.zeros(points.shape[0], dtype=np.float64)
        threads = 256
        blocks = (points.shape[0] + threads - 1) // threads
        potential_kernel(
            (blocks,), (threads,),
            (xp.asarray(points), np.int64(points.shape[0]), xp.asarray(centres), xp.asarray(kinds),
             np.int32(centres.shape[0]), xp.asarray(tables), np.int32(tables.shape[1]), np.float64(dr),
             xp.asarray(reaches), out),
        )
        return out

    return np.asarray(_on_device_or_host(work))


def real_space_tail_forces(grid, atoms, potentials, specifications, density, lattice_vectors=None) -> np.ndarray | None:
    """``-d/dR_a [dV sum_r rho(r) T(r)]`` of :func:`real_space_tail_potential` (Ry/bohr, ``(atoms, 3)``), or ``None``:
    the slope of the same linear interpolant, so the exact derivative of the energy it gives."""

    setup = _real_space_setup(grid, atoms, potentials, lattice_vectors)
    if setup is None:
        return None
    centres, owners, kinds, tables, dr, reaches = setup
    points = np.ascontiguousarray(np.asarray(grid.coordinates, dtype=np.float64))
    rho = np.asarray(density.get() if hasattr(density, "get") and not isinstance(density, np.ndarray) else density,
                     dtype=np.float64).reshape(-1)
    volume = float(grid.volume_element)

    def work(xp):
        if xp is np:
            return _host_tail_forces(points, rho, centres, kinds, tables, dr, reaches)
        _, force_kernel = _device_kernels(xp)
        out = xp.zeros(3 * centres.shape[0], dtype=np.float64)
        threads = 256
        blocks = (points.shape[0] + threads - 1) // threads
        force_kernel(
            (blocks,), (threads,),
            (xp.asarray(points), np.int64(points.shape[0]), xp.asarray(rho), xp.asarray(centres), xp.asarray(kinds),
             np.int32(centres.shape[0]), xp.asarray(tables), np.int32(tables.shape[1]), np.float64(dr),
             xp.asarray(reaches), out),
        )
        return out.reshape(-1, 3)

    per_centre = np.asarray(_on_device_or_host(work)).reshape(-1, 3)
    forces = np.zeros((len(atoms), 3))
    np.add.at(forces, owners, volume * per_centre)
    return forces


def add_real_space_tail(potential_on_grid, grid, atoms, potentials, specifications, lattice_vectors=None):
    """``potential_on_grid + T`` of :func:`real_space_tail_potential` (the same object without a tail)."""

    if potential_on_grid is None:
        return None
    tail = real_space_tail_potential(grid, atoms, potentials, specifications, lattice_vectors)
    if tail is None:
        return potential_on_grid
    if hasattr(potential_on_grid, "get") and not isinstance(potential_on_grid, np.ndarray):
        import cupy as cp

        return potential_on_grid + cp.asarray(tail)
    return np.asarray(potential_on_grid) + tail


def with_tail_forces(terms, grid, atoms, potentials, specifications, density, lattice_vectors=None):
    """Local force terms with the tail's force added to ``ionic`` (the same object without a tail): the reciprocal-
    space series of a 3-D cell, the real-space sums of a cluster, wire or slab."""

    if density is None:
        return terms
    if lattice_vectors is not None and not _confined(grid):
        tail = upf_tail_forces(grid, atoms, potentials, specifications, np.asarray(lattice_vectors, dtype=np.float64), density)
    else:
        tail = real_space_tail_forces(grid, atoms, potentials, specifications, density, lattice_vectors)
    if tail is None:
        return terms
    import dataclasses

    return dataclasses.replace(terms, ionic=np.asarray(terms.ionic) + tail)


__all__ = [
    "TAIL_RADIUS",
    "UPF_LOCAL_TAIL_ENV",
    "add_real_space_tail",
    "real_space_tail_forces",
    "real_space_tail_potential",
    "real_space_tail_table",
    "with_tail_forces",
    "add_upf_tail",
    "has_local_tail",
    "tail_form_factor",
    "upf_local_tail_setting",
    "upf_tail_forces",
    "upf_tail_potential",
]
