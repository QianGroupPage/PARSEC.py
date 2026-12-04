"""The pseudo-atomic first subspace on the device (``PARSEC_ATOMIC_START``).

:mod:`parsec_python.Eigensolvers.atomic_start` says what the start is and builds the host block ``B`` of the
pseudo-atomic orbitals of an operator's rows (a symmetry sector or the full grid).  Here the start is formed where
the operator lives.  The block of a cluster or of a bulk cell of the default routines is built on the device
(:class:`DeviceOrbitalBuilder`); other grids take the host block.  ``S = B^T B`` and ``B^T H B`` are formed from
``B^T`` times dense chunks of ``B`` and of ``H B`` (a few narrow blocks beside the sparse one), the
small problem is solved on the device, and the start columns ``B C`` are written into the trial basis chunk by
chunk.  Nothing grid-sized and as wide as the basis is allocated beside it.

Every step runs from one compiled module (:data:`_KERNEL_SOURCE`), the stable sort of the library, cuBLAS and the
symmetric eigensolver: a first run compiles one module for the start instead of a kernel for every array
operation (about eighty, 13-16 s on an A100 with an empty kernel cache).  Every sum runs in a fixed order, so that a
run repeats to the bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from parsec_python.Eigensolvers.atomic_start import (
    OVERLAP_CUTOFF,
    RANDOM_SHARE,
    VANISHING_NORM,
    atomic_start_requested,
    atomic_start_setting,
    open_shell,
)

from ..backends.cupy import require_cupy

# The bytes the dense chunks of the Ritz step may take on the device (two arrays of ``rows x chunk``).
_CHUNK_BYTES = 1 << 30
_MIN_CHUNK = 16
_MAX_CHUNK = 512
# A sector is built where its share of the grid times the functions of all the atoms reaches this share of its states.
_EXPECTED_SHARE = 0.8
# The candidate points (atoms x box offsets) of one launch of the device build.
_BUILD_POINTS = 1 << 23
# The threads of a block of the module's kernels (the block scans take eight warps).
_THREADS = 256
_MAX_BLOCKS = 65535 * 8


def _chunk_width(rows: int, columns: int, itemsize: int = 8, budget: int = _CHUNK_BYTES) -> int:
    width = int(budget) // max(2 * int(rows) * int(itemsize), 1)
    return int(max(_MIN_CHUNK, min(_MAX_CHUNK, width, max(int(columns), 1))))


def _ritz_chunk_bytes(cp: Any) -> int:
    """The bytes of the dense chunks of the Ritz step: an eighth of the free device memory (the trial basis is not
    allocated yet), from 1 to 4 GiB."""

    try:
        free, _total = cp.cuda.Device().mem_info
    except Exception:  # noqa: BLE001
        return _CHUNK_BYTES
    return int(min(max(free // 8, _CHUNK_BYTES), 4 * _CHUNK_BYTES))


_KERNEL_SOURCE = r"""
#define ATOMIC_THREADS 256

// The position of a flagged thread among the flagged threads of its block, in thread order, and their count
// (warp ballots: exact, the same on every call).  Every thread of the block calls it once.
__device__ __forceinline__ int atomic_block_prefix(const int flag, int* total)
{
    __shared__ int warp_totals[ATOMIC_THREADS / 32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, flag != 0);
    const int before = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) warp_totals[warp] = __popc(ballot);
    __syncthreads();
    int offset = 0, sum = 0;
    for (unsigned w = 0; w < ATOMIC_THREADS / 32; ++w) {
        if (w < warp) offset += warp_totals[w];
        sum += warp_totals[w];
    }
    *total = sum;
    return offset + before;
}

// The real harmonics of V_ion.ionic_potential.real_spherical_harmonics (same order and constants), l = 0 to 3.
__device__ __forceinline__ double atomic_harmonic(const int l, const int m, const double x, const double y,
                                                  const double z)
{
    if (l == 0) return 0.28209479177387814;
    if (l == 1) {
        const double c = 0.4886025119029199;
        return m == 0 ? c * x : (m == 1 ? c * y : c * z);
    }
    if (l == 2) {
        const double c = 1.0925484305920792;
        switch (m) {
            case 0: return c * x * y;
            case 1: return c * y * z;
            case 2: return c * x * z;
            case 3: return 0.31539156525252005 * (3.0 * z * z - 1.0);
            default: return 0.5 * c * (x * x - y * y);
        }
    }
    switch (m) {
        case 0: return 0.5900435899266435 * y * (3.0 * x * x - y * y);
        case 1: return 2.890611442640554 * x * y * z;
        case 2: return 0.4570457994644658 * y * (5.0 * z * z - 1.0);
        case 3: return 0.3731763325901154 * z * (5.0 * z * z - 3.0);
        case 4: return 0.4570457994644658 * x * (5.0 * z * z - 1.0);
        case 5: return 1.445305721320277 * z * (x * x - y * y);
        default: return 0.5900435899266435 * x * (x * x - 3.0 * y * y);
    }
}

// numpy.interp(d, radii, table, right=0)
__device__ __forceinline__ double atomic_interp(const double d, const double* radii, const double* table,
                                                const long long n)
{
    if (d > radii[n - 1]) return 0.0;
    if (d <= radii[0]) return table[0];
    long long lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const long long mid = (lo + hi) >> 1;
        if (radii[mid] <= d) lo = mid; else hi = mid;
    }
    const double slope = (table[hi] - table[lo]) / (radii[hi] - radii[lo]);
    return slope * (d - radii[lo]) + table[lo];
}

// The rows of a sector on the full grid: sector_map[p] = sector_of_wedge[full_to_wedge[p]] (-1 outside the sector),
// weights[p] = phases[p] * scale_of_wedge[full_to_wedge[p]].
extern "C" __global__ void atomic_sector_rows(
    const long long* full_to_wedge, const long long* sector_of_wedge, const double* phases,
    const double* scale_of_wedge, const long long n, long long* sector_map, double* weights)
{
    for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < n;
         p += (long long)gridDim.x * blockDim.x) {
        const long long w = full_to_wedge[p];
        sector_map[p] = sector_of_wedge[w];
        weights[p] = phases[p] * scale_of_wedge[w];
    }
}

// The points of the boxes of a batch of atoms (candidate = atom * box_size + offset) within the radius of a channel,
// on the grid and in the sector.  mode 0: the count of each block; mode 1: the 2l + 1 entries of each point at
// entry_base + (block_offsets[block] + position) * (2l + 1), key (column * size + row), value R_l(d) sqrt(dV) w Y_lm.
extern "C" __global__ void atomic_candidates(
    const int mode,
    const long long* bases, const double* centres, const long long* column_base, const long long atoms,
    const int* box, const long long box_size,
    const double* geometry, const long long* layout,
    const long long* lookup, const long long* sector_map, const double* weights, const int sectored,
    const double radius, const double* radii, const double* table, const long long radial_size,
    const double sqrt_dv, const int l, const long long size,
    int* block_counts, const long long* block_offsets, const long long entry_base,
    long long* keys, double* values)
{
    // geometry: the step vectors (row i = step i) and the shift; layout: the counts, index_min, cluster flag
    const long long candidate = (long long)blockIdx.x * ATOMIC_THREADS + threadIdx.x;
    long long row = -1;
    long long atom = 0;
    double weight = 1.0, rx = 0.0, ry = 0.0, rz = 0.0, d = 0.0;
    if (candidate < atoms * box_size) {
        atom = candidate / box_size;
        const long long offset = candidate - atom * box_size;
        long long integer[3];
        double shifted[3];
        for (int i = 0; i < 3; ++i) {
            integer[i] = bases[3 * atom + i] + (long long)box[3 * offset + i];
            shifted[i] = (double)integer[i] + geometry[9 + i];
        }
        rx = shifted[0] * geometry[0] + shifted[1] * geometry[3] + shifted[2] * geometry[6] - centres[3 * atom];
        ry = shifted[0] * geometry[1] + shifted[1] * geometry[4] + shifted[2] * geometry[7] - centres[3 * atom + 1];
        rz = shifted[0] * geometry[2] + shifted[1] * geometry[5] + shifted[2] * geometry[8] - centres[3 * atom + 2];
        d = sqrt(rx * rx + ry * ry + rz * rz);
        if (d <= radius) {
            long long local[3];
            bool inside = true;
            for (int i = 0; i < 3; ++i) {
                const long long count = layout[i];
                if (layout[6]) {
                    local[i] = integer[i] - layout[3 + i];
                    inside = inside && local[i] >= 0 && local[i] < count;
                } else {
                    local[i] = ((integer[i] % count) + count) % count;
                }
            }
            if (inside) {
                const long long full = lookup[(local[0] * layout[1] + local[1]) * layout[2] + local[2]];
                if (full >= 0) {
                    if (sectored) {
                        const long long s = sector_map[full];
                        if (s >= 0) {
                            row = s;
                            weight = weights[full];
                        }
                    } else {
                        row = full;
                    }
                }
            }
        }
    }
    int count;
    const int position = atomic_block_prefix(row >= 0, &count);
    if (mode == 0) {
        if (threadIdx.x == 0) block_counts[blockIdx.x] = count;
        return;
    }
    if (row < 0) return;
    const int width = 2 * l + 1;
    const long long entry = entry_base + (block_offsets[blockIdx.x] + position) * (long long)width;
    const double radial = atomic_interp(d, radii, table, radial_size) * sqrt_dv * weight;
    const double safe = d > 0.0 ? d : 1.0;
    const double x = d > 0.0 ? rx / safe : 0.0;
    const double y = d > 0.0 ? ry / safe : 0.0;
    const double z = d > 0.0 ? rz / safe : 0.0;
    for (int m = 0; m < width; ++m) {
        keys[entry + m] = (column_base[atom] + m) * size + row;
        values[entry + m] = radial * atomic_harmonic(l, m, x, y, z);
    }
}

// The runs of equal keys of keys[order[i]] (sorted).  mode 0: the runs that start in each block; mode 1: the key of
// each run and the sum of its values in their order at block_offsets[block] + position.
extern "C" __global__ void atomic_runs(
    const int mode, const long long* order, const long long* keys, const double* values, const long long n,
    int* block_counts, const long long* block_offsets, long long* unique_keys, double* unique_values)
{
    const long long i = (long long)blockIdx.x * ATOMIC_THREADS + threadIdx.x;
    int head = 0;
    long long key = 0;
    if (i < n) {
        key = keys[order[i]];
        head = (i == 0) || (keys[order[i - 1]] != key);
    }
    int count;
    const int position = atomic_block_prefix(head, &count);
    if (mode == 0) {
        if (threadIdx.x == 0) block_counts[blockIdx.x] = count;
        return;
    }
    if (!head) return;
    double sum = 0.0;
    for (long long j = i; j < n && keys[order[j]] == key; ++j) sum += values[order[j]];
    const long long target = block_offsets[blockIdx.x] + position;
    unique_keys[target] = key;
    unique_values[target] = sum;
}

// The CSR pointer and indices of sorted unique keys (segment = key / divisor, index = key % divisor).
extern "C" __global__ void atomic_pointers(
    const long long* keys, const long long n, const long long divisor, const long long segments,
    long long* pointer, int* indices)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i <= n;
         i += (long long)gridDim.x * blockDim.x) {
        const long long here = i < n ? keys[i] / divisor : segments;
        const long long before = i == 0 ? -1 : keys[i - 1] / divisor;
        for (long long s = before + 1; s <= here; ++s) pointer[s] = i;
        if (i < n) indices[i] = (int)(keys[i] - (keys[i] / divisor) * divisor);
    }
}

// The 2-norm of each segment (one block each, a fixed order of the sums).
extern "C" __global__ void atomic_segment_norms(
    const long long* pointer, const double* data, double* norms)
{
    __shared__ double part[ATOMIC_THREADS];
    const long long s = blockIdx.x;
    double sum = 0.0;
    for (long long k = pointer[s] + threadIdx.x; k < pointer[s + 1]; k += ATOMIC_THREADS) sum += data[k] * data[k];
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = ATOMIC_THREADS / 2; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) norms[s] = sqrt(part[0]);
}

// The kept segments, scaled (one block each).
extern "C" __global__ void atomic_compact(
    const long long* source, const long long* pointer, const long long* new_pointer, const double* scales,
    const double* data, const int* indices, double* out_data, int* out_indices)
{
    const long long segment = blockIdx.x;
    const long long from = pointer[source[segment]];
    const long long to = new_pointer[segment];
    const long long length = new_pointer[segment + 1] - to;
    const double scale = scales[segment];
    for (long long k = threadIdx.x; k < length; k += ATOMIC_THREADS) {
        out_data[to + k] = data[from + k] * scale;
        out_indices[to + k] = indices[from + k];
    }
}

// The keys of the transpose: index * segments + segment (one block per segment).
extern "C" __global__ void atomic_transpose_keys(
    const long long* pointer, const int* indices, const long long segments, long long* keys)
{
    const long long segment = blockIdx.x;
    for (long long k = pointer[segment] + threadIdx.x; k < pointer[segment + 1]; k += ATOMIC_THREADS)
        keys[k] = (long long)indices[k] * segments + segment;
}

extern "C" __global__ void atomic_gather(
    const long long* order, const long long* keys, const double* data, const long long n, long long* out_keys,
    double* out_data)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        out_keys[i] = keys[order[i]];
        out_data[i] = data[order[i]];
    }
}

// out[r, j] = sum_k data[k] * dense[indices[k], j] over the entries k of row row_first + r, in their order (the same
// bits on every call); dense and out by their strides.
extern "C" __global__ void csr_rows_dense(
    const long long* pointer, const int* indices, const double* data, const long long row_first,
    const long long rows, const long long columns,
    const double* dense, const long long dense_row, const long long dense_column,
    double* out, const long long out_row, const long long out_column)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long r = item / columns;
        const long long j = item - r * columns;
        const long long row = row_first + r;
        double sum = 0.0;
        for (long long k = pointer[row]; k < pointer[row + 1]; ++k)
            sum += data[k] * dense[(long long)indices[k] * dense_row + j * dense_column];
        out[r * out_row + j * out_column] = sum;
    }
}

// The rows first, first + 1, ... of a CSR matrix as the columns of a zeroed dense block (one block per row).
extern "C" __global__ void atomic_rows_to_dense(
    const long long* pointer, const int* indices, const double* data, const long long first, double* out,
    const long long out_row, const long long out_column)
{
    const long long row = first + blockIdx.x;
    for (long long k = pointer[row] + threadIdx.x; k < pointer[row + 1]; k += ATOMIC_THREADS)
        out[(long long)indices[k] * out_row + (long long)blockIdx.x * out_column] = data[k];
}

// out[i, j] = source[i, j] by their strides
extern "C" __global__ void atomic_copy(
    const double* source, const long long source_row, const long long source_column, const long long rows,
    const long long columns, double* out, const long long out_row, const long long out_column)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long i = item / columns;
        const long long j = item - i * columns;
        out[i * out_row + j * out_column] = source[i * source_row + j * source_column];
    }
}

// A square contiguous matrix a (a[i + n j] = A(i, j)): average 0 copies its lower triangle over the upper one,
// average 1 replaces both by their mean.
extern "C" __global__ void atomic_symmetrize(double* a, const long long n, const int average)
{
    const long long total = n * n;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long j = item / n;
        const long long i = item - j * n;
        if (i <= j) continue;
        const double lower = a[i + n * j];
        if (average) {
            const double mean = 0.5 * (lower + a[j + n * i]);
            a[i + n * j] = mean;
            a[j + n * i] = mean;
        } else {
            a[j + n * i] = lower;
        }
    }
}

// out (rows x columns, Fortran order) = source[:, first + j] / roots[j], source by its strides
extern "C" __global__ void atomic_divide_columns(
    const double* source, const long long source_row, const long long source_column, const long long rows,
    const long long columns, const long long first, const double* roots, double* out)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long j = item / rows;
        const long long i = item - j * rows;
        out[item] = source[i * source_row + (first + j) * source_column] / roots[j];
    }
}

// A uniform number in [-1, 1) for (seed, column, row): a SplitMix64 hash of the three.
__device__ __forceinline__ double atomic_uniform(const unsigned long long seed, const long long column,
                                                 const long long row)
{
    unsigned long long z = seed * 0x9E3779B97F4A7C15ULL + (unsigned long long)column * 0xD1B54A32D192ED03ULL
        + (unsigned long long)row * 0x8CB92BA72F3D8DD7ULL + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return 2.0 * ((double)(z >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

// The 2-norms of the random columns first, first + 1, ... (one block each, a fixed order of the sums).
extern "C" __global__ void atomic_noise_norms(
    const long long rows, const unsigned long long seed, const long long first, double* norms)
{
    __shared__ double part[ATOMIC_THREADS];
    const long long column = first + blockIdx.x;
    double sum = 0.0;
    for (long long i = threadIdx.x; i < rows; i += ATOMIC_THREADS) {
        const double r = atomic_uniform(seed, column, i);
        sum += r * r;
    }
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = ATOMIC_THREADS / 2; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) norms[blockIdx.x] = sqrt(part[0]);
}

// target[i, j] = values[i, j] + share r_ij / |r_j| (values C-ordered, target by its strides)
extern "C" __global__ void atomic_write_start(
    const double* values, const long long rows, const long long columns, double* target, const long long target_row,
    const long long target_column, const unsigned long long seed, const long long first, const double* norms,
    const double share)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long i = item / columns;
        const long long j = item - i * columns;
        target[i * target_row + j * target_column] =
            values[item] + (share / norms[j]) * atomic_uniform(seed, first + j, i);
    }
}
"""
_MODULES: dict = {}


def _module(cp: Any):
    """The compiled module of :data:`_KERNEL_SOURCE` on the current device."""

    from ..backends.cupy_compile import compile_cupy_raw

    device = int(cp.cuda.Device().id)
    module = _MODULES.get(device)
    if module is None:
        module = cp.RawModule(code=_KERNEL_SOURCE)
        compile_cupy_raw(module)
        _MODULES[device] = module
    return module


def _launch(cp: Any, name: str, blocks: int, arguments: tuple) -> None:
    _module(cp).get_function(name)((int(max(blocks, 1)),), (_THREADS,), arguments)


def _grid(total: int) -> int:
    return int(max(1, min((int(total) + _THREADS - 1) // _THREADS, _MAX_BLOCKS)))


def _blocks(total: int) -> int:
    """One block per ``_THREADS`` items (the kernels that scan their block)."""

    return int(max(1, (int(total) + _THREADS - 1) // _THREADS))


def _strides(array: Any) -> tuple:
    return tuple(int(stride) // int(array.itemsize) for stride in array.strides)


@dataclass
class DeviceRows:
    """A CSR matrix of the device: ``indptr`` (int64), ``indices`` (int32, unique and ascending in each row),
    ``data`` (float64)."""

    data: Any
    indices: Any
    indptr: Any
    shape: tuple

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def get(self):
        """The matrix as a SciPy CSR matrix of the host."""

        import scipy.sparse as sp

        return sp.csr_matrix(
            (self.data.get(), self.indices.get(), self.indptr.get()), shape=tuple(int(size) for size in self.shape)
        )

    def copy_to(self, cp: Any, device: int) -> "DeviceRows":
        with cp.cuda.Device(int(device)):
            return DeviceRows(cp.asarray(self.data), cp.asarray(self.indices), cp.asarray(self.indptr), self.shape)


def csr_times_dense(cp: Any, matrix: Any, dense: Any, *, row_first: int = 0, out: Any = None):
    """``matrix[row_first:] @ dense`` (a CSR matrix of the device times a dense block) with a fixed order of the
    sums: every call gives the same bits.  Into ``out`` where given (any strides), else a new C-ordered array."""

    rows = int(matrix.shape[0]) - int(row_first)
    columns = int(dense.shape[1])
    if out is None:
        out = cp.empty((rows, columns), dtype=cp.float64)
    if rows <= 0 or columns == 0:
        return out
    if dense.dtype != cp.float64:
        dense = dense.astype(cp.float64)
    pointer = cp.ascontiguousarray(matrix.indptr, dtype=cp.int64)
    indices = cp.ascontiguousarray(matrix.indices, dtype=cp.int32)
    data = cp.ascontiguousarray(matrix.data, dtype=cp.float64)
    dense_row, dense_column = _strides(dense)
    out_row, out_column = _strides(out)
    _launch(cp, "csr_rows_dense", _grid(rows * columns), (
        pointer, indices, data, np.int64(row_first), np.int64(rows), np.int64(columns),
        dense, np.int64(dense_row), np.int64(dense_column), out, np.int64(out_row), np.int64(out_column),
    ))
    return out


def _c_ordered(cp: Any, array: Any):
    """A C-ordered float64 copy of a 2-D array (the array itself where it is one)."""

    if array.dtype != cp.float64:
        array = array.astype(cp.float64)
    if array.flags.c_contiguous:
        return array
    rows, columns = map(int, array.shape)
    out = cp.empty((rows, columns), dtype=cp.float64)
    _copy_into(cp, array, out)
    return out


def _peer_copy(cp: Any, array: Any, stream: Any) -> Any:
    """A copy of the contiguous device array ``array`` on the current device, made on ``stream`` (``cupy.asarray``
    keeps an array of another device where it is)."""

    order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
    moved = cp.empty(array.shape, dtype=array.dtype, order=order)
    if array.nbytes:
        moved.data.copy_from_device_async(array.data, array.nbytes, stream)
    return moved


def _copy_into(cp: Any, source: Any, target: Any) -> None:
    rows, columns = map(int, source.shape)
    if rows == 0 or columns == 0:
        return
    source_row, source_column = _strides(source)
    target_row, target_column = _strides(target)
    _launch(cp, "atomic_copy", _grid(rows * columns), (
        source, np.int64(source_row), np.int64(source_column), np.int64(rows), np.int64(columns),
        target, np.int64(target_row), np.int64(target_column),
    ))


def _rows_to_dense(cp: Any, matrix: DeviceRows, first: int, count: int, order: str = "C"):
    """The rows ``first:first + count`` of ``matrix`` as the columns of a dense block (``shape[1] x count``)."""

    out = cp.zeros((int(matrix.shape[1]), int(count)), dtype=cp.float64, order=order)
    out_row, out_column = _strides(out)
    _launch(cp, "atomic_rows_to_dense", int(count), (
        matrix.indptr, matrix.indices, matrix.data, np.int64(first), out, np.int64(out_row), np.int64(out_column),
    ))
    return out


def _transposed_rows(cp: Any, matrix: DeviceRows) -> DeviceRows:
    """The transpose of a CSR matrix of the device (the stable sort of the library, then the module)."""

    segments, columns = map(int, matrix.shape)
    count = matrix.nnz
    keys = cp.empty(count, dtype=cp.int64)
    if count:
        _launch(cp, "atomic_transpose_keys", segments, (matrix.indptr, matrix.indices, np.int64(segments), keys))
    order = cp.argsort(keys)
    sorted_keys = cp.empty(count, dtype=cp.int64)
    data = cp.empty(count, dtype=cp.float64)
    if count:
        _launch(cp, "atomic_gather", _grid(count), (order, keys, matrix.data, np.int64(count), sorted_keys, data))
    del order, keys
    pointer = cp.empty(columns + 1, dtype=cp.int64)
    indices = cp.empty(count, dtype=cp.int32)
    _launch(cp, "atomic_pointers", _grid(count + 1), (
        sorted_keys, np.int64(count), np.int64(segments), np.int64(columns), pointer, indices,
    ))
    return DeviceRows(data, indices, pointer, (columns, segments))


@dataclass
class DeviceAtomicStart:
    """The lowest Ritz pairs of an operator in the span of its pseudo-atomic orbitals, kept as ``B`` and ``C``.

    ``values`` (host, ascending) are the Ritz values of the ``count`` columns ``B C``; ``transposed`` is ``B^T``
    (a :class:`DeviceRows`, rows of unit norm), ``coefficients`` is ``C`` (``n x count``, ``C^T S C = I``).
    """

    values: np.ndarray
    transposed: Any
    coefficients: Any
    count: int
    seconds: float
    # device -> (B^T, C) on that device, where the devices of a group hold copies (group_atomic_start)
    device_copies: dict | None = None
    # device -> B as a CSR matrix of that device (the transpose of B^T), made at its first use
    by_rows: dict | None = None
    # the projector of a unit of irreducible representations on the rows of its sector (``irrep_projection`` of its
    # operator): the start's span is ``P B``, its columns ``P B C``
    projection: Any = None
    # the start of a sector whose functions give fewer pairs than its basis, beside the starts of the others: its
    # columns lead a basis of random columns (operator_atomic_start, chebff.run_chebff)
    partial: bool = False

    def columns(self, start: int, stop: int, device: int | None = None):
        """The start columns ``start:stop`` (``B C[:, start:stop]``, projected by :attr:`projection`), a C-ordered
        array of the device of the start, or of ``device`` where it holds a copy."""

        cp, _ = require_cupy()

        transposed, coefficients = self.transposed, self.coefficients
        key = int(cp.cuda.Device().id)
        if device is not None and self.device_copies and int(device) in self.device_copies:
            transposed, coefficients = self.device_copies[int(device)]
            key = int(device)
        if self.by_rows is None:
            self.by_rows = {}
        by_rows = self.by_rows.get(key)
        if by_rows is None:
            by_rows = self.by_rows[key] = _transposed_rows(cp, transposed)
        block = _c_ordered(cp, coefficients[:, int(start) : int(stop)])
        out = csr_times_dense(cp, by_rows, block)
        if self.projection is not None:
            self.projection.apply(out, filtered=False)
        return out

    def release(self) -> None:
        """Drop the device arrays of the start (``B^T``, ``C`` and their copies) and give the device memory they and
        the chunks of :meth:`write_into` took back to the device, so that the trial basis's filter does not grow
        the memory pool around blocks it cannot reuse: a k07 sector of 521152 rows left 1.1 GiB of chunks of 128
        columns in the pool before its filter, and the first solve peaked 1.6 GiB above that of random vectors
        (A100).  The Ritz values stay."""

        cp, _ = require_cupy()
        devices = {int(self.coefficients.device.id)} if self.coefficients is not None else set()
        devices.update(int(device) for device in (self.device_copies or {}))
        self.transposed = self.coefficients = None
        self.device_copies = self.by_rows = None
        for device in devices:
            with cp.cuda.Device(device):
                cp.cuda.get_current_stream().synchronize()
                cp.get_default_memory_pool().free_all_blocks()

    def write_into(self, target: Any, first: int, seed: int, share: float = RANDOM_SHARE) -> None:
        """Write the start columns ``first, first + 1, ...`` into ``target`` (``rows x width``, on its device).

        Each column is ``B C e_j + share * r_j / |r_j|`` with ``r_j`` uniform in ``[-1, 1)`` from a hash of ``seed``,
        the column and the row (``'atomic+random'``): the random stream of PARSEC, which the host draws at about the
        cost of a filter cycle, is not drawn.  ``B C`` is formed on the device of the start and copied where
        ``target`` lies elsewhere: on the current streams of both devices, which events order (the stream of the
        target waits for the columns, the stream of the start for the copy before the next chunk takes their memory;
        both are the non-blocking streams of the sector threads, which a copy on the legacy streams does not wait for).
        """

        cp, _ = require_cupy()
        width = int(target.shape[1])
        rows = int(target.shape[0])
        there = int(target.device.id)
        home = there if self.device_copies and there in self.device_copies else int(self.coefficients.device.id)
        step = _chunk_width(rows, max(width, 1))
        hashed = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
        for offset in range(0, width, step):
            stop = min(offset + step, width)
            column = int(first) + offset
            with cp.cuda.Device(home):
                values = self.columns(column, int(first) + stop, home)
                if there != home:
                    home_stream = cp.cuda.get_current_stream()
                    formed = cp.cuda.Event(disable_timing=True)
                    formed.record(home_stream)
            with cp.cuda.Device(there):
                if there == home:
                    moved = values
                else:
                    # the copy on the stream of the target, after the columns are formed; the start's stream waits
                    # for it before the memory of the columns goes back to its pool
                    target_stream = cp.cuda.get_current_stream()
                    target_stream.wait_event(formed)
                    moved = _peer_copy(cp, values, target_stream)
                    copied = cp.cuda.Event(disable_timing=True)
                    copied.record(target_stream)
                    with cp.cuda.Device(home):
                        home_stream.wait_event(copied)
                norms = cp.empty(stop - offset, dtype=cp.float64)
                _launch(cp, "atomic_noise_norms", stop - offset, (np.int64(rows), hashed, np.int64(column), norms))
                view = target[:, offset:stop]
                target_row, target_column = _strides(view)
                _launch(cp, "atomic_write_start", _grid(rows * (stop - offset)), (
                    moved, np.int64(rows), np.int64(stop - offset), view, np.int64(target_row),
                    np.int64(target_column), hashed, np.int64(column), norms, np.float64(share),
                ))
                del moved, norms
            del values


def atomic_basis(group: Any, layout: Any, rows: int, start: DeviceAtomicStart, seed: int):
    """The trial basis of a first solve whose columns lie on several devices or MPI ranks, formed from the atomic
    start (:meth:`DeviceAtomicStart.write_into`) where the random draws would have been: a
    :class:`.distributed_state.DistributedBasis` for the devices of one process, a
    :class:`.mpi_shared_basis.SharedBasis` (the columns of this rank) for the ranks of a shared basis."""

    cp, _ = require_cupy()
    from .distributed_state import DistributedBasis, SectorDeviceGroup, _as_layout

    layout = _as_layout(layout)
    rows = int(rows)
    if isinstance(group, SectorDeviceGroup):
        tall, _piece = group._capacities(layout, group.row_edges(rows), sent=())
        blocks = []
        for device, width in zip(group.devices, layout.widths, strict=True):
            with cp.cuda.Device(device):
                blocks.append(group._block(cp, (rows, width), tall))
        def write(index, _device):
            for column, offset, count in layout.spans(index):
                start.write_into(blocks[index][:, offset : offset + count], column, seed)

        if start.device_copies:
            # every device writes its own columns from its copies of B^T and C
            group.map(write)
        else:
            for index in range(len(group.devices)):
                write(index, None)
        for device in group.devices:
            with cp.cuda.Device(device):
                cp.cuda.get_current_stream().synchronize()
        return DistributedBasis(group, blocks, layout)
    from .mpi_shared_basis import SharedBasis

    with cp.cuda.Device(group.device):
        block = group.allocate_columns(rows, layout)
        for column, offset, count in layout.spans(group.rank):
            start.write_into(block[:, offset : offset + count], column, seed)
        cp.cuda.get_current_stream().synchronize()
    return SharedBasis(group, block, layout)


def _ritz_chunks(
    cp: Any, transposed: DeviceRows, operator: Any, offsets, step: int, overlap: Any, projected: Any,
    projection: Any = None,
):
    """The chunks ``offset:offset + step`` of the lower triangles of ``S = B^T B`` and ``B^T H B`` (written into
    ``overlap`` and ``projected``): ``B^T`` times a dense chunk of ``B`` and of ``H B``.

    For a unit of irreducible representations on the rows of its sector (its operator's ``irrep_projection``, ``P``)
    the span is ``P B``: ``S = B^T P B`` and ``B^T P H P B = B^T H P B`` (``P`` is an orthogonal projector that
    commutes with ``H``), from the projected chunks.  ``projection``: that projector where ``operator`` does not
    carry it (the replica of another device of a group, ``_group_ritz``); else the operator's own."""

    if projection is None:
        projection = getattr(operator, "irrep_projection", None)
    count = int(transposed.shape[0])
    for offset in offsets:
        stop = min(int(offset) + int(step), count)
        width = stop - int(offset)
        dense = _rows_to_dense(cp, transposed, int(offset), width, "C")
        if projection is not None:
            projection.apply(dense, filtered=False)
        csr_times_dense(cp, transposed, dense, row_first=int(offset), out=overlap[offset:, offset:stop])
        del dense
        dense = _rows_to_dense(cp, transposed, int(offset), width, "F")
        if projection is not None:
            projection.apply(dense, filtered=False)
        applied = operator @ dense
        del dense
        applied = _c_ordered(cp, applied)
        csr_times_dense(cp, transposed, applied, row_first=int(offset), out=projected[offset:, offset:stop])
        del applied


def shared_atomic_start(group: Any, operator: Any, wanted: int) -> DeviceAtomicStart | None:
    """The atomic start of a basis that the MPI ranks of ``group`` share, one device each
    (:class:`.mpi_shared_basis.MPIShardGroup`).

    Every rank builds the block of the sector (each needs all of ``B`` for the columns it holds) and forms its share
    of the chunks of the lower triangles of ``S`` and ``B^T H B`` with its replica of the operator; a sum over the
    ranks gives every rank both, the owner solves the small problem and sends ``C`` and the Ritz values to the
    others, so that every rank takes the same window and cycles.  The ranks take the start only where every one of
    them could form its part (else every rank draws its random columns, as before).  Returns the start, or ``None``
    on every rank.
    """

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    cp, _ = require_cupy()
    comm = group.comm
    rank, size, owner = int(group.rank), int(group.size), int(group.owner)
    started = time.perf_counter()
    rows = int(operator.shape[0])
    transposed = None
    try:
        source = getattr(operator, "atomic_start", None)
        block = None if source is None else source(int(wanted))
        if block is not None and int(block.shape[1]) >= int(wanted) and int(block.shape[0]) == rows:
            transposed = _unit_rows_transposed(cp, block, rows, int(block.shape[1]))
        del block
    except cp.cuda.memory.OutOfMemoryError:
        transposed = None
        cp.get_default_memory_pool().free_all_blocks()
    count = -1 if transposed is None else int(transposed.shape[0])
    # (every rank built the same block: the ranks agree on its columns, or start at random)
    counts = comm.bcast(count if rank == owner else None, root=owner)
    if int(comm.allreduce(0 if count == counts and count >= int(wanted) else 1)) != 0:
        _recorded(operator, None, time.perf_counter() - started)
        return None
    build_seconds = time.perf_counter() - started
    ritz_started = time.perf_counter()
    failed = 0
    overlap = projected = None
    try:
        step = _chunk_width(rows, count, budget=_ritz_chunk_bytes(cp))
        overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
        projected = cp.zeros((count, count), dtype=cp.float64, order="F")
        _ritz_chunks(cp, transposed, operator, list(range(0, count, step))[rank::size], step, overlap, projected)
    except cp.cuda.memory.OutOfMemoryError:
        failed = 1
        overlap = projected = None
        cp.get_default_memory_pool().free_all_blocks()
    if int(comm.allreduce(failed)) != 0:
        _recorded(operator, None, time.perf_counter() - started)
        return None
    host_overlap = np.ascontiguousarray(cp.asnumpy(overlap))
    host_projected = np.ascontiguousarray(cp.asnumpy(projected))
    del overlap, projected
    total_overlap = np.empty_like(host_overlap)
    total_projected = np.empty_like(host_projected)
    comm.Allreduce(host_overlap, total_overlap)
    comm.Allreduce(host_projected, total_projected)
    del host_overlap, host_projected
    solved = None
    if rank == owner:
        start = _solve_ritz(
            cp, transposed, cp.asarray(np.asfortranarray(total_overlap)),
            cp.asarray(np.asfortranarray(total_projected)), int(wanted),
        )
        if start is not None and start.count >= int(wanted):
            solved = (start.values, cp.asnumpy(start.coefficients))
    del total_overlap, total_projected
    solved = comm.bcast(solved, root=owner)
    if solved is None:
        _recorded(operator, None, build_seconds)
        return None
    values, coefficients = solved
    start = DeviceAtomicStart(
        values=np.asarray(values, dtype=np.float64),
        transposed=transposed,
        coefficients=cp.asarray(coefficients),
        count=int(coefficients.shape[1]),
        seconds=time.perf_counter() - ritz_started,
        projection=getattr(operator, "irrep_projection", None),
    )
    cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


@dataclass
class TransposedBlock:
    """A block ``B`` (``rows x n``) given by ``B^T`` as a :class:`DeviceRows` (the CSC form of ``B``), its columns of
    unit norm: what :class:`DeviceOrbitalBuilder` returns."""

    matrix: Any
    shape: tuple

    @property
    def nnz(self) -> int:
        return int(self.matrix.nnz)


def _unique_entries(cp: Any, keys: Any, values: Any):
    """The sorted unique keys of ``(keys, values)`` and the sums of the values of each key in the order they come
    (the stable sort of the library, then the module): the same bits on every call."""

    count = int(keys.size)
    order = cp.argsort(keys)
    blocks = _blocks(count)
    block_counts = cp.empty(blocks, dtype=cp.int32)
    unused_keys = cp.empty(1, dtype=cp.int64)
    unused_values = cp.empty(1, dtype=cp.float64)
    unused_offsets = cp.empty(1, dtype=cp.int64)
    _launch(cp, "atomic_runs", blocks, (
        np.int32(0), order, keys, values, np.int64(count), block_counts, unused_offsets, unused_keys, unused_values,
    ))
    host_counts = cp.asnumpy(block_counts).astype(np.int64)
    offsets = np.zeros(blocks, dtype=np.int64)
    np.cumsum(host_counts[:-1], out=offsets[1:])
    runs = int(host_counts.sum())
    unique_keys = cp.empty(runs, dtype=cp.int64)
    unique_values = cp.empty(runs, dtype=cp.float64)
    _launch(cp, "atomic_runs", blocks, (
        np.int32(1), order, keys, values, np.int64(count), block_counts, cp.asarray(offsets), unique_keys,
        unique_values,
    ))
    return unique_keys, unique_values


def _unit_columns(cp: Any, keys: Any, values: Any, columns: int, size: int) -> DeviceRows | None:
    """``B^T`` (rows of unit norm, the vanishing ones dropped) of the unique sorted keys ``column * size + row`` of the
    entries of ``B``; ``None`` where none is left."""

    count = int(keys.size)
    pointer = cp.empty(int(columns) + 1, dtype=cp.int64)
    indices = cp.empty(count, dtype=cp.int32)
    _launch(cp, "atomic_pointers", _grid(count + 1), (
        keys, np.int64(count), np.int64(size), np.int64(columns), pointer, indices,
    ))
    if int(columns) == 0:
        return None
    norms = cp.empty(int(columns), dtype=cp.float64)
    _launch(cp, "atomic_segment_norms", int(columns), (pointer, values, norms))
    host_norms = cp.asnumpy(norms)
    host_pointer = cp.asnumpy(pointer)
    held = host_norms > VANISHING_NORM
    kept = int(np.count_nonzero(held))
    if kept == 0:
        return None
    lengths = np.diff(host_pointer)[held]
    new_pointer = np.zeros(kept + 1, dtype=np.int64)
    np.cumsum(lengths, out=new_pointer[1:])
    scales = 1.0 / host_norms[held]
    total = int(new_pointer[-1])
    data = cp.empty(total, dtype=cp.float64)
    rows = cp.empty(total, dtype=cp.int32)
    device_pointer = cp.asarray(new_pointer)
    _launch(cp, "atomic_compact", kept, (
        cp.asarray(np.flatnonzero(held).astype(np.int64)), pointer, device_pointer, cp.asarray(scales), values,
        indices, data, rows,
    ))
    return DeviceRows(data, rows, device_pointer, (kept, int(size)))


def _unit_rows_transposed(cp: Any, block: Any, rows: int, count: int):
    """``B^T`` of a block (a :class:`TransposedBlock`, a device sparse matrix or a host one) as a :class:`DeviceRows`
    with rows of unit norm, the vanishing ones dropped; ``None`` for a complex or empty block.  A host block is
    summed, scaled and cut on the host."""

    import scipy.sparse as sp

    if isinstance(block, TransposedBlock):
        return block.matrix
    if not sp.issparse(block) and hasattr(block, "get"):
        block = block.get()
    if np.iscomplexobj(block.data):
        return None
    host = sp.csc_matrix(block, dtype=np.float64)
    host.sum_duplicates()
    host.sort_indices()
    columns = int(host.shape[1])
    lengths = np.diff(host.indptr).astype(np.int64)
    column_of = np.repeat(np.arange(columns, dtype=np.int64), lengths)
    norms = np.sqrt(np.bincount(column_of, weights=host.data * host.data, minlength=columns))
    held = norms > VANISHING_NORM
    kept = int(np.count_nonzero(held))
    if kept == 0:
        return None
    keep = held[column_of]
    data = host.data[keep] * np.repeat(1.0 / norms[held], lengths[held])
    pointer = np.zeros(kept + 1, dtype=np.int64)
    np.cumsum(lengths[held], out=pointer[1:])
    return DeviceRows(
        cp.asarray(data), cp.asarray(host.indices[keep].astype(np.int32)), cp.asarray(pointer), (kept, int(rows))
    )


def device_atomic_start(operator: Any, block: Any, wanted: int) -> DeviceAtomicStart | None:
    """The Ritz pairs of :class:`DeviceAtomicStart` for ``operator`` (on the current device) and a block of orbitals.

    ``block`` is the host block (SciPy) or a :class:`TransposedBlock` (:class:`DeviceOrbitalBuilder`).  ``None``
    where it is empty or does not match the rows of the operator.  The columns are scaled to unit norm first (the
    overlap then has a unit diagonal).  The start holds at most ``wanted`` columns, fewer where the span has fewer.
    """

    cp, _ = require_cupy()

    if block is None:
        return None
    rows, count = map(int, block.shape)
    if count == 0 or rows != int(operator.shape[0]):
        return None
    started = time.perf_counter()
    transposed = _unit_rows_transposed(cp, block, rows, count)
    if transposed is None:
        return None
    count = int(transposed.shape[0])
    # (a sparse product B^T B takes a library workspace of many times the block: dense chunks instead; only the
    # lower triangle of the two symmetric matrices is formed)
    overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
    projected = cp.zeros((count, count), dtype=cp.float64, order="F")
    step = _chunk_width(rows, count, budget=_ritz_chunk_bytes(cp))
    _ritz_chunks(cp, transposed, operator, range(0, count, step), step, overlap, projected)
    start = _solve_ritz(cp, transposed, overlap, projected, wanted)
    if start is not None:
        start.seconds = time.perf_counter() - started
        start.projection = getattr(operator, "irrep_projection", None)
    return start


def group_atomic_start(group: Any, operator: Any, wanted: int) -> DeviceAtomicStart | None:
    """The atomic start of a sector whose basis the devices of ``group`` hold
    (:class:`.distributed_state.SectorDeviceGroup`), its Ritz step spread over them.

    The block is built on the owner and copied to every device; each device applies its operator (the owner's or
    its replica, which takes the owner's potential first) to its share of the chunks of ``B`` and forms their parts
    of the lower triangles of ``S`` and ``B^T H B``, which the owner gathers and solves.  The start then keeps a copy
    of ``B^T`` and ``C`` on every device (``device_copies``), from which each writes its columns of the basis.
    The same numbers as :func:`device_atomic_start`.
    """

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    source = getattr(operator, "atomic_start", None)
    if source is None:
        return None
    cp, _ = require_cupy()
    started = time.perf_counter()
    rows = int(operator.shape[0])
    try:
        block = source(int(wanted))
        if block is None or int(block.shape[1]) < int(wanted) or int(block.shape[0]) != rows:
            return _recorded(operator, None, time.perf_counter() - started)
        transposed = _unit_rows_transposed(cp, block, rows, int(block.shape[1]))
        del block
        if transposed is None or int(transposed.shape[0]) < int(wanted):
            return _recorded(operator, None, time.perf_counter() - started)
        build_seconds = time.perf_counter() - started
        ritz_started = time.perf_counter()
        start = _group_ritz(cp, group, operator, transposed, int(wanted))
    except cp.cuda.memory.OutOfMemoryError:
        for device in group.devices:
            with cp.cuda.Device(device):
                cp.get_default_memory_pool().free_all_blocks()
        return _recorded(operator, None, time.perf_counter() - started)
    if start is not None:
        start.seconds = time.perf_counter() - ritz_started
        start.projection = getattr(operator, "irrep_projection", None)
        if start.count < int(wanted):
            _note_usable(source, start.count)
            start = None
    # the temporaries of the step back to the devices before the trial basis is allocated
    for device in group.devices:
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


def _group_ritz(cp: Any, group: Any, operator: Any, transposed: DeviceRows, wanted: int) -> DeviceAtomicStart | None:
    count, rows = map(int, transposed.shape)
    owner = int(group.owner)
    cp.cuda.get_current_stream().synchronize()
    potential = cp.asnumpy(operator.effective_potential)
    copies = {owner: transposed}
    for device in group.devices:
        if int(device) == owner:
            continue
        copies[int(device)] = transposed.copy_to(cp, int(device))
        with cp.cuda.Device(device):
            group._operator(device).effective_potential.set(potential)
            cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(owner):
        step = _chunk_width(rows, count, budget=_ritz_chunk_bytes(cp))
    starts = list(range(0, count, step))
    parts: dict = {}
    # (the replicas of the other devices carry no projector of a unit: every device projects with the owner's,
    # whose tables IrrepProjection keeps per device, as the filter of the group does)
    projection = getattr(operator, "irrep_projection", None)

    def work(index, device):
        device = int(device)
        local = copies[device]
        own = group._operator(device)
        found = []
        for chunk in starts[index :: len(group.devices)]:
            stop = min(chunk + step, count)
            overlap_part = cp.empty((count - chunk, stop - chunk), dtype=cp.float64, order="F")
            projected_part = cp.empty((count - chunk, stop - chunk), dtype=cp.float64, order="F")
            _ritz_chunks(cp, local, own, (chunk,), step, _Offset(overlap_part, chunk), _Offset(projected_part, chunk),
                         projection=projection)
            found.append((chunk, stop, overlap_part, projected_part))
        parts[index] = found

    group.map(work)
    with cp.cuda.Device(owner):
        overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
        projected = cp.zeros((count, count), dtype=cp.float64, order="F")
        for found in parts.values():
            for chunk, stop, overlap_part, projected_part in found:
                _copy_into(cp, cp.asarray(overlap_part), overlap[chunk:, chunk:stop])
                _copy_into(cp, cp.asarray(projected_part), projected[chunk:, chunk:stop])
        parts.clear()
        start = _solve_ritz(cp, transposed, overlap, projected, wanted)
        if start is None:
            return None
        copied = {owner: (transposed, start.coefficients)}
        for device in group.devices:
            if int(device) == owner:
                continue
            with cp.cuda.Device(device):
                copied[int(device)] = (copies[int(device)], cp.asarray(start.coefficients))
                cp.cuda.get_current_stream().synchronize()
        start.device_copies = copied
    return start


class _Offset:
    """A chunk ``(count - chunk) x width`` that stands for the columns ``chunk:`` of a ``count x count`` matrix:
    ``view[chunk:, chunk:stop]`` is the chunk itself (:func:`_ritz_chunks` of one chunk)."""

    def __init__(self, part: Any, chunk: int) -> None:
        self.part = part
        self.chunk = int(chunk)

    def __getitem__(self, key):
        rows, columns = key
        if rows.start != self.chunk or columns.start != self.chunk:
            raise IndexError("a chunk view takes only its own chunk")
        return self.part


def _solve_ritz(cp: Any, transposed: Any, overlap: Any, projected: Any, wanted: int) -> DeviceAtomicStart | None:
    """The lowest Ritz pairs (at most ``wanted``) of the lower triangles ``overlap`` and ``projected`` (Fortran-ordered
    device arrays, overwritten), as a start; ``None`` where the overlap holds no direction or a value is not
    finite."""

    count = int(overlap.shape[0])
    _launch(cp, "atomic_symmetrize", _grid(count * count), (overlap, np.int64(count), np.int32(0)))
    _launch(cp, "atomic_symmetrize", _grid(count * count), (projected, np.int64(count), np.int32(0)))
    values, vectors = cp.linalg.eigh(overlap)
    del overlap
    host = cp.asnumpy(values)
    del values
    if not np.all(np.isfinite(host)):
        return None
    # canonical orthogonalization: the directions above OVERLAP_CUTOFF of the largest value (the last ones: eigh
    # sorts them)
    kept = host > OVERLAP_CUTOFF * max(float(host[-1]), 1.0e-300)
    first = int(np.argmax(kept)) if bool(np.any(kept)) else count
    width = count - first
    if width <= 0:
        return None
    transform = cp.empty((count, width), dtype=cp.float64, order="F")
    vector_row, vector_column = _strides(vectors)
    _launch(cp, "atomic_divide_columns", _grid(count * width), (
        vectors, np.int64(vector_row), np.int64(vector_column), np.int64(count), np.int64(width), np.int64(first),
        cp.asarray(np.sqrt(host[first:])), transform,
    ))
    del vectors
    reduced = transform.T @ projected @ transform
    del projected
    if not (reduced.flags.c_contiguous or reduced.flags.f_contiguous):
        reduced = _c_ordered(cp, reduced)
    _launch(cp, "atomic_symmetrize", _grid(width * width), (reduced, np.int64(width), np.int32(1)))
    theta, rotation = cp.linalg.eigh(reduced)
    del reduced
    held = min(int(wanted), int(theta.size))
    coefficients = transform @ rotation[:, :held]
    host_values = cp.asnumpy(theta)[:held].astype(np.float64)
    del rotation, transform, theta
    cp.cuda.get_current_stream().synchronize()
    if not np.all(np.isfinite(host_values)):
        return None
    return DeviceAtomicStart(
        values=host_values, transposed=transposed, coefficients=coefficients, count=held, seconds=0.0
    )


def _recorded(operator: Any, start: DeviceAtomicStart | None, build_seconds: float) -> DeviceAtomicStart | None:
    """Count the seconds of an atomic start on the record of ``operator``; returns ``start``."""

    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_seconds"):
        stats.atomic_start_host_seconds += build_seconds
        if start is not None:
            stats.atomic_start_seconds += start.seconds
            stats.atomic_start_columns += int(start.count)
            stats.atomic_start_solves += 1
    return start


class DeviceOrbitalBuilder:
    """The block of the pseudo-atomic orbitals of a sector, built on the device of the sector.

    For a cluster grid (points ``(i + s) h``, rows from its lookup table) and a bulk cell of the default routines
    (points ``(i + s) S`` with the step vectors ``S``, rows from the lookup of ``i`` modulo the counts) every atom
    takes the box of integers around it, keeps the points within the radius of each channel and writes
    ``R_l Y_lm sqrt(dV)`` at their sector rows with the phase of the sector and ``1 / sqrt(|O_w|)``.  A point that
    the box of one atom holds several times modulo the counts is a periodic image of the atom, and its entries add
    up: the sum over the images of :func:`parsec_python.Eigensolvers.atomic_start.build_atomic_orbitals`.  The point
    formula is checked against the coordinates of the grid at preparation; another grid takes the host block
    (:attr:`reason`).
    """

    def __init__(self, source: Any) -> None:
        from parsec_python.Eigensolvers.atomic_start import species_channels

        self.source = source
        self.reason: str | None = None
        self.cluster = False
        self._device_tables: dict = {}
        try:
            self._describe(source.grid)
        except Exception as error:  # noqa: BLE001 - the host block then
            self.reason = f"grid not taken on the device ({error})"
            return
        indices = source._atom_indices()
        atoms = source.atoms if indices is None else [source.atoms[int(index)] for index in indices]
        self.positions = np.asarray([atom.position for atom in atoms], dtype=np.float64).reshape(-1, 3)
        self.symbols = np.asarray([atom.symbol for atom in atoms])
        self.channels = {}
        for symbol in sorted(set(self.symbols.tolist())):
            channels = species_channels(source.potentials[symbol], unoccupied=source.unoccupied)
            if any(channel.angular_momentum > 3 for channel in channels):
                self.reason = "a channel above l = 3"
                return
            self.channels[symbol] = channels
        self.sqrt_dv = float(np.sqrt(source.grid.volume_element))

    def _describe(self, grid: Any) -> None:
        from parsec_python.Grid.cluster import RealSpaceGrid
        from parsec_python.Grid.pbc import PeriodicRealSpaceGrid

        lookup = getattr(grid, "lookup", None)
        integers = getattr(grid, "integer_coordinates", None)
        if lookup is None or integers is None:
            raise ValueError("no lookup table")
        if self.source.lattice_vectors is None:
            if not isinstance(grid, RealSpaceGrid):
                raise ValueError("not a cluster grid")
            self.cluster = True
            self.steps = np.eye(3) * float(grid.spacing)
            self.shift = np.asarray(grid.settings.shift, dtype=np.float64)
            self.index_min = np.asarray(grid.index_min, dtype=np.int64)
        else:
            if type(grid) is not PeriodicRealSpaceGrid or getattr(grid.settings, "fortran_routines", False):
                raise ValueError("not a bulk cell of the default routines")
            self.steps = np.asarray(grid.step_vectors, dtype=np.float64)
            self.shift = np.asarray(grid.shift, dtype=np.float64)
            self.index_min = np.zeros(3, dtype=np.int64)
        self.counts = np.asarray(lookup.shape, dtype=np.int64)
        # the point formula and the lookup against the grid, at a sample of rows
        size = int(grid.size)
        sample = np.unique(np.concatenate((np.arange(min(size, 512)), np.linspace(0, size - 1, 512).astype(np.int64))))
        integer = np.asarray(integers[sample], dtype=np.int64)
        local = integer - self.index_min if self.cluster else np.mod(integer, self.counts)
        if np.any(local < 0) or np.any(local >= self.counts):
            raise ValueError("integer coordinates outside the lookup table")
        if not np.array_equal(np.asarray(lookup[local[:, 0], local[:, 1], local[:, 2]], dtype=np.int64), sample):
            raise ValueError("a lookup that does not give the rows of the points")
        cell_integer = integer if self.cluster else np.mod(integer, self.counts)
        formula = (cell_integer + self.shift) @ self.steps
        coordinates = np.asarray(grid.coordinates[sample], dtype=np.float64)
        if float(np.max(np.abs(formula - coordinates))) > 1.0e-8 * max(1.0, float(np.max(np.abs(coordinates)))):
            raise ValueError("points that the step formula does not give")
        self.lookup = lookup

    @property
    def available(self) -> bool:
        return self.reason is None

    def _tables(self, cp: Any):
        device = int(cp.cuda.Device().id)
        tables = self._device_tables.get(device)
        if tables is None:
            lookup = cp.asarray(np.ascontiguousarray(self.lookup, dtype=np.int64).ravel())
            radial = {
                symbol: [
                    (channel, cp.asarray(np.asarray(channel.radii, dtype=np.float64)),
                     cp.asarray(np.asarray(channel.radial, dtype=np.float64)))
                    for channel in channels
                ]
                for symbol, channels in self.channels.items()
            }
            geometry = cp.asarray(np.concatenate((np.asarray(self.steps, dtype=np.float64).ravel(), self.shift)))
            layout = cp.asarray(
                np.concatenate((self.counts, self.index_min, [1 if self.cluster else 0])).astype(np.int64)
            )
            tables = self._device_tables[device] = (lookup, radial, geometry, layout)
        return tables

    def _sector_rows(self, cp: Any, decomposition: Any, index: int):
        """The sector row (-1 outside) and the weight of every row of the full grid for sector ``index``."""

        reduction = decomposition.reduction
        full_to_wedge = cp.asarray(np.asarray(reduction.full_to_wedge, dtype=np.int64))
        sector_of_wedge = cp.asarray(np.asarray(decomposition.orbit_to_sector[index], dtype=np.int64))
        phases = cp.asarray(np.asarray(decomposition.phases[index], dtype=np.float64))
        scale = cp.asarray(1.0 / np.sqrt(np.asarray(reduction.multiplicities, dtype=np.float64)))
        count = int(full_to_wedge.size)
        sector_map = cp.empty(count, dtype=cp.int64)
        weights = cp.empty(count, dtype=cp.float64)
        _launch(cp, "atomic_sector_rows", _grid(count), (
            full_to_wedge, sector_of_wedge, phases, scale, np.int64(count), sector_map, weights,
        ))
        return sector_map, weights

    def block(self, decomposition: Any, representation: int | None):
        """The block of the orbitals in sector ``representation`` (every row of the grid without a decomposition)
        as a :class:`TransposedBlock`: columns that vanish there dropped, the others of unit norm.  ``None`` where
        none is left."""

        cp, _ = require_cupy()
        lookup, radial, geometry, layout = self._tables(cp)
        inverse = np.linalg.inv(self.steps)
        if decomposition is None:
            size = int(self.source.grid.size)
            sector_map = cp.empty(1, dtype=cp.int64)
            weights = cp.empty(1, dtype=cp.float64)
            sectored = 0
        else:
            index = int(representation)
            sector_map, weights = self._sector_rows(cp, decomposition, index)
            size = int(decomposition.sector_size(index))
            sectored = 1
        # one column range per atom and channel, in the order of the atoms (as on the host)
        widths = {
            symbol: [2 * channel.angular_momentum + 1 for channel in channels]
            for symbol, channels in self.channels.items()
        }
        per_atom = np.asarray([sum(widths[symbol]) for symbol in self.symbols.tolist()], dtype=np.int64)
        atom_starts = np.concatenate(([0], np.cumsum(per_atom)[:-1])).astype(np.int64) if per_atom.size else per_atom
        total = int(per_atom.sum())
        diagonal = float(np.linalg.norm(self.steps.sum(axis=0)))
        # the launches: every batch of atoms of a channel, its box of integers around each atom
        plan = []
        for symbol, channels in radial.items():
            members = np.flatnonzero(self.symbols == symbol)
            if not members.size:
                continue
            channel_offset = 0
            for channel, radii, table in channels:
                reach = np.ceil(channel.radius * np.linalg.norm(inverse, axis=0)).astype(np.int64) + 1
                axes = [np.arange(-int(r), int(r) + 1, dtype=np.int64) for r in reach]
                box = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
                box = box[np.linalg.norm(box @ self.steps, axis=1) <= channel.radius + 2.0 * diagonal]
                device_box = cp.asarray(np.ascontiguousarray(box, dtype=np.int32))
                batch = max(1, _BUILD_POINTS // max(int(box.shape[0]), 1))
                for first in range(0, members.size, batch):
                    chosen = members[first : first + batch]
                    centres = np.ascontiguousarray(self.positions[chosen])
                    bases = np.floor(centres @ inverse - self.shift).astype(np.int64)
                    plan.append(dict(
                        l=int(channel.angular_momentum), radius=float(channel.radius), radii=radii, table=table,
                        box=device_box, box_size=int(box.shape[0]), atoms=int(chosen.size),
                        centres=cp.asarray(centres), bases=cp.asarray(np.ascontiguousarray(bases)),
                        column_base=cp.asarray(atom_starts[chosen] + channel_offset),
                    ))
                channel_offset += 2 * channel.angular_momentum + 1
        if not plan or total == 0:
            return None
        edges = np.zeros(len(plan) + 1, dtype=np.int64)
        for number, launch in enumerate(plan):
            edges[number + 1] = edges[number] + _blocks(launch["atoms"] * launch["box_size"])
        block_counts = cp.empty(int(edges[-1]), dtype=cp.int32)
        unused_offsets = cp.empty(1, dtype=cp.int64)
        unused_keys = cp.empty(1, dtype=cp.int64)
        unused_values = cp.empty(1, dtype=cp.float64)

        tables = (geometry, layout, lookup, sector_map, weights)

        def arguments(mode, launch, counts, offsets, entry_base, keys, values, tables=tables):
            return (
                np.int32(mode), launch["bases"], launch["centres"], launch["column_base"], np.int64(launch["atoms"]),
                launch["box"], np.int64(launch["box_size"]), *tables,
                np.int32(sectored), np.float64(launch["radius"]), launch["radii"], launch["table"],
                np.int64(launch["radii"].size), np.float64(self.sqrt_dv), np.int32(launch["l"]), np.int64(size),
                counts, offsets, np.int64(entry_base), keys, values,
            )

        for number, launch in enumerate(plan):
            counts = block_counts[int(edges[number]) : int(edges[number + 1])]
            _launch(cp, "atomic_candidates", int(counts.size), arguments(
                0, launch, counts, unused_offsets, 0, unused_keys, unused_values))
        host_counts = cp.asnumpy(block_counts).astype(np.int64)
        entries = 0
        offsets = []
        for number, launch in enumerate(plan):
            counts = host_counts[int(edges[number]) : int(edges[number + 1])]
            starts = np.zeros(counts.size, dtype=np.int64)
            np.cumsum(counts[:-1], out=starts[1:])
            offsets.append((entries, starts))
            entries += int(counts.sum()) * (2 * launch["l"] + 1)
        if entries == 0:
            return None
        keys = cp.empty(entries, dtype=cp.int64)
        values = cp.empty(entries, dtype=cp.float64)
        for number, launch in enumerate(plan):
            entry_base, starts = offsets[number]
            counts = block_counts[int(edges[number]) : int(edges[number + 1])]
            _launch(cp, "atomic_candidates", int(counts.size), arguments(
                1, launch, counts, cp.asarray(starts), entry_base, keys, values))
        del plan, block_counts, sector_map, weights, tables, arguments
        # the CSC form of B (the CSR form of B^T), its repeated entries (images of an atom, partners of a sector row)
        # summed in a fixed order
        unique_keys, unique_values = _unique_entries(cp, keys, values)
        del keys, values
        transposed = _unit_columns(cp, unique_keys, unique_values, total, size)
        del unique_keys, unique_values
        if transposed is None:
            return None
        return TransposedBlock(matrix=transposed, shape=(size, int(transposed.shape[0])))


def _unit_coordinates(decomposition: Any, representation: int | None):
    """``(decomposition, representation)`` of the block of a sector or unit: its own for a sector solved whole and for
    a unit of irreducible representations on the rows of its sector (whose projector the Ritz step applies), the one
    sector of its larger subgroup for a unit on partner rows (``partner_decomposition``: the rows its operator
    solves); ``None`` where neither gives them."""

    from parsec_python.Eigensolvers.atomic_start import sector_supported

    if decomposition is None:
        return None, None
    index = int(representation)
    partner = getattr(decomposition, "partner_cosets", None)
    if partner is not None and partner(index) is not None:
        unit = decomposition.partner_decomposition(index)
        return None if unit is None else (unit, 0)
    if not sector_supported(decomposition, index):
        return None
    return decomposition, index


def _block_source(source: Any, decomposition: Any, representation: int | None, wanted: int = 0):
    """The block of a first solve: on the device where :class:`DeviceOrbitalBuilder` takes the grid, else the host
    block of ``source``.  ``None`` without building anything where the functions of the atoms it takes (one per orbit)
    are fewer than ``wanted``: they cannot fill the basis of a sector."""

    if decomposition is not None:
        coordinates = _unit_coordinates(decomposition, representation)
        if coordinates is None:
            return None
        decomposition, representation = coordinates
    if source.column_bound() < int(wanted):
        return None
    if decomposition is not None:
        # the functions of a sector go about as its share of the grid: a sector that would get clearly fewer than it
        # asks for is not built
        share = float(decomposition.sector_size(int(representation))) / max(float(decomposition.full_size), 1.0)
        if source.function_count() * share < _EXPECTED_SHARE * int(wanted):
            return None
    builder = getattr(source, "device_builder", None)
    if builder is None:
        with source._lock:
            builder = getattr(source, "device_builder", None)
            if builder is None:
                builder = source.device_builder = DeviceOrbitalBuilder(source)
    if builder.available:
        source.requests += 1
        return builder.block(decomposition, representation)
    return source.block(decomposition, representation)


class _SectorBlocks:
    """The block source of the operator of one sector (or of the full grid): :func:`_block_source`, which it skips
    where a block of this sector gave fewer columns than a first solve asks for (the channels of a spin loop, a loop
    that starts again in the same sectors), and the start that :func:`gate_sector_starts` formed for it."""

    def __init__(self, source: Any, decomposition: Any, representation: int | None) -> None:
        self.source = source
        self.decomposition = decomposition
        self.representation = representation

    def _known(self) -> dict:
        with self.source._lock:
            return self.source.__dict__.setdefault("usable_columns", {})

    def _key(self):
        return (id(self.decomposition), self.representation)

    def __call__(self, wanted: int):
        known = self._known().get(self._key())
        if known is not None and known[1] < int(wanted):
            return None
        block = _block_source(self.source, self.decomposition, self.representation, wanted)
        if block is not None:
            self.note(int(block.shape[1]))
        return block

    def usable(self) -> int | None:
        """The columns that a start of this sector can fill (:meth:`note`), ``None`` before any block."""

        known = self._known().get(self._key())
        return None if known is None else int(known[1])

    def note(self, usable: int) -> None:
        """At most ``usable`` columns of a start fill a basis of this sector."""

        known = self._known()
        previous = known.get(self._key())
        if previous is None or int(usable) < previous[1]:
            # (the decomposition is held with its count, so that its id is not taken by another one meanwhile)
            known[self._key()] = (self.decomposition, int(usable))

    def gated(self):
        """``(found, start)``: whether :func:`gate_sector_starts` decided this sector, and its staged start (``None``:
        the random start).  Taken once; the staged start stays for a growth of the first solve (:meth:`regrown`)
        until :meth:`release_kept`."""

        with self.source._lock:
            gate = self.source.__dict__.get("gated_starts")
            if gate is None or self._key() not in gate:
                return False, None
            staged = gate.pop(self._key())[1]
            self._kept = staged
            return True, staged

    def regrown(self):
        """``(found, start)`` of a growth of the first solve: the staged start of the gate (all the Ritz pairs of the
        functions of this sector, on the host), ``(False, None)`` where the gate staged none."""

        staged = getattr(self, "_kept", None)
        return (False, None) if staged is None else (True, staged)

    def kept_count(self) -> int | None:
        """The Ritz pairs of the staged start a growth of the first solve can take, ``None`` without one."""

        staged = getattr(self, "_kept", None)
        return None if staged is None else int(staged.count)

    def release_kept(self) -> None:
        """Drop the staged start (after the first SCF step, when no growth of the first solve can follow)."""

        self._kept = None


def _note_usable(source: Any, usable: int) -> None:
    note = getattr(source, "note", None)
    if note is not None:
        note(int(usable))


def _large_enough(rows: int, wanted: int) -> bool:
    """Whether a basis of ``rows x wanted`` reaches ``PARSEC_ATOMIC_START_MIN_SIZE`` (the floor of ``auto``)."""

    from parsec_python.Eigensolvers.atomic_start import atomic_start_min_size

    return int(rows) * int(wanted) >= atomic_start_min_size()


def _refused(source: Any, reason: str, *records: Any) -> None:
    """Note why ``auto`` keeps the random start of an open shell (on the timing records, printed with the timings)."""

    origin = getattr(source, "source", source)
    try:
        origin.refusal = reason
    except AttributeError:
        pass
    for stats in records:
        if stats is not None and hasattr(stats, "atomic_start_seconds"):
            stats._atomic_start_refusal = reason


def _open_shell_reason(values, weights, origin: Any) -> str | None:
    """Why the levels ``values`` of a start (``weights``: of their sectors) keep the random start, or ``None``."""

    pairs = getattr(origin, "occupied_pairs", None)
    if pairs is None:
        return None
    tolerance = float(getattr(origin, "level_tolerance", 1.0e-4))
    if not open_shell(values, pairs, weights, tolerance):
        return None
    return (f"an open shell: a group of degenerate levels of the start (spacing below {tolerance:.2e} Ry) holds the "
            f"Fermi level of {pairs:g} electron pairs")


class _StagedStart:
    """A start of :func:`gate_sector_starts`, on the host until its sector asks for it."""

    def __init__(self, cp: Any, start: DeviceAtomicStart, build_seconds: float) -> None:
        rows = start.transposed
        self.values = np.asarray(start.values, dtype=np.float64)
        self.data, self.indices, self.indptr = rows.data.get(), rows.indices.get(), rows.indptr.get()
        self.shape = tuple(int(size) for size in rows.shape)
        self.coefficients = cp.asnumpy(start.coefficients)
        self.count = int(start.count)
        self.seconds = float(start.seconds)
        self.build_seconds = float(build_seconds)
        self.projection = start.projection

    def start(self, cp: Any, wanted: int) -> DeviceAtomicStart | None:
        """The start of ``wanted`` columns on the current device, ``None`` where the span holds fewer."""

        if self.count < int(wanted):
            return None
        rows = DeviceRows(cp.asarray(self.data), cp.asarray(self.indices), cp.asarray(self.indptr), self.shape)
        return DeviceAtomicStart(
            values=self.values[: int(wanted)].copy(),
            transposed=rows,
            coefficients=cp.asarray(np.asfortranarray(self.coefficients[:, : int(wanted)])),
            count=int(wanted),
            seconds=self.seconds,
            projection=self.projection,
        )


def operator_atomic_start(operator: Any, wanted: int) -> DeviceAtomicStart | None:
    """The atomic start of a first solve of ``operator``: where ``PARSEC_ATOMIC_START`` asks for one, the operator
    carries a source (``operator.atomic_start``, a callable that returns its block or ``None``) and its functions
    fill the ``wanted`` columns of the basis.  ``None`` otherwise: the first solve then starts from random vectors
    as before (a sector whose margins ask for more states than the atomic functions of its representation give, the
    sectors of a small molecule for one).

    Under ``auto`` the source of a prepared system (:func:`attach_atomic_start`) also keeps the random start of a
    basis below ``PARSEC_ATOMIC_START_MIN_SIZE`` and of an open shell (:func:`open_shell`: the levels of the start of
    the full grid here, those of all the sectors in :func:`gate_sector_starts`)."""

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    source = getattr(operator, "atomic_start", None)
    if source is None:
        return None
    # a sector that grows in the spectral bracket of its first solve, which took the start (the gate decided it):
    # the start of the larger count from the same functions (CuPyEigvalSolver.allow_atomic_regrow), the gate's
    # staged Ritz pairs where it kept them
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    cp, _ = require_cupy()
    stats = getattr(operator, "timing_stats", None)
    guarded = isinstance(source, _SectorBlocks) and atomic_start_setting() == "auto"
    started = time.perf_counter()
    start = block = None
    if isinstance(source, _SectorBlocks):
        found, staged = source.regrown() if regrow else source.gated()
    else:
        found, staged = False, None
    if guarded and not found:
        # (a sector the gate decided takes its start whatever its size: the gate runs where a sector of the run
        # reaches the floor, and the other sectors' starts are formed by then)
        if not _large_enough(int(operator.shape[0]), int(wanted)):
            return None
        if source.decomposition is not None and not regrow:
            # a sector whose levels the gate did not check with the others (a first solve that the gate does not
            # precede: the CHEBFF fallback of a CHEBDAV first solve): the random start
            return None
    if found:
        # the sectors' starts formed together and the levels of all of them checked (gate_sector_starts)
        try:
            start = None if staged is None else staged.start(cp, int(wanted))
            if start is None and staged is not None and not regrow and 0 < int(staged.count) < int(wanted):
                # fewer pairs than the basis of the first solve, the other sectors started: all of them lead its
                # random columns, so that its lowest levels are those of the start as in the other sectors
                start = staged.start(cp, int(staged.count))
                if start is not None:
                    start.partial = True
        except cp.cuda.memory.OutOfMemoryError:
            start = None
            cp.get_default_memory_pool().free_all_blocks()
        if staged is not None and (start is None or start.partial):
            _note_usable(source, staged.count)
        # (the orbitals of a growth's start were built and counted for its first solve)
        return _recorded(operator, start, 0.0 if staged is None or regrow else staged.build_seconds)
    try:
        block = source(int(wanted))
        cp.cuda.get_current_stream().synchronize()
        if block is not None and int(block.shape[1]) >= int(wanted):
            start = device_atomic_start(operator, block, wanted)
            if start is not None and start.count < int(wanted):
                _note_usable(source, start.count)
                start = None
    except cp.cuda.memory.OutOfMemoryError:
        # no room for the block beside the trial basis: the random start, as before
        block = start = None
        cp.get_default_memory_pool().free_all_blocks()
    if start is not None and guarded and source.decomposition is None:
        reason = _open_shell_reason(start.values, None, source.source)
        if reason is not None:
            _refused(source, reason, stats)
            start.seconds = 0.0
            start = None
    build_seconds = time.perf_counter() - started - (0.0 if start is None else start.seconds)
    del block
    # the temporaries of the step back to the device before the trial basis is allocated
    cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


def gate_sector_starts(solver: Any, counts) -> None:
    """Form the atomic starts of all the sectors of a first symmetry solve before any of them runs (``auto``).

    Every sector of ``solver`` (:class:`.symmetry.CuPySymmetrySCFEigensolver` on one process) takes the Ritz pairs of
    all its functions on its device: a unit of irreducible representations too (``PARSEC_ORBITAL_IRREPS``), on its
    partner rows or projected by its projector (:func:`_unit_coordinates`), so that the levels of every unit are
    known.  Their levels, each counted with the weight of its sector, are filled with the electron pairs of the run.
    Where a group of degenerate levels holds the Fermi level (:func:`open_shell`: the partners of a representation that
    the abelian sectors split, a level of a weighted sector), or where the levels of a unit are not known (the pairs
    filled into the others would end above the Fermi level: the two units of weight 3 of a Td nanodiamond hold three
    quarters of its states), every sector keeps the random start, bit for bit; else each sector takes its start
    (staged on the host meanwhile) where it fills the basis, a sector below ``PARSEC_ATOMIC_START_MIN_SIZE`` as
    well; nothing is formed where no sector reaches that floor.  The staged start of a sector stays on the host for
    a growth of its first solve (:meth:`_SectorBlocks.regrown`) until the first later pass.  Once per solver, before
    a CHEBFF first solve only
    (``symmetry.py``; :func:`operator_atomic_start` refuses a sector the gate did not decide under ``auto``).
    """

    if getattr(solver, "_atomic_start_gated", False):
        return
    solver._atomic_start_gated = True
    if not atomic_start_requested() or atomic_start_setting() != "auto":
        return
    operators = list(getattr(solver, "_operators", ()) or ())
    sources = [getattr(operator, "atomic_start", None) for operator in operators]
    if not operators or not all(isinstance(item, _SectorBlocks) for item in sources):
        return
    origin = sources[0].source
    if getattr(origin, "occupied_pairs", None) is None:
        return
    decomposition = solver.decomposition
    counts = [int(count) for count in counts]
    if len(counts) != len(operators):
        return
    # (the rows a unit solves: its partner rows, the rows of its sector for the others)
    rows_of = getattr(decomposition, "solved_size", None) or decomposition.sector_size
    if not any(_large_enough(rows_of(index), counts[index]) for index in range(len(operators))):
        return
    cp, _ = require_cupy()
    devices = list(getattr(solver, "_sector_device_ids", None) or [int(cp.cuda.Device().id)] * len(operators))
    streams = getattr(solver, "_streams", None)
    found: dict = {}

    # the units whose levels the start cannot know (no coordinates for their block, or no room for its step): the
    # electron pairs could not be placed among the levels of the others
    unknown: list = []

    def form(index: int) -> None:
        operator, source = operators[index], sources[index]
        started = time.perf_counter()
        staged = None
        if _unit_coordinates(source.decomposition, source.representation) is None:
            unknown.append(index)
            found[index] = None
            return
        with cp.cuda.Device(devices[index]):
            stream = streams[index] if streams is not None else cp.cuda.get_current_stream()
            with stream:
                try:
                    # (every function of the sector: its levels count whatever its first solve asks for)
                    block = source(0)
                    stream.synchronize()
                    build = time.perf_counter() - started
                    start = None
                    if block is not None:
                        start = device_atomic_start(operator, block, int(block.shape[1]))
                    del block
                    if start is not None:
                        # (the Ritz pairs of all the functions: what a growth of the first solve can fill)
                        source.note(int(start.count))
                        staged = _StagedStart(cp, start, build)
                    del start
                except cp.cuda.memory.OutOfMemoryError:
                    staged = None
                    unknown.append(index)
                cp.get_default_memory_pool().free_all_blocks()
        found[index] = staged

    by_device: dict = {}
    for index in range(len(operators)):
        by_device.setdefault(int(devices[index]), []).append(index)
    if len(by_device) == 1:
        for index in range(len(operators)):
            form(index)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(len(by_device)) as pool:
            list(pool.map(lambda indices: [form(index) for index in indices], by_device.values()))
    weights = getattr(solver, "_sector_weight_array", None)
    weights = np.ones(len(operators)) if weights is None else np.asarray(weights, dtype=np.float64)
    held = [index for index in range(len(operators)) if found[index] is not None]
    reason = None
    if unknown:
        reason = (f"the levels of unit {min(unknown) + 1} are not known, so that the Fermi level of the start cannot "
                  "be placed")
    elif held:
        reason = _open_shell_reason(
            np.concatenate([found[index].values for index in held]),
            np.concatenate([np.full(found[index].values.size, weights[index]) for index in held]),
            origin,
        )
    stats = getattr(operators[0], "timing_stats", None)
    if reason is not None:
        # (the record of the run beside that of the first sector: the sums of the sectors carry no text)
        _refused(sources[0], reason, stats, getattr(solver, "timing_stats", None))
        if stats is not None and hasattr(stats, "atomic_start_host_seconds"):
            stats.atomic_start_host_seconds += sum(found[index].build_seconds + found[index].seconds for index in held)
    gate = {}
    for index, source in enumerate(sources):
        # (a sector below the floor takes its start too: the starts of all the sectors are formed by now, and a run
        # that mixed random sectors with started ones grew its random ones again later, Au20 shifted off its centre)
        staged = None if reason is not None else found[index]
        # (the decomposition is held with the start, so that its id is not taken by another one meanwhile)
        gate[source._key()] = (source.decomposition, staged)
    for holder in {id(source.source): source.source for source in sources}.values():
        with holder._lock:
            holder.__dict__["gated_starts"] = gate


def atomic_start_source(reference: Any, reduction: Any = None):
    """The :class:`parsec_python.Eigensolvers.atomic_start.AtomicStart` of a prepared system (cluster or cell at the
    Gamma point), or ``None`` where ``PARSEC_ATOMIC_START`` is off or the system is not one it takes."""

    from parsec_python.Eigensolvers.atomic_start import (
        AtomicStart,
        atomic_start_cycles_setting,
        atomic_start_min_size,
        degeneracy_tolerance,
    )

    # the switches are read here, at the preparation, so that a value they do not know stops the run before the SCF
    atomic_start_cycles_setting()
    atomic_start_min_size()
    from .group_start import device_group_start_setting

    device_group_start_setting()
    if not atomic_start_requested():
        return None
    grid = getattr(reference, "grid", None)
    atoms = getattr(reference, "atoms", None)
    potentials = getattr(reference, "pseudopotentials", None)
    problem = getattr(reference, "input", None)
    if grid is None or not atoms or not potentials or problem is None:
        return None
    cell = getattr(problem, "periodic_cell", None)
    lattice_vectors = None
    builder_atoms = tuple(atoms)
    if cell is not None:
        lattice_vectors = np.asarray(cell.lattice_vectors, dtype=np.float64)
        if not getattr(grid, "is_confined_periodic", False):
            from parsec_python.SCF import pbc as periodic

            builder_atoms = tuple(periodic.atoms_for_cell_builders(lattice_vectors, atoms))
    scf = getattr(problem, "scf", None)
    spin = bool(getattr(scf, "spin_polarized", False))
    if spin and atomic_start_setting() == "auto":
        # a spin loop keeps its random start under auto: where the start fired, the spin loops took more steps (O2
        # 54 -> 58, C7N 27 -> 29, Fe13 87 -> 115) and open shells reached the symmetric state (ferromagnetic Mn2
        # 38 mRy above the random start's)
        return None
    electrons = float(getattr(reference, "electron_count", 0.0) or 0.0)
    states = getattr(scf, "number_of_states", None)
    if states is None:
        states = int(np.ceil(0.5 * electrons)) + 1
    buffer = int(getattr(getattr(problem, "eigensolver", None), "subspace_buffer", 0) or 0)
    representatives = None if reduction is None else getattr(reduction, "atom_representatives", None)
    if representatives is None and reduction is not None and cell is None:
        representatives = _loose_cluster_orbits(reduction, builder_atoms, grid)
    source = AtomicStart(
        grid,
        builder_atoms,
        potentials,
        states=int(states) + buffer,
        lattice_vectors=lattice_vectors,
        periodic_dimensions=3 if cell is None else int(getattr(cell, "dimensions", 3)),
        representatives=representatives,
    )
    if not spin and electrons > 0.0:
        # the guard of auto against an open shell (open_shell): the electron pairs and the spacing of a group of
        # levels at the electronic temperature of the run (a fixed-occupation run, Fermi_Temp < 0, has none)
        temperature = getattr(scf, "fermi_temperature_kelvin", None)
        if temperature is not None and float(temperature) < 0.0:
            temperature = None
        source.occupied_pairs = 0.5 * electrons
        source.level_tolerance = degeneracy_tolerance(temperature)
    return source


#: The distance (bohr) within which an image of an atom counts as its partner for the orbits of the start.
_LOOSE_ORBIT_TOLERANCE = 1.0e-3


def _loose_cluster_orbits(reduction: Any, atoms, grid) -> np.ndarray | None:
    """One atom per orbit of a cluster under the Abelian group of its sectors, within a loose tolerance.

    The sectors keep the projectors of every atom where the atoms keep their group only to more than 1e-6 bohr
    (``driver._sectors_keep_orbits``); for a start vector the orbits within :data:`_LOOSE_ORBIT_TOLERANCE` serve:
    the functions of the other atoms of an orbit add nothing in a sector of a one-dimensional character.
    """

    from ..Symmetry.axis_reflection import PointGroupReduction, _atom_orbits, abelian_sector_operations

    if isinstance(reduction, PointGroupReduction) or int(getattr(reduction, "group_order", 1)) <= 1:
        return None
    if getattr(reduction, "translations", None) is not None:
        return None
    try:
        orbits = _atom_orbits(tuple(atoms), abelian_sector_operations(reduction), None, grid, _LOOSE_ORBIT_TOLERANCE)
    except Exception:  # noqa: BLE001 - every atom then
        return None
    return None if orbits is None else np.asarray(orbits[0], dtype=np.int64)


def attach_atomic_start(
    implementation: Any, reference: Any, decomposition: Any = None, *, mpi_context: Any = None
) -> int:
    """Give the eigensolver operators of an accelerated system the source of their pseudo-atomic start.

    The sector operators of a symmetry eigensolver take the block of their sector, the operator of the full grid
    the block of the full grid.  Returns the operators that got one (none where the switch is off, and none under
    ``auto`` in the MPI runner, ``mpi_context``: its ranks solve their sectors apart, so that the levels of all the
    sectors are not checked together for an open shell, :func:`gate_sector_starts`).
    """

    if mpi_context is not None and atomic_start_setting() == "auto":
        from parsec_python.Eigensolvers.atomic_start import atomic_start_cycles_setting, atomic_start_min_size

        # (the switches read at the preparation all the same, so that a value they do not know stops the run)
        atomic_start_cycles_setting()
        atomic_start_min_size()
        from .group_start import device_group_start_setting

        device_group_start_setting()
        return 0
    symmetry = getattr(implementation, "symmetry_eigensolver", None)
    reduction = None if decomposition is None else getattr(decomposition, "reduction", None)
    source = atomic_start_source(reference, reduction if symmetry is not None else None)
    if source is None:
        return 0
    # PARSEC_DEFAULT_FIRST_SOLVE=auto (Input/first_solve_default.py): a CHEBDAV first solve that this start fills runs
    # CHEBFF from it in its place (CuPyEigvalSolver.solve)
    atomic_chebff = bool(
        getattr(getattr(getattr(reference, "input", None), "eigensolver", None), "atomic_first_solve", False)
    )
    attached = 0
    if symmetry is not None:
        for representation, operator in enumerate(getattr(symmetry, "_operators", ()) or ()):
            if operator is None:
                continue
            operator.atomic_start = _SectorBlocks(source, symmetry.decomposition, representation)
            operator.atomic_chebff = atomic_chebff
            attached += 1
        symmetry.atomic_start_source = source
        symmetry.atomic_chebff = atomic_chebff
        return attached
    solver = getattr(implementation, "eigenproblem_solver", None)
    operator = getattr(solver, "operator", None)
    if operator is not None and hasattr(operator, "timing_stats"):
        operator.atomic_start = _SectorBlocks(source, None, None)
        operator.atomic_chebff = atomic_chebff
        attached += 1
    return attached


__all__ = [
    "DeviceAtomicStart",
    "DeviceOrbitalBuilder",
    "DeviceRows",
    "atomic_basis",
    "group_atomic_start",
    "atomic_start_source",
    "attach_atomic_start",
    "device_atomic_start",
    "gate_sector_starts",
    "operator_atomic_start",
    "shared_atomic_start",
]
