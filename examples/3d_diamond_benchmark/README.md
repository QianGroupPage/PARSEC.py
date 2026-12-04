# Bulk diamond on many GPUs

Supercells of bulk diamond from 8 to 64,000 atoms, at the Gamma point and with Gamma-centred Monkhorst-Pack meshes,
computed on 16 NVIDIA A100 80 GB GPUs (four Perlmutter nodes). The series measures how large a periodic cell this
code can treat: the orbitals of one cell are shared by all ranks (one rank per GPU, any number of nodes), or, where
the cell has a point group (about its origin or, since 2026-11-18, a symmetric site off it, with the translations by
half the cell), divided into its symmetry sectors; with k-points the ranks form pools of k-points.

## Settings

`make_diamond.py n1 n2 n3 out/parsec.in [--kmesh K1 K2 K3] [--set "Keyword: value"]` writes one input:

- **Cell:** n1 x n2 x n3 conventional cubic cells of diamond (a = 3.567 Angstrom, 8 atoms each).
- **Functional and potential:** PBE with the PBE carbon pseudopotential of the library
  (`src/pp_generation/NCPPs/PBE/C/PARSEC`, copied here as `C_POTRE.DAT`; Troullier-Martins, local d, cubic
  spline).
- **Grid:** 18 points per cubic edge (0.198 Angstrom), finite differences of order 8; the grid of a supercell
  has 18 n points per edge.
- **Solver and mixing:** the blocks of the nanodiamond series (`examples/0d_nanodiamonds/gpu_benchmark`): CHEBFF,
  first solve 3 x degree 30, then degree 15 (+3), buffer 6, Anderson mixing 0.3 with memory 4 and the safeguard;
  occupied + 6 states; Fermi-Dirac at 500 K; SCF converged to 2e-4 Ry.
- **k-points (`--kmesh`):** a Gamma-centred mesh reduced to its irreducible wedge on the default routines
  (`Use_Fortran_Routines: .false.` with a zero `Monkhorst_Pack_Shift`). At 18 points per edge the 24 symmorphic
  operations (Td about an atom) map the grid onto itself; with time reversal they give the same wedge as the full
  group: 4, 4 and 10 points for 2x2x2, 3x3x3 and 4x4x4 on a cubic supercell. The density is symmetrized with them.
  Since 2026-11-19 a single point with a 2x2x2 mesh in a process of one GPU (`run_case.py`, whose default is
  `--gpus 1`) runs instead as the Gamma point of the cell doubled along each axis where the size floor and the
  estimated difference of the two kinetic forms allow it (`PARSEC_KPOINT_SUPERCELL=auto`, with a NOTE; n = 2: an
  estimated 2.2e-3 eV per atom from the k-points); `--mpi` (`run_mpi_kpoints.py`, the tables below) and several GPUs
  in one process keep the k-points.

The defaults that matter for bulk cells (since November 2026): the later-SCF filter takes PARSEC 1.5's smart lower
bound, and the local potential has PARSEC 1.5's zero average (with the energy's `E_alpha`) and the
exchange-correlation potential its zero average (`Zero_Average_Vxc`). Total energies are those of the earlier
convention; eigenvalues are now those of Fortran PARSEC 1.5. So is the Fermi level wherever the count of electrons
fixes it; in a gap Fortran prints the level where its bisection stops, anywhere the thermal tails are below its
tolerance of 1e-10, and this code the root of the count (`PARSEC_FERMI_GAP_ROOT`, default `on`; `off` keeps the level
of the bisection). Since 30 November 2026 a bulk cell of the command line or of the k-point pools decides its mixing
by its class (`PARSEC_BULK_METAL_PRECONDITIONER=auto`, `src/parsec_python/Mixer/metal_class.py`): the header and a
NOTE of the first iteration report the check, which for diamond finds no state that screens as a metal and keeps the
plain Anderson mixer of these inputs (a 64-atom cell: 8 SCF steps at -729.40540283 Ry, the same as with the rule
switched off). The MPI full-SCF runner of the Gamma cells takes the plain mixer with no line of the rule: the density
command of that runner gives no local density of states for its checks.

## Running

```bash
# one GPU, the accelerated CLI
python examples/3d_diamond_benchmark/run_case.py 4 4 4 out/d4 --gpus 1
# Gamma on four nodes of four GPUs, one rank per GPU (inside a Slurm allocation)
python examples/3d_diamond_benchmark/make_diamond.py 8 8 8 d8/parsec.in && cp examples/3d_diamond_benchmark/C_POTRE.DAT d8/
scripts/run_multi_gpu_scf.sh --nodes 4 --rank-per-gpu d8/parsec.in d8_out
# k-points on 16 ranks (k-point pools; --kpoint-pools P sets their number)
srun -N 4 -n 16 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none bash -c \
  'CUDA_VISIBLE_DEVICES=$SLURM_LOCALID exec python examples/3d_diamond_benchmark/run_mpi_kpoints.py 6 6 6 k6 --kmesh 2 2 2'
```

`run_mpi_case.py` runs the Gamma case on every rank of an `srun` launch with the settings of
`scripts/run_multi_gpu_scf.sh` and writes `summary.json` (`summarize_timing.py`); `run_mpi_kpoints.py` does the same
for `parsec_python.main --mpi` and samples the GPU and host memory of every rank. `compare_fortran.py` compares
eigenvalues, Fermi level and energy with the Fortran PARSEC 1.5 binary on small cells; `profile_setup.py` times the
stages of the periodic preparation.

## Results on 16 A100 (4 nodes), November 2026

Every run is a first calculation in a new process (no SCF or symmetry cache), with the software on node-local
storage and one warm-up run per allocation; program time is the code's own wall time from start to the end of the
SCF. GPU memory is the largest nvidia-smi reading of any GPU (it includes CuPy's pool cache), host memory the largest
resident memory of any rank.

The times, the memory and the SCF counts of the tables of this section are those of November 2026 and keep the code
they name: the round's integration head (244c4ccd for most rows, d1391c63 for n = 9 and k3 n = 7; the two differ in
no code path these runs take). They predate the numerics of the code since 22 November 2026: a `martins_new`
projector that is zero beyond the largest cutoff radius of its channels (`PARSEC_PROJECTOR_TAIL=auto`; `off`
restores the former projector; the carbon projector of these inputs changes by 2.1e-5 of its size), the exact
Kleinman-Bylander quadrature on the logarithmic mesh (23 November 2026) and the local potential and projectors
Fourier-filtered to the grid (24 November 2026), and the report lines of 29 and 30 November 2026; the cubic-spline
default of 22 November does not reach these inputs, which name `Cubic_Spline`. Together these raise the energy per
atom of every cell of this page by 4.27e-4 Ry (0.006 eV), 4.22e-4 Ry of it the filter: carbon on this grid of
0.198 Angstrom per point carries a large egg-box term of the placement of its atoms, which the filter removes
("Energy per atom" below). The energies of this page - the agreements of the symmetry routes of each section and the
"Energy per atom" table at the end - are of the code of 4 December 2026, which has all of these; where a number of
this page comes from the runs of November, the text says so.

### Gamma point

| n | atoms | electrons | grid points | states | SCF iterations | program (s) | SCF (s) | setup (s) | later step (s) | GPU (GB) | host (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 256 | 46,656 | 134 | 8 | 1.7 | 0.9 | 0.6 | 0.02 | 0.6 | 1.0 |
| 3 | 216 | 864 | 157,464 | 438 | 10 | 4.3 | 1.6 | 2.6 | 0.06 | 0.9 | 1.2 |
| 4 | 512 | 2,048 | 373,248 | 1,030 | 10 | 6.0 | 3.0 | 3.0 | 0.18 | 1.9 | 1.5 |
| 5 | 1,000 | 4,000 | 729,000 | 2,006 | 10 | 12.3 | 7.0 | 5.1 | 0.52 | 5.2 | 2.0 |
| 6 | 1,728 | 6,912 | 1,259,712 | 3,462 | 11 | 29.3 | 20.8 | 8.5 | 1.44 | 9.7 | 2.6 |
| 7 | 2,744 | 10,976 | 2,000,376 | 5,494 | 11 | 63.6 | 49.8 | 13.6 | 3.68 | 16.6 | 3.7 |
| 8 | 4,096 | 16,384 | 2,985,984 | 8,198 | 11 | 140.4 | 118.9 | 21.3 | 8.89 | 35.3 | 5.4 |
| 8x8x9 | 4,608 | 18,432 | 3,359,232 | 9,222 | 11 | 181.7 | 158.0 | 23.5 | 11.82 | 43.7 | 5.7 |
| 9 | 5,832 | 23,328 | 4,251,528 | 11,670 | 11 | 308.0 | 273.6 | 34.4 | 20.44 | 69.8 | 6.5 |

9 x 9 x 10 (6,480 atoms, 12,966 states) does not fit: the root GPU, which also holds the m x m matrices of the
Rayleigh-Ritz step, runs out at 75.6 GB plus a 5.4 GB request; the run stops with `FULL_SCF_FAILED` after 69 s.
The other GPUs of n = 9 held 51-52 GiB of arrays (the root 61 GiB).
(These rows are the one sector of the identity; the memory round of 2026-11-15 brought n = 10, 8,000 atoms, to
651.5 s and 68.1 GB.)

### Gamma point in the sectors of the point group (2026-11-16)

With an atom at the origin and 18 points per cubic edge, the cell keeps Td about that atom, and the orbitals take
the weighted sectors of D2d (`PARSEC_PERIODIC_SYMMETRY=auto`, the default; `src/parsec_python/acceleration/README.md`,
"Point groups of periodic cells"): 1/16 of the grid times the states of the one sector of the identity. Four nodes,
one process per node on its four GPUs (`scripts/run_multi_gpu_scf.sh --nodes 4 parsec.in out`, the launch of the
nanodiamond series), first runs; GPU memory as reported by the runner for the fullest GPU. The times are those of
the code with the periodic Hartree solve by the FFT of the stencil symbol and the local ionic potential on the GPU
(below); "before" is the program time of the same runs on code 51b2e6b0, which had neither:

| n | atoms | electrons | grid points | states | SCF iterations | program (s) | SCF (s) | setup (s) | later step (s) | GPU (GiB) | before (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1,728 | 6,912 | 1,259,712 | 3,462 | 9 | 5.7 | 1.9 | 3.7 | 0.12 | 1.0 | 18.4 |
| 8 | 4,096 | 16,384 | 2,985,984 | 8,198 | 9 | 12.4 | 5.4 | 6.8 | 0.37 | 2.5 | 29.7 |
| 10 | 8,000 | 32,000 | 5,832,000 | 16,006 | 9 | 36.2 | 19.5 | 16.6 | 1.25 | 6.5 | 71.2 |
| 12 | 13,824 | 55,296 | 10,077,696 | 27,654 | 10 | 106.8 | 78.1 | 28.5 | 5.40 | 14.8 | 173.8 |
| 14 | 21,952 | 87,808 | 16,003,008 | 43,910 | 10 | 193.0 | 152.9 | 39.9 | 10.85 | 32.1 | 347.8 |
| 15 | 27,000 | 108,000 | 19,683,000 | 54,006 | 9 | 280.5 | 229.9 | 50.5 | 17.87 | 46.4 | 479.4 |
| 16 | 32,768 | 131,072 | 23,887,872 | 65,542 | 9 | 424.8 | 361.7 | 62.9 | 28.35 | 66.3 | 690.7 |

n = 16 was the largest cube that fits with the point group alone (n = 17 would need about 1.4 times the memory;
with the translations below n = 20 fits). The energy per atom is
-11.4039349 Ry from n = 10 on in those runs (-11.4035082 Ry with the code of 4 December 2026, below); the energies of
the two codes agree within 3e-10 Ry. SCF to 1e-7 Ry,
the sectors give the energy of the one sector of the identity to the last digit printed, 1e-8 Ry: -90.09436024
(n = 1), -729.40540343 (n = 2) and -2463.03236535 Ry (n = 3), each in the same number of SCF steps on both routes
(A100, 4 December 2026; in the runs of November 2026, which compared them in full precision, they agreed within
4e-14, 5e-13 and 9e-13 Ry).

Of the 690.7 s of n = 16 on code 51b2e6b0, the setup took 239.6 s (153 s the local ionic potential of the root,
on the host; 30 s the finite differences) and the periodic Hartree solves 84 s (CG on the GPU, about 9 s a step).
Three changes, each exact or with a switch that restores the former bits (`src/parsec_python/acceleration/README.md`):

- The Hartree solve divides by the eigenvalues of the wrapped finite-difference Laplacian, the FFT of its stencil
  (`PARSEC_PERIODIC_HARTREE_METHOD=fft`, the default; `cg` the former solve): 0.26 s a step at n = 16, 2.5 s for
  the whole SCF, and the GPU of the solve no longer holds the matrix.
- The local ionic potential (the structure-factor series and the short-ranged terms of every image) is summed on
  the GPU (`PARSEC_PERIODIC_SETUP_DEVICE=auto`, the default; `off` the host): 1.0 s at n = 16.
- The finite-difference matrix of the wrapped box is written directly in its final order (the same arrays): 5.3 s.

The setup of n = 16 is now 62.9 s, of which 23 s are the projectors and 11 s the initial density; of its SCF,
355 s are eigensolves (133 s the first). The host memory of the root fell from 34.1 to 14.6 GiB. With one rank
per GPU (`--rank-per-gpu`, sector groups of four ranks) n = 10 took 33.8 s and 10.2 GiB.

### Gamma point with the translations by half the cell (2026-11-16)

A supercell of n cubes repeats a smaller cell, and its grid of 18 n points per edge maps onto itself under the
translations by half the cell: for an even n all seven (the cell is 2 x 2 x 2 cells of n/2 cubes), for an odd n the
three face-centring ones `(0, a/2, a/2) n` of the fcc lattice. With Td about the origin they give a group of 192 or 96
operations, whose real characters are the time-reversal invariant k-points of the smaller cell, and the orbitals take
10 or 5 weighted sectors of a subgroup of 32 or 16 (`PARSEC_PERIODIC_TRANSLATIONS=auto`, the default;
`src/parsec_python/acceleration/README.md`, "Translations by half the cell"): about 1/102 of the rows times states
of the one sector of the identity, against 1/16 with Td alone. The projectors of a cell are also built for all atoms
at once (`acceleration/V_ion/periodic_projectors.py`; the same arrays, 23.0 s -> 1.5 s at n = 16). The same launch
and settings as above, first runs; "before" is the program time of the table above (code d50bf3d0):

| n | atoms | electrons | grid points | states | SCF iterations | program (s) | SCF (s) | setup (s) | later step (s) | GPU (GiB) | before (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1,728 | 6,912 | 1,259,712 | 3,462 | 7 | 4.4 | 1.3 | 3.0 | 0.08 | 0.7 | 5.7 |
| 8 | 4,096 | 16,384 | 2,985,984 | 8,198 | 8 | 9.2 | 4.0 | 5.0 | 0.30 | 1.2 | 12.4 |
| 10 | 8,000 | 32,000 | 5,832,000 | 16,006 | 7 | 19.8 | 10.6 | 9.2 | 0.90 | 2.4 | 36.2 |
| 12 | 13,824 | 55,296 | 10,077,696 | 27,654 | 7 | 43.7 | 27.2 | 16.4 | 2.29 | 4.4 | 106.8 |
| 14 | 21,952 | 87,808 | 16,003,008 | 43,910 | 7 | 92.5 | 64.6 | 27.7 | 5.33 | 8.0 | 193.0 |
| 15 | 27,000 | 108,000 | 19,683,000 | 54,006 | 8 | 170.7 | 135.6 | 35.0 | 10.73 | 23.9 | 280.5 |
| 16 | 32,768 | 131,072 | 23,887,872 | 65,542 | 7 | 187.8 | 142.9 | 44.7 | 11.81 | 16.1 | 424.8 |
| 18 | 46,656 | 186,624 | 34,012,224 | 93,318 | 7 | 362.1 | 292.3 | 69.7 | 24.25 | 30.1 | - |
| 20 | 64,000 | 256,000 | 46,656,000 | 128,006 | 7 | 668.1 | 561.7 | 106.3 | 46.66 | 53.8 | - |

n = 20 is the largest cube that fits (n = 22 would need about 1.8 times the memory; an odd n has the three
translations only, so n = 15 takes more time and memory than n = 16). The energy per atom is -11.4039349 Ry from
n = 10 on in these runs, as above (-11.4035082 Ry with the code of 4 December 2026). SCF to 1e-7 Ry, the
translations give the energy of the point group alone to the last digit printed, 1e-8 Ry, for n = 1 (96 operations),
2, 3 and 4, the energies of the section above (A100, 4 December 2026; n = 4 in 16 SCF steps against 17 with the
point group alone; in the runs of November 2026, in full precision, within 1e-14, 2e-13, 2e-12 and 2e-12 Ry); at
the 2e-4 Ry of the
series the two SCFs take different paths (7 to 8 steps instead of 9 to 10) and their energies differed by up to
5e-4 Ry for 32,768 atoms (1.5e-8 Ry per atom) in those runs. The ten sectors of n = 16 hold 2,054 states each, on
16 GPUs six of them on two
GPUs and four on one (the placement by count of these runs, `PARSEC_SECTOR_PLACEMENT=cyclic` since 2026-11-18; the
default placement by the cost of the sectors groups them otherwise, `src/parsec_python/acceleration/MULTI_GPU.md`);
its first eigensolve takes 71 s and a later SCF step 12 s.

### Gamma point: projectors of one atom per orbit, binned densities (2026-11-16)

The sectors of a group take the projectors of one atom per orbit of the group, scaled by the square root of the
orbit size (`PARSEC_SECTOR_PROJECTOR_ORBITS=auto`: the same sector operators to round-off, a 32nd of the columns
for the subgroup of 32 of these cells), and the superposed atomic density of the first SCF step is summed on the GPU
from bins of the atom images (`PARSEC_PERIODIC_DENSITY_BINS=auto`: the same terms in another order). The same launch
and settings as above, first runs on one allocation from small to large; "before" is the program time of the table
above (code 6275754b):

| n | atoms | SCF iterations | program (s) | SCF (s) | setup (s) | later step (s) | GPU (GiB) | before (s) |
|---|---|---|---|---|---|---|---|---|
| 6 | 1,728 | 7 | 22.6 (*) | 14.8 | 7.8 | 0.06 | 0.8 | 4.4 |
| 8 | 4,096 | 8 | 7.0 | 2.1 | 4.8 | 0.16 | 1.1 | 9.2 |
| 10 | 8,000 | 7 | 12.2 | 3.7 | 8.4 | 0.34 | 2.1 | 19.8 |
| 12 | 13,824 | 7 | 22.5 | 7.5 | 14.8 | 0.69 | 3.9 | 43.7 |
| 14 | 21,952 | 7 | 37.0 | 14.5 | 22.4 | 1.32 | 7.5 | 92.5 |
| 15 | 27,000 | 8 | 77.8 | 50.2 | 27.4 | 4.22 | 23.2 | 170.7 |
| 16 | 32,768 | 7 | 64.3 | 30.2 | 33.9 | 2.84 | 15.2 | 187.8 |
| 18 | 46,656 | 7 | 112.9 | 63.4 | 49.3 | 6.03 | 29.0 | 362.1 |
| 20 | 64,000 | 7 | 195.5 | 125.2 | 70.2 | 11.90 | 52.2 | 668.1 |

(*) the first item of the allocation: its first eigensolve (13.4 s) compiles the GPU kernels of the code; the same
cell took 4.1 s after another one. The energies are those of the table above within 2e-9 Ry; SCF to 1e-7 Ry the
projectors of one atom per orbit and the binned density give the energy of every atom and of the readable sum
(`PARSEC_SECTOR_PROJECTOR_ORBITS=off`, `PARSEC_PERIODIC_DENSITY_BINS=off`) to the last digit printed, 1e-8 Ry, for
8, 64, 216 and 512 atoms, in the same number of SCF steps (A100, 4 December 2026; in the runs of November 2026, in
full precision, the projectors of one atom per orbit agreed within 1e-14 (8 and 64 atoms), 5e-11 (216) and
1.2e-10 Ry (512)). At n = 16 the SCF is 30.2 s instead of 142.9 s (the first eigensolve 11.7 s instead of 70.7, a
later step
2.8 s instead of 11.8): the projectors of every atom in each of the ten sectors had cost more than the stencil. The
setup is now the larger part (n = 20: 70.2 s of 195.5, of it 8.2 s the density instead of 36.4).
With the defaults of 2026-11-21, among them the runner's 24 MiB floor for sharing a sector among the GPUs of a rank
(`PARSEC_CUPY_SECTOR_POOL_MIN_BYTES`), n = 6 takes 2.7 s (SCF 0.85 s, 0.7 GiB, the same 7 steps and energy).

### k-points (irreducible wedge of a Gamma-centred mesh)

Program time in seconds, SCF iterations in brackets; P is the number of k-point pools the code chose.

| n | atoms | 2x2x2 (4 k) | 3x3x3 (4 k) | 4x4x4 (10 k) |
|---|---|---|---|---|
| 2 | 64 | 2.3 (8), P 4 | 2.7 (8), P 4 | 4.4 (8), P 2 |
| 3 | 216 | 8.3 (7), P 4 | 4.5 (7), P 4 | 8.6 (7), P 2 |
| 4 | 512 | 15.7 (8), P 4 | 15.8 (8), P 4 | 38.4 (8), P 2 |
| 5 | 1,000 | 59.4 (8), P 4 | 52.5 (7), P 4 | 136.4 (7), P 2 |
| 6 | 1,728 | 199.0 (8), P 4 | 199.1 (8), P 4 | 617.9 (8), P 1 |
| 7 | 2,744 | 856.9 (8), P 1 | 889.7 (8), P 1 | not run |

At n = 7 the four bases do not fit the GPUs together: every rank keeps two of its four subspaces on its GPU and the
others in host memory (51 GB per rank at the peak), and all 16 ranks share every k-point (P = 1). GPU memory at
n = 6 (P = 4): 74.6 GB by nvidia-smi, the estimate of the code 69 GB per GPU. The first k-point run of an allocation
compiles the device kernels of the Bloch operator (2x2x2 n = 2: 38 s the first time, 2.3 s warm).

### k-points in the sectors of their little groups (2026-11-17)

Each k-point of the wedge is split into the sectors of the commuting involutions of its little group: the
translations by half the cell (all seven for an even n, the three face-centring ones for an odd n), the twofold
axes and mirrors of Td that fix k (`PARSEC_KPOINT_SECTORS=auto`, the default; `src/parsec_python/acceleration/README.md`,
"The sectors of a k-point"). The sectors of all k-points are the tasks of the k-point pools, which are planned by
the size of each task (`PARSEC_KPOINT_POOL_ASSIGN=auto`); their complex matrices ran in a CSR kernel of their own on
the device in these runs (since 2026-11-19 the kinetic term of a sector is a stencil gathered from the grid, with the
step of the Chebyshev recurrence in its kernel, `PARSEC_KPOINT_SECTOR_STENCIL=auto`; `off` keeps the CSR: n = 6 with
the 3x3x3 mesh on 4 ranks 50.3 -> 38.7 s, the same energies). The same inputs and launch as the table above (the
default routines, 18 points per cubic edge, the mesh reduced by Td and time reversal, the density symmetrized),
first runs; "before" is the code before the sectors (the
path of `PARSEC_KPOINT_SECTORS=off`):

| n | atoms | mesh (k) | sectors | pools | SCF iterations | program (s) | first step (s) | later step (s) | GPU (GiB) | before (s) | before, GPU (GiB) | E/atom (Ry) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1,728 | 3x3x3 (4) | 64 | 16 x 1 | 8 | 18.3 | 7.9 | 1.1 | 6.0 | 195.7 | 26.5 | -11.4039207 |
| 7 | 2,744 | 2x2x2 (4) | 32 | 8 x 2 | 8 | 87.7 | 37.1 | 6.8 | 33.6 | 586.1 | 54.1 | -11.4039172 |
| 8 | 4,096 | 2x2x2 (4) | 64 | 16 x 1 | 8 | 85.9 | 37.6 | 6.2 | 25.9 | - | - | -11.4039214 |
| 9 | 5,832 | 2x2x2 (4) | 32 | 8 x 2 | 8 | 477.1 | 172.8 | 42.8 | 58.1 | - | - | -11.4039242 |
| 10 | 8,000 | 2x2x2 (4) | 64 | 16 x 1 | 8 | 374.1 | 143.3 | 31.0 | 49.5 | - | - | -11.4039262 |

"pools" is the number of k-point pools times their ranks; "later step" the median of the steps after the first.
The energies of the first two rows are those without sectors within 8e-6 Ry in total (the convergence criterion of
these inputs is 2e-4 Ry). An even n is faster than the odd n below it: its seven translations give each k-point twice
the sectors. An odd n has the three face-centring translations only, so two of the four k-points of n = 9 have four
sectors each, of 1.06 million rows and 3,805 states (65 GB a basis), besides 8 of half and 16 of a quarter of that
size. Planned by their sizes, each of the eight largest sectors gets a pool of two ranks with one medium and two small
ones (every subspace on the GPUs, about 60 GB of estimate per GPU). Planned as before (`PARSEC_KPOINT_POOL_ASSIGN=cyclic`:
every task as large as the largest, dealt round-robin), n = 9 did not run: with one rank per pool the large bases went to
host memory beside small tasks, four of them on one node, more than its 256 GB; with four ranks per pool
(`--kpoint-pools 4`) a pool stopped after five to seven steps. The plan by sizes changed n = 7 from 119.6 s
(20.3 GiB) to 87.7 s, n = 8 from 105.6 s (14.8 GiB) to 85.9 s and n = 10 from 404.7 s (51.0 GiB, two subspaces of each
rank in host memory, 37 GiB per rank) to 374.1 s with every subspace on the GPU; it keeps the same total energies to
the last digit. n = 6 has the same plan either way.

These are the runs of 2026-11-17. Since 2026-11-18 each sector keeps after the first solve only the levels it holds
among those of its k-point plus a buffer (`PARSEC_KPOINT_SECTOR_REFIT=auto`), which cuts the later steps by 15 to
21 % (n = 7: 86.6 -> 81.8 s on one allocation) and moves the energies within the SCF criterion (about 1e-6 Ry);
times also vary between allocations by about as much (n = 6 took about 21 s with the code of 2026-11-18 on another
allocation). Since 2026-11-21 the k = 0 point of these meshes is solved on real orbitals (`PARSEC_KPOINT_REAL_GAMMA=auto`,
warm runs 1.5-11 % faster, first runs unchanged); these rows were not measured again.

The other drivers of k-points take the sectors too (2026-11-17; the same inputs with one keyword changed, first runs):

| run | GPUs | with sectors | without | GPU, with/without (GiB) | total energy apart (Ry) |
|---|---|---|---|---|---|
| n = 6, 3x3x3, `Spin_Polarization: true` | 16 (MPI pools) | 50.9 s (89.4 s with the spin PBE on the host) | 392.2 s | 8.9 / 41.8 | 2.9e-6 |
| n = 3, 2x2x2, one relaxation step (`Minimization: bfgs`, `Movement_Num: 1`) | 4 (one process) | 83.1 s | 97.9 s | 1.7 / 6.2 | 2.3e-7 |
| n = 3, 1x1x2, `Correlation_Type: pbe0` | 4 (one process) | 53.5 s | 69.4 s | 14.6 / 15.7 | 1.3e-6 |

The two channels of a spin-polarized k-point share its sectors; the forces of a relaxation come from the orbitals of
the sectors expanded to the whole grid (in one process, or on the ranks of the MPI pools, each over its columns, since
the evening of the same day); the exchange of PBE0 is
reduced to the sectors, which keep their plans and Ritz states from one loop of the Fock loop to the next (the inner
SCF steps 0.7 instead of 2.1 s). The spin-polarized PBE of these drivers ran on the host of every rank, 37 of the 81 s
of SCF; on the GPU (the formula of the host with forward derivatives, `src/parsec_python/acceleration/V_xc/dual.py`)
it takes 0.5 s and the run 50.9 s (later steps 2.1 instead of 6.8 s), the same total energy to the digits printed.

Relaxations with k-points on the MPI pools (`--mpi`, 16 A100, `Minimization: bfgs`, `Movement_Num: 1`; no space
group: the mesh of a relaxation is reduced by time reversal alone, `PARSEC_KPOINT_TIME_REVERSAL`, since 2026-11-18):
n = 3 with the 2x2x2 mesh (8 points, each its own partner) 15.9 s, against 83.1 s in one process on four GPUs, the same
total energy (-2463.22850177 Ry) and forces to the digits printed; n = 6 with the 3x3x3 mesh (14 of its 27 points)
135.6 s, of which 118.2 s SCF, within 9e-8 Ry and 6e-6 Ry/bohr of the whole mesh (largest force 4.4e-5 Ry/bohr).
Before the same day these took 31.1 s and 381.0 s: the whole mesh (205.4 s of SCF at n = 6) and a starting density
from the readable sum (20.9 s and 159.3 s: the scope of the forces on the GPU had replaced the builder of the bulk
grid, which the single points kept, 0.24 s at n = 6).

Since the night after, forces and relaxations take the irreducible wedge of the mesh as a single point does
(`PARSEC_KPOINT_FORCE_WEDGE`, as Fortran's routines with `symm_forces.f90`: the forces completed and averaged over the
operations that map the grid onto itself, so the structure keeps them): n = 6 with the 3x3x3 mesh runs 4 of the 27
points, 54.6 s instead of 135.6 s (SCF 39.3 s), 5.8 GiB on the fullest GPU instead of 12.7, the total energy within
2.4e-6 Ry (the SCF criterion is 2e-4 Ry). The structures with an atom moved (`make_diamond.py --displace 0.05 0.05
0.05`, the six operations about it left): n = 3 with the 2x2x2 mesh, SCF to 1e-6 Ry, 4 of 8 points, the same total
energy to the digits printed and forces within 1e-6 Ry/bohr of the whole mesh; two BFGS moves with the 3x3x3 mesh 6
of 27 points, SCF 33.4 instead of 52.0 s, the last energy within 2.4e-6 Ry. Such a structure leaves the k-points little
groups of order 2 at most: n = 6 then takes 265 s per SCF loop with the wedge (6 points, 11 tasks), and the 14 pairs
(25 tasks) ran out of GPU memory in the second structure.

Since 2026-11-19 the local forces of such runs take one atom per orbit of the wedge's group
(`PARSEC_PERIODIC_LOCAL_ORBITS`) and the ball sums of many atoms per call on the GPU (`PARSEC_PERIODIC_LOCAL_BALLS`).
n = 6 with the 3x3x3 mesh, one relaxation step on 16 A100: 42.3 s, forces 0.49 s (both switches off in the same
allocation: 49.9 s, forces 13.6 s), the same total energy, forces within 1e-10 Ry/bohr. The local terms of 8,000
atoms (n = 10) on one A100 take 0.49 s instead of 60.6 s for the force call of a k-point wedge, and those of 64,000
atoms (n = 20) without symmetry 5.1 s instead of about 380 s (3.9 s of it the reciprocal series). A molecular-dynamics
step of n = 6 at Gamma (one sector of the identity, 16 ranks one per GPU) takes 9.8 s instead of 22.9 s, the forces
within 1.3e-14 Ry/bohr. The forces of these k-point runs predate `PARSEC_PROJECTOR_CENTER=auto` (2026-11-21, the atoms
on grid points, [below](#gamma-point-forces-and-relaxations-in-the-sectors-2026-11-21)) and were not measured again.

The setup of large Gamma cells (2026-11-17): the Ewald ion-ion sums on the GPU (`acceleration/V_ion/ewald_device.py`:
the images of the host in cells of the cutoff for the real-space pairs, CuPy for the structure factors;
`PARSEC_DEVICE_EWALD=off` keeps the host sums bit for bit), the finite-difference matrix filled by slabs on threads
and the image centres of the atomic density for all atoms of a species at once (both the same bits). n = 20 on 16
A100, each run second in its allocation: 151.2 s instead of 176.2 s, the setup before the SCF 44.9 s instead of 70.0
(ion-ion 0.7 instead of 16.8 s, finite differences 5.8 instead of 10.1, atomic density 3.5 instead of 8.1), the SCF
106.3 s either way, the same total and ion-ion energies to the digits printed. With the sector stencils of the cell
built from its grid (2026-11-18: the reduction of its full matrix checked every row and column once per sector) and the
atom-matching trees of the symmetry detection kept: 141.9 s, the setup 35.4 s, the same energies. With the
finite-difference matrix of the cell never built (`PARSEC_PERIODIC_DEFER_LAPLACIAN`: the sector stencils and the FFT
Hartree symbol come from the grid), the row maps of the point group filled on threads and the orbits of its 32
operations taken map by map: 132.7 s, the setup 26.9 s, the same energies (the matrix built at once: 139.6 s); the
host memory of a rank peaks at 8.1-10.7 GiB instead of 30.6-31.4 (21.2-24.0 with the matrix).

n = 22 (85,184 atoms, 340,736 electrons, 62.1 M grid points) converges in 8 SCF steps on 16 A100 in 261.7 s
(-11.40393 Ry/atom, as from n = 8 on) with `PARSEC_CUPY_SECTOR_MARGIN=fixed` (the full margin of states of the weighted
sectors from the start), 78.8 GiB on the fullest GPU; `PARSEC_CUPY_SECTOR_MARGIN_BUDGET=0.95` also fits (261.6 s, 79.1
GiB). By default the margin is cut for memory, a sector then misses states and grows from a new start in the second
step, and that growth runs out of memory: the GPUs of a rank hold three sector bases of 19.3 GiB each. One rank per GPU
(sector groups of ranks) does not fit either: the ranks are dealt to the sectors in equal numbers, not by their sizes.
Since 2026-11-18 the default margin converges there (the SCF loop no longer holds the basis of a regrowing sector: 1044 s, 18 steps), and with the sectors placed by their cost (`PARSEC_SECTOR_PLACEMENT=size`) one rank per GPU (`--rank-per-gpu`, `Eigensolver: chebff`) runs n = 22 with the default settings in 322.9 s, 8 steps, without a margin cut, 66.4 GiB on the fullest GPU.
Since 2026-11-21 a sector that grows keeps the vectors a later pass has refined, with the CHEBFF eigensolver these
inputs name (`PARSEC_CUPY_SECTOR_WARM_GROWTH=auto`): the default margin then converges in 11 steps, 571.5 s, 70.1 GiB on
the fullest GPU (one rank per node, as for the 1044 s).

### Gamma point: forces and relaxations in the sectors (2026-11-21)

The forces and the `bfgs` relaxations of a cell keep the sectors of its point group (`PARSEC_PERIODIC_SECTOR_FORCES`,
README of `acceleration`): the projector gradients of one atom per orbit, the local terms of one atom per orbit of the
full group, the total averaged over that group. The inputs of `make_diamond.py` name `Cubic_Spline`, which puts the
forces of a Gamma cell on the Fortran-derived routines by default; the runs below add

```bash
--set 'Skip_Force: false' --set 'Use_Fortran_Routines: .false.'   # and for a relaxation: --set 'Minimization: bfgs' --set 'Movement_Num: 2'
```

Since 2026-11-19 the forces and relaxations of the Fortran-derived routines keep the sectors as well
(`PARSEC_FORTRAN_SECTOR_FORCES=auto`, README of `acceleration`), so `--set 'Skip_Force: false'` alone runs in them too
(with the force terms of those routines); measured on one node with `run_case.py --gpus 4` there, program time of first
runs with an empty kernel cache (warm reruns in brackets): forces of 4^3 on the full grid
(`PARSEC_FORTRAN_SECTOR_FORCES=off`) -> in the sectors 33.7 -> 11.6 s (26.8 -> 7.2 s), of 6^3 (which did not fit one
A100 on the full grid) 20.1 s (12.1 s), one relaxation step of 10^3 62.7 s (52.3 s).

One relaxation step (the SCF and the forces of the perfect cubes, whose forces vanish by symmetry: the largest is
1.5-3.7e-4 Ry/bohr at the SCF criterion of 2e-4 Ry) on 16 A100, one rank per node:

| n | atoms | whole run | SCF | forces | fullest GPU |
|---|---:|---:|---:|---:|---:|
| 6 | 1,728 | 3.2 s | 0.8 s | 0.45 s | 0.8 GiB |
| 10 | 8,000 | 10.2 s | 3.7 s | 1.7 s | 2.0 GiB |
| 20 | 64,000 | 148.7 s | 106.3 s | 11.7 s | 46.0 GiB |
| 22 | 85,184 | 281.8 s | 225.2 s | 15.4 s | 76.8 GiB |

On these routines (`Use_Fortran_Routines: .false.`) the forces equal those of 2026-11-18 within 1.6e-9 Ry/bohr (n = 6;
5.5e-11 to 5.7e-10 for n = 10 to 22), and the energies agree within 1e-9 Ry. The atoms of the second sublattice sit on
grid points of these grids, where the projector gradients follow `PARSEC_PROJECTOR_CENTER`: `auto` takes the gradient
within 3e-3 bohr of an atom at that distance, and on the carbon table this is the slope that the 1e-3 bohr floor of
`off` (the forces of 2026-11-18) gives as well; `tip` gives forces up to 4.3e-5 Ry/bohr apart on that sublattice. On
the Fortran-derived routines the forces of that sublattice shrink against those of `tip`: the largest component of the
one-process runs above is 7.5e-6 instead of 2.6e-5 Ry/bohr at 4^3, 1.8e-5 instead of 5.3e-5 at 6^3 and 2.6e-5 instead
of 5.0e-5 at 10^3. These cubes are perfect, so the forces vanish by symmetry whatever the gradient at those points.

n = 22 with `PARSEC_CUPY_SECTOR_MARGIN=fixed` and `PARSEC_CUPY_FORCE_PREFETCH=off` (the gradients built beside the SCF
take the last GiB otherwise); its energy is that of the SCF alone above. Before the local terms of the orbits and the
gradients of the representatives, the local forces of n = 20 took about 520 s on one A100 and the gradients of every
atom 188 s on the host. With the bonds of 6^3 cubes displaced by 0.04 bohr (G of 192, SCF to 1e-8 Ry), the forces in
the sectors agree with one sector of the identity (`PARSEC_PERIODIC_SYMMETRY=off`) within 1.4e-8 Ry/bohr: 5.3 s in all
(forces 0.43 s) against 95.4 s (forces 6.1 s) on 16 A100.

### Scaling on one size

| case | 1 GPU | 4 GPUs (1 node) | 8 GPUs (2 nodes) | 16 GPUs (4 nodes) |
|---|---|---|---|---|
| Gamma n = 5, program (SCF) s | 33.6 (28.1) | 18.0 (12.2) | 15.1 (9.6) | 12.3 (7.0) |
| 2x2x2 n = 5, program (SCF) s | - | 180.7 (175.8) | 99.8 (94.7) | 59.4 (54.6) |

### Energy per atom

The code of 4 December 2026 at its defaults, 16 A100 (the Gamma cells with `run_mpi_case.py`, one rank per node on
its four GPUs; the meshes with `run_mpi_kpoints.py`, one rank per GPU), and the same runs of November 2026 beside
them:

| case | E/atom (Ry) | E/atom, November 2026 (Ry) |
|---|---|---|
| Gamma n = 6, 7, 8, 9 | -11.4035063, -11.4035078, -11.4035081, -11.4035081 | -11.4039330, -11.4039345, -11.4039348, -11.4039348 |
| 2x2x2 n = 6, 7 | -11.4034842, -11.4034906 | -11.4039108, -11.4039172 |
| 3x3x3 n = 6, 7 | -11.4034940, -11.4034978 | -11.4039207, -11.4039244 |
| 4x4x4 n = 6 | -11.4034902 | -11.4039169 |

The Gamma value is -11.4035082 Ry/atom from n = 10 on (n = 10 and 12 at the defaults), where November's runs gave
-11.4039349. The whole column lies 4.27e-4 Ry per atom above November's, the same shift everywhere, so every
difference between the cases of the table is the same to 1e-8 Ry per atom: it is the constant per-atom offset of the
numerics of 23 and 24 November 2026. With the three switches that restore them and the projector of before, n = 6 at
Gamma gives -11.4039333 and n = 8 -11.4039350 Ry/atom, the November values within 3e-7 Ry per atom
(`PARSEC_KB_QUADRATURE=trapezoid`, `PARSEC_LOCAL_FILTER=off`, `PARSEC_PROJECTOR_TAIL=off`; A100, 4 December 2026,
the same 7 and 8 SCF steps). Of the shift, 4.22e-4 Ry per atom is the Fourier filter of the local potential and the
projectors alone (`PARSEC_LOCAL_FILTER=off` on the defaults: -11.4039278 Ry/atom at n = 6) - the egg-box term of
carbon on this coarse grid, which the filter removes - and 5.5e-6 Ry per atom the exact Kleinman-Bylander quadrature
with the projector tail rule of 22 November 2026, which by itself moved the energy per atom by 1.1e-7 Ry (code of
that day, one node of four A100: Gamma n = 6 -11.4039329 and 2x2x2 n = 6 -11.4039107 Ry/atom, in 7 and 8 SCF steps
as with `PARSEC_PROJECTOR_TAIL=off`).

A Gamma-centred m x m x m mesh on an n-cell supercell samples the same k-points as the Gamma point of the
(m n)-cell supercell, but the k-point runs discretize the Bloch operator `-(grad + ik)^2` on u, which differs from
the supercell's finite differences on `exp(ikr) u` by a term of the order of the stencil (h^7): +0.30 mRy/atom at
k = (1/2, 0, 0) 2 pi/a with this grid, +0.04 mRy/atom at 24 points per edge. That is why the k-point energies per
atom lie slightly above the converged Gamma value of the large supercells.
