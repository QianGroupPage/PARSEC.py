# Hydrogen-terminated nanodiamonds

Inputs and reference outputs for nanodiamond clusters from C1H4 to
C9449H1572: 5 to 11,021 atoms, 8 to 39,368 valence electrons. They are meant
both as correctness checks and as GPU benchmarks.

- `fortran_comparison/` holds k00 to k06 (up to C795H300). Each system was
  computed by Fortran PARSEC and by this code from the same physical input.
  Its outputs are runs of the code of 4 December 2026 at its defaults on one
  A100 80 GB.
- `gpu_benchmark/` holds k06 to k14 (C795H300 to C9449H1572). This is the
  series on which the multi-GPU solver of this code was measured on
  NVIDIA A100 80 GB GPUs. Its outputs are runs of the code of 4 December 2026
  at its defaults on 16 of them; the tables below give the times and GPU
  memory of the dated series of 5 November 2026 on 1 to 16 GPUs.
- `performance/` has figures and data of those measurements: time and GPU
  memory against the number of electrons and of GPUs, fitted power laws, where
  the time goes, and what limits the size of a system.

All inputs share the following settings:

- **Functional and potentials:** local-density approximation (Ceperley-Alder)
  with the norm-conserving potentials `C_POTRE.DAT` and `H_POTRE.DAT` of this
  folder.
- **Grid:** spacing 0.2 Angstrom, finite differences of order 8.
- **Domain:** a sphere that ends 5 Angstrom beyond the outermost atom
  (`Boundary_Sphere_Radius` in each input).
- **Occupations:** Fermi-Dirac at 500 K.
- **SCF:** converged to a residual of 2e-4 Ry.

Every cluster has the point group Td about its central carbon (24 signed
permutations of the axes). PARSEC splits the eigenproblem into the four
sectors of its abelian subgroup D2 (the twofold rotations about the x, y and
z axes), and so did this code when the earlier outputs of `fortran_comparison/`
were made; the outputs of both folders are now on the default route below (the
code of 4 December 2026). Since 15 November 2026 this code solves by
default the four weighted one-dimensional sectors of D2d instead, about a
quarter of the basis of D2 (`PARSEC_ORBITAL_GROUP=abelian` keeps the D2
route; "Weighted sectors of a larger subgroup" in
`src/parsec_python/acceleration/README.md`). The total
energies of the two routes differ by up to 2.1e-4 Ry at the SCF criterion of
2e-4 Ry (k14 at the code's numerics of 28 November 2026). Geometries:

- k00 to k07 are GFN2-xTB optimized;
- k08 to k14 are cut from the ideal diamond lattice, terminated with hydrogen
  and not relaxed.

`structures/` shows how each geometry was made: the lattice cut, the GFN-FF
and GFN2-xTB optimization and, for k05 to k07, a projection onto the exact
point group, with the scripts, xyz files, xTB summaries and the commands that
reproduce them ([`structures/README.md`](structures/README.md)).

k06 appears in both folders with the same atoms. The two inputs differ in
solver controls and in the Hartree boundary (see the notes below), so their
total energies differ by 3.2e-2 Ry: -9437.81265255 Ry in `gpu_benchmark/`
against -9437.84498838 Ry in `fortran_comparison/`, both at the defaults of
the code of 4 December 2026. The dated output of
`gpu_benchmark/` of 5 November 2026 and the earlier one of
`fortran_comparison/` of 14 October 2026, both with the numerics of PARSEC
1.5, differed by the same 3.2e-2 Ry. The benchmark inputs use first-step filter
settings that keep the large clusters at 9 to 12 SCF steps.

```text
0d_nanodiamonds/
  C_POTRE.DAT, H_POTRE.DAT      potentials read by every input below
  fortran_comparison/kNN_<formula>/
    parsec.in                   input of this code
    parsec_reference.out        its output on one A100 80 GB, the code of
                                4 December 2026 at its defaults
    parsec_fortran.in           Fortran PARSEC input of the same system
    fortran_reference.out       Fortran PARSEC output (commit f432777, 28 MPI ranks)
  gpu_benchmark/kNN_<formula>/
    parsec.in                   input of this code
    parsec_reference.out        its output on 16 A100 80 GB (four nodes), the code of
                                4 December 2026 at its defaults
```

The output headers are unchanged except that machine paths were shortened to
file names.

## Quick start: `run_benchmark.sh`

`run_benchmark.sh` runs the cases you name with the launch settings of the
reference times. It then compares every run with its reference: total energy,
SCF steps, program time and peak GPU memory. It writes a table to the screen
and to `summary.csv`.

```bash
# the smallest benchmark case on one GPU
examples/0d_nanodiamonds/run_benchmark.sh --gpus-per-node 1 k06

# three cases on the four GPUs of one node
examples/0d_nanodiamonds/run_benchmark.sh k06 k07 k08

# inside a Slurm allocation of four nodes (salloc or sbatch): the largest case on 16 GPUs
examples/0d_nanodiamonds/run_benchmark.sh --nodes 4 k14

# every Fortran comparison case on one GPU, one plain main.py process each
examples/0d_nanodiamonds/run_benchmark.sh --fortran-set --launcher main --gpus-per-node 1 all
```

The script needs the Python environment of the repository README: NumPy,
SciPy, CuPy and the native extension. The default launcher also needs mpi4py
built with the MPI of the site; `--launcher main` does without it, on one node.
It checks these at the start, and `--check` prints the commands without
running them; `--help` lists every option. Each line of the table looks like:

```text
  k06 C795H300: ok, 10 steps (reference 10), E = -9437.81265255 Ry (difference 0.0e+00 from the D2d reference of the default numerics, ok within 2e-04), 4.6 s (A100 9.0), peak 2.0 GiB (A100 4.2)
```

The total energies depend on the numerics of the code, which since 22 to 25
November 2026 depart from those of PARSEC 1.5 where that is more accurate
(the Fortran comparison below): k00 to k06 of `fortran_comparison/` move by
3e-3 to 7e-2 Ry, k06 to k14 of `gpu_benchmark/` by 7e-3 to 0.95 Ry (k14,
8.6e-5 Ry per atom), far beyond the SCF criterion of 2e-4 Ry of these inputs.
So every case has references for both settings, and a run is compared with
those of its own numerics:

- **The code's numerics** (the default), in the weighted sectors of D2d and in
  the four sectors of D2: on the D2d route the outputs of the two folders (the
  runner on 16 GPUs for `gpu_benchmark/`, `main.py` on one GPU for
  `fortran_comparison/`, the code of 4 December 2026), on the D2 route values
  of that date for `fortran_comparison/` and of 28 November 2026 for
  `gpu_benchmark/`.
- **PARSEC 1.5's numerics** (`--fortran-numerics`, or
  `PARSEC_FORTRAN_NUMERICS=on` in the environment): values that
  `run_benchmark.sh` holds in its table, on the D2 route and on the D2d route:
  for `fortran_comparison/` runs of the code of 4 December 2026 (the Fortran
  comparison below), for `gpu_benchmark/` the dated series of 5 November 2026
  on the D2 route. The cases of `gpu_benchmark/` then keep the
  Hartree boundary of their inputs (`PARSEC_HARTREE_BOUNDARY_TOLERANCE=1e-3`,
  `PARSEC_HARTREE_ATOMIC_TAIL=auto`, the defaults of the keywords), which
  `PARSEC_FORTRAN_NUMERICS=on` alone replaces with PARSEC's for inputs that
  set their domain (k06 3.2e-2 Ry lower).

A run is reported as `ok` when its total energy lies within the
`Convergence_Criterion` of its input (2e-4 Ry) of the reference of its
numerics and route, the weighted D2d sectors (the default route since
15 November 2026) or the four sectors of D2 (`--abelian`,
`PARSEC_ORBITAL_GROUP=abelian`): other GPU counts, first solves and the two
launchers give energies within it (on D2d `main.py` and the runner lie up to
1.7e-5 Ry apart for k06 to k08 of `gpu_benchmark/` on four A100 and for k00 to
k06 of `fortran_comparison/` on one, where the runner takes up to 32 SCF steps
instead of 12). The two routes give energies
up to 2.1e-4 Ry apart (k14; 4.0e-5 Ry for k00 to k06 of
`fortran_comparison/`). With `--abelian` a run is `ok` within 1e-5 Ry of a
reference of the D2 route made with the same launcher: at the code's numerics
the D2 energies of `main.py` and the runner lie up to 6.0e-5 Ry apart (k06 of
`fortran_comparison/` on one A100; 1.0e-5 Ry for k06 of `gpu_benchmark/` on
four), while each launcher repeats its own to 1e-8 Ry (the runner on 1, 4 and
16 GPUs, k06 to k08), so these references serve the launcher that made
them. The dated values serve both: with `--fortran-numerics --abelian` the
code of 28 November 2026 gives them to the printed digits, k00 to k06 of
`fortran_comparison/` with `main.py` and with the runner on one A100, k06 of
`gpu_benchmark/` with both on four A100 (`main.py` in 34.0 s, without the
runner's launch settings), and k06 to k10 with the runner on 16 A100 within
2e-8 Ry, in the same steps and within 6 % of the times of the A100 columns.
The number of SCF steps can differ from that of the reference on
another route. The A100 columns stay those of the dated references: the
series of 5 November 2026 for `gpu_benchmark/` (on the D2 route, with the
numerics of PARSEC 1.5 and the code of that date) and the times of
`parsec_reference.out` for `fortran_comparison/`, blank where the case did
not fit on that many 80 GB GPUs. A run of the default route is faster than
they are: the outputs of `gpu_benchmark/` (the code of 4 December 2026 on
16 A100, one run each) took 4.2, 4.2, 5.6, 8.3, 11.9, 15.7, 22.5, 29.9 and
51.9 s for k06 to k14 and peaked at 0.9, 1.3, 1.6, 2.9, 5.1, 6.4, 9.0, 11.4
and 18.4 GiB on the fullest GPU, where the dated series needed 4.9 to 208.5 s
and 1.7 to 60.0 GiB on the D2 route.

Before the table, the smallest case of the set runs once on the same GPUs.
That run compiles the CUDA kernels into CuPy's cache, as the warm-up runs
before the reference times did; `--no-warmup` skips it. Use the default
launcher for timing comparisons. `--launcher main` runs `main.py` with the
code's defaults, without the launch settings of the runner; its Hartree
solver runs on the GPU as well. Since 29 November 2026 one process on four
GPUs solves the four weighted sectors of these clusters as tasks, each whole
on its GPU with the pseudo-atomic start of one GPU (the device pool only where
the sectors do not fit that way, `PARSEC_CUPY_SECTOR_POOL_MIN_GAIN`), records
filter graphs for the sectors it filters at once
(`PARSEC_CUPY_FILTER_GRAPHS=auto`), takes at most four BLAS
threads in its SCF loops (`PARSEC_GPU_BLAS_THREADS`) and creates the CUDA
contexts of its GPUs beside its preparation, as the runner does. On the four
A100 of one node (after a warm-up) k06, k07 and k08 took 4.6, 6.7 and 9.5 s
with `main.py` against 4.4 to 4.6, 6.5 and 8.7 s with the runner and 6.9, 12.0
and 15.3 s with `main.py` on one GPU; k05 and k06 of `fortran_comparison/`
4.3 and 4.5 s in 12 SCF steps, as on one GPU (5.1 and 6.6 s), where the
runner starts from random vectors and takes 32 and 28 steps (6.5 and 7.3 s).
`main.py` and the runner then lie up to 1.7e-5 Ry apart on D2d (the
pseudo-atomic start against random vectors), within the criterion. With the
code of 28 November 2026 `main.py` spread every sector over the four GPUs and
started them from random vectors: k06 took 10.0 to 11.1 s, k05 and k06 of
`fortran_comparison/` 41 and 24 SCF steps (16 to 17 s). `main.py` reads a
copy of each input in its run folder, where it also writes `parsec.dat`.

## Running this code by hand

From the repository root, one process on one node uses the GPUs it is given:

```bash
python src/parsec_python/main.py \
    examples/0d_nanodiamonds/gpu_benchmark/k06_C795H300/parsec.in \
    --pp-dir examples/0d_nanodiamonds --device gpu --gpus 1 --no-archive
```

One process places the four symmetry sectors (of D2d by default, of D2 on the
route of the references) on up to four GPUs (`--gpus 2` or `--gpus 4`) with
the code's default settings. The times in the tables
below were measured with `scripts/run_multi_gpu_scf.sh`, which applies the
measured launch settings and runs one MPI rank per node. On 8 and 16 GPUs the
GPUs of a node share the basis of a sector. Runner options such as `--pp-dir`
follow the output directory:

```bash
# one node, two of its GPUs
scripts/run_multi_gpu_scf.sh --nodes 1 --gpus-per-node 2 \
    examples/0d_nanodiamonds/gpu_benchmark/k09_C2455H636/parsec.in out_k09_2gpu \
    --pp-dir examples/0d_nanodiamonds

# four nodes of four GPUs (16 GPUs)
scripts/run_multi_gpu_scf.sh --nodes 4 \
    examples/0d_nanodiamonds/gpu_benchmark/k14_C9449H1572/parsec.in out_k14_16gpu \
    --pp-dir examples/0d_nanodiamonds
```

Read the head of that script for the modules and Python environment it
expects. The code decides at the first eigensolve whether the basis of a
sector fits on its GPUs. With less memory per GPU than 80 GB, a case needs
more GPUs than the tables show; with more memory, fewer.

## Running Fortran PARSEC

Copy `parsec_fortran.in` as `parsec.in` into an empty directory together with
the two potential files. Run the PARSEC executable there. The references used
`mpirun -np 28` on a 16-core AMD Ryzen 9 8945HX workstation under WSL.

## Reference results

### Fortran comparison (k00-k06)

| Case | Formula | Atoms | Valence electrons | Fortran: SCF steps | Fortran: total energy (Ry) | This code: SCF steps | This code: total energy (Ry) | Difference (Ry) | Fortran wall time, 28 MPI ranks (s) | This code, one A100 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k00 | C1H4 | 5 | 8 | 10 | -16.05943063 | 10 | -16.06634416 | -6.9e-03 | 2.6 | 1.6 |
| k01 | C5H12 | 17 | 32 | 16 | -71.08399739 | 10 | -71.07525160 | +8.7e-03 | 5.7 | 1.4 |
| k02 | C35H36 | 71 | 176 | 15 | -441.84362635 | 12 | -441.88115774 | -3.8e-02 | 32.6 | 2.5 |
| k03 | C87H76 | 163 | 424 | 14 | -1082.61328284 | 11 | -1082.66196627 | -4.9e-02 | 121.5 | 2.9 |
| k04 | C185H124 | 309 | 864 | 11 | -2258.73457597 | 11 | -2258.80056171 | -6.6e-02 | 463.7 | 3.7 |
| k05 | C459H204 | 663 | 2,040 | 34 | -5484.94139248 | 12 | -5484.93806020 | +3.3e-03 | 3,945.0 | 5.3 |
| k06 | C795H300 | 1,095 | 3,480 | 38 | -9437.85232766 | 12 | -9437.84498838 | +7.3e-03 | 11,213.8 | 7.2 |

The Fortran times are for 28 MPI ranks on a 16-core AMD Ryzen 9 8945HX
workstation; this code ran on one A100 80 GB of a Perlmutter node at NERSC.
The two columns therefore compare complete runs on different hardware, not
kernels.

All seven are runs of the code of 4 December 2026 at its defaults
(`main.py --device gpu --gpus 1`, 16 CPU threads), four processes side by side
on one node with one A100 each, after two throwaway runs of k04 on every GPU,
one with `Eigensolver: chebff` and one as the input gives it, which compile the
kernels of both first solves into CuPy's cache. The differences above are those
of the numerics; with PARSEC 1.5's numerics on the route of the Fortran runs
(`run_benchmark.sh --fortran-numerics --abelian`, the same code) the two
programs agree:

| Case | SCF steps | Total energy (Ry) | Difference from Fortran PARSEC (Ry) |
|---|---:|---:|---:|
| k00 | 10 | -16.05943063 | +0.0e+00 |
| k01 | 16 | -71.08399749 | -1.0e-07 |
| k02 | 13 | -441.84362610 | +2.5e-07 |
| k03 | 16 | -1082.61328393 | -1.1e-06 |
| k04 | 11 | -2258.73457616 | -1.9e-07 |
| k05 | 44 | -5484.94139062 | +1.9e-06 |
| k06 | 35 | -9437.85232426 | +3.4e-06 |

These seven are the references of `run_benchmark.sh` under PARSEC 1.5's
numerics, and k00 to k04 are what this folder held as its outputs before
4 December 2026. The differences of the first table come from the numerics, and
the steps and times of k05 and k06 mostly from the first solve:

- **Numerics.** Since 22 to 25 November 2026 the defaults of the code depart
  from PARSEC 1.5 where that is more accurate (`PARSEC_FORTRAN_NUMERICS` in
  `src/parsec_python/acceleration/README.md`). Against runs with one of them
  at PARSEC 1.5's value, the continuous CA correlation lowers the total energy
  of k05 and k06 by 2.50e-2 and 4.30e-2 Ry, the local potential and
  projectors filtered to the grid raise it by 1.79e-2 and 3.26e-2 Ry (at
  these placements: moved rigidly by fractions of a grid step, k05 with the
  filtered tables varies by 1.6e-3 Ry, with the file's by 5.4e-2 Ry, and the
  shift is opposite to the file's egg-box term at this placement, the bottom of
  its curve; the input of k03 sits near
  the other end of its curve, 1.2e-3 and 7.8e-2 Ry, where the filter lowers
  the total by 4.6e-2 Ry, its mean over the placements by 2.6e-3 Ry), the
  exact quadrature of the Kleinman-Bylander denominators raises it by 1.05e-2
  and 1.82e-2 Ry, and the Coulomb tail of the splined local potential lowers
  it by 1.5e-4 and 4.0e-4 Ry. With `PARSEC_FORTRAN_NUMERICS=on` (PARSEC 1.5's
  numerics, on the default route of weighted D2d sectors and from random first
  vectors) the same code gives -5484.94140657 Ry in 51 steps and
  -9437.85231669 Ry in 24 steps, -1.4e-5 and +1.1e-5 Ry from Fortran PARSEC;
  `PARSEC_ORBITAL_GROUP=abelian` added gives the route of the Fortran runs and
  the values of the table above (`PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ` at 1 or
  0 alike). Both sets are references of `run_benchmark.sh` under PARSEC 1.5's
  numerics.
- **First solve.** Since 28 November 2026 the CHEBFF first solve starts from
  the pseudo-atomic orbitals of the tables (`PARSEC_ATOMIC_START=auto`) and
  solves the Rayleigh-Ritz problem of its cycles in the filtered basis
  (`PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ=1`). Against the code of 28 November
  2026 with `PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ=0 PARSEC_ATOMIC_START=off`,
  run side by side on the same node, k05 took 12 instead of 41 SCF steps and
  5.0 instead of 12.5 s, k06 12 instead of 24 steps and 6.6 instead of 14.0 s,
  with total energies 3.7e-6 and 1.1e-5 Ry above those runs (the SCF criterion
  is 2e-4 Ry). The earlier outputs took 94.7 and 129.2 s; the rest of the difference
  comes from the other changes of the code between 14 October and 27 November
  2026, the weighted D2d sectors among them.

### GPU benchmark (k06-k14): program wall time in seconds

Against the previous series (23 October 2026, `FF_MaxIter: 4`) these times are
2 to 18 % lower in 31 of the 32 cells; k09 on 1 GPU takes 3.1 % longer, as k09
needs 12 SCF steps instead of 11 and its basis is there in host memory.

| Case | Formula | Valence electrons | Grid points | States computed | SCF steps | Total energy (Ry) | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 16 GPUs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k06 | C795H300 | 3,480 | 2,710,168 | 1,767 | 10 | -9437.81265255 | 18.8 | 12.2 | 9.0 | 5.9 | 4.9 |
| k07 | C1213H412 | 5,264 | 4,125,288 | 2,659 | 10 | -14346.81846912 | 38.9 | 23.3 | 14.7 | 9.4 | 7.2 |
| k08 | C1653H508 | 7,120 | 4,778,880 | 3,587 | 10 | -19488.30454746 | 56.6 | 32.3 | 19.5 | 12.3 | 9.0 |
| k09 | C2455H636 | 10,456 | 7,699,168 | 5,255 | 10 | -28807.98632802 | 359.2 (a) | 87.1 | 49.2 | 30.2 | 20.5 |
| k10 | C3469H804 | 14,680 | 10,419,384 | 7,368 | 10 | -40596.34024843 |  | 152.8 | 83.9 | 49.8 | 31.2 |
| k11 | C4601H988 | 19,392 | 11,493,600 | 9,724 | 10 | -53752.38282052 |  |  | 132.2 | 76.8 | 45.7 |
| k12 | C5659H1132 | 23,768 | 15,147,328 | 11,911 | 10 | -66016.74505438 |  |  |  | 129.0 | 73.9 |
| k13 | C7067H1308 | 29,576 | 16,522,040 | 14,815 | 10 | -82319.84310243 |  |  |  | 196.8 | 111.2 |
| k14 | C9449H1572 | 39,368 | 22,640,800 | 19,711 | 10 | -109863.32401939 |  |  |  |  | 208.5 |

The SCF steps and the total energies are those of the outputs of the folder,
runs of the code of 4 December 2026 at its defaults on 16 GPUs (the weighted
D2d sectors); the states computed and the times are of the dated series of
5 November 2026 (the four sectors of D2 with the numerics of PARSEC 1.5),
where k08 took 9 SCF steps, k09 12 and k13 11 and the total energies were
-9437.81996163, -14346.75100522, -19488.31722277, -28808.04030869,
-40596.27456801, -53752.09127159, -66016.14126698, -82319.08244905 and
-109862.37132558 Ry.

Measured on Perlmutter at NERSC: nodes of four A100-SXM4-80GB, one MPI rank
per node, launched with `scripts/run_multi_gpu_scf.sh`. Runs on 1, 2 and
4 GPUs use one node; runs on 8 and 16 GPUs use two and four nodes under one
network switch. One run per cell after a warm-up run of the same cell (k09 on
1 GPU and k10 on 2 GPUs: the second of two runs on a node). Measured on
5 November 2026 with the code of that date (`FF_MaxIter: 3` in the inputs,
`Chebyshev_Degree_Decrease_After` at its default 4), with the Python
environment, the sources, the CuPy and CUDA kernel caches, the inputs and the
outputs on node-local storage (`performance/README.md`). Blank cells: the
basis does not fit in the memory of that many 80 GB GPUs. (a) With this input
the basis of k09 does not fit on one card, so the code keeps it in page-locked
host buffers (78 GiB of host memory in all) and moves one sector at a time to
the GPU. Without the `Boundary_Sphere_Radius` line, the code chooses a sphere
0.7 Angstrom smaller, which fits on one card (205 s with the code of 10 October
2026). `performance/` has figures of these times and memory peaks and how they
grow with the size of the system.

### GPU benchmark (k06-k14): peak memory of the fullest GPU in GiB

| Case | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 16 GPUs |
|---|---:|---:|---:|---:|---:|
| k06 | 11.2 | 6.5 | 4.2 | 2.6 | 1.7 |
| k07 | 23.1 | 12.5 | 7.3 | 5.0 | 3.0 |
| k08 | 34.8 | 18.5 | 10.3 | 6.3 | 4.3 |
| k09 | 23.6 (a) | 41.7 | 22.6 | 12.8 | 8.1 |
| k10 |  | 76.3 | 40.1 | 21.0 | 12.0 |
| k11 |  |  | 56.8 | 29.6 | 16.7 |
| k12 |  |  |  | 46.6 | 25.6 |
| k13 |  |  |  | 62.5 | 34.1 |
| k14 |  |  |  |  | 60.0 |

The peak memory is the largest value that `nvidia-smi`, sampled every 200 ms,
showed on the fullest GPU. It includes the CUDA context and the cache of the
CuPy memory pool. A card has 79.25 GiB.

Notes:

- **Hartree boundary.** The inputs of `fortran_comparison/` contain
  `Hartree_Boundary_Tolerance: off`, which selects PARSEC's Hartree boundary
  (multipoles up to `Solver_Lpole` 9). Without that line this code raises the
  multipole order until the boundary error is below 1e-3 Ry, and the total
  energy of the larger clusters moves by design (C795H300: 3.2e-2 Ry). The
  inputs of `gpu_benchmark/` use that default boundary.
- **Solver controls.** Both codes use the same solver controls, except the
  Fortran runs of k05 and k06. With the mixing of these inputs, the Fortran run
  of k05 did not converge within 70 steps. The Fortran references of k05 and
  k06 therefore use Anderson mixing 0.20, a restart every 5 steps and up to 100
  steps.
- **What to expect on other hardware.** A correct run on the route,
  numerics and launcher of a reference (`run_benchmark.sh --abelian`, with
  `--fortran-numerics` for the dated outputs) should reproduce its total
  energy to about 1e-6 Ry; on the default route of weighted D2d sectors, to
  within the SCF criterion of 2e-4 Ry. The numerics must be those of the
  reference: the code's defaults and `PARSEC_FORTRAN_NUMERICS=on` give total
  energies 3e-3 to 7e-2 Ry apart (`run_benchmark.sh` takes the reference of
  the numerics of the run; the single switches of the numerics, set by hand,
  move the energies as well). The number of SCF steps can differ by one or
  two, and by more for the slowly converging k05 and k06 of the Fortran
  comparison and on another route. Times are of a first calculation of each
  structure (no symmetry cache) in double precision. Program time runs from
  the end of input parsing to the final report and includes CUDA
  initialization.
- **Version of the benchmark references.** The times and memory peaks of the
  two GPU tables (the A100 columns of `run_benchmark.sh`) and the total
  energies that `run_benchmark.sh` holds for PARSEC 1.5's numerics are a dated
  series, kept as it was measured on 5 November 2026: inputs with
  `FF_MaxIter: 3` and `Chebyshev_Degree_Decrease_After` at its default 4, the
  orbitals in the four sectors of D2 and the numerics of PARSEC 1.5 (the
  defaults of that date), the first solves from random vectors. The
  `gpu_benchmark/` outputs are of 4 December 2026, the code at its defaults on
  16 GPUs. A case takes
  the same number of SCF steps at every GPU count, with total energies within
  1e-10 Ry of each other (k07 at the defaults gives -14346.81846912 Ry in 10
  steps on 8 GPUs as well as on 16). Against the series of 23 October 2026 (`FF_MaxIter: 4`,
  `Chebyshev_Degree_Decrease_After` 5) the first eigensolve is 24 to 36 %
  shorter (13 % for k09 on one GPU), k08 and k10 take one SCF step fewer and
  k09 and k13 one more, the total energies move by -3.0e-5 to +1.1e-4 Ry
  (within the SCF criterion of 2e-4 Ry), the SCF time on 16 GPUs is 2 to 18 %
  lower (k14: 199.2 against 218.0 s) and the peak of the fullest GPU is the
  same. These runs read the software from node-local storage: on Perlmutter a
  Python environment and CuPy kernel cache on the project file system (CFS)
  added 1 to 3 s to the first SCF step of runs on four nodes, at times, since
  the maintenance of 21 October 2026. The code of 23 October had cut the SCF
  time on 8 and 16 GPUs by 5 to 9 % against that of 21 October, which had cut
  it by 3 to 24 % against that of 17 October. Against the code of 10 October
  the code of 17 October had changed the program time by -7 to +1 % on 1 to
  16 GPUs (-46 % for k09 on one GPU, whose basis lives in host memory) and
  lowered the peak of the fullest GPU by up to 2.5 GiB.
