# Multi-GPU SCF

The CuPy backend distributes exact symmetry representations across GPUs within
one process, by their cost as the MPI runner places the sectors of one rank
(`PARSEC_CUPY_SECTOR_PLACEMENT=size`, since 2026-11-19: the device pool where
the sectors do not divide the GPUs and give each at least
`PARSEC_CUPY_SECTOR_POOL_MIN_BYTES` of basis there, the one sector of the identity shared by
all of them; `cyclic` deals sector s to GPU s mod the GPU count, as before;
since 2026-11-21 a periodic cell whose first sector bases total less than
512 MiB keeps them on the first GPU, `PARSEC_PERIODIC_SECTOR_DEVICES`).
Large orbital blocks remain on their assigned devices. The SCF
driver combines the eigenvalue spectrum and sector densities, so this is one
coupled physical calculation, not a collection of independent jobs. Across
nodes the same sectors are solved by one MPI rank per node
(`benchmarks/mpi_full_scf.py`), which gives a sector several devices where
its rank has more devices than sectors; the memory rules below cover both.

## Installation and launch

Install the native extension and a CuPy wheel matching the cluster CUDA
runtime, as described in the acceleration README. Build and run inside a Slurm
allocation. A representative two-H100 job (Lawrencium cluster, LBNL) is:

```bash
#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=es2
#SBATCH --qos=YOUR_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --gres=gpu:H100:2
#SBATCH --time=00:30:00
set -euo pipefail
module load gcc/11.4.0 python/3.11.6-gcc-11.4.0 cuda/12.8.0
source /path/to/venv/bin/activate
export OMP_NUM_THREADS=14
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PARSEC_CUPY_DEVICES=auto
export PARSEC_CUPY_MIXED_FILTER=off
export PARSEC_CUPY_STAGE_TIMING=1
python /path/to/parsec_python/src/parsec_python/main.py parsec.in --device gpu
```

Set the account and QoS from `sacctmgr show assoc user=$USER`. Follow the
[site's current examples](https://scienceit-docs.lbl.gov/hpc/running/script-examples/)
for CPU/GPU ratios and memory limits. Keep Slurm's `CUDA_VISIBLE_DEVICES`
unchanged. `PARSEC_CUPY_DEVICES=0`, `0,1`, or `0,1,2,3` selects a subset of
the GPUs allocated to this process, as `--gpu-ids 0,1` or `--gpus 2` does on
the command line; `--device gpu` makes the run stop, instead of taking the
CPU, where no GPU is usable. Use one Python task, not one driver per GPU.

The example holds native CPU work at 14 threads for comparable 1/2/4-GPU
tests. Additional CPUs allocated by Slurm are not automatically additional
workers. More OpenMP or BLAS threads can be slower; benchmark the chosen system.
`--backend auto` enables native Hartree with GPU orbitals when both backends
are installed; since 2026-11-07 the conjugate gradients of that Hartree solve
run on one GPU of the process (`hartree_backend =
native-boundary/cupy-linear`, `PARSEC_HARTREE_LINEAR_BACKEND`,
`Hartree/GPU_HARTREE.md`), and so do the boundary values where the host has
no orbit table for them (full grid); a symmetry wedge keeps them on the
host. Check the reported backend and fallback reasons.

### Several nodes

`benchmarks/mpi_full_scf.py` runs one SCF calculation with one MPI rank per
node, each on the GPUs of its node: `--devices` names CuPy indices inside the
`CUDA_VISIBLE_DEVICES` of a rank (default `0,1,2,3`), and the runner sets
`PARSEC_CUPY_DEVICES` from it. It needs mpi4py built against the MPI of the
cluster (`experimental/README.md` describes the Cray MPICH environment of the
measurements) and stops where two ranks share a node. With one rank it also
ran the 1-, 2- and 4-GPU figures of the last measured series.

That series (first calculations on A100 nodes with four GPUs each, 3,480 to
39,368 electrons on 1 to 16 GPUs) was launched like this inside an allocation
of `N` nodes, with `-N 1 -n 1` and `--devices 0` or `0,1` for fewer than four
GPUs:

```bash
export PYTHONPATH=/path/to/checkout/src
export OMP_NUM_THREADS=16 OMP_PROC_BIND=false
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset OMP_PLACES
export PARSEC_IONIC_BACKEND=cupy PARSEC_HARTREE_LINEAR_BACKEND=cupy
export PARSEC_HARTREE_BOUNDARY_BACKEND=cupy
export PARSEC_NATIVE_PROJECTOR_LOOKUP=1 PARSEC_NATIVE_SECTOR_ASSEMBLY=1
export PARSEC_CUPY_DEVICE_RANDOM=1 PARSEC_CUPY_FILTER_GRAPHS=1
export PARSEC_CUPY_FILTER_COLUMN_MAJOR=1 PARSEC_CUPY_DISTRIBUTED_FILTER=1
export PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ=1 PARSEC_CUPY_RECYCLE_STATE=1
export PARSEC_CUPY_RITZ_ROTATION=reuse PARSEC_CUPY_RITZ_CONDITION=symmetric
export PARSEC_CUPY_RITZ_EIGH_BACKEND=cupy
export PARSEC_CUPY_RESIDENT_HARTREE=auto PARSEC_CUPY_RESIDENT_PREDICTOR=host
export PARSEC_CUPY_SECTOR_STATE_STORAGE=device
export PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR=pool
export PARSEC_CUPY_STAGE_TIMING=1
srun -N "$N" -n "$N" --ntasks-per-node=1 -c 32 --cpu-bind=cores \
  --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 \
  python -m parsec_python.acceleration.benchmarks.mpi_full_scf \
  --input parsec.in --output-dir NEW_DIRECTORY --devices 0,1,2,3
```

`scripts/run_multi_gpu_scf.sh` in the repository root holds these settings
and the `srun` line: `scripts/run_multi_gpu_scf.sh [--nodes N]
[--gpus-per-node G] parsec.in NEW_DIRECTORY`. It also sets
`MPICH_OFI_NIC_POLICY=GPU` for Cray MPICH, as the launch environment of the
series did, and leaves the storage of the sector states and their
allocator unset. Launched through it, six
configurations of the series, from 3,480 electrons on one GPU to 39,368 on
16, gave the totals of the measured runs to the last bit.
Since then the root of such a run sums its GPU ionic fields on the symmetry
wedge where the images of the atoms are exact
(`PARSEC_IONIC_SUM_GRID=auto`, see `GPU_SETUP_OPTIMIZATION.md`), which
changes the fields by the round-off of one sum over the atoms and the
totals with them: on a laptop GPU those of small runs under these launch
settings (30 to 176 electrons) moved by 2e-13 to 1.5e-11 Ry with the same
number of SCF steps (`README.md`), and on A100 nodes that of 39,368
electrons on 16 GPUs by 3.2e-10 Ry. `PARSEC_IONIC_SUM_GRID=full` beside the
launch settings undoes that change. Other switches that came after the
series change totals by round-off too (`README.md`). With the switches that
came after the series at their former values, `PARSEC_IONIC_SUM_GRID=full`
and `PARSEC_CUPY_TALL_PRODUCT_SPLIT=0` among them, eight configurations on
A100 nodes gave the total energies of the series to the last bit: 3,480
electrons on 1, 4 and 16 GPUs, 14,680 on 4, 23,768 on 8 and 16, 29,576 on 8
and 39,368 on 16.

These are the settings of the measured runs, not the defaults of the code.
Unset, the ionic backend is `auto` (since 2026-11-19 the GPU sums of
the launch settings wherever CuPy finds a device; `native` before, the
host sums of every grid point), the Hartree linear backend `auto`
(the GPU CG of the series wherever the orbitals run on a GPU, since
2026-11-07; `native` for the host CG of the code before), the resident
Hartree chain `auto` (since the same day: on the wedge of the sectors the
boundary on the GPU, with the wedge kernels whether the plan is engaged or
not, where the series took the full-grid kernels for PARSEC's boundary; `0`
for the orbit table on the host and the host interface of the code before)
and the Hartree boundary elsewhere the native builders (the GPU kernels of
the series where they have no orbit table, since the same day), the
rotation is `allocate`, the generalized first Ritz step on (since
2026-11-28), the device random numbers on (since 2026-11-29: the same values
as the host draw), the filter graphs `auto` (since 2026-11-29: recorded for
the sectors that one process filters on several GPUs at once), the BLAS
threads of an SCF loop on the GPU at most four where the launch names none
(`PARSEC_GPU_BLAS_THREADS`, since 2026-11-29), and the column-major filter,
the native sector assembly, the distributed filter, the recycled state and
the stage timing off: a run without them takes other routes than the
measured ones.
`PARSEC_NATIVE_PROJECTOR_LOOKUP=1` and `PARSEC_CUPY_RESIDENT_PREDICTOR=host`
are the defaults, the Ritz condition follows the place of the small solve
when unset, which is `symmetric` for the default device solve, and
`PARSEC_CUPY_RITZ_EIGH_BACKEND` belongs to the host dense solve, which the
default device solve does not read. The storage of the sector states and
their allocator are `auto` when unset, which keeps a basis that does not fit
its device on the host instead of stopping (below); four runs of the series
left both unnamed. The inputs of the series set
`Eigensolver: chebff`, `FF_MaxIter: 3`, `Chebdav_Degree: 30` and
`Chebyshev_Degree: 15` (the series of 5 November 2026; the earlier series used
`FF_MaxIter: 4`, which made the program 2-18 % slower in 31 of 32 cells);
`tests/data/C795H300_parsec.in` of the reference package is the smallest of
them, with `FF_MaxIter: 4`.

`Restart_Run` (since 2026-11-19): the root reads `parsec.dat` beside the
input once the system is prepared and starts the first SCF loop, also that of
forces, a relaxation or molecular dynamics, from its potential, as `main.py`
does (before, the runner ignored the keyword, started from the atomic
densities and printed the restart header all the same); without the file the
run stops before its preparation with PARSEC's error 371.
`Restart_From_Wfndat` is refused, and so is a spin-polarized restart, whose
two channels `main.py` solves on the full grid of one device, except with
`--serial-control`, which takes that rule. `PARSEC_MPI_RESTART_RUN=off`
keeps the former runner.

### Relaxations and forces on several nodes

The same runner and launch script take an input with `Minimization: bfgs` or
`simple`, or with `Skip_Force: false`. The output directory then also receives
`atom.cor`, `relax_restart.dat`, `iterate.dat` and `relaxation.xyz`, and
`timing.json` holds, under `result.relaxation`, the energy, largest force, SCF
iterations and wall time of every structure, with the time of the parts of
each ionic step (`step_timings`) and of each force evaluation
(`force_phase_seconds`).

Between two structures nothing that a single point keeps on the devices
leaves them. The root sends three more commands to the ranks: `geometry`
(every rank replaces the projectors of its sectors in place, also on the
devices that share a sector basis), `new_scf_loop` (every sector solver keeps
its subspace as the start of the next SCF loop) and `forces` (every rank
contracts the nonlocal force terms of its sectors on its devices; the root
adds them). The local forces are summed on the GPUs of the root node over the
symmetry wedge of the grid.

The ranks divide the symmetry sectors of the structure. A structure without
point-group symmetry, a relaxation whose `Move_Flag` breaks the symmetry under
`PARSEC_MOVE_FLAG_SUBGROUP=off` (under `auto` it keeps the sectors of the
subgroup that maps the fixed atoms onto fixed atoms), a
`manual` relaxation and molecular dynamics have one sector in the runner (unless
`PARSEC_MOVING_SECTORS` keeps the sectors of the group their structures keep, as on `main.py`, which the
runner does on the layouts below since 2026-11-22): one rank solves it
on the GPUs of one node, or one rank per GPU on several nodes
(`scripts/run_multi_gpu_scf.sh --rank-per-gpu`), whose ranks share its basis
(`Eigensolvers/mpi_shared_basis.py`; numbers in
`../FORCES_AND_RELAXATION.md`, "On GPUs and several nodes"). With
`Eigensolver: chebff` the default layout, one rank per node, shares it as well,
every rank over the GPUs of its node ("Nested sharing" below). Without nested
sharing (a CHEBDAV first solve, `PARSEC_MPI_NESTED_SHARING=off`) one rank per
node on several nodes would hold its share on the first GPU of each node
(diamond 6^3 without symmetry: 327.0 s on 2 nodes against 36.8 s on one) and
is refused with that advice, also where the detection finds no group
(`PARSEC_SINGLE_SECTOR_NODE_LAYOUT=allow` runs it as before;
`experimental/mpi_scf.py::single_sector_layout_refusal`). A spin-polarized
cell has no such sector: its channels need the abelian sectors of a group,
and one without is refused (`driver.spin_cell_group_refusal`).

A symmetric cluster with fewer sectors than nodes runs with one rank per GPU
as well: the ranks are divided into groups of consecutive ranks (a group may
span nodes), and each group shares the bases of its sectors as above, in a
communicator of its own; the commands of the SCF, the density and the forces
stay on the world communicator, and only the first rank of a group reports
the Ritz values of its sector. One rank per node keeps the node-local route of
before by default where every node has a sector, the faster one where it can
use all the nodes. With `Eigensolver: chebff` it shares fewer sectors than
nodes in such groups too (since 2026-11-20; before, the preparation stopped
with "MPI ranks must be between one and the representation count"), each rank
spreading its shares over its GPUs, and `PARSEC_MPI_NESTED_SHARING=groups`
also where groups balance more sectors better ("Nested sharing" below).
Without a layout for them (a CHEBDAV first solve, or
`PARSEC_MPI_NESTED_SHARING=off`) the run stops in its preparation with a
message that names `Eigensolver: chebff`, `--rank-per-gpu` and the most nodes
the sectors can use.

Since 2026-11-18 the sectors are placed by their cost, rows times first state
count (`PARSEC_SECTOR_PLACEMENT=size`, `experimental/mpi_scf.sector_rank_plan`
and `plan_sector_groups`): of the splits of the ranks into near-equal groups
the one whose fullest group holds the least cost per rank is taken (of those
within 10 % of it, the one with the most groups), the costliest sectors are
placed first, and the group of the root takes the lightest load. Where the
first solve divides every basis among the ranks of its group
(`Eigensolver: chebff`, as the benchmark inputs write it) a group may solve
several sectors one after another: ten sectors on sixteen ranks become two
groups of eight with five sectors each (5/8 of a basis per GPU) instead of six
pairs and four single ranks (a whole basis on one GPU); after a CHEBDAV first
solve (the default `Eigensolver`) every rank of a group holds whole bases, and
the groups keep one sector each, in the shape by count. With one rank per node every rank
takes a balanced group of sectors the same way, and the GPUs of a rank take
shares in proportion to the cost (the device pool of all its GPUs where that
lowers the fullest GPU by more than 5 %). The sectors, their counts and so the
results are those of the placement by count, up to the order of MPI sums.
Diamond of 22^3 cubes (85,184 atoms) with the default settings and
`--rank-per-gpu` on 16 A100 ran in 322.9 s with 66.4 GiB on the fullest GPU,
where the placement by count ran out of memory. One rank per node cuts the
margin of its ten nearly equal sectors on four nodes
(`PARSEC_CUPY_SECTOR_MARGIN=auto`: 1044 s, 18 steps). The full margin fits
there after all with `PARSEC_CUPY_SECTOR_MARGIN=fixed`: 264.2 s (226.0 s of
SCF, 8 iterations, 76.8 GiB at the fullest GPU of 80, close to the limit,
which is why `auto` cuts it). `PARSEC_MPI_NESTED_SHARING=groups` gives one
rank per node groups of two nodes with five sectors each, which hold the full
margin too, at twice the time of `fixed` for 1.9 GiB less at the fullest GPU:
518.6 s (478.2 s of SCF, 8 iterations, the energy of the full margin to the
last digit, 74.9 GiB). Where a margin is cut and that value would form groups,
`parsec.out` says so in a NOTE that names the three ways with these numbers.
`PARSEC_SECTOR_PLACEMENT=cyclic` keeps the placement by count of before: one
group of consecutive ranks per sector with balanced counts
(`sector_rank_groups`), or sector `s` on rank `s mod size` with one rank per
node.

Measured on A100 nodes with the placement by count (CA-LDA, first runs), a
nanodiamond of 5,589 atoms made C2 (two hydrogens moved by 0.02 Å, two
sectors): one rank per node on 2 nodes, the most it can use, 212.0 s and
59.8 GiB at the fullest GPU; groups of eight ranks on 4 nodes 166.3 s and
35.3 GiB; groups on the same 2 nodes 266.2 s and 61.4 GiB. The four sectors
of the k14 nanodiamond (16 GPUs): one rank per node 208.6 s and 59.7 GiB, groups of
four 268.9 s and 60.4 GiB. The energies agree to 2e-10 Ry.

**Nested sharing** (since 2026-11-19, `PARSEC_MPI_NESTED_SHARING=auto`, the
default; `Eigensolvers/mpi_nested_basis.py`). With one rank per node and a
CHEBFF first solve the ranks that share the basis of a sector spread their
shares over the GPUs of their nodes: the R ranks of D GPUs act as R x D ranks
of `mpi_shared_basis`, one `MPIShardGroup` per GPU on a thread of its own
(its columns, a replica of the sector operator and its filter graphs on that
GPU). The collectives of those threads are carried out by the main thread of
the rank, the only one that calls MPI, once all of them have posted the same
one: the pieces of an `Alltoallv` between two GPUs of a node as device copies,
those between nodes as `Isend`/`Irecv` of device buffers on a duplicate of the
group's communicator; an `Allreduce` sums the GPUs of a rank in their order and
then the ranks; the helpers of the small solve stay on the GPUs of the root's
node. The runner sets `MPICH_GPU_SUPPORT_ENABLED=1` for such a launch where the
MPI library has its GPU transport layer: Cray MPICH stops in `MPI_Init` when
the flag asks for one that is not linked, so since 2026-11-20 the runner looks
for `libmpi_gtl_cuda` in the map of the process once mpi4py is loaded (it is
linked where mpi4py was built with `craype-accel-nvidia80` loaded, as
`--rank-per-gpu` and hybrids need anyway) and otherwise stages the exchanges
through the host and says why in `parsec.out`;
`PARSEC_MPI_SHARED_TRANSPORT=host` stages them through the host as well
(diamond 6^3 on 2 nodes: 271.8 s of SCF instead of 43.1 s, against 327.0 s
with the shares on the first GPU of each node). Every GPU filters its
columns with CUDA graphs of the stencil-major kernels where they can record
the operator, and with the recurrence of the operator itself otherwise
(`Eigensolvers/filter_graph.PlainBlockFilter`: an operator built without the
stencil-major layout, `PARSEC_CUPY_STENCIL_MAJOR=0` or a failed build, whose
replicas take its CSR-order stencil, `distributed_filter.replica_csr`); the
groups of one GPU per rank do the same. Since 2026-11-21 such an operator runs
in both layouts; from 2026-11-20 it stopped the nested group with an error,
and before, the group of one GPU per rank and the GPUs of one rank stopped
with an `AttributeError` of the graphs.
Under `auto` this serves the one sector that all nodes share (a structure
without a point group, molecular dynamics, a fixed-atom relaxation of a cell,
`PARSEC_PERIODIC_SYMMETRY=off`), and fewer sectors than nodes, which one rank
per node cannot place otherwise: diamond 6^3 (1,728 atoms) without symmetry on
2 nodes took 42.6 s of SCF, against 327.0 s with the shares on the first GPU
of each node and 36.8 s on one node, and 36.1 s on 4 nodes; 11 iterations and
the same energy to the last digit on one, two and four nodes and with
`--rank-per-gpu`, and the forces of one relaxation step on two nodes within
4e-14 Ry/bohr of those on one. A relaxation of three steps from an atom moved
by 0.1 bohr (the projectors move with the atoms on every GPU) printed the same
energies, forces and positions on two nodes as on one. A structure this small
gains no time from more nodes (one relaxation step 36.3 s on one node, 48.5 s
on two; the three steps 76.3 and 108.3 s of SCF), only memory
(the fullest GPU 12.7 GiB on one node, 9.9 GiB on two, 7.7 GiB on four), and
one rank per GPU stays faster where it can be launched, since each of its ranks
has a network interface of its own (26.4 s on two nodes, 16.8 s on four).
Since 2026-11-20 `auto` also shares fewer sectors than nodes, which one rank
per node could not place before (the preparation stopped with "MPI ranks must
be between one and the representation count"): Si28H36 with an atom moved by
0.1 bohr (two sectors) on 3 nodes ran as one group of the three nodes over
both sectors, 20 iterations and the energy of one node within 2.3e-12 Ry
(2.6 s of SCF against 2.3 s on one node), and spin-polarized O2 in Cs (two
sectors, both channels, `PARSEC_CUPY_DISTRIBUTED_FILTER=0`) within 6e-14 Ry
of one node in the same 58 iterations. The driver still keeps a group of
before that divides among the nodes over a larger one with fewer sectors than
nodes (`MPISectorContext.divides`).
`PARSEC_MPI_NESTED_SHARING=groups` also gives one rank per node the groups of
`--rank-per-gpu` placed by size: groups of nodes where they balance the
sectors better than one node each, and a larger group of fewer sectors than
nodes where the driver keeps a smaller one that divides under `auto` (the
three weighted sectors of D2d on four nodes keep the abelian group under
`auto`). It is not the default: every rank sends its exchanges
through one network interface (GPU-aware MPI between two A100 nodes about
17 GB/s for one rank, against 94 GB/s between two GPUs of a node), so a basis
shared across nodes pays for its transposes what it saves in filter work:
the five sectors of diamond 15^3 on 4 nodes took 150.9 s of SCF as one group
of the four nodes against 48.8 s with one node per sector (the fourth node
holding two sectors on two GPUs each), the same energy to the last digit, the
fullest GPU 29.8 against 21.4 GiB. It pays where one node per sector would
cut margins (diamond 22^3 above). A run that shares sectors this way says so in
`parsec.out` after the sector placement (`Nested sharing (...)`: the groups and
how the exchanges between nodes travel); one that shares none prints as before.
`PARSEC_MPI_NESTED_SHARING=off` keeps the layout of before:
one sector shared by such ranks on the first GPU of each.

Only `Eigensolver: chebff` divides the basis of a shared sector among the
ranks of its group (`run_distributed_chebff`, a `SharedBasis`), and with it the
memory and the filter work. With `chebdav` (the input default when no
`Eigensolver` line is given) every rank of a group solves and holds the whole
sector: the results are the same, but the other ranks of the group gain
nothing, so runs with `--rank-per-gpu` or one sector on several ranks should
name `chebff`. **Fixed on 2026-11-18:** before, the density, `forces` and
`spin_forces` commands added such a whole sector once per rank of its group
(`experimental/mpi_scf.py`, `MPISectorContext.whole_basis_sectors` now lets the
first rank of the group add it once), so a `chebdav` run whose ranks shared a
sector had energies wrong by tens to hundreds of Ry: one sector on several ranks
(no point group, molecular dynamics, broken `Move_Flag`, `manual`) since
2026-10-20, and `--rank-per-gpu` with more ranks than sectors since 2026-11-15,
clusters and cells, weighted sectors or not. Runs with `chebff`, every
benchmark and example of this repository among them, were right; so were one
rank per node with at most as many ranks as sectors, single processes, hybrids
and k-point pools.

Measured for C795H300 on A100 nodes (seven structures to 0.01 Ry/bohr with
the inputs of the series above): 47 s on 4 GPUs, 35 s on 8 and 30 s on 16,
with identical trajectories; a later structure costs 2.3 s of SCF, 0.5 s of
forces and 0.26 s of rebuilding on 16 GPUs. The comparisons with Fortran
PARSEC and the other measurements are in
[FORCES_AND_RELAXATION.md](../FORCES_AND_RELAXATION.md).

### Hybrid functionals on several nodes

The same runner and launch script run a self-consistent hybrid functional
(`../README.md`, "Self-consistent hybrid functionals"), unpolarized or
spin-polarized in the symmetry sectors, single points, forces, relaxations
and molecular dynamics (`SCF/hybrid_mpi.py`). The launch script's default
`PARSEC_CUPY_DISTRIBUTED_FILTER=1` gives way to `0` for a hybrid (its
exchange operator is not held by a filter spread over devices; the runner
says so in `parsec.out`, `PARSEC_LAUNCH_DISTRIBUTED_FILTER` in the switch
table of `README.md`); a `1` set before the script is refused with a hybrid. The root runs the Fock loop of
one process; every piece of it that touches orbitals is a command `exx_*`
that all ranks execute together, and the root alone decides (stop rule,
adaptive inner criterion, outer DIIS) from scalars the ranks hand it, so a
run on several nodes takes the decisions of one node.

- Every sector basis lies on one device of its rank (the exchange term is not
  held by a basis that several devices share), and every GPU of every rank
  solves pair densities. A rank may own no sector: with more ranks than
  sectors, and in a run without point group (molecular dynamics, `manual`
  relaxations), where the sector of the identity lies on the first GPU of
  the root and the other ranks, one per node or one per GPU
  (`--rank-per-gpu`), solve the pair densities of its exchange.
- Every rank keeps the sector orbitals of its last solve. For a build of
  `W = V_x Psi` each owner broadcasts the occupied columns of its sectors
  (and the empty ones for a build of all columns), and every rank holds them
  as a replica on its least loaded device. The tiles of the build are those
  of one process (blocks of `Exx_Batch_Size` columns, each pair once),
  assigned to the GPUs of all ranks, the most expensive first, each to the
  least loaded GPU; a rank solves its tiles with the kernels of one process
  (reflection-parity classes) and sends the parts of `W` of the other ranks'
  sectors to their owners, which add them in rank order. `M = -Psi^T W`,
  its Cholesky factor and `xi_G` are formed on the owner of each sector,
  where `xi_G` stays in the sector operator; `E_x` and the band energies of
  the operator are sums over the owners' sectors that the root adds in the
  order of one process. The window of the outer DIIS keeps its copies on the
  owners; only its small matrices come to the root.
- The sector orbitals of a periodic cell at the Gamma point take the routes
  of one process instead (since 2026-11-23, `PARSEC_MPI_EXCHANGE_POOL=auto`;
  `off` keeps the tiles above): every owner broadcasts every column of its
  sectors, and every rank gathers all of them on its home device into the
  coset blocks of their half-cell translations
  (`Hamiltonian/exchange_translations.py`) or, for a channel of at least 32
  sectors, into one full-grid block, where those fit the free memory of every
  rank; the replicas go once the copy is made. Every rank holds a whole copy
  of the gathered orbitals and their `W` (2 x 8 N M / |T| bytes for the coset
  blocks, 2 x 8 N M for the full-grid block), so a channel of fewer sectors
  without translation classes keeps the tiles above, where the block paid
  nothing on the measured cells (2 to 16 sectors) and took up to 9 GiB more
  per GPU (diamond 512 atoms with a moved atom). A build below the floor of one
  process (1e9 pair-density points) runs whole on the home device of every
  rank, so every owner folds `W` into its sectors from its own copy with no
  message (the bits of one process); a larger build divides its tiles among
  the GPUs of all ranks, and the folded parts of `W` go to the owners as
  above. The occupied build keeps the gathered blocks for the completion of
  every column, which forms only the empty columns. A small build of the one
  sector of the identity runs on its owner's GPU alone.
- Orbitals travel as device arrays where Cray MPICH takes them: the runner
  sets `MPICH_GPU_SUPPORT_ENABLED=1` before `MPI_Init` for an input with a
  hybrid `Correlation_Type`; `PARSEC_MPI_EXCHANGE_TRANSPORT=host` stages
  them through the host instead (`auto`, the default, follows the variable).
  Messages are columns of at most `PARSEC_MPI_EXCHANGE_CHUNK_BYTES` (256
  MiB). Measured between two A100 nodes: broadcasts 10.6-11.7 GB/s and owner
  sums 7.3-14.7 GB/s received per rank with device arrays, 5.7 and 1.0 GB/s
  staged (`benchmarks/exchange_transport.py`).
- A spin-polarized run, hybrid or semilocal, divides the sectors of both
  channels: every command names its channel, and a rank keeps a subspace of
  each channel in each of its sectors. On the route of `PARSEC_SPIN_FLIP_SYMMETRY`
  (`late` by default since 2026-11-27: from the iteration where the two solved
  channels are images of each other within the residual; `auto` from the
  start) and an antiferromagnetic start that has a spin-flip operation the root
  sends the commands of the up channel alone and forms the down channel as
  its image (`SCF/spin_flip.py`; Cr4 on 4 ranks under `auto`: eigensolve
  1.05 -> 0.63 s, dE 3e-11 Ry; under `late` SCF 1.89 -> 1.77 s, 28 -> 35
  iterations, dE 1e-12 Ry, MnO AFM-II 64 atoms 2.97 -> 2.29 s, dE 3e-12 Ry,
  the energies of one process; a loop whose up channel ends with a fractional occupation, or
  in which a test of the spin sectors fails, runs again with both channels on
  the same ranks and sectors, H2 at 20000 K on 4 ranks with the energy of
  `off`; O2 from `+0.5 / -0.5` on 4 ranks the loops and the energy of `off`
  after the flip loop). Since 2026-11-21 spin and `occup.in` take the weighted
  sectors of a non-abelian point group on the ranks as in one process
  (`PARSEC_ORBITAL_GROUP_MPI=auto`; before, they kept the abelian group): a
  run that leaves them (a guard the abelian sectors may pass, unequal
  partners of `occup.in`) is prepared again in the abelian sectors on every
  rank (the root sends the input with the reason in the `reprepare` command,
  every rank prepares it under `abelian_orbitals` and calls `configure`
  again, and its worker loop serves the new solver), and a guard stop that
  the abelian sectors would repeat goes on to the full grid at once
  (`PARSEC_WEIGHTED_GUARD_SHORTCUT`, clusters and cells whose operations take
  no translation; k06+ on 2 nodes: the energy of one node to the printed
  digits). A run that the symmetry guard sends to
  the full grid is prepared again and finished in the process of the root,
  on the GPUs of its node, while the other ranks wait (every rank first lets the
  exchange of the sectors go); where that full grid would not fit the root's
  first GPU a semilocal run is prepared again on every rank as one sector of
  the identity that the ranks share (`PARSEC_SPIN_FALLBACK_SHARED`: the root
  sends the input with the `reprepare` command, every rank calls `configure`
  again and its worker loop serves the new solver); spin channels on the full
  grid are otherwise refused on several ranks. The forces and relaxations
  (`bfgs`, `simple`) of a spin-polarized run that keeps its sectors run on
  several ranks under `PARSEC_SPIN_SECTOR_FORCES=auto` (the `spin_forces`
  command sums the nonlocal terms of both channels; V- in diamond 3^3 on 4
  ranks: the relaxation of `main.py` to 9e-13 Ry and 1.9e-10 Ry/bohr), and
  since 2026-11-21 so do the forces and moves that use no point group:
  molecular dynamics, manual movements, `Ignore_Symmetry` and `--symmetry off`,
  the relaxations of a cell with `Move_Flag` fixing atoms (cells with
  `Use_Fortran_Routines: .false.`; the Fortran-derived routines keep
  `main.py`'s k-point driver and stay refused), and those of a
  cluster whose flags only the identity respects or under
  `PARSEC_MOVE_FLAG_SUBGROUP=off` (under the default `auto` a cluster keeps
  the sectors of the subgroup that respects the flags, as before). Both
  channels are prepared from the start as the shared sector of the identity of
  the fallback (`spin_identity_sector`), on one rank, on ranks of one GPU or
  nested over the GPUs of each node (V- 2^3 molecular dynamics: the
  trajectory of `main.py` to 5.8e-10 bohr; 1 rank, 4 ranks and 2 nodes give
  the same bits of the final energy, forces within 4.2e-13 Ry/bohr and the
  trajectory within 7e-15 bohr of each other). Like every spin-polarized run
  of the runner they also run under the `PARSEC_CUPY_DISTRIBUTED_FILTER=1` of
  `scripts/run_multi_gpu_scf.sh` since 2026-11-22 (before, the runner stopped
  within seconds under 1; one process keeps the full grid of both channels
  under 1, `driver._spin_sector_refusal`). With each of the two sectors of the
  NH2 radical in Cs filtered over two GPUs of one rank, `1` gave the bits of `0`
  (spin forces, -22.033833289371316 Ry, 7e-15 Ry from `main.py` in the sectors,
  2.7e-13 Ry and 1.2e-9 Ry/bohr from `--symmetry off`), and the same energy on
  two nodes; OH in Cs, whose guard sends it to the shared sector of the identity
  over all four GPUs, the bits of `0` and of `main.py`.
  Measured on 2 nodes against one rank:
  O2 PBE dE -2.8e-14 Ry, O2 PBE0 -3.3e-13, O2 Hartree-Fock 1.4e-14, each with
  the iterations of one node.
- Each rank counts what a build holds on its devices (its sectors' `W`, the
  new replicas of the other ranks' orbitals with the columns they had, its
  parts of their `W`, two chunks of a message of its sectors (columns it
  broadcasts, sums of `W` it receives), the tile work; `xi`, the expansions
  and the plans in the memory rules of its sectors) and makes these arrays
  before any tile or broadcast runs: a build that does not fit is refused
  with the numbers of the rank, on every rank, and the outer DIIS takes such
  a refusal as on one node. A failure on one rank inside an exchange command
  is raised on every rank before the next collective call; after a refusal
  for memory no rank keeps what the command made.
- `timing.json` holds under `per_rank[].exchange` the seconds of every
  command and phase of the exchange (replicas, tiles, sums to the owners),
  the bytes moved and the pair solves of each rank.

Measured on A100 nodes of four GPUs (2026-11-07, first runs, one rank per
node), PBE0 of the inputs of `examples/0d_nanodiamonds/fortran_comparison`
with the PBE potentials of `examples/0d_hybrid_functionals` (D2, four
sectors), against the runner with one rank on one node, which takes the path
of `main.py` (1.9e-10 Ry from it for C185H124). Exchange tiles are the wall
seconds of the pair solves of all ACE builds, the broadcasts included; the
broadcasts and the sums to the owners are their own wall seconds; peak is the
largest device of any rank.

| system | GPUs | program [s] | SCF [s] | exchange tiles [s] | broadcasts, sums [s] | peak [GiB] | E - E(4 GPUs) [Ry] |
|---|---|---|---|---|---|---|---|
| C185H124 | 4 | 33.9 | 29.8 | 15.3 | - | 5.7 | |
| | 8 | 27.8 | 23.3 | 8.4 | 0.43, 0.33 | 6.9 | -3.0e-11 |
| | 16 | 20.1 | 16.8 | 6.3 | 0.99, 0.44 | 8.9 | -1.3e-10 |
| C459H204 | 4 | 242.8 | 233.0 | 186.0 | - | 11.4 | |
| | 8 | 146.6 | 137.4 | 97.0 | 2.3, 1.3 | 17.5 | -1.3e-9 |
| | 16 | 97.1 | 88.5 | 52.7 | 3.7, 2.5 | 17.0 | -1.2e-9 |
| C795H300 | 4 | 715.4 | 699.8 | 597.0 | - | 21.5 | |
| | 8 | 413.9 | 399.3 | 313.6 | 4.2, 2.6 | 31.4 | -1.5e-10 |
| | 16 | 251.1 | 236.4 | 157.1 | 7.4, 4.9 | 32.2 | -4.6e-10 |

The rows of 8 GPUs of C459H204 are those of the code as it stands; the other
rows of 8 and 16 GPUs ran the version before, which solved a rank's tiles of
its own sectors and those of the others in two passes (the C459H204 tiles on
8 GPUs took 108.5 s that way). Every run took the SCF and outer iterations of
one node (24, 46, 54 SCF iterations); `E_x` agrees within 3e-11 Ry, the total
energies within the noise of an inner SCF that stops at 2e-4 Ry (2e-9 Ry
between 1 and 4 GPUs of one node for C459H204). The exchange scales nearly
with the GPUs (3.5x and 3.8x on 4x the GPUs for C459H204 and C795H300); the
inner SCF does not, since every sector stays on one GPU, and is a third of
the program on 16 GPUs. The broadcasts and sums are 2-12 % of the tiles
of C459H204 and C795H300 (23 % for C185H124 on 16 GPUs);
the overlap of the broadcasts with the tiles (`PARSEC_MPI_EXCHANGE_OVERLAP`)
gains about 1 % (C459H204 on 8 GPUs: 146.6 s, 147.3 s without). Each rank
holds replicas of the other ranks' occupied orbitals during a build, so the
peak grows with the node count (C795H300: 21.5, 31.4, 32.2 GiB).

The same comparison for the other routes, 2 nodes against one rank:
C185H124 HSE06 dE -2.9e-11 Ry (SCF 37.9 -> 27.9 s); O2 PBE0 spin-polarized
(D2h, 8 sectors) dE -3.3e-13, 72 iterations; O2 Hartree-Fock spin-polarized
and CO Hartree-Fock with two DIIS extrapolations each, dE 1.4e-14 and
1.8e-13 with the same extrapolations; two BFGS moves of C185H124 PBE0 with
the forces of every structure, energies within 6.7e-10 Ry, forces within
1.2e-11 Ry/bohr; three steps of molecular dynamics of H2O PBE0 (one sector,
the second rank owning none), the trajectory of one node to the last bit;
an oxygen atom PBE0 whose start sends it to the full grid, `main.py`'s
result to the last bit.

### Periodic cells at the Gamma point on several nodes

The same runner and launch script run the SCF of a bulk periodic cell
(`Boundary_Conditions: bulk`) at the Gamma point: real orbitals, an
orthorhombic cell, a native LDA or GGA (`ca`, `pbe` and the other
functionals of `V_xc/device_xc.py`), unpolarized or, since 2026-11-19 and
for single points, collinear spin (`PARSEC_GAMMA_SPIN_SECTORS`: both
channels in the abelian sectors of the cell, since 2026-11-21 in the weighted
sectors of a non-abelian point group, `PARSEC_ORBITAL_GROUP_MPI`, the spin
commands of a cluster;
V- in diamond 5^3 on 16 A100 with one rank per GPU: SCF 3.1 s against 10.6 s
of the k-point pools). The driver looks for the point group of
the cell about its origin (`PARSEC_PERIODIC_SYMMETRY=auto`, since 2026-11-16):
the Cartesian signed permutations that map the atoms modulo the lattice and the
periodic grid onto themselves (the row maps wrap around the cell); since
2026-11-18 also about a symmetric site off the origin, where the group about
the origin is the identity alone, and on grids of a different step on each
axis, since 2026-11-19 about a defect off the origin of a large cell
(`PARSEC_PERIODIC_DEFECT_CENTRE`) (README "Point groups of periodic cells"). Where it
finds one, the orbitals take its sectors as a cluster's do, with the weighted
sectors of a larger subgroup where they solve less (Td of diamond about an
atom: D2d, 1/16 of the grid times the states; Oh of rocksalt: D4h, 1/32), and
the ranks divide the sectors as for a cluster (above). A cell that repeats a
smaller one adds the translations by half the cell to that group
(`PARSEC_PERIODIC_TRANSLATIONS=auto`; diamond supercells: 96 or 192 operations,
5 or 10 sectors of a subgroup of 16 or 32; README "Translations by half the
cell"). `PARSEC_ORBITAL_IRREPS=split` (opt-in; the default `auto` takes the
units of `once` only for a large cluster on one GPU) solves the 192 operations
of an even diamond cube in 20 units of their irreducible representations
instead, each representation once (64,000 atoms on 16 A100: SCF 208.7 ->
170.0 and 175.9 s in two runs, the peak 1.4 % higher, 46.0 -> 46.6 GiB; README
"Units of the irreducible representations"), 16 of them on the orbits of
subgroups of 64 or 192 operations with the partner rows of
`PARSEC_ORBITAL_IRREP_ROWS=partner` (its default since 2026-11-22;
eigensolves of the SCF 200.2 s off, 163.8 s on sector rows, 115.8 s on
partner rows, at 46.0, 46.6 and 32.1 GiB on the fullest GPU; README "Partner
rows"). Without
one, or with `PARSEC_PERIODIC_SYMMETRY=off`, the cell is one sector of the
identity (every grid point an orbit, `AxisReflectionReduction.identity`), the
sector of a molecular dynamics run: on several nodes one rank per GPU shares
its orbitals (molecular dynamics of a cell on several nodes needs
`--rank-per-gpu`, or `Eigensolver: chebff`, with which one rank per node shares
them over its GPUs; otherwise one rank per node there is refused, since
2026-11-19 for every run of one sector, whose share of each rank would lie on
the first GPU of its node: `PARSEC_SINGLE_SECTOR_NODE_LAYOUT`; a
spin-polarized cell has no such sector, its channels need the abelian sectors
of a group, and one without is refused, before the preparation under
`PARSEC_PERIODIC_SYMMETRY=off` and right after the detection otherwise)
(`Eigensolvers/mpi_shared_basis.py`, `Eigensolvers/mpi_nested_basis.py`), on one node one rank shares them among
the GPUs of its node (`Eigensolvers/distributed_state.py`) or one rank per
GPU does. Inside the allocation of `N` nodes with four GPUs each:

```bash
scripts/run_multi_gpu_scf.sh --nodes N --rank-per-gpu bulk/parsec.in NEW_DIRECTORY
```

which starts `4 N` ranks of `benchmarks/mpi_full_scf.py`, each seeing its GPU
(`--devices 0`). Every rank filters its columns of the orbitals with the
stencil and the projectors of the whole cell (wrap-around rows of the
periodic Laplacian, projectors with their lattice images); the Ritz step
moves them to row blocks and back (three `Alltoallv` per step, GPU-aware MPI)
and the root solves the small eigenproblem on its GPU. The root alone holds
the SCF loop: the periodic Hartree solve (`Hartree/periodic_device.py`, the
finite-difference equation by the FFT of its stencil symbol, or the CG with
`PARSEC_PERIODIC_HARTREE_METHOD=cg`, or `Calc_Hartree_G`, on its GPU), the XC functional on
its GPU, the local ionic potential (on its GPU unless
`PARSEC_PERIODIC_SETUP_DEVICE=off`), densities and Ewald terms of the
reference preparation, and the mixer. The other ranks build the grid, the
Laplacian and the projectors only (`driver._prepare_periodic_orbital_operators`,
the same arrays element for element). The ranks compare the lattice vectors,
the settings of the grid and the prepared grid (point counts, step, shift)
before the SCF. `timing.json` has `result.domain` and `result.hartree_boundary`
null for a cell and a note that says so.

With k-points `parsec_python/main.py --mpi` runs the cell: its ranks form
pools of k-points, and since 2026-11-16 the k-points of a scalar SCF on a large
bulk orthorhombic cell are split into the sectors of their little groups
(`PARSEC_KPOINT_SECTORS=auto`, `SCF/kpoint_sectors.py`; README "The sectors of
a k-point"), which become the tasks of the pools, planned by their sizes
(`PARSEC_KPOINT_POOL_ASSIGN`; diamond 7 x 7 x 7 cubes, 2 x 2 x 2 mesh, 16 A100:
87.7 s and 33.6 GiB per GPU instead of 586.1 s and 54.1 GiB; 9 x 9 x 9 cubes,
5,832 atoms, in 477.1 s with eight pools of two ranks).

What does not run there is refused by name before any rank prepares
(`driver.periodic_sector_refusal`, `_refuse_unsupported_periodic` of the
runner): k-points beyond Gamma (`parsec_python/main.py --mpi`, whose ranks
take the k-points; since 2026-11-19 the single point of a mesh of one or two
points per axis that `PARSEC_KPOINT_SUPERCELL=auto` takes runs here as the
Gamma point of its supercell, by the rule of the command line without its
GPU count, README "The kinetic term of a k-point"; `timing.json` then holds
the energies and electrons of the input cell in `energies_ry` and
`electron_count`, the supercell's in `kpoint_mesh_supercell`), spin,
spin-orbit and non-collinear runs, hybrids,
meta-GGAs, libxc functionals, oblique cells, wires and slabs, LDA+U, the TS
correction, the band structure and `nscf` runs (all `parsec_python/main.py`,
on its own routes: the band structure of a Gamma cell keeps the sectors of its
SCF there, `PARSEC_PERIODIC_SECTOR_BANDS`), the forces and moves of the
Fortran-derived routines and of a k-point supercell
(`PARSEC_KPOINT_SUPERCELL=on`), and Fortran's general grid
(`Use_Fortran_Routines` with sides of different steps).

Since 2026-11-18 the runner computes the forces (`Skip_Force: false`) and runs
the `bfgs`/`simple` relaxations of a cell in the sectors of its point group,
by the rule of the command line (`PARSEC_PERIODIC_SECTOR_FORCES`, README; the
same line in `parsec.out`): every rank enters the periodic force scope before
it prepares, sums the nonlocal force rows of its sectors over the projectors of
one atom per orbit, and the ranks compare the shape and a digest of the
projector labels before the sum (a mismatch stops every rank); the root adds
the Ewald and local terms and averages the total over the full group of the
sectors; every rank moves the projectors of its sectors (`geometry`, the
projectors alone on ranks without the ionic potential). A `Move_Flag` fixing
atoms keeps the sectors of its subgroup (`PARSEC_MOVE_FLAG_SUBGROUP=auto`).
Molecular dynamics and manual movements (which `main.py`, and since 2026-11-22 the
runner on the layouts below, keep in the sectors of the group their structures keep
under `PARSEC_MOVING_SECTORS=auto`, a structure that leaves the group prepared again
on every rank), a `Move_Flag`
fixing atoms under `PARSEC_MOVE_FLAG_SUBGROUP=off` (or on the Fortran-derived
routines, which `main.py` keeps in the sectors of their subgroup under
`PARSEC_MOVING_SECTORS=auto` above the floor of the sectors and with 4
operations or more) and `PARSEC_PERIODIC_SECTOR_FORCES=off`
run as one sector of the identity (one rank, `--rank-per-gpu`, or one rank per
node with `Eigensolver: chebff`). Under
`--serial-control` (one process) a small cell's SCF alone takes the size floor
of `PARSEC_PERIODIC_SECTOR_FLOOR` (the full grid below 2^24 grid points x
states; a spin-polarized cell only under an integer
`PARSEC_PERIODIC_SPIN_SECTOR_FLOOR`), while its forces and relaxations in sectors keep them (since
2026-11-19, `prepare_single_point(sector_forces=True)`, as on `main.py`).
`timing.json` records the device memory after each force call
(`memory_observations`, `forces_<n>`). Inputs whose species use `Cubic_Spline`
(`make_diamond.py`) put the forces of a Gamma cell on the Fortran-derived
routines by default; since 2026-11-19 their single-point forces and optimizer
relaxations take the sectors as well (`PARSEC_FORTRAN_SECTOR_FORCES=auto`, the
force terms of those routines, the nonlocal rows summed by the ranks as above);
their other moving runs, their `Restart_Run` (this runner reads no
`parsec.dat`), their spin-polarized cells and everything of theirs under `off`
stay with `main.py`, and the refusal names which. Measured on
A100 (2026-11-18): displaced Si8 and Si 2 x 2 x 2, two BFGS moves on 1 x 1, 1 x 4
and 2 x 1 ranks, the trajectory of `main.py` within 1e-13 bohr and the full
grid within 5e-9 bohr; diamond 6^3 with bonds displaced, sectors against one
sector of the identity on four nodes within 1.4e-8 Ry/bohr; one relaxation step
of perfect diamond cubes on 16 A100 (one rank per node): 6^3 9.6 s, 10^3 14.6 s,
20^3 (64,000 atoms) 164.7 s (SCF 118.5 s, forces 14.8 s, 50.6 GiB on the fullest
GPU), 22^3 (85,184 atoms, `PARSEC_CUPY_SECTOR_MARGIN=fixed`,
`PARSEC_CUPY_FORCE_PREFETCH=off`) 304.1 s at 79.1 GiB. A single process takes the sectors of the point
group of the cell where it has one; one sector of the identity with
`PARSEC_CUPY_SINGLE_SECTOR=on`, whose basis the GPUs of the process share
after a CHEBFF first solve, as the runner's GPUs of one rank do
(`PARSEC_CUPY_SECTOR_PLACEMENT=size`; under `cyclic` it stays on the first
GPU); otherwise a cell keeps the full grid of one GPU, as before.

Measured on A100 nodes (2026-11-08, bulk diamond `examples/3d_diamond_benchmark`,
18 points per cubic edge, PBE, the eigensolver and mixing of the nanodiamond
series, launch settings of the script; `run_mpi_case.py` makes the input on
every rank and runs the runner, `summarize_timing.py` reads `timing.json`):

- The ranks give the energies of one rank on one GPU, the same route: 2 x 2 x 2
  cells (64 atoms) -729.4306335707903 Ry on one GPU, within 2.8e-12 Ry on 4 ranks of
  one node and 2.9e-12 on 16 ranks of four nodes; 3 x 3 x 3 (216 atoms) within
  3e-12 on 16 ranks and 9e-12 on one rank with four GPUs; the same 23 and 55 SCF
  steps everywhere.
- Against the full grid of one GPU (`main.py`): the first SCF step is the same,
  the later ones differ by a few 1e-4 Ry at these eigensolver settings, which
  leave the SCF of a bulk cell limited by the eigensolver (its energy still
  falls by mRy per step where the SRE criterion stops it). Converged further
  (`Convergence_Criterion: 1e-6 Ry`) the two agree within 7e-8 Ry at 64 atoms;
  at 216 atoms (Chebyshev degree 40, a buffer of 44 states) within 6e-6 Ry at the
  last step of the full grid, the gap shrinking as the energy converges.
- With PARSEC's former lower bound of the later filters (`Smart_Subspace` off,
  the measurements of this paragraph and the next two up to the memory rule of
  three shares) the overlap of the filtered basis of a bulk cell exceeded the
  condition limit of the generalized Ritz step (1e8) by the second SCF step: the
  filter interval left the occupied states, tens of Ry below it, amplified by
  factors that differ by orders of magnitude. The sector then took the shifted
  Cholesky QR of `MPIShardGroup.orthonormal_ritz` from then on (one GPU does the
  same on its own fallback), whose factorizations run on the root's GPU: a later
  SCF step of 1,728 atoms (3,468 states) on 16 GPUs took 10.0 s with the former
  host factorizations and 2.4 s with these. With the smart bound, the default of
  bulk cells, no step of 1,728, 2,744 and 4,096 atoms fell back.
- Later SCF steps on 16 GPUs: 0.5 s (512 atoms), 2.9 s (1,728 atoms, 1.26 M
  points), 7.7 s (2,744 atoms, 2.0 M points, 5,494 states) and 21 s (4,096
  atoms, 2.99 M points, 8,204 states; of a pass of the Ritz step 2.5 s to the
  rows and 1.1 s back, 2.9 s of Gram products, 2.7 s for the small problem on
  the root, 1.3 s of rotation, besides 1.5 s of filter and the Cholesky QR
  passes; 0.6 s Hartree). The first eigensolve of 4,096 atoms took 35 s. The
  preparation is that of the root's reference system on the host: 13.5 s, 50 s,
  106 s and 304 s (at 4,096 atoms the Ewald ion-ion energy 202 s, the local
  ionic potential 42 s, the projectors 30 s, the starting density 18 s); the
  other ranks build their operators in a ninth of that and wait.
- Memory per GPU: the arrays of a rank hold at most about three times its
  share of the orbitals (`8 N m / ranks` bytes) and 2 GiB of exchange buffers
  (the filtered columns, `H` times them and the rows of the Ritz step), the
  root a few `m x m` matrices more (`PARSEC_DEVICE_LIVE_PEAK=1` of the runner
  records it): 8.4 GiB (root 8.9) at 1,728 atoms, 37.5 GiB (root 42.5) at 4,096
  atoms, of which CuPy's pool held up to 11.2 and 51.3 GiB (nvidia-smi). By that
  rule bulk diamond fits 16 A100 of 80 GB up to 8 x 8 x 8 cubic cells; 9 x 9 x 9
  (5,832 atoms, 11,670 states) would take about 76 GiB per rank and 86 on the
  root, which needs a Ritz step that holds two shares (the rows of `H X` formed
  and projected a round of columns at a time) or more ranks. Host memory: 6.7
  GiB on the root and 4.7 on the other ranks at 4,096 atoms.
- Since 2026-11-15 the default of every shared basis (cells and clusters) is
  the block route (`PARSEC_MPI_SHARED_RITZ=block`, `MPIShardGroup._ritz_one_block`):
  each rank's row block lies in the allocation of its columns, which
  `random_basis` pads by the round or two that uneven widths need. The rounds
  to rows run in decreasing order (H applied to the columns of a round, the
  columns sent to rows that land where columns of that round and later rounds
  lay, H times them sent to a round buffer and projected as they arrive), the
  rows are rotated in place a tile at a time and go back in increasing rounds;
  the QR fallback moves in place too. The send, receive and H buffers, the
  summed pair and the broadcast matrices are one allocation each for the run:
  GPU-aware MPI keeps CUDA IPC handles of the device buffers it moved (Cray
  MPICH, `MPICH_GPU_IPC_CACHE_MAX_SIZE` = 50), and buffers freed under an open
  handle stay resident, which with new buffers in every round ran 5,832 atoms
  out of memory with 29 GiB of arrays on the device. Measured on 16 A100 (bulk
  diamond): 4,096 atoms 35.3 -> 23.8 GiB on the fullest GPU, 137.8 -> 137.3 s
  (same nodes); 5,832 atoms 67.8 -> 40.4 GiB, 306.3 -> 312.0 s; the energies
  within 1e-11 Ry of `rounds`, whose Ritz values the block route reproduces
  bit for bit (the rotated vectors differ by round-off). A cluster of 7,120
  electrons without symmetry on 16 ranks: 36.6 -> 18.8 GiB against `rows`.
  The device small solve mirrors the summed pair in place, forms the
  whitening in it (both triangular solves in place, the transposed copy
  between them a transposition in place) and releases its intermediates; the
  eigensolve runs on the rank after the condition helper, in the memory of
  that rank's summed pair, and the helper estimates on its own summed overlap
  (`PARSEC_MPI_SHARED_EIGH_HELPER`, the same bits). 8,000 atoms (16,006
  states) then hold 60.5 GiB of arrays at the fullest GPU instead of 70.1
  (the root held the eigensolver's copy and work, the whitened matrix of the
  previous step and the Cholesky factor beside its share). The planner
  counts the block route as one share, the buffers and eleven `m x m` arrays
  (it counted four shares, which sent 5,832 atoms to the direct allocator);
  with the pool it then keeps, same nodes against the head before: 4,096
  atoms 23.5 -> 21.5 GiB, 136.8 -> 136.7 s; 5,832 atoms 40.4 -> 38.3 GiB,
  306.9 -> 302.7 s (the direct allocator: 35.3 GiB, 306.6 s); 8,000 atoms
  71.6 -> 68.1 GiB, 657.9 -> 651.5 s; the energies identical.
  These figures come from `PARSEC_MEMORY_CENSUS=<folder>`
  (`benchmarks/memory_census.py`, a diagnostic, off by default): it wraps the
  CuPy allocator in force (the pool, or direct allocation after
  `set_allocator(None)`), counts the arrays of every thread on every device and
  writes per process, at the exit, every 30 s and when an allocation fails,
  the largest total of each device with the arrays that made it, grouped by
  where they were allocated, and the resident host memory.
- The rounds Ritz step was the default of a cell before (`PARSEC_MPI_SHARED_RITZ=rounds`;
  `rows` the default of clusters; `MPIShardGroup._ritz_in_rounds`). It keeps the row block of the
  filtered basis and the columns, forms `H X` a round of exchange columns at a
  time, projects each round as it arrives and sends the rotated rows back in
  the same rounds; the overlap and the projection are the lower triangles of
  blocks of round order (fewer Gram products than the full overlap of the two
  row blocks). The condition number of the small problem, a symmetric spectrum
  that took as long as its eigensolve (cuSOLVER on an A100: 0.95 and 1.03 s at
  8,204 states, 2.31 and 2.58 s at 11,670), is estimated on rank 1 while the
  root factors and solves (`PARSEC_CUPY_RITZ_CONDITION_HELPER=off` keeps it on
  the root): the same coefficients bit for bit, also for clusters (C459H204 on
  4 ranks, 49 SCF steps, every energy the same bits). With the smart bound,
  4,096 atoms on 16 A100 (Max_Iter 6): a later SCF step 11.0 s with the two row
  blocks, 9.9 s in rounds, 8.9 s in rounds with the condition number on rank 1
  (per pass 1.0 s filter, 1.7 s to the rows, 1.5 s Gram products, 1.4 s small
  problem, 1.45 s rotation, 0.9 s back); arrays at most 27.1 GiB per rank and
  30.6 on the root, where the two row blocks held 36.6 and 42.0 (nvidia-smi
  29.8 and 36.2 GB, against 41.7 and 51.3). The first SCF steps agree with the
  two row blocks within 8e-7 Ry (6e-8 at the first, an SCF of -46,710 Ry far
  from converged); converged SCFs of 216 and 512 atoms on 4 ranks end within
  2e-12 and 2e-11 Ry of them in the same steps, C459H204 within 1.2e-10 Ry.
- 9 x 9 x 9 cubic cells (5,832 atoms, 4.25 M points, 11,670 states) fit 16 A100
  in rounds: arrays at most 51.6 GiB per rank (54.7 on rank 1, which estimates
  the condition number, 61.2 on the root), nvidia-smi 57 to 61 GB (root 71.5);
  preparation 60 s, first eigensolve 68 s, later SCF steps 20.6 s (per pass
  3.1 s filter, 3.5 s to the rows, 4.3 s Gram products, 3.8 s small problem,
  3.9 s rotation, 1.7 s back; 1.0 s Hartree). The rule that decides whether the
  sector states keep CuPy's pool (`PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR` and
  `PARSEC_CUPY_SECTOR_STATE_STORAGE`, `auto`) counts a shared basis in rounds as
  two shares, three exchange buffers and the summed `m x m` pair (55.0 GB a rank
  here); counted as four shares it chose the direct allocator, under which the
  first Ritz step ran out of memory on most ranks. An error that stops some
  ranks inside a step of the shared basis, while the others wait in an
  exchange, now ends the job with `FULL_SCF_FAILED` and its traceback
  (`mpi_shared_basis.set_failure_handler`, installed by the runner); before, the
  job waited until its time limit.

## Correctness and memory

Filtering is FP64 unless `PARSEC_CUPY_MIXED_FILTER` asks for the FP32 later
filter; `off`, as in the example, is the default. Run the
same input with one and multiple GPUs, checking convergence, final total
energy, density, electron count and occupations. Compare identical physical
settings: geometry, pseudopotentials, functional, grid, domain, states,
temperature and SCF tolerance. Degenerate eigenvectors can differ by rotations;
density and total energy are the meaningful invariants.

The domain of an input without `Boundary_Sphere_Radius` is chosen by the
default rule of the parser from the input and the pseudopotential files
alone, so it is the same on any number of devices and ranks; the
`PARSEC_HARTREE_*` switches of a launcher change the boundary of a run and
not its sphere. The MPI runner compares the radius and the Hartree tolerance
every rank resolved before any of them prepares and stops where they differ.
To compare a run with one made from an input that holds a radius, copy the
two lines `parsec.out` prints (`Boundary_Sphere_Radius` and
`Hartree_Boundary_Tolerance`): the radius alone leaves the fixed tolerance
of `1e-3 Ry` and, from 6,400 electrons up, a lower multipole order. The
root estimates after the SCF what the sphere adds to the energy and which
radius would meet the tolerance, on the host and inside the reported time
(0.3 to 1.2 s for 39,368 electrons on a workstation host);
`PARSEC_DOMAIN_REPORT=0` leaves that out for a run that is timed against one
of an earlier tree, without touching its results. The estimates of the
omitted potential that the search for that radius asks for, which were most
of those seconds, are made by a host thread of the root while the SCF runs
(`PARSEC_DOMAIN_REPORT_THREAD`, on by default; `0` makes them after the SCF,
as before): the thread works with NumPy on host arrays of its own, calls
nothing on a device, and is ended and joined before the root reports. These
switches and the
others added with them, with their defaults, the values that restore the
former behaviour and what first runs on A100 nodes gave for each, are in one
table in `README.md`.

From an allocated two-GPU node:

```bash
PYTHONPATH=src python -m unittest parsec_python.acceleration.tests.test_multi_gpu -v
```

GPU-specific tests skip if fewer than two usable devices are available. A skip
does not establish that multi-GPU execution works. The tests cover source-device
density reduction of non-contiguous views, exact blocked orbital export,
unequal-sector scheduling, and cleanup on errors.

Each device retains its sector states and operator metadata. Concurrent sectors
on the same device can multiply temporary workspace, so the default scheduler
serializes them on that device. Explicit `PARSEC_CUPY_SECTOR_SCHEDULER=streams`
remains a profiling option. Density reduction transfers grid-length vectors,
not grid-by-state orbital blocks. Host wavefunction export avoids a full GPU
gather but cannot eliminate the final host matrix's memory requirement.

In a process with several devices the sectors that one of them solves one
after another have a CUDA stream each, and CuPy's memory pool keeps one free
list per stream: the Ritz buffer that a sector gave back (1 to 4 GiB then, 2
at most since) could
not serve the next sector, which took another, and both stayed until the
density step emptied the pool. With
two A100 for four sectors the sampled peak stood two such buffers above the
memory between steps (2.08 GiB for 3,480 electrons, 5.08 GiB for 10,456)
where four devices show one (1.04 and 2.55 GiB). A finished sector therefore
returns the unused pool blocks of its stream to the device, where the device
solves several sectors in turn on streams of their own
(`PARSEC_CUPY_SECTOR_POOL_RELEASE=1`, the default; `0` leaves them to the
density step, as before). It does so where the vectors of the sectors of
the process together reach `PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES` (512
MiB), the bytes from which the density step empties the pool: the blocks
would go back in the same SCF step anyway, and below that size they stay, so
that nothing is allocated again that the density step would have left in the
pool. That holds with the states on their devices. With the states spilled
to the host (`PARSEC_CUPY_SECTOR_STATE_STORAGE`) the density step empties no
device pool: there the release returns blocks that stayed cached before, so
that the device holds the blocks of one sector at a time, and every sector
takes its vectors and workspace from the driver again in each step. So it
does under the direct allocator, which a device that cannot hold the states
of its sectors is given together with the spill where both settings are
`auto` (below); the added allocations are those of a spill beside a pool
that still allocates (storage `host` on a device that can hold them, or
`PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR=pool` on one that cannot). No
arithmetic changes. `sector_pool_release` in the rank records of
`benchmarks/mpi_full_scf.py` counts the releases and the bytes per device.
On A100 nodes the release has run on two devices since, beside runs with
`PARSEC_CUPY_SECTOR_POOL_RELEASE=0` (3,480, 5,264 and 10,456 electrons;
`sector_pool_release` of a rank counts the releases); their peaks are not
given here. On one laptop GPU, with the four
sectors of a 424-electron cluster (164,882 rows, 403 MiB of vectors) given a
stream each and `PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES` lowered to 256 MiB,
so that the density step empties the pool as for a large system, the largest
reservation of the pool fell from 1,233 to 904 MiB (896 MiB with all four on
the default stream) with the same energies to the last bit and the same 418
blocks taken from the driver; at the default limit this cluster releases
nothing. With its states spilled to the host the largest reservation fell
from 1,425 to 794 MiB and the pool took 476 blocks from the driver in place
of 60. The blocks were cached, not needed: the pool returns them by itself
when an allocation fails, so the sampled peak falls and no larger system
fits.

On multiple devices, the next solve consumes the preceding global state's
sector-array snapshot; each sector solver still owns its exact restart state.
This releases obsolete matrices as sectors advance instead of pinning them
until all devices finish. The 1625-atom example then converged on two A40s
(46068 MiB CUDA-visible per device) with FP64, matching the one-A100 density
to relative L2 error below 1e-9.
The single-device lifetime is unchanged because early release did not show a
speed benefit there. Near-capacity success is input-dependent, not a blanket
guarantee that every problem fitting in the sum of device memories will run.

`PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES` controls an existing large-case cache
release policy. Raising it retains free workspace and may save allocations,
but increases cached GPU memory. Treat it as a measured tuning parameter, not
an unconditional recommendation.

Where the states of the sectors are kept between SCF steps, and which
allocator serves them, is set by `PARSEC_CUPY_SECTOR_STATE_STORAGE` (`device`,
`host` or `auto`) and `PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR` (`pool`, `direct`
or `auto`). A named value is taken as it is. `auto`, the default of both,
keeps the states on their devices and CuPy's pool unless the sectors of some
device cannot fit it; then the states are spilled to the host after every
solve and allocations bypass the pool. What is held against the memory of a
device, against `PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION` of it (0.974 by
default, see below), is a count of what its Ritz steps need: the vectors of
every sector whose basis lies on it and one slab buffer, that of its largest
sector, since its sectors are solved in turn; for a basis that the devices
of a group share, the blocks that the sharing rule counts on each of them.
Operators, graph buffers, small matrices and the CUDA context are left out,
and no memory in use is read: the count follows from the sizes and the
devices, so two launches of one calculation decide alike. For a basis on one
device it is a lower limit of what the device must hold. For a shared basis
it is not: the sharing rule counts a workspace for slabs as wide as their
budget allows, and the slabs that are cut can be narrower. It also counts
the most that an exchange buffer can take which follows a slab, where no
chunk size is named: up to 128 MiB above the chunk of 1 GiB on four devices,
from 10.7 GiB of basis and all of it from 12 GiB
(`PARSEC_CUPY_EXCHANGE_CHUNK_BYTES` in `README.md`). Since 2026-10-22 the
pieces between the devices go as pitched copies by default, which take no
buffer, and the rule counts none: up to 1.125 GiB less per device (about
1 GiB for the large sectors), with the
same decisions for every case of the measured series
(`PARSEC_CUPY_EXCHANGE_STRIDED=0` counts the buffer with the exchange that
takes it). The figures that follow are counts with the buffer. The devices
of 10,456 electrons on 16 GPUs counted 9,945 MiB each with the chunk of 1 GiB
that they had (10,073 MiB where none is named) and sampled as little as
10,005 MiB, 426 of them the CUDA context: 366 MiB less than the count
outside the context. So it was, by that or less, on 61 of the 208 devices
with shared blocks in the first runs of one series, all from 14,680
electrons down, while from 19,392 electrons up they sampled 0.5 to 5.0 GiB
more than the count and the context. For 19,392 electrons on four A100 the
count is 54.0 of the 79.25 GiB of a device (a run peaked at 56.8 GiB),
for 14,680 on two 73.5 and for 10,456 on one 77.4, which is above that share
of the device: they are spilled, and so are the four sectors of 14,680
electrons on one device, which count 145 GiB. Those are the counts with the
buffer of at most 2 GiB that a sector on one device takes
(`PARSEC_CUPY_STREAMING_RITZ_LIMIT_BYTES`, `README.md`); with the buffer of
at most 4 GiB that it took before they were 56.0, 75.5 and 77.7 GiB, and the
first of those runs peaked at 58.8 GiB. 14,680 electrons on two
devices are the fullest device that has run: a first run on the code before
this rule, with both values named, took 239.4 s and peaked at 77.5 and 78.3
GiB (79,333 and 80,157 MiB), 0.97 GiB below the device, with the total
energy of the run on four devices to the last bit; with the buffer of 2 GiB
it peaked at 75.5 and 76.3 GiB (77,285 and 78,109 MiB). A run that fits with
`device` and `pool` named therefore takes that route without naming them,
with the same two report lines (`orbital_sector_state_storage`,
`orbital_memory_allocator`); the runner records both for every rank, with
the bytes counted (`sector_state_fit_bytes`). The measured runs (except
those said below to name neither) name both values and may go on doing so;
`scripts/run_multi_gpu_scf.sh` names neither.

The rule before this one spilled and left the pool as soon as the vectors of
a device, the whole basis of a shared sector counted on its owner, reached
half of its memory. It dates from two or three arrays per sector. In a first
run on an A100 node with neither value named, 19,392 electrons on four
devices (52.0 GiB of vectors each) stopped with an out-of-memory error of
the root's solve command 81 s after their start, which is where the first
eigensolve ends (7.9 s of set-up and 69.7 s in the run with both named,
which took 184.1 s and 58.8 GiB). The stop had been derived from the code
beforehand: the download of a spill first made a second copy of the basis
on its device (`cupy.asnumpy` of a Fortran-ordered array, measured with CuPy
14.0.1 on a laptop GPU), so as it was written the spill could not move a
basis above half of a device at all. By the same rule the ranks of 8- and
16-GPU runs from 19,392 electrons up would have left the pool for a basis
that no spill moves: the report of 29,576 electrons on 8 GPUs counts 122 GB
on a device of 85. Naming `PARSEC_CUPY_DIRECT_ALLOCATOR_FRACTION` selects
that rule again, with the fraction it names; `0.5` gives the former
decisions and report lines.

The count leaves out what else a device holds (56.8 GiB were sampled where
it gives 54.0), so it is held against a share of the device and not all of
it: `PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION`, 0.974 by default; `1` holds it
against all of the device. The share was 0.978 while the buffer of a sector
on one device took up to 4 GiB. In the first runs on A100 nodes with that
buffer every device
that held a basis of its own sampled at least 1.026 times its count: 39
devices of 15 runs with 3.2 to 75.5 GiB counted, the least of them the
device without the Hartree arrays in that run of 14,680 electrons on two
(77.5 GiB sampled, 75.5 counted), and from 50 GiB counted up the peak lay
1.8 to 2.8 GiB above the count. At 0.978 a device was therefore taken as too
small only where that ratio put its peak above its memory, 1.74 GiB below
a device of 79.25 GiB. That run of 14,680 electrons, at
0.953 of its devices, kept its states. 10,456 electrons on one A100 counted
77.7 GiB, 0.981 of the device, and were spilled, as the former rule spilled
them: by that ratio they would peak at 79.8 GiB or more, and held against
all of the device they were told that they fit and were expected to stop for
memory, as with `device` named. Both have run since (below): the first
ended by the spill and the second stopped. A sampled peak includes
blocks that the pool only caches and returns when an allocation fails, so a
run can need less than it sampled: between 0.953 and 0.981 of a device no
run existed, and where in that band the share lay was a choice.

With the buffer of at most 2 GiB the count of a device and its peak fall
together. The run of 14,680 electrons on two devices, with the budget set to
2 GiB beside the default of then in one allocation, peaked 2,048 MiB lower on
both devices where 2 GiB less are counted (73.5 GiB): 75.5 and 76.3 GiB
sampled, 1.027 and 1.038 times the count, and 2.0 and 2.8 GiB above it as
before. That run is now at 0.927 of its devices. 10,456 electrons on one
A100 count 77.4 GiB with the smaller buffer, 0.976 of the device: below the
former share, which would keep their states on the device. Nothing says that
they fit there. They stopped for memory with a buffer 0.36 GiB larger, and
the same four sectors in the smaller sphere of the default rule ran on one
device 2.5 GiB above their count (71.3 GiB counted, 73.8 sampled, 71.5 held
between the steps), which would be 79.9 GiB here. The share is therefore
0.974, the reciprocal of 1.027: a device is still taken as too small only
where the least ratio that was measured puts its peak above its memory,
2.06 GiB below a device of 79.25 GiB, and those sectors are spilled as they
were. A first run of those sectors on one A100 with neither value named and
`0.978` beside them has decided the share since: the rule kept their states
on the device, and the first solve stopped for memory (an allocation of
2,147,475,456 bytes failed with 81,874,197,504 allocated). With 0.974 the
same launch spilled them and completed (below), so the share stays 0.974.
Between 0.927 of a device, the fullest that kept its states, and 0.976,
which did not fit, no run exists. With that buffer a device of 79.25 GiB
keeps the states of sectors of 32 GiB and more up to 75.2 GiB of them,
where it kept them up to 73.5: no layout of the measured series lies
between. A device
whose count lies between 0.974 and 0.978 of it with sectors of up to 16 GiB,
whose buffer is what it was, kept its states and spills them now: none has
run, and the least ratio that was measured puts its peak above its memory.
`PARSEC_CUPY_STREAMING_RITZ_LIMIT_BYTES=4294967296` with
`PARSEC_CUPY_SECTOR_STATE_AUTO_FRACTION=0.978` gives the former count and
the former decisions.
A basis that the devices of a group share is counted as the rule that shares
it counts it, which holds it to
`PARSEC_CUPY_DISTRIBUTED_STATE_AUTO_FRACTION` of a device (0.85): this share
decides nothing for it unless that one is raised above it or the sharing is
forced. For every first run of that series on A100 nodes, 3,480 to
39,368 electrons on 1 to 16 GPUs, the count lies below the sampled peak of
the fullest device, 0.5 to 5.5 GiB below and at 0.90 to 0.96 of it from
10,456 electrons up, and keeps the states where the named values had them;
the former rule would have named the spill and the direct allocator for the
eight of them from 19,392 electrons up, and for 14,680 electrons on two
devices. A sector on two devices is counted with slabs of 2 GiB since
(`PARSEC_CUPY_DISTRIBUTED_STATE_PAIR_SLAB_BYTES`), 4 GiB less than in that
series: 31.0, 47.0 and 62.0 GiB for 19,392, 23,768 and 29,576 electrons on 8
GPUs, whose fullest devices then peaked at 33,643, 50,859 and 67,031 MiB.
With the former limit named the count is the former one.

The download of a spill now asks for the order the array has
(`PARSEC_CUPY_SPILL_DOWNLOAD_ORDER=A`, the default; `C` is the call as it
was, under `PARSEC_CUPY_SPILL_BUFFERS=fresh` since: with the host buffers
of a spill, the default of that switch (below), a Fortran-ordered basis is
written into its buffer whatever this says, and the order is read only for
vectors of another layout). `cupy.asnumpy` returns C order unless told
otherwise and makes the C-ordered copy of a Fortran-ordered array on the
device, a second array of
the size of the basis, and the host array was then copied once more into
Fortran order. In its own order the basis of a sector, whole or as the
leading columns that a smaller state count leaves, takes no array on the
device and no second one on the host, and the host array is the same to the
last bit: on a laptop GPU (CuPy 14.0.1) a hook on the allocator counted no
allocation where the former call took the bytes of the basis, and a spilled
SCF gave the same bits either way. A spilled sector thus needs its basis
once on the device where it needed it twice. Derived: 10,456
electrons on one A100 about 24 GiB in place of 40 (24,465 MiB were sampled
since), and 14,680 on one, whose
two copies of 35.75 GiB stood at the edge of the device, about 43. The
upload of the next step was left as it was then: it copied the host array
through a block of CuPy's pinned pool (measured there as well), so the host
held every spilled basis and that block. The pool rounds a request up to a
power of two: for 10,456 electrons on one device the block of a basis of
18.84 GiB is one of 32 GiB beside the 75 GiB of the four bases, as an A100
node measured since (a high-water mark of 110.0 GiB of host memory in that
run, 78.0 GiB when it ended). The spilled states have host buffers of their
own since, and no such block (below). 19,392 electrons on one node would
hold 208 GiB of spilled states, 52 GiB for each sector, before the block of
an upload that the former staging adds, on
a node of 256 GB: that case is at the limit of the host, on one, two or
four devices, whatever the device now allows. The rule does not ask what
the host can hold. The former rule by its fraction spills those 19,392
electrons on four devices too; only with `C` named beside it does that
launch stop for device memory after its first eigensolve, as it did.

On a laptop GPU (424 electrons, nine SCF steps, the launch settings of the
measured runs on one device) the run with neither value named gave the two
report lines and, to the last bit, the density, eigenvalues, Hartree
potential, next potential and the energies and residuals of every step of
the run with both named; it counted 0.53 of the 8.5 GB of the device. With
the fraction named at 0.04, which the 0.42 GB of vectors reach, the run
spilled and left the pool, with the report lines and the bits of the same
launch on the code before this rule, and with the bits of the run that kept
its states: the spill is exact. First runs on A100 nodes have decided by
this count since (on the code that introduced this rule). 19,392 electrons
with neither value named gave
the two report lines and the total energy of the run with both named to the
last bit: on 4 GPUs in 183.2 against 183.7 s with the same peak of 60,251
MiB, where the former rule had stopped that launch, on 8 GPUs in 109.5
against 108.6 s and on 16 in 66.3 against 66.1 s. 14,680 electrons on two
devices with neither value named were the named run again: the same energy,
242.5 s, 80,157 MiB. 10,456 electrons on one device ended by the spill, in
770.6 s with a peak of 24,465 MiB and the total energy of the run on four
devices to the last bit; with the share at `1` beside it the same launch
stopped in a solve command with an out-of-memory error at 81.9 GB
allocated. The download was run for 7,120 electrons spilled on one device:
254.1 s and a peak of 11,085 MiB in the order of the array, 458.9 s and
18,175 MiB with `PARSEC_CUPY_SPILL_DOWNLOAD_ORDER=C`, the same total energy.

A spilled sector moves its basis three times in an SCF step: to the device
before its solve, to the host behind it, and to the device once more for the
density. As it was, every download went into a new pageable array, whose
pages the system hands out again each time, every upload through a block of
CuPy's pinned pool, into which the host array is copied first, and the
density step emptied that pool, so that the first upload of the next step
page-locked the block again. In a first run of 10,456 electrons on one A100
with 5 ang of vacuum (four sectors of 1,924,792 rows and 1,314 states, 18.84
GiB each; 745.1 s) the solve commands took 575.4 s for 216.1 s of device
work, and the density stage 159.1 s, of which 64.2 s were the eleven returns
of the pinned pool: 517 s for moving 128 bases. One array of that size
between an A100 and its host (CuPy 14.2.0; every path returned the bits of
the source): `cupy.asarray` took 17.99 s with the pinned pool empty, 16.2 s
of it the page-locking of a block of 32 GiB, and 1.75 s (10.7 GiB/s) with
the block in the pool; emptying the pool took 5.82 to 5.89 s; `cupy.asnumpy`
into a new array took 2.62 s (7.2 GiB/s). A buffer of the size of the array
that is page-locked once (9.6 to 9.7 s) took 0.758 s up and 0.770 s down
(24.8 and 24.5 GiB/s) by `ndarray.set` and `ndarray.get(out=)`, which hand
the driver the host memory itself, and a pageable buffer that is kept took
1.40 and 1.52 s by the same calls (13.4 and 12.4 GiB/s).

Each spilled sector therefore has a host buffer of its own
(`PARSEC_CUPY_SPILL_BUFFERS=persistent`, the default; `fresh` is the staging
as it was). It is taken when the sector is first downloaded, at the size of
its basis, and kept: a later download writes over it, with as many columns
or, after a trim, with fewer in its leading bytes, and an upload reads it
where it lies, before a solve and for the density alike. Neither call takes
a staging block or a second array on the device (a hook on both allocators
counted none on a laptop GPU, CuPy 14.0.1), and after the first step no page
of the host is handed out or page-locked again. The host holds every
spilled basis once. The device holds what it held, one array for an upload
and none for a download, so the count of the rule above and what it spills
are unchanged. The host array of the states of a sector is a view of its
buffer and holds them until the next download of that sector: the density
step reads it before the next solve, and the solver uploads it first, which
is what the SCF loop already asked of the arrays of a sector (a later pass
under `PARSEC_CUPY_RECYCLE_STATE=1` filters its basis in place). A sector
that grows, as the bracket of the spectrum can ask in the first steps, takes
a larger buffer. Vectors that are not Fortran-ordered on their device are
downloaded by the former call, in the order that
`PARSEC_CUPY_SPILL_DOWNLOAD_ORDER` names, and laid into the buffer in
Fortran order, a copy on the host that went into a second new array before;
their uploads are direct like the others. On a laptop GPU the sectors of an
atom and of a molecule of 32 electrons left such vectors under the settings
of the hybrid driver itself, where the Ritz step of a small sector
orthogonalizes its basis first, and those of 176 electrons under launch
settings of the measured runs left Fortran-ordered ones, as the spilled runs
on A100 nodes did (the download order above made a second array there). For
a Fortran-ordered basis the buffers do not read that switch: it belongs to
`fresh`.

The buffers are page-locked within a bound, so that the driver copies
between them and the device without a copy of its own. What is page-locked
is out of reach of everything else on the host until it is given back: the
system cannot page it out to make room. The bound therefore follows from the
host. The buffers of a process are locked while their sum stays within half
of the memory that the host reports as available when the storage of the
states is decided (`MemAvailable` of `/proc/meminfo`, the available physical
memory under Windows), which leaves as much available as they take, and
within the limit of the system on locked memory where it has one
(`RLIMIT_MEMLOCK`). A host whose memory cannot be read locks nothing.
`PARSEC_CUPY_SPILL_PINNED_BYTES` names the bound instead and is taken as it
is; `0` locks nothing. The plan is made with the storage, from the bytes of
each basis at the state counts of the first solve and in the order of the
sectors: a buffer is to be locked if it still fits the bound beside those
before it, so that two launches on a host with the same memory available
lock the same buffers. Sectors whose operator was given a group of devices
come last in that order: a shared basis never leaves its devices and takes
no buffer, and whether one is shared is decided by the first solve, so the
plan reads the group and asks no device. A sector on one device beside
them is therefore not made pageable by the bytes of one that takes nothing,
and one of them that is not shared after all is still planned, locked if
the bound has room left. A buffer beyond the bound is pageable, and so is one
that the driver refuses to lock (the record says what it answered): both
move the same bytes by the same calls, at about half the rate, and a small
host runs as it did, without the staging block. The bound holds for what is
locked at any moment: a buffer that a sector has outgrown is counted until
the result that still reads it has gone. It is a bound of one process:
several processes that spill on one host each take half of what they find
available, and a process inside a memory limit of its control group reads
the memory of the host, so name the bytes there. And it bounds what is
locked, not what the buffers need: the host holds every spilled basis
whether its buffer is locked or not, as it did, and the rule that spills
still does not ask what the host can hold. For 10,456 electrons on one
device the four buffers are 75.4 GiB, which half of the memory of a node of
256 GB locks whole, where the former staging reached the high-water mark of
110.0 GiB with its block of 32 GiB; of the 208 GiB of 19,392 electrons the
same half locks two buffers of the four (both derived).

The density step leaves CuPy's pinned pool as it is where it was handed a
sector whose states are on the host (`PARSEC_CUPY_SPILL_PINNED_POOL=keep`,
the default; `release` empties it after every density, as before). With the
buffers no basis goes through that pool, which then holds the blocks of
smaller uploads. With `fresh` named beside the default the staging block
stays in the pool for the run: the eleven returns of 64.2 s and the
page-locking that each caused (15.9 to 16.3 s for the block on that node)
are what keeping it saves by itself, and the host then holds the block
between the steps as well, at the high-water mark it had, one block for
every power of two that a basis of the process rounds up to. A process whose
sectors all stay on their devices empties the pinned pool as it did under
either value, and the collection before the release is the same.

On a laptop GPU (CuPy 14.0.1 under Windows, which has no `RLIMIT_MEMLOCK`)
complete calculations with their states on the host gave with the buffers
every array of the archive and every line of `parsec.out` apart from its
times as the code before them did: 32 and 176 electrons through the hybrid
driver and through the MPI runner with one rank under the launch settings
of the measured runs, with host storage named beside CuPy's pool, and 32
electrons through that runner spilled by the rule itself, with the direct
allocator; each with the buffers page-locked by the rule of the host and
pageable (`PARSEC_CUPY_SPILL_PINNED_BYTES=0`), and through a serial control
of that runner with the buffers named. With `fresh` and `release` named
the backend details were those of that code as well, and so with `fresh`
alone. Every download of the 32 electrons was one
that the former call made, for C-ordered vectors; of the 176 electrons
under the launch settings 48 of 52 were direct, and with a CHEBFF first
solve and the generalized Ritz step named all 44. So it was with every
sector on a thread and a non-blocking stream of its own
(`PARSEC_CUPY_SECTOR_SCHEDULER=streams`), where the sectors of one device
move their states side by side, for 32 electrons through the hybrid driver
and for 176 through the runner. A shared basis with host storage named took
no buffer. Half of the available memory was 0.13 to 7.9 GB on that host
while other work ran on it, and every buffer was locked within it. The
seconds of that laptop say nothing: its GPU was shared.

Derived beforehand from the rates of the one array above for that run of
10,456 electrons: its 128 transfers, 2,412 GiB, take 98 s through
page-locked buffers and the page-locking of the four another 38 s (38.4 s
were measured for four blocks of that size one after another), where they
took 517 s, so the run about 365 s in place of 745; the solves on the
device are what they were. A first run on one A100 node has been made
since, with the storage left to the code, which spills those sectors, and
the defaults against `fresh` with `release` in one allocation: 396.9
against 746.4 s of SCF and 401.2 against 751.3 s of reported program, with
the same total energy to the last bit. The four buffers page-locked 80.93
GB in 40.0 s, inside the offloads, which took 73.9 against 116.3 s; the
restores took 46.6 against 220.4 s. The host high-water mark fell from
109.9 to 78.2 GiB, and the GPU peak was 23.61 against 23.53 GiB. That stays
above the run whose states fit: the same cluster in the sphere of the
default rule keeps its states on the device and took 205.3 s. The
page-locked memory goes back when the process ends, after the reported
program and outside every record of `timing.json` (13.9 s were measured for
four blocks of that size): by the log of the batch job the whole process,
start and teardown included, took 434 against 770 s, 32.8 against 18.7 s
beyond the reported program: the return of the buffers costs about 14 s
that no record holds, and a comparison of the two stagings reads that time
beside the records. Not
measured there at all: a buffer that is locked in the context of one device
and read by another, as the density step of two devices does (the CUDA
documentation says that memory from `cudaHostAlloc` is page-locked for every
context under unified addressing); pageable buffers in a complete run; each
switch by itself; and `RLIMIT_MEMLOCK`, which those nodes do not set.
`spill_staging` of a rank in `timing.json` says what ran: the staging, the
calls that moved the states of a sector to its device and back with their
wall seconds (a basis that the devices of its sector share is not moved and
not counted), and for the buffers the bound and where it comes from, the
bytes that are page-locked and pageable, the seconds of the page-locking
(inside the first download of each sector), what the driver answered where
it refused, the bytes that went up and down, and the downloads that the
former call made for vectors of another layout. `density_pool_release`
counts the uploads of the density step under `host_uploads` and says
whether the pinned pool is kept (`spill_pinned_pool`, `pinned_kept`). A run
whose sectors took buffers has the backend detail
`orbital_sector_spill_staging`: how many of them are page-locked and the
bytes of each kind. The bound is not in it, since it follows from what the
host has available, and two launches of one calculation would differ there;
`spill_staging` holds it. The detail is of the sectors of the process that
writes the result, the root rank under the MPI runner; `spill_staging` of
each rank says what the others did. A run that keeps its states on its
devices, shares every basis, or stages them as before has the details it
had.

Before that release every rank collects Python's cyclic garbage, so that a
device array held only by a reference cycle goes back with the cached blocks.
`PARSEC_CUPY_DENSITY_COLLECTION=full` collects every generation after every
density, as before. `changed`, the default, does so after the first two
densities and afterwards only when a pool of the released devices has other
bytes in use than the last full collection left there; otherwise it collects
the two young generations and releases the same pools. A cycle that keeps
device memory beside the live arrays shows as such a difference and is
collected at once. One that only keeps arrays which were live at the last
full collection does not, and waits for the next: compare
`gpu_peak_used_mib_max` between the two settings at the largest size. Only
arrays of the default pool are seen this way; pinned host memory and device
memory that a library holds outside the pool (a captured graph, a solver
workspace) are not. A process that does not allocate from the default pool
collects in full, and so does every density whose sector states are kept on
the host (`PARSEC_CUPY_SECTOR_STATE_STORAGE=host`, or `auto` where the
sectors of a device cannot fit it, see above): no device pool is released
then, and none is compared. The runner records `density_pool_release` for
every rank: the releases, the full and young collections, the unreachable
objects they found and the seconds of the collections, of the pool release
and of the whole sector-wise density.
In a complete SCF of 424 electrons on one workstation GPU (nine steps, the
threshold above at zero) the collections took 0.040 instead of 0.130 s, four
full and seven young instead of nine full, the density stage 0.20 instead of
0.32 s, with the same pool bytes after every step and the same energies to
the last bit. Those seconds are a workstation's. On A100 nodes the switch ran
on and off in one allocation together with `PARSEC_FAST_GRID` and
`PARSEC_SYMMETRY_SCF_BUFFERS` (3,480 electrons on 4, 8 and 16 GPUs, 10,456
and 19,392 on 4, 23,768 on 16), with the same total energies to the last bit.

The release itself is on the path of every SCF step: it runs inside the
density command, in which the ranks wait for the slowest, and before the
Hartree solve of the root. In first runs on A100 nodes (3,480 to 39,368
electrons on 1 to 16 GPUs) the rank that took longest over it spent 0.01 to
0.12 s of a step there, 0.10 to 1.24 s of a run: 0.1 to 2.8% of the program,
above 2% only for clusters of up to 7,120 electrons on 4 to 16 GPUs, and 0.4
to 1.7% on 8 and 16 GPUs from 14,680 electrons up. Those are the
sums over the devices of a rank, which were emptied one after another by the
thread that built the density. With `PARSEC_CUPY_DENSITY_RELEASE=threads`,
the default, a process of several devices hands the pool of each to the
thread of that device (the one that filters on it where a filter is spread
over devices, which lives as long as the process), empties the pinned pool
meanwhile and waits for the devices: they are emptied side by side. An MPI
rank waits only behind the collective calls of its density command, which
touch no device, so that the release also runs beside those; what the
density command took beyond the slowest density of a rank, those calls among
it, was 0.005 to 0.05 s of a step on 8 and 16 GPUs in the same runs. `serial`
selects the former release. A process that
releases one device does so in its own thread either way.
A release that fails in a device thread is raised by the wait. On an MPI rank
that is behind the collective calls of the command: the rank raises it alone,
as `MPISCFError` and with its context marked failed, so that a root sends no
`stop`, and the other ranks, which have their densities, learn of it by the
launcher's Abort. With `serial`, and with one device, a failed release is
reported through the command by every rank as before.
Three things were weighed against each other. Not emptying the pools saves
most, and a sector whose basis several devices share no longer empties them
(below). For a sector on one device the blocks that stay are not always
those that the next step asks for: with the release off, 14,680 electrons on
4 GPUs peaked at 45.3 instead of 42.1 GiB. Emptying them
later, beside the work of the root that follows the density, would take the
release off the path altogether, but the Hartree solve takes arrays on its
device at once, and that device is the fullest of the root for 14,680 and
19,392 electrons on 8 GPUs: whatever it took before its pool was empty would
come on top of the largest use of the step. So the pools are emptied where
they were, by more threads: every pool is empty before the thread that built
the density does anything else, the root's Hartree device included, and no
device holds more at any moment than it did. No graph capture is open in a
thread that releases (a thread of a device ends its captures within the task
that began them, and no sector is solved while a density is built), the
threads do not end with the release, no device is synchronized, and memory
that another thread returns leaves a capture valid
(`backends/cupy_capture.py`). The results are the same bit for bit.
At best it gives the longest device in place
of the sum, three quarters less on four devices, and that only if the driver
returns the memory of several devices at the same time. First runs on A100
nodes, `threads` against `serial` in one allocation, had a density stage of
2.70 against 2.94 s for 29,576 electrons on 8 GPUs, 2.12 against 2.37 for
14,680 on 4, 1.78 against 2.11 for 23,768 on 16, 1.43 against 1.78 for
14,680 on 16 and 0.58 against 0.62 for 5,264 on 8, with the same bits and
the same peaks but for 14,680 electrons on 4 GPUs (43,141 against 43,097
MiB). The device threads of the root took 1.92, 0.79, 3.15, 2.12 and 0.85 s
together in those runs where `serial` had released in 0.83, 0.66, 0.86, 0.81
and 0.32 s, 1.2 to 3.7 times as long, and the thread that built the density
spent 0.55, 0.45, 0.76, 0.56 and 0.29 s on the release: the devices slow
each other down, and less is gained than the longest device in place of the
sum. On a workstation, two pools of its one GPU standing for two devices
(CuPy 14.0.1 under Windows), the driver did not: 2 x 1.1 GiB went back in
11.5 to 12.2 ms side by side and in 12.1 to 17.4 ms one after another, the
two frees together taking 18 to 23 ms instead of 12 to 17, and through the
builder five releases of 2 x 0.6 GiB took 30 to 33 ms where `serial` took 29
to 31 (45 once, in the first round of a process).
That is what a driver that
frees one device at a time gives: no gain from the threads, and for the rank
that is slowest over its density only what the collective calls take. One
device, as on a workstation, takes the former path. `density_pool_release`
of a rank in `timing.json` names the
release and holds `release_seconds`, the seconds of the thread that built the
density with its wait for the device threads, beside
`device_release_seconds`, the sum of what those threads took. The first
below the second says that the devices were emptied at the same time, and
the second at or above the `release_seconds` of a `serial` run that the
driver freed one at a time or that they slowed each other down, as on the
workstation. What is gained is the first against the `release_seconds` of
`serial`: where it is not lower, `serial` is the setting to keep.
Between the builder's return and its wait a rank must use no device, free no
array of one and not compute in the interpreter; in the collective calls it
does none of the three. CuPy takes the interpreter lock again around every
call into the driver: beside a thread in a Python loop the workstation
returned 24 blocks of 48 MiB in 351 to 384 ms instead of 5 to 7, and the
calls of MPI give that lock up while they wait. A thread that frees an array
while the pool of its device is being emptied stands at the lock of that pool
until it is empty, and the array stays cached, where one freed just before
goes back to the driver. The builder therefore keeps what a density still
holds on a device, the sector vectors and a selection that is an array of its
own (selected columns that are no prefix), until the wait: they are freed
behind the release and stay cached, as where the builder waits itself, and
the builder is back at once (after 24 to 28 ms on the workstation where it
had stood 32 to 40 ms, until a pool of 1.4 GiB was empty). The route that
production takes selects leading columns, views that free nothing.

A sector whose basis several devices share (8 and 16 GPUs) returns nothing
after a density: the pools of its devices hold what its next step takes
again. Its blocks stay where the trial basis was created; a filter writes
into them, the Ritz step lays the rows into them and returns the rotated
columns in them, and a trim keeps their leading columns. What a step takes
beside them, the slab workspace, the exchange buffer and the Gram arrays, it
takes on the thread of each device under the stream of its group, the first
two in capacities that only grow so that the pool block of one pass serves
the next, and gives back to the free list of that stream when it ends. The
filter between two Ritz steps takes nothing from the pool: it works in the
blocks, and the buffers of its graphs are allocations of their own. So the
next step asks the same free lists for the same blocks, and the release in
between returned them to the driver only to have them taken from it again.
The largest step of a shared basis is its first solve, which precedes every
release: what it leaves in the pools was there at the peak. One block serves
no later request, the workspace of the passes before where a pass needs a
larger one, as a trim can bring about by moving the cut of the slabs: the
group then returns the free blocks of its stream on every device before it
takes the larger workspace, which is what the release did for that pass.
The exchange buffer is treated alike: it grows where a later pass sends a
slab that it is to hold whole and the passes before sent none
(`PARSEC_CUPY_EXCHANGE_CHUNK_BYTES` in `README.md`), and a device that takes
a larger buffer than before first returns the free blocks of that stream.
A process whose sectors are all shared therefore collects nothing and
empties no pool after a density, the pinned pool included; one that also
holds a sector as one array of a device empties the pool of that device as
before. Its cyclic garbage then waits for the collector of the interpreter,
which runs as it did, and the pinned pool keeps the blocks through which
host arrays go to a device: the process holds host memory that the release
returned after every density (below).
`PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE=1` empties the pools of
a shared basis after every density, as before. The results are the same bit
for bit either way.
First runs on A100 nodes with the release off for the whole process, all of
whose sectors are shared there (`PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES`
above every basis), against the default in one allocation: the density stage
took 0.58 instead of 1.70 s for 14,680 electrons on 16 GPUs and 0.89 instead
of 1.98 for 23,768, and on 8 GPUs 1.77 instead of 3.05 s for 29,576, 1.04
instead of 2.14 for 14,680 and 0.32 instead of 0.60 for 5,264 electrons. The
later solves, which found their workspace in the pool, took 0.82, 0.70,
0.84, 0.62 and 0.28 s less, and the Hartree solves of the root 0.2 to 0.5 s.
The fullest device of each run held 2, 2, 48, 2 and 8 MiB more (15.4, 28.8,
69.2, 28.0 and 6.4 GiB), where the peak of a default repeats to 2 MiB
between runs, and the total energies were the same to the last bit. The
three runs on 8 GPUs cut slabs of 4 GiB, as the code did then. With the
slabs of 2 GiB that a sector on two devices takes since, 29,576 electrons
peak at 65.5 GiB and 14,680 at 24.8, and both have run without the release
since (below). Of the later solves, the 0.84 s of 29,576 electrons are
within the spread of that run: the same default took 143.9 s in another
allocation, between the 144.6 and 143.8 s compared here.
The process keeps host memory that the release returned. The root rank of
those runs had a high-water mark of 4.72 instead of 4.10 GiB, 6.40 instead
of 5.35, 6.96 instead of 5.99, 4.83 instead of 4.20 and 3.25 instead of 2.91
GiB: 0.3 to 1.1 GiB more, about 8 to 11 arrays of the full grid in each of
the five (derived). The other ranks, whose mark dates from the preparation,
kept it to 0.02 GiB and held 0.1 to 0.4 GiB more when the run ended. The
collections that the release began with are not what frees it: over the
measured series they found 0 to 523 unreachable objects per rank and run
and none for 19,392 to 29,576 electrons, where the memory stays all the
same. On a workstation (864 electrons, one array per sector, the release
off the same way) the pinned pool held 17 free blocks at the end of the
run, 50 MiB or six arrays of the grid, which is what the working set of the
process had grown by (45 MiB); a full collection then found 16 objects and
returned nothing. So it is the pinned pool there; on A100 nodes the two have
not been separated. Nothing is done about it. Where it matters, emptying
the pinned pool alone is the smaller step back.
That is the rule as a setting for the whole process. The rule itself, by
sector, ran on A100 nodes since: first runs with the default against
`PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE=1` in one allocation, with slabs
of 2 GiB on two devices and the rounds of whole multiples on both sides. The
density stage took 0.88 instead of 1.56 s for 14,680 electrons on 8 GPUs,
1.85 instead of 2.64 for 23,768 and 1.68 instead of 2.70 for 29,576, and on
16 GPUs 0.80 instead of 1.23, 1.01 instead of 1.67 and 0.99 instead of 1.89
s; the SCF took 0.6 to 2.1 s less, and the total energies were the same to
the last bit. The fullest device held 2 MiB more in four of the six pairs
and 44 and 48 MiB more for 23,768 and 29,576 electrons on 8 GPUs (50,677 and
67,083 MiB). Every rank recorded `calls` 0 and as many `shared_kept` as
densities. The root rank had a high-water mark of host memory 0.7 to 1.1 GiB
higher (6.95 instead of 5.88 GiB for 29,576 electrons on 8 GPUs), the other
ranks the same to 0.01 GiB. The return of an outgrown workspace has run on
the pool of a workstation GPU only: the peaks of all these runs say that no
pass of theirs needed a larger workspace than the one before. With the one
GPU of a laptop named two and four times as the devices of every sector,
complete calculations of 176 and 864 electrons gave the same bits with the
pools kept as with `1` and recorded `calls` 0 and as many `shared_kept` as
densities, that of 176 electrons also with the sector states of the rank
spilled to the host; the block after the SCF had its density in each. With
one array per sector the setting for the whole process left the peak of
10,456 electrons on 4 GPUs at 23.0 GiB and raised that of 14,680 electrons
from 42.1 to 45.3. Such a sector takes its arrays in the sizes of
the step, with no capacity that is kept for the next, and what its first
solve leaves is not all taken again; which block stayed there has not been
looked for. Its pools are emptied as before.
`density_pool_release` of a rank says `shared`: `keep` or `release`, and
counts in `shared_kept` the densities after which the pools of shared
sectors were left; `calls` are then only the densities after which a pool
was emptied, 0 on 8 and 16 GPUs.

The release of a finished sector, that collection and the release after a
density act together as follows. A finished sector returns free blocks of
its own stream: the bytes in use on the device stay what they were, so the
collection rule compares the same numbers with the release as without it. The
density step then empties the free lists of every stream of its devices, the
blocks that its own sums left on the default stream and those of a sector
that released nothing included, so the next Ritz step starts from the vectors
alone. Both read one limit, `PARSEC_CUPY_POOL_RELEASE_ORBITAL_BYTES`, and
hold against it the vectors of all sectors that the process solves, the
density step as it is handed them and a finished sector at the columns of the
solve in progress; a value that is no nonnegative integer is an error of
both, and of every rank when its solver and its density builder are built,
before the first eigensolve. Neither falls inside a graph capture of its own
thread: a
sector's thread has ended its captures before its solve returns, and no
sector is solved while a density is built, whichever threads empty the
pools then (`PARSEC_CUPY_DENSITY_RELEASE`). A capture that the thread of
another device has open meanwhile (two GPUs) was not measured across
devices; an invalidated capture is recorded again and counted
(`graph_captures`). With a shared basis (8 and 16 GPUs) no device returns
blocks at the end of a sector. The device that estimates the condition
number of the overlap there (`PARSEC_CUPY_RITZ_CONDITION_HELPER`) does so on
the thread that filters on it, which lives as long as the process, with the
stream of its group: its arrays are taken in the free list in which its Gram
arrays just lay, and from the driver what does not fit there, and go back to
that list; the estimate has ended before the small solve returns, and the
blocks stay in that list for the next step like the others of a shared basis
(the density step returned them before, and does with
`PARSEC_CUPY_DISTRIBUTED_STATE_POOL_RELEASE=1`). By default (`auto`) that
device is never the one that holds the Hartree objects; `any` asks that one
too where a sector of two devices has no other and the sharing rule counts
the room for the estimate. `any` was the default for a while, until complete
first calculations on 8 A100 GPUs, two of each value in alternation, took
163.40 s of SCF on average with it against 163.51 s with `auto` for 23,768
electrons and 236.16 against 235.92 s for 29,576, with the same total
energies and the fullest device at 47.87 against 47.67 GiB and at 63.52 GiB
with either (2026-10-16): it would have stayed the default for at least
0.4 % less SCF time in either case (`README.md`).

The rounds of the Ritz step of a shared basis run their stages side by side
by default since 2026-10-22 (`PARSEC_CUPY_RITZ_PIPELINE=p2`; `off` restores
the former step; `README.md`). Under `p1` and `p2` every device of the group
gets a second stream, its exchange
stream, which the group keeps for its life: the slabs and `H` times them go
to the row layout on it while the compute stream applies `H` (`p1`) and
forms the slabs of the overlap (`p2`). It runs on the thread of its device,
which takes no other thread and no other cuBLAS handle, and nothing is
allocated under it: blocks taken under a second stream would lie in a free
list of their own, out of the reach of the compute stream that returns what
a step outgrows, and the pools of a shared basis are not emptied between
steps (above). The exchange stream waits for the leave and the apply of its
device by events, the host for all devices between the steps of a
conversion and once after the last round, and a step that fails waits for
every stream of its devices before the error leaves it. The workspace, the
buffer and the Gram arrays are those of `off`; `p2` forms the overlap into
the Gram pair directly, without the temporary `m x m` product of before.
The pitched exchange, the default since then as well
(`PARSEC_CUPY_EXCHANGE_STRIDED=1`; `0` restores the packed one), sends every
piece with one pitched copy and takes no exchange buffer
(`exchange_buffer_bytes` 0), about 1 GiB less on every device of a large
sector. Both give the bits of the former step. They were compared on a
laptop GPU named twice and four times as the devices of a group, on the four
A100 of a node, and in complete calculations of 3,480 electrons on 8 A100
GPUs with every value and on 16 with `off`, `p2` and `p2` with pitched
copies, whose archives were the same bit for bit apart from timings and
backend details. On
dedicated A100 nodes (2026-10-22, ABBA) the two defaults together took 4.4
and 3.6 % less SCF time for 23,768 and 29,576 electrons on 8 GPUs and 6.4
and 5.4 % less for 23,768 and 39,368 on 16 (231.1 against 218.8 s), with the
same totals and steps, and the fullest devices peaked 1.0 to 1.2 GiB lower
(`README.md`).

## Optional FP64 initialization and filter submission improvements

Two independent switches address host overhead without changing the physical
model, precision, filter degrees, or convergence tolerance:

```bash
export PARSEC_CUPY_DEVICE_RANDOM=1
export PARSEC_CUPY_FILTER_GRAPHS=1
```

The first generates the initial CHEBFF basis directly on its assigned GPU.
Unsigned 48-bit modular skip-ahead produces exactly the existing LAPACK DLARNV
values, array ordering, and final seed, including continuation by any subsequent
host replacement draws. It avoids the large temporary host basis and its upload.
It does not change the Lanczos random-number policy.

The second replays each FP64 Chebyshev block through a CUDA graph. The existing
six-column fused stencil/projector arithmetic and recurrence carry are preserved.
An uploaded coefficient table accommodates changing bounds without recapture.
Each sector owns three grid-by-block buffers, one projector buffer, and a small
coefficient table; graphs share these buffers on an ordered stream. They do not
retain old SCF orbital matrices. One graph is recorded per block width and
degree and kept: it reads a table of its own, into which the rows of a block are
copied on the stream before each launch, so a plan with other degrees records
only the widths and degrees that are new and keeps the buffers.
`PARSEC_CUPY_FILTER_GRAPH_REUSE=0` (default `1`) records one graph per block and
all of them again whenever the block plan changes, as before; the filtered
columns are the same to the last bit.
Every recurrence step of a graph first forms the projector coefficients
`diag(signs) B.T X` of its block. Where the projector rows have at least 256
entries, a block of two to six columns forms them in one launch of a CUDA
block of 128 threads per projector (`PARSEC_CUPY_PROJECTOR_BLOCK_COLUMNS=6`,
the default), the six-column kernel as first measured; a wider block, as
the graphs of the distributed filter record them, in one launch of its group
kernel, a CUDA block per projector and group of six columns; a block of one
column takes the former kernel, a CUDA block per projector and column, which
`1` keeps for every width. All of them sum a column in the same order, so the
coefficients and the filtered columns are the same to the last bit. A graph
is recorded for one block width and replays the kernel of that width: an
operator keeps the kernels it was built with, the other devices of a shared
sector are given the columns per block of the sector owner, and a workspace
whose operator has been given a projection of another reduction records its
graphs again. On one A100 with the real factor of sector 0 (2026-10-16) the
six-column kernel formed six columns 1.71 and 1.80 times as fast as the
former kernel with 19,392 and 39,368 electrons; a single column takes the
former kernel since it was 0.62 and 0.67 times as fast there. One launch of
the group kernel for 126 columns was 1.12 times as fast as 21 launches of the
six-column kernel with 39,368 electrons, 1.23 times with 19,392 and 3.9 times
with 3,480, but slower per group from three to six columns with 39,368, 6 %
at six, so blocks of up to six columns keep the six-column kernel; their time
with the launches of now is still to be measured, and is expected to be that
of the six-column kernel.
Complete calculations on 1, 4 and 16 GPUs took 0.44 to 3.9 s less SCF than
with `1`, with the same totals, while every width took the six-column kernel
six columns per launch. `README.md` has the switch in its tables, with these
measurements.
The recurrence step itself is one launch of `stencil_major_chebyshev6` per
block. By default (`PARSEC_CUPY_STENCIL_KERNEL=pipelined`; `former` keeps the
one kernel of before) an operator holds two of them, both compiled when it is
built: one whose slot loop is a software pipeline of its loads, for the
launches of six columns of unit row stride, and the former kernel, for every
other launch. A graph recorded for a block of
six columns replays the first, one recorded for a narrower block (the last
block of a plan, two columns in a plan of 14) the second, and the other
devices of a shared sector build the kernels of their owner. The filtered
columns are the same to the last bit, NaN payloads included on an A100
(`README.md`). On A100 GPUs
(2026-10-20, each value on its own GPU of one node, sector 0 in tiles of 16
rows, a probe of the filter) a block of six
columns and degree 15 took 10.35 against 14.95 ms through the graphs with
19,392 electrons and 21.24 against 29.50 ms with 39,368, 0.69 and 0.72 of the
time, and blocks of one, two and five columns the time of the former kernel.
`README.md` describes the kernel with the switches.
The bounded persistent graph buffers use direct CUDA allocations so that small
long-lived pieces cannot strand multi-gigabyte orbital blocks in CuPy's caching
pool. Temporary orbitals still use the configured allocator. These graph buffers
are additional to any limit applied only to the CuPy memory pool.
Mixed-precision, wider-block, and unsupported operator paths retain the existing
implementation. Both options default to off and can be selected independently.

On an allocated GPU node, validate these paths with:

```bash
PYTHONPATH=src python -m unittest \
  parsec_python.acceleration.tests.test_device_lapack_random \
  parsec_python.acceleration.tests.test_filter_graph \
  parsec_python.acceleration.tests.test_stencil_pipeline
```

The tests check bitwise sequence/seed continuity, filtering equivalence,
changing bounds and potential, strided/remainder blocks, workspace lifetime,
nondefault streams, shared graphs against one graph per block over the plans of
a run, also with passes that nothing waits for on two streams, six columns per
projection block against one over the same plans and through both filters, a
workspace that records again for another projection kernel, and independent
concurrent capture on two devices.
They also verify that graph workspaces do not retain or fragment the orbital pool.
The last module compares the pipelined recurrence kernel with the former one
word for word on every launch path (NaN payloads where two NaNs meet on
compute capability 8.0 alone, `README.md`), also for stencils of 2 to 61 slots in
every tile size, records which kernel each launch of a graph took, filters a
sector shared by two devices with either kernel, and checks the entry of the
backend details that names the kernel (`orbital_sector_stencil_kernel`).
The rounds of a shared basis with `PARSEC_CUPY_RITZ_PIPELINE` and
`PARSEC_CUPY_EXCHANGE_STRIDED` are checked with

```bash
PYTHONPATH=src python -m unittest \
  parsec_python.acceleration.tests.test_ritz_pipeline \
  parsec_python.acceleration.tests.test_distributed_state \
  parsec_python.acceleration.tests.test_distributed_exchange
```

The first module compares every value with the former step (`off`, packed
exchange) to the last bit, the defaults among them, on
one GPU named twice and four times and on the distinct GPUs of the node,
and sees a wait of the exchange stream that is left out; the last runs the
same step on a host stand-in whose streams hold their work until something
waits for it.
Use complete converged SCF runs to select performance options; increasing batch
size or CPU/stream concurrency is not automatically beneficial. Compare total
SCF time separately from the eigensolver and program startup/preparation time.

## Optional triangular Ritz hand-over

```bash
export PARSEC_CUPY_RITZ_HANDOVER=triangular
```

By default (`rotation`, also unset) every Ritz step rotates the filtered basis
`X` of a sector into its Ritz vectors `X C`, a full `m x m` product on the
rows of every device. With `triangular` a later pass hands the next filter
`Q = X L^-T` instead (`L` the Cholesky factor of the overlap), a triangular
product of about half the flops, and keeps the eigenvectors `Z` of the small
problem on the owner of the sector: the Ritz vectors are `Q Z`. The first
solve hands on the filtered columns in its first cycle where their overlap
is well conditioned, `X L^-T` in the cycles before the last, and rotates in
the last. The Ritz values are those of the rotation; the bases differ, so the
SCF path moves beyond round-off, by a step at the default criterion and up to
two at 2e-6 Ry in the cases run so far, with totals up to 2.1e-5 Ry apart
(`README.md`). On dedicated A100 nodes (2026-10-22, with the defaults of the
rounds) it took 6.3 to 9.3 % less SCF time on 8 and 16 GPUs (198.7 against
219.0 s for 39,368 electrons on 16) and 2.6 to 9.5 % less with one array per
sector.

On a basis shared by two or four devices the factor is formed in the row
order of the row blocks, with the lower-half columns of the band where the
rounds bring the two halves of the degree split together put first. Every
device multiplies its own rows, in output slabs of whole rounds that do not
cut the band, in the slab workspace of the step; nothing more crosses the
links than in the rotation, the way back is the same, and the next filter
finds the lower half of its degree split spanning the filtered lower half, as
on one device. The density of such a basis is that of all its columns less
the few Ritz vectors whose occupation is not one (`|S|` about 15 at 39,368
electrons): every device multiplies a piece of its rows by those eigenvectors
and the owner sums the pieces, at most 128 MiB at a time, on the streams of the
device threads, whose pools hold the workspace of the Ritz step between
passes. So the hand-over takes no memory beside the pass: the fullest GPU of
39,368 electrons on 16 GPUs peaked at 62,707 MiB against 62,699 MiB with the
rotation (A100, 2026-10-22, under the former step, `PARSEC_CUPY_RITZ_PIPELINE=off`
with the packed exchange), where a first form that summed all rows of the
corrected vectors at once in a buffer of the calling thread had reached
65,605 MiB. The nonlocal forces use the same identity, and the trim of a
sector after a later pass is carried out by the next pass with a full
rotation. A shared basis is never rotated outside a
pass; the export of its orbitals is refused as before.

The hand-over is taken on one array per sector (1 to 4 GPUs) and on a basis
shared by the devices of one rank (8 and 16 GPUs) with one tall block, the
default, under every value of `PARSEC_CUPY_RITZ_PIPELINE` and
`PARSEC_CUPY_EXCHANGE_STRIDED` (above), which it leaves as they are: its
product follows the rounds, and its corrections use the compute streams of
the devices and no exchange buffer. With both at their defaults (p2, strided),
39,368 electrons on 16 GPUs peaked at 61,483 MiB against 61,475 MiB with the
rotation (A100, 2026-10-22). A basis that MPI ranks share (`--rank-per-gpu`, MD across nodes),
two or three tall blocks, CHEBDAV, the full grid and spin keep the rotation.
What every step took is in the backend detail
`orbital_sector_ritz_handover` and per rank in `timing.json`
(`orbital_sector_ritz_handover`, `ritz_handover`); a shared sector also has
the stages `handover` and `correction` and the counts `handover_counts` in
`per_rank[].distributed_state`. `seconds.rotate` then counts full rotations
only, so the two settings are compared on `rotate` plus `handover`; both, and
`correction`, are host seconds under every value of the pipeline, whose
event clocks cover the rounds alone.

Validate with:

```bash
PYTHONPATH=src python -m unittest \
  parsec_python.acceleration.tests.test_ritz_handover \
  parsec_python.acceleration.tests.test_ritz_handover_passes
```

The shared-basis tests run on one GPU named two and four times.

## Interpretation and limits

This implementation parallelizes exact real one-dimensional symmetry sectors.
In one process (`main.py`) the useful GPU count is bounded by the number and
balance of those sectors, where their bases are not divided (a CHEBDAV first
solve, or sectors below the threshold of the generalized Ritz step); a CHEBFF
first solve lets the GPUs share the bases of sectors that do not divide them
(the device pool, `PARSEC_CUPY_SECTOR_PLACEMENT=size`), where the mean sector
gives each GPU at least `PARSEC_CUPY_SECTOR_POOL_MIN_BYTES` (24 MiB) of basis
there: smaller sectors are solved faster whole on disjoint GPUs. Since
2026-11-29 one process solves its sectors as tasks wherever the disjoint
groups fit the GPUs (`PARSEC_CUPY_SECTOR_POOL_MIN_GAIN=auto`), each sector
whole on its GPU with the pseudo-atomic start of one GPU, and takes the pool
only where they do not fit; a sector whose basis the GPUs share takes the
start as well (`PARSEC_ATOMIC_START_DEVICE_GROUPS`). The MPI runner
(`benchmarks/mpi_full_scf.py`, one rank per node) divides the devices of a
rank among the sectors it owns by the same rule, and since 2026-11-21 with
the floor where the start vectors are drawn on the GPU or the distributed
filter runs (`PARSEC_CUPY_DEVICE_RANDOM=1` or
`PARSEC_CUPY_DISTRIBUTED_FILTER=1`, both in the launch settings; one rank of
four A100: diamond 6^3 1.2-1.3 instead of 3.5-3.8 s of SCF, silicon 5^3 at
17 MiB 1.3 instead of 2.9-3.0 s, fcc silver and rocksalt LiF 5^3 2.6-2.8
times faster; under the code defaults of both switches the pool was as fast
or faster and is kept, see the switch table), and the devices of a sector share its basis,
so that four sectors use 8 or 16 GPUs on two or four nodes of four. No sector
is spread over ranks, and through
`main.py` an asymmetric system uses one GPU on the full grid, or all the GPUs
of the process as the one sector of `PARSEC_CUPY_SINGLE_SECTOR=on` after a
CHEBFF first solve. A hybrid functional puts every
sector basis on one GPU and its exchange on all GPUs of all ranks (above).

A self-consistent hybrid functional (`../README.md`, "Self-consistent hybrid
functionals") runs on the GPUs of one process: the compressed exchange
operator of each symmetry sector stays on the device of the sector, and the
pair densities of all sectors are solved as tiles on every GPU of the
process, so an asymmetric system uses all of them for its exchange while
its eigensolver stays on one. The exchange's device bytes enter the memory
rules of the sectors above (states are spilled to the host where they and
the exchange do not fit), and a build that cannot hold `W = V_x Psi` is
refused with the numbers. On several nodes the MPI runner divides the
sectors among its ranks and the pair densities among all their GPUs
("Hybrid functionals on several nodes", above); `main.py --mpi` (the
k-point solver) refuses hybrids. A libxc functional (hybrid or not) and a
meta-GGA are refused on several ranks; they run in one process on the GPUs
of one node (`--serial-control` of the runner).

A hybrid of a periodic cell (`README.md`, "Hybrid functionals of periodic
cells on the device") uses the GPUs of one process in two ways. At the Gamma
point without spin it is the loop above: for a cell whose basis (grid points
times `States_Num`) reaches 2^24 entries in the real sectors of its abelian
group with the half-cell translations (`PARSEC_GAMMA_HYBRID_SECTORS=auto`,
since 2026-11-19), their orbitals gathered once into the coset form of the
half-cell translations their sectors carry, whose pair densities are solved
class by class on the reduced box (`PARSEC_CUPY_EXCHANGE_TRANSLATIONS`; a cell
without such translations: unfolded once into one full-grid block for the pair
tiles, `PARSEC_CUPY_EXCHANGE_POOL`; diamond 512 atoms PBE0 337.4 -> 111.4 s of
SCF on one node with the block, 49.0 s in the translation classes), on the
full grid below that floor (a forces or relaxation run there has its forces
and moves averaged over the operations of the cell,
`PARSEC_GAMMA_HYBRID_SECTOR_FORCES=auto`; `sectors` keeps the sectors for it)
and under `off` (one eigensolver GPU, the pair tiles on all of them). Since
2026-11-22 the MPI runner runs the SCF of such a cell as well
(`driver._mpi_periodic_hybrid`): the same sectors above the same floor, each basis
on one GPU of its rank, the sector of the identity on the root's first GPU below
it, the exchange with the cuFFT pair solver of the cell. Until 2026-11-23 the
pair tiles of the sectors ran on every GPU of every rank, slower than the
translation classes of one process (Si64 PBE0 24.4 s of SCF in one process,
42.4 s on one rank of four GPUs); since then every rank gathers the sectors
into the coset blocks of their half-cell translations or (from 32 sectors)
into one full-grid block as one process does, a copy on every rank
(`PARSEC_MPI_EXCHANGE_POOL=auto`, "Hybrid functionals
on several nodes"), and a small build of the sector of the identity stays on
its GPU. First runs on one node of 4 A100, tiles -> classes: Si64 PBE0 on one
rank of four GPUs 52.2 -> 34.2 s of SCF (35.0 s in `main.py`, the same
energy, eigenvalues and density to the last bit), on four ranks 20.6 -> 16.6
s; MgO 64 atoms PBE0 on one rank 97.8 -> 47.3 s (48.0 s in `main.py`, the same
bits), on four ranks 35.7 -> 21.3 s; diamond 512 atoms PBE0 on four ranks 74.0
-> 21.5 s against 36.0 s in `main.py` and on four nodes of four ranks 28.6 ->
16.2 s, the same energy (the GPU peak rises by 0.33 GiB on four ranks: every
rank holds a copy of the coset blocks and their `W`). Its forces and moves
stay with `main.py`. With k-points or
spin the k-point pool
deals the k-points (and spin channels) to one worker per GPU, each keeping its
k-points' orbitals, `W` and `xi` on its device; the pair tiles of a build go
to every GPU, each of which holds a copy of the occupied columns of the whole
mesh (and, for the pairs solved once for both states, their partial `W`), so
the memory of a GPU grows with the occupied columns of all k-points. Builds
below 1e9 pair-density points stay on one GPU.

A spin-polarized run in the sectors (`Spin_Symmetry_Sectors: auto`, the
default; `../README.md`, "Spin channels in the symmetry sectors")
places the sectors on the devices as an unpolarized run does; both channels
use the same sector operators and devices, one after the other, each with
its own subspace there. The memory rules count the subspaces of both
channels, and sector states spilled to the host take the former staging
(no persistent host buffers, which are one per sector). Without the sectors
(`off`, or a run the symmetry guard sends to the full grid) both channels
stay on one device, unless they would not fit there after the guard fired:
then both are one sector of the identity whose basis the GPUs of the process
share (`PARSEC_SPIN_FALLBACK_SHARED`, `CuPySymmetrySCFEigensolver`'s
`process_device_group`; the neutral vacancy in diamond 5^3: 8.6 GiB on the
busiest of four A100 where one ran out of memory). A spin cell that `main.py`
solves on the full grid from its start (molecular dynamics, manual
movements, `Move_Flag`, `Ignore_Symmetry`) is planned the same way from its
input (`driver.spin_full_grid_plan`) and keeps the 1x1x1 k-point driver
where no layout fits.

The pair densities of sector orbitals are solved in reflection-parity
classes on the octant of the Kronecker box (`../README.md`): a tile gathers
its two blocks from their sectors into the coset form (the values at the
images `h r` of the octant points `r` under one sign operation `h` per coset
of the group, `N/g` rows per column instead of `N`), forms the class
densities and both blocks' `W` there with two CUDA kernels, and folds `W`
into the sectors by one gather; no device holds a full-grid block or the
full-box Kronecker plan. `PARSEC_CUPY_EXCHANGE_PARITY=off` (default `auto`)
unfolds the blocks to the full grid as before. The class densities are
written by their kernel straight onto the octant box, which is then the
right-hand side of the class solve in place (no scatter);
`PARSEC_CUPY_EXCHANGE_PARITY_BOX=0` (default 1) forms them on the octant
points and lets the solve scatter them (comparisons; about 8 % slower).
Measured on A100 (PBE0 of the nanodiamond inputs of `examples/0d_nanodiamonds`,
D2, four sectors; full-grid path -> parity classes): an ACE build of k04 76.0
-> 12.0 s on one GPU and 19.5 -> 3.7 s on four, k05 183 -> 34 s on four; the
whole k04 run 386 -> 100 s (one GPU) and 111 -> 38 s (four), k05 1174 -> 277 s
(four); peak device memory lower in every case. Energies agree with the
full-grid path within the round-off of the Kronecker solver (1e-11 to 8e-10
Ry, `acceleration/benchmarks/exchange_parity.py` for the builds alone).

The fields of an SCF step (the Hartree solve, the exchange-correlation
potential, the mixer and the energies) run on the root rank while the other
ranks wait; the Hartree CG of the root takes every GPU of its process for
operators of 2,097,152 rows or more (`PARSEC_HARTREE_CG_DEVICES`). Their
share of the SCF steps, from the `timing.json` of first runs on 16 A100 (one
rank per node, 2026-11-15 to 11-18; the initial Hartree and XC fields before
the first step add 0.6-4.6 s): Td nanodiamonds 6.8 % (k18, 251 s), 8.3 %
(k16, 108 s) and 13.4 % (k14, 45.0 s, of which the Hartree solve 4.9 s, XC
0.14 s, mixing and energies 0.99 s); diamond cells at the Gamma point 3.6 %
(20^3, 105.6 s) and 1.2-2.6 % (22^3). The Hartree solve is most of it. It
was not spread over the ranks (an estimate, not measured: the k14 solve takes
about 0.5 s a step for some hundred CG iterations, a few milliseconds each on
the GPUs of one node, and spread over the nodes every iteration would wait
for halo exchanges and two reductions over the network, for at most the
share above); fields
kept on the orbits of the full group instead of the solved subgroup would
shrink it by the ratio of their orders (three times for Td in D2d).

Record the GPU model, active GPU count, allocated and active CPU counts,
precision, input hashes, code revision, iterations, and peak memory. Separate
SCF wall time from startup, preparation, archive writing, and optional forces.
What a rank spent its preparation on, and which stage the other ranks waited
for, is in `per_rank[].preparation_stages` of `timing.json`: every stage with
its thread, its start and its end (`GPU_SETUP_OPTIMIZATION.md`).
The Fortran code computes forces that the Python single-point comparison omits;
compare SCF wall time primarily and report external elapsed time separately.

Warm CUDA's compilation cache before timing repeats. The symmetry cache is
another matter: no run reads or writes one unless `--symmetry-cache DIRECTORY`
names it, so a run with default flags outside the resident worker is the
first calculation of its structure, and `symmetry_cache_directory` in its
report says `disabled`. A resident worker reports the same and still reuses
what it holds in memory from an earlier request (`README.md`). Record the
directory of a run that had a cache. Preserve failed and
nonconverged runs but exclude them from performance claims. Sum-of-sector GPU
stage counters are accumulated work across devices; they are not parallel wall
time. Use SCF iteration timers for a stacked wall-time breakdown and label
device-stage breakdowns separately. A speedup over 40 MPI ranks does not by
itself establish equivalence to 50 or 100 CPUs.
