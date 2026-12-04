# PARSEC.py

PARSEC.py is a native Python implementation of isolated, real-space
Kohn--Sham DFT based on the algorithms in the PARSEC Fortran code. It reads
PARSEC-style `parsec.in` files and PARSEC `*_POTRE.DAT` norm-conserving
pseudopotentials directly. It does not call PARSEC, WSL, MPI, or Fortran at
runtime.

The maintained solver now has one canonical package: `src/parsec_python`.
Readable scientific modules and optimized execution backends live in that
package together. Normal calculations automatically select the fastest
accuracy-preserving combination available on the machine.

The former implementation is preserved in the Git branch
`old_architecture` and is intentionally absent from the default `main`
branch.

## Contents

**Getting started**

- [Quick start](#quick-start)
  - [CPU or GPU, and how much of each](#cpu-or-gpu-and-how-much-of-each)
- [Linux installation](#linux-installation)
  - [1. Create a Python environment (CPU-only is sufficient)](#1-create-a-python-environment-cpu-only-is-sufficient)
  - [2. Add the C++/OpenMP CPU kernels (recommended)](#2-add-the-copenmp-cpu-kernels-recommended)
  - [3. Add NVIDIA GPU acceleration (optional)](#3-add-nvidia-gpu-acceleration-optional)
  - [4. Threads, new terminals and clusters](#4-threads-new-terminals-and-clusters)
  - [5. Several GPUs and several nodes](#5-several-gpus-and-several-nodes)
  - [Troubleshooting](#troubleshooting)
- [Optional native extension](#optional-native-extension)

**Pseudopotentials**

- [Pseudopotentials](#pseudopotentials)
  - [Libraries in this repository](#libraries-in-this-repository)
  - [Using a library potential](#using-a-library-potential)
  - [Generating further potentials](#generating-further-potentials)
  - [Core-hole potentials](#core-hole-potentials)
  - [Converting a UPF file](#converting-a-upf-file)
  - [How the libraries were made, and what to cite](#how-the-libraries-were-made-and-what-to-cite)

**How the solver works**

- [Scientific flow](#scientific-flow)
- [Acceleration policy](#acceleration-policy)
- [Optional ML initial densities](#optional-ml-initial-densities)
- [Optional MLFF initial structures](#optional-mlff-initial-structures)

**The code**

- [Source layout](#source-layout)
- [Modular Python API](#modular-python-api)
- [Tests](#tests)

**Reference**

- [Documentation](#documentation)
- [License](#license)

## Quick start

Linux users: see [Linux installation](#linux-installation) below for Bash commands,
CPU-only setup, and optional C++/OpenMP + NVIDIA GPU acceleration.

Python 3.12 and the repository's `.venv312` environment are recommended on
Windows:

```powershell
git clone https://github.com/QianGroupPage/PARSEC.py.git
Set-Location PARSEC.py
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r src\parsec_python\requirements.txt
```

Place `parsec.in` and its pseudopotentials in one calculation directory:

```text
calculation/
├── parsec.in
├── C_POTRE.DAT
└── H_POTRE.DAT
```

From the repository root, validate an input without building the grid:

```powershell
python src\parsec_python\main.py path\to\calculation\parsec.in --dry-run
```

Run the calculation:

```powershell
python src\parsec_python\main.py path\to\calculation\parsec.in --no-archive
```

The default text result is `parsec.out` beside the input. Unless
`--no-archive` is used, arrays and metadata are also stored in
`parsec_python_results.npz`.

A sphere input may leave `Boundary_Sphere_Radius` out. The radius and the
tolerance of the Hartree boundary are then chosen from the geometry and the
free atoms of the pseudopotential files, for an estimated energy error of
`Domain_Energy_Tolerance` (default `1e-3 Ry`; this is not the SCF criterion
`Convergence_Criterion`). `parsec.out` and `--dry-run` print the choice and
the two input lines that reproduce it; after the SCF every sphere run
reports what its sphere adds to the energy, estimated from the converged
density. An input with a radius keeps its sphere. Its Hartree boundary
values differ from PARSEC's, and from those of earlier versions of this
code, where an estimate from the geometry says PARSEC's are inaccurate;
`Hartree_Boundary_Tolerance: off` in the input restores them
(`PARSEC_FORTRAN_NUMERICS=on` too, with PARSEC 1.5's other numerical rules). With
`PARSEC_DOMAIN_REPORT=0` in the environment its report leaves the estimates
of the sphere out.
See "Sphere radius left to the code" in
[the package README](src/parsec_python/README.md); the switches that came
with it for the GPU drivers, their defaults and the values that restore the
former behaviour are in one table in
[the acceleration README](src/parsec_python/acceleration/README.md).

When `src` is importable, the equivalent package command is:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m parsec_python path\to\calculation\parsec.in --no-archive
```

For example:

```powershell
python src\parsec_python\main.py `
  examples\0d_naphthalene\parsec.in `
  --no-archive
```

### CPU or GPU, and how much of each

The same command runs on a CPU and on a GPU. By default (`--device auto`) it
takes the GPU when CuPy is installed and finds a usable NVIDIA GPU, and the
CPU otherwise. Name the device to be sure of it:

```powershell
python src\parsec_python\main.py parsec.in                 # GPU if one is usable, otherwise CPU
python src\parsec_python\main.py parsec.in --device gpu    # GPU; stops with a message if none is usable
python src\parsec_python\main.py parsec.in --device cpu    # CPU only; no GPU is touched
```

How many GPUs and CPU threads it takes can be named as well. Each choice has
a default and a variable that a job script can set instead of the option; an
option outranks its variable:

| Choice | Option | Default | Variable |
|---|---|---|---|
| Device | `--device auto\|gpu\|cpu` | `auto` | `PARSEC_DEVICE` |
| GPUs | `--gpus N\|all`, or `--gpu-ids 0,2` for particular ones | `all`: every GPU the process can see | `PARSEC_CUPY_DEVICES` |
| CPU threads | `--threads N\|all\|auto` | `auto`: the CPUs the process may use, less four kept free for Python and the GPU driver | `OMP_NUM_THREADS` |

```powershell
python src\parsec_python\main.py parsec.in --device gpu --gpus 2 --threads 16
python src\parsec_python\main.py parsec.in --device cpu --threads all
```

`--gpus` or `--gpu-ids` alone asks for a GPU run. `--threads` sets the team
of the C++/OpenMP kernels (setup and the Hartree boundary on a GPU run, whose
Hartree conjugate gradients run on the GPU since 2026-11-07, and the whole
solver on a CPU run with the native extension); the BLAS of NumPy keeps its
own variables (`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`). A CPU run solves
the orbitals of a cluster or of a cell at the Gamma point in the symmetry
sectors of its point group, as a GPU run does (`PARSEC_CPU_SECTORS`, in the
switch table of `src/parsec_python/acceleration/README.md`), with LDA+U or a
meta-GGA (not the two together) and the hybrids of clusters only (which run on
the accelerated driver, `PARSEC_CPU_HYBRID_SECTORS`); while it solves
them the BLAS takes one thread unless a sector is large
(`PARSEC_CPU_SECTOR_BLAS_THREADS`), and its count is put back afterwards.

What ran is at the top of `parsec.out`, and `--dry-run` prints the same plan
without starting a calculation:

```text
 Execution resources:
 --------------------
 Device            = GPU (auto, the default: a usable GPU was found)
 GPUs              = 2 of 2 visible, index 0,1; all visible, the default
 CPU threads       = 28 of 32 CPUs allowed (affinity of the process); the default: allowed CPUs less 4
```

A GPU run needs an NVIDIA GPU with its driver and CuPy
(`python -m pip install cupy-cuda12x`; see
[step 3 of the Linux installation](#3-add-nvidia-gpu-acceleration-optional),
the same command serves Windows), and is fastest with the
[native extension](#optional-native-extension) beside it. A CPU run needs
neither; with the extension it uses the C++/OpenMP solver, without it SciPy.
Results are in double precision on either device.

On a cluster, ask the scheduler for the CPUs and GPUs and start the same
command inside the job. The defaults count what the job was given, not what
the node has: the GPUs are those the scheduler made visible
(`CUDA_VISIBLE_DEVICES`, which the code never changes; `--gpu-ids` counts
inside it), and the CPUs are those the process is bound to, or fewer where
`SLURM_CPUS_PER_TASK` (or `PBS_NP`, `NCPUS`, `NSLOTS`, `LSB_DJOB_NUMPROC`)
says so. For example with Slurm:

```bash
#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=2
source .venv/bin/activate
python src/parsec_python/main.py path/to/calculation/parsec.in --device gpu
```

One command is one process on one node: it divides the symmetry sectors of
the system among its GPUs. Do not start it with `mpirun` or several `srun`
tasks, which would run the same calculation several times. For several nodes,
and for the settings the multi-GPU solver was measured with, use
`scripts/run_multi_gpu_scf.sh`
([section 5](#5-several-gpus-and-several-nodes)).

### Other options

`--symmetry auto` is the default as well. On the GPU the Hamiltonian and
the eigensolver run in CuPy and, with the native extension, preparation and
Hartree in C++/OpenMP; every selection and every fallback is recorded in
`parsec.out` under "Acceleration backend".

| Option | Meaning |
|---|---|
| `--device auto\|gpu\|cpu`, `--gpus`, `--gpu-ids`, `--threads` | What the calculation runs on (above). |
| `--backend auto\|scipy\|native\|cupy` | Which implementation executes, for controlled comparisons: `scipy` and `native` are CPU backends, `cupy` is the pure GPU backend, and none of the three falls back. `auto` follows `--device`. |
| `--symmetry auto|on|off` | Detect exact supported symmetries, require them, or force the full grid. |
| `--symmetry-cache DIR` | Keep exact-key symmetry maps and operators in `DIR`. No cache is the default (`--no-symmetry-cache` says so explicitly): a first calculation is fastest without one. |
| `--pp-dir DIR` | Search an additional directory for `*_POTRE.DAT`. |
| `--dry-run` | Parse and validate without constructing the grid. |
| `--no-archive` | Write only the text output. |
| `--profile-operator` | Time individual Hamiltonian actions. |
| `--resident` | Submit to a warmed local worker while creating fresh SCF state. |
| `--debug` | Re-raise failures with a traceback. |

## Linux installation

These commands use Bash and a source checkout. Python 3.12 is recommended;
the native extension requires Python 3.10 or newer. A GPU is optional. Neither
the PARSEC Fortran executable nor MPI is needed for this Python solver.

### 1. Create a Python environment (CPU-only is sufficient)

On Ubuntu 24.04 / recent Debian-based systems, install the prerequisites:

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-dev build-essential
```

On other distributions, install the equivalent packages. On a university
cluster without administrator access, use the site's Python/compiler modules
or a user-managed environment instead of `sudo`. Use matching Python development
headers when building the extension for a non-system Python.

```bash
git clone https://github.com/zeyizhang-berkeley/parsec_python.git PARSEC.py
cd PARSEC.py
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r src/parsec_python/requirements.txt
```

If you already have a checkout, skip cloning and enter its root directory.
This installs NumPy and SciPy; CPU calculations are now available:

```bash
python src/parsec_python/main.py examples/h2_canonical_nodg/parsec.in \
  --backend scipy --dry-run
python src/parsec_python/main.py examples/h2_canonical_nodg/parsec.in \
  --backend scipy --no-archive
```

`--dry-run` validates the input without running SCF. The second command writes
`parsec.out` beside the input and replaces an existing log of that name; copy a
case to a new calculation directory when preserving reference outputs.

### 2. Add the C++/OpenMP CPU kernels (recommended)

The extension needs a C++17 compiler with OpenMP and CMake 3.24 or newer.
GCC/G++ on Linux is a suitable toolchain. From the activated environment and
repository root:

```bash
python -m pip install --upgrade "cmake>=3.24" ninja
python -m pip install -v ./src/parsec_python/acceleration/native
python -c "import parsec_accelerated_native as n; print(n.build_info())"
```

Check that `openmp_enabled` is `True`. Rebuild the extension after updating its
C++ sources: this version is meant for extension 0.6.1 (`build_info()['version']`).
With an older build a cluster whose Hartree boundary is raised above order 9
stops with a message that asks for the rebuild, the stencils of the symmetry
sectors are built by a slower NumPy route, and the launch script of section 5
stops at its start, because the GPU Hartree boundary needs the newer
extension. Windows `.pyd` files and Windows wheels cannot be reused on Linux.

```bash
python src/parsec_python/main.py examples/h2_canonical_nodg/parsec.in \
  --backend native --no-archive
```

The repository-root `pyproject.toml` also builds this extension: `pip install .`
is **not** an installation of the Python solver package. Use the launcher above,
or make the source directory importable for module/API use:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m parsec_python path/to/calculation/parsec.in --no-archive
```

### 3. Add NVIDIA GPU acceleration (optional)

First ensure the NVIDIA driver works, then choose a compatible CuPy/CUDA build.
For CUDA 12.x, with a suitable installed CUDA Toolkit:

```bash
nvidia-smi
python -m pip install cupy-cuda12x
```

If you do not have a system CUDA Toolkit, current CuPy releases also offer
`python -m pip install "cupy-cuda12x[ctk]"` to install CUDA component dependencies
in the environment; a compatible NVIDIA driver is still required. Choose one
installation route and do not install conflicting CuPy distributions together.
The CUDA version displayed by `nvidia-smi` describes driver capability, not
proof that a CUDA Toolkit is installed. See the
[official CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)
for driver/runtime compatibility and other CUDA versions.

Check device access and a small FP64 calculation:

```bash
python -c "import cupy as cp; print(cp.__version__); print('devices:', cp.cuda.runtime.getDeviceCount()); x = cp.arange(10, dtype=cp.float64); print('sum:', x.sum().item())"
```

With CuPy installed the default (`--device auto`) already takes the GPU.
Ask for it by name to have the run stop, instead of falling back to the CPU,
if the GPU cannot be used:

```bash
python src/parsec_python/main.py examples/h2_canonical_nodg/parsec.in \
  --device gpu --no-archive
```

`Execution resources:` in `parsec.out` names the device, the GPUs and the CPU
threads. With the native extension installed as well this is the **hybrid**
policy: `Acceleration backend:` reports `Selected backend = cupy` and
`hartree_backend = native`. Explicit `--backend cupy` is a different
comparison policy (everything in CuPy), not a synonym for a GPU run.
Set `Output_Level: 2` in `parsec.in` for full backend diagnostics; SCF output
and final timing tables remain available at the default level `1`.

AMD ROCm support in CuPy is experimental and does not establish support for
this solver's custom GPU kernels. These GPU instructions target NVIDIA CUDA;
an AMD CPU can still run the CPU/OpenMP path normally.

### 4. Threads, new terminals and clusters

In a new terminal, return to the checkout and activate the Linux environment:

```bash
cd /path/to/PARSEC.py
source .venv/bin/activate
```

Linux uses `.venv/bin/activate`, not Windows `Scripts/Activate.ps1`; the launcher
uses the active Linux interpreter. Do not share a Windows virtual environment
with Linux/WSL.

The native default is the number of CPUs the process may use minus four, with
a minimum of one thread; individual small kernels may use fewer workers. Name
the number when needed (`--threads all` takes every allowed CPU):

```bash
python src/parsec_python/main.py path/to/calculation/parsec.in --threads 8 --no-archive
export OMP_NUM_THREADS=8  # the same from the environment; --threads outranks it
```

On a cluster, request CPU/GPU resources with the site's scheduler before running
jobs; ["CPU or GPU, and how much of each"](#cpu-or-gpu-and-how-much-of-each)
has a job script. The defaults follow the allocation: the CPUs the process is
bound to (or `SLURM_CPUS_PER_TASK` and its like where a site does not bind
its jobs) and the GPUs the scheduler made visible; the "Execution resources"
lines of `parsec.out`, or of `--dry-run` inside the job, say what was found.
Do not use `mpirun` to launch this single-process command: that would start
independent calculations, potentially writing to the same files, rather than
distribute one SCF calculation.

For a new-system timing comparison, run without `--resident` and without
`--symmetry-cache`: no symmetry cache is read or written unless that option
names a directory. A cache pays only for repeated calculations of the same
structure and grid; `src/parsec_python/acceleration/README.md` gives the
measured figures. CuPy compilation/driver caches are separate, so this is
not a guarantee of a completely cold GPU runtime.

### 5. Several GPUs and several nodes

`scripts/run_multi_gpu_scf.sh` runs one SCF calculation of an isolated system,
or of a bulk cell at the Gamma point, on the GPUs of one node or of several
nodes, one MPI rank per node, with the launch settings the multi-GPU solver
was measured with (1 to 16 A100 80 GB GPUs). Most of these settings are not
defaults of the code: started without them, a calculation takes slower
routes. The script needs the native extension, CuPy and mpi4py built with the
MPI of the machine, and runs inside an existing Slurm allocation; call it by
its path in the checkout rather than handing it to `sbatch`:

```bash
scripts/run_multi_gpu_scf.sh parsec.in output_directory
scripts/run_multi_gpu_scf.sh --nodes 1 --gpus-per-node 2 parsec.in output_directory
```

The first form uses every node of the allocation with four GPUs each. A run
without point-group symmetry, such as molecular dynamics, has a single
symmetry sector; on several nodes add `--rank-per-gpu`, which starts one rank
per GPU that share its orbitals (C1653H508 MD: 40.5 s per step on one node,
23.0 s on four), or name `Eigensolver: chebff`, with which the first form
shares them too, every rank over the GPUs of its node
(`PARSEC_MPI_NESTED_SHARING`; its exchanges between nodes pass GPU arrays to
MPI where mpi4py links Cray MPICH's `libmpi_gtl_cuda`, built with
`craype-accel-nvidia80` loaded, and go through the host otherwise).

A bulk cell (`Boundary_Conditions: bulk`) runs at the Gamma point with real
orbitals, an orthorhombic cell, no spin and a native LDA or GGA, as one
sector whose orbitals all ranks share; on several nodes launch it with
`--rank-per-gpu` (bulk diamond with 5,832 atoms: 308 s on 16 A100,
`examples/3d_diamond_benchmark`). K-points of a cell run under
`python -m parsec_python.main parsec.in --mpi` (k-point pools, "Several GPUs
and nodes for one large eigenproblem (MPI)" below); spin, hybrids,
meta-GGAs, oblique cells, wires, slabs and the forces of a cell go to
`main.py`, and the runner refuses them by name. A spin-polarized cluster
or bulk cell at the Gamma point runs its single point, and its forces and
relaxations that keep the symmetry sectors (`PARSEC_SPIN_SECTOR_FORCES`), on
several ranks, and its molecular dynamics, manual movements and the other
forces and relaxations that use no point group (`Move_Flag` fixing atoms of a
cell, or those of a cluster under `PARSEC_MOVE_FLAG_SUBGROUP=off` or where
only the identity respects them; `Ignore_Symmetry`, `--symmetry off`) as one
sector of the identity of both channels whose basis the ranks share. Spin runs
on the runner need `PARSEC_CUPY_DISTRIBUTED_FILTER=0`, which overrides the 1
of `scripts/run_multi_gpu_scf.sh`.
`src/parsec_python/acceleration/MULTI_GPU.md` ("Several nodes", "Periodic
cells at the Gamma point on several nodes") lists the settings and says
which ones the solver chooses for itself.

### Troubleshooting

- **`No module named parsec_python`:** use `python src/parsec_python/main.py ...`
  from the repository root, or set `PYTHONPATH` as above. Installing the native
  extension alone does not install the Python package.
- **Missing Python headers, compiler or OpenMP:** install the matching development
  headers and a C++17/OpenMP toolchain; check the verbose build output. Avoid
  `-ffast-math` when modifying build flags.
- **CuPy import/NVRTC/CUDA library errors:** check the active environment, driver,
  CuPy distribution and CUDA library paths. On clusters, load the appropriate
  CUDA module; `nvidia-smi` succeeding is not a complete kernel test.
- **The run used the CPU although the machine has a GPU:** `Execution
  resources` in `parsec.out` gives the reason (CuPy missing, no visible
  device). `--device gpu` makes such a run stop with that reason instead.
- **Unexpected SciPy fallback:** examine the printed fallback reason and verify
  the native and CuPy imports separately. `auto` can fall back; `--device gpu`
  and an explicit `native` or `cupy` backend fail if what they name is
  unavailable.
- **Out of GPU memory:** try `--device cpu` or a machine with more memory.
  Do not silently coarsen the grid or loosen convergence to make a job fit.

## Optional native extension

The C++/OpenMP extension is optional but recommended for fastest automatic
execution. Its source is in `src/parsec_python/acceleration/native`. A built
wheel can be installed into `.venv312` with:

```powershell
python -m pip install --force-reinstall --no-deps `
  src\parsec_python\acceleration\native\dist\parsec_accelerated_native-*.whl
```

Verify the loaded binary:

```powershell
python -c "import parsec_accelerated_native as n; print(n.__file__); print(n.build_info())"
```

The OpenMP default uses the logical processors the process may use minus four
unless `--threads` or `OMP_NUM_THREADS` names the number.

## Pseudopotentials

PARSEC.py reads norm-conserving pseudopotentials in PARSEC's `*_POTRE.DAT`
format. The repository ships libraries of them for the whole periodic table
in [`src/pp_generation`](src/pp_generation/README.md).

### Libraries in this repository

| Library | Content | Location |
|---|---|---|
| Ground state | 102 elements (H–No) for PBE, 101 for LDA (CA) | `src/pp_generation/NCPPs/{PBE,CA}/<Element>/` |
| Core hole | One potential per core shell, generated with one electron removed from that shell. All elements, 1704 potentials. | `src/pp_generation/CoreHole_NCPPs/{PBE,CA}/<Element>/<Element>-<shell>/` |

Every potential comes in three formats: `PARSEC/` for this solver, `UPF/` for
Quantum ESPRESSO and ARES, and `FHI/` (the FHI98PP table). Its input, log and
test reports are in `diagnostics/`. Each library has a `manifest.csv` with one
row per potential and a README that says what was chosen and what was checked:
[ground state](src/pp_generation/NCPPs/README.md),
[core hole](src/pp_generation/CoreHole_NCPPs/README.md).

### Using a library potential

Point `--pp-dir` at the `PARSEC` folder of each species (or copy the
`*_POTRE.DAT` files beside `parsec.in`) and paste the lines of
`PARSEC/parsec_atom_type.in` into the species block of `parsec.in`:

```text
Atom_Type: Si
Element_Symbol: Si
Pseudopotential_Format: martins_new
Local_Component: d
Atomic_Energy_Correction: -572.190341 Ry
```

`Local_Component` is the channel that passed the ghost-state test; do not
replace it by another one without testing. Without a `Cubic_Spline` line the
tables are interpolated with PARSEC's cubic spline, and the projectors of a
table converted from UPF are zero beyond its cutoff radii, as in the UPF file:
the energy is then a smooth function of the positions and the forces are its
slope. `PARSEC_CUBIC_SPLINE_DEFAULT=off PARSEC_PROJECTOR_TAIL=off` (or
`Cubic_Spline: .false.` where no table has such a tail) give PARSEC 1.5's
linear interpolation, and `PARSEC_FORTRAN_NUMERICS=on` all of PARSEC 1.5's
numerics at once (also its quadrature of the Kleinman-Bylander denominators,
its CA correlation and the tables sampled as the files give them, where this
code filters the local potential and the projectors to the grid by default,
`PARSEC_LOCAL_FILTER=all`). Use `Correlation_Type: pbe` with
the potentials of `PBE/` and `Correlation_Type: ca` with those of `CA/`; the
self-consistent hybrid functionals (`pbe0`, `hse06`, `b3lyp`, `hf`, ...; see
[the package guide](src/parsec_python/README.md#self-consistent-hybrid-functionals))
read those of `PBE/`.

### Generating further potentials

`pp_generation` is an interface to an installed FHI98PP or ATOM for generating
and ghost-checking a potential and converting it; neither program is
distributed here. The input of every library potential is in its
`diagnostics` folder.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pp_generation Ni --backend fhi98pp --xc pbe --format parsec -o generated/Ni
```

See [its README](src/pp_generation/README.md).

### Core-hole potentials

A core-hole potential describes the atom whose core electron has been
removed, for the calculation of core-level binding energies. It is generated
with the same `lmax`, cutoff radii and local channel as the ground-state
potential of the element, so the two differ only by the hole. In `parsec.in`
the excited atom gets its own `Atom_Type` (for example `Si-2p`) with
`Element_Symbol: Si`; with the photoelectron removed, add `1 e` to
`Net_Charges`. The binding energy is the difference of the two
reference-corrected all-electron totals that the solver prints.

### Converting a UPF file

```powershell
python src\tools\upf_to_parsec.py input.UPF output_POTRE.DAT
```

### How the libraries were made, and what to cite

The potentials are Troullier–Martins potentials in the scheme of **FHI98PP**.
They were generated with a Python port of that program, which is not part of
this repository, and every one (1907 in all) was regenerated with the FHI98PP
program itself from the same input: all are reproduced, with tables agreeing
to 4e-9 and identical ghost-state verdicts. For work that uses them, cite

> M. Fuchs and M. Scheffler, Comput. Phys. Commun. **119**, 67 (1999)

together with the references listed in
[`src/pp_generation/README.md`](src/pp_generation/README.md#citing).

The potentials have been used in a molecule only for H, C and F; those of the
lanthanides and actinides, which have the f shell in the valence, are untested
starting points. The library READMEs list what is missing (Lr; Ho for CA; some
core holes of Ce, Th, Es, Fm and No).

## Scientific flow

The isolated single-point workflow is:

1. Parse the atomic geometry and numerical settings from `parsec.in`.
2. Read each species' `*_POTRE.DAT` file.
3. Center the cluster and build its spherical or box-shaped Cartesian grid.
4. Construct the high-order finite-difference representation of
   `-nabla^2`.
5. Interpolate and superpose local ionic potentials; build separable
   Kleinman--Bylander nonlocal projector factors.
6. Build the selected SAD, file, SCDP, or ChargE3Net starting density on the
   exact DFT grid and normalize the electron count.
7. Detect exact supported spatial symmetry and, when useful, construct
   representation-sector operators.
8. For each SCF iteration, solve Poisson's equation for `V_H`, evaluate
   `V_xc`, apply

   `H = -nabla_FD^2 + V_ion,local + V_H + V_xc + V_NL`,

   filter/diagonalize the occupied subspace, rebuild occupations and density,
   mix the effective potential, and evaluate the energy.
9. Stop according to the translated PARSEC convergence criterion or
   `Max_Iter`, then write the PARSEC-shaped report.

The Hamiltonian and nonlocal potential remain matrix-free during iterative
eigensolution. Static terms are prepared once; only density-dependent local
fields change during SCF.

## Preparing a large periodic cell

The reference preparation of a periodic cell (local ionic potential, Kleinman-Bylander projectors, atomic
densities) measures the distance of every grid point to every atom image, so it costs atoms x grid points x
images: about 35 s for 64 atoms (47k points) and, extrapolated, almost two hours for 864 atoms (630k points).
With `parsec_python.acceleration` imported (the `parsec_python.main` entry point does) the projectors and
densities visit only the grid points inside the support radius of an atom (same rows and values as the scan),
and the local potential is evaluated as an Ewald split whose reciprocal part is one FFT of the structure
factor (the Gaussian width is chosen so the series ends below the Nyquist frequency of the grid, which makes
it exact on the grid). The 864-atom cell is prepared in about a minute. The potential equals the direct sum
once that sum is converged; the direct sum at its default tolerance leaves out images that still contribute a
few 1e-6 Ry, so the two differ by that much (`acceleration/tests/test_periodic_setup.py`). Both replacements
are for the orthorhombic grid with one spacing (with its shift, 0.5 steps unless `Ignore_Symmetry` or the
`Grid_Shift` block of PARSEC 1.5: the index boxes and the FFT phases follow it); Fortran's general grid (oblique
cells, a step per lattice direction) and the wire/slab grids keep the direct scan and the direct Ewald sum. Where the FFT
potential is used, the periodic local forces differentiate the converged Ewald sum
(`V_ion.ewald.local_potential_tolerance`), so that they stay the derivative of the energy the SCF computed (with
the default truncation they missed about 1e-7 Ry/bohr in a Si2 cube and 5e-7 in the Si8 cube).

Since 8 November 2026 the other parts of the preparation scale to thousands of atoms as well (bulk diamond,
`examples/3d_diamond_benchmark/profile_setup.py`, one A100 node, the stages of `prepare_periodic_single_point`):

- **Ewald ion-ion energy and forces** (`V_ion/ewald.py: ewald_ion_ion_terms`): the real-space terms over the atom
  pairs within the cutoff (a k-d tree of the images of the atoms within the cutoff of the cell, any cell shape) and
  the reciprocal terms from the structure factors on a box of reciprocal vectors (a product of one phase factor per
  lattice direction, one matrix product per block of atoms), with the Ewald parameter of least estimated cost and
  both truncations at 1e-18. 4,096 atoms: 0.5 s instead of 197 s for the sum over every translation and atom pair,
  the same energy to 6e-14 relative (the old sum's own truncation).
- **Projectors**: one radial spline per species and channel (it was rebuilt for every image) and only the images
  whose support reaches the grid: the same operator, 10 times faster.
- **Local ionic potential**: the image balls of the atoms on worker threads (`PARSEC_PERIODIC_SETUP_THREADS`, else
  `OMP_NUM_THREADS`), added in the batches of the single-thread loop: the same potential bit for bit.
- **Atomic densities** (the SAD start and the core density of an orthorhombic bulk cell): on the GPU where one is
  usable (`acceleration/V_ion/periodic_device.py: device_bulk_atomic_density`), every grid point adding its terms in
  the order and with the floating-point operations of the host's image blocks (no fused multiply-add): the same
  density bit for bit (`--device cpu` keeps the host sum).
- **Gradient matrices** (the `-2 i k.grad` term of k-points, band structures, meta-GGAs) are built where they are
  read (`SCF.pbc.LazyGradient`): a Gamma-point run never holds them.

Bulk diamond on one A100 node (CPUs shared with other runs): 2,744 atoms, 2.0 M points 102 s -> 26 s; 4,096 atoms,
3.0 M points 297 s -> 37 s (before the device densities), of which the atomic density 18 s, the local potential 9 s,
the finite-difference matrices 7 s, the projectors 3 s and the Ewald energy 0.5 s; a rank that shares the basis
(projectors and Laplacian only) 34 s -> 7 s.

## Averages of the potential of a periodic cell

A 3-D periodic cell takes PARSEC 1.5's two conventions for the constant parts of its potential (since 8 November 2026):

- **The local ionic potential has a zero average.** PARSEC builds it in G space without its `G = 0` term
  (`ionpbc.f90`: `vionz(1) = 0`) and puts the average into the energy, `E_alpha = (N_e/Omega) sum_a alpha_a` with
  `alpha_a = int (V_a + 2 Z/r) d^3r`. This code keeps its real-space Ewald split as the construction
  (`Periodic_Local_Potential: g_space` is Fortran's) and removes the average of the split
  (`SCF.pbc.zero_average_local_potential`), `sum_a alpha_a/V - 2 Z_tot/V^(1/3)`: its Ewald parameter
  `sqrt(pi)/V^(1/3)` shrinks with the cell, and the average was -9.5 n^2 Ry for n^3 conventional cells of
  diamond (-37 Ry for 64 atoms, -608 Ry for 4,096), with all the eigenvalues. The energy takes Fortran's
  `E_alpha` (the `Alpha Energy` of the report) in place of the term that cancelled that constant. On the grid the
  average is zero up to the sampling of the short-ranged pieces (4e-4 Ry for carbon at 18 points per 3.567 A).
- **`Zero_Average_Vxc`** (PARSEC's `potshift`, the average of `V_xc` removed at every evaluation) is the default
  of an unpolarized collinear 3-D cell; `Zero_Average_Vxc: .false.` restores the earlier potential. A
  spin-polarized cell keeps it off unless the input asks for it (each channel losing its own average moves the
  channels against each other: other occupations and another energy of a magnetic cell); wires and slabs never
  take it (Fortran applies it for `pbc%per == 3` only).

Neither changes the total energy, the density or the forces: the band energy loses `N_e` times each average and
the double-counting terms give it back (bulk diamond, 8 atoms: the total energy within 2.4e-13 Ry and the same 17
SCF iterations; the density within 2e-9, the SCF path). The eigenvalues and the Fermi level lose both averages
(+10.30 Ry for those 8 atoms: 9.35 from the local potential, 0.95 from `V_xc`) and now compare with Fortran's.
Outputs written before the change print the earlier eigenvalues, and a `parsec.dat` written before it holds a
potential with the earlier constants.

### Total energies of a periodic cell against PARSEC 1.5

Two choices of this code give a periodic cell another total energy than PARSEC 1.5 on the same grid (the same
spacing and `Grid_Shift`, the same state). Neither is an error of either code; both differences shrink as the grid is
refined. Measured on A100 against a 1.5 build (bcc Mn2, a 5.40 bohr, and bcc Fe2, a 5.42 bohr, at the Gamma
point; O2 in a 10 bohr cell; diamond Si8, a 10.26 bohr; POTRE pseudopotentials without core correction; 1.5
restarted from this code's `parsec.dat` so that both converge in the same state):

- **The local potential.** The default builds it in real space (the Ewald split above), 1.5 in G space up to the
  grid's frequencies. At h 0.22 bohr the totals differ by 1.4 mRy (FM Mn2), 15 mRy (FM Fe2, 1000 K) and, at
  h 0.30, 7 mRy (O2); at h 0.15 the Fe2 difference is 0.17 mRy. `Periodic_Local_Potential: g_space` and
  `Periodic_Alpha_Term: fortran` take 1.5's construction: with the LDA (CA) the totals then agree within 7e-6 Ry
  (Si8; non-magnetic and FM Mn2, the same tables labelled for CA).
- **The PBE potential.** This code's PBE potential is the derivative of its discrete energy
  (`V_xc/pbe.py`, `V_xc/pbe_spin.py`); 1.5's `Correlation_Type: pbe` evaluates the continuum formula, whose SCF
  fixed point is not the minimum of that energy, so this code ends lower. With the G-space options above:
  Si8 1.9e-5 Ry, non-magnetic Mn2 0.16 mRy, O2 0.19 mRy, FM Fe2 0.10 mRy, and 3.3 mRy for FM Mn2
  (11 of its 14 valence electrons in one channel) at h 0.22, 1.6 mRy at h 0.18. 1.5's `Correlation_Type: wb`,
  the variational potential, gives this code's results without spin (Si8 within 4.8e-6 Ry, non-magnetic Mn2
  6.6e-6); its spin-polarized `wb` does not converge on these cells.

A spin-polarized cell of 1.5 also removes the average of `V_xc` from each channel (its `potshift`; here
`Zero_Average_Vxc: .true.`, off by default for spin), which moves the channels against each other: from the
ferromagnetic start of Mn2 (+0.5 on both atoms) 1.5 ends in a state of moment 2 (-56.6097 Ry) instead of the state
of moment 8 (-57.0084 Ry) that it keeps when restarted there, and this code with `Zero_Average_Vxc: .true.` does
the same.

## SCF of large bulk cells

A bulk cell takes `Smart_Subspace: .true.` by default (since 8 November 2026; `Subspace_Lower_Bound: monotone`
restores the earlier PARSEC's rule, `Smart_Subspace: .false.` selects PARSEC 1.5's adaptive one).  PARSEC's later-SCF filter clips its lower bound at
0 Ry, which suits clusters (their unwanted states start near the vacuum level) but not a bulk cell, whose
eigenvalues lay tens of Ry below 0 with this code's periodic potential before its averages were removed (bulk
diamond: -37 Ry at 64 atoms, -84 Ry at 216; [Averages of the potential of a periodic cell](#averages-of-the-potential-of-a-periodic-cell)): the filter then barely separates the occupied states from the conduction band, and the SCF test is met
while the energy is still far off (512 atoms: 65 iterations, 4.9 mRy/atom high; 1,000 atoms: 104 iterations, 13.9
mRy/atom high).  PARSEC 1.5's smart bound gives 8, 10, 16 and 17 iterations for 64, 216, 512 and 1,000 atoms, within
0.002 mRy/atom of the converged energy (see
[the package README](src/parsec_python/README.md#bulk-cells-the-subspace-lower-bound)).  Preconditioners of the
mixing, Kerker's filter and the LDOS step of Herbst and Levitt (`Mixing_Preconditioner: kerker` or `ldos`, opt-in),
are available for cells, slabs, wires and clusters; by default a 3-D cell whose state screens as a metal at its
longest wavelengths (large and long metal cells, measured by the run from its levels) takes Kerker's filter at its
own Thomas-Fermi wavevector, and every other cell mixes without one; see
[the package README](src/parsec_python/README.md#preconditioners-of-the-mixing-kerker-ldos).

## Parallel k-points, band paths and GPUs (periodic systems)

The eigenproblems of different k-points (and spin channels) are independent: only the Fermi
level and the density couple them. A periodic SCF with k-points, and every point of a band path,
is therefore spread over workers (`src/parsec_python/acceleration/Parallel`, installed into the serial reference drivers of `SCF/kpoint_solver.py`) that each keep the Bloch projectors, eigenvectors and Ritz
subspaces of their own k-points; only potentials, eigenvalues and summed densities cross between
them. This covers the scalar, spin-polarized, spin-orbit, spin-orbit + collinear-spin and
non-collinear drivers and the `bandstruc` calculation. The results are the serial ones up to
round-off (the eigenvalues of a k-point are the same computation; densities differ only by the
order of the sum over k-points).

```bash
python -m parsec_python.main parsec.in --kpoint-workers 8          # CPU worker threads
python -m parsec_python.main parsec.in --kpoint-workers auto       # default: half the CPUs
python -m parsec_python.main parsec.in --device gpu                # GPUs, see below
python -m parsec_python.main parsec.in --device cpu                # never touch a GPU
```

or the environment variables `PARSEC_KPOINT_WORKERS` (`auto` or a number; `auto` stays serial for a
single k-point and for small grids) and `PARSEC_KPOINT_BACKEND` (`cpu`, `cupy`, `auto`, `numpy-device`; an explicit override of `--device`).
The workers are threads of one process, as in the multi-GPU solver (there is no `fork`, which is
unsafe after the native OpenMP kernels or a CUDA context exist); the NumPy/SciPy/BLAS kernels release
the GIL, and each worker runs a single-threaded BLAS (a multi-threaded BLAS called from several threads at once gave wrong eigenpairs on Linux and an access violation on Windows; every BLAS library gets its former thread count back when the pool closes, so an `OPENBLAS_NUM_THREADS` of the launch is kept; the libraries are found on Linux and Windows, not on macOS). The sparse Bloch operators are
memory-bandwidth bound, so the gain depends on the machine: 2.9x for 8 workers and 1.9x for 4 on a
4-P-core + 8-E-core laptop (4-atom Co, 28^3 grid, 44 spinor states, 8 k-points, 3 SCF iterations),
more on a server with more memory channels. Memory grows with the number of workers only through
each worker's own k-points.

**GPUs.** `--device gpu` (the default `--device auto` uses CuPy when it works, else the CPU; `--device cpu`
never does; `--gpus`/`--gpu-ids` choose the devices) puts the Bloch Hamiltonian, including the spin-orbit and Zeeman terms, and the whole
Chebyshev filter on the GPU, which is where almost all the matrix-vector products are. One worker
thread drives each CUDA device (`PARSEC_CUPY_DEVICES=auto|current|0,1,...` as in the multi-GPU
solver), and the k-points are dealt out round-robin. In an SCF the Ritz subspace of every k-point
stays on its device and each later SCF step (the SUBSPACE step: filter, QR, Rayleigh-Ritz) runs
there; the first solve is CHEBFF on the device, and for `Eigensolver: chebdav` it is CHEBFF with extra cycles
until CHEBDAV's residual test (`Diag_Tolerance`, relative to the largest Ritz value) is met or
`PARSEC_KPOINT_EXTRA_CYCLES` (default 24) extra cycles were made: the device counterpart of CHEBDAV
(`PARSEC_KPOINT_FIRST_SOLVE=chebdav` runs the host CHEBDAV with the device filter instead). The same cap bounds
the later SUBSPACE passes with which the opt-in `PARSEC_SPIN_FIRST_SOLVE=auto` continues the CHEBDAV first solve
of each channel of a spin loop on the one-device full grid of the accelerated driver, to the same test. The same
converged first solve serves every k-point of a band path, with the existing retry from another random
start when the residual stays above the band tolerance. The eigenvectors come to the host only to form
the density. If the subspaces of a worker's k-points would take more than 75% of the device memory they
stay on the host between solves (`PARSEC_KPOINT_STATE_STORAGE=auto|device|host`).
This device eigensolver is another path to the same SCF, so it agrees with the CPU to the convergence of
the SCF, not to round-off: on A100 with `Convergence_Criterion` 2e-5 (a gold cell, four k-points, the five
drivers) the total energy within 3e-10 Ry and the eigenvalues within 1.1e-5 Ry, with 2e-3 the
eigenvalues within 5.1e-4 Ry, after a different number of SCF steps at times.
`PARSEC_KPOINT_SOLVER=host` restores the former route (host eigensolver, only the filter on the
device), which equals the CPU to round-off; `Eigensolver: arpack` and `diagla` always take that route (they are host eigensolvers; the device
solver implements CHEBFF and CHEBDAV), and `Dynamic_Diag_Tol` hands the tolerance of every iteration to the
device workers (the residual test of the converged first solve). LDA+U keeps the k-point eigenproblems on the
CPU workers (the device operator has no LDA+U term). The k-point drivers print an `SCF timing analysis` (initial potentials, diagonalization,
density, Hartree, XC, mixing), the diagonalization time of every iteration and a `K-point solver detail`
block (worker start-up, Bloch projectors, operator upload, eigensolver, eigenvector download and the
device eigensolver's own seconds and counters, summed over the workers). Since 2026-11-21 the line
`kpoint_symmetry_detection`, the cell group of the k-point sectors and the atom tolerance it was built at, or why
there are none, is written at every `Output_Level` when the k-point solver is made, before the first SCF iteration,
and again at the head of that block (acceleration README, "The sectors of a k-point"). A Gamma-only periodic
spin-polarized run (no `Kpoint_Method`) goes through the 1x1x1 k-point driver when the k-points run on a
device, because the Gamma-point spin driver has no device path (since 2026-11-19 a single point of a bulk
orthorhombic cell with a native LDA or GGA takes the Gamma sector route of the accelerated driver instead,
`PARSEC_GAMMA_SPIN_SECTORS`, acceleration README "Spin-polarized cells at the Gamma point"); `python -m parsec_python.acceleration.benchmarks.check_kpoint_solver` times the two routes on
an input. Static matrices (Laplacian, projectors) are uploaded
once per device; an SCF step uploads only the local potential and fields. The host BLAS runs one thread per device worker.
`python -m parsec_python.acceleration.benchmarks.check_gpu_kpoints` compares the device operator, the filter, a short non-collinear
spin-orbit SCF and a short band path against the CPU and times them; run it first on a GPU node.
It needs `cupy`; `--backend numpy-device` runs the same device code on the host. This is a first
version of the GPU path: `check_gpu_kpoints` passes on an NVIDIA A100-SXM4-80GB with CuPy 14.2.0
(operator, filter, a short non-collinear spin-orbit SCF and a band path against the CPU); other
devices and multi-GPU runs have not been checked yet.

### Several GPUs and nodes for one large eigenproblem (MPI)

A k-point or non-collinear basis that does not fit one GPU (a two-component basis of a few thousand
states on a few million grid points is hundreds of GB) is split by blocks of grid rows over the GPUs of
several nodes. Start one MPI rank per GPU and add `--mpi` (or `PARSEC_MPI=1`; needs `mpi4py`):

```bash
srun --nodes=3 --ntasks=12 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none \
    python -m parsec_python.main parsec.in --mpi --device gpu --gpus 4
```

Rank `r` holds rows `[start_r, stop_r)` of every orbital, of the finite-difference matrices, of the
projectors and of the local fields, and picks the GPU of its local index. Applying the Hamiltonian
exchanges the halo rows of the stencil with the neighbouring ranks and sums the overlaps with the
projectors (and the spin-orbit projectors) over the ranks. Each stencil matrix is split into the part on
the local rows and the part on the halo rows: the exchange is started, the local part is applied while it
runs, and the halo part is added when the rows have arrived. The two spin components are applied as one
block, so a spinor application makes one exchange and one projector sum. Orthonormalization is a shifted Cholesky QR
of the summed Gram matrix, the Rayleigh-Ritz projection and the residuals are summed `states x states`
matrices, and the root's eigenvalues and rotations go to every rank. The SCF driver is replicated on
every rank (the ranks compare a checksum of the potentials every iteration and stop with a message
should they ever diverge; ranks that compute on different kinds of device, a GPU on some and the CPU on others,
would diverge in the last bits of their sums, so the command line stops such a launch before it reads the
input, `acceleration/Parallel/device_agreement.py`); the density is formed from the local rows and joined on every rank, and only
rank 0 writes the log and the archive. Wavefunctions are not gathered. The tasks of a job (k-points,
spin channels) are solved one after the other, each over all the ranks; the independent points of a band
path are dealt out to the ranks instead.

A GPU needs about twice the local rows of one subspace plus a few `states x states` matrices, so a basis
of `B` GB needs at least `2B/(0.92 x GPU memory)` GPUs; the run stops with that number if the GPUs are
too few. The halo rows and the sums go through the host unless the MPI library is CUDA aware and
`PARSEC_MPI_CUDA_AWARE=1` (Cray MPICH also needs `MPICH_GPU_SUPPORT_ENABLED=1`): then they go between the GPUs and
the halo exchange overlaps the local product. Without GPU-aware MPI the exchange cannot overlap much, because
the copy to the host is synchronous. The log's eigensolver detail gives the time rank 0 spent packing,
waiting for halo rows and summing over the ranks.
`acceleration/tests/test_kpoint_mpi.py` runs the distributed operator, the drivers and the command line
on 2 and 3 ranks (the device code on the host) against the single-process solver; it has not been run on
GPUs or on more than one node. Because no rank holds whole orbitals, `--mpi` refuses (input error) LDA+U,
`Eigensolver: arpack`/`diagla`, forces, relaxation and molecular dynamics of periodic runs at the Gamma point
alone, with spin, with spinors or with a hybrid functional, the Ylm-projected DOS and `Output_GW`; a
non-collinear cluster's `parsec.dat` is written without wavefunction records, and so is that of a k-point run
(with a NOTE; without `--mpi` it holds the selected states of every k-point). The forces of the scalar k-point
SCF (a cell sampled beyond the Gamma point) run with `--mpi` since 2026-11-17: the nonlocal force is a sum over
the states, so every rank of a k-point pool adds the terms of its columns (of the sectors of its k-points, made
whole on its GPU 32 states at a time) and the parts are summed over the ranks; relaxations and molecular dynamics
take them, rank 0 writes their files.

## Band structures (periodic systems)

A `bandstruc` block adds a non-self-consistent band structure after the SCF, as in
Fortran PARSEC's `calc_bands`. Each line is a path segment in *relative*
(reciprocal-lattice) coordinates followed by a label, and `bandstruc_points` is the number of
k-points on the shortest segment (default 20); longer segments get proportionally more, so the
density along the path is constant. Without the keyword a segment's share is truncated to an
integer, as before; a written `bandstruc_points` rounds it to the nearest integer, as PARSEC 1.5
does (1.5's own default is 100). `Bands_FF_MaxIter` (PARSEC 1.5) sets the CHEBFF filter cycles of
the band k-points (default `FF_MaxIter`); since 2026-11-21 a k-point whose bands have not reached
CHEBDAV's residual test with `Diag_Tolerance` after them takes more cycles until they do, at most
`PARSEC_KPOINT_EXTRA_CYCLES` (24) more (`PARSEC_BAND_CONVERGENCE=auto`; `off` keeps PARSEC 1.5's
fixed cycles). A k-point solved on the whole grid then carries a working buffer of 60 % of its states, so that its top
levels converge within those cycles (`PARSEC_BAND_BUFFER`; `off` and the host CHEBDAV keep `Subspace_Buffer_Size`),
and a k-point that still misses the test is named in a WARNING with its largest residual:

```
begin bandstruc
1 0.0 0.0 0.0   0.5 0.0 0.0   gamma-X
2 0.5 0.0 0.0   0.5 0.5 0.0   X-M
3 0.5 0.5 0.0   0.0 0.0 0.0   M-gamma
end bandstruc
bandstruc_points 20
```

The Hamiltonian follows the SCF mode, so the same block gives scalar, collinear spin-polarized
(up and down channels), self-consistent spin-orbit (`SO_from_scratch` with `SO_PSP`),
spin-orbit plus collinear spin, and non-collinear bands. Running the same input with and
without the spin-orbit switches gives the effect of spin-orbit coupling. The perturbative
spin-orbit route (`Spin_Polarization` with `SO_PSP` but no `SO_from_scratch`) is rejected for
bands.

At each k-point the Bloch Hamiltonian is built from the converged SCF potential and solved from
scratch by the SCF's first eigensolver (`Eigensolver`, default `chebdav`, which converges to
`Diag_Tolerance`; `chebff` only applies `FF_MaxIter` filter cycles and can leave the upper bands
poorly converged). The log reports the largest residual `|Hv - ev|` and warns when the bands are
not converged.

CHEBDAV adds `Matvec_Blocksize` vectors per step and, at a highly symmetric k-point whose
degenerate level is larger than that block (an 8-fold level in a folded cubic cell, 16-fold with
spin-orbit), can leave reported bands unconverged. This is an extension beyond Fortran: such a
k-point is re-solved with a larger block and a new random start (up to five attempts, keeping the
smallest residual), and the log and archive record how many k-points needed it.

The converged SCF potentials are stored in the SCF archive (`parsec_python_results.npz`), which is
written before the band step. To recompute bands (another path, `States_Num`, solver settings)
without repeating the SCF, pass the archive back with `--bands-from` (the log goes to
`parsec_bands.out`, so the SCF log is kept):

```bash
python -m parsec_python.main parsec.in --bands-from parsec_python_results.npz
```

Outputs (written next to `parsec.in`):

* `bands.dat` and `bands_plot.dat` in Fortran's formats (eigenvalues in Ry / eV, not shifted by
  the Fermi level; `bands.dat` carries the SCF Fermi level),
* `parsec_python_bands.npz` with the k-points, segment names, eigenvalues, residuals and (for
  spinor Hamiltonians) `<sigma>` of every state; the key `residual_scope` (`reported levels`), also named on the
  residual line of `parsec.out`, says that the k-points solved in sectors left the margin states of their sectors
  out of the test (`PARSEC_BAND_REPORTED_RESIDUALS`),
* `bands_spin.dat` for spinor bands (spin-orbit, non-collinear): for every band a gnuplot block of
  `k index, path length [1/bohr], E [eV], <S_x>, <S_y>, <S_z>, level size`, with the spin in units of
  hbar/2 (the Pauli expectation, between -1 and 1) in the axes of the cell. Only the *sum* of the spin over a
  degenerate level is determined (Kramers pairs, every level of an inversion-symmetric crystal): any mixture
  of the states of a level is an eigenvector. So states within `1e-4 Ry` of each other show the mean spin of
  their level, and the last column is the level's size; the archive keeps the spin of each state as the
  eigensolver returned it. For a Rashba or Dresselhaus system the bands are non-degenerate away from the
  time-reversal-invariant points and carry a well-defined spin texture.

The plots below need matplotlib, which is not among the requirements (`python -m pip install matplotlib`);
the files above are written without it. Plot the spin texture (bands coloured by `<S_x>`, `<S_y>`, `<S_z>`,
energies relative to the Fermi level):

```bash
python -m parsec_python.Output.bands --spin parsec_python_bands.npz --components xyz \
    --names "G-X,X-M,M-G" --window -2 2 -o bands_spin.png
```

(`gnuplot`: `plot 'bands_spin.dat' using 2:3:4 with lines lc palette` for `S_x`.) A surface Rashba state needs
a slab (non-periodic along the surface normal), which the periodic cells here do not have yet; bulk examples
are the Dresselhaus splitting of a zinc-blende crystal off the high-symmetry lines and non-centrosymmetric
Rashba-type semiconductors.

Overlay several runs, e.g. without and with spin-orbit coupling:

```bash
python -m parsec_python.Output.bands noso/bands.dat soc/bands.dat \
    --labels "no SOC" "with SOC" --names "G-X,X-M,M-G" -o bands.png
```

With `Use_Fortran_Routines: .true.` (see "Two sets of periodic routines" below), primitive fcc, bcc,
hexagonal or triclinic cells (`Cell_Shape` with three lattice vectors, `Coordinate_Unit: lattice_vectors`,
`Super_Cell`, `Super_Cell_Vac`) use Fortran's grid along the lattice directions with the auxiliary-direction
Laplacian of `pbc_grid_coefs`; they run on the reference solver (`main.py` hands them over), and their bands
follow the primitive Brillouin zone. An orthorhombic cell whose sides share one grid spacing keeps this port's
original grid there.

### Non-self-consistent runs, density of states, Calc_Hartree_G, BerkeleyGW files

* `nscf_kpoints` (rows `kx ky kz weight`, `nscf_kpoint_unit`, `nscf_states_num`) with
  `Restart_Run: .true.` is Fortran's `calc_nscf`: no SCF loop, one eigensolve per k-point in
  the potential of `parsec.dat` (also one written by Fortran PARSEC, any cell shape), the
  eigenvalue table of every k-point in `parsec.out`, the levels in `parsec_python_nscf.npz`;
  no `parsec.dat`/`eigen.dat` is written. The occupations use the Fermi level of the SCF that
  wrote `parsec.dat` (Fortran without `Output_GW` uses an uninitialized 0 Ry). `nscf_kgrid`,
  `nscf_kgrid_shift` and `nscf_fermi_level` belong to `Output_GW` and have no effect without it.
* `Output_GW: .true.` writes BerkeleyGW's `WFN`, `RHO` and `VXC` (binary, complex flavour,
  BerkeleyGW 4.0 header) beside the input, as Fortran's `gw_write`: after a non-self-consistent
  run (which then needs `nscf_kgrid`, `nscf_kgrid_shift` and `nscf_fermi_level`, the Fermi level
  of the NSCF occupations) or after an SCF with k-points. G-vector lists, star-averaged `RHO`
  and `VXC` and the k-spheres follow Fortran record by record (`tests/BGW_interface`: identical
  G lists, `RHO`/`VXC` to 5e-16). Spin-polarized files have BerkeleyGW's layout (Fortran's spin
  records are not readable by BerkeleyGW); clusters, wire/slab, spinors, `bandstruc`, forces and
  Gamma-only SCF runs are refused by name.
* `Create_DOS` writes Fortran's `DOS` file after the SCF: the linear-tetrahedron DOS of the
  Monkhorst-Pack grid for a cell (`DOS_Pnum`, `DOS_MP_Grid`; with `Restart_Run` the SCF runs on
  `DOS_MP_Grid`), with `YLM_DOS_L` (0-3) and the per-species `ylm_dos_cutoff` the s-f projected
  DOS of every atom, and for a cluster the histogram of the occupations. The projection fixes two
  defects of `ylm_eig` (s channel without the radial factor, no Bloch phase);
  `YLM_DOS_Fortran_Projection: .true.` reproduces Fortran's numbers.
* `Calc_Hartree_G` (bulk) solves `V_H(G) = 8 pi rho(G)/|G|^2` by FFT. Fortran's own routine is
  broken (it says so and diverges); the default finite-difference solve is unchanged.

These run on the reference solver (`main.py` hands them over); its k-point drivers and the
band machinery put their eigenproblems on the device k-point workers when a GPU is visible (the
NSCF k-points, the k-point SCF of the DOS and of `Output_GW`, band paths, and the k-point levels
that `Save_Intermediate_Eigenvalues` writes every iteration). The tetrahedron sums of a large DOS
(the Ylm-projected one on a fine mesh) run on the same GPU with the numbers of the host
(`acceleration/Output/device_dos.py`, `PARSEC_DOS_DEVICE=auto|on|off`); what stays on the host
(Bloch projectors, Ylm projections, the FFTs of `WFN`) is a few percent of such a run. Two
combinations run on the accelerated path instead: `Create_DOS` of a cluster and `bandstruc` after
the Gamma-point SCF of a scalar orthorhombic cell (the bands then on the device workers), both
without `--mpi` (`acceleration/Output/post_scf.py`).

The cell may have any shape (see "Periodic cells of any shape" below): fcc, bcc and hexagonal crystals can
use their primitive cells, and the k-points of a path are given in the primitive reciprocal-lattice
coordinates. Fortran's `nscf_kpoints` (an explicit k-point list read from a `parsec.dat` restart) is not
implemented.

## Periodic cells of any shape (the default routines)

`Boundary_Conditions: bulk` takes the three lattice vectors of a `Cell_Shape` block (one line with three
numbers still means an orthorhombic box), so primitive fcc, bcc, hexagonal and triclinic cells work like the
Fortran code's:

```
begin Cell_Shape
   0.0  0.5  0.5
   0.5  0.0  0.5
   0.5  0.5  0.0
end Cell_Shape
Lattice_Vector_Scale: 3.567 ang
Coordinate_Unit: lattice_vectors      # fractional coordinates, folded into the cell
```

The grid axes follow the lattice vectors, each with an even number of points `2*nint(|a_i|/(2h))` as in
Fortran, so the steps along the three axes may differ. The Laplacian carries the metric of the cell: its mixed
second derivatives are written as pure second derivatives along the shortest extra lattice directions (one
diagonal `u+v` for hexagonal cells, three for fcc, one body diagonal for bcc), after the Fortran `pbc_grid_coefs`
(Natan et al.); the gradient used by the Bloch term and by PBE follows from the same metric
(`Laplacian/lattice_metric.py`). The periodic Ewald sums, the nonlocal projector images, the
Monkhorst-Pack grid and the band paths use the lattice and reciprocal vectors directly. Atoms must lie in the
cell (fractional coordinates `[0, 1)`), which `Coordinate_Unit: lattice_vectors` does by folding.

Checked against the Fortran code on diamond in the fcc primitive cell (same grid, linear interpolation of the
tables): the band energies agree to 1e-5 Ry (a constant shift of the zero of the potential removed) and the total
energy to 7e-5 Ry for the two atoms on a 24-point grid; two descriptions of one crystal (cubic cell and sheared
cell on the same grid points) give the same energy to 1e-8 Ry. The GPU solvers use the same sparse operators; the
fast neighbour search and local-potential routines of the acceleration package fall back to the exact direct
sums for such cells, which is slower for large cells.

## Two sets of periodic routines

Two implementations exist for the periodic cells (grid rule and shift, oblique-cell operator, local potential,
symmetry, forces, relaxation and molecular dynamics, slabs) and for the forces and ionic loops of spinor
orbitals: Andrew Grieder's and the Fortran-derived routines of the parity round (`Input/routines.py`). The input
parameter `Use_Fortran_Routines` chooses:

- not given: the default of each feature. That is Andrew Grieder's routines, except for these inputs, whose
  default is the Fortran-derived routines (parsec.out names that default in its routines line):
  - slabs (`Boundary_Conditions: slab`);
  - a shifted Monkhorst-Pack grid of a bulk cell (`Monkhorst_Pack_Shift`);
  - a `Kpoint_List` of unequal weights of a bulk cell (Andrew Grieder's routines refused it before 8 November 2026;
    with `.false.` they take it now, see "Irreducible k-points on the default routines");
  - forces, a relaxation or molecular dynamics of a bulk cell at the Gamma point (no k-point input), with or
    without spin polarization, where the orthorhombic grid of the Fortran-derived routines has the points of
    Andrew Grieder's grid (the same counts, steps and shift) and every species uses `Cubic_Spline` (his local
    potential is the cubic spline; a species that takes the spline by default, without the label, keeps his
    routines, `PARSEC_CUBIC_SPLINE_DEFAULT`), so that the run with forces has the energy of the run without them, and
    their forces are the derivative of their energy. Their accelerated path was 2.5-5 times faster there when this
    default was set; with the device forces and sectors Andrew Grieder's routines have since, his are as fast or
    faster (first runs on an A100: Si64 single point 7.1 against 7.4 s, 6 steps of molecular dynamics 14.4 against
    16.5 s, Si216 with forces 10.1 against 12.0 s). Since the parity round of PARSEC 1.5 both orthorhombic grids are Fortran's
    (`adjust_step`'s even number of points, half a step off the origin unless `Ignore_Symmetry`), so this holds
    for cells with and without symmetry; the grids differ where the space group's fractional translations
    change the number of points (Andrew Grieder's grid has no space group) and where a side is an even multiple
    of the spacing only up to round-off (PARSEC 1.5's slack of `adjust_step`);
  - a bulk cell on Fortran's general grid whose space group's fractional translations change the number of grid
    points (diamond in the fcc cell: 16 points per vector at a spacing of 0.4 bohr, against 18 without the space
    group), in a run with k-points, spin polarization or spinors and without forces.

  Andrew Grieder's routines stay the default where the grids differ, for linear radial tables, and where the Fortran-derived ones would be slower: an oblique
  cell at the Gamma point (his accelerated oblique path), the Gamma point given as a one-point k-point grid,
  forces on an oblique cell, forces with k-points, and the forces and ionic loops of spinor orbitals;
- `.false.`: Andrew Grieder's routines wherever his code accepts the input, his slab and his shifted mesh
  included (see "Irreducible k-points on the default routines" below);
- `.true.`: the Fortran-derived routines.
  The Gamma point given as a one-point k-point grid (`Kpoint_Method: mp`, `1 1 1`, or a list of one k = 0) is the
  Gamma-point calculation of the accelerated path under both sets of routines (real orbitals, no k-point loop,
  reported as such in parsec.out); with `.true.` it used to go to the reference k-point solver.

### Irreducible k-points on the default routines

With `Use_Fortran_Routines: .false.` the `Monkhorst_Pack_Shift` mesh of a bulk cell (more than one point; scalar
orbitals with or without spin polarization and, since 19 November 2026, self-consistent spin-orbit coupling without
spin polarization or non-collinear magnetism, `PARSEC_SOC_KPOINT_WEDGE`, and the single point of a hybrid functional,
`PARSEC_HYBRID_KPOINT_WEDGE`; forces and `bfgs`/`simple` relaxations since 18 November 2026,
`PARSEC_KPOINT_FORCE_WEDGE`) is reduced to its irreducible wedge, as on the Fortran-derived routines, but on the grid
of `Grid_Spacing`. The Fortran-derived
routines make their grid commensurate with the fractional translations of the space group (`adjust_step`), which
for diamond's quarter translations means 16 points per cubic edge where `Grid_Spacing` asks for 18. The default
routines keep their grid and use the operations of the crystal that map that grid, and the k-point mesh, onto
themselves (`Grid.space_group.find_grid_space_group`, `Grid.kpoints.mesh_preserving_operations`), with time
reversal; the density is averaged over the same operations (`Symmetrize_Charge_Density`, true by default there as
on Fortran's k-point path). For diamond at 18 points per edge, with an atom at the origin and the points half a
step off it, these are the 24 operations of Td about the atom: with time reversal they give the wedge of Oh,
4, 4 and 10 points for Gamma-centred 2x2x2, 3x3x3 and 4x4x4 meshes (8, 27 and 64 before). parsec.out names the
operations that were dropped (`24 of the 48 operations ...`). Since the operations map the mesh onto itself, the
wedge with the averaged density is the full mesh: the 8-atom cube at 18 points per edge (PBE, `Convergence_Criterion`
1e-8 Ry) gives the energy of the full mesh within 1e-10 Ry for 2x2x2, 3x3x3 and 4x4x4 (-91.1711622940,
-91.2224516198, -91.2250126608 Ry; 4x4x4 in 59 s against 263 s for the 64 points on a laptop CPU). That holds where
the axes of the grid are orthogonal. On an oblique cell the gradient of these routines differentiates along the grid
axes, and an operation that turns an axis onto another direction of the Laplacian's stencil (the six- and three-fold
axes of a hexagonal cell, the three-fold axes of the primitive fcc cell off its body diagonal) changes the discrete
Hamiltonian at the order of the discretization. Since 21 November 2026 the wedge of scalar orbitals keeps only the
operations that also map the grid's finite-difference operators onto themselves (`PARSEC_SCALAR_KPOINT_WEDGE=auto`,
`Grid.kpoints.stencil_preserving_operations`: hcp 8 of 24, the primitive fcc and bcc cells 12 of 48), and every point
of the mesh is computed at the shortest of its images modulo the reciprocal lattice, a point of the first Brillouin
zone (`PARSEC_KPOINT_FOLD=shortest`, `Grid.kpoints.shortest_images`). A point of the zone boundary with several
equally short images (the fcc X, L and W points, the hexagonal M and K points) takes all of them, each with an equal
share of its weight, in the whole mesh and in the stars of a wedge, which are split into the orbits of exact images
where its operations do not relate them. Before, the wedge kept every operation that maps the grid onto itself and the
points were folded into (-1/2, 1/2] along the reciprocal vectors, which leaves some points of an oblique cell outside
the first zone, where the Bloch operator of these routines (`-nabla^2 - 2ik.grad + k^2` on the periodic factor) gives
other levels. Now the wedge computes exactly the points of the whole mesh without symmetry on the same grid (the whole
mesh of shared ties, which does not depend on how a tie is broken), and its time-reversal pairs are exact: on one A100
per run, fcc Au at 0.3 bohr and order 6 within 2e-11 Ry for the 4x4x4, 6x6x6 and 8x8x8 meshes (14, 34 and 71 points
against 89, 259 and 597), hcp Au2 4x4x2 and 6x6x4, primitive bcc Au and primitive Si within 1.4e-10 Ry, spin-orbit fcc
Au within 3.6e-10 Ry, the force along c of hcp Au2 with an atom moved along c within 8e-8 Ry/bohr. The former wedge lay up to
2.8e-3 Ry from it (fcc Au -4.7e-4, -3.1e-4 and -9.7e-6 Ry for those meshes, hcp Au2 -1.2e-3 and -1.5e-3 Ry, primitive
bcc Au +2.8e-3 Ry; at order 12 fcc Au 6x6x6 -2.5e-5 Ry, primitive Si -1.8e-7 Ry). The shortest images give the better
levels (fcc Au 4x4x4 at order 6: band energies relative to Gamma within 9.0e-4 Ry rms of a fine grid against 1.6e-3 Ry
with the folded points), although the total energy of a coarse grid, which lies below the converged one, comes closer
to it with the folded points by error cancellation. The forces and a relaxation are averaged over every operation that
maps the grid and the mesh (`PARSEC_KPOINT_FORCE_GROUP=crystal`), which removes only what the oblique grid breaks and
keeps the relaxed structure in its group. The cost is the points that the dropped operations no longer fold: 1.3 to 1.8
times the time of the former wedge on the cells measured, with 1.75 to 2.4 times the k-points; for light species at
order 12 the gain lies below the SCF criterion. On a lattice of orthogonal vectors nothing changes, bit for bit.
`PARSEC_SCALAR_KPOINT_WEDGE=grid` and `PARSEC_KPOINT_FOLD=centred` restore the former runs. A spinor turned by an
operation with its SU(2) matrix has the turned density, and its Kramers partner at `-k` the same density, so
non-magnetic spin-orbit coupling is reduced as PARSEC 1.5 does, by the operations that also keep the grid's
finite-difference operators (`Grid.kpoints.stencil_preserving_operations`: all of them on an orthogonal grid, hcp 8 of
24, the primitive fcc cell 12 of 48; time reversal alone where only the identity is left;
`PARSEC_SOC_KPOINT_WEDGE=grid` takes every operation that maps the grid, the former group of scalar orbitals). Its
wedge gives the energy of time reversal alone on
the same points within 1e-10 Ry for hcp Au2 (14 points against 20, 21.3 against 30.9 s on one A100 node; the whole
mesh, 32 points, 46.7 s) and 2e-9 Ry for fcc Au (13 points against 36, 19.9 against 32.5 s), with the shortest points
also that of the whole mesh of shared ties (fcc Au within 3.6e-10 Ry, 14 against 89 points), and on a cube that of the
whole mesh (bcc Au2 with an atom moved along (1, 1, 1), 4x4x4: 13 of 64 points, 77.6 -> 22.5 s with forces, the energy
within 4e-8 Ry and the forces within 6e-6 Ry/bohr of the whole mesh). `Ignore_Symmetry` or
`Symmetrize_Charge_Density: .false.` reduce by time reversal alone (`k` and `-k` have the same density). A hybrid
single point takes the wedge of the operations that also keep the grid's finite-difference operators, on any grid and
either set of routines (`PARSEC_HYBRID_KPOINT_WEDGE`): its exchange sums over the whole mesh, and the points outside
the wedge are the images of the wedge's Bloch factors under the operations (their grid points permuted, as Quantum
ESPRESSO's `exxinit` rotates the wavefunctions of its irreducible points). Since 23 November 2026 (`on`, the default)
its semilocal start and its Fock loop run on the wedge, metals included: equivalent k-points of the mesh are filled
alike (within the little group of a k-point the wedge's own Fock loop can still break). On the time-reversal pairs
(`off`) the Fock loop of a metal at a small smearing can fill a level that is partly filled at the Fermi level at
equivalent k-points unequally (exact exchange favours integer occupations) and end below that state; the lower state is
an artefact of the finite mesh: its gain falls with the mesh and the smearing (primitive fcc Au PBE0, `F = E - TS` of
the pairs minus the wedge: at the default 80 K -2.28e-3 Ry on 3x3x3, -6.33e-4 Ry on 4x4x4, -3.06e-4 Ry on 6x6x6; at
1000 K -2.9e-4 Ry on 4x4x4, -8.3e-5 Ry on 6x6x6 and none on 8x8x8, while the total moves by 1.06e-2 Ry from 4x4x4 to
6x6x6; on 4x4x4 -1.2e-4 Ry at 1500 K and none at 2000 K), and Quantum ESPRESSO's exchange through rotated orbitals
gives the symmetric state (the same X level at E_F + 0.0044 Ry, f 0.332, as here). The limit: the forces of the wedge
are the slope of the free energy for displacements that keep a subgroup of the wedge's operations; a structure of lower
symmetry (and molecular dynamics, `manual` movements, spin with forces, a `Kpoint_List`, slabs, spinors) runs on the
pairs, whose Fock loop can end in the broken state, so at a tight `Exx_Tolerance`, a coarse mesh and a low smearing its
energy is not comparable with that of a symmetric structure (fcc Au at 80 K on 4x4x4: the crystal translated by
(1e-4, 2e-4, 0) bohr lies 6.33e-4 Ry below the symmetric one at `Exx_Tolerance` 1e-10 and 7.6e-7 Ry below at the
default 1e-6, where these pairs stop before the instability, while those of the CA table of `examples/0d_AuH` end broken
there too, 6.6e-4 Ry below the wedge);
`parsec.out` names the state at the end of the Fock loop of a metal.
Under `auto`, the default from 20 to 22 November 2026, its semilocal start runs on the time-reversal pairs, bit for bit
as `off`; where that start fills every state to 0 or 1 (an insulator: no occupation within 1e-6 of the inside of
[0, 1]) the Fock loop moves to the wedge from the representatives' orbitals of the start, and a start with a partly
filled state keeps the pairs for the whole run, bit for bit as `off` (a NOTE in `parsec.out` names the route). The
conventional cubic fcc Au cell (2x2x2) breaks the face-centring translations of the cube on either route and creeps on
through nearly degenerate states of that kind at `Exx_Tolerance` 1e-8; `PARSEC_HYBRID_KPOINT_SECTORS=on` keeps them
and converges both routes, see [src/parsec_python/README.md](src/parsec_python/README.md), "Diagnostics of the Fock
loop". Insulators take the wedge to the discretization on any grid (primitive Si 1e-10 Ry, hexagonal Si 5.4e-8 Ry, the
8-atom Si cube 1e-10 Ry; A100), under `on` 12 to 31 % faster than under `auto` (Si64 2x2x2 on 4 A100 137.7 -> 121.1
s, the same total within 1e-8 Ry). The wedge and the images take only the
operations that map the mesh onto itself, also on the Fortran-derived routines, whose density average keeps the whole
space group (the exchange of the mesh commutes with those operations alone: the 8-atom cube with a 2x2x1 or 2x2x4 mesh
keeps 16 of its 48). The forces and `bfgs`/`simple` relaxations of a hybrid take the same route
(`PARSEC_HYBRID_KPOINT_FORCE_WEDGE=auto`, since 21 November 2026: the forces of the wedge completed and averaged over
its group; a relaxation keeps the route its first structure takes; forces equal to 1e-6 Ry/bohr, Si64 2x2x2 forces
322.1 -> 296.9 s on 4 A100, cubic MgO 47.0 -> 39.6 s); `PARSEC_HYBRID_KPOINT_WEDGE=off`,
`PARSEC_HYBRID_KPOINT_FORCE_WEDGE=off`, molecular dynamics, `manual` movements and a mesh that time reversal does not
keep (a shift other than 0 or 1/2) keep its time-reversal pairs. Molecular dynamics, `manual` movements and
moving atoms whose `Move_Flag` no operation but the identity respects (since 2026-11-21 a relaxation of scalar or
collinear-spin orbitals, not a hybrid's, whose flags break the group takes the wedge of the operations that map the
fixed atoms onto fixed atoms and the grid's finite-difference operators onto themselves,
`PARSEC_MOVE_FLAG_SPACE_GROUP`, and since 2026-11-22 so does one of the spinors of non-magnetic spin-orbit coupling,
`PARSEC_SPINOR_MOVE_FLAG_SUBGROUP`) run the full mesh as its pairs `k`, `-k`
(`PARSEC_KPOINT_TIME_REVERSAL`); non-collinear magnetism and spin-polarized spin-orbit coupling are not reduced by
the group of the atoms (time reversal flips their moments, and that group ignores them): a single point of theirs
takes the wedge of the magnetic group of its initial moments (`PARSEC_MAGNETIC_KPOINT_WEDGE`), and since 28 November
2026 so do the forces and a `bfgs` or `simple` relaxation of non-collinear magnetism (`PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE`);
their other moving runs keep the full mesh of equal weights, as every input with `.false.` did before 8 November 2026. Without `Use_Fortran_Routines` a shifted mesh still selects the
Fortran-derived routines (above).

A `Monkhorst_Pack_Grid` without a `Monkhorst_Pack_Shift` block (more than one point) is, since 18 November 2026,
PARSEC 1.5's mesh: PARSEC reads `mpshift` from the block only, so without it the shift is zero, and it reduces
every Monkhorst-Pack grid with `irrbz` (`init_var.F90:281-289`; the PARSEC 1.5 binary prints `shift = 0.0000 0.0000
0.0000` and the same table as with a zero block). On either set of routines the input now runs exactly as with a
zero `Monkhorst_Pack_Shift` block, the Gamma-centred mesh `(i-1)/n` reduced as the paragraph above says (the
irreducible wedge with the density symmetrized for scalar orbitals and non-magnetic spin-orbit coupling: diamond and Si
cubes 4, 4 and 10 points for 2x2x2, 3x3x3 and 4x4x4, cubic Au2 with spin-orbit coupling 10 of 64 for 4x4x4), except
that the missing block does not select the Fortran-derived routines. The note in parsec.out says what the run makes
of the mesh: its wedge, its time-reversal pairs or all of it, and why (until 19 November 2026 it called every such mesh
a wedge, spin-orbit and hybrid meshes included). Before, such an input ran this port's own unreduced mesh
`(2i-n-1)/(2n)` (points at +-1/4 and +-3/4 of a step for even `n`, no time reversal, no symmetrization), which
`PARSEC_MP_UNSHIFTED_MESH=port` keeps; a mesh of one point is the Gamma point under both.

A `Kpoint_List` of unequal weights of a bulk single point runs on the default routines with `.false.` (before 8
November 2026 it went to the Fortran-derived routines by itself): every level is weighted by its point in the Fermi
level, the density and the band energy, and the density is that of the listed points, as in PARSEC, whose
`Symmetrize_Charge_Density` is false for a list (a warning says so). For a list that is an irreducible wedge,
`Symmetrize_Charge_Density: .true.` averages the density over the operations that map the grid onto itself (the
2x2x2 wedge of the 8-atom cube written as a list, weights 1, 3, 3, 1: -91.1711622940 Ry, the full mesh). Forces and
moving atoms with such a list, and the average with spinors or a hybrid, keep the Fortran-derived routines (the forces
of a wedge are completed over the space group there). `Symmetrize_Charge_Density: .true.` of any other input of these
routines selects the Fortran-derived ones as before.

PARSEC 1.5 runs a `Kpoint_List` at the written vectors. On an oblique cell the finite-difference Bloch operator is not
invariant under `k -> k + G`, and far from the first Brillouin zone it can have levels below zero that no continuum
state has (primitive bcc Na, 6x6x6 written in [0, 1), 0.6 bohr: -8.448 Ry against -0.472 Ry). Since 21 November 2026
(`PARSEC_KPOINT_LIST_FOLD=auto`) the default routines run such a list at the shortest images of its points, a point of
the zone boundary at all of them with equal shares of its weight, so a whole mesh written out gives the result of its
`Monkhorst_Pack_Grid` for any choice of images (within 1.1e-9 Ry on seven oblique cells, at 1.03 to 1.73 times the time
of the same list unshared). Zone-boundary points are recognized up to the precision of the input, but the rounding of
the written coordinates stays in the result: a mesh written with 8, 6 and 4 decimals is about 3e-9, 3e-7 and 3e-5 Ry
from the mesh on Au. The Fortran-derived routines keep the written vectors unless one of them has a free level below
zero: where they were not requested the list is then treated in the same way, with a note, and under
`Use_Fortran_Routines: .true.` it keeps its vectors with a warning that names the point. `literal` keeps the written
vectors everywhere, as before; `shared` takes the shortest images on every route.

A Monkhorst-Pack mesh with such a point on Fortran-derived routines that were not requested (a grid of at most
`Expansion_Order` points along an axis, for instance) runs at the shortest representatives of its wedge
(`PARSEC_KPOINT_MESH_GUARD=auto`; `off` keeps its points): primitive bcc Na, 6x6x6 at 0.6 bohr, -0.61897 -> -0.47216 Ry
against -0.47199 Ry at 0.3 bohr. Under `Use_Fortran_Routines: .true.` the mesh keeps its points with a warning. Band paths
and `nscf_kpoints` keep their points and get the same warning. A point inside the first zone can have such a level too
on a very coarse grid (a primitive bcc cell of 5.5 bohr with 6 points per axis): no image removes it, and the run goes on
with a warning that the grid is too coarse.

The space group is found by a neighbour-tree search (`Grid.space_group.fast_crystal_operations`, the operations
and translations of Fortran's `atftmt`; 0.8 s and a few MB for 4,096 atoms, where the statement-by-statement port
`_crystal_operations` needs `(N, N)` arrays), once per structure. The fractional translations that `adjust_step`
meets are snapped to fractions `p/q` (`q <= 48`) within `1e-8` (`Grid.space_group.snapped_translation`): coordinates
written with ten decimals gave `0.2499999999963` for diamond's quarter, whose steps never settled. The density
group keeps the integer affine maps of the operations and, since 2026-11-21, no table of their images on a grid of
at least 2^17 points averaged on two threads or more (`PARSEC_PERIODIC_IMAGE_ROWS=auto`,
`Grid.space_group.AffineImageRows`; the int32 table of 3 M points and 24 operations took 0.29 GB, of 10 M points and
48 operations 1.9 GB): the host average gathers the field at the images through broadcast index vectors, on threads;
an oblique operation (a row of its matrix reads all three lattice axes, as the mirrors of the primitive fcc cell),
whose index vector would be an int64 array of every point, keeps its int32 row instead, so a primitive fcc cell
holds 36 of its 48 rows and no cell more than the table. `acceleration/SCF/periodic_symmetry.py` forms the indices
of one operation at a time on a GPU; the same sums bit for bit; `on` takes the rows at every size and thread count,
`off` builds the table as before.

An input that Andrew Grieder's routines do not compute (wires, charged sheets, forces of a slab, unequal k-point
weights of a slab or with forces, LDA+U, NSCF, other pseudopotential formats or functionals, ...) runs on the Fortran-derived routines by
itself, also with `.false.`, with a warning in the log and in parsec.out. Labels that the shared eigensolvers
and SCF loops read the same way under both sets choose nothing: `FF_MaxIter`, `Chebyshev_Degree_Decrease_After`,
`Convergence_Criterion_Approach`, `Chebyshev_Filtering`, `Maximum_Matvec`, `Fix_Number_Eigenvalues` and PARSEC 1.5's
eigensolver labels, the MPI and library tuning labels (`MPI_Groups`/`Npcol`, `Exp_Comm`, `Max_Lap_Buffers`,
`Use_ScaLAPACK`, ...), the FDET labels (`Potential_Field: .false.`, which PARSEC 1.5's `bak_complete_parsec.in`
writes in every run, `Write_Potential_Field`, `AFM_Scan`, ...: FDET itself is refused for a periodic input) and
`Recenter_Atoms_In_Aperiodic_Directions` (`.false.` keeps the coordinates of the input, as Andrew Grieder's routines
do for a bulk cell). Any other label chooses nothing either when it is written at a value that does nothing:
`Input/routines.py` holds the table `NO_EFFECT` (label -> the predicate "has no effect" and its reason), for example
`Add_Point_Charges: .false.`, `Point_Typ_Num 0`, `Alpha_Filter 0`, `Create_DOS: .false.`, `DOS_Pnum` without
`Create_DOS`, `LDAplusU_U 0`, the mixer defaults (`Mixing_Restart_Factor 0.3`, ...), `NSCF_States_Num` without a
non-self-consistent run, `Output_Data: .true.`, which are the lines PARSEC 1.5's `bak_complete_parsec.in` writes at
their defaults. A value that acts still chooses the Fortran-derived routines, and the warning names it
(`input option(s) mixing_restart_factor = 0.1 (read by the Fortran-derived routines only)`). Before 4 November 2026 writing `Convergence_Criterion_Approach`, `Chebyshev_Filtering`,
`Maximum_Matvec`, `Fix_Number_Eigenvalues`, `MPI_Groups`, `Exp_Comm` or `Max_Lap_Buffers` moved a periodic input to the
Fortran-derived routines (Si8 at h 0.45: 1.3 mRy at the Gamma point, 3.8 mRy on a 2x2x2 grid, from the routines).
The keywords of the files a run reads or writes choose nothing either since 23 November 2026
(`PARSEC_FILE_KEYWORD_ROUTINES=neutral`; `Input/routines.py` `FILE_KEYWORDS`): `Save_Wfn_Bands`, `Restart_Run`,
the `nscf_*` keywords of a non-self-consistent run, `Output_Eigenvalues`, `Output_Data`, `Output_File_Name`,
`Output_Grid_Data` and `Save_Intermediate_*`, which PARSEC 1.5 reads into its output and start settings alone, so
that a run keeps the routines and grid of its input with or without them (and its energy, but on the supercell route
below) and a restart or NSCF run of the input that wrote
`parsec.dat` builds its grid (`fortran` restores the former choice, in which they moved a periodic input to the
Fortran-derived routines, whose grid can differ: Si8 at h 0.45 on a 2x2x2 grid 22 points a side, 20 on theirs).
They keep choosing those routines for the forces and ionic loops of spinor orbitals, and `Save_Intermediate_*` for
any run with forces or moves: the ionic backends of the default routines take no restart potential (spinors) and
write no file of an SCF iteration. Where the default route solves a mesh as its supercell
(`PARSEC_KPOINT_SUPERCELL=auto`), a `Save_Wfn_Bands` list, `Restart_Run` and NSCF keep the k-points, whose energy
differs from the supercell's by the difference of the two kinetic forms (within `PARSEC_KPOINT_SUPERCELL_TOLERANCE`;
Si8 2x2x2 at h 0.22 5.9e-9 Ry), and a restart from the supercell's file takes a few iterations to the k-point energy.
A file the Fortran-derived routines wrote (before 23 November 2026 also for these keywords) restarts with
`PARSEC_FILE_KEYWORD_ROUTINES=fortran` or `Use_Fortran_Routines: .true.`: on the default routines its grid can differ
(error 364, whose message says so where the file holds the grid those routines build for the input).
A DOS input (`Create_DOS`) still runs on the Fortran-derived routines, so the SCF that writes its `parsec.dat`
should run on them too (a file of another grid is refused).

The grids of the Fortran-derived routines are PARSEC's (1.5): along every lattice vector the largest even number
of points whose step is not below `Grid_Spacing`, commensurate with the fractional translations of the space
group (none with `Ignore_Symmetry`, molecular dynamics or manual movements), and the points half a step off the
origin, or on it with `Ignore_Symmetry` and along a lattice vector that is not orthogonal to another one. An
orthorhombic cell whose steps agree takes the orthorhombic grid and its fast paths, every other cell Fortran's
general grid. Up to the parity round of PARSEC 1.5 their orthorhombic grid had `round(L/h)` points from the origin;
its results, and the `parsec.dat` files written on it, changed with the rule (a restart from such a file is
refused by its shift). Periodic atoms are translated to fractional coordinates in `[-1/2, 1/2)` at start, as
PARSEC 1.5 does (printed coordinates and trajectories; no number of the run changes beyond round-off).

PARSEC 1.5's `Grid_Shift` block (one line of three numbers in grid steps, their absolute values; zero along an
oblique periodic direction) sets the shift of every grid, clusters included, whatever `Ignore_Symmetry` says.
`Foldblock_Side_Length 2` fills a cluster domain up to whole blocks of 2 x 2 x 2 points and switches the symmetry
off, as 1.5 does (TierI/0d_H2: 25600 points instead of 22575), which also takes the grid without shift; for a bulk
cell it changes no grid point (the symmetry is still switched off). Other sides, wires and slabs are refused. The
accelerated driver keeps that grid and solves a cluster in the sectors of the operations that map its domain of
whole blocks onto itself (the permutations of the axes the atoms allow; `PARSEC_FOLDBLOCK_SYMMETRY=off`: no group,
as before).

The default shift is not PARSEC 1.5's. Both codes put the points half a step off the origin, and on it with
`Ignore_Symmetry` (`usrinputfile.F90:1363-1367`; the same rule here, clusters and cells alike). PARSEC 1.5 sets
`Ignore_Symmetry` by default (`usrinputfile.F90:810`), so its grid has no shift unless the input says otherwise;
this code keeps `Ignore_Symmetry: .false.` by default (its symmetry sectors) and so the half-step shift. An input
without the line therefore runs on different grids in the two codes. On the same grid the totals agree: CA, linear
tables, h 0.4 bohr, A100 against a 1.5 build on 8 MPI ranks, CH4, H2, H2O and NH4 to every printed digit with
either shift (CH4 and NH4 also at h 0.3), Si5H12 likewise with `Hartree_Boundary_Tolerance: off` (with the default
boundary plan of this code, whose atomic tail engages there, within 3.4e-5 Ry). The default grids give, this code
minus 1.5 at h 0.4: CH4 -11.2 mRy, H2 +5.0, H2O +65.6, NH4 +49.0, Si5H12 +31.1 mRy; at h 0.3 CH4 -1.8 and NH4
+1.1 mRy (the egg-box term of the grid, which shrinks with h; these are the numbers of PARSEC 1.5's numerics, which
`PARSEC_FORTRAN_NUMERICS=on` gives to every digit; with the tables filtered to the grid, the default, the half-step
shift moves the energies of this code by CH4 +5.2, H2 +1.5, H2O +46.5, NH4 +36.1 and Si5H12 -7.3 mRy at h 0.4, CH4
-0.2 and NH4 -0.7 mRy at h 0.3). The point counts differ too (a sphere of 8 bohr at
h 0.4: 33,552 points with the shift, 33,377 without). To compare with a 1.5 result of an input without the line,
write `Ignore_Symmetry: .true.` (the full grid) or a `Grid_Shift` block of zeros (the same grid, with the symmetry
sectors) here, or a `Grid_Shift` block of 0.5 in the 1.5 input.

### Generalized regular k-point grids

`Kpoint_Method: generalized` with `Kpoint_Min_Distance` (a length) asks for the k-point grid with the fewest
irreducible points whose Born-von Karman superlattice has no vector shorter than that distance, among the grids whose
superlattice (any integer matrix in Hermite normal form, not only the diagonal one of `Monkhorst_Pack_Grid`) the
operations of the run map onto themselves, Gamma-centred or shifted by half a generating vector
(`Kpoint_Include_Gamma`: `auto`, the default, both; `true` Gamma-centred only; `false` shifted only). This is the
selection of Wisesa, McGill and Mueller (Phys. Rev. B 93, 155109 (2016)) and Wang et al. (Comput. Mater. Sci. 187,
110100 (2021)), implemented here from the equations (`Grid/generalized_kgrid.py`): the superlattices are enumerated
from the densest-packing bound `n >= r^3/(sqrt(2) V)` upwards, pruned by their one- and two-dimensional sublattices
and by the images of their basis under the group, the irreducible points of each grid are counted exactly, and the
search ends where no grid of more points can have fewer irreducible ones. Ties go to the longer effective distance
(the shortest superlattice vector whose orbit under the crystal's point group keeps a nonzero sum of the shift's
phases; Moreno and Soler, Phys. Rev. B 45, 13891 (1992)), then to the longer shortest vector and to more points: on
the 12 operations of the default routines' primitive fcc grid a lattice of the same index, shortest vector and
shells as the shifted 6x6x6 mesh but invariant under those 12 operations only gave 0.445 mRy/atom against 0.0023 for
Si, which this order avoids. The search takes 0.2-6 s on one CPU core for distances up to 60 bohr in the cells below,
and as little for groups of one or two operations (`Ignore_Symmetry`, triclinic cells, moved atoms; the silicon cell
under the identity at 45 bohr 0.17 s and 0.16 GB, a triclinic cell at 58 bohr 0.23 s), whose lattices a short vector
excludes by the congruences it sets on the superlattice instead of a test against every lattice; under MPI rank 0
searches and the others receive the grid. parsec.out names the grid (points, irreducible points, distances, shift,
superlattice) and the lines that give it again.

The grid runs through the machinery of a weighted `Kpoint_List` (`Input/generalized_kpoints.py`). A single point of
scalar or collinear-spin orbitals of a bulk cell runs the irreducible points with the weights of their orbits and the
density averaged over the operations, those of the `Monkhorst_Pack_Shift` wedge of each set of routines (on the
default routines the operations that keep their grid and its finite-difference operators, 12 of the 48 of the
primitive fcc cell, `PARSEC_SCALAR_KPOINT_WEDGE`; the space group on the Fortran-derived routines). Since 2026-11-28
the forces of a single point and the `bfgs` and `simple` relaxations of such orbitals keep the grid the forces took
before (the fewest points, or time-reversal pairs on the default routines) and run its wedge under the group of the
structure that keeps the grid's finite-difference operators (`PARSEC_GENERALIZED_FORCE_WEDGE=auto`): the same points,
fewer solved; the nonlocal forces of its points are completed over the group and the forces averaged over it, so a
relaxation keeps the group; the atoms `Move_Flag` fixes are kept apart from the movable ones on the default routines,
and on the Fortran-derived routines a group that exchanges them, or a density average they refuse, keeps the whole
grid. Primitive Si with an atom moved along (1, 1, 1) runs 10 points instead of 32 pairs with the same total and
forces within 1e-12 Ry/bohr; the forces of the wedge match the slope of the free energy (6e-9 Ry/bohr after
Richardson extrapolation of steps of 1e-3 and 2e-3 bohr). Since 2026-11-29 a single point of a slab or wire
(Fortran-derived routines, scalar or collinear-spin orbitals, a native LDA or GGA) runs the wedge of its grid under the
operations `PARSEC_SLAB_MESH_SYMMETRY` gives a slab's Monkhorst-Pack mesh, with the density averaged over them, where
every point of the whole grid is an exact image of its representative, else its time-reversal pairs (a wire always:
its operations act on its k-points as k -> +-k), on the grid it took before (`PARSEC_GENERALIZED_CONFINED_WEDGE=auto`;
at 1e-10 Ry the free energy of the whole grid within 4e-11 Ry, h-BN on a 5 x 5 grid through the zone edges 8.7e-10
Ry: graphene 6 x 6 13 instead of 36 points, the SCF 6.8 instead of 14.4 s, a square Al sheet 15 instead of 64, a
carbon chain 5 instead of 9). A hybrid functional runs
the grid of the fewest time-reversal pairs: its exact exchange sums over every point of the grid with the Coulomb
singularity treated on the Born-von Karman cell of the superlattice (`Hartree/exchange_kernel.py`: the q differences
on the lattice `H^-T Z^3`, the double grid of its half, the closed forms of the element on the cell `H^T A`, which are
those of the Monkhorst-Pack mesh of its Smith normal form and of the supercell at the Gamma point), and a single point
of a bulk cell runs the wedge of that grid under `PARSEC_HYBRID_KPOINT_WEDGE=on` (the default), its exchange reaching
the other points through the images of the wedge (diamond HSE06 on a 108-point grid 16 instead of 56 points, 26.6
instead of 52.4 s, 7.3e-9 Ry from the pairs, which two points of the zone boundary with several shortest images make;
primitive Si PBE0 on the default routines 6 instead of 14 points within 5.2e-11 Ry, on the Fortran-derived ones within
2e-15 Ry). The exchange converges with the grid as on a mesh: diamond HSE06 on that 108-point grid lies 8.4e-4 Ry
above its 8x8x8 mesh, against 2.3e-3 Ry for 5x5x5 (125 points) and 5.6e-4 Ry for 6x6x6 (216), as PBE on the same
grids (1.0e-3, 2.5e-3, 6.1e-4 Ry). Molecular dynamics and `manual` movements, spinors,
the other slabs and wires, `Create_DOS` and `Output_GW` run every point of the grid (forces of the default routines
under `PARSEC_GENERALIZED_FORCE_WEDGE=off` as its time-reversal pairs). The
wedge gives the energy of the same grid written out as a `Kpoint_List` within 1e-10 Ry where the operations keep the
grid's operators (primitive Si and fcc Cu on the default routines, the 8-atom Si cube and the 4-atom Al cube on the
Fortran-derived ones; Si 10 against 64 k-points, 11.5 against 29.4 s), spin-polarized bcc Fe on the default routines
within its criterion of 1e-6 Ry (1.3e-6 Ry; 16 against 92 k-points, 24 against 337 s), and a grid that is a
Monkhorst-Pack mesh gives that mesh's energy to every printed digit. On the oblique grids of the Fortran-derived
routines the wedge differs from the written-out grid as their Monkhorst-Pack wedge does (Si 1.2e-5 Ry against 1.7e-5
for the 4x4x4 mesh, hcp Mg 1.6e-5 against 1.6e-5 for 5x5x4, spin-polarized bcc Fe 2.5e-4 against 8.9e-4 for 4x4x4). A
coarse grid of a magnetic metal written out without the density average may not converge at all (bcc Fe on 27
points, as its 3x3x3 Monkhorst-Pack mesh written out), where the wedge does. LDA+U completes the stars of the wedge
by the group average of its occupation matrices, as for a `Monkhorst_Pack_Shift` mesh (`SCF/kpoint_hubbard.py`,
`reduced_kpoint_set`: a k-point list whose density the run averages and whose weights differ or which the group does
not map onto itself; since 2026-11-28 also a written weighted `Kpoint_List`, which before summed the occupation
matrices of its own points alone: the Cu cube at U = 4 eV 1.5e-3 Ry off its mesh, bcc Fe on a generalized wedge
2.2e-2 Ry). Where the Fortran-derived routines refuse the density average of the wedge (a fractional translation that
no grid spacing near `Grid_Spacing` takes: an atom moved off its site) and the input did not write
`Symmetrize_Charge_Density`, the grid runs as its time-reversal pairs without the average, as a `Monkhorst_Pack_Grid`
without a shift block does there, on the grid chosen again for the fewest pairs (fcc Al with its atom off the origin
at 30 bohr: 216 points and 112 pairs instead of the wedge's 256 points and 128 pairs).

The grid follows the symmetry of the structure, so a structure of lower symmetry (an atom moved, a frozen phonon, a
restart from a relaxed structure) can take another grid for the same distance: hcp Mg with an atom moved by 0.06 bohr
took 120 points of 8 operations instead of the 100 of 24 of the symmetric cell, which moved its energy by 3.3e-3 Ry
against 7.3e-5 Ry for the move on one grid. `begin Kpoint_Superlattice` (three rows: the superlattice vectors in
lattice coordinates) and `begin Kpoint_Superlattice_Shift` (0 or 0.5 of each generating vector of the k lattice, the
dual basis of those rows) with `Kpoint_Method: generalized`, the lines parsec.out prints, take a grid as it is, reduced
by the operations of the run that keep it: displaced structures and restarts then share one grid. The routes that run
the whole grid (molecular dynamics and manual movements, spinors, the slabs and wires outside
`PARSEC_GENERALIZED_CONFINED_WEDGE`, `Create_DOS`, `Output_GW`, forces under `PARSEC_GENERALIZED_FORCE_WEDGE=off` or
where the wedge is not taken) take the grid of the fewest points (of the fewest time-reversal pairs for the forces of
the default routines and for a hybrid, whose wedge reduces that grid) instead of the fewest irreducible points: the moved hcp Mg 84 points instead of 120, the moved 8-atom Si cube 16 instead of 32. On an oblique
cell of the default routines those points are counted as the run solves them, a point of the zone boundary as each
of its equally short images (`Grid.generalized_kgrid.solved_points`): primitive Si with an atom moved, at 29 bohr,
takes the 4x4x4 grid shifted along the first generating vector (32 pairs, 32 solves) instead of the one shifted along
the other two (32 pairs, 42 solves).

Accuracy against the points solved: PBE, |F - F_ref| per atom against a dense Gamma-centred mesh of the same routines
(Si 12x12x12 at 300 K, the metals and graphene at 1000 K), "k" the points the run solves:

| cell (routines, operations) | Gamma-centred mesh | shifted mesh | generalized grid (Kpoint_Min_Distance) |
|---|---|---|---|
| Si, h 0.45 (default, 12) | 4^3 14 k 6.9, 6^3 34 k 0.88, 8^3 71 k 0.14 mRy | 4^3 10 k 0.10, 6^3 28 k 0.0023 | 21: 8 k 0.70, 29: 10 k 0.10 (the shifted 4^3), 36: 23 k 0.014, 43: 28 k 0.0023 (the shifted 6^3) |
| Si, h 0.45 (Fortran, 48) | 4^3 8 k 6.9, 6^3 16 k 0.88, 8^3 29 k 0.14 | 4^3 10 k 0.099, 6^3 28 k 0.0022 | 29: 6 k 0.66, 36: 10 k 0.096, 58: 28 k 0.0013 |
| fcc Al, h 0.4 (Fortran, 48) | 6^3 16 k 4.9, 8^3 29 k 0.35, 12^3 72 k 0.57 | 8^3 60 k 0.28, 12^3 182 k 0.045 | 30: 10 k 2.95, 40: 28 k 0.49, 60: 60 k 0.29 |
| fcc Cu, h 0.3 (default, 12) | 8^3 71 k 2.4, 10^3 124 k 0.95, 12^3 202 k 0.27 | 4^3 10 k 4.1, 8^3 60 k 0.14 | 20: 12 k 0.51, 30: 50 k 0.27, 40: 80 k 0.12, 50: 158 k 0.042 |
| hcp Mg, h 0.45 (Fortran, 24) | 6x6x4 21 k 2.1, 8x8x5 30 k 1.0, 10x10x6 56 k 0.098 | 6x6x4 24 k 0.48, 8x8x5 60 k 0.56 | 30: 10 k 0.53, 40: 24 k 0.11 |
| graphene slab, h 0.35 (D6h, 24) | 9x9 12 irreducible 0.41, 12x12 19 irr. 0.18, 15x15 27 irr. 0.056 | 6x6 12 k 0.36, 12x12 42 k 0.054 | 45: 10x10 14 irr. 0.19, 60: 13x13 21 irr. 0.097, 75: 17x17 33 irr. 0.038 |

Against the Gamma-centred meshes that a `Monkhorst_Pack_Grid` without a shift block gives, the generalized grid
reaches the same error with 2 to 10 times fewer points solved in Si, Cu and hcp Mg (Cu below 1 mRy/atom: 12 against
124 points); against the best shifted mesh it is as good in Si, better at the coarse end in Cu (12 against 60 points
for 0.5 mRy/atom) and hcp Mg (10 against 24 points), and no better in fcc Al, whose error at this smearing is not
monotonic in the distance. A hexagonal slab keeps only Gamma-centred n x n grids (half a shift breaks the six-fold
axis), so graphene gains nothing, and a slab runs every point of its grid (its Monkhorst-Pack wedge is not used).

## Modular Python API

With `src` on `PYTHONPATH`, individual scientific pieces can be used without
running SCF:

```python
from parsec_python import (
    build_cluster_grid,
    build_negative_laplacian,
    ca_lda,
    pbe,
    read_parsec_pseudopotential,
    solve_hartree,
)
```

The public workflow functions use accelerated execution by default:

```python
from parsec_python import prepare_single_point, run_scf, run_single_point

system = prepare_single_point("calculation/parsec.in", backend="auto")
result = run_scf(system)
```

For audits and algorithm study, explicit aliases retain the readable SciPy
path:

```python
from parsec_python import (
    prepare_reference_single_point,
    run_reference_scf,
    run_reference_single_point,
)
```
With `Minimization: bfgs | simple | manual` or `Molecular_Dynamics: true` the
single point becomes one step of an ionic loop: the atomic forces are
evaluated, the atoms are moved as PARSEC moves them, the terms that depend on
their positions are rebuilt on the same grid, and the next SCF loop continues
from the previous wavefunctions. `Skip_Force: false` adds the forces to a
single point. See
[Forces, relaxation and molecular dynamics](src/parsec_python/FORCES_AND_RELAXATION.md).

`Initial_Structure: mlff` (or `--mlff` on the command line) first relaxes
the input structure with a machine-learned force field; see
[Optional MLFF initial structures](#optional-mlff-initial-structures).

## Acceleration policy

Acceleration changes execution, not the physical model:

- C++/OpenMP handles loop-heavy finite-difference setup, radial interpolation,
  multipole boundaries, CA-LDA, sparse Hamiltonian application, and conjugate
  gradient where profitable.
- CuPy keeps large orbital blocks, Chebyshev filtering, orthogonalization,
  Rayleigh--Ritz work, nonlocal projections, and suitable Poisson operations
  on the GPU.
- Exact symmetry-representation decomposition reduces independent sectors
  automatically; unsupported or absent symmetry safely uses the full domain.
- NumPy/SciPy remain the reference implementation and handle small dense
  operations where GPU launch/transfer costs would be slower.
- Backend decisions, fallbacks, timings, and symmetry choices are reported.

See [the acceleration guide](src/parsec_python/acceleration/README.md) and
[the optimization audit](src/parsec_python/acceleration/ACCELERATION_AUDIT.md)
for implementation and parity details.

## Optional ML initial densities

PARSEC.py can start the SCF of an isolated calculation from a valence density
predicted by **ChargE3Net** or **SCDP** instead of the superposition of atomic
densities. Only the starting density changes: the Hartree and XC potentials,
Hamiltonian, eigensolver, mixing, convergence test, and final energy remain
those of an ordinary calculation. Each model runs in its own Python
environment; PARSEC.py does not import PyTorch.

With the models installed (the tutorial gives the commands for Linux clusters
and Windows), one line of `parsec.in` selects them:

```text
Initial_Density: charge3net          # or: scdp
```

`src/parsec_python/ml_density.py` checks the installations, and predicts a
density without running DFT, on the exact grid of an input or on a box of
chosen size and points per direction around any XYZ file (`.npz` for PARSEC.py,
`.cube` for viewers):

```bash
python src/parsec_python/ml_density.py check
python src/parsec_python/ml_density.py predict --input parsec.in
python src/parsec_python/ml_density.py predict --xyz mol.xyz --provider scdp --box 14 --points 70 --cube mol.cube
```

A calculation reads a stored prediction with `ML_Density_File`, without the
model. Other density models are connected through a small bridge script
(`Initial_Density: custom`, template in `MLDensity/bridges/template.py`) or
registered as built-in models.

The [ML initial-density tutorial](src/parsec_python/MLDensity/README.md)
covers installation, checks, the four ways to use a model, connecting another
model, every input key, file formats, and troubleshooting. A water example is
in [`examples/ml_initial_density/quickstart`](examples/ml_initial_density/quickstart/README.md),
and the [42-case regression suite](examples/ml_initial_density/README.md)
compares SAD, ChargE3Net, and SCDP starts with stored predictions. The
public checkpoints were trained on QM9 (H, C, N, O, F molecules); validate
any other use against a SAD start.

## Optional MLFF initial structures

A calculation can start from its input structure relaxed with a
machine-learned force field (MLFF) instead of the coordinates as written:
UMA (`uma-s-1p2`, the default), MACE, or any ASE calculator. The DFT run that
follows, a single point, a relaxation or molecular dynamics, is unchanged;
only its starting coordinates are. It pays for structures built by hand or
by a cheap method: on nanodiamonds expanded by 3 % the force field (20 to
35 s) cut the DFT relaxation by 37 to 49 %.

The model runs in a Python environment of its own (NumPy, ASE and the model
package), made once:

```bash
# Linux, macOS, or a cluster login node (there: an environment on scratch, see the guide)
python3 -m venv ~/venvs/mlff
~/venvs/mlff/bin/pip install fairchem-core ase
~/venvs/mlff/bin/hf auth login          # after accepting the UMA licence at https://huggingface.co/facebook/UMA
export PARSEC_MLFF_PYTHON=$HOME/venvs/mlff/bin/python    # also in ~/.bashrc
python src/parsec_python/mlff.py check  # downloads the weights, evaluates water
```

```powershell
# Windows (the extra index gives PyTorch with CUDA; leave it out for the CPU)
py -3.12 -m pip install uv
py -3.12 -m uv venv $HOME\venvs\mlff --python 3.12
py -3.12 -m uv pip install --python $HOME\venvs\mlff\Scripts\python.exe fairchem-core ase `
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
& $HOME\venvs\mlff\Scripts\hf.exe auth login
setx PARSEC_MLFF_PYTHON "$HOME\venvs\mlff\Scripts\python.exe"
python src\parsec_python\mlff.py check  # in a new terminal
```

Then one line of `parsec.in`, or one option:

```text
Initial_Structure: mlff
```

```bash
python src/parsec_python/main.py calculation/parsec.in --mlff
scripts/run_multi_gpu_scf.sh calculation/parsec.in results/run1 --mlff      # several GPUs and nodes
python src/parsec_python/mlff.py relax calculation/parsec.in                # the relaxed structure only
```

The run writes `mlff_structure.xyz` (taken again by the next run with the same
input) and reports the model, its steps and the change of the structure in
`parsec.out`; the point group and the atoms fixed by `Move_Flag` are kept, and
a structure the model does not describe is refused before the DFT run. MACE
needs no login (`pip install mace-torch ase`, `MLFF_Model: mace-mp-medium-mpa-0`).

The [MLFF guide](src/parsec_python/MLFF/README.md) covers the steps for each
system and for clusters (where to put the environment and the weights, batch
scripts), every `MLFF_*` keyword, the models compared on the nanodiamonds, and
troubleshooting; [`examples/0d_mlff_initial_structure`](examples/0d_mlff_initial_structure/README.md)
relaxes a benzene molecule built by hand and two nanodiamonds (C35H36,
C185H124) expanded by 3 %, with and without the force field.

## Source layout

```text
examples/                          runnable calculations and benchmark data
├── README.md                      case guide and execution commands
├── h2_canonical_nodg/
├── h2_full_nonlocal/
├── 0d_benzene/
├── 0d_naphthalene/
├── 0d_Si28H36/
└── 0_CH4_CF4/
scripts/
└── run_multi_gpu_scf.sh           launch script for several GPUs and nodes
src/
├── parsec_python/                 canonical DFT package
│   ├── main.py                    default command-line launcher
│   ├── __main__.py                python -m parsec_python
│   ├── driver.py                  readable preparation/reference workflow
│   ├── reference_main.py          explicit readable CLI launcher
│   ├── ml_density.py              ML densities: check models, predict on grids and boxes
│   ├── models.py                  shared physical/settings/result data
│   ├── Input/                     parsec.in translation and validation
│   ├── MLDensity/                 optional ML initial densities (ChargE3Net, SCDP, custom)
│   ├── Grid/                      isolated real-space domains
│   ├── Laplacian/                 high-order finite differences
│   ├── Pseudopotential/           PARSEC POTRE reader and radial splines
│   ├── V_ion/                     local potential and nonlocal projectors
│   ├── Hartree/                   Poisson solve and open-boundary data
│   ├── V_xc/                      LDA, GGA, the hybrids' semilocal parts and exact exchange (ACE)
│   ├── Hamiltonian/               matrix-free Kohn--Sham operator
│   ├── Eigensolvers/              PARSEC-style ChebFF/CHEBDAV/subspace code
│   ├── Occupations/               Fermi level, occupations, and density
│   ├── Mixer/                     SCF potential mixing
│   ├── Energy/                    total-energy bookkeeping
│   ├── SCF/                       self-consistent single-point loop
│   ├── Forces/                    atomic forces of isolated systems
│   ├── Relaxation/                BFGS, steepest descent, manual movements
│   ├── MolecularDynamics/         PARSEC molecular dynamics
│   ├── Output/                    PARSEC-shaped text reporting
│   ├── acceleration/              internal optimized implementation
│   │   ├── backends/              SciPy, CuPy, and native adapters
│   │   ├── Eigensolvers/          device-resident GPU eigensolvers
│   │   ├── Symmetry/              automatic representation decomposition
│   │   ├── native/                optional C++/OpenMP extension
│   │   ├── resident.py            warmed-process execution
│   │   └── tests/                 backend, parity, and GPU tests
│   └── tests/                     scientific and architecture tests
├── pp_generation/                 pseudopotential libraries and generation interface
│   ├── NCPPs/                     ground-state library, PBE and CA
│   ├── CoreHole_NCPPs/            core-hole library, PBE and CA
│   ├── backends/                  drivers of an installed FHI98PP or ATOM
│   └── tests/
└── tools/
    └── upf_to_parsec.py           UPF-to-PARSEC converter
```

There are no longer separate `new_architecture` and
`accelerated_architecture` packages. `parsec_python.acceleration` is an
internal implementation layer, not a second public solver.
Runnable inputs and benchmark reference data are deliberately outside the
importable package under [`examples/`](examples/README.md).

## Modular Python API

With `src` on `PYTHONPATH`, individual scientific pieces can be used without
running SCF:

```python
from parsec_python import (
    build_cluster_grid,
    build_negative_laplacian,
    ca_lda,
    pbe,
    read_parsec_pseudopotential,
    solve_hartree,
)
```

The public workflow functions use accelerated execution by default:

```python
from parsec_python import prepare_single_point, run_scf, run_single_point

system = prepare_single_point("calculation/parsec.in", backend="auto")
result = run_scf(system)
```

For audits and algorithm study, explicit aliases retain the readable SciPy
path:

```python
from parsec_python import (
    prepare_reference_single_point,
    run_reference_scf,
    run_reference_single_point,
)
```

## Tests

From the repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m unittest discover -s src\parsec_python\tests -p "test_*.py" -v
python -m unittest discover -s src\parsec_python\acceleration\tests -p "test_*.py" -v
python -m unittest discover -s src\pp_generation\tests -p "test_*.py" -v
```

The acceleration suite includes real CUDA tests when CuPy and a CUDA device
are available; otherwise those runtime-specific tests skip cleanly.

## Documentation

- [PARSEC algorithm map](src/parsec_python/PARSEC_ALGORITHM.md)
- [Python implementation map](src/parsec_python/PYTHON_IMPLEMENTATION.md)
- [Package architecture](src/parsec_python/ARCHITECTURE.md)
- [Forces, relaxation and molecular dynamics](src/parsec_python/FORCES_AND_RELAXATION.md)
- [Acceleration implementation](src/parsec_python/acceleration/README.md)
- [ML initial-density interface](src/parsec_python/MLDensity/README.md)
- [Pseudopotentials: libraries, citation and generation interface](src/pp_generation/README.md)
- [Ground-state pseudopotential library](src/pp_generation/NCPPs/README.md)
- [Core-hole pseudopotential library](src/pp_generation/CoreHole_NCPPs/README.md)

## License

PARSEC.py is distributed under the GNU General Public License, version 3 or
(at your option) any later version. See [LICENSE](LICENSE) for the Berkeley Lab
license notice, [COPYING](COPYING) for the complete GNU GPL v3 text, and
[COPYRIGHT](COPYRIGHT) for the copyright notice and U.S. Government rights.

The pseudopotential libraries in `src/pp_generation` were generated in the
scheme of FHI98PP by Martin Fuchs and Matthias Scheffler
(Fritz-Haber-Institut der Max-Planck-Gesellschaft); the references to cite are
in [`src/pp_generation/README.md`](src/pp_generation/README.md#citing).
FHI98PP itself is not part of this repository.
