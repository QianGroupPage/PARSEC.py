#!/usr/bin/env bash
# Run nanodiamond cases of this folder and compare every run with its
# reference: total energy, SCF steps, program time and peak GPU memory.
#
# Usage:
#   examples/0d_nanodiamonds/run_benchmark.sh [options] [CASE ...]
#
#   CASE   k06 ... k14 from gpu_benchmark/ (default: k06), or k00 ... k06 from
#          fortran_comparison/ with --fortran-set (default: k00); "all" runs
#          every case of the set, smallest first
#
# Options:
#   --nodes N           nodes, one MPI rank each (default 1); more than one
#                       needs a Slurm allocation of that many nodes
#   --gpus-per-node G   GPUs of each node (default 4)
#   --cpus-per-rank C   CPUs of each rank as srun -c counts them (default 32)
#   --launcher L        runner (default): scripts/run_multi_gpu_scf.sh, the
#                       launch settings the A100 reference times were measured
#                       with; it needs mpi4py. main: one process of
#                       src/parsec_python/main.py with the code's defaults (one
#                       node; up to four GPUs are useful)
#   --fortran-set       take the cases from fortran_comparison/
#   --out DIR           folder for the runs (default ./nanodiamond_runs_<time>)
#   --python PY         Python interpreter (default: $PARSEC_PYTHON or python)
#   --no-warmup         skip the warm-up run. By default the smallest case of
#                       the set runs once first, on the same GPUs, outside the
#                       table: it compiles the CUDA kernels into CuPy's cache,
#                       as the warm-up runs before the reference times did
#   --abelian           run the orbitals in the four sectors of D2
#                       (PARSEC_ORBITAL_GROUP=abelian), the route of the
#                       dated references, and report ok within 1e-5 Ry of a
#                       reference of that route (see "The verdict" below)
#   --fortran-numerics  run with the numerics of PARSEC 1.5
#                       (PARSEC_FORTRAN_NUMERICS=on, also read from the
#                       environment) and compare with the references of those
#                       numerics: the dated outputs of both sets
#   --check             check the environment, print the commands, run nothing
#
# Examples:
#   # the smallest benchmark case on one GPU
#   examples/0d_nanodiamonds/run_benchmark.sh --gpus-per-node 1 k06
#   # three cases on the four GPUs of one node
#   examples/0d_nanodiamonds/run_benchmark.sh k06 k07 k08
#   # inside a Slurm allocation of four nodes: the largest case on 16 GPUs
#   examples/0d_nanodiamonds/run_benchmark.sh --nodes 4 k14
#   # every Fortran comparison case on one GPU, one plain process each
#   examples/0d_nanodiamonds/run_benchmark.sh --fortran-set --launcher main \
#       --gpus-per-node 1 all
#
# Run it from any directory, by its path in the checkout. It needs the Python
# environment of the repository README (NumPy, SciPy, CuPy and the native
# extension) and, for the runner, mpi4py built with the MPI of the site; on a
# cluster load the MPI and CUDA modules first. The table goes to the screen
# and to DIR/summary.csv; each run keeps its parsec.out (and, with the runner,
# timing.json) in DIR.
#
# The A100 columns: 4 x A100-SXM4-80GB per node, one MPI rank per node (NERSC
# Perlmutter), first calculation without symmetry cache, double precision. For
# gpu_benchmark/ the times and memory peaks of the series of 5 November 2026
# (the code of that date, FF_MaxIter 3 in the inputs, the four sectors of D2),
# measured with the runner; a blank means that the case did not fit on that
# many 80 GB GPUs. For fortran_comparison/ the time of parsec_reference.out
# (main.py, one A100). Program time is the line "Total accelerated Python wall
# time" of parsec.out: from the end of input parsing to the final report, CUDA
# initialization included.
#
# The verdict. Since 22 to 25 November 2026 the default numerics of the code
# depart from those of PARSEC 1.5 where that is more accurate, which moves the
# total energies of these clusters by 3e-3 to 0.95 Ry (README.md of this
# folder), far beyond their SCF criterion. Every case therefore has references
# for both settings, and a run is compared with those of its own numerics: for
# the code's numerics on the D2d route, the outputs parsec_reference.out of the
# two folders (the code of 4 December 2026: the runner on 16 A100 for
# gpu_benchmark/, main.py on one A100 for fortran_comparison/); for PARSEC 1.5's
# (--fortran-numerics or PARSEC_FORTRAN_NUMERICS=on) and for the D2 route, the
# values in the table of this script. Under PARSEC 1.5's
# numerics the cases of gpu_benchmark/ keep the Hartree boundary of their
# inputs, which PARSEC_FORTRAN_NUMERICS=on would replace with PARSEC's. A run
# is ok when its total energy lies within the Convergence_Criterion of its input
# (2e-4 Ry) of the reference of its numerics and route (the weighted sectors of
# D2d, the default route since 15 November 2026, or the four sectors of D2):
# other GPU counts, first solves and the two launchers give energies within
# that criterion of it. With --abelian a run is ok within 1e-5 Ry of a
# reference of the D2 route made with the same launcher: at the code's numerics
# the D2 energies of the two launchers differ by up to 6.0e-5 Ry (k06 of
# fortran_comparison/ on one A100; 1.0e-5 Ry for k06 of gpu_benchmark/ on four),
# while each repeats its own to 1e-8 Ry at 1, 4 and 16 GPUs; under PARSEC 1.5's
# numerics both give the dated values.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'; }
fail() { printf 'run_benchmark.sh: %s\n' "$*" >&2; exit 2; }

here=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(CDPATH= cd -- "$here/../.." && pwd)
[[ -d $repo/src/parsec_python ]] || fail "no src/parsec_python in $repo: run the script inside the checkout"
python=${PARSEC_PYTHON:-python}
nodes=1
gpus=4
cpus=32
launcher=runner
set_dir=gpu_benchmark
out=
check=0
warmup=1
abelian=0
fortran_numerics=0
cases=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --nodes|--gpus-per-node|--cpus-per-rank|--launcher|--out|--python)
            [[ $# -ge 2 ]] || fail "$1 needs a value"
            case $1 in
                --nodes) nodes=$2;;
                --gpus-per-node) gpus=$2;;
                --cpus-per-rank) cpus=$2;;
                --launcher) launcher=$2;;
                --out) out=$2;;
                --python) python=$2;;
            esac
            shift 2;;
        --fortran-set) set_dir=fortran_comparison; shift;;
        --no-warmup) warmup=0; shift;;
        --abelian) abelian=1; shift;;
        --fortran-numerics) fortran_numerics=1; shift;;
        --check) check=1; shift;;
        -h|--help) usage; exit 0;;
        -*) fail "unknown option $1 (see --help)";;
        *) cases+=("$1"); shift;;
    esac
done
number='^[1-9][0-9]*$'
[[ $nodes =~ $number && $gpus =~ $number && $cpus =~ $number ]] || fail 'node, GPU and CPU counts must be positive integers'
[[ $launcher == runner || $launcher == main ]] || fail "--launcher is runner or main, not $launcher"
[[ $launcher == runner || $nodes == 1 ]] || fail '--launcher main runs one process on one node'
if [[ $nodes -gt 1 && -z ${SLURM_JOB_ID:-} ]]; then
    fail "$nodes nodes need a Slurm allocation: run the script inside salloc or sbatch"
fi
total=$((nodes * gpus))

# The cases, as folders of the set.
if [[ ${#cases[@]} -eq 0 ]]; then
    [[ $set_dir == gpu_benchmark ]] && cases=(k06) || cases=(k00)
fi
folders=()
for case in "${cases[@]}"; do
    if [[ $case == all ]]; then
        for folder in "$here/$set_dir"/k*_*/; do folders+=("${folder%/}"); done
        continue
    fi
    [[ $case =~ ^k[0-9][0-9]$ ]] || fail "a case is named k00 ... k14, not $case"
    match=("$here/$set_dir/${case}"_*)
    [[ -d ${match[0]} ]] || fail "$case is not in $set_dir/ (the set has $(cd "$here/$set_dir" && ls -d k*_* | cut -c1-3 | tr '\n' ' '))"
    folders+=("${match[0]}")
done

# The environment.
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ $abelian == 1 ]]; then export PARSEC_ORBITAL_GROUP=abelian; fi
if [[ $fortran_numerics == 1 ]]; then export PARSEC_FORTRAN_NUMERICS=on; fi
# The numerics and the route of the runs, which choose their references.
value=$(printf '%s' "${PARSEC_FORTRAN_NUMERICS:-off}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')
case ${value:-off} in
    off) numerics=default;;
    on) numerics=parsec15;;
    *) fail "PARSEC_FORTRAN_NUMERICS is off or on, not ${PARSEC_FORTRAN_NUMERICS}";;
esac
value=$(printf '%s' "${PARSEC_ORBITAL_GROUP:-}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')
[[ $value == abelian ]] && route=D2 || route=D2d
if [[ $numerics == parsec15 && $set_dir == gpu_benchmark ]]; then
    # The inputs of gpu_benchmark/ were made for the Hartree boundary of this code (Hartree_Boundary_Tolerance
    # 1e-3 Ry, Hartree_Atomic_Tail auto, the defaults of the keywords). PARSEC_FORTRAN_NUMERICS=on would give
    # these inputs, which set their domain, PARSEC's boundary values instead; the values here keep theirs.
    export PARSEC_HARTREE_BOUNDARY_TOLERANCE="${PARSEC_HARTREE_BOUNDARY_TOLERANCE:-1e-3}"
    export PARSEC_HARTREE_ATOMIC_TAIL="${PARSEC_HARTREE_ATOMIC_TAIL:-auto}"
fi
"$python" - "$launcher" <<'EOF' || fail 'the Python environment is not complete (see above and the repository README)'
import sys
missing = []
def version(name):
    try:
        module = __import__(name)
        return getattr(module, '__version__', 'present')
    except Exception as error:
        missing.append(f'{name} ({type(error).__name__}: {error})')
        return None
found = {name: version(name) for name in ('numpy', 'scipy', 'cupy', 'parsec_accelerated_native')}
if sys.argv[1] == 'runner':
    found['mpi4py'] = version('mpi4py')
print('Python', sys.version.split()[0], '|', ', '.join(f'{name} {value}' for name, value in found.items() if value))
if found.get('cupy'):
    import cupy
    try:
        count = cupy.cuda.runtime.getDeviceCount()
        names = []
        for index in range(count):
            properties = cupy.cuda.runtime.getDeviceProperties(index)
            name = properties['name'].decode() if isinstance(properties['name'], bytes) else properties['name']
            names.append(f'{name} {properties["totalGlobalMem"] / 2**30:.1f} GiB')
        print(f'GPUs visible here: {count}' + (': ' + '; '.join(names) if names else ''))
    except Exception as error:
        print(f'GPUs visible here: none ({error}); the runs need GPUs on the nodes they run on')
if missing:
    print('missing: ' + '; '.join(missing))
    sys.exit(1)
EOF

out=${out:-nanodiamond_runs_$(date +%Y%m%d_%H%M%S)}
if [[ $check == 1 ]]; then
    out=$(cd -- "$(dirname -- "$out")" 2> /dev/null && pwd)/$(basename -- "$out")
else
    mkdir -p "$out"
    out=$(CDPATH= cd -- "$out" && pwd)
fi
summary=$out/summary.csv
[[ $check == 1 || -f $summary ]] || echo 'case,formula,launcher,gpus,route,numerics,status,scf_steps,reference_steps,total_energy_ry,reference,energy_difference_ry,energy_tolerance_ry,program_s,a100_program_s,peak_gpu_gib,a100_peak_gpu_gib' > "$summary"
echo "Runs: $out ($launcher, $nodes node(s) x $gpus GPU(s), cases: $(for folder in "${folders[@]}"; do basename "$folder"; done | tr '\n' ' '))"
if [[ $route == D2 ]]; then
    echo "Route: the four sectors of D2 (PARSEC_ORBITAL_GROUP=abelian); ok within 1e-5 Ry of a reference of that"
    echo "  route, numerics and launcher, else within the Convergence_Criterion of the input"
else
    echo "Route: the code's default (weighted sectors of D2d); ok within the Convergence_Criterion of the input"
fi
if [[ $numerics == parsec15 ]]; then
    echo "Numerics: PARSEC 1.5's (PARSEC_FORTRAN_NUMERICS=on); compared with the references of those numerics"
    [[ $set_dir == gpu_benchmark ]] && echo "  (with the Hartree boundary of the inputs: PARSEC_HARTREE_BOUNDARY_TOLERANCE=$PARSEC_HARTREE_BOUNDARY_TOLERANCE, PARSEC_HARTREE_ATOMIC_TAIL=$PARSEC_HARTREE_ATOMIC_TAIL)"
else
    echo "Numerics: the code's defaults; compared with the references of those numerics"
fi

compare() {  # compare <case folder> <run folder> <exit status>
    "$python" - "$1" "$2" "$3" "$launcher" "$total" "$summary" "$numerics" "$route" <<'EOF'
import csv, json, re, sys
from pathlib import Path
case_folder, run, status, launcher, total, summary = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
numerics, route = sys.argv[7], sys.argv[8]
# A100-SXM4-80GB, code of 5 November 2026 (FF_MaxIter 3): "GPUs:program seconds:peak GiB of the fullest GPU"
A100 = {
    'k06': '1:18.8:11.2 2:12.2:6.5 4:9.0:4.2 8:5.9:2.6 16:4.9:1.7',
    'k07': '1:38.9:23.1 2:23.3:12.5 4:14.7:7.3 8:9.4:5.0 16:7.2:3.0',
    'k08': '1:56.6:34.8 2:32.3:18.5 4:19.5:10.3 8:12.3:6.3 16:9.0:4.3',
    'k09': '1:359.2:23.6 2:87.1:41.7 4:49.2:22.6 8:30.2:12.8 16:20.5:8.1',
    'k10': '2:152.8:76.3 4:83.9:40.1 8:49.8:21.0 16:31.2:12.0',
    'k11': '4:132.2:56.8 8:76.8:29.6 16:45.7:16.7',
    'k12': '8:129.0:46.6 16:73.9:25.6',
    'k13': '8:196.8:62.5 16:111.2:34.1',
    'k14': '16:208.5:60.0',
}
def energies(path):
    return [float(value) for value in re.findall(r'Total Energy =\s+(-?[0-9.]+)', path.read_text(errors='replace'))] if path.exists() else []
def seconds(path):
    found = re.findall(r'Total accelerated Python wall time \[sec\] :\s+([0-9.]+)', path.read_text(errors='replace')) if path.exists() else []
    return float(found[-1]) if found else None
def criterion(path):
    # Convergence_Criterion of the input in Ry (PARSEC's unit where none is given); 1e-5 Ry where it is missing
    found = re.search(r'^\s*Convergence_Criterion\s*[:=]?\s*([-+0-9.eEdD]+)\s*([A-Za-z]*)', path.read_text(errors='replace'), re.M | re.I)
    if not found:
        return 1e-5
    value = float(found.group(1).replace('d', 'e').replace('D', 'e'))
    return value * {'ev': 1 / 13.605693122994, 'hartree': 2.0, 'ha': 2.0}.get(found.group(2).lower(), 1.0)
case, formula = case_folder.name.split('_', 1)
reference = case_folder / 'parsec_reference.out'
# The references, per numerics (default: the code's; parsec15: PARSEC_FORTRAN_NUMERICS=on) and route (D2:
# PARSEC_ORBITAL_GROUP=abelian; D2d: the default weighted sectors): "total energy in Ry:SCF steps:launcher of the
# run", or "file" for parsec_reference.out of the case folder. The files of both folders are of 4 December 2026
# (fortran_comparison/ main.py on one GPU, gpu_benchmark/ the runner on 16 GPUs); every value below is of that date
# as well, measured the same way, except the PARSEC 1.5 energies of gpu_benchmark/, which are the dated series of
# 5 November 2026, and its D2 energies at the code's numerics, of 28 November 2026.
F, G = 'fortran_comparison', 'gpu_benchmark'
REFERENCES = {
    f'{F}/k00': {('default', 'D2'): '-16.06634415:10:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-16.05943063:10:any', ('parsec15', 'D2d'): '-16.05943063:10:main'},
    f'{F}/k01': {('default', 'D2'): '-71.07525230:16:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-71.08399749:16:any', ('parsec15', 'D2d'): '-71.08399678:10:main'},
    f'{F}/k02': {('default', 'D2'): '-441.88115778:12:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-441.84362610:13:any', ('parsec15', 'D2d'): '-441.84362625:13:main'},
    f'{F}/k03': {('default', 'D2'): '-1082.66197042:18:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-1082.61328393:16:any', ('parsec15', 'D2d'): '-1082.61326956:11:main'},
    f'{F}/k04': {('default', 'D2'): '-2258.80056364:11:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-2258.73457616:11:any', ('parsec15', 'D2d'): '-2258.73458637:12:main'},
    f'{F}/k05': {('default', 'D2'): '-5484.93806476:14:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-5484.94139062:44:any', ('parsec15', 'D2d'): '-5484.94140657:51:main'},
    f'{F}/k06': {('default', 'D2'): '-9437.84494802:11:main', ('default', 'D2d'): 'file:main',
                 ('parsec15', 'D2'): '-9437.85232426:35:any', ('parsec15', 'D2d'): '-9437.85231669:24:main'},
}
for case_name, d2, parsec15 in (
        ('k06', '-9437.81264727:10', '-9437.81996163:10'), ('k07', '-14346.81846131:10', '-14346.75100522:10'),
        ('k08', '-19488.30453502:10', '-19488.31722277:9'), ('k09', '-28807.98634759:12', '-28808.04030869:12'),
        ('k10', '-40596.34019880:10', '-40596.27456801:10'), ('k11', '-53752.38279067:10', '-53752.09127159:10'),
        ('k12', '-66016.74499286:10', '-66016.14126698:10'), ('k13', '-82319.84300321:10', '-82319.08244905:11'),
        ('k14', '-109863.32381317:10', '-109862.37132558:10')):
    REFERENCES[f'{G}/{case_name}'] = {('default', 'D2'): d2 + ':runner', ('default', 'D2d'): 'file:runner',
                                      ('parsec15', 'D2'): parsec15 + ':any'}
table = REFERENCES.get(f'{case_folder.parent.name}/{case}', {})
found = next(((key, table[key]) for key in ((numerics, route), (numerics, 'D2'), (numerics, 'D2d')) if key in table), None)
reference_energy = reference_steps = reference_route = reference_launcher = None
if found is not None:
    value, *rest = found[1].split(':')
    reference_route, reference_launcher = found[0][1], rest[-1]
    if value == 'file':
        values = energies(reference)
        reference_energy, reference_steps = (values[-1] if values else None), len(values)
    else:
        reference_energy, reference_steps = float(value), int(rest[0])
# 1e-5 Ry on the route, numerics and launcher of a D2 reference (at the code's default numerics the two launchers
# give D2 energies up to 6.0e-5 Ry apart); otherwise the SCF criterion, within which other GPU counts, first solves
# and the launchers give the energy of a reference of the same route and numerics
exact = route == 'D2' and reference_route == 'D2' and reference_launcher in ('any', launcher)
tolerance = 1e-5 if exact else criterion(case_folder / 'parsec.in')
ours = run / 'parsec.out'
our_energies = energies(ours)
peak = None
timing = run / 'timing.json'
if timing.exists():
    record = json.loads(timing.read_text())
    peak = (record.get('gpu_peak_used_mib_max') or 0) / 1024 or None
samples = run / 'gpu_memory.csv'
if peak is None and samples.exists():
    values = [float(line.split(',')[1]) for line in samples.read_text().splitlines() if line.count(',') == 1 and line.split(',')[1].strip().replace('.', '', 1).isdigit()]
    peak = max(values) / 1024 if values else None
a100_seconds = a100_peak = None
if case_folder.parent.name == 'gpu_benchmark':
    for item in A100.get(case, '').split():
        count, value, memory = item.split(':')
        if int(count) == total:
            a100_seconds, a100_peak = float(value), float(memory)
elif total == 1:
    a100_seconds = seconds(reference)
energy = our_energies[-1] if our_energies else None
difference = energy - reference_energy if energy is not None and reference_energy is not None else None
if status != 0 or energy is None:
    verdict = 'FAILED'
elif difference is None:
    verdict = 'no reference'
elif abs(difference) <= tolerance:
    verdict = 'ok'
else:
    verdict = 'DIFFERS'
label = '' if reference_route is None else f'{numerics} {reference_route}'
row = [case, formula, launcher, total, route, numerics, verdict, len(our_energies) or '', '' if reference_steps is None else reference_steps,
       '' if energy is None else f'{energy:.8f}', label, '' if difference is None else f'{difference:.1e}', f'{tolerance:.0e}',
       '' if seconds(ours) is None else f'{seconds(ours):.1f}', '' if a100_seconds is None else f'{a100_seconds:.1f}',
       '' if peak is None else f'{peak:.1f}', '' if a100_peak is None else f'{a100_peak:.1f}']
with open(summary, 'a', newline='') as handle:
    csv.writer(handle).writerow(row)
against = (f'difference {row[11]} from the {reference_route} reference of the {numerics} numerics, ok within {row[12]}' if label
           else f'no reference for the {numerics} numerics')
print(f'  {case} {formula}: {verdict}, {row[7] or "?"} steps (reference {row[8] or "n/a"}), E = {row[9] or "?"} Ry ({against}), '
      f'{row[13] or "?"} s (A100 {row[14] or "n/a"}), peak {row[15] or "?"} GiB (A100 {row[16] or "n/a"})')
EOF
}

command_for() {  # command_for <case folder> <run folder>: fills the array "command"
    if [[ $launcher == runner ]]; then
        command=("$repo/scripts/run_multi_gpu_scf.sh" --nodes "$nodes" --gpus-per-node "$gpus" --cpus-per-rank "$cpus"
                 "$1/parsec.in" "$2" --pp-dir "$here")
    else
        # main.py reads a copy of the input in the run folder: it writes parsec.dat beside its input
        command=("$python" "$repo/src/parsec_python/main.py" "$2/parsec.in" --pp-dir "$here" --device gpu
                 --gpus "$gpus" --no-archive --log "$2/parsec.out")
    fi
}

stage_main() {  # stage_main <case folder> <run folder>: the run folder of main.py with its copy of the input
    mkdir -p "$2" && cp "$1/parsec.in" "$2/parsec.in"
}

if [[ $warmup == 1 ]]; then
    smallest=("$here/$set_dir"/k*_*)
    name=$(basename "${smallest[0]}")
    command_for "${smallest[0]}" "$out/warmup_$name"
    if [[ $check == 1 ]]; then
        printf 'warm-up %s:' "$name"; printf ' %q' "${command[@]}"; printf '\n'
    elif [[ -e $out/warmup_$name ]]; then
        echo "warm-up: $out/warmup_$name exists already, skipped"
    else
        [[ $launcher == main ]] && stage_main "${smallest[0]}" "$out/warmup_$name"
        echo "warm-up: $name on the same GPUs, not in the table (compiles the CUDA kernels) $(date +%T)"
        PARSEC_PYTHON=$python "${command[@]}" > "$out/warmup_$name.log" 2>&1 ||
            echo "  the warm-up run failed (exit status $?), see $out/warmup_$name.log"
    fi
fi

failures=0
for folder in "${folders[@]}"; do
    name=$(basename "$folder")
    run=$out/${name}_${total}gpu_$launcher
    [[ -e $run ]] && fail "$run exists already: choose another --out"
    command_for "$folder" "$run"
    if [[ $check == 1 ]]; then
        printf '%s:' "$name"; printf ' %q' "${command[@]}"; printf '\n'
        continue
    fi
    echo "$name: started $(date +%T)"
    sampler=
    if [[ $launcher == main ]]; then
        stage_main "$folder" "$run"
        if command -v nvidia-smi > /dev/null 2>&1; then
            # the GPUs of the run only: the first $gpus that CUDA_VISIBLE_DEVICES leaves visible
            if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
                IFS=, read -r -a visible <<< "$CUDA_VISIBLE_DEVICES"
            else
                visible=(); for ((index = 0; index < gpus; index++)); do visible+=("$index"); done
            fi
            sampled=$(IFS=,; echo "${visible[*]:0:$gpus}")
            nvidia-smi -i "$sampled" --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > "$run/gpu_memory.csv" 2> /dev/null &
            sampler=$!
        fi
    fi
    status=0
    PARSEC_PYTHON=$python "${command[@]}" > "$out/$name.log" 2>&1 || status=$?
    [[ -n $sampler ]] && { kill "$sampler" 2> /dev/null || true; wait "$sampler" 2> /dev/null || true; }
    [[ $status == 0 ]] || { failures=$((failures + 1)); echo "  exit status $status, see $out/$name.log"; }
    compare "$folder" "$run" "$status" || true
done
[[ $check == 1 ]] && exit 0

echo
echo "Summary ($summary):"
if command -v column > /dev/null 2>&1; then column -s, -t < "$summary"; else cat "$summary"; fi
if [[ $launcher == main && $set_dir == gpu_benchmark ]]; then
    echo "Note: the A100 times of gpu_benchmark/ were measured with the runner. main.py runs with the code's"
    echo "defaults, without the launch settings of the runner (k06 on four A100: 4.6 s against 4.4 to 4.6 s, k08"
    echo "9.5 against 8.7 s, 29 November 2026); compare times with the default launcher."
fi
exit $((failures > 0 ? 1 : 0))
