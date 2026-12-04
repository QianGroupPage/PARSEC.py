# Meta-GGAs of bulk Si against Quantum ESPRESSO

SCAN (this code's native SCAN), r2SCAN and TPSS (libxc) of bulk Si, fcc with two atoms, on Gamma-centred 2x2x2 and
4x4x4 meshes, compared with Quantum ESPRESSO 7.5 + libxc 7.0.0 using the same FHI98PP potential and cell. The
quantities compared are E_mGGA - E_PBE of each code at its own discretization (per cell) and the band gap on the
mesh. The molecules, the meta-GGA hybrids, the keywords and the defaults are in
[`../0d_meta_gga/README.md`](../0d_meta_gga/README.md).

## Contents

- `Si_k222/<functional>/parsec.in`, `Si_k444/<functional>/parsec.in` for `pbe`, `scan`, `r2scan`, `tpss`, and
  `parsec_python.out`, the reference log of that input (one NVIDIA A100; paths shortened to repository paths, the libxc
  library as `$PARSEC_LIBXC_LIBRARY`).
- `Si_FHIPP.DAT`: a copy of `src/pp_generation/NCPPs/PBE/Si/FHI/Si_FHIPP.DAT` (Troullier-Martins, PBE, no core
  correction), found with `--pp-dir`.
- `qe/`: the Quantum ESPRESSO inputs, their settings and the cutoff error (`qe/README.md`).
- `run_examples.py` (one process per input, `main.py --gpus 1`; `--install` copies the logs of a run folder into the
  example) and `collect_results.py` (the tables below from the logs).

## Run

From the repository root, with libxc for r2SCAN and TPSS (see "Functionals of libxc" in
`src/parsec_python/README.md`):

```bash
export PARSEC_LIBXC_LIBRARY=.../libxc-7.1.2-cuda-sm80/lib/libxc.so
python src/parsec_python/main.py examples/3d_meta_gga/Si_k444/r2scan/parsec.in --pp-dir examples/3d_meta_gga --no-archive
python examples/3d_meta_gga/run_examples.py --out RUNS          # every input, logs in RUNS/<mesh>/<functional>/
python examples/3d_meta_gga/collect_results.py [--runs RUNS]
```

Settings of every input: a = 10.26 bohr (lattice vectors (0, a/2, a/2), ...), atoms at 0 and a/4 (1, 1, 1),
`Grid_Spacing` 0.20 bohr, `Expansion_Order` 12, `Cubic_Spline`, `States_Num` 8, `Fermi_Temp` 10 K (occupations 1
and 0), `Convergence_Criterion` 1e-6 Ry. The mesh is `Monkhorst_Pack_Grid n n n` with a zero
`Monkhorst_Pack_Shift`: QE's Gamma-centred mesh, reduced to its irreducible wedge with the density symmetrized;
these cells run on the Fortran-derived routines (the default for these grids, as the log says). The wedge has 4 and
14 k-points (`PARSEC_FORTRAN_MESH_WEDGE=auto`, the default since 28 November 2026; a WARNING of the log says so): it
keeps the 12 of the 48 operations of the space group that keep the finite-difference operators of this oblique grid
(the other 36 turn a grid axis onto another direction) and takes each point at its shortest images modulo the
reciprocal lattice, the images of a point of the zone boundary sharing its weight. The discrete Bloch Hamiltonian of
the grid is invariant neither under those 36 operations nor under `k -> k + G`, so that this wedge, not PARSEC 1.5's,
gives the energy of the whole mesh at its shortest images on the same grid (Si with PBE at 0.45 bohr, the Gamma-centred
4x4x4 mesh: bit for bit, against 1.5e-5 Ry with PARSEC 1.5's wedge; the row of `PARSEC_FORTRAN_MESH_WEDGE` in
`src/parsec_python/acceleration/README.md`). `PARSEC_FORTRAN_MESH_WEDGE=off` keeps PARSEC 1.5's wedge of all 48
operations at the folded representatives (3 and 8 k-points), with which the logs before 29 November 2026 were made.
Against it the logs move by 1e-8 Ry (PBE), 4e-8 to 1.0e-7 Ry (r2SCAN, TPSS, SCAN 4x4x4) and 1.1e-6 Ry (SCAN 2x2x2) in the
totals, E - E_PBE by at most 0.001 mRy, the SCAN gaps by -0.8 meV (2x2x2) and -0.4 meV (4x4x4), toward QE's, the
other gaps within 0.02 meV; SCAN 2x2x2 takes 17 iterations instead of 16, the other inputs as many as there
(`PARSEC_FORTRAN_MESH_WEDGE=off` on the defaults of these logs, run beside them on one node, A100, 4 December 2026).
With the two meta-GGA switches below at their values of before as well
(`PARSEC_META_GGA_WEIZSAECKER_EDGE=off`, `PARSEC_META_GGA_FILTER_BOUND=gershgorin`; PBE with the wedge alone), which
is how the logs before 29 November 2026 were made, the same tree gives the totals of that wedge again (TPSS 2x2x2
within 2.5e-7 Ry, every other input within 1e-8 Ry) and its gaps within 0.005 meV, in 18 iterations for SCAN and for
TPSS at 2x2x2, 17 for SCAN 4x4x4, 15 and 16 for r2SCAN and 17 for TPSS 4x4x4 (the TPSS logs add the line of the floor
of `tau`, see below).
The functional lines are those of the molecules: `Correlation_Type: scan`, `LibXC_Functional: mgga_x_r2scan
mgga_c_r2scan`, and TPSS in PARSEC 1.5's form (`Use_LibXC`, `Func_Id_X: 202`, `Func_Id_C: 231`). The default
density gradient (`auto`) is the orbital form, for TPSS with the points at its kink `tau = tau_W` evaluated on the
side `z < 1` (`PARSEC_META_GGA_WEIZSAECKER_EDGE=auto`, the default since 29 November 2026; `off` gives TPSS the
density form of before; the log names the form). The upper bound of the Chebyshev filter of a meta-GGA's Bloch
Hamiltonians is the larger of two Lanczos bounds, the second from a recurrence started from the Gershgorin row sums
of the orbital term (`PARSEC_META_GGA_FILTER_BOUND=targeted`, the default since 29 November 2026), where it took the
bound without that term plus the term's Gershgorin bound (`gershgorin`). The logs take both; against the two at their
values of before (the defaults of the logs of 29 November 2026, run beside the logs on one node, A100, 4 December
2026) the TPSS totals move by 3.4e-7 Ry (2x2x2) and 1.3e-7 Ry (4x4x4), the SCAN and r2SCAN totals by
less than the printed 1e-8 Ry, E - E_PBE by less than 0.001 mRy and the gaps by less than 0.01 meV; SCAN takes 17 and
17 iterations instead of 20 and 19, r2SCAN 15 and 14 instead of 15 and 16, TPSS 15 and 12 instead of 18 and 17.

## Against Quantum ESPRESSO

QE at 200 Ry, dual 8. PBE:

| mesh | E this code (Ry/cell) | E QE (Ry/cell) | difference (Ry) | gap this code (eV) | gap QE (eV) | dgap (meV) |
|---|---|---|---|---|---|---|
| 2x2x2 | -15.57491211 | -15.57491928 | +7.17e-06 | 0.6102 | 0.6102 | -0.0 |
| 4x4x4 | -15.74871177 | -15.74871754 | +5.77e-06 | 0.7002 | 0.7002 | -0.0 |

The logs are of the code of 4 December 2026 and repeat every printed number of the logs of 30 November 2026: totals,
levels, gaps, iteration counts, the lines of the routes and the NOTE of the mixing class of the two `pbe` inputs,
whose check decides on the plain mixer here (a semiconductor: no Kerker filter); they differ in their times alone.
Their k-point loop takes the Rayleigh-Ritz step of the filtered block itself
(`PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all`, the default since 28 November 2026; the route line of the logs reads
"filter and Rayleigh-Ritz on the device"): every total, level (Ry) and iteration count is that of
`PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=block` (a QR in every pass, as before) to the printed digits.
Their defaults integrate the Kleinman-Bylander energies exactly on the logarithmic
mesh (Simpson's value to 1e-12 relative, as QE) and Fourier-filter the local potential and the projectors to the grid
(`PARSEC_LOCAL_FILTER=all`, the default since 23 November 2026): the PBE totals lie 7.2e-6 and 5.8e-6 Ry per cell
above QE's. With the tables of the file (`PARSEC_LOCAL_FILTER=off`, as the logs of 23 November 2026 were made) they
lie 1.6e-6 and 1.5e-6 Ry below: the filter raises the totals by 8.8e-6 and 7.2e-6 Ry per cell at this spacing and
placement, changes E - E_PBE of the meta-GGAs by at most 0.003 mRy, and leaves the gaps (within 0.1 meV) and the SCF
iterations as they were. PARSEC's trapezoid on the logarithmic mesh, with which the logs
before 23 November 2026 were made, puts the totals 3.34e-4 and 3.40e-4 Ry lower (`PARSEC_KB_QUADRATURE=trapezoid`
on the defaults), as QE with those coefficients moves by -3.3e-4 to -3.6e-4 Ry per cell (`qe/README.md`).
`PARSEC_FORTRAN_NUMERICS=on`, which takes the trapezoid and the file's tables together with PARSEC 1.5's other
numerics, keeps the wedge of 4 and 14 k-points (`PARSEC_FORTRAN_MESH_WEDGE` is not in it: it acts only on
Fortran-derived routines that the run chose itself, and `Use_Fortran_Routines: .true.` keeps PARSEC 1.5's wedge) and
gives the PBE totals -15.57525518 and -15.74905938 Ry; with `PARSEC_FORTRAN_MESH_WEDGE=off` as well it gives the
totals of the logs before 23 November 2026 to the printed digits (-15.57525517 and -15.74905936 Ry). Both hold with
the code of these logs, in the 12 and 11 SCF steps of the logs (A100, 4 December 2026). In E - E_PBE
the trapezoid cancels to 3 microRy: the meta-GGA rows below move by at most 0.003 mRy, the gaps by at most 0.1 meV.
Meta-GGAs, E - E_PBE in mRy per cell:

| functional | mesh | E - E_PBE this code (mRy) | E - E_PBE QE (mRy) | this code - QE (mRy) | gap this code (eV) | gap QE (eV) | dgap (meV) | SCF iterations | gradient form |
|---|---|---|---|---|---|---|---|---|---|
| SCAN | 2x2x2 | -7.778 | -7.687 | -0.090 | 0.7946 | 0.7932 | +1.4 | 17 | orbital |
| SCAN | 4x4x4 | -9.588 | -9.443 | -0.145 | 0.9649 | 0.9605 | +4.4 | 17 | orbital |
| r2SCAN | 2x2x2 | +0.407 | +0.516 | -0.109 | 0.7651 | 0.7648 | +0.3 | 15 | orbital |
| r2SCAN | 4x4x4 | -5.981 | -5.888 | -0.092 | 0.8563 | 0.8560 | +0.3 | 14 | orbital |
| TPSS | 2x2x2 | +14.548 | +14.650 | -0.102 | 0.9631 | 0.9628 | +0.3 | 15 | orbital |
| TPSS | 4x4x4 | +20.197 | +20.288 | -0.091 | 0.8711 | 0.8709 | +0.2 | 12 | orbital |

E - E_PBE agrees within 0.09 to 0.15 mRy per cell, which is QE's own scatter of the meta-GGA totals between 120 and
250 Ry (+-0.15 mRy per cell, `qe/README.md`); the gaps of r2SCAN and TPSS within 0.3 meV, SCAN's within 1 to 5 meV
(SCAN's grid sensitivity, see `../0d_meta_gga/README.md`; QE's SCAN gap moves by 1-2 meV with its cutoff). At
h = 0.16 bohr the differences are the same to 0.08 mRy (r2SCAN -0.10 and -0.09, SCAN -0.16 and -0.10 mRy; the gaps
of SCAN +1.7 and +0.8 meV, of r2SCAN +0.2 meV).

## TPSS at the Gamma point alone

In a cell sampled at the Gamma point alone, every occupied orbital can have a zero gradient at the same points (in Si
the bond centres, at the density maximum), where `tau` and `sigma` vanish together. TPSS-type functionals
(`z = tau_W/tau`) have `vtau` and `vsigma` growing like `1/tau` there:
on the grid, spikes of `vtau` at the points next to the centres (+4 at 0.18 bohr from them at h = 0.25 bohr), and a
ratio of round-off where a grid point lies on a centre (h = 0.40). Two defaults handle them: the smooth floor of
`tau` of the functionals of `z` (`PARSEC_META_GGA_TAU_REGULARIZATION=auto`, `tau + tau_r exp(-tau/tau_r)` with
`tau_r = 3e-3 tau_unif`; the log says so) and the floor of the mixed `vtau` (`PARSEC_META_GGA_VTAU_FLOOR=auto`), which
keeps Anderson's extrapolation from turning the kinetic coefficient `1 + vtau` negative beside the centres (there the
energy jumped to +200 Ry, with levels of -100 Ry). The orbital form of the gradient, which TPSS takes since 29
November 2026 (`PARSEC_META_GGA_WEIZSAECKER_EDGE=auto`: `tau >= tau_W` holds on the grid in that form and the points at
the edge take the smooth side of TPSS's kink), converges such a cell further. The `tpss` input of `Si_k222` with
`Monkhorst_Pack_Grid 1 1 1` (`main.py`, `Max_Iter 200`, `Convergence_Criterion` and `Diag_Tolerance` 2e-4 or 1e-6;
first runs on one A100, side by side, 30 November 2026; SRE the charge-weighted one of the log; "both `off`" is
`PARSEC_META_GGA_WEIZSAECKER_EDGE=off` with `PARSEC_META_GGA_FILTER_BOUND=gershgorin`, the density form and the filter
bound of the defaults before 29 November 2026; E - E_PBE and the gap of the orbital form at 1e-6 Ry, PBE at the same
h):

| h (bohr) | to 2e-4 Ry, defaults / both `off` | to 1e-6 Ry, defaults / both `off` | E - E_PBE (mRy) | gap (eV) |
|---|---|---|---|---|
| 0.40 | 8 / 10 iterations | 17 / 30 iterations | -41.565 | 3.651 |
| 0.25 | 29 / 173 (8.1 / 17.6 s) | 200 / 200 unconverged (SRE 3.8e-5 to 2.8e-4 / 1.7e-4 to 3.6e-3 in the last 50) | -43.553 (converged under `gershgorin`, below) | 3.753 |
| 0.16 | 25 / 200 unconverged (15.5 / 50.9 s) | 200 / 200 unconverged (SRE 2.8e-6 to 1.8e-4 / 1.8e-3 to 3.1e-2 in the last 50) | -43.788 (the 200th iterate) | 3.768 |

The orbital form with the filter bound of before (`PARSEC_META_GGA_FILTER_BOUND=gershgorin` alone) converges to 1e-6
Ry at h = 0.40 in 35 iterations and at h = 0.25 in 125 (the row's E - E_PBE and gap; the 200th iterate of the
defaults lies 0.09 mRy above it, its gap 10 meV below), and ends its 200 iterations at h = 0.16 with an SRE between
1.1e-5 and 2.5e-4 in the last 50 (-43.820 mRy, 3.770 eV); to 2e-4 Ry it takes 44 iterations at h = 0.25 and 33 at
0.16 (A100, 29 and 30 November 2026). At h = 0.25 E - E_PBE is 0.12 mRy above QE's and the gap 48 meV below (the
density form, which converged there in 181 iterations on 28 November 2026: 0.25 mRy and 65 meV).

QE gives -43.673 mRy and 3.801 eV (QE 7.5 at Gamma). At h = 0.16 the defaults end in a two-step cycle of the residual
between 3e-6 and 3e-5 while the largest eigensolver residual of the log falls from 1.5e-2 to 5e-3 over the last 24
iterations; under `gershgorin` the cycle lies between 1.5e-5 and 7e-5 and that residual stays at about 4e-2. The bound
of the filter is not what holds the cycle (with the Lanczos bound alone the loop of a NumPy TPSS on the CPU converges
no further). The floor of `tau` moved the h = 0.25 energy of the density form by 6.5e-5 Ry (the factor `1e-2`:
5.7e-4 Ry). The k-point loop of the check script below (`--kmesh 1 --functional tpss`) writes no `Kpoint_Method` and
does not symmetrize the density: with both switches
`off` its loop at h = 0.40 reached +413 Ry (levels down to -1700 Ry); under the defaults no loop jumps, but in the
last 100 of 200 iterations the SRE stays between 1.6e-5 and 1.1e-3 at h = 0.40 (the energy within 5e-8 Ry) and between
2.3e-4 and 2.6e-2 at h = 0.25 (within 9e-5 Ry); the orbital form (`--gradient orbital`) converges at h = 0.25 in 165
iterations (these check-script runs are of the density form, 28 November 2026). Use a k-mesh: the 2x2x2 and 4x4x4
inputs converge in 15 and 12 iterations (18 and 17 in the density form with the filter bound of before), bit for bit
with and without the two floors in either form. SCAN and r2SCAN, written with `alpha`, are not affected.

## Costs

`main.py` on one A100 (the logs: first run of each input with an empty kernel cache on the node's local disk, after
one discarded run on each GPU (the 2x2x2 `r2scan` input at `Grid_Spacing` 0.35 bohr), four inputs side by side, one
per GPU, two in a row on each; program wall time, setup included, one process per input; peak device memory of the
process):

| mesh | irreducible k-points | functional | SCF iterations | wall (s) | peak device memory (GiB) |
|---|---|---|---|---|---|
| 2x2x2 | 4 | PBE | 12 | 5.5 | 0.7 |
| 2x2x2 | 4 | SCAN | 17 | 12.6 | 0.9 |
| 2x2x2 | 4 | r2SCAN | 15 | 11.5 | 0.9 |
| 2x2x2 | 4 | TPSS | 15 | 11.8 | 0.9 |
| 4x4x4 | 14 | PBE | 11 | 9.5 | 1.1 |
| 4x4x4 | 14 | SCAN | 17 | 23.1 | 1.2 |
| 4x4x4 | 14 | r2SCAN | 14 | 20.1 | 1.2 |
| 4x4x4 | 14 | TPSS | 12 | 18.9 | 1.2 |

The orbital terms of a meta-GGA (`tau` of the orbitals of every k-point and `-div(vtau grad)` in every Bloch
Hamiltonian) and the evaluation of libxc on the GPU make a meta-GGA run 2.0 to 2.4 times as long as PBE here. The
meta-GGA switches of the logs (defaults of 29 and 30 November 2026) shorten them: with
`PARSEC_META_GGA_FILTER_BOUND=gershgorin` and `PARSEC_META_GGA_WEIZSAECKER_EDGE=off` the same inputs, run on one node
beside themselves at the defaults with the protocol of the table (A100, 4 December 2026), took 13.4, 11.4 and 12.1 s at 2x2x2 and
24.4, 21.4 and 22.0 s at 4x4x4 (SCAN, r2SCAN, TPSS) against 12.8, 11.5 and 11.8 s and 23.0, 19.9 and 18.8 s with the
defaults: 3 to 5 % shorter at 2x2x2 (r2SCAN the same to 0.3 %) and 6 to 15 % at 4x4x4, with the same peak device
memory (PBE takes neither switch; its two runs differ by 0.3 and 0.1 s, the scatter of a repeat). The logs solve 4
and 14 k-points: the same inputs with `PARSEC_FORTRAN_MESH_WEDGE=off` (3 and 8, the k-points of the logs before
29 November), run beside them as well, took 5.3, 12.0, 11.0 and 11.3 s at 2x2x2 and 7.1, 17.5, 15.3 and 14.7 s at
4x4x4 (in the order of the table; the eigensolver at 4x4x4 5.6, 8.1, 7.4 and 7.1 s against 7.6, 11.6, 10.4 and
9.8 s on the wedge of the logs): the wedge of the logs is 4 to 8 % longer at 2x2x2 and 27 to 33 % at 4x4x4, with
0.03 to 0.21 GiB more device memory. The Rayleigh-Ritz step of the
filtered block, whose kernels are compiled ahead on background threads with the others of a run
(`PARSEC_CUPY_COMPILE_AHEAD=auto`), takes 0.0 to 0.2 s less eigensolver time than
`PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=block` on every input: on another node, with this protocol and two runs of each
input, the program walls are 0.13 to 0.40 s shorter on average (PBE 2x2x2 5.48 to 5.55 against 5.52 to 5.78 s, SCAN
4x4x4 22.54 to 22.56 against 22.85 to 22.89 s; A100, 30 November 2026; the node of the logs of that day was 0.1 to
0.35 s slower for the same input); with a warm kernel cache the eigensolver took 0.0
to 0.4 s less on PARSEC 1.5's wedge (program wall PBE 2x2x2 2.4 against 2.5 to 2.6 s, SCAN 4x4x4 14.1 to 14.2 s on
both routes; A100, 28 November 2026). With `PARSEC_CUPY_COMPILE_AHEAD=off` these inputs took 0.3 to 1.2 s longer
(A100, 24 November 2026), and the projectors filtered to the grid (`PARSEC_LOCAL_FILTER=all`) make each application
of a Bloch Hamiltonian a little dearer. The k-point loop of these meta-GGAs takes no symmetry sectors: since 23
November 2026 a meta-GGA may solve them (`PARSEC_KPOINT_SECTOR_META_GGA=auto`), but they need a bulk orthorhombic box
of points, and the grid of this fcc cell is not one (the logs say so).

## The check script

`python -m parsec_python.acceleration.benchmarks.meta_gga_periodic_check` writes the same cell with a functional,
grid spacing and mesh (also Gamma alone and the full mesh as an explicit k-point list), runs the k-point loop in its
own process (on the GPUs where CuPy finds them) and prints energy, band edges, gap, iterations and timings as JSON:

```bash
python -m parsec_python.acceleration.benchmarks.meta_gga_periodic_check --functional pbe,scan,r2scan,tpss \
    --kmesh 1,2,4 --spacing 0.20 [--gradient density|orbital] [--term-timing] [--program] --out results
```

`r2scan` and `tpss` are libxc's there (`LibXC_Functional`); `scan` is the native SCAN.
