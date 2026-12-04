"""Consistency matrix: physical invariants of the accelerated command line across its routes, on GPUs.

Every case runs the command line (``parsec_python.acceleration.cli``) in fresh processes, one GPU each, and prints
one line

    CONSIST <group> <case> PASS|FAIL|ERROR <numbers>

followed by a summary that repeats every FAIL and ERROR.  The inputs are written by this file from tables of the
repository, so that the matrix can be run unchanged on any later tree.  Groups:

``force``
    The force on an atom against the slope of the SCF free energy ``E - TS`` (central differences at steps of 1e-3
    and 2e-3 bohr, SCF to 1e-10 Ry; the Richardson value of the two is printed too).  Tolerance 1e-5 Ry/bohr at both
    steps.  Atoms on a grid point, 5e-4 bohr from one and 0.05 bohr off a site; C (POTRE and FHI), Si, Ge (core
    correction), Ag (d channel), Mg (core correction), O, H, B, N; both routine sets; clusters, Gamma cells, a 2x2x2
    mesh, two slabs (one under PARSEC_HARTREE_VARIATIONAL=off) and a wire; spin, spin-orbit (a Gamma cell, and since
    308edad4e AuH and Au2 clusters on the device, on the whole grid and in their double-group sectors) and LDA+U;
    SCAN in the weighted sectors of a Gamma-point cell (added after 308edad4e); Au with PBE on a grid point at steps
    of 2e-5 and 4e-5 bohr under ``PARSEC_GGA_HOLE_WEIGHT=off`` and its default ``on`` (``FINE_STEPS``: the GGA
    energy varies on a scale of 1e-3 bohr there, see ``au2_gga``), and at the default steps under its opt-in ``full``
    (``hole``, ``hole_full``, added after c721fcfc8);
    the same and other gradient functionals under ``PARSEC_GGA_NUCLEAR_GRADIENT=on`` (``nuclear``, added after
    7e1b4e080), whose energy is smooth there, at both kinds of steps; non-collinear PBE in the frames of
    ``PARSEC_NONCOLLINEAR_GGA_FRAME`` (added after 2bd841307: O2 at Gamma off and on a grid point, the Au pair with
    spin-orbit coupling and a 2x2x2 mesh, also in its sectors under ``PARSEC_GGA_NUCLEAR_GRADIENT=on``; added after
    46012d489, its multicollinear frame: O2 from canted moments off and on grid points and under
    ``PARSEC_GGA_NUCLEAR_GRADIENT=on``, B2 from canted moments, the H3 triangle in its 120-degree state, the Au pair;
    added after 233d98a0a, the Au pair under the default, which takes that frame for collinear moments with
    spin-orbit coupling); PBE0 and SCAN of diamond in its primitive cell in the sectors of the frame of its grid
    indices (added after e4ef47d5c); added after e4ef47d5c, O2 and the NO radical with the spin CA-LDA of a
    cluster, which the device evaluates since then (``PARSEC_DEVICE_SPIN_XC_CLUSTERS``).  The force
    compared is the total before its net part was removed (``forces_total + forces_net / N``), the derivative of the
    energy.  ``dgrid`` is the distance of the atom from the nearest grid point where the archive holds the grid.
``mpi``
    One case per launch under ``srun`` or ``mpirun`` (2 or 4 ranks, one GPU each): the MPI full-SCF runner for a
    cluster, a Gamma cell and (added 2026-11-23) the SCF of a PBE0 cell below and above the floor of the sectors of
    a Gamma-point hybrid, ``--mpi`` of the command line for a k-point mesh (and, added after 7e1b4e080, for a
    non-collinear cell against the sectors of its magnetic group in one process, with CA and, added after 2bd841307,
    with PBE, and after 46012d489 in the multicollinear frame; after 233d98a0a the Au pair under the default without
    sectors, the frame the ranks agree on; after e4ef47d5c the forces of spin-orbit and non-collinear cells on the
    k-point pools on both routine sets, the double-group sectors of their k-points, LDA+U with a mesh and at Gamma, and
    on the runner oblique cells, slabs and a wire in their sectors).  Rank 0 then runs the same input in
    one process and compares: energies within 1e-8 Ry, forces within 1e-7 Ry/bohr.
``symmetry``
    The default route against the same input without symmetry: ``--symmetry off`` with
    ``PARSEC_PERIODIC_SYMMETRY=off`` and ``PARSEC_KPOINT_SECTORS=off``; a Monkhorst-Pack mesh against the whole
    mesh written as a ``Kpoint_List`` with every shortest image of each point (equal shares of its weight), or
    against the same mesh without sectors.  SCF to 1e-9 Ry; energies within 1e-7 Ry, forces within 1e-5 Ry/bohr.
``switch``
    The off values of the switches published after 3b5d134c0 (``ALL_OFF`` below, all at once) against the result of
    3b5d134c0 itself pinned in ``tests/data/consistency_pins.json`` (``--write-pins`` records it): ``bits`` where equal,
    otherwise within 1e-9 Ry and 1e-8 Ry/bohr (GPU noise).  A later tree that publishes new switches adds their off
    values to ``ALL_OFF``; the pins stay.  Where a later tree changes a table a case reads, the pin is recomputed by
    3b5d134c0 on the new table (``w_c7n_spin_*``: the cubic ``spin_ca_*_POTRE.DAT`` of the test data).
``repeat``
    The same input twice in fresh processes: energies within 1e-10 Ry and the same number of SCF steps.  The spread
    is printed.
``traj``
    Three steps of a BFGS relaxation and of molecular dynamics (seeded velocities) of a cluster and a cell: the
    default route against ``--symmetry off`` (the dynamics in the sectors of ``PARSEC_MOVING_SECTORS=on``, which the
    default takes from 2^24 entries on) and against itself in a fresh process; every structure's energy within 1e-7 Ry
    and its positions within 1e-6 bohr.
``band``
    A short band path after the SCF (Si8, a spin cell, and a 64-atom cube above the floor of the k-point sectors):
    the default route against no symmetry, every level within 1e-7 Ry (with the SCF energy and forces as above).
``kpoint``
    A mesh the guard of PARSEC_KPOINT_MESH_GUARD treats (primitive bcc Na and spin-orbit bcc Au on the grids that
    choose the Fortran-derived routines) against the whole mesh written in [0, 1); the real solves of Gamma and of
    the time-reversal invariant points (PARSEC_KPOINT_REAL_GAMMA, PARSEC_KPOINT_TRIM_REAL, with
    PARSEC_KPOINT_KINETIC=trim) and the k-point sectors against their off values, on a basis above their floors.
``soc``
    Self-consistent spin-orbit clusters in the sectors that PARSEC_SOC_SECTORS forces at any size (``kramers``,
    ``on``) against the whole grid (``off``); a spin-orbit cell with a 2 x 2 x 2 mesh and forces in the double-group
    sectors of its k-points that ``PARSEC_SOC_KPOINT_SECTORS=on`` forces at any size, against ``off``; and (added
    after 308edad4e) the energy and forces of AuH in the Kramers sector on the device against those of the
    reference solver (``PARSEC_SOC_DEVICE_FORCES=off``) on both routine sets, forces within 1e-7 Ry/bohr; (added
    after 7e1b4e080) a non-collinear Au pair with a 2 x 2 x 2 mesh in the sectors of the magnetic group of its moments
    that ``PARSEC_NONCOLLINEAR_KPOINT_SECTORS=on`` forces at any size (parallel moments with forces, antiparallel ones
    in Kramers pairs; the guard off), against ``off``, and O2 from antiparallel moments, whose guard leaves the sectors;
    (added after 2bd841307) the parallel pair with forces under the guard and the stability test of its state
    (``PARSEC_NONCOLLINEAR_SECTOR_STABILITY``), which keeps the sectors, against ``off``, and non-collinear PBE in the
    frames of ``PARSEC_NONCOLLINEAR_GGA_FRAME`` from collinear moments against the collinear spin driver (O2 at Gamma
    on both routine sets, along z and x, O2 with a 2x2x2 mesh, the O2 cluster; energies within 1e-8 Ry, forces within
    1e-6 Ry/bohr) and the PBE Au pair in its sectors against ``off``; (added after 46012d489) the multicollinear frame
    from canted moments against the collinear spin driver (O2 at Gamma on both routine sets, with the 2x2x2 mesh, the
    O2 cluster) and O2 with the 2x2x2 mesh and the Au pair in their sectors against ``off``.
The groups ``traj``, ``band``, ``kpoint`` and ``soc`` and the MPI band case were added after the first run of the
matrix (on ed4144f13); ``--group all`` takes them.  The MPI cases also run on several nodes (the line names them).

Usage (from the root of the repository, on a node whose GPUs the process may use)::

    python src/parsec_python/acceleration/benchmarks/consistency_matrix.py --group force [--cases 'f_c8*']
    python src/parsec_python/acceleration/benchmarks/consistency_matrix.py --list
    srun -n 4 python src/parsec_python/acceleration/benchmarks/consistency_matrix.py --group mpi --cases m_h2o

The run folders go to ``--out`` (default ``$CONSISTENCY_OUT`` or ``consistency_out``); each keeps its ``parsec.in``,
``parsec.out`` where a run failed or was a base run, and ``results.json`` the numbers of every run.  ``--prepare``
writes the inputs only.  Environment of every run: ``OMP_NUM_THREADS`` of the parent split over the GPUs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import fnmatch
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PINS = ROOT / "src" / "parsec_python" / "tests" / "data" / "consistency_pins.json"
#: ``tempkry`` of PARSEC's ``const.f90``: one kelvin in Ry.
KELVIN_RY = 6.33327186e-06
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
CLI_CODE = "import sys; from parsec_python.acceleration import cli; sys.exit(cli.main(sys.argv[1:]))"
#: The variables of an MPI launch that a child process must not inherit (it would join the parent's world).
MPI_VARIABLES = (
    "PARSEC_MPI", "PMI_RANK", "PMI_SIZE", "PMI_FD", "PMI_JOBID", "PMIX_RANK", "PMIX_NAMESPACE", "PMIX_SERVER_URI2",
    "PMIX_SERVER_URI3", "PMIX_SERVER_URI4", "PMIX_SERVER_URI21", "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NTASKS",
    "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID",
)

# ---------------------------------------------------------------------------------------------------------------
# Tolerances
FORCE_TOLERANCE = 1.0e-5
FORCE_STEPS = (1.0e-3, 2.0e-3)
#: The steps of the force cases whose energy varies on a scale below FORCE_STEPS (a GGA at a grid point on a nucleus
#: of low pseudo-valence density: au2_gga)
FINE_STEPS = (2.0e-5, 4.0e-5)
MPI_ENERGY_TOLERANCE = 1.0e-8
MPI_FORCE_TOLERANCE = 1.0e-7
SYMMETRY_ENERGY_TOLERANCE = 1.0e-7
SYMMETRY_FORCE_TOLERANCE = 1.0e-5
SWITCH_ENERGY_TOLERANCE = 1.0e-9
SWITCH_FORCE_TOLERANCE = 1.0e-8
REPEAT_ENERGY_TOLERANCE = 1.0e-10
TRAJECTORY_ENERGY_TOLERANCE = 1.0e-7
TRAJECTORY_POSITION_TOLERANCE = 1.0e-6
BAND_TOLERANCE = 1.0e-7
OFFSET_DIRECTION = np.array([1.0, 0.7, 0.4]) / np.linalg.norm([1.0, 0.7, 0.4])

#: The off value of every switch published after 3b5d134c0, and the former default of every switch whose default
#: changed after it.  Each restores the bits of 3b5d134c0 on the routes it covers.
ALL_OFF = {
    "PARSEC_BAND_CONVERGENCE": "off",
    "PARSEC_BAND_REPORTED_RESIDUALS": "off",
    "PARSEC_BFGS_FIRST_STEP": "off",
    "PARSEC_CORE_FORCE_XC": "shifted",
    "PARSEC_CUPY_EXCHANGE_COLUMN_UPDATE": "off",
    "PARSEC_CUPY_SECTOR_WARM_GROWTH": "off",
    "PARSEC_FIXED_STATES_BUFFER": "off",
    "PARSEC_GAMMA_HYBRID_SECTOR_FORCES": "off",
    "PARSEC_HYBRID_IMAGE_PAIRS": "off",
    "PARSEC_HYBRID_KPOINT_FORCE_WEDGE": "off",
    "PARSEC_HYBRID_WEDGE_SECTOR_STATES": "off",
    "PARSEC_KPOINT_FOLD": "centred",
    "PARSEC_KPOINT_FORCE_GROUP": "wedge",
    "PARSEC_KPOINT_LIST_FOLD": "literal",
    "PARSEC_KPOINT_MESH_GUARD": "off",
    "PARSEC_KPOINT_REAL_GAMMA": "off",
    "PARSEC_KPOINT_SUPERCELL_LEVELS": "off",
    "PARSEC_KPOINT_TRIM_REAL": "off",
    "PARSEC_LDAU_PROJECTOR_ORBITS": "off",
    "PARSEC_LDAU_SECTOR_FORCES": "off",
    "PARSEC_LDAU_SMOOTH_PROJECTORS": "off",
    "PARSEC_LDAU_SPIN_FULL_GRID": "off",
    "PARSEC_LDAU_SPIN_SECTORS": "off",
    "PARSEC_LDAU_WEIGHTED_SECTORS": "off",
    "PARSEC_MOVE_FLAG_SPACE_GROUP": "off",
    "PARSEC_MOVING_SECTORS": "off",
    "PARSEC_ORBITAL_GROUP_META_GGA": "off",
    "PARSEC_ORBITAL_GROUP_MPI": "off",
    "PARSEC_ORBITAL_GROUP_SPIN_FLOOR": "off",
    "PARSEC_PERIODIC_IMAGE_ROWS": "off",
    "PARSEC_PERIODIC_SECTOR_DEVICES": "all",
    "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR": "off",
    "PARSEC_PROJECTOR_CENTER": "off",
    "PARSEC_SCALAR_KPOINT_WEDGE": "grid",
    "PARSEC_SECTOR_ORBITS_EXACT": "off",
    "PARSEC_SECTOR_OVERHEAD": "off",
    "PARSEC_SPIN_GUARD_DOUBLETS": "off",
    "PARSEC_SPIN_IONIC_KPOINT": "off",
    "PARSEC_SPIN_START": "weighted",
    "PARSEC_SPLINE_FORCE_CENTER": "off",
    "PARSEC_SYMMETRY_KEYWORD_ROUTINES": "fortran",
    "PARSEC_WEIGHTED_GUARD_SHORTCUT": "off",
    "PARSEC_WIRE_SLAB_GAUSSIAN": "off",
    # defaults changed after 3b5d134c0
    "PARSEC_WEIGHTED_FIRST_SHARE": "even",
    "PARSEC_GAMMA_TS_SECTORS": "off",
    "PARSEC_GAMMA_LDAU_SECTORS": "off",
    "PARSEC_SOC_SECTORS": "off",
    # published after ed4144f13 (PARSEC_SPLINE_FORCE_CENTER, PARSEC_CORE_FORCE_XC, PARSEC_SPIN_GUARD_DOUBLETS and
    # PARSEC_WIRE_SLAB_GAUSSIAN keep the values above, which restore 3b5d134c0; their values that restore ed4144f13
    # are tip, shifted, note and auto)
    "PARSEC_CUPY_COMPILE_ONCE": "off",
    "PARSEC_CUPY_SECTOR_WARM_GROWTH_HOST": "process",
    "PARSEC_MPI_SECTOR_POOL_MIN_GAIN": "0.05",
    "PARSEC_MOVING_SPIN_SECTORS": "off",
    "PARSEC_WEIGHTED_GUARD_SHORTCUT_TRANSLATIONS": "off",
    "PARSEC_ORBITAL_IRREP_ROWS": "sector",
    "PARSEC_WIRE_SLAB_GAUSSIAN_SOLVE": "off",
    "PARSEC_WIRE_SLAB_GAUSSIAN_FORCE": "gradient",
    "PARSEC_KPOINT_LIST_FORCE_GROUP": "off",
    "PARSEC_KPOINT_WAVEFUNCTIONS": "off",
    "PARSEC_GAMMA_PARSEC_DAT": "off",
    "PARSEC_KPOINT_SECTOR_CLASSES": "off",
    "PARSEC_ORDERED_SUMS": "off",  # its own sums are not bit-repeatable (cuSPARSE): GPU noise, not bits
    "PARSEC_LONG_ROW_SPLIT": "off",
    "PARSEC_MPI_ACCELERATED_BANDS": "off",
    "PARSEC_CONFINED_SETUP": "readable",
    "PARSEC_PERIODIC_OBLIQUE_SPLIT": "auto",
    "PARSEC_KPOINT_GUARD_WEDGE": "crystal",
    "PARSEC_KPOINT_ORTHOGONAL_LIST_FOLD": "off",
    "PARSEC_WEIGHTED_STATE_COUNT": "off",
    "PARSEC_BAND_BUFFER": "off",
    "PARSEC_SPLINE_SETUP": "readable",
    "PARSEC_SOC_PROJECTOR_SPLINE": "off",
    "PARSEC_SPINOR_MOVE_FLAG_SUBGROUP": "off",
    "PARSEC_RUNNER_FORTRAN_FIXED_SECTORS": "off",
    # defaults changed after 30edaacf1: the cubic spline of a species without Cubic_Spline, the projector tail
    "PARSEC_CUBIC_SPLINE_DEFAULT": "off",
    "PARSEC_PROJECTOR_TAIL": "off",
    "PARSEC_EXCHANGE_OCCUPATION_CUT": "off",
    "PARSEC_FOCK_DIIS_TAIL": "off",
    # after 233d98a0a: the bias of dexx at the orbitals of its operator, the stability test of a spin-symmetric state
    "PARSEC_FOCK_DEXX_FLOOR": "off",
    "PARSEC_FOCK_SPIN_STABILITY": "off",
    # after e4ef47d5c: the same test on meshes of several k-points
    "PARSEC_FOCK_SPIN_STABILITY_MESH": "off",
    # defaults changed after b72375f60: the continuous Perdew-Zunger correlation, the exact quadrature of the KB
    # denominators, the Hartree potential of a slab with forces
    "PARSEC_CA_CONTINUITY": "off",
    "PARSEC_KB_QUADRATURE": "trapezoid",
    "PARSEC_HARTREE_VARIATIONAL": "off",
    # after b72375f60: the Fermi level of a gap at the root of the electron count, FHI tables continued below their
    # first radial sample
    "PARSEC_FERMI_GAP_ROOT": "off",
    "PARSEC_FHI_ORIGIN": "off",
    # after a6401263f: one sector of the identity keeps the states of the full grid
    "PARSEC_IDENTITY_SECTOR_STATES": "off",
    # after a6401263f: the keywords of the files a run reads or writes choose no routines
    "PARSEC_FILE_KEYWORD_ROUTINES": "fortran",
    # after a6401263f: the exchange of periodic hybrids on the ranks of the MPI runner takes the routes of one process
    "PARSEC_MPI_EXCHANGE_POOL": "off",
    # defaults changed after a6401263f: the complex characters of the abelian little groups of the k-points
    "PARSEC_KPOINT_SECTOR_CHARACTERS": "real",
    # defaults changed after a6401263f: the sectors of a wire or slab above the size floor
    "PARSEC_SLAB_WIRE_SECTORS": "off",
    # after a6401263f: a Gamma-point cell on Fortran's general grid on the accelerated driver of the command line (off:
    # the reference solver), and the sectors of oblique cells by default (off: the full grid, the default before)
    "PARSEC_GENERAL_GRID_ACCELERATED": "off",
    "PARSEC_OBLIQUE_SECTORS": "off",
    # after a6401263f: the starting later-SCF degree back where a loop stalls after lowering it
    "PARSEC_FILTER_DEGREE_STALL": "off",
    # after e4ef47d5c: the degree of each column of the later-SCF filter from its Ritz value
    "PARSEC_FILTER_DEGREE_PLAN": "split",
    # after 897077b81: the residual below which a loop lowers the later-SCF degree (off, the default: 100 x the
    # criterion)
    "PARSEC_APPROACH_CRITERION": "off",
    # after e4ef47d5c: the converged columns of a converged first solve (band k-points) kept as they are
    "PARSEC_FIRST_SOLVE_LOCKING": "off",
    # after e4ef47d5c: the later filter of the k-point solvers with the columns of every degree in the same launches
    "PARSEC_KPOINT_FILTER_MERGE": "off",
    # after a6401263f: the local potential and the projectors Fourier-filtered to the grid
    "PARSEC_LOCAL_FILTER": "off",
    # after 897077b81: the mask of the filtered local table (narrow, opt-in; wide the default and the bits of before)
    "PARSEC_LOCAL_FILTER_MASK": "wide",
    # after c721fcfc8: the core density of the nonlinear core correction filtered with the mask of the local table
    "PARSEC_CORE_DENSITY_FILTER": "off",
    # after a6401263f: the k-point sectors of meta-GGA loops (off: one task per k-point)
    "PARSEC_KPOINT_SECTOR_META_GGA": "off",
    # defaults changed after 308edad4e: the wedge of a hybrid's Monkhorst-Pack mesh from the semilocal start, metals
    # too (auto: the start on the time-reversal pairs, the wedge after it only where no state is partly filled)
    "PARSEC_HYBRID_KPOINT_WEDGE": "auto",
    # after a6401263f: the Coulomb tail of a splined local potential beyond its Coulomb onset
    "PARSEC_SPLINE_COULOMB_TAIL": "off",
    # after 308edad4e: the full hexagonal and cubic groups of oblique cells without a density gradient
    "PARSEC_OBLIQUE_FULL_GROUP": "off",
    # after 308edad4e: the weighted sectors of the meta-GGA of a Gamma-point cell, and its floor of 2^24 entries
    "PARSEC_ORBITAL_GROUP_META_GGA_CELL": "off",
    "PARSEC_GAMMA_META_GGA_FLOOR": "former",
    # after e4ef47d5c: the weighted sectors of the hybrid of a Gamma-point cell
    "PARSEC_ORBITAL_GROUP_HYBRID_CELL": "off",
    # after e4ef47d5c: every weighted sector through the coset images of its states in the exchange (off: the self form)
    "PARSEC_WEIGHTED_EXCHANGE_IMAGES": "off",
    # after 308edad4e: the forces, relaxations and dynamics of self-consistent spin-orbit clusters on the device
    # (off: the reference solver)
    "PARSEC_SOC_DEVICE_FORCES": "off",
    # after 308edad4e: the order of the squares in the sphere test of a cluster grid (dot: the former rule; the default
    # is symmetric after 7e1b4e080)
    "PARSEC_SPHERE_TIES": "dot",
    # after 7e1b4e080: the grid the default radius rule keeps off its sphere (first: the shift of the first axis)
    "PARSEC_DOMAIN_SHELL_SHIFT": "first",
    # after 308edad4e: the double-group sectors of the k-points of a spin-orbit loop
    "PARSEC_SOC_KPOINT_SECTORS": "off",
    # after 308edad4e: the double-group sectors of the k-points of a spin-polarized spin-orbit loop (opt-in on; after
    # e4ef47d5c auto by default: the operations its spin densities are averaged over)
    "PARSEC_SOC_SPIN_KPOINT_SECTORS": "off",
    # after e4ef47d5c: the wedge of the magnetic group of the moments of non-collinear and spin-polarized spin-orbit
    # meshes (off: the whole mesh)
    "PARSEC_MAGNETIC_KPOINT_WEDGE": "off",
    # after 897077b81: the forces and relaxations of non-collinear magnetism on that wedge (off: the whole mesh), and
    # the opt-in stability test of the state of the wedge (off: none)
    "PARSEC_MAGNETIC_KPOINT_FORCE_WEDGE": "off",
    "PARSEC_MAGNETIC_WEDGE_STABILITY": "off",
    # after 308edad4e: the weighted sectors of a cluster's hybrid (off: the abelian group)
    "PARSEC_ORBITAL_GROUP_HYBRID": "off",
    # after 308edad4e: the k-point sectors of one process with several GPUs in worker processes (off: the threads, the
    # floor of a meta-GGA on several GPUs), and the k-point loops of LDA+U in the sectors (off: one task per k-point)
    "PARSEC_KPOINT_SECTOR_PROCESSES": "off",
    "PARSEC_KPOINT_SECTOR_LDAU": "off",
    # after 308edad4e: the kernels of a run compiled ahead on background threads (the same binaries)
    "PARSEC_CUPY_COMPILE_AHEAD": "off",
    # after 7e1b4e080: the exact gradient of the superposed atomic densities in the density gradient of the gradient
    # functionals (opt-in auto and on)
    "PARSEC_GGA_NUCLEAR_GRADIENT": "off",
    # after c721fcfc8: the weight of the gradient term at unresolved density holes (the default on; off the stencil's
    # gradient at every point)
    "PARSEC_GGA_HOLE_WEIGHT": "off",
    # after 7e1b4e080: the sectors of the magnetic group of the moments of a non-collinear k-point loop (auto, opt-in
    # then and the default above its floors after e4ef47d5c; on)
    "PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off",
    # after 2bd841307: the stability test of the state of such a loop in sectors in place of tests 1 and 3 of its guard
    "PARSEC_NONCOLLINEAR_SECTOR_STABILITY": "off",
    # after 46012d489: the line search along the direction of an instability that test finds and the watch of the
    # loop without sectors that continues from it
    "PARSEC_NONCOLLINEAR_SECTOR_CONTINUATION": "off",
    # after 2bd841307: the collinear and axis frames of a non-collinear gradient functional (the local frame of |m|
    # under off)
    "PARSEC_NONCOLLINEAR_GGA_FRAME": "off",
    # after 233d98a0a: the gradient of an oblique grid averaged over the group of its lattice (opt-in on)
    "PARSEC_SYMMETRIC_GRADIENT": "off",
    # after 233d98a0a: the multicollinear frame for the collinear initial moments of PBE and PW91 with spin-orbit
    # coupling (the axis frame under off; inert under the frame's off above)
    "PARSEC_NONCOLLINEAR_MC_SPIN_ORBIT": "off",
    # after 233d98a0a: the stability test of the state of a collinear spin run in the sectors (opt-in auto; off is the
    # default)
    "PARSEC_SPIN_SECTOR_STABILITY": "off",
    # after 233d98a0a: the spin-flip route of antiparallel starts of two labels from the iteration where the two
    # solved channels are images of each other (late, the default since then)
    "PARSEC_SPIN_FLIP_SYMMETRY": "off",
    # after e4ef47d5c: periodic Pulay steps and an adaptive depth of the Anderson mixer, a mixing parameter of the
    # magnetization and of the rotation of a non-collinear field, that parameter from a stall on (all opt-in)
    "PARSEC_ANDERSON_PERIOD": "off",
    "PARSEC_ANDERSON_DEPTH": "off",
    "PARSEC_MAGNETIZATION_MIXING": "off",
    "PARSEC_MAGNETIZATION_ROTATION_MIXING": "off",
    "PARSEC_MIXING_STALL": "off",
    # after e4ef47d5c: hybrids and meta-GGAs of oblique cells, slabs and wires in the Gamma sectors
    "PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS": "off",
    "PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS": "off",
    # after e4ef47d5c: the width of the LDOS and the device of the step of Mixing_Preconditioner: ldos (opt-in; the
    # defaults here: inert without that keyword)
    "PARSEC_LDOS_TEMPERATURE": "auto",
    "PARSEC_LDOS_DEVICE": "auto",
    # after e4ef47d5c: the units of the irreducible representations of a large cluster on one GPU (auto, the default
    # since then), and the fourfold split of the Kramers sector of a spin-orbit cluster of many states or one the
    # Kramers sector would not fit (auto, the default since then; off: kramers at every size)
    "PARSEC_ORBITAL_IRREPS": "off",
    "PARSEC_SOC_AUTO_FOURFOLD": "off",
    # after e4ef47d5c: the stability test of the state of a collinear spin run on the full grid (opt-in auto)
    "PARSEC_SPIN_FULL_GRID_STABILITY": "off",
    # after e4ef47d5c: the local moments held at the signs of the start polarizations in the first iterations of a
    # collinear spin loop (opt-in auto)
    "PARSEC_SPIN_CONSTRAINED_START": "off",
    # after e4ef47d5c: the generalized Rayleigh-Ritz of the k-point solver of one device and of the rows route of the
    # pools (block: on the block route of the pools alone, as before)
    "PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES": "block",
    # defaults changed after e4ef47d5c: the generalized Rayleigh-Ritz of the CHEBFF first solve of a basis on one
    # device (0: the QR in every cycle)
    "PARSEC_CUPY_CHEBFF_GENERALIZED_RITZ": "0",
    # after e4ef47d5c: the test of the converged state of a loop of the late spin-flip route
    "PARSEC_SPIN_FLIP_LATE_CHECK": "off",
    # after e4ef47d5c: the band k-points of a chunk whose subspaces do not fit the host memory solved in parts
    "PARSEC_BAND_HOST_CHECK": "off",
    # after e4ef47d5c: the spinors of an MPI run on the k-point pools (off: the row-distributed solver; inert in one
    # process)
    "PARSEC_MPI_SPINOR_POOLS": "off",
    # after e4ef47d5c: the pseudo-atomic first subspace of CHEBFF (random first vectors under off)
    "PARSEC_ATOMIC_START": "off",
    # after e4ef47d5c: the interpolated pair densities of the exchange (ISDF; opt-in, off is the default)
    "PARSEC_FOCK_ISDF": "off",
    # after e4ef47d5c: the spin CA-LDA of a cluster on the device (off: NumPy on the host, as before), and the device
    # meta-GGA on the orbits of a cluster's commuting signed permutations (off: the host functional, as before)
    "PARSEC_DEVICE_SPIN_XC_CLUSTERS": "off",
    "PARSEC_DEVICE_META_GGA_ORBITS": "off",
    # after e4ef47d5c: run_spin_scf from the start of the collinear k-point loop (off: PARSEC 1.5's start, whose
    # channels add up to twice the starting density)
    "PARSEC_SPIN_SCF_START": "off",
    # after e4ef47d5c: the CHEBDAV first solve of a spin loop on the driver's full grid converged to the k-point
    # solver's test (off: the first solve as it comes)
    "PARSEC_SPIN_FIRST_SOLVE": "off",
    # after e4ef47d5c: the residual test of the spin loops that test one norm of the joined channels (max: PARSEC 1.5's
    # larger channel; joined is the default)
    "PARSEC_SPIN_SRE_TEST": "joined",
    # after 897077b81: the single point of a spin cell at the Gamma point under --mpi on every rank as in one process
    # (opt-in; off, the default: the k-point pools; inert in one process)
    "PARSEC_MPI_GAMMA_SPIN": "off",
    # after 897077b81: the exact wedge (stencil-keeping operations, shortest representatives, shared ties) of a mesh of
    # an oblique cell on Fortran-derived routines the input did not request (off: PARSEC 1.5's wedge)
    "PARSEC_FORTRAN_MESH_WEDGE": "off",
    # after c721fcfc8: a Kpoint_List that is a wedge of the group runs its stars under the operations that keep the
    # operators of an oblique grid (off: every operation, as before)
    "PARSEC_KPOINT_LIST_DENSITY_GROUP": "off",
    # after c721fcfc8: the exact wedges of slabs, generalized grids and magnetic spinors on Fortran-derived routines the
    # input did not request (off: PARSEC 1.5's wedges)
    "PARSEC_FORTRAN_SLAB_WEDGE": "off",
    "PARSEC_FORTRAN_GENERALIZED_WEDGE": "off",
    "PARSEC_FORTRAN_MAGNETIC_WEDGE": "off",
    # after c721fcfc8: given auxiliary directions of an oblique grid's Laplacian (opt-in; auto: PARSEC 1.5's choice)
    "PARSEC_LAPLACIAN_DIRECTIONS": "auto",
    # after 897077b81: the pure translations of order four of a supercell in the group of its Gamma sectors (off: the
    # half-cell translations alone, as before)
    "PARSEC_PERIODIC_SUPERCELL_GROUP": "off",
    # after 897077b81: the forces and relaxations of a generalized k grid on its wedge (off: the whole grid)
    "PARSEC_GENERALIZED_FORCE_WEDGE": "off",
    # after c721fcfc8: the wedge or the time-reversal pairs of a generalized k grid of a slab or wire (off: the whole
    # grid of the fewest points)
    "PARSEC_GENERALIZED_CONFINED_WEDGE": "off",
    # after 897077b81: the floor of the mixed vtau of a meta-GGA (off: the Anderson-mixed vtau as it is), and the smooth
    # floor of tau of the functionals of z = tau_W/tau where every orbital is flat (off: tau as it is)
    "PARSEC_META_GGA_VTAU_FLOOR": "off",
    "PARSEC_META_GGA_TAU_REGULARIZATION": "off",
    # after c721fcfc8: the orbital form of a functional floored at tau_W with its edge on the smooth side (off: the
    # density form and the floor with its chain rule everywhere), and the targeted filter bound of a meta-GGA's orbital
    # term (gershgorin: the Gershgorin margin, and the CPU backends' Lanczos bound alone, as before)
    "PARSEC_META_GGA_WEIZSAECKER_EDGE": "off",
    "PARSEC_META_GGA_FILTER_BOUND": "gershgorin",
    # after 897077b81: the host arrays of the k-point workers copied to their devices directly and the subspaces of a
    # closed pooled solver dropped at once (off: CuPy's pinned staging and the interpreter, as before; the same bits)
    "PARSEC_KPOINT_HOST_MEMORY": "off",
    # after 897077b81: LDA+U and the collinear spin k-point loops in the opt-in spin stability tests (inert without
    # them), and the device storage of the unfolded states of the stability test of the non-collinear k-point sectors
    # (the same numbers)
    "PARSEC_SPIN_STABILITY_LDAU": "off",
    "PARSEC_SPIN_STABILITY_KPOINTS": "off",
    "PARSEC_STABILITY_STATE_STORAGE": "host",
    # after 897077b81: the symmetry sectors of the orbitals on the CPU backends (off: the full grid there; inert on a
    # GPU)
    "PARSEC_CPU_SECTORS": "off",
    # (and the BLAS threads of those sector solves: keep, the library's count; inert without them)
    "PARSEC_CPU_SECTOR_BLAS_THREADS": "keep",
    # after c721fcfc8: LDA+U and a meta-GGA in those sectors (off: the full grid of the CPU backends; inert on a GPU)
    "PARSEC_CPU_LDAU_SECTORS": "off",
    "PARSEC_CPU_META_GGA_SECTORS": "off",
    # (and the hybrid of a cluster on the CPU backends: off, the reference solver; inert on a GPU)
    "PARSEC_CPU_HYBRID_SECTORS": "off",
    # (and its pair densities in parity classes: off, the whole box; inert without that route)
    "PARSEC_CPU_EXCHANGE_PARITY": "off",
    # after 897077b81: the structure-factor series of the local ionic potential of a small cell on the host (device: on
    # the device at every size, as before)
    "PARSEC_PERIODIC_SETUP_SERIES": "device",
    # after 897077b81: the exchange of a hybrid's wedge takes the density matrix of each k-point averaged over the
    # operations its images need (off: the orbitals and occupations of the inner loop)
    "PARSEC_HYBRID_WEDGE_LEVELS": "off",
    # after 897077b81: the spin-flip test of a spin-symmetric state with integer occupations (clusters and, after
    # c721fcfc8, meshes; auto by default after c721fcfc8, an opt-in before)
    "PARSEC_FOCK_SPIN_FLIP": "off",
    # after 897077b81: the ACE of the interpolated exchange on the occupied and the lowest empty states (all: every
    # column, as before; inert while PARSEC_FOCK_ISDF is off)
    "PARSEC_FOCK_ISDF_ACE": "all",
    # after c721fcfc8: an atom of a bulk input outside the cell chooses no routines (folded into the cell)
    "PARSEC_OUTSIDE_ATOM_ROUTINES": "fortran",
    # after c721fcfc8: the structure-factor series of the device in one module (off: the CuPy kernels, as before)
    "PARSEC_PERIODIC_SERIES_KERNELS": "off",
    # after c721fcfc8: the probe of a CHEBDAV first solve for members of degenerate levels its random vectors did not
    # reach (off: the first solve as it is)
    "PARSEC_CHEBDAV_COMPLETION": "off",
    # after c721fcfc8: LDA+U on the ranks of the MPI full-SCF runner (off: refused there, as before; inert in one
    # process)
    "PARSEC_MPI_LDAU": "off",
    # after c721fcfc8: the opt-in spin stability tests on the MPI k-point pools and on the replicated full grid of
    # --mpi (off: declined there with a NOTE, as before; inert without those tests)
    "PARSEC_SPIN_STABILITY_MPI": "off",
    # after c721fcfc8: the q sum of each target of a hybrid's k-point wedge over the extended irreducible zone of its
    # little group (off: every point of the mesh, as before)
    "PARSEC_HYBRID_LITTLE_GROUPS": "off",
    # after c721fcfc8: the start of the gate of a sector whose basis several GPUs of one process share (off: random
    # vectors, as before; inert on one GPU and while PARSEC_ATOMIC_START is off), and the least gain of the device pool
    # of one process (0.05: the memory rule alone, as before; inert on one GPU)
    "PARSEC_ATOMIC_START_DEVICE_GROUPS": "off",
    "PARSEC_CUPY_SECTOR_POOL_MIN_GAIN": "0.05",
    # after c721fcfc8: PARSEC's random stream of a CHEBFF trial basis drawn on its GPU (0: on the host and uploaded, as
    # before; the same values)
    "PARSEC_CUPY_DEVICE_RANDOM": "0",
    # after c721fcfc8: the filter graphs of the sectors that one process filters on several GPUs at once (0: no
    # graphs, as before; the same bits; inert on one GPU), and the BLAS threads of the SCF loops of a GPU run (keep:
    # the library's count, as before; inert where the launch names OPENBLAS_NUM_THREADS, as the matrix does)
    "PARSEC_CUPY_FILTER_GRAPHS": "0",
    "PARSEC_GPU_BLAS_THREADS": "keep",
    # after c721fcfc8: Kerker's filter of a bulk cell whose state screens as a metal (Mixing_Preconditioner: auto;
    # off: no preconditioner, as before)
    "PARSEC_BULK_METAL_PRECONDITIONER": "off",
    # after c721fcfc8: the rigid-band Stoner term of the LDOS step of two channels (opt-in; inert without
    # Mixing_Preconditioner: ldos)
    "PARSEC_LDOS_STONER": "off",
    # after c721fcfc8: the first solve of an input without an Eigensolver line (off: CHEBDAV, the default before)
    "PARSEC_DEFAULT_FIRST_SOLVE": "off",
}
NO_SYMMETRY_ENV = {"PARSEC_PERIODIC_SYMMETRY": "off", "PARSEC_KPOINT_SECTORS": "off"}
#: The sectors of an oblique cell for a hybrid at any size (its forces: PARSEC_GAMMA_HYBRID_SECTOR_FORCES=sectors) and
#: for a meta-GGA (the floors off), the cases added after e4ef47d5c
OBLIQUE_HYBRID_SECTORS = {"PARSEC_PERIODIC_SECTOR_FLOOR": "off", "PARSEC_GAMMA_HYBRID_SECTOR_FORCES": "sectors"}
OBLIQUE_META_GGA_SECTORS = {"PARSEC_PERIODIC_SECTOR_FLOOR": "off", "PARSEC_GAMMA_META_GGA_FLOOR": "0"}
#: The Fock-loop stop of those hybrid cases
EXX_TIGHT = "Exx_Tolerance: 1e-10 Ry\n"
#: The cases of the gradient averaged over the group of the lattice of an oblique grid (added after 233d98a0a)
SYMMETRIC_GRADIENT = {"PARSEC_SYMMETRIC_GRADIENT": "on"}
NO_SYMMETRY_ARGS = ("--symmetry", "off")
#: The atomic start of PARSEC_ATOMIC_START=auto on every basis it fills (added after d1f10a8a0): the cases of the
#: matrix lie below its size floor, so that without this no default run would start from it.
ANY_SIZE_START = {"PARSEC_ATOMIC_START_MIN_SIZE": "0"}


def with_start(structure):
    """``structure`` with :data:`ANY_SIZE_START` on all its runs."""

    structure.env = {**structure.env, **ANY_SIZE_START}
    return structure

# ---------------------------------------------------------------------------------------------------------------
# Species: (file in the repository, file name in the run folder, block of the input)

PP_FILES = {
    "C_POTRE": "examples/3d_diamond_benchmark/C_POTRE.DAT",
    "C_FHI": "examples/3d_hybrid_functionals/C_FHIPP.DAT",
    "Si_POTRE": "src/parsec_python/tests/data/Si_POTRE.DAT",
    "Si_FHI": "examples/3d_hybrid_functionals/Si_FHIPP.DAT",
    "Ge_POTRE": "src/parsec_python/tests/data/Ge_POTRE.DAT",
    "Gep_POTRE": "src/parsec_python/tests/data/Ge_POTRE.DAT",
    "Ag_POTRE": "src/parsec_python/tests/data/Ag_POTRE.DAT",
    "Agn_POTRE": "src/parsec_python/tests/data/Ag_POTRE.DAT",
    "H_POTRE": "examples/0d_benzene/H_POTRE.DAT",
    "Hw_POTRE": "examples/0d_water_geoopt/H_POTRE.DAT",
    "Ow_POTRE": "examples/0d_water_geoopt/O_POTRE.DAT",
    "O_FHI": "examples/3d_hybrid_functionals/O_FHIPP.DAT",
    "Mg_FHI": "examples/3d_hybrid_functionals/Mg_FHIPP.DAT",
    "B_FHI": "examples/3d_hybrid_functionals/B_FHIPP.DAT",
    "Na_POTRE": "src/parsec_python/tests/data/Na_POTRE.DAT",
    "Nap_POTRE": "src/parsec_python/tests/data/Na_POTRE.DAT",
    "Au_POTRE": "examples/0d_AuH/Au_POTRE.DAT",
    "Auso_POTRE": "examples/0d_AuH/Au_POTRE.DAT",
    "Hso_POTRE": "examples/0d_AuH/H_POTRE.DAT",
    "Oa_FHI": "examples/3d_hybrid_functionals/O_FHIPP.DAT",
    "Ob_FHI": "examples/3d_hybrid_functionals/O_FHIPP.DAT",
    "Bx_POTRE": "examples/0d_xps_core_levels/pseudopotentials/B_POTRE.DAT",
    "Nx_POTRE": "examples/0d_xps_core_levels/pseudopotentials/N_POTRE.DAT",
    "N_FHI": "examples/3d_hybrid_functionals/N_FHIPP.DAT",
    "Cs_POTRE": "src/parsec_python/tests/data/spin_ca_C_POTRE.DAT",
    "Ns_POTRE": "src/parsec_python/tests/data/spin_ca_N_POTRE.DAT",
    "Os_POTRE": "src/parsec_python/tests/data/spin_ca_O_POTRE.DAT",
    "Mn_POTRE": "src/parsec_python/tests/data/spin_pbe_Mn_POTRE.DAT",
    "Fe_POTRE": "src/parsec_python/tests/data/spin_pbe_Fe_POTRE.DAT",
    "Ha_POTRE": "examples/0d_AuH/H_POTRE.DAT",
    "Hb_POTRE": "examples/0d_AuH/H_POTRE.DAT",
    "Mna_POTRE": "src/parsec_python/tests/data/spin_pbe_Mn_POTRE.DAT",
    "Mnb_POTRE": "src/parsec_python/tests/data/spin_pbe_Mn_POTRE.DAT",
}


def _fhi(symbol: str, radius: float, electrons: str, core: bool = False) -> str:
    return (
        f"Atom_Type: {symbol}\nPseudopotential_Format: fhipp\nPotential_Num: 3\nLocal_Component: d\n"
        f"Core_Cutoff_Radius: {radius}\nbegin Electron_Per_Orbital\n{electrons}\nend Electron_Per_Orbital\n"
        "Cubic_Spline: .true.\n" + ("Nonlinear_Core_Correction: .true.\n" if core else "")
    )


def _potre(symbol: str, local: str, element: bool = False) -> str:
    return (
        f"Atom_Type: {symbol}\n" + (f"Element_Symbol: {symbol}\n" if element else "")
        + f"Pseudopotential_Format: martins_new\nLocal_Component: {local}\nCubic_Spline: true\n"
    )


def _labelled_potre(label: str, element: str, local: str) -> str:
    """The block of a POTRE species ``label`` of the element ``element`` (a start polarization of its own)."""

    return _potre(label, local).replace(f"Atom_Type: {label}\n", f"Atom_Type: {label}\nElement_Symbol: {element}\n")


SPECIES = {
    "C_POTRE": ("C_POTRE.DAT", _potre("C", "d")),
    "C_FHI": ("C_FHIPP.DAT", _fhi("C", 1.6, "2 2 0")),
    "Si_POTRE": ("Si_POTRE.DAT", _potre("Si", "p")),
    "Si_FHI": ("Si_FHIPP.DAT", _fhi("Si", 2.1, "2 2 0")),
    "Ge_POTRE": ("Ge_POTRE.DAT", _potre("Ge", "d")),
    "Gep_POTRE": ("Ge_POTRE.DAT", _potre("Ge", "p")),
    "Ag_POTRE": ("Ag_POTRE.DAT", _potre("Ag", "s", element=True)),
    # (without Element_Symbol, which the reader takes for every species: beside Au)
    "Agn_POTRE": ("Ag_POTRE.DAT", _potre("Ag", "s")),
    "H_POTRE": ("H_POTRE.DAT", _potre("H", "s")),
    "Hw_POTRE": ("H_POTRE.DAT", _potre("H", "s")),
    "Ow_POTRE": ("O_POTRE.DAT", _potre("O", "p")),
    "O_FHI": ("O_FHIPP.DAT", _fhi("O", 1.6, "2 4 0")),
    "Mg_FHI": ("Mg_FHIPP.DAT", _fhi("Mg", 2.6, "2 0 0", core=True)),
    "B_FHI": ("B_FHIPP.DAT", _fhi("B", 1.8, "2 1 0", core=True)),
    # POTRE tables, which the default routines of oblique cells and slabs compute (FHI tables and core corrections
    # take the Fortran-derived routines there)
    "Na_POTRE": ("Na_POTRE.DAT", _potre("Na", "d")),
    "Nap_POTRE": ("Na_POTRE.DAT", _potre("Na", "p")),
    "Au_POTRE": ("Au_POTRE.DAT", _potre("Au", "s")),
    "Auso_POTRE": ("Au_POTRE.DAT", _potre("Au", "s") + "SO_PSP: .true.\n"),
    "Hso_POTRE": ("H_POTRE.DAT", _potre("H", "s") + "SO_PSP: .false.\n"),
    # two labels of O (a broken-symmetry start)
    "Oa_FHI": ("O_a_FHIPP.DAT", _fhi("O_a", 1.6, "2 4 0").replace("Atom_Type: O_a\n", "Atom_Type: O_a\nElement_Symbol: O\n")),
    "Ob_FHI": ("O_b_FHIPP.DAT", _fhi("O_b", 1.6, "2 4 0").replace("Atom_Type: O_b\n", "Atom_Type: O_b\nElement_Symbol: O\n")),
    "Bx_POTRE": ("B_POTRE.DAT", _potre("B", "p")),
    "Nx_POTRE": ("N_POTRE.DAT", _potre("N", "p")),
    "N_FHI": ("N_FHIPP.DAT", _fhi("N", 1.6, "2 3 0")),
    "Cs_POTRE": ("C_POTRE.DAT", _potre("C", "d")),
    "Ns_POTRE": ("N_POTRE.DAT", _potre("N", "d")),
    "Os_POTRE": ("O_POTRE.DAT", _potre("O", "p")),
    "Mn_POTRE": ("Mn_POTRE.DAT", _potre("Mn", "s")),
    "Fe_POTRE": ("Fe_POTRE.DAT", _potre("Fe", "s")),
    # two labels of H and of Mn (antiferromagnetic starts, added after c721fcfc8)
    "Ha_POTRE": ("H_a_POTRE.DAT", _labelled_potre("H_a", "H", "s")),
    "Hb_POTRE": ("H_b_POTRE.DAT", _labelled_potre("H_b", "H", "s")),
    "Mna_POTRE": ("Mn_a_POTRE.DAT", _labelled_potre("Mn_a", "Mn", "s")),
    "Mnb_POTRE": ("Mn_b_POTRE.DAT", _labelled_potre("Mn_b", "Mn", "s")),
}

# ---------------------------------------------------------------------------------------------------------------
# Inputs


def coordinates(positions) -> str:
    return "".join(f"  {x:.15f} {y:.15f} {z:.15f}\n" for x, y, z in np.asarray(positions, dtype=float))


def scf_block(xc, states, *, temperature=500.0, criterion=1.0e-10, diag=1.0e-11, mixing=0.3, max_iter=400,
              forces=True, order=8, extra="") -> str:
    return (
        f"Coordinate_Unit: Cartesian_Bohr\nExpansion_Order: {order}\nCorrelation_Type: {xc}\nStates_Num: {states}\n"
        f"Fermi_Temp: {temperature:g} K\nMax_Iter: {max_iter}\nConvergence_Criterion: {criterion:g} Ry\n"
        f"Eigensolver: chebff\nDiag_Tolerance: {diag:g}\nMixing_Method: Anderson\nMixing_Param: {mixing:g}\n"
        "Memory_Param: 4\nOutput_Level: 1\n" + ("Calculate_Force: .true.\n" if forces else "") + extra
    )


def cell_head(vectors, spacing, *, boundary="bulk", fortran=None, radius=None, sad=True) -> str:
    text = f"Periodic_System: .true.\nBoundary_Conditions: {boundary}\nbegin Cell_Shape\n"
    for vector in vectors:
        text += "  " + " ".join(f"{value:.10f}" for value in np.atleast_1d(vector)) + "\n"
    text += "end Cell_Shape\nLattice_Vector_Scale: 1.0 bohr\n"
    if radius is not None:
        text += f"Boundary_Sphere_Radius: {radius:.2f}\n"
    if fortran is not None:
        text += f"Use_Fortran_Routines: {'.true.' if fortran else '.false.'}\n"
    # a hair below the spacing, so that PARSEC's adjust_step takes the intended number of points
    text += f"Grid_Spacing: {spacing * (1.0 - 1.0e-9):.14f}\n"
    if sad:
        text += "Initial_Density: sad\n"
    return text


def cluster_head(radius, spacing) -> str:
    # Grid_Shift 0: the origin is a grid point
    return (
        f"Boundary_Sphere_Radius: {radius}\nGrid_Spacing: {spacing}\nbegin Grid_Shift\n0.0 0.0 0.0\nend Grid_Shift\n"
    )


def atom_blocks(groups) -> str:
    """``groups``: (species key, positions, extra lines of the block)."""

    text = f"Atom_Types_Num: {len(groups)}\n\n"
    for key, positions, extra in groups:
        text += SPECIES[key][1] + extra + "begin Atom_Coord\n" + coordinates(positions) + "end Atom_Coord\n\n"
    return text


def mesh_text(dims) -> str:
    """A Gamma-centred Monkhorst-Pack mesh (no shift block, which would choose the Fortran-derived routines)."""

    return "Kpoint_Method: mp\nbegin Monkhorst_Pack_Grid\n" + " ".join(str(n) for n in dims) + "\nend Monkhorst_Pack_Grid\n"


def full_mesh_list(lattice, dims, periodic=3, tie_tolerance=1.0e-9, images="shortest") -> str:
    """The whole Gamma-centred mesh as a ``Kpoint_List`` (reciprocal lattice units).

    ``images="shortest"``: every point at each of its shortest images modulo the reciprocal lattice, the images
    sharing its weight equally, as the default routines compute a mesh (``PARSEC_KPOINT_FOLD``).  ``"unit"``: one
    image per point in [0, 1).  ``"centred"``: one
    image per point, each fraction in (-1/2, 1/2], as the Fortran-derived routines compute a mesh (they keep the
    written vectors of a list, and the energy of a point of the zone boundary depends on the image on an oblique
    grid)."""

    lattice = np.asarray(lattice, dtype=float)
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    rows = []
    axes = [np.arange(n) / n for n in dims]
    shifts = [(-1, 0, 1) if axis < periodic else (0,) for axis in range(3)]
    for fraction in itertools.product(*axes):
        fraction = np.array(fraction)
        fraction = fraction - np.rint(fraction)  # into [-1/2, 1/2]
        if images == "centred":
            fraction = np.where(fraction <= -0.5 + 1.0e-12, fraction + 1.0, fraction)
            rows.append((fraction, 1.0 / np.prod(dims)))
            continue
        if images == "unit":  # each fraction in [0, 1), as written by hand and by PARSEC 1.5's irrbz
            rows.append((np.where(fraction < -1.0e-12, fraction + 1.0, np.abs(fraction)), 1.0 / np.prod(dims)))
            continue
        images_of = []
        for g in itertools.product(*shifts):
            candidate = fraction - np.array(g, dtype=float)
            images_of.append((float(np.sum((candidate @ reciprocal) ** 2)), candidate))
        shortest = min(length for length, _ in images_of)
        chosen = [c for length, c in images_of if length <= shortest * (1.0 + tie_tolerance) + 1.0e-14]
        unique = []
        for c in chosen:
            if not any(np.allclose(c, u, atol=1.0e-12) for u in unique):
                unique.append(c)
        weight = 1.0 / (np.prod(dims) * len(unique))
        rows.extend((c, weight) for c in unique)
    text = "Kpoint_Method: manual\nKpoint_Unit: reciprocal_lattice_vectors\nbegin Kpoint_List\n"
    for c, weight in rows:
        text += f"  {c[0]:.16f} {c[1]:.16f} {c[2]:.16f} {weight:.16e}\n"
    return text + "end Kpoint_List\n"


@dataclass
class Structure:
    """An input as a function of the positions of its atoms."""

    name: str
    text: Callable[[np.ndarray], str]
    positions: np.ndarray
    species: tuple
    lattice: np.ndarray | None = None  # rows: periodic vectors (for distances to grid points)
    periodic: int = 0
    env: dict = field(default_factory=dict)
    args: tuple = ()
    gpus: int = 1
    snap: int | None = None  # atom moved onto its nearest grid point before the case starts
    extra_files: Callable | None = None  # positions -> {file name: text} written beside the input

    def files(self) -> dict:
        return {SPECIES[key][0]: ROOT / PP_FILES[key] for key in self.species}

    def with_text(self, name, transform) -> "Structure":
        base = self.text
        return Structure(
            name, lambda p: transform(base(p)), self.positions.copy(), self.species, self.lattice, self.periodic,
            dict(self.env), self.args, self.gpus, self.snap, self.extra_files,
        )


FCC = np.array([(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)])
A_C = 3.567 * BOHR_PER_ANGSTROM
A_SI = 10.26
A_GE = 10.69
A_AG = 7.729
A_MGO = 7.96


def diamond_cube(a):
    """Eight atoms of the conventional diamond cube: 0-3 on the fcc sites, 4-7 a quarter along the diagonal.  On the
    grid of ``a / 18`` (points half a step off the origin) atoms 4-7 sit on grid points."""

    return np.array([(b + shift) * a for shift in (0.0, 0.25) for b in FCC])


def diamond(name, key, a, xc, states, *, fortran=False, move=(0.05, 0.05, 0.05), mesh=None, spin=False,
            soc=False, extra_scf="", extra_block="", criterion=1.0e-10, forces=True, temperature=500.0):
    """A cubic cell of eight atoms (C, Si, Ge), atom 0 moved by ``move`` (C3v about [111] by default), h = a / 18."""

    positions = diamond_cube(a)
    positions[0] += np.asarray(move, dtype=float)
    vectors = np.diag([a, a, a])
    extra = extra_scf
    block = extra_block
    if spin:
        extra += "Spin_Polarization: .true.\nZero_Average_Vxc: .true.\n"
    if soc:
        extra += "SO_from_scratch: .true.\n"
        block += "SO_PSP: .true.\n"
        states *= 2
    kpoints = mesh_text(mesh) if isinstance(mesh, tuple) else (mesh or "")

    def text(p):
        return (
            cell_head(vectors, a / 18, fortran=fortran)
            + scf_block(xc, states, criterion=criterion, diag=criterion / 10, forces=forces, temperature=temperature,
                        extra=extra)
            + kpoints + atom_blocks([(key, p, block)])
        )

    return Structure(name, text, positions, (key,), vectors, 3)


def with_chebdav(structure: Structure, name: str) -> Structure:
    """``structure`` with the CHEBDAV first solve (``Eigensolver: chebdav``) instead of the CHEBFF one of
    :func:`scf_block` (the solve of an input without the label), at the default ``Diag_Tolerance`` of 1e-4, at which
    its first solve leaves members of levels out (a tight one runs it long enough to find them)."""

    def transform(text):
        text = text.replace("Eigensolver: chebff\n", "Eigensolver: chebdav\n")
        return re.sub(r"Diag_Tolerance: [^\n]*\n", "Diag_Tolerance: 0.0001\n", text)

    return structure.with_text(name, transform)


def diamond_supercell(name, key, a, xc, repeats, *, extra_states=8, criterion=1.0e-9, forces=True):
    """``repeats``^3 perfect cubes of diamond (Gamma point, h = a / 18): levels of the folded k stars of up to twelve
    members, more than the CHEBDAV block of six reaches."""

    cube = diamond_cube(a)
    positions = np.array([
        p + a * np.array(offset, dtype=float)
        for offset in np.ndindex(repeats, repeats, repeats) for p in cube
    ])
    vectors = np.diag([repeats * a] * 3)
    states = 2 * len(positions) + extra_states

    def text(p):
        return (
            cell_head(vectors, a / 18)
            + scf_block(xc, states, criterion=criterion, diag=criterion / 10, forces=forces)
            + atom_blocks([(key, p, "")])
        )

    return Structure(name, text, positions, (key,), vectors, 3)


#: The four bonds of the diamond cube's atom at the origin to atoms 4-7 (unit vectors, the order of ``diamond_cube``).
TETRAHEDRON = np.array([(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]) / np.sqrt(3.0)


def si8_td_meta(name, *, xc="scan", fortran=False, steps=1.0, criterion=1.0e-10, forces=True):
    """Si8 with atoms 4-7 moved out along their bonds to atom 0 by ``steps`` grid steps along each axis (Td about the
    origin, no face-centring translation; on the half-shifted grid of h = a/18 they stay on grid points for whole
    steps), a meta-GGA in the Gamma sectors at any size (``PARSEC_GAMMA_META_GGA_SECTORS=on``): the weighted sectors of
    ``PARSEC_ORBITAL_GROUP_META_GGA_CELL`` (added after 308edad4e)."""

    positions = diamond_cube(A_SI)
    positions[4:] = np.mod((0.25 * A_SI * np.sqrt(3.0) + steps * np.sqrt(3.0) * A_SI / 18) * TETRAHEDRON, A_SI)
    vectors = np.diag([A_SI] * 3)

    def text(p):
        return (
            cell_head(vectors, A_SI / 18, fortran=fortran)
            + scf_block(xc, 24, temperature=100.0, criterion=criterion, diag=criterion / 10, forces=forces)
            + atom_blocks([("Si_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("Si_POTRE",), vectors, 3, env={"PARSEC_GAMMA_META_GGA_SECTORS": "on"})


def c7n(name, *, fortran=False, mesh=None, criterion=1.0e-10, forces=True, move=0.03):
    """C7N in the diamond cube (spin doublet, CA), N at the origin moved by ``move`` along [111] (C3v)."""

    positions = diamond_cube(A_C)
    positions[0] += move
    vectors = np.diag([A_C] * 3)
    kpoints = mesh_text(mesh) if isinstance(mesh, tuple) else (mesh or "")

    def text(p):
        return (
            cell_head(vectors, A_C / 18, fortran=fortran)
            + scf_block("ca", 24, criterion=criterion, diag=criterion / 10, forces=forces,
                        extra="Spin_Polarization: .true.\n")
            + kpoints
            + atom_blocks([("Ns_POTRE", p[:1], "Initial_Spin_Polarization: 0.2\n"), ("Cs_POTRE", p[1:], "")])
        )

    return Structure(name, text, positions, ("Ns_POTRE", "Cs_POTRE"), vectors, 3)


def ag4(name, *, fortran=False, u=False, move=(0.05, 0.05, 0.05), criterion=1.0e-10, forces=True, mesh=None, xc="ca"):
    """fcc Ag (four atoms, local s: p and d projectors), every site on a grid point of h = a/16; atom 0 moved;
    ``mesh``: a Monkhorst-Pack mesh (Gamma alone by default); ``xc`` the functional (CA by default)."""

    positions = FCC * A_AG + 0.5 * A_AG / 16
    positions[0] += np.asarray(move, dtype=float)
    vectors = np.diag([A_AG] * 3)
    block = "ldaplusu_u 4.0 eV\n" if u else ""

    def text(p):
        return (
            cell_head(vectors, A_AG / 16, fortran=fortran)
            + scf_block(xc, 36, criterion=criterion, diag=criterion / 10, forces=forces)
            + (mesh_text(mesh) if mesh is not None else "")
            + atom_blocks([("Ag_POTRE", p, block)])
        )

    return Structure(name, text, positions, ("Ag_POTRE",), vectors, 3)


def mgo8(name, *, fortran=False):
    """Rock salt MgO (Mg FHI with a core correction, O FHI), h = a/40, O atom 4 moved by 0.05 along [111]."""

    positions = np.vstack([FCC * A_MGO, (FCC + [0.5, 0.0, 0.0]) * A_MGO])
    positions[4] += 0.05
    vectors = np.diag([A_MGO] * 3)

    def text(p):
        return (
            cell_head(vectors, A_MGO / 40, fortran=fortran)
            + scf_block("pbe", 24)
            + atom_blocks([("Mg_FHI", p[:4], ""), ("O_FHI", p[4:], "")])
        )

    return Structure(name, text, positions, ("Mg_FHI", "O_FHI"), vectors, 3)


def primitive_c2(name, mesh, *, move=0.03, criterion=1.0e-9, xc="pbe", extra=""):
    """Diamond in its primitive fcc cell (C POTRE, PBE or ``xc``), atom 1 moved along [111] (C3v), h about 0.25;
    ``extra`` lines of the SCF block."""

    half = 0.5 * A_C
    vectors = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    positions = np.array([[0.0, 0.0, 0.0], [0.25 * A_C] * 3])
    positions[1] += move
    kpoints = mesh if isinstance(mesh, str) else mesh_text(mesh)

    def text(p):
        return (
            cell_head(vectors, 0.25, fortran=False)
            + scf_block(xc, 8, criterion=criterion, diag=criterion / 10, extra=extra)
            + kpoints + atom_blocks([("C_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("C_POTRE",), vectors, 3)


def hcp_mg2(name, mesh, *, move=0.05, criterion=1.0e-9):
    """hcp Mg (two atoms, Mg FHI with its core correction: the Fortran-derived routines), atom 0 moved along c (C3v),
    h about 0.40."""

    key = "Mg_FHI"
    a, c = 3.209 * BOHR_PER_ANGSTROM, 5.211 * BOHR_PER_ANGSTROM
    vectors = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    fractions = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]])
    positions = fractions @ vectors
    positions[0, 2] += move
    kpoints = mesh if isinstance(mesh, str) else mesh_text(mesh)

    def text(p):
        return (
            cell_head(vectors, 0.40, fortran=False)
            + scf_block("pbe", 8, criterion=criterion, diag=criterion / 10)
            + kpoints + atom_blocks([(key, p, "")])
        )

    return Structure(name, text, positions, (key,), vectors, 3)


def hcp_na2(name, mesh, *, move=0.05, criterion=1.0e-9, forces=True, xc="ca", extra=""):
    """hcp Na (two atoms, TM Na without a core correction, CA: the default routines of an oblique cell), atom 0 moved
    along c (C3v), h about 0.50; ``xc`` another functional (``pbe0``: a metal's hybrid on the wedge of its mesh),
    ``extra`` lines of the SCF block."""

    a, c = 3.767 * BOHR_PER_ANGSTROM, 6.154 * BOHR_PER_ANGSTROM
    vectors = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    positions = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]]) @ vectors
    positions[0, 2] += move
    kpoints = mesh if isinstance(mesh, str) else mesh_text(mesh)

    def text(p):
        return (
            cell_head(vectors, 0.50, fortran=False)
            + scf_block(xc, 8, criterion=criterion, diag=criterion / 10, forces=forces, extra=extra)
            + kpoints + atom_blocks([("Na_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("Na_POTRE",), vectors, 3)


def primitive_cubic(name, kind, *, move=0.03, criterion=1.0e-9, forces=True, fortran=False, extra="", xc="ca",
                    env=None):
    """A 2 x 2 x 2 supercell of a primitive cubic cell under ``PARSEC_OBLIQUE_FULL_GROUP=auto`` (CA; the floor of the
    sectors and their fixed cost off): ``fcc`` diamond Si (POTRE, 16 atoms, h about 0.6), atom 1 moved along z (C2v about z, whose two-fold
    axis is no signed permutation of the grid axes); ``bcc`` Na (POTRE, 8 atoms, h about 0.6), atom 1 moved along z
    (C4v).  Both keep an operation of the full cubic group that the signed permutations of the grid axes do not hold.
    ``xc`` another functional (``pbe`` with ``PARSEC_SYMMETRIC_GRADIENT=on`` in ``env``: a GGA in the full group),
    ``env`` more switches."""

    if kind == "fcc":
        key, a, basis, states = "Si_POTRE", A_SI, [np.zeros(3), np.full(3, 0.25 * A_SI)], 40
        vectors = np.array([[0.0, 0.5 * a, 0.5 * a], [0.5 * a, 0.0, 0.5 * a], [0.5 * a, 0.5 * a, 0.0]])
    else:
        key, a, basis, states = "Na_POTRE", 7.98, [np.zeros(3)], 12
        vectors = np.array([[-0.5 * a, 0.5 * a, 0.5 * a], [0.5 * a, -0.5 * a, 0.5 * a], [0.5 * a, 0.5 * a, -0.5 * a]])
    positions = np.array([
        position + i * vectors[0] + j * vectors[1] + k * vectors[2]
        for i in range(2) for j in range(2) for k in range(2) for position in basis
    ])
    positions[1, 2] += move
    supercell = 2.0 * vectors

    def text(p):
        return (
            cell_head(supercell, 0.60, fortran=fortran)
            + scf_block(xc, states, criterion=criterion, diag=criterion / 10, forces=forces, extra=extra)
            + atom_blocks([(key, p, "")])
        )

    # (the fixed cost of a sector off: these small cells take the plan of the least rows x states, the full cubic
    # group, which the default cost of a sector gives larger cells)
    return Structure(name, text, positions, (key,), supercell, 3,
                     env={"PARSEC_OBLIQUE_FULL_GROUP": "auto", "PARSEC_PERIODIC_SECTOR_FLOOR": "off",
                          "PARSEC_SECTOR_OVERHEAD": "off", **(env or {})})


MD_RESTART_LINES = (
    "Molecular_Dynamics: .true.\nStep_num: 3\nTinit: 300.0\nT_Final: 300.0\nT_Step: 0.0\nTime_Step: 40.0\n"
    "Restart_mode: .true.\n"
)


def md_restart(symbols, atom, direction, amount=0.002):
    """``mdinit.dat`` of a symmetric start: the previous structure is the current one with ``atom`` moved back by
    ``amount`` bohr along ``direction`` (an axis of the group the structure keeps), no other velocity, so that the
    trajectory keeps the group (the dynamics in sectors, PARSEC_MOVING_SECTORS)."""

    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)

    def files(positions):
        from parsec_python.MolecularDynamics.atomic_masses import atomic_masses
        from parsec_python.MolecularDynamics.md_files import format_md_restart
        from parsec_python.MolecularDynamics.moldyn import MolecularDynamicsState

        count = len(symbols)
        previous = np.array(positions, dtype=float)
        previous[atom] -= amount * direction
        state = MolecularDynamicsState(
            masses=np.asarray(atomic_masses(list(symbols)), dtype=float),
            movable=np.ones(count, dtype=np.int64),
            current_positions=np.array(positions, dtype=float),
            previous_positions=previous,
            velocities=np.zeros((count, 3)),
            accelerations=np.zeros((count, 3)),
            temperature=300.0,
            frame=4,
            move_count=0,
            restarted=True,
        )
        return {"mdinit.dat": format_md_restart(state)}

    return files


RELAX_LINES = "Minimization: bfgs\nMovement_Num: 3\nForce_Min: 1e-5 Ry/bohr\n"
MD_LINES = (
    "Molecular_Dynamics: .true.\nStep_num: 3\nTinit: 300.0\nT_Final: 300.0\nT_Step: 0.0\nTime_Step: 40.0\n"
    "Rng_Seed: 7\n"
)
BAND_LINES = "begin bandstruc\n1 0.0 0.0 0.0  0.5 0.0 0.0  G-X\n1 0.5 0.0 0.0  0.5 0.5 0.0  X-M\nend bandstruc\n"


def ch4_c3v(name, extra, *, criterion=1.0e-9):
    """CH4 (C FHI at the origin, H POTRE) with the first H moved out along its bond by 0.1 bohr (C3v), ``extra``
    lines (a relaxation or dynamics)."""

    d = 1.1859538349
    hydrogens = np.array([[d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]])
    hydrogens[0] *= 1.0 + 0.1 / np.linalg.norm(hydrogens[0])
    positions = np.vstack([[[0.0, 0.0, 0.0]], hydrogens])

    def text(p):
        return cluster_head(9.0, 0.25) + scf_block("pbe", 8, criterion=criterion, diag=criterion / 10,
                                                   extra=extra) + atom_blocks(
            [("C_FHI", p[:1], ""), ("H_POTRE", p[1:], "")]
        )

    return Structure(name, text, positions, ("C_FHI", "H_POTRE"), None, 0)


def c64_cube(name, mesh=None, *, move=0.05, extra="", criterion=1.0e-9, forces=True):
    """64 carbon atoms (2x2x2 diamond cubes, C POTRE, PBE) on h = a/24 with 160 states: 110,592 points x 160 states,
    above the 2^24 entries of the floor of the k-point sectors and of PARSEC_KPOINT_REAL_GAMMA; atom 0 moved along
    [111] by ``move``."""

    positions = np.array([cell + site for cell in itertools.product((0.0, A_C), repeat=3)
                          for site in diamond_cube(A_C)])
    positions[0] += move
    side = 2.0 * A_C
    vectors = np.diag([side] * 3)
    kpoints = mesh_text(mesh) if isinstance(mesh, tuple) else (mesh or "")

    def text(p):
        return (
            cell_head(vectors, A_C / 24, fortran=False)
            + scf_block("pbe", 160, criterion=criterion, diag=criterion / 10, forces=forces, extra=extra)
            + kpoints + atom_blocks([("C_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("C_POTRE",), vectors, 3)


def bcc_guarded(name, metal, kpoints, *, criterion=1.0e-9):
    """A primitive bcc cell on a grid coarse enough to choose the Fortran-derived routines (12 points or fewer an axis)
    where a mesh point has a free level below zero (PARSEC_KPOINT_MESH_GUARD): Na (a = 7.99, h 0.6, 6x6x6) or Au with
    spin-orbit coupling (a = 6.2, h 0.5, 4x4x4); CA, order 12, 1000 K.  ``kpoints``: a mesh or a list."""

    a, spacing, dims, states, key, extra = {
        "na": (7.99, 0.6, (6, 6, 6), 8, "Nap_POTRE", ""),
        "au_soc": (6.2, 0.5, (4, 4, 4), 16, "Auso_POTRE", "SO_from_scratch: .true.\n"),
    }[metal]
    half = 0.5 * a
    vectors = np.array([[-half, half, half], [half, -half, half], [half, half, -half]])
    positions = np.zeros((1, 3))
    block = mesh_text(dims) if kpoints == "mesh" else full_mesh_list(vectors, dims, images="unit")

    def text(p):
        return (
            cell_head(vectors, spacing, sad=False)
            + scf_block("ca", states, temperature=1000.0, criterion=criterion, diag=criterion / 10, order=12,
                        forces=False, extra=extra)
            + block + atom_blocks([(key, p, "")])
        )

    return Structure(name, text, positions, (key,), vectors, 3)


def au2_soc(name, *, hydride=False, criterion=1.0e-9, forces=False, positions=None, env=None, fortran=False):
    """Au2 (or AuH) with self-consistent spin-orbit coupling (TM Au with its spin-orbit channels, CA), along z.  The
    symmetry checks have no forces (``forces``: their forces, which ran on the reference solver without spin-orbit
    sectors before PARSEC_SOC_DEVICE_FORCES; the force cases added after 308edad4e take them on the device, in the
    sectors that ``env`` asks for).  ``positions`` replaces the atoms along z of the default; ``fortran`` adds
    ``Use_Fortran_Routines``."""

    if hydride:
        default = np.array([[0.0, 0.0, -1.445], [0.0, 0.0, 1.445]])
        groups = lambda p: [("Auso_POTRE", p[:1], ""), ("Hso_POTRE", p[1:], "")]
        species, states = ("Auso_POTRE", "Hso_POTRE"), 20
    else:
        default = np.array([[0.0, 0.0, -2.36], [0.0, 0.0, 2.36]])
        groups = lambda p: [("Auso_POTRE", p, "")]
        species, states = ("Auso_POTRE",), 30
    positions = default if positions is None else np.asarray(positions, dtype=float)

    def text(p):
        return (
            cluster_head(9.0, 0.35)
            + scf_block("ca", states, temperature=300.0, criterion=criterion, diag=criterion / 10, mixing=0.25,
                        forces=forces,
                        extra="SO_from_scratch: .true.\n" + ("Use_Fortran_Routines: .true.\n" if fortran else ""))
            + atom_blocks(groups(p))
        )

    return Structure(name, text, positions, species, None, 0, env=dict(env or {}))


def ge5_soc(name, *, criterion=1.0e-10, env=None):
    """A Ge5 square pyramid (C4v about z) with self-consistent spin-orbit coupling (Ge with its spin-orbit channels and
    core correction, CA), forces; the apex on a grid point (z = 3h), the base atoms off the grid.  Added after
    308edad4e for the device forces (PARSEC_SOC_DEVICE_FORCES)."""

    positions = np.array([[0.0, 0.0, 1.2], [2.3, 2.3, -1.2], [-2.3, 2.3, -1.2], [2.3, -2.3, -1.2], [-2.3, -2.3, -1.2]])

    def text(p):
        return (
            cluster_head(10.5, 0.4)
            + scf_block("ca", 32, temperature=300.0, criterion=criterion, diag=criterion / 10, mixing=0.25,
                        extra="SO_from_scratch: .true.\n")
            + atom_blocks([("Ge_POTRE", p, "SO_PSP: .true.\n")])
        )

    return Structure(name, text, positions, ("Ge_POTRE",), None, 0, env=dict(env or {}))


def au20_soc(name, *, criterion=1.0e-9):
    """The Au20 tetrahedron (Td, the group D2 of its axes on the grid) with self-consistent spin-orbit coupling, forces
    (h = 0.4 bohr, 16 bohr sphere, 236 states).  Added after 308edad4e: the base structure in the sectors of
    PARSEC_SOC_SECTORS=auto (the Kramers sector, split by S4z under PARSEC_SOC_AUTO_FOURFOLD=auto after e4ef47d5c), the
    moved atom leaves no two-fold operation (the whole grid)."""

    unit = 2.88 / 2 ** 0.5 / 0.529177 * 0.98
    found = []
    for x, y, z in itertools.product((-1.5, -0.5, 0.5, 1.5), repeat=3):
        if int(round(x + y + z + 4.5)) % 2:
            continue
        if max(x + y + z, x - y - z, -x + y - z, -x - y + z) <= 1.5 + 1e-9:
            found.append((x * unit, y * unit, z * unit))
    positions = np.array(found)

    def text(p):
        return (
            cluster_head(16.0, 0.4)
            + scf_block("ca", 236, temperature=300.0, criterion=criterion, diag=criterion / 10, mixing=0.25,
                        extra="SO_from_scratch: .true.\n")
            + atom_blocks([("Auso_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("Auso_POTRE",), None, 0)


def au2_noncollinear(name, moments, *, criterion=1.0e-10, move=0.05, forces=True):
    """Two Au atoms 8 bohr apart along z in an 8 x 8 x 16 bohr cell with non-collinear magnetism (TM Au with its
    spin-orbit channels, CA, 1000 K, initial polarization 0.3, the moments ``moments`` of the two atoms), atom 0 moved by
    ``move`` along z, the 2 x 2 x 2 mesh, h = 0.4 bohr.  Added after 7e1b4e080: the sectors of the magnetic group of the
    moments (PARSEC_NONCOLLINEAR_KPOINT_SECTORS); the moments decay in the SCF of this cell, the field of its start is
    theirs."""

    vectors = np.diag([8.0, 8.0, 16.0])
    positions = np.array([[4.0, 4.0, 4.0 + move], [4.0, 4.0, 12.0]])
    rows = "".join(f"  {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in np.asarray(moments, dtype=float))

    def text(p):
        blocks = atom_blocks([("Auso_POTRE", p, "Initial_Spin_Polarization: 0.3\n")]).rstrip("\n")
        return (
            cell_head(vectors, 0.4)
            + scf_block("ca", 40, temperature=1000.0, criterion=criterion, diag=criterion / 10, mixing=0.25,
                        forces=forces, extra="Non_Collinear_magnetism: .true.\n")
            + mesh_text((2, 2, 2)) + blocks + "\nbegin Initial_NCL_Moment\n" + rows + "end Initial_NCL_Moment\n\n"
        )

    return Structure(name, text, positions, ("Auso_POTRE",), vectors, 3)


def o2_noncollinear(name, *, criterion=1.0e-8):
    """O2 along z (bond 2.28 bohr) in a 12 bohr cube with non-collinear magnetism and antiparallel start moments, no
    spin-orbit coupling, CA, 500 K, Gamma, h = 0.3 bohr.  Added after 7e1b4e080: the sectors of the magnetic group of the
    moments (the inversion between the atoms times time reversal pairs them) would keep a symmetric state 77 mRy above the
    triplet that the loop without sectors reaches; the guard of PARSEC_KPOINT_SECTOR_GUARD sends the loop back to one task
    per k-point (its pi* levels half filled across a sector and its Kramers partner: test 1 of the guard; after
    2bd841307 the stability test of PARSEC_NONCOLLINEAR_SECTOR_STABILITY at the end of the loop)."""

    vectors = np.diag([12.0, 12.0, 12.0])
    positions = np.array([[6.0, 6.0, 4.86], [6.0, 6.0, 7.14]])

    def text(p):
        blocks = atom_blocks([("Os_POTRE", p, "Initial_Spin_Polarization: 0.3\n")]).rstrip("\n")
        return (
            cell_head(vectors, 0.3)
            + scf_block("ca", 16, temperature=500.0, criterion=criterion, diag=criterion / 10, mixing=0.2,
                        forces=False, extra="Non_Collinear_magnetism: .true.\n")
            + blocks + "\nbegin Initial_NCL_Moment\n  0 0 1\n  0 0 -1\nend Initial_NCL_Moment\n\n"
        )

    return Structure(name, text, positions, ("Os_POTRE",), vectors, 3)


def o2_nc_pbe(name, *, nc=True, moments=((0, 0, 1), (0, 0, 1)), forces=True, fortran=None, mesh=None,
              criterion=1.0e-10, grid=False):
    """O2 along z with PBE (O FHI, 500 K, h = 0.3 bohr; added after 2bd841307): at Gamma in a 12 bohr cube with atom 0
    moved 0.03 bohr along z (``grid``: both atoms on grid points of the half-step shift, (6.15, 6.15, 4.95) and
    (5.85, 5.85, 7.05), the centre of the cell between them), or with the Monkhorst-Pack ``mesh`` in the 10 bohr cube
    of :func:`o2_cell`; non-collinear with the initial ``moments`` (the default frame of
    PARSEC_NONCOLLINEAR_GGA_FRAME), or collinear spin (``nc=False``), the triplet either way."""

    if grid:
        vectors = np.diag([12.0, 12.0, 12.0])
        positions = np.array([[6.15, 6.15, 4.95], [5.85, 5.85, 7.05]])
    elif mesh is None:
        vectors = np.diag([12.0, 12.0, 12.0])
        positions = np.array([[6.0, 6.0, 4.83], [6.0, 6.0, 7.14]])
    else:
        vectors = np.diag([10.0, 10.0, 10.0])
        positions = np.array([[5.0, 5.0, 3.85], [5.02, 4.99, 6.17]])
    rows = "".join(f"  {x:g} {y:g} {z:g}\n" for x, y, z in moments)

    def text(p):
        blocks = atom_blocks([("O_FHI", p, "Initial_Spin_Polarization: 0.3\n")]).rstrip("\n")
        extra = "Non_Collinear_magnetism: .true.\n" if nc else "Spin_Polarization: .true.\n"
        return (
            cell_head(vectors, 0.3, fortran=fortran)
            + scf_block("pbe", 16 if nc else 10, temperature=500.0, criterion=criterion, diag=criterion / 10,
                        mixing=0.2, forces=forces, extra=extra)
            + (mesh_text(mesh) if mesh is not None else "") + blocks
            + ("\nbegin Initial_NCL_Moment\n" + rows + "end Initial_NCL_Moment\n" if nc else "") + "\n"
        )

    return Structure(name, text, positions, ("O_FHI",), vectors, 3)


def b2_nc_pbe(name, *, nc=True, moments=((0, 0, 1), (0, 0, 1)), criterion=1.0e-10, forces=True):
    """B2 with PBE and the core correction of B FHI (added after 2bd841307), at Gamma in a 12 bohr cube, h = 0.3,
    500 K, atom 1 off the axis, ``Initial_Spin_Polarization`` 0.3; non-collinear with ``moments`` or collinear spin
    (``nc=False``).  From parallel moments along z the first solve leaves transverse moments that the axis frame of the
    principal axis rewarded (the loop wandered off to a canted state 39 mRy below the quintet and did not converge);
    the collinear frame keeps the moments on z."""

    vectors = np.diag([12.0, 12.0, 12.0])
    positions = np.array([[6.0, 6.0, 4.47], [6.03, 5.98, 7.52]])
    rows = "".join(f"  {x:g} {y:g} {z:g}\n" for x, y, z in moments)

    def text(p):
        blocks = atom_blocks([("B_FHI", p, "Initial_Spin_Polarization: 0.3\n")]).rstrip("\n")
        extra = "Non_Collinear_magnetism: .true.\n" if nc else "Spin_Polarization: .true.\n"
        return (
            cell_head(vectors, 0.3)
            + scf_block("pbe", 16 if nc else 10, temperature=500.0, criterion=criterion, diag=criterion / 10,
                        mixing=0.2, forces=forces, extra=extra)
            + blocks + ("\nbegin Initial_NCL_Moment\n" + rows + "end Initial_NCL_Moment\n" if nc else "") + "\n"
        )

    return Structure(name, text, positions, ("B_FHI",), vectors, 3)


def o2_nc_cluster(name):
    """:func:`o2` (the O2 triplet cluster, PBE, atom 1 off the axis) as a non-collinear run with its moments along y
    (added after 2bd841307: the collinear frame of PARSEC_NONCOLLINEAR_GGA_FRAME)."""

    return o2(name).with_text(name, lambda text: text.replace("States_Num: 10\n", "States_Num: 16\n").replace(
        "Spin_Polarization: .true.\n", "Non_Collinear_magnetism: .true.\n")
        + "begin Initial_NCL_Moment\n  0 1 0\n  0 1 0\nend Initial_NCL_Moment\n")


#: the multicollinear frame of a non-collinear gradient functional (added after 46012d489)
MULTICOLLINEAR = {"PARSEC_NONCOLLINEAR_GGA_FRAME": "multicollinear"}
#: canted initial moments 45 degrees apart (in the xz plane)
CANTED_45 = ((0.0, 0.0, 1.0), (0.707107, 0.0, 0.707107))


def multicollinear(structure):
    """``structure`` under ``PARSEC_NONCOLLINEAR_GGA_FRAME=multicollinear`` (its runs and those of its reference)."""

    structure.env = {**structure.env, **MULTICOLLINEAR}
    return structure


#: the axis frame of spin-orbit coupling for collinear initial moments of PBE (added after 233d98a0a, whose default
#: takes the multicollinear frame there where a device sums it: the cases of the axis frame keep it)
AXIS_FRAME = {"PARSEC_NONCOLLINEAR_MC_SPIN_ORBIT": "off"}


def axis_frame(structure):
    """``structure`` under ``PARSEC_NONCOLLINEAR_MC_SPIN_ORBIT=off`` (its runs and those of its reference)."""

    structure.env = {**structure.env, **AXIS_FRAME}
    return structure


def h3_nc_pbe(name, *, criterion=1.0e-10, forces=True):
    """An H3 triangle (H POTRE, side 4 bohr, PBE, 500 K) in its 120-degree non-collinear state (initial moments in the
    plane 120 degrees apart, ``Initial_Spin_Polarization`` 0.8), a cluster of radius 9 bohr at h = 0.45 about a grid
    point, atom 1 moved 0.03 bohr along y (added after 46012d489: the multicollinear frame; the local frame converges
    this state, 2.3 mRy above the multicollinear one)."""

    r = 4.0 / np.sqrt(3.0)
    angles = np.deg2rad([90.0, 210.0, 330.0])
    positions = np.stack([r * np.cos(angles), r * np.sin(angles), np.zeros(3)], axis=1)
    positions[1, 1] += 0.03
    s3 = np.sqrt(3.0) / 2.0

    def text(p):
        return (
            cluster_head(9.0, 0.45)
            + scf_block("pbe", 10, temperature=500.0, criterion=criterion, diag=criterion / 10, mixing=0.2,
                        forces=forces, extra="Non_Collinear_magnetism: .true.\n")
            + atom_blocks([("H_POTRE", p, "Initial_Spin_Polarization: 0.8\n")]).rstrip("\n")
            + f"\nbegin Initial_NCL_Moment\n  1 0 0\n  -0.5 {s3:.6f} 0\n  -0.5 {-s3:.6f} 0\nend Initial_NCL_Moment\n\n"
        )

    return Structure(name, text, positions, ("H_POTRE",), None, 0)


def o2_hex_nc_pbe(name, *, fortran=None, criterion=1.0e-10):
    """O2 (O POTRE, PBE, 500 K) in a hexagonal 9 bohr cell at Gamma, h = 0.35, from moments 45 degrees apart (added
    after 46012d489: the multicollinear frame on an oblique grid, whose gradients the host takes around the device's
    pointwise sum); the Fortran-derived routines (``fortran`` True) or the default ones (``False``: the oblique stencil
    of ``V_xc.pbe._oblique_mix``; also what ``None`` chooses for this input with forces)."""

    vectors = np.array([[9.0, 0.0, 0.0], [-4.5, 4.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 9.0]])
    centre = 0.5 * vectors.sum(axis=0)
    positions = np.array([centre + [0.0, 0.0, -1.17], centre + [0.03, -0.02, 1.14]])

    def text(p):
        blocks = atom_blocks([("Os_POTRE", p, "Initial_Spin_Polarization: 0.3\n")]).rstrip("\n")
        return (
            cell_head(vectors, 0.35, fortran=fortran)
            + scf_block("pbe", 16, temperature=500.0, criterion=criterion, diag=criterion / 10, mixing=0.2,
                        forces=True, extra="Non_Collinear_magnetism: .true.\n")
            + blocks + "\nbegin Initial_NCL_Moment\n  0 0 1\n  0.707107 0 0.707107\nend Initial_NCL_Moment\n\n"
        )

    return Structure(name, text, positions, ("Os_POTRE",), vectors, 3)


def au2_nc_pbe(name, moments=((0, 0, 1), (0, 0, 1)), *, forces=True, criterion=1.0e-10, env=None):
    """:func:`au2_noncollinear` with PBE (added after 2bd841307: the axis frame of spin-orbit coupling; its moments
    decay, as with CA)."""

    base = au2_noncollinear(name, [list(m) for m in moments], criterion=criterion, forces=forces)
    structure = base.with_text(name, lambda text: text.replace("Correlation_Type: ca\n", "Correlation_Type: pbe\n"))
    structure.env = dict(env or {})
    return structure


def _hybrid_tolerance(xc) -> str:
    """The Fock-loop stop of a hybrid ``xc`` in a case (1e-10 Ry: totals to about 1e-10 Ry), none for another."""

    return "Exx_Tolerance: 1e-10 Ry\n" if xc in ("pbe0", "hse06", "b3lyp", "hf") else ""


def ch4(name, *, perturb=True, offset_h=None, criterion=1.0e-10, xc="pbe", scale=1.0, extra=""):
    """CH4 (C FHI at the origin, a grid point; H POTRE), the H atoms moved off the Td sites unless ``perturb`` is
    false; ``offset_h`` moves the first H by that many bohr along x; ``xc`` a functional (a hybrid with its Fock loop
    to 1e-10 Ry); ``scale`` the C-H bonds (Td kept); ``extra`` lines of the SCF block (a relaxation)."""

    d = 1.1859538349 * scale
    hydrogens = np.array([[d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]])
    if perturb:
        hydrogens = hydrogens + np.array(
            [[0.04, -0.02, 0.01], [-0.01, 0.03, -0.02], [0.02, 0.01, 0.03], [-0.03, -0.01, 0.02]]
        )
    if offset_h is not None:
        hydrogens[0, 0] += offset_h
    positions = np.vstack([[[0.0, 0.0, 0.0]], hydrogens])

    def text(p):
        return cluster_head(9.0, 0.25) + scf_block(
            xc, 8, criterion=criterion, diag=criterion / 10, extra=_hybrid_tolerance(xc) + extra
        ) + atom_blocks([("C_FHI", p[:1], ""), ("H_POTRE", p[1:], "")])

    return Structure(name, text, positions, ("C_FHI", "H_POTRE"), None, 0)


def h2o(name, *, criterion=1.0e-10, ignore_symmetry=False):
    """H2O (TM O and H, CA), C2v, O on a grid point (0, -0.3, 0); the box of the atoms is centred on the origin, so
    that PARSEC does not re-centre the cluster (``center_cluster_geometry``) at any step.  ``ignore_symmetry``: the
    group is not used (one process solves the full grid, the MPI runner one sector of the identity)."""

    positions = np.array([[0.0, -0.3, 0.0], [1.6, 0.3, 0.0], [-1.6, 0.3, 0.0]])
    extra = "Ignore_Symmetry: .true.\n" if ignore_symmetry else ""

    def text(p):
        return cluster_head(10.0, 0.30) + scf_block(
            "ca", 8, criterion=criterion, diag=criterion / 10, extra=extra
        ) + atom_blocks([("Ow_POTRE", p[:1], ""), ("Hw_POTRE", p[1:], "")])

    return Structure(name, text, positions, ("Ow_POTRE", "Hw_POTRE"), None, 0)


def ag3(name):
    """Ag3 (TM Ag, local s, CA), atom 0 at the origin (a grid point)."""

    positions = np.array([[0.0, 0.0, 0.0], [-4.8, 0.05, 0.03], [4.75, -0.03, -0.05]])

    def text(p):
        return cluster_head(10.0, 0.45) + scf_block("ca", 26) + atom_blocks([("Ag_POTRE", p, "")])

    return Structure(name, text, positions, ("Ag_POTRE",), None, 0)


def ag3_c2v(name, *, u=True, spin=False, criterion=1.0e-10, forces=True, ignore_symmetry=False, eigensolver=None,
            extra=""):
    """An isosceles Ag3 triangle in the xy plane (TM Ag, local s; C2v about the y axis), LDA+U with U = 4 eV on
    every atom where ``u``; the apex on the grid point (0, 2.25, 0) of h = 0.45 and the base atoms off the grid points,
    the box of the atoms centred on the origin (no re-centring).  CA, or with ``spin`` PBE from a start polarization of
    0.3 (the doublet).  ``ignore_symmetry``: one process solves the full grid, the MPI runner one sector of the identity
    whose basis its ranks share; ``eigensolver``: the method in place of CHEBFF (added after c721fcfc8)."""

    positions = np.array([[0.0, 2.25, 0.0], [2.53, -2.25, 0.0], [-2.53, -2.25, 0.0]])
    block = "ldaplusu_u 4.0 eV\n" if u else ""
    lines = extra
    if ignore_symmetry:
        lines += "Ignore_Symmetry: .true.\n"
    if spin:
        lines += "Spin_Polarization: .true.\n"

    def text(p):
        body = cluster_head(10.0, 0.45) + scf_block("pbe" if spin else "ca", 30, criterion=criterion,
                                                    diag=criterion / 10, forces=forces, extra=lines)
        if eigensolver is not None:
            body = body.replace("Eigensolver: chebff\n", f"Eigensolver: {eigensolver}\n")
        return body + atom_blocks([("Ag_POTRE", p, block + ("Initial_Spin_Polarization: 0.3\n" if spin else ""))])

    return Structure(name, text, positions, ("Ag_POTRE",), None, 0)


#: PARSEC_GGA_NUCLEAR_GRADIENT=on: the exact gradient of the superposed atomic densities in the density gradient of
#: the gradient functionals (V_xc/nuclear_gradient.py; added after 7e1b4e080)
NUCLEAR_ON = {"PARSEC_GGA_NUCLEAR_GRADIENT": "on"}


def nuclear(structure, **env):
    """``structure`` under ``PARSEC_GGA_NUCLEAR_GRADIENT=on`` and ``env`` (its runs and those of its reference)."""

    structure.env = {**structure.env, **NUCLEAR_ON, **env}
    return structure


#: PARSEC_GGA_HOLE_WEIGHT=on: the gradient variables of a point at the bottom of an unresolved density hole weighted
#: (V_xc/hole_weight.py; added after c721fcfc8)
HOLE_ON = {"PARSEC_GGA_HOLE_WEIGHT": "on"}


def hole(structure, **env):
    """``structure`` under ``PARSEC_GGA_HOLE_WEIGHT=on`` and ``env`` (its runs and those of its reference)."""

    structure.env = {**structure.env, **HOLE_ON, **env}
    return structure


def hole_full(structure):
    """``structure`` under ``PARSEC_GGA_HOLE_WEIGHT=full``: the weight of ``q`` alone (every point of a hole)."""

    structure.env = {**structure.env, "PARSEC_GGA_HOLE_WEIGHT": "full"}
    return structure


def hole_off(structure):
    """``structure`` under ``PARSEC_GGA_HOLE_WEIGHT=off``: the stencil's gradient at a nucleus on a grid point."""

    structure.env = {**structure.env, "PARSEC_GGA_HOLE_WEIGHT": "off"}
    return structure


def ag1_spin(name):
    """One Ag atom (TM Ag, local s, PBE, spin doublet) at the origin, a grid point (h = 0.31; the cases move it by
    their offset along OFFSET_DIRECTION).  At the grid point beside the nucleus the minority density is ~1e-12 of the
    majority one: the d shell of both channels vanishes there and the s electron is in one."""

    positions = np.zeros((1, 3))

    def text(p):
        return (cluster_head(10.0, 0.31) + scf_block("pbe", 10, extra="Spin_Polarization: .true.\n")
                + atom_blocks([("Ag_POTRE", p, "Initial_Spin_Polarization: 0.3\n")]))

    return Structure(name, text, positions, ("Ag_POTRE",), None, 0)


def au2_gga(name, *, xc="pbe", cluster=False):
    """Au2 (TM Au without a core correction, local s) with a GGA, atom 0 on a grid point (h = 0.31), atom 1 off the
    grid points.  The cell: a 6.2 bohr cube with both atoms on its (1, 1, 1) line (atom 0 at 1.5 h on every axis,
    the points of the default routines lie at (i + 1/2) h), a 4x4x4 mesh, 1000 K.  The cluster: atom 0 at
    (5h, 5h, 5h), the box of the atoms centred within 0.1 bohr of the origin (no re-centring at any step).

    The pseudo-valence density of Au is low at the nucleus (9.6e-4 e/bohr^3, 3.5e-2 one step away: the 5d shell);
    at a grid point on the nucleus the finite-difference gradient of the density grows with the offset of the atom,
    and the reduced gradient there reaches the scale of the PBE enhancement (s = 1) within about 1e-3 bohr, so that
    the discrete GGA energy varies on that scale.  The force is its derivative: the cases with these structures take
    steps of 2e-5 and 4e-5 bohr, which resolve that scale."""

    if cluster:
        a = 5 * 0.31
        positions = np.array([[a, a, a], [-a + 0.05, -a + 0.1, -a - 0.05]])

        def text(p):
            return (cluster_head(10.0, 0.31) + scf_block(xc, 16, criterion=1.0e-10, diag=1.0e-11)
                    + atom_blocks([("Au_POTRE", p, "")]))

        return Structure(name, text, positions, ("Au_POTRE",), None, 0)

    vectors = np.diag([6.2, 6.2, 6.2])
    positions = np.array([[0.0, 0.0, 0.0], [3.35, 3.35, 3.35]]) + 1.5 * 0.31

    def text(p):
        return (
            cell_head(vectors, 0.31, fortran=False, sad=False)
            + scf_block(xc, 30, temperature=1000.0, criterion=1.0e-10, diag=1.0e-11, order=6)
            + mesh_text((4, 4, 4)) + atom_blocks([("Au_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("Au_POTRE",), vectors, 3)


def o2_broken(name, *, criterion=1.0e-10, max_iter=400):
    """O2 (O FHI, PBE, spin) from opposite starting polarizations of its two atoms (labels O_a and O_b)."""

    positions = np.array([[0.0, 0.0, -1.15], [0.02, -0.01, 1.17]])

    def text(p):
        return (
            cluster_head(9.0, 0.23)
            + scf_block("pbe", 10, criterion=criterion, diag=criterion / 10, max_iter=max_iter,
                        extra="Spin_Polarization: .true.\n")
            + atom_blocks([("Oa_FHI", p[:1], "Initial_Spin_Polarization: 0.5\n"),
                           ("Ob_FHI", p[1:], "Initial_Spin_Polarization: -0.5\n")])
        )

    return Structure(name, text, positions, ("Oa_FHI", "Ob_FHI"), None, 0)


def open_dimer(name, symbol, distance, *, spacing, spin, temperature):
    """A transition-metal dimer on the z axis (PBE, 12 states) whose level at the Fermi level is a degenerate pair
    that random first vectors leave and a start that keeps the symmetry (the atomic orbitals) does not: the random
    start is the state of the run.  ``spin``: ferromagnetic starting moments."""

    positions = np.array([[0.0, 0.0, 0.5 * distance], [0.0, 0.0, -0.5 * distance]])
    key = f"{symbol}_POTRE"

    def text(p):
        return (
            cluster_head(12.0, spacing)
            + scf_block("pbe", 12, temperature=temperature, criterion=1.0e-7, diag=1.0e-8, max_iter=600, forces=False,
                        extra="Spin_Polarization: .true.\n" if spin else "")
            + atom_blocks([(key, p, "Initial_Spin_Polarization: 0.8\n" if spin else "")])
        )

    return Structure(name, text, positions, (key,), None, 0, args=NO_SYMMETRY_ARGS)


def o2(name, *, symmetric=False, criterion=1.0e-10, xc="pbe"):
    """O2 triplet (O FHI, PBE or ``xc``, spin), O 0 on a grid point (0, 0, -1.15) of h = 0.23; D-infinity-h if
    ``symmetric``.  The box of the atoms is centred on the origin within 0.1 bohr: PARSEC does not re-centre the
    cluster."""

    positions = np.array([[0.0, 0.0, -1.15], [0.0, 0.0, 1.15]]) if symmetric else np.array(
        [[0.0, 0.0, -1.15], [0.02, -0.01, 1.17]]
    )

    def text(p):
        return (
            cluster_head(9.0, 0.23)
            + scf_block(xc, 10, criterion=criterion, diag=criterion / 10,
                        extra="Spin_Polarization: .true.\n" + _hybrid_tolerance(xc))
            + atom_blocks([("O_FHI", p, "Initial_Spin_Polarization: 0.3\n")])
        )

    return Structure(name, text, positions, ("O_FHI",), None, 0)


#: The opt-in full-grid stability test of the collinear spin k-point loop, each k-point one task in both runs (added
#: after c721fcfc8: the cases of PARSEC_SPIN_STABILITY_MPI)
SPIN_KPOINT_TEST = {"PARSEC_SPIN_FULL_GRID_STABILITY": "auto", "PARSEC_KPOINT_SECTORS": "off"}


def h_chain(name, *, mesh=None, criterion=1.0e-9):
    """Two H atoms 5 bohr apart along x in a 10 bohr cube (a chain of stretched H2; spin CA from the labels H_a, H_b
    at +-1e-4, 500 K, h 0.6): the loop converges to the non-magnetic state, which is unstable against the
    antiferromagnetic one.  ``Spin_Symmetry_Sectors: off``: one process solves it on the k-point loop, as ``--mpi``
    does (added after c721fcfc8)."""

    vectors = np.diag([10.0, 10.0, 10.0])
    positions = np.array([[2.5, 5.0, 5.0], [7.5, 5.0, 5.0]])

    def text(p):
        return (
            cell_head(vectors, 0.6)
            + scf_block("ca", 6, temperature=500.0, criterion=criterion, diag=criterion / 10, max_iter=150,
                        forces=False, order=6, extra="Spin_Polarization: .true.\nSpin_Symmetry_Sectors: off\n")
            + ("" if mesh is None else mesh_text(mesh))
            + atom_blocks([("Ha_POTRE", p[:1], "Initial_Spin_Polarization: 0.0001\n"),
                           ("Hb_POTRE", p[1:], "Initial_Spin_Polarization: -0.0001\n")])
        )

    return Structure(name, text, positions, ("Ha_POTRE", "Hb_POTRE"), vectors, 3)


def mn2_afm(name, *, mesh=(2, 2, 2), criterion=1.0e-8):
    """bcc Mn2 in its cubic cell (a = 5.40 bohr, h 0.27, PBE, 300 K) from antiparallel labels +-0.5 on a mesh (added
    after c721fcfc8)."""

    a = 5.40
    vectors = np.diag([a, a, a])
    positions = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * a]])

    def text(p):
        return (
            cell_head(vectors, 0.27)
            + scf_block("pbe", 12, temperature=300.0, criterion=criterion, diag=criterion / 10, mixing=0.2,
                        max_iter=300, forces=False, extra="Spin_Polarization: .true.\n")
            + mesh_text(mesh)
            + atom_blocks([("Mna_POTRE", p[:1], "Initial_Spin_Polarization: 0.5\n"),
                           ("Mnb_POTRE", p[1:], "Initial_Spin_Polarization: -0.5\n")])
        )

    return Structure(name, text, positions, ("Mna_POTRE", "Mnb_POTRE"), vectors, 3)


def o2_cube(name, *, criterion=1.0e-9, forces=False, mesh=None):
    """O2 triplet (O POTRE, CA, spin) in a 9 bohr cube at h 0.3 (added after 897077b81): at the Gamma point a spin cell
    that one process solves in the Gamma sectors; with ``mesh`` and ``forces`` (the molecule tilted) a spin cell whose
    forces the Fortran-derived routines take (the default routines refuse spin with k-points and forces)."""

    vectors = np.diag([9.0, 9.0, 9.0])
    positions = np.array([[0.03, -0.02, -1.14], [0.0, 0.0, 1.16]]) if forces else np.array(
        [[0.0, 0.0, -1.14], [0.0, 0.0, 1.14]]
    )

    def text(p):
        return (
            cell_head(vectors, 0.3)
            + scf_block("ca", 10, temperature=300.0, criterion=criterion, diag=criterion / 10, forces=forces,
                        extra="Spin_Polarization: .true.\n")
            + ("" if mesh is None else mesh_text(mesh))
            + atom_blocks([("Os_POTRE", p, "Initial_Spin_Polarization: 0.3\n")])
        )

    return Structure(name, text, positions, ("Os_POTRE",), vectors, 3)


def o2_hexagonal(name, *, fortran=False, criterion=1.0e-9, forces=True, move=0.03, repeat=1, spacing=0.3):
    """O2 triplet (O POTRE, CA, spin) along c of a hexagonal cell (a 6.5, c 8.0 bohr, ``repeat`` x ``repeat`` in the
    plane) at h ``spacing``, the upper atom of the first molecule moved by ``move`` along c (C6v about the axis): a spin
    cell in the sectors of the frame of its grid indices (added after e4ef47d5c; ``PARSEC_OBLIQUE_SECTORS``), on the
    default routines or (``fortran``) Fortran's general grid, where a single point takes the accelerated driver from
    2^21 grid points x states on (``SCF/periodic_routes.GENERAL_GRID_SPIN_ENTRIES``: the 2 x 2 cell at h 0.25)."""

    a, c = 6.5, 8.0
    unit = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    vectors = unit * np.array([repeat, repeat, 1.0])[:, None]
    # (inside the cell, as given: an atom outside it is translated into the cell by the parser, which before
    # 2026-11-29 sent it to the Fortran-derived routines, PARSEC_OUTSIDE_ATOM_ROUTINES)
    positions = []
    for i in range(repeat):
        for j in range(repeat):
            shift = i * unit[0] + j * unit[1]
            positions += [shift + [0.0, 0.0, c - 1.14], shift + [0.0, 0.0, 1.14]]
    positions = np.array(positions)
    positions[1, 2] += move
    states = 10 * repeat * repeat

    def text(p):
        return (
            cell_head(vectors, spacing, fortran=fortran)
            + scf_block("ca", states, criterion=criterion, diag=criterion / 10, forces=forces,
                        extra="Spin_Polarization: .true.\n")
            + atom_blocks([("Os_POTRE", p, "Initial_Spin_Polarization: 0.3\n")])
        )

    return Structure(name, text, positions, ("Os_POTRE",), vectors, 3)


def no_radical(name, *, criterion=1.0e-10):
    """The NO radical (N and O POTRE of the spin fixtures, CA, spin doublet), N on the grid point (0, 0, -1.15) of
    h = 0.23, O off the grid points and off the axis (added after e4ef47d5c: the spin CA-LDA of a cluster on the
    device)."""

    positions = np.array([[0.0, 0.0, -1.15], [0.03, -0.02, 1.02]])

    def text(p):
        return (
            cluster_head(9.0, 0.23)
            + scf_block("ca", 10, criterion=criterion, diag=criterion / 10, extra="Spin_Polarization: .true.\n")
            + atom_blocks([("Ns_POTRE", p[:1], "Initial_Spin_Polarization: 0.2\n"),
                           ("Os_POTRE", p[1:], "Initial_Spin_Polarization: 0.2\n")])
        )

    return Structure(name, text, positions, ("Ns_POTRE", "Os_POTRE"), None, 0)


def o2_cell(name, *, mesh=(2, 2, 2)):
    """O2 triplet (O FHI, PBE, spin) in a 10 bohr cube at h = 0.3 with a Monkhorst-Pack mesh and forces: a spin cell
    with k-points, whose result holds the densities of its two channels (the k-point spin loop)."""

    vectors = np.diag([10.0, 10.0, 10.0])
    positions = np.array([[5.0, 5.0, 3.85], [5.02, 4.99, 6.17]])

    def text(p):
        return (
            cell_head(vectors, 0.3)
            + scf_block("pbe", 10, extra="Spin_Polarization: .true.\n")
            + mesh_text(mesh) + atom_blocks([("O_FHI", p, "Initial_Spin_Polarization: 0.3\n")])
        )

    return Structure(name, text, positions, ("O_FHI",), vectors, 3)


def bn_slab(name, *, fortran=None, mesh=None, snap=True, criterion=1.0e-10, potre=False, forces=True):
    """A monolayer of h-BN (B FHI with a core correction, N FHI) as a slab, B moved off its site; with ``snap`` the B
    atom is put on its nearest grid point first."""

    vectors = np.array([[4.73, 0.0, 0.0], [-2.365, 4.0963001599, 0.0]])
    positions = np.array([[0.0, 0.0, 0.03], [0.02, 2.7308667733, -0.02]])
    kpoints = mesh if isinstance(mesh, str) else (mesh_text(mesh) if mesh else "")

    def text(p):
        return (
            cell_head(vectors, 0.22, boundary="slab", fortran=fortran, radius=10.0, sad=False)
            + scf_block("pbe", 8, criterion=criterion, diag=criterion / 10, forces=forces) + kpoints
            + atom_blocks([(boron, p[:1], ""), (nitrogen, p[1:], "")])
        )

    # POTRE tables: the default routines of a slab (the FHI tables and the core correction of B take the Fortran-derived)
    boron, nitrogen = ("Bx_POTRE", "Nx_POTRE") if potre else ("B_FHI", "N_FHI")
    lattice = np.array([[4.73, 0.0, 0.0], [-2.365, 4.0963001599, 0.0], [0.0, 0.0, 1.0]])
    return Structure(name, text, positions, (boron, nitrogen), lattice, 2, snap=0 if snap else None)


def bn_rect_slab(name, *, nx=4, ny=2, criterion=1.0e-9, xc="pbe", extra=""):
    """Rectangular h-BN (four atoms a cell, B FHI with a core correction, N FHI, PBE or ``xc``) repeated nx x ny as a
    slab of half height 8 bohr at h 0.25, the origin on a B atom, no forces (which take a slab to the reference
    solver).  The 4 x 2 cell (2.4e7 grid points x states) lies below the floor of the sectors of a wire or slab
    (``PARSEC_SLAB_WIRE_SECTORS``, ``driver.WIRE_SLAB_FLOOR_ENTRIES``): its runs take
    ``PARSEC_PERIODIC_SECTOR_FLOOR=off``, so that the route of the sectors is checked at the cost of a small cell."""

    a = 4.73
    b = a * np.sqrt(3.0)
    lx, ly = nx * a, ny * b
    borons, nitrogens = [], []
    for i in range(nx):
        for j in range(ny):
            borons += [(i * a, j * b), (i * a + a / 2, j * b + b / 2)]
            nitrogens += [(i * a, j * b + b / 3), (i * a + a / 2, j * b + 5 * b / 6)]

    def folded(points):
        return [((x + lx / 2) % lx - lx / 2, (y + ly / 2) % ly - ly / 2, 0.0) for x, y in points]

    positions = np.array(folded(borons) + folded(nitrogens))
    count = len(borons)
    states = int(round(4 * count * 1.15)) + 4

    def text(p):
        return (
            cell_head([[lx, 0.0], [0.0, ly]], 0.25, boundary="slab", radius=8.0, sad=False)
            + scf_block(xc, states, criterion=criterion, diag=criterion / 10, forces=False, order=12, extra=extra)
            + atom_blocks([("B_FHI", p[:count], ""), ("N_FHI", p[count:], "")])
        )

    lattice = np.array([[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, 1.0]])
    return Structure(name, text, positions, ("B_FHI", "N_FHI"), lattice, 2, env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"})


def ribbon_wire(name, *, half=12.0, criterion=1.0e-9, xc="ca"):
    """An H-passivated armchair graphene ribbon along x as a wire (C FHI, H POTRE, CA; period 3 d = 8.049 bohr, the
    carbons within ``half`` bohr of the axis, the origin at a hexagon centre: the eight operations of D2h), radius
    ``half`` + 9 bohr at h 0.3, no forces: 26 atoms for 12 bohr (2.5e7 grid points x states, below the floor of the
    sectors of a wire or slab; its runs take ``PARSEC_PERIODIC_SECTOR_FLOOR=off``, as :func:`bn_rect_slab`)."""

    d, ch = 2.683, 2.06
    period = 3.0 * d
    a1 = np.array([1.5 * d, 0.5 * np.sqrt(3.0) * d])
    a2 = np.array([1.5 * d, -0.5 * np.sqrt(3.0) * d])
    basis = (np.array([d, 0.0]), np.array([0.5 * d, 0.5 * np.sqrt(3.0) * d]))
    reach = int(np.ceil(half / d)) + 6
    carbons = []
    for n in range(-reach, reach + 1):
        for m in range(-reach, reach + 1):
            for b in basis:
                p = b + n * a1 + m * a2
                if -period / 2 - 1e-6 <= p[0] < period / 2 - 1e-6 and abs(p[1]) <= half + 1e-9:
                    carbons.append(p)
    hydrogens = []
    for c in carbons:
        bonds = [other + np.array([shift, 0.0]) - c for shift in (-period, 0.0, period) for other in carbons]
        bonds = [v / np.linalg.norm(v) for v in bonds if 1e-6 < np.linalg.norm(v) < 1.1 * d]
        if len(bonds) == 2:
            direction = -(bonds[0] + bonds[1])
            hydrogens.append(c + ch * direction / np.linalg.norm(direction))
    positions = np.array([(p[0], p[1], 0.0) for p in carbons] + [(p[0], p[1], 0.0) for p in hydrogens])
    count = len(carbons)
    states = int(round((4 * count + len(hydrogens)) / 2 * 1.15)) + 4
    radius = float(np.ceil(half + 2.1 + 7.0))

    def text(p):
        return (
            cell_head([period], 0.3, boundary="wire", radius=radius, sad=False)
            + scf_block(xc, states, criterion=criterion, diag=criterion / 10, forces=False, order=12)
            + atom_blocks([("C_FHI", p[:count], ""), ("H_POTRE", p[count:], "")])
        )

    lattice = np.array([[period, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return Structure(name, text, positions, ("C_FHI", "H_POTRE"), lattice, 1, env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"})


def ge2_slab(name, *, height=6.0, env=None):
    """Two Ge atoms (POTRE with a core correction, local p, CA) in a square slab cell of 5.6 bohr at h 0.45, the domain
    |z| <= ``height``; at 6 bohr the density at the edge of the slab is 1.1e-4 e/bohr^3, where the Hartree operator of
    the slab is not symmetric (``PARSEC_HARTREE_VARIATIONAL``)."""

    positions = np.array([[0.1, -0.1, 1.2], [-2.7, 2.7, -1.1]])
    vectors = np.array([[5.6, 0.0, 0.0], [0.0, 5.6, 0.0]])

    def text(p):
        return (
            cell_head(vectors, 0.45, boundary="slab", radius=height, sad=False)
            + scf_block("ca", 8, temperature=300.0) + atom_blocks([("Gep_POTRE", p, "")])
        )

    lattice = np.array([[5.6, 0.0, 0.0], [0.0, 5.6, 0.0], [0.0, 0.0, 1.0]])
    return Structure(name, text, positions, ("Gep_POTRE",), lattice, 2, env=dict(env or {}))


def c_wire(name, *, snap=True):
    """A chain of C (C FHI, PBE) as a wire along x, two atoms per cell; with ``snap`` atom 0 sits on a grid point."""

    positions = np.array([[0.0, 0.0, 0.0], [2.4, 0.03, -0.02]])

    def text(p):
        return (
            cell_head([4.8], 0.24, boundary="wire", radius=8.0, sad=False)
            + scf_block("pbe", 8, mixing=0.2) + atom_blocks([("C_FHI", p, "")])
        )

    lattice = np.array([[4.8, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return Structure(name, text, positions, ("C_FHI",), lattice, 1, snap=0 if snap else None)


def si_pbe0(name, *, mesh=True):
    """Si in its primitive fcc cell (Si FHI), PBE0, atom 1 moved by 0.05 along x, a 2x2x2 mesh (as
    examples/3d_hybrid_functionals/Si_disp_k222/pbe0 with a Monkhorst_Pack_Grid)."""

    half = 5.13
    vectors = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    positions = np.array([[0.0, 0.0, 0.0], [2.615, 2.565, 2.565]])
    kpoints = mesh_text((2, 2, 2)) if mesh else full_mesh_list(vectors, (2, 2, 2))

    def text(p):
        return (
            cell_head(vectors, 0.25, fortran=False, sad=False)
            + scf_block("pbe0", 8, temperature=1.0, criterion=1.0e-8, diag=1.0e-9, order=12,
                        extra="Exx_Tolerance: 1e-9 Ry\n")
            + kpoints + atom_blocks([("Si_FHI", p, "")])
        )

    return Structure(name, text, positions, ("Si_FHI",), vectors, 3)


#: The Fock-loop stop of the metal hybrids of the force group (the slope needs the free energy to 1e-10 Ry)
#: Why the atom on a grid point of the Au cases is exempt (force_checks)
_GGA_ON_GRID = (
    "Au on a grid point with a GGA: the energy varies on a scale of 1e-3 bohr there (the finite-difference density "
    "gradient at a grid point on a nucleus of low pseudo-valence density; under the default PARSEC_GGA_HOLE_WEIGHT=on "
    "where the weight of the bottom of the hole turns off, 2e-3 to 5e-3 bohr from the grid point); the force is its "
    "derivative (steps of 2e-5 and 4e-5 bohr: f_au2_hole, f_au2c_hole, f_au2_pbe_fine, f_au2c_pbe_fine; under full "
    "the slopes follow it: f_au2_pbe0_hole_full)"
)
#: Why a displacement that removes the group of a metal hybrid is exempt (force_checks)
_METAL_PAIRS = (
    "the displaced structures keep no group and run on the time-reversal pairs, whose Fock loop may fill equivalent "
    "k-points unequally (a lower, broken state, an artefact of the finite mesh): their slope is that of the broken "
    "branch, not of the wedge state at the base"
)
METAL_HYBRID_EXX = "Exx_Tolerance: 1e-10 Ry\nExx_Max_Iter: 200\n"


def au2_pbe0(name, *, fortran=False, mesh=(4, 4, 4), second="Au_POTRE"):
    """bcc Au2 in its cube (a = 6.2 bohr, TM Au, PBE0, 1000 K), the second atom moved from the body centre along
    (1, 1, 1) (C3v): a metal whose levels at the Fermi level are partly filled, on the irreducible wedge of its mesh
    (PARSEC_HYBRID_KPOINT_WEDGE=on, the default since 2026-11-23).  Both atoms moved by 0.465 bohr along (1, 1, 1),
    inside the cell at either step (an atom at a corner leaves the cell at one sign and takes the input to the
    Fortran-derived routines) and the first on a point of the default routines' grid (points at (i + 1/2) h).
    ``second="Agn_POTRE"``: AuAg, whose group has no fractional translation (that of Au2, which swaps the atoms,
    keeps no grid of the Fortran-derived routines near the spacing, so they would run the time-reversal pairs)."""

    vectors = np.diag([6.2, 6.2, 6.2])
    positions = np.array([[0.0, 0.0, 0.0], [3.35, 3.35, 3.35]]) + 0.465
    if second == "Au_POTRE":
        groups, species = (lambda p: [("Au_POTRE", p, "")]), ("Au_POTRE",)
    else:
        groups, species = (lambda p: [("Au_POTRE", p[:1], ""), (second, p[1:], "")]), ("Au_POTRE", second)

    def text(p):
        return (
            cell_head(vectors, 0.31, fortran=fortran, sad=False)
            + scf_block("pbe0", 30, temperature=1000.0, criterion=1.0e-10, diag=1.0e-11, order=6,
                        extra=METAL_HYBRID_EXX)
            + mesh_text(mesh) + atom_blocks(groups(p))
        )

    return Structure(name, text, positions, species, vectors, 3)


def au2b_pbe0(name):
    """bcc Au2 in its cube as :func:`au2_pbe0`, the second atom moved from the body centre by (0.25, 0.25, 0) bohr and
    both by 0.40 bohr along (1, 1, 1): the group {E, x <-> y}, neither atom near a grid point.  A displacement along z
    keeps the group (the wedge of its mesh at every step); one along x or y removes it, so the displaced structures
    run on the time-reversal pairs."""

    vectors = np.diag([6.2, 6.2, 6.2])
    positions = np.array([[0.0, 0.0, 0.0], [3.35 + 0.25, 3.35 + 0.25, 3.35]]) + 0.40

    def text(p):
        return (
            cell_head(vectors, 0.31, fortran=False, sad=False)
            + scf_block("pbe0", 30, temperature=1000.0, criterion=1.0e-10, diag=1.0e-11, order=6,
                        extra=METAL_HYBRID_EXX)
            + mesh_text((4, 4, 4)) + atom_blocks([("Au_POTRE", p, "")])
        )

    return Structure(name, text, positions, ("Au_POTRE",), vectors, 3)


def c8_pbe0(name, *, forces=True):
    """C8 (C POTRE) at the Gamma point with PBE0, atom 0 moved along [111]."""

    return diamond(name, "C_POTRE", A_C, "pbe0", 20, criterion=1.0e-8,
                   extra_scf="Exx_Tolerance: 1e-9 Ry\n", forces=forces)


def si64_pbe0(name):
    """Si64 (2x2x2 cubes, Si FHI, h = a / 34) at the Gamma point with PBE0, no forces: a basis above the floor of the
    sectors of a Gamma-point hybrid, whose 32 abelian sectors carry the seven half-cell translations (the exchange in
    their translation classes)."""

    cells = np.array(list(itertools.product(range(2), repeat=3)), dtype=float)
    positions = (cells[:, None, :] * A_SI + diamond_cube(A_SI)[None, :, :]).reshape(-1, 3)
    vectors = np.diag([2.0 * A_SI] * 3)

    def text(p):
        return (
            cell_head(vectors, A_SI / 34, fortran=False, sad=False)
            + scf_block("pbe0", 140, temperature=1.0, criterion=1.0e-8, diag=1.0e-9, order=12, forces=False,
                        extra="Exx_Tolerance: 1e-9 Ry\n")
            + atom_blocks([("Si_FHI", p, "")])
        )

    return Structure(name, text, positions, ("Si_FHI",), vectors, 3)


# ---------------------------------------------------------------------------------------------------------------
# Checks


@dataclass
class Job:
    folder: str
    structure: Structure
    positions: np.ndarray
    env: dict = field(default_factory=dict)
    args: tuple = ()
    keep_output: bool = False


@dataclass
class Check:
    group: str
    name: str
    note: str = ""

    def structures(self) -> list:
        return []

    def jobs(self) -> dict:
        raise NotImplementedError

    def judge(self, results: dict) -> list:
        raise NotImplementedError


def _within(value, tolerance) -> bool:
    """Whether a difference is finite and within ``tolerance``: a NaN or infinite force, slope, energy or level (whose
    comparisons with a number are all false) is a failure, never a pass."""

    return value is not None and bool(np.isfinite(value)) and value <= tolerance


def compare_extras(a, b):
    """Text and verdict (None: nothing to compare) of the trajectories and band levels of two results."""

    text, ok = "", None
    if a.trajectory_energies is not None or b.trajectory_energies is not None:
        if a.trajectory_energies is None or b.trajectory_energies is None:
            return " trajectory missing in one run", False
        if a.trajectory_energies.shape != b.trajectory_energies.shape or (
            a.trajectory_positions.shape != b.trajectory_positions.shape
        ):
            return (f" trajectories of {a.trajectory_energies.size} and {b.trajectory_energies.size} structures",
                    False)
        de = float(np.max(np.abs(a.trajectory_energies - b.trajectory_energies)))
        dr = float(np.max(np.abs(a.trajectory_positions - b.trajectory_positions)))
        text += (f" trajectory {a.trajectory_energies.size} structures max|dE| {de:.2e} max|dR| {dr:.2e}"
                 f" (tol {TRAJECTORY_ENERGY_TOLERANCE:.0e}/{TRAJECTORY_POSITION_TOLERANCE:.0e})")
        ok = _within(de, TRAJECTORY_ENERGY_TOLERANCE) and _within(dr, TRAJECTORY_POSITION_TOLERANCE)
    if a.bands is not None or b.bands is not None:
        if a.bands is None or b.bands is None or a.bands.shape != b.bands.shape:
            return text + " band levels missing or of other shapes in one run", False
        # (levels missing in both runs, NaN at the same places, are left out; a level finite in one run only, or no
        # finite level at all, is a failure)
        finite_a, finite_b = np.isfinite(a.bands), np.isfinite(b.bands)
        both = finite_a & finite_b
        db = float(np.max(np.abs(a.bands[both] - b.bands[both]))) if both.any() else float("nan")
        if np.any(finite_a != finite_b):
            db = float("nan")
        text += f" bands {a.bands.shape} max|dlevel| {db:.2e} (tol {BAND_TOLERANCE:.0e})"
        ok = (ok is not False) and _within(db, BAND_TOLERANCE)
    return text, ok


def _fmt(value, spec="+.9e"):
    return "n/a" if value is None else format(value, spec)


@dataclass
class ForceCheck(Check):
    structure: Structure = None
    targets: tuple = ()
    offset: tuple | None = None  # (atom, bohr): the atom moved that far along OFFSET_DIRECTION first
    tolerance: float = FORCE_TOLERANCE
    #: documented exceptions: atom -> (steps whose slope is not judged, the reason printed[, the largest difference of
    #: force and slope that is exempt, Ry/bohr: beyond it the step fails])
    exempt: dict = field(default_factory=dict)
    #: the two steps of the central differences (bohr), the second twice the first for the Richardson value
    steps: tuple = FORCE_STEPS

    def structures(self):
        return [self.structure]

    def start(self):
        positions = self.structure.positions.copy()
        if self.offset is not None:
            atom, amount = self.offset
            positions[atom] += amount * OFFSET_DIRECTION
        return positions

    def jobs(self):
        start = self.start()
        jobs = {"base": Job(f"{self.name}/base", self.structure, start, keep_output=True)}
        for (atom, axis), step, sign in itertools.product(self.targets, self.steps, (1.0, -1.0)):
            moved = start.copy()
            moved[atom, axis] += sign * step
            jobs[(atom, axis, step, sign)] = Job(
                f"{self.name}/a{atom}x{axis}_s{step:g}_{'p' if sign > 0 else 'm'}", self.structure, moved
            )
        return jobs

    def judge(self, results):
        base = results["base"]
        lines = []
        if not base.ok:
            return [("ERROR", f"base run {base.why()}")]
        for atom, axis in self.targets:
            force = float(base.forces[atom, axis])
            slopes, diffs, missing = [], [], []
            for step in self.steps:
                plus, minus = results[(atom, axis, step, 1.0)], results[(atom, axis, step, -1.0)]
                if not (plus.ok and minus.ok):
                    missing.append(f"step {step:g}: {(plus if not plus.ok else minus).why()}")
                    slopes.append(None)
                    diffs.append(None)
                    continue
                slope = -(plus.free - minus.free) / (2.0 * step)
                slopes.append(slope)
                diffs.append(abs(force - slope))
            richardson = None
            if None not in slopes:
                richardson = (4.0 * slopes[0] - slopes[1]) / 3.0
            dgrid = base.grid_distance(atom)
            text = (
                f"atom {atom} axis {axis} F {force:+.9e} "
                + " ".join(
                    f"slope({step:g}) {_fmt(s)} diff {_fmt(d, '.2e')}" for step, s, d in zip(self.steps, slopes, diffs)
                )
                + f" rich {_fmt(richardson)} diff {_fmt(None if richardson is None else abs(force - richardson), '.2e')}"
                + f" dgrid {_fmt(dgrid, '.2e')} tol {self.tolerance:.0e} E {base.free:.10f}"
            )
            if base.moved is not None and base.moved > 1.0e-8:
                text += f" (PARSEC moved the atoms by {base.moved:.2e} bohr: the slope is not that of fixed grid)"
            factor = base.levels_factor
            if factor is not None and abs(factor - round(factor)) > 1.0e-6:
                text += f" (electrons per listed level {factor:.6f}: entropy term uncertain)"
            if missing:
                lines.append(("ERROR", text + " | " + "; ".join(missing)))
                continue
            if not np.isfinite(force) or not all(np.isfinite(slope) for slope in slopes):
                # (no exemption: a NaN or infinite force or slope is never a step that may miss)
                lines.append(("FAIL", text + " | non-finite force or slope"))
                continue
            failing = [step for step, d in zip(self.steps, diffs) if not _within(d, self.tolerance)]
            exemption = self.exempt.get(atom, ((), ""))
            exempt_steps, reason = exemption[0], exemption[1]
            bound = exemption[2] if len(exemption) > 2 else None
            first, second = (s - force for s in slopes)
            if not failing:
                lines.append(("PASS", text))
            elif all(step in exempt_steps for step in failing) and (
                bound is None or all(_within(d, bound) for step, d in zip(self.steps, diffs) if step in failing)
            ):
                within = "" if bound is None else f" (exempt up to {bound:.0e})"
                lines.append(
                    ("EXEMPT", text + f" | exempt step(s) {','.join(f'{s:g}' for s in failing)}{within}: {reason}")
                )
            elif (
                failing == [self.steps[1]]
                and _within(abs(force - richardson), self.tolerance)
                and first * second > 0.0
                and abs(second) >= 2.0 * abs(first)
            ):
                # the larger step alone misses, by the h^2 term of the central difference: the two slopes approach
                # the force from one side, about four times as far at twice the step, and their Richardson value
                # meets the tolerance (a large force with a large third derivative of the energy)
                lines.append(("EXEMPT", text + f" | step {self.steps[1]:g}: h^2 truncation of the central "
                              "difference (one-sided, Richardson within the tolerance)"))
            elif (
                _within(abs(force - richardson), self.tolerance)
                and first * second > 0.0
                and 3.0 <= abs(second) / abs(first) <= 5.0
            ):
                # both steps miss, by the h^2 term alone: one side, four times as far at twice the step, and the
                # Richardson value within the tolerance
                lines.append(("EXEMPT", text + " | both steps: h^2 truncation of the central difference (ratio "
                              f"{abs(second) / abs(first):.2f}, Richardson within the tolerance)"))
            else:
                lines.append(("FAIL", text))
        return lines


@dataclass
class SymmetryCheck(Check):
    structure: Structure = None
    reference: Structure = None  # the input without symmetry (the same input if None)
    reference_env: dict = field(default_factory=lambda: dict(NO_SYMMETRY_ENV))
    reference_args: tuple = NO_SYMMETRY_ARGS
    energy_tolerance: float = SYMMETRY_ENERGY_TOLERANCE
    force_tolerance: float = SYMMETRY_FORCE_TOLERANCE

    def structures(self):
        return [self.structure] + ([self.reference] if self.reference is not None else [])

    def jobs(self):
        reference = self.reference or self.structure
        return {
            "sym": Job(f"{self.name}/symmetry", self.structure, self.structure.positions.copy(), keep_output=True),
            "off": Job(f"{self.name}/nosymmetry", reference, reference.positions.copy(), env=self.reference_env,
                       args=self.reference_args, keep_output=True),
        }

    def judge(self, results):
        sym, off = results["sym"], results["off"]
        if not (sym.ok and off.ok):
            return [("ERROR", f"symmetry {sym.why()} | nosymmetry {off.why()}")]
        de = abs(sym.free - off.free)
        text = f"E {sym.free:.10f} nosym {off.free:.10f} dE {de:.2e} it {sym.iterations}/{off.iterations}"
        df = None
        if sym.forces is not None and off.forces is not None:
            # the forces as reported (net force removed): a symmetrized route averages the net force of the grid away
            sym_f = sym.reported if sym.reported is not None else sym.forces
            off_f = off.reported if off.reported is not None else off.forces
            df = float(np.max(np.abs(sym_f - off_f)))
            text += (f" max|dF| {df:.2e} max|F| {float(np.max(np.abs(sym_f))):.2e}"
                     f" (before the net force was removed: {float(np.max(np.abs(sym.forces - off.forces))):.2e})")
        if sym.moment is not None or off.moment is not None:
            text += f" moment {_fmt(sym.moment, '.6f')}/{_fmt(off.moment, '.6f')}"
        text += f" tol {self.energy_tolerance:.0e}/{self.force_tolerance:.0e}"
        ok = _within(de, self.energy_tolerance) and (df is None or _within(df, self.force_tolerance))
        extra, extra_ok = compare_extras(sym, off)
        text += extra
        if extra_ok is False:
            ok = False
        return [("PASS" if ok else "FAIL", text)]


@dataclass
class SwitchCheck(Check):
    structure: Structure = None
    env: dict = field(default_factory=dict)
    pinning: bool = False  # only the run of the off values (recorded as a pin)
    # switch values that must not move the default run of this case: a third run, the defaults with these
    still: dict = field(default_factory=dict)

    def structures(self):
        return [self.structure]

    def jobs(self):
        env = dict(ALL_OFF)
        env.update(self.env)
        jobs = {"off": Job(f"{self.name}/all_off", self.structure, self.structure.positions.copy(), env=env,
                           keep_output=True)}
        if not self.pinning:
            # the default values beside: how far the switches move this case (0: it exercises none of them)
            jobs["default"] = Job(f"{self.name}/default", self.structure, self.structure.positions.copy(),
                                  env=dict(self.env), keep_output=True)
            if self.still:
                jobs["still"] = Job(f"{self.name}/still", self.structure, self.structure.positions.copy(),
                                    env=dict(self.env, **self.still), keep_output=True)
        return jobs

    def judge(self, results, pins=None):
        run = results["off"]
        pin = (pins or {}).get(self.name)
        if pin is None:
            return [("ERROR", f"no pinned base result | head {run.summary()}")]
        if not pin.get("ok"):
            same = not run.ok
            return [("PASS" if same else "FAIL", f"base failed ({pin.get('why')}) | head {run.summary()}")]
        if not run.ok:
            return [("ERROR", f"head {run.why()} | base E {pin['free']!r}")]
        de = abs(run.free - pin["free"])
        text = f"E {run.free:.12f} base {pin['free']:.12f} dE {de:.2e} it {run.iterations}/{pin.get('iterations')}"
        df = None
        if run.forces is not None and pin.get("forces") is not None:
            df = float(np.max(np.abs(run.forces - np.asarray(pin["forces"]))))
            text += f" max|dF| {df:.2e}"
        bits = de == 0.0 and (df is None or df == 0.0)
        ok = _within(de, SWITCH_ENERGY_TOLERANCE) and (df is None or _within(df, SWITCH_FORCE_TOLERANCE))
        default = results.get("default")
        if default is not None and default.ok:
            text += f" | default dE {abs(default.free - run.free):.2e}"
            if default.forces is not None and run.forces is not None:
                text += f" dF {float(np.max(np.abs(default.forces - run.forces))):.2e}"
            text += f" it {default.iterations}"
        elif default is not None:
            # the defaults must reach a state where the off values do
            text += f" | default {default.why()}"
            ok = False
        still = results.get("still")
        if still is not None:
            named = ",".join(f"{key}={value}" for key, value in sorted(self.still.items()))
            if still.ok and default is not None and default.ok:
                ds = abs(still.free - default.free)
                text += f" | {named} dE {ds:.2e} it {still.iterations}"
                ok = ok and _within(ds, SWITCH_ENERGY_TOLERANCE)
            else:
                text += f" | {named} {still.why()}"
                ok = False
        return [("PASS" if ok else "FAIL", ("bits " if bits else "") + text + f" base {pin.get('commit', '?')}")]


@dataclass
class RepeatCheck(Check):
    structure: Structure = None

    def structures(self):
        return [self.structure]

    def jobs(self):
        return {
            index: Job(f"{self.name}/run{index}", self.structure, self.structure.positions.copy(), keep_output=True)
            for index in (0, 1)
        }

    def judge(self, results):
        first, second = results[0], results[1]
        if not (first.ok and second.ok):
            return [("ERROR", f"run0 {first.why()} | run1 {second.why()}")]
        de = abs(first.free - second.free)
        text = f"E {first.free:.12f} {second.free:.12f} spread {de:.2e} it {first.iterations}/{second.iterations}"
        if first.forces is not None and second.forces is not None:
            text += f" max|dF| {float(np.max(np.abs(first.forces - second.forces))):.2e}"
        ok = _within(de, REPEAT_ENERGY_TOLERANCE) and first.iterations == second.iterations
        extra, extra_ok = compare_extras(first, second)
        text += extra
        if extra_ok is False:
            ok = False
        return [("PASS" if ok else "FAIL", text)]


@dataclass
class MpiCheck(Check):
    structure: Structure = None
    launcher: str = "runner"  # runner: benchmarks/mpi_full_scf.py; cli: the command line with --mpi


# ---------------------------------------------------------------------------------------------------------------
# Runs


class Result:
    def __init__(self, status=None, error=None):
        self.status = status
        self.error = error
        self.energy = None
        self.free = None
        self.entropy_term = 0.0
        self.levels_factor = None
        self.forces = None
        self.reported = None
        self.trajectory_energies = None
        self.trajectory_positions = None
        self.bands = None
        self.iterations = None
        self.converged = None
        self.moment = None
        self.grid = None
        self.atoms = None
        self.moved = None
        self.dgrids = None
        self.cell = None
        self.periodic = 0
        self.seconds = None
        self.tail = ""

    @property
    def ok(self):
        # 4: a relaxation that used up Movement_Num (its structures are the result)
        return self.status in (0, 4) and self.free is not None

    def why(self):
        if self.ok:
            return "ok"
        if self.error:
            return self.error
        return f"status {self.status} converged {self.converged} {self.tail[-240:]!r}"

    def summary(self):
        return f"E {self.free!r} it {self.iterations} status {self.status}" if self.ok else self.why()

    def distance(self, difference):
        """Lengths of difference vectors, modulo the lattice along the periodic directions."""

        difference = np.atleast_2d(np.asarray(difference, dtype=float))
        if self.cell is not None and self.periodic:
            fractions = difference @ np.linalg.inv(self.cell)
            fractions[:, : self.periodic] -= np.rint(fractions[:, : self.periodic])
            difference = fractions @ self.cell
        return np.linalg.norm(difference, axis=1)

    def grid_distance(self, atom):
        if self.dgrids is not None:
            return self.dgrids[atom]
        if self.grid is None or self.atoms is None:
            return None
        return float(np.min(self.distance(self.grid - self.atoms[atom])))

    def record(self):
        return {
            "status": self.status, "error": self.error, "energy": self.energy, "free": self.free,
            "entropy_term": self.entropy_term, "levels_factor": self.levels_factor,
            "forces": None if self.forces is None else self.forces.tolist(), "iterations": self.iterations,
            "reported": None if self.reported is None else self.reported.tolist(),
            "converged": self.converged, "moment": self.moment, "seconds": self.seconds, "ok": self.ok,
            "dgrids": None if self.dgrids is None else [float(d) for d in self.dgrids],
            "moved": None if self.moved is None else float(self.moved),
            "why": None if self.ok else self.why(),
            "trajectory_energies": None if self.trajectory_energies is None else self.trajectory_energies.tolist(),
            "trajectory_positions": None if self.trajectory_positions is None else self.trajectory_positions.tolist(),
            "bands": None if self.bands is None else self.bands.tolist(),
        }


def result_of_record(record) -> Result:
    """A :class:`Result` from :meth:`Result.record` (a pinned run)."""

    result = Result(record.get("status"), record.get("error"))
    result.energy, result.free = record.get("energy"), record.get("free")
    result.iterations, result.converged = record.get("iterations"), record.get("converged")
    result.forces = None if record.get("forces") is None else np.asarray(record["forces"], dtype=float)
    result.reported = None if record.get("reported") is None else np.asarray(record["reported"], dtype=float)
    result.moment, result.seconds = record.get("moment"), record.get("seconds")
    for key in ("trajectory_energies", "trajectory_positions", "bands"):
        if record.get(key) is not None:
            setattr(result, key, np.asarray(record[key], dtype=float))
    result.levels_factor, result.moved, result.dgrids = (
        record.get("levels_factor"), record.get("moved"), record.get("dgrids")
    )
    if not record.get("ok") and record.get("why"):
        result.error = result.error or record["why"]
    return result


def temperature_of(text):
    match = re.search(r"^Fermi_Temp:\s*([-+0-9.eE]+)", text, re.MULTILINE)
    return float(match.group(1)) if match else 80.0


def free_energy(data, temperature):
    """``E - TS`` of an archive, the functional whose derivative the forces are, and the entropy term and the
    electrons per listed level it used (from the electron count over the weighted occupations)."""

    energy = float(data["energy_total_ry"])
    if temperature <= 0.0:
        return energy, 0.0, None
    if "occupations_up" in data.files:
        channels = [np.asarray(data["occupations_up"], float), np.asarray(data["occupations_down"], float)]
    elif "spin_occupations" in data.files:
        channels = [np.asarray(row, float) for row in np.asarray(data["spin_occupations"], float)]
    else:
        channels = [np.asarray(data["occupations"], float)]
    weights = np.asarray(data["k_weights"], float) if "k_weights" in data.files else np.ones(1)
    filled = entropy = 0.0
    scale = 2.0 if max(float(np.nanmax(c)) if c.size else 0.0 for c in channels) > 1.0 + 1.0e-9 else 1.0
    for occupations in channels:
        f = occupations.ravel() / scale
        f = np.where(np.isfinite(f), f, 0.0)
        if f.size % weights.size:
            rows, w = f.reshape(1, -1), np.ones(1)
        else:
            rows, w = f.reshape(weights.size, -1), weights
        clipped = np.clip(rows, 1.0e-300, 1.0 - 1.0e-16)
        s = clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped)
        s = np.where((rows <= 0.0) | (rows >= 1.0), 0.0, s)
        filled += float(np.dot(w, rows.sum(axis=1)))
        entropy += float(np.dot(w, s.sum(axis=1)))
    electrons = float(data["electron_count"])
    factor = electrons / filled if filled > 0.0 else None
    term = (factor or 0.0) * KELVIN_RY * temperature * entropy
    return energy + term, term, factor


def read_archive(path, temperature, result):
    with np.load(path) as data:
        result.energy = float(data["energy_total_ry"])
        result.free, result.entropy_term, result.levels_factor = free_energy(data, temperature)
        result.iterations = int(data["iterations"]) if "iterations" in data.files else None
        result.converged = bool(data["converged"]) if "converged" in data.files else None
        if "forces_total" in data.files:
            total = np.asarray(data["forces_total"], float)
            result.forces = total + np.asarray(data["forces_net"], float) / total.shape[0]
            result.reported = total
        for key in ("net_magnetic_moment", "magnetic_moment"):
            if key in data.files and np.asarray(data[key]).size == 1:
                result.moment = float(data[key])
                break
        result.atoms = np.asarray(data["atom_coordinates_bohr"], float)
        result.grid = np.asarray(data["coordinates_bohr"], float) if "coordinates_bohr" in data.files else None
        for prefix in ("relaxation", "dynamics"):
            if f"{prefix}_energies" in data.files:
                result.trajectory_energies = np.asarray(data[f"{prefix}_energies"], float)
                result.trajectory_positions = np.asarray(data[f"{prefix}_positions"], float)
    bands = Path(path).with_name("parsec_python_bands.npz")
    if bands.exists():
        with np.load(bands) as data:
            result.bands = np.asarray(data["eigenvalues_ry"], float)


class Runner:
    """Runs jobs as fresh processes of the command line, each on its own GPU(s)."""

    def __init__(self, out: Path, gpus: list, timeout: float, threads: int, keep: bool, extra_args=()):
        self.out = out
        self.extra_args = tuple(extra_args)
        self.free_gpus = list(gpus)
        self.lock = threading.Condition()
        self.timeout = timeout
        self.threads = threads
        self.keep = keep
        self.records = {}

    def _take(self, count):
        with self.lock:
            while len(self.free_gpus) < count:
                self.lock.wait()
            taken, self.free_gpus = self.free_gpus[:count], self.free_gpus[count:]
            return taken

    def _give(self, gpus):
        with self.lock:
            self.free_gpus.extend(gpus)
            self.lock.notify_all()

    def write(self, job: Job) -> Path:
        folder = self.out / job.folder
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        (folder / "parsec.in").write_text(job.structure.text(job.positions))
        for target, source in job.structure.files().items():
            shutil.copyfile(source, folder / target)
        if job.structure.extra_files is not None:
            for target, text in job.structure.extra_files(job.positions).items():
                (folder / target).write_text(text)
        return folder

    def environment(self, gpus, extra):
        environment = dict(os.environ)
        for name in MPI_VARIABLES:
            environment.pop(name, None)
        source = str(ROOT / "src")
        environment["PYTHONPATH"] = source + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        environment["OMP_NUM_THREADS"] = str(self.threads * len(gpus))
        environment["OPENBLAS_NUM_THREADS"] = str(self.threads * len(gpus))
        environment.update(extra)
        return environment

    def run(self, job: Job) -> Result:
        folder = self.write(job)
        text = (folder / "parsec.in").read_text()
        gpus = self._take(job.structure.gpus)
        started = time.perf_counter()
        result = Result()
        try:
            env = dict(job.structure.env)
            env.update(job.env)
            args = tuple(job.structure.args) + tuple(job.args) + self.extra_args
            with open(folder / "stdout.txt", "w") as out, open(folder / "stderr.txt", "w") as err:
                try:
                    result.status = subprocess.call(
                        [sys.executable, "-c", CLI_CODE, "parsec.in", *args], cwd=folder,
                        env=self.environment(gpus, env), stdout=out, stderr=err, timeout=self.timeout,
                    )
                except subprocess.TimeoutExpired:
                    result.status, result.error = -9, f"timeout {self.timeout:.0f} s"
        finally:
            self._give(gpus)
        result.seconds = time.perf_counter() - started
        archive = folder / "parsec_python_results.npz"
        if archive.exists():
            try:
                read_archive(archive, temperature_of(text), result)
                result.cell, result.periodic = job.structure.lattice, job.structure.periodic
                result.moved = result.distance(result.atoms - job.positions).max()
                if result.grid is not None:
                    result.dgrids = [result.grid_distance(atom) for atom in range(len(result.atoms))]
            except Exception as error:  # noqa: BLE001 - reported as the run's error
                result.error = f"archive: {error}"
                result.free = None
        elif result.error is None:
            result.error = f"status {result.status}, no archive"
        if result.status not in (0, None):
            result.tail = (folder / "stderr.txt").read_text(errors="replace")[-400:]
        self.tidy(folder, keep_output=job.keep_output or not result.ok)
        self.records[job.folder] = result.record()
        return result

    def tidy(self, folder: Path, keep_output: bool):
        if self.keep:
            return
        for path in folder.iterdir():
            if path.name in ("parsec.in", "stderr.txt") or (keep_output and path.name in ("parsec.out", "stdout.txt")):
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()
        stderr = folder / "stderr.txt"
        if stderr.exists() and stderr.stat().st_size == 0:
            stderr.unlink()


def snap_structures(runner: Runner, structures: list) -> None:
    """Move the ``snap`` atom of each structure onto its nearest grid point (the grid of a one-iteration run)."""

    pending = [s for s in structures if s.snap is not None and not getattr(s, "_snapped", False)]
    if not pending:
        return

    def probe(structure):
        transform = lambda text: re.sub(r"^Max_Iter:.*$", "Max_Iter: 1", text, flags=re.MULTILINE).replace(
            "Calculate_Force: .true.\n", ""
        )
        probe_structure = structure.with_text(structure.name + "_probe", transform)
        probe_structure.snap = None
        job = Job(f"_snap/{structure.name}", probe_structure, structure.positions.copy())
        folder = runner.write(job)
        gpus = runner._take(1)
        try:
            subprocess.call(
                [sys.executable, "-c", CLI_CODE, "parsec.in", *runner.extra_args], cwd=folder,
                env=runner.environment(gpus, structure.env),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=runner.timeout,
            )
        finally:
            runner._give(gpus)
        archive = folder / "parsec_python_results.npz"
        if not archive.exists():
            print(f"NOTE snap of {structure.name}: no archive, the atom stays", flush=True)
            return
        with np.load(archive) as data:
            grid = np.asarray(data["coordinates_bohr"], float)
        atom = structure.snap
        difference = grid - structure.positions[atom]
        inverse = np.linalg.inv(structure.lattice)
        fractions = difference @ inverse
        fractions[:, : structure.periodic] -= np.rint(fractions[:, : structure.periodic])
        difference = fractions @ structure.lattice
        nearest = int(np.argmin(np.linalg.norm(difference, axis=1)))
        structure.positions[atom] = structure.positions[atom] + difference[nearest]
        structure._snapped = True
        print(f"NOTE snapped atom {atom} of {structure.name} by {np.linalg.norm(difference[nearest]):.6f} bohr to "
              f"{structure.positions[atom].tolist()}", flush=True)
        runner.tidy(folder, keep_output=False)

    with ThreadPoolExecutor(max_workers=max(1, len(runner.free_gpus))) as pool:
        list(pool.map(probe, pending))


# ---------------------------------------------------------------------------------------------------------------
# The matrix


def linear(structure):
    """``structure`` without its ``Cubic_Spline`` lines: the interpolation of ``PARSEC_CUBIC_SPLINE_DEFAULT`` (the
    cubic spline by default, the linear radial tables of PARSEC 1.5 under ``off``)."""

    def strip(text):
        return "".join(line for line in text.splitlines(keepends=True) if not line.startswith("Cubic_Spline"))

    return structure.with_text(structure.name, strip)


def force_checks():
    c8p = lambda n, f: diamond(n, "C_POTRE", A_C, "pbe", 20, fortran=f)
    c8f = lambda n, f: diamond(n, "C_FHI", A_C, "pbe", 20, fortran=f)
    ge8 = lambda n, f, **k: diamond(n, "Ge_POTRE", A_GE, "ca", 24, fortran=f, **k)
    si8 = lambda n, f: diamond(n, "Si_POTRE", A_SI, "ca", 24, fortran=f)
    on, near = None, (6, 5.0e-4)
    table = [
        # name, structure, targets, offset
        ("f_c8p_d_grid", c8p("c8p_d", False), ((6, 0), (0, 0)), on),
        ("f_c8p_f_grid", c8p("c8p_f", True), ((6, 0), (0, 0)), on),
        ("f_c8p_d_5e-4", c8p("c8p_d", False), ((6, 0), (6, 2)), near),
        ("f_c8p_f_5e-4", c8p("c8p_f", True), ((6, 0),), near),
        ("f_c8f_d_grid", c8f("c8f_d", False), ((6, 0), (0, 0)), on),
        ("f_c8f_f_grid", c8f("c8f_f", True), ((6, 0),), on),
        ("f_c8f_d_5e-4", c8f("c8f_d", False), ((6, 0),), near),
        ("f_c8f_f_5e-4", c8f("c8f_f", True), ((6, 0),), near),
        ("f_ge8_d_grid", ge8("ge8_d", False), ((6, 0), (0, 0)), on),
        ("f_ge8_f_5e-4", ge8("ge8_f", True), ((6, 0),), near),
        ("f_si8_d_grid", si8("si8_d", False), ((6, 0), (0, 0)), on),
        ("f_si8_f_5e-4", si8("si8_f", True), ((6, 0),), near),
        ("f_ge8k_d_grid", ge8("ge8k_d", False, mesh=(2, 2, 2)), ((6, 0), (0, 0)), on),
        ("f_ge8k_f_grid", ge8("ge8k_f", True, mesh=(2, 2, 2)), ((6, 0),), on),
        ("f_ge8s_d_grid", ge8("ge8s_d", False, spin=True), ((6, 0), (0, 0)), on),
        ("f_ge8o_d_grid", ge8("ge8o_d", False, soc=True), ((6, 0), (0, 0)), on),
        ("f_mgo8_d", mgo8("mgo8_d", fortran=False), ((0, 0), (4, 0)), on),
        ("f_mgo8_f", mgo8("mgo8_f", fortran=True), ((0, 0),), on),
        ("f_ag4_d_grid", ag4("ag4_d"), ((1, 0), (0, 0)), on),
        ("f_ag4u_d_grid", ag4("ag4u_d", u=True), ((1, 0), (0, 0)), on),
        ("f_ag4u_f_5e-4", ag4("ag4u_f", u=True, fortran=True), ((1, 0),), (1, 5.0e-4)),
        ("f_ch4_grid", ch4("ch4"), ((0, 0), (1, 0)), on),
        ("f_ch4_5e-4", ch4("ch4"), ((0, 0),), (0, 5.0e-4)),
        ("f_h2o_grid", h2o("h2o"), ((0, 1), (1, 0)), on),
        ("f_h2o_5e-4", h2o("h2o"), ((0, 1),), (0, 5.0e-4)),
        ("f_ag3_grid", ag3("ag3"), ((0, 0), (1, 0)), on),
        # LDA+U of a cluster in its sectors (C2v), whose forces the MPI runner sums over its ranks (added after
        # c721fcfc8, PARSEC_MPI_LDAU)
        ("f_ag3u_grid", ag3_c2v("ag3u"), ((0, 1), (1, 0)), on),
        ("f_o2s_grid", o2("o2s"), ((0, 2), (1, 0)), on),
        # the spin CA-LDA of a cluster on the device (PARSEC_DEVICE_SPIN_XC_CLUSTERS, added after e4ef47d5c)
        ("f_o2s_ca_grid", o2("o2s_ca", xc="ca"), ((0, 2), (1, 0)), on),
        ("f_nos_ca_grid", no_radical("nos_ca"), ((0, 2), (1, 0)), on),
        ("f_bnslab_f_grid", bn_slab("bnslab_f"), ((0, 0), (0, 2), (1, 0)), on),
        ("f_bnslab_d_grid", bn_slab("bnslab_d", fortran=False), ((0, 2), (1, 0)), on),
        ("f_cwire_grid", c_wire("cwire"), ((0, 0), (0, 2), (1, 0)), on),
        # a slab whose density reaches the edge of its domain, with the Poisson potential and with the derivative of
        # the Hartree energy (added after 30edaacf1; the derivative is the default of a slab since b72375f60)
        ("f_ge2slab", ge2_slab("ge2slab", env={"PARSEC_HARTREE_VARIATIONAL": "off"}), ((0, 2), (0, 0)), on),
        ("f_ge2slab_var", ge2_slab("ge2slab_var"), ((0, 2), (1, 2)), on),
        # oblique cells at the Gamma point (added after a6401263f): hcp Mg on Fortran's general grid, which the command
        # line ran on the reference solver before PARSEC_GENERAL_GRID_ACCELERATED, and diamond in its primitive fcc
        # cell on the default routines.  Moves along c only for Mg: a move in the plane gives the structure the near
        # fractional translations of its space group, from which adjust_step takes 15 instead of 14 points along a1
        # (the slope would compare two grids); atom 1 only for C: atom 0 at the corner of the cell leaves it at either
        # step, which takes the input to the Fortran-derived routines and their grid
        ("f_mg2g_f", hcp_mg2("mg2g_f", "", criterion=1.0e-10), ((0, 2), (1, 2)), on),
        ("f_c2g_d", primitive_c2("c2g_d", "", criterion=1.0e-10), ((1, 0), (1, 2)), on),
        # a hybrid and a meta-GGA of that cell in the sectors of the frame of its grid indices (added after e4ef47d5c:
        # PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS, PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS); the floors off, the hybrid's forces
        # in the sectors at any size (its displaced single points below the floor of the Gamma hybrids: the full grid)
        ("f_c2g_pbe0_sec", replace(primitive_c2("c2g_pbe0_sec", "", criterion=1.0e-10, xc="pbe0", extra=EXX_TIGHT),
                                   env=dict(OBLIQUE_HYBRID_SECTORS)), ((1, 0), (1, 2)), on),
        ("f_c2g_scan_sec", replace(primitive_c2("c2g_scan_sec", "", criterion=1.0e-10, xc="scan"),
                                   env=dict(OBLIQUE_META_GGA_SECTORS)), ((1, 0), (1, 2)), on),
        # primitive cubic supercells in the sectors of their full cubic group (PARSEC_OBLIQUE_FULL_GROUP=auto, added
        # after 308edad4e): the moved atom along z and an atom on its site
        ("f_si16_fcc_fg", primitive_cubic("si16_fcc_fg", "fcc", criterion=1.0e-10), ((1, 2), (2, 0)), on),
        ("f_na8_bcc_fg", primitive_cubic("na8_bcc_fg", "bcc", criterion=1.0e-10), ((1, 2), (2, 0)), on),
        # the same with PBE and the gradient averaged over the group of the lattice (PARSEC_SYMMETRIC_GRADIENT=on,
        # added after 233d98a0a), in the sectors of the full cubic group; hcp Mg on Fortran's general grid and diamond
        # in its primitive fcc cell with it
        ("f_si16_fcc_sg", primitive_cubic("si16_fcc_sg", "fcc", criterion=1.0e-10, xc="pbe", env=SYMMETRIC_GRADIENT),
         ((1, 2), (2, 0)), on),
        ("f_na8_bcc_sg", primitive_cubic("na8_bcc_sg", "bcc", criterion=1.0e-10, xc="pbe", env=SYMMETRIC_GRADIENT),
         ((1, 2), (2, 0)), on),
        ("f_mg2g_f_sg", replace(hcp_mg2("mg2g_f_sg", "", criterion=1.0e-10), env=dict(SYMMETRIC_GRADIENT)),
         ((0, 2), (1, 2)), on),
        ("f_c2_k222_sg", replace(primitive_c2("c2_k222_sg", (2, 2, 2), criterion=1.0e-10), env=dict(SYMMETRIC_GRADIENT)),
         ((1, 0), (1, 2)), on),
        # Au on a grid point with PBE (added after 308edad4e), at the steps of FINE_STEPS: the energy varies on a scale
        # of 1e-3 bohr there (au2_gga), so that the slopes over 1e-3 and 2e-3 bohr miss the force (cell 1.1e-4 and
        # 2.5e-5, cluster 1.7e-4 and 3.2e-4 Ry/bohr) while those over 2e-5 and 4e-5 bohr approach it as the square of
        # the step (cell 4.9e-7 and 1.3e-6, cluster 8.1e-8 and 4.4e-7 Ry/bohr on A100); after c721fcfc8 under
        # PARSEC_GGA_HOLE_WEIGHT=off, whose default weights that point out (f_*_hole below)
        ("f_au2_pbe_fine", hole_off(au2_gga("au2_pbe_fine")), ((0, 0),), on),
        ("f_au2c_pbe_fine", hole_off(au2_gga("au2c_pbe_fine", cluster=True)), ((0, 0),), on),
        # the same under PARSEC_GGA_NUCLEAR_GRADIENT=on (added after 7e1b4e080): the energy is smooth at the grid point,
        # so the slopes over 1e-3 and 2e-3 bohr follow the force as those over 2e-5 and 4e-5 do; with the other
        # gradient routes (a cell with k-points, spin, a hybrid, a meta-GGA in the weighted sectors of a cell)
        ("f_au2_nuc", nuclear(au2_gga("au2_nuc")), ((0, 0), (1, 0)), on),
        ("f_au2_nuc_fine", nuclear(au2_gga("au2_nuc_fine")), ((0, 0),), on),
        ("f_au2c_nuc", nuclear(au2_gga("au2c_nuc", cluster=True)), ((0, 0), (1, 0)), on),
        ("f_au2c_nuc_fine", nuclear(au2_gga("au2c_nuc_fine", cluster=True)), ((0, 0),), on),
        ("f_c8p_d_nuc", nuclear(c8p("c8p_d_nuc", False)), ((6, 0), (0, 0)), on),
        ("f_c8p_f_nuc", nuclear(c8p("c8p_f_nuc", True)), ((6, 0), (0, 0)), on),
        ("f_ch4_nuc", nuclear(ch4("ch4_nuc")), ((0, 0), (1, 0)), on),
        ("f_o2s_nuc", nuclear(o2("o2s_nuc")), ((0, 2), (1, 0)), on),
        ("f_ch4_pbe0_nuc", nuclear(ch4("ch4_pbe0_nuc", xc="pbe0")), ((0, 0), (1, 0)), on),
        # a spin cell with k-points (its result holds density_up and density_down)
        ("f_o2k_nuc", nuclear(o2_cell("o2k_nuc")), ((0, 2), (1, 0)), on),
        # (the density form of the meta-GGA's gradient: the orbital form, the default of SCAN, takes no correction)
        ("f_si8td_scan_nuc", nuclear(si8_td_meta("si8td_scan_nuc"), PARSEC_META_GGA_GRADIENT="density"),
         ((4, 0), (5, 1)), on),
        # a spin-polarized d-shell atom 5e-4 bohr from a grid point (the minority density ~1e-12 at the grid point
        # beside the nucleus): under on the channels take the share n_s / n of the correction
        # (V_xc.nuclear_gradient.spin_shares; with half of it in each channel the SCF loops of these structures
        # stalled), the energy keeps its feature on the scale of 1e-3 bohr and the force is its derivative at the fine
        # steps; auto leaves spin runs to the finite-difference gradient (skips_run)
        ("f_ag1s_nuc_fine", nuclear(ag1_spin("ag1s_nuc_fine")), ((0, 0), (0, 2)), (0, 5.0e-4)),
        ("f_ag1s_auto_fine", nuclear(ag1_spin("ag1s_auto_fine"), PARSEC_GGA_NUCLEAR_GRADIENT="auto"), ((0, 0),),
         (0, 5.0e-4)),
        # Au and Ag on a grid point with PBE under PARSEC_GGA_HOLE_WEIGHT=on (the default, added after c721fcfc8) at the
        # steps of FINE_STEPS: the weight removes the gradient term of the point at the bottom of the hole of the 5d
        # (4d) shell while its site is nearly symmetric (s below 1.5: within about 2e-3 bohr of the grid point for this
        # Au) and turns off by s = 6 (5e-3 bohr), so that the energy keeps a feature on the scale of 1e-3 bohr there as
        # under off (the slopes over 1e-3 and 2e-3 bohr missed the force at the grid point by up to 2.3e-4 Ry/bohr on
        # A100, those of the spin Ag atom by 7.5e-4) and the force is its derivative: the cell, the cluster, the spin
        # atom 5e-4 bohr from a grid point, and the atom in the transition of the factor of s (3e-3 and 4e-3 bohr from
        # its grid point along OFFSET_DIRECTION; negative offsets, which the box of the cluster does not re-centre);
        # from 6e-3 bohr on the energy and forces are those of off.  A PBE Ag4 cell with its atoms on grid points at the
        # default steps.
        ("f_au2_hole", hole(au2_gga("au2_hole")), ((0, 0),), on),
        ("f_au2c_hole", hole(au2_gga("au2c_hole", cluster=True)), ((0, 0),), on),
        ("f_au2c_hole_003", hole(au2_gga("au2c_hole_003", cluster=True)), ((0, 0), (0, 2)), (0, -0.003)),
        ("f_au2c_hole_004", hole(au2_gga("au2c_hole_004", cluster=True)), ((0, 0), (0, 2)), (0, -0.004)),
        ("f_ag1s_hole", hole(ag1_spin("ag1s_hole")), ((0, 0), (0, 2)), (0, 5.0e-4)),
        ("f_ag4_pbe_hole", hole(ag4("ag4_pbe_hole", xc="pbe")), ((1, 0), (0, 0)), on),
        # the same under PARSEC_GGA_HOLE_WEIGHT=full (opt-in) at the default steps: the weight of q alone removes the
        # gradient term of every point of the hole (q below 0.1: to about 0.15 bohr from the nucleus of this Au), so
        # that the energy has no feature on the scale of 1e-3 bohr at the grid point and the slopes over 1e-3 and 2e-3
        # bohr follow the force (the cell, the cluster, a hybrid, the spin atom), also with the atom in the transition
        # of W (0.13 and 0.15 bohr from its grid point along OFFSET_DIRECTION)
        ("f_au2_hole_full", hole_full(au2_gga("au2_hole_full")), ((0, 0), (1, 0)), on),
        ("f_au2c_hole_full", hole_full(au2_gga("au2c_hole_full", cluster=True)), ((0, 0), (1, 0)), on),
        ("f_au2c_hole_full_13", hole_full(au2_gga("au2c_hole_full_13", cluster=True)), ((0, 0), (0, 2)), (0, -0.13)),
        ("f_au2c_hole_full_15", hole_full(au2_gga("au2c_hole_full_15", cluster=True)), ((0, 0), (0, 2)), (0, -0.15)),
        ("f_ag1s_hole_full", hole_full(ag1_spin("ag1s_hole_full")), ((0, 0), (0, 2)), (0, 5.0e-4)),
        ("f_au2_pbe0_hole_full", hole_full(au2_pbe0("au2_pbe0_hole_full")), ((1, 0), (0, 0)), on),
        # no Cubic_Spline in the input (added after the first run, when such an input took PARSEC 1.5's linear tables
        # and these cases were exempt; after 30edaacf1 the default of PARSEC_CUBIC_SPLINE_DEFAULT is the cubic spline)
        ("f_si8k_lin_d", linear(diamond("si8k_lin_d", "Si_POTRE", A_SI, "ca", 24, mesh=(2, 2, 2))),
         ((6, 0), (0, 0)), on),
        ("f_ch4_lin", linear(ch4("ch4_lin")), ((0, 0), (1, 0)), on),
        ("f_h2o_lin", linear(h2o("h2o_lin")), ((0, 1), (1, 0)), on),
        # a meta-GGA of a Gamma-point cell in the weighted sectors of Td (added after 308edad4e): SCAN with atoms
        # 4-7 on grid points (default routines) and off them (Fortran-derived routines)
        ("f_si8td_scan_d_grid", si8_td_meta("si8td_scan_d"), ((4, 0), (5, 1)), on),
        ("f_si8td_scan_f_off", si8_td_meta("si8td_scan_f", fortran=True, steps=0.37), ((4, 0), (5, 1)), on),
        # self-consistent spin-orbit clusters on the device (added after 308edad4e, PARSEC_SOC_DEVICE_FORCES=auto;
        # the reference solver took them before): AuH with Au on a grid point on the whole grid (below the floor of
        # the sectors), AuH with Au 5e-4 bohr from one in the Kramers sector, Au2 off the grid in its parity sectors
        ("f_auh_soc_grid", au2_soc("auh_soc_grid", hydride=True, criterion=1.0e-10, forces=True,
                                   positions=[[0.0, 0.0, -1.4], [0.0, 0.0, 1.3]]), ((0, 2), (1, 2)), on),
        ("f_auh_soc_kramers", au2_soc("auh_soc_kramers", hydride=True, criterion=1.0e-10, forces=True,
                                      positions=[[0.0, 0.0, -1.3995], [0.0, 0.0, 1.35]],
                                      env={"PARSEC_SOC_SECTORS": "kramers"}), ((0, 2), (1, 2)), on),
        ("f_au2_soc_on", au2_soc("au2_soc_on", criterion=1.0e-10, forces=True,
                                 positions=[[0.0, 0.0, -2.31], [0.0, 0.0, 2.31]],
                                 env={"PARSEC_SOC_SECTORS": "on"}), ((0, 2),), on),
        # the same AuH on the Fortran-derived routines (their spin-orbit gradients), in the Kramers sector
        ("f_auh_soc_f", au2_soc("auh_soc_f", hydride=True, criterion=1.0e-10, forces=True, fortran=True,
                                positions=[[0.0, 0.0, -1.3995], [0.0, 0.0, 1.35]],
                                env={"PARSEC_SOC_SECTORS": "kramers"}), ((0, 2), (1, 2)), on),
        # germanium (its spin-orbit channels and core correction): the apex of a Ge5 pyramid on a grid point, a base
        # atom off the grid, in the Kramers sector; and the Au20 tetrahedron (its sector, the moved atom on the grid)
        ("f_ge5_soc_kramers", ge5_soc("ge5_soc_kramers", env={"PARSEC_SOC_SECTORS": "kramers"}), ((0, 2), (1, 0)),
         on),
        ("f_au20_soc", au20_soc("au20_soc"), ((0, 0),), on),
        # metals with a hybrid on the wedge of their mesh (added after 308edad4e, PARSEC_HYBRID_KPOINT_WEDGE=on by
        # default): bcc Au2 and AuAg on the default routines, AuAg on the Fortran-derived ones (Au2's group keeps no
        # grid of theirs), hcp Na2 on the oblique grid of the default routines
        ("f_au2_pbe0_d", au2_pbe0("au2_pbe0_d"), ((1, 0), (1, 2), (0, 0)), on),
        ("f_auag_pbe0_f", au2_pbe0("auag_pbe0_f", fortran=True, second="Agn_POTRE"), ((1, 0), (0, 0)), on),
        ("f_auag_pbe0_d", au2_pbe0("auag_pbe0_d", second="Agn_POTRE"), ((1, 0), (0, 0)), on),
        ("f_na2_pbe0_k333", hcp_na2("na2_pbe0", (3, 3, 3), criterion=1.0e-10, xc="pbe0", extra=METAL_HYBRID_EXX),
         ((0, 2), (1, 2)), on),
        # bcc Au2 of the group {E, x <-> y}: atom 1 along z keeps it (the wedge at every step), atom 1 along y and atom 0
        # along x remove it (the displaced structures on the time-reversal pairs)
        ("f_au2b_pbe0_d", au2b_pbe0("au2b_pbe0_d"), ((1, 2), (1, 1), (0, 0)), on),
        # non-collinear PBE in its frames (added after 2bd841307, PARSEC_NONCOLLINEAR_GGA_FRAME=auto): O2 at Gamma
        # with atom 0 off the grid and on a grid point; the Au pair with spin-orbit coupling and its 2 x 2 x 2 mesh,
        # on the whole grid, and in the sectors of its moments with the correction of the density gradient beside the
        # nuclei (PARSEC_GGA_NUCLEAR_GRADIENT=on: its term of the non-collinear route); the Au pair in the axis frame
        # (after 233d98a0a the default takes the multicollinear frame there: f_au2k_nc_pbe_mc)
        ("f_o2_nc_pbe", o2_nc_pbe("o2_nc_pbe"), ((0, 2), (1, 0)), on),
        ("f_o2_nc_pbe_grid", o2_nc_pbe("o2_nc_pbe_grid", grid=True), ((0, 2), (0, 0)), on),
        ("f_au2k_nc_pbe", axis_frame(au2_nc_pbe("au2k_nc_pbe")), ((0, 2), (1, 2)), on),
        ("f_b2_nc_pbe", b2_nc_pbe("b2_nc_pbe"), ((1, 2), (0, 0)), on),
        ("f_au2k_nc_pbe_nuc", nuclear(axis_frame(au2_nc_pbe("au2k_nc_pbe_nuc", env={
            "PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on", "PARSEC_KPOINT_SECTOR_GUARD": "off"}))), ((0, 2), (1, 2)), on),
        # the multicollinear frame (PARSEC_NONCOLLINEAR_GGA_FRAME=multicollinear, added after 46012d489): O2 from
        # canted moments (it ends in the triplet) off and on grid points, B2 with the core correction, the H3 triangle
        # in its 120-degree state (a cluster), the Au pair with spin-orbit coupling and its mesh, and under
        # PARSEC_GGA_NUCLEAR_GRADIENT=on (its term on the host route of the frame)
        ("f_o2_nc_pbe_mc", multicollinear(o2_nc_pbe("o2_nc_pbe_mc", moments=CANTED_45)), ((0, 2), (1, 0)), on),
        ("f_o2_nc_pbe_grid_mc", multicollinear(o2_nc_pbe("o2_nc_pbe_grid_mc", grid=True, moments=CANTED_45)),
         ((0, 2), (0, 0)), on),
        # B2 from 45 degrees at Initial_Spin_Polarization 0.3 reaches a collinear state of total moment 2 with unequal
        # atoms (a stationary state of the collinear functional too); atom 1 there, and atom 0 from the seed of the
        # quintet (0.67), since moving atom 0 by -2e-3 bohr along x leaves that start stalled at a weighted residual of
        # 1.6e-4 in the multicollinear frame (the local frame reaches the quintet from it: an SCF basin)
        ("f_b2_nc_pbe_mc", multicollinear(b2_nc_pbe("b2_nc_pbe_mc", moments=CANTED_45)), ((1, 2),), on),
        ("f_b2q_nc_pbe_mc", multicollinear(b2_nc_pbe("b2q_nc_pbe_mc", moments=CANTED_45).with_text(
            "b2q_nc_pbe_mc", lambda text: text.replace("Initial_Spin_Polarization: 0.3\n",
                                                       "Initial_Spin_Polarization: 0.67\n"))), ((0, 0), (0, 2)), on),
        ("f_h3_nc_pbe_mc", multicollinear(h3_nc_pbe("h3_nc_pbe_mc")), ((1, 1), (0, 0)), on),
        ("f_au2k_nc_pbe_mc", multicollinear(au2_nc_pbe("au2k_nc_pbe_mc")), ((0, 2), (1, 2)), on),
        # the default of the Au pair after 233d98a0a (no switch set): auto takes the multicollinear frame for collinear
        # initial moments with spin-orbit coupling where a device sums it (PARSEC_NONCOLLINEAR_MC_SPIN_ORBIT)
        ("f_au2k_nc_pbe_auto", au2_nc_pbe("au2k_nc_pbe_auto"), ((0, 2), (1, 2)), on),
        ("f_o2_nc_pbe_mc_nuc", nuclear(multicollinear(o2_nc_pbe("o2_nc_pbe_mc_nuc", moments=CANTED_45))),
         ((0, 2), (1, 0)), on),
        # the default frame of canted moments on an oblique grid, both routine sets (the host stencils around the
        # device's pointwise sum)
        ("f_o2hex_nc_pbe_mc", o2_hex_nc_pbe("o2hex_nc_pbe_mc", fortran=True), ((0, 2), (1, 0)), on),
        ("f_o2hex_nc_pbe_mc_d", o2_hex_nc_pbe("o2hex_nc_pbe_mc_d", fortran=False), ((0, 2), (1, 1)), on),
    ]
    notes = {
        "f_ag4u_d_grid": "atom 0: LDA+U energy kink reported before",
    }
    # Documented exceptions.  (Up to b72375f60 the FHI cases of an atom on a grid point were exempt at 1e-3 bohr: an FHI
    # table starts at 0.00625/Z bohr, and the padded spline below its first sample and the projector values of its
    # first eight samples gave the energy features within about 1.5e-3 bohr of the atom.  Under PARSEC_FHI_ORIGIN=auto
    # the reader continues the table to 1e-5 bohr, replaces its first samples (FHI98PP's start) by their even fit and
    # the projector gradients are exact from 2 r(17) on: these cases, and those 5e-4 bohr from a grid point, are
    # ordinary checks (at converged steps of 2e-5 / 5e-5 bohr within 1.4e-8 Ry/bohr); under off they fail at 1e-3.)
    exempt = {
        # the Hartree operator of the slab is not symmetric where the density reaches the edge of its domain: the
        # potential of the Poisson solve is not the derivative of the Hartree energy, the SCF does not make the energy
        # stationary, and the force misses the term of the density response at every step (1.05e-5 Ry/bohr on
        # 30edaacf1); f_ge2slab_var takes the derivative (the default PARSEC_HARTREE_VARIATIONAL=slab)
        "f_ge2slab": {0: (FORCE_STEPS, "slab Hartree operator not symmetric where the density reaches the edge of the "
                          "slab under PARSEC_HARTREE_VARIATIONAL=off (the default slab: f_ge2slab_var)")},
        # an Au atom on a grid point with a GGA: the finite-difference gradient of the density at a grid point on a
        # nucleus of low pseudo-valence density (the 5d shell) makes the GGA energy vary on a scale of 1e-3 bohr there,
        # so the slopes over steps of 1e-3 and 2e-3 bohr miss the force by 1.1e-4 (PBE) to 2.2e-4 Ry/bohr (PBE0), on
        # the time-reversal pairs of PBE0 as on its wedge, while the force is the derivative of that energy (steps of
        # 2e-5 and 4e-5 bohr; the CA functional agrees within 2e-8 at the default steps).  Under the default
        # PARSEC_GGA_HOLE_WEIGHT=on (after c721fcfc8) the feature lies 2e-3 to 5e-3 bohr from the grid point: the steps
        # of 1e-3 bohr follow the force (2.4e-6 and 1.8e-7 Ry/bohr on A100), those of 2e-3 miss it by 4.9e-5 and
        # 5.7e-5; under full they follow it at both steps (f_au2_pbe0_hole_full).  Bounded at 5e-4 Ry/bohr.
        "f_au2_pbe0_d": {0: (FORCE_STEPS, _GGA_ON_GRID, 5.0e-4)},
        "f_auag_pbe0_d": {0: (FORCE_STEPS, _GGA_ON_GRID, 5.0e-4)},
        "f_auag_pbe0_f": {0: (FORCE_STEPS, _GGA_ON_GRID, 5.0e-4)},
        # a displacement that removes the group of a metal hybrid: the displaced structures run on the time-reversal
        # pairs (no wedge group left), whose Fock loop may break into a lower state (bcc Au2 at 1000 K: 1.3e-5 Ry below
        # the wedge state of the base), so their slope misses the force of the wedge by about 1e-5 Ry/bohr; a
        # displacement that keeps a subgroup of the wedge passes (atom 1 along z).  Bounded at 5e-5 Ry/bohr.
        "f_au2b_pbe0_d": {0: (FORCE_STEPS, _METAL_PAIRS, 5.0e-5), 1: (FORCE_STEPS, _METAL_PAIRS, 5.0e-5)},
    }
    # The linear radial tables of PARSEC 1.5 (PARSEC_CUBIC_SPLINE_DEFAULT=off for an input without Cubic_Spline) have
    # a kink at every radial sample a grid point crosses, so the slope of the energy over a step is not the force at
    # the point; with the default cubic spline the three cases above are ordinary checks.
    # Cases whose energy varies on a scale below the steps of FORCE_STEPS: steps that resolve it
    fine = {"f_au2_pbe_fine": FINE_STEPS, "f_au2c_pbe_fine": FINE_STEPS, "f_au2_nuc_fine": FINE_STEPS,
            "f_au2c_nuc_fine": FINE_STEPS, "f_ag1s_nuc_fine": FINE_STEPS,
            "f_ag1s_auto_fine": FINE_STEPS, "f_au2_hole": FINE_STEPS, "f_au2c_hole": FINE_STEPS,
            "f_au2c_hole_003": FINE_STEPS, "f_au2c_hole_004": FINE_STEPS, "f_ag1s_hole": FINE_STEPS}
    return [ForceCheck("force", name, notes.get(name, ""), structure, targets, offset, exempt=exempt.get(name, {}),
                       steps=fine.get(name, FORCE_STEPS))
            for name, structure, targets, offset in table]


def symmetry_checks():
    si8 = lambda name, mesh: diamond(name, "Si_POTRE", A_SI, "ca", 24, mesh=mesh, criterion=1.0e-9)
    half = 0.5 * A_C
    c2_lattice = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    a, c = 3.209 * BOHR_PER_ANGSTROM, 5.211 * BOHR_PER_ANGSTROM
    mg_lattice = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    bn_lattice = np.array([[4.73, 0.0, 0.0], [-2.365, 4.0963001599, 0.0], [0.0, 0.0, 1.0]])
    na_lattice = hcp_na2("lattice", (1, 1, 1)).lattice
    k_off = {"PARSEC_KPOINT_SECTORS": "off", "PARSEC_PERIODIC_SYMMETRY": "off"}
    checks = [
        ("s_c8p_c3v_gamma", diamond("c8p_c3v", "C_POTRE", A_C, "pbe", 20, criterion=1.0e-9), None),
        ("s_c8p_cs_gamma", diamond("c8p_cs", "C_POTRE", A_C, "pbe", 20, move=(0.04, 0.04, 0.0), criterion=1.0e-9),
         None),
        # the atomic start in the sectors and on the full grid (ANY_SIZE_START)
        ("s_c8p_c3v_start", with_start(diamond("c8p_c3v_start", "C_POTRE", A_C, "pbe", 20, criterion=1.0e-9)), None),
        ("s_c8p_td_f_gamma", diamond("c8p_td_f", "C_POTRE", A_C, "pbe", 20, fortran=True, move=(0.0, 0.0, 0.0),
                                     criterion=1.0e-9), None),
        ("s_ag4_oh_gamma", ag4("ag4_oh", move=(0.0, 0.0, 0.0), criterion=1.0e-9), None),
        # PBE with every Ag on a grid point under PARSEC_GGA_HOLE_WEIGHT=on and full (added after c721fcfc8): the
        # weight in the sectors of C3v against no symmetry
        ("s_ag4_c3v_pbe_hole", hole(ag4("ag4_c3v_pbe_hole", xc="pbe", criterion=1.0e-9)), None),
        ("s_ag4_c3v_pbe_hole_full", hole_full(ag4("ag4_c3v_pbe_hole_full", xc="pbe", criterion=1.0e-9)), None),
        ("s_ag4u_c3v_gamma", ag4("ag4u_c3v", u=True, criterion=1.0e-9), None),
        ("s_si8_c3v_k333_list", si8("si8_k333", (3, 3, 3)), si8("si8_k333_list", full_mesh_list(np.diag([A_SI] * 3), (3, 3, 3)))),
        ("s_si8_c3v_k333_sectors", si8("si8_k333", (3, 3, 3)), "sectors"),
        ("s_c2_fcc_k333_list", primitive_c2("c2_k333", (3, 3, 3)), primitive_c2("c2_k333_list", full_mesh_list(c2_lattice, (3, 3, 3)))),
        # default routines (POTRE, no core correction): the whole mesh written with equal weights, one image a
        # point (a list of unequal weights would take the Fortran-derived routines); the default routines run each
        # point of the zone boundary at all its shortest images (PARSEC_KPOINT_LIST_FOLD), as the mesh does
        ("s_na2_hcp_k333_list", hcp_na2("na2_k333", (3, 3, 3)),
         hcp_na2("na2_k333_list", full_mesh_list(na_lattice, (3, 3, 3), images="centred"))),
        # Fortran-derived routines (core correction, routines the input did not request): the whole mesh at the
        # images the mesh computes, since 897077b81 (PARSEC_FORTRAN_MESH_WEDGE=auto) every shortest image of a point
        # with an equal share, as the default routines; under off PARSEC 1.5's wedge, one image a point in (-1/2, 1/2]
        ("s_mg2_hcp_k333_f_list", hcp_mg2("mg2_k333_f", (3, 3, 3)),
         hcp_mg2("mg2_k333_f_list", full_mesh_list(mg_lattice, (3, 3, 3)))),
        ("s_mg2_hcp_k333_f_list_p15",
         replace(hcp_mg2("mg2_k333_f_p15", (3, 3, 3)), env={"PARSEC_FORTRAN_MESH_WEDGE": "off"}),
         hcp_mg2("mg2_k333_f_list_p15", full_mesh_list(mg_lattice, (3, 3, 3), images="centred"))),
        # oblique cells at the Gamma point in the sectors of the frame of their grid indices (PARSEC_OBLIQUE_SECTORS,
        # the default after a6401263f; these cells are below the floor of the sectors, which is off here); hcp Mg on
        # Fortran's general grid
        ("s_mg2_hcp_gamma_f", replace(hcp_mg2("mg2g_sym_f", "", criterion=1.0e-9),
                                      env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"}), None),
        ("s_c2_fcc_gamma", replace(primitive_c2("c2g_sym", "", criterion=1.0e-9),
                                   env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"}), None),
        # collinear spin in the sectors of the frame (added after e4ef47d5c): an O2 crystal of a hexagonal cell, its
        # forces on the default routines, the single point of a 2 x 2 cell on Fortran's general grid (whose spin forces,
        # whose run with --symmetry off and whose cells below 2^21 grid points x states keep the reference solver)
        ("s_o2_hex_spin_gamma", replace(o2_hexagonal("o2hex_sym"), env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"}), None),
        ("s_o2_hex_spin_gamma_f",
         replace(o2_hexagonal("o2hex_sym_f", fortran=True, forces=False, repeat=2, spacing=0.25),
                 env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"}), None),
        # primitive cubic supercells in the sectors of their full cubic group (PARSEC_OBLIQUE_FULL_GROUP=auto, added
        # after 308edad4e), both routine sets for Si
        ("s_si16_fcc_fg", primitive_cubic("si16_fcc_fg_sym", "fcc"), None),
        ("s_si16_fcc_fg_f", primitive_cubic("si16_fcc_fg_sym_f", "fcc", fortran=True), None),
        ("s_si16_fcc_fg_perfect", primitive_cubic("si16_fcc_fg_perfect", "fcc", move=0.0, forces=False), None),
        ("s_na8_bcc_fg", primitive_cubic("na8_bcc_fg_sym", "bcc"), None),
        # PBE in the full groups with the symmetric gradient (PARSEC_SYMMETRIC_GRADIENT=on, added after 233d98a0a):
        # the cubic supercells, hcp Mg and diamond at the Gamma point (floor off), the k-point wedges of diamond on the
        # default routines and of hcp Mg on the Fortran-derived ones against their whole meshes
        ("s_si16_fcc_sg", primitive_cubic("si16_fcc_sg_sym", "fcc", xc="pbe", env=SYMMETRIC_GRADIENT), None),
        ("s_si16_fcc_sg_f", primitive_cubic("si16_fcc_sg_sym_f", "fcc", fortran=True, xc="pbe", env=SYMMETRIC_GRADIENT),
         None),
        ("s_na8_bcc_sg", primitive_cubic("na8_bcc_sg_sym", "bcc", xc="pbe", env=SYMMETRIC_GRADIENT), None),
        ("s_mg2_hcp_gamma_f_sg", replace(hcp_mg2("mg2g_sym_f_sg", "", criterion=1.0e-9),
                                         env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off", **SYMMETRIC_GRADIENT}), None),
        ("s_c2_fcc_gamma_sg", replace(primitive_c2("c2g_sym_sg", "", criterion=1.0e-9),
                                      env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off", **SYMMETRIC_GRADIENT}), None),
        ("s_c2_fcc_k333_list_sg", replace(primitive_c2("c2_k333_sg", (3, 3, 3)), env=dict(SYMMETRIC_GRADIENT)),
         replace(primitive_c2("c2_k333_list_sg", full_mesh_list(c2_lattice, (3, 3, 3))), env=dict(SYMMETRIC_GRADIENT))),
        ("s_mg2_hcp_k333_f_list_sg", replace(hcp_mg2("mg2_k333_f_sg", (3, 3, 3)), env=dict(SYMMETRIC_GRADIENT)),
         replace(hcp_mg2("mg2_k333_f_list_sg", full_mesh_list(mg_lattice, (3, 3, 3), images="centred")),
                 env=dict(SYMMETRIC_GRADIENT))),
        ("s_h2o_c2v", h2o("h2o_c2v", criterion=1.0e-9), None),
        ("s_ch4_td", ch4("ch4_td", perturb=False, criterion=1.0e-9), None),
        ("s_o2_spin", o2("o2_sym", symmetric=True, criterion=1.0e-9), None),
        # hybrids of clusters (added after 308edad4e): the weighted sectors of Td and D4h (PARSEC_ORBITAL_GROUP_HYBRID)
        # against the full grid, unpolarized and spin
        ("s_ch4_td_pbe0", ch4("ch4_td_pbe0", perturb=False, criterion=1.0e-9, xc="pbe0"), None),
        ("s_o2_spin_pbe0", o2("o2_sym_pbe0", symmetric=True, criterion=1.0e-9, xc="pbe0"), None),
        # the hybrid of a Gamma-point cell in the weighted sectors of the group of the cell with its translations
        # (PARSEC_ORBITAL_GROUP_HYBRID_CELL, added after e4ef47d5c) against the full grid
        ("s_si64_pbe0_gamma", si64_pbe0("si64_pbe0_sym"), None),
        ("s_c7n_spin_gamma", c7n("c7n", criterion=1.0e-9), None),
        ("s_c7n_spin_k333_list", c7n("c7n_k333", mesh=(3, 3, 3), criterion=1.0e-9),
         c7n("c7n_k333_list", mesh=full_mesh_list(np.diag([A_C] * 3), (3, 3, 3)), criterion=1.0e-9)),
        # the default routines of a slab (POTRE; no forces, which take a slab to the Fortran-derived routines)
        ("s_bnslab_k331_list", bn_slab("bn_k331", fortran=False, mesh=(3, 3, 1), snap=False, criterion=1.0e-9,
                                       potre=True, forces=False),
         bn_slab("bn_k331_list", fortran=False, mesh=full_mesh_list(bn_lattice, (3, 3, 1), periodic=2,
                                                                    images="centred"),
                 snap=False, criterion=1.0e-9, potre=True, forces=False)),
        # (after c721fcfc8 the mesh of the Fortran-derived slab runs at its shortest images with shared ties,
        # PARSEC_FORTRAN_SLAB_WEDGE=auto: the list of the same images; centred images under =off)
        ("s_bnslab_k331_f_list", bn_slab("bn_k331_f", mesh=(3, 3, 1), snap=False, criterion=1.0e-9),
         bn_slab("bn_k331_f_list", mesh=full_mesh_list(bn_lattice, (3, 3, 1), periodic=2, images="shortest"),
                 snap=False, criterion=1.0e-9)),
        # Gamma-point sectors of a slab and a wire (PARSEC_SLAB_WIRE_SECTORS, added after a6401263f; the floor off)
        # against the full grid
        ("s_bnslab_rect_gamma", bn_rect_slab("bn_rect"), None),
        ("s_ribbon_wire_gamma", ribbon_wire("ribbon"), None),
        # hybrids and meta-GGAs of oblique cells, slabs and wires in the sectors (added after e4ef47d5c:
        # PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS, PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS; the floors off) against the full
        # grid: diamond in its primitive cell with PBE0 (its forces in the sectors at any size) and SCAN, the h-BN slab
        # (2.4e7 grid points x states, above the floor of the Gamma hybrids) with HSE06 and SCAN, the ribbon with SCAN
        ("s_c2_fcc_gamma_pbe0", replace(primitive_c2("c2g_sym_pbe0", "", criterion=1.0e-9, xc="pbe0", extra=EXX_TIGHT),
                                        env=dict(OBLIQUE_HYBRID_SECTORS)), None),
        ("s_c2_fcc_gamma_scan", replace(primitive_c2("c2g_sym_scan", "", criterion=1.0e-9, xc="scan"),
                                        env=dict(OBLIQUE_META_GGA_SECTORS)), None),
        ("s_bnslab_rect_gamma_hse", bn_rect_slab("bn_rect_hse", xc="hse06", extra=EXX_TIGHT), None),
        ("s_bnslab_rect_gamma_scan", replace(bn_rect_slab("bn_rect_scan", xc="scan"),
                                             env=dict(OBLIQUE_META_GGA_SECTORS)), None),
        ("s_ribbon_wire_gamma_scan", replace(ribbon_wire("ribbon_scan", xc="scan"),
                                             env=dict(OBLIQUE_META_GGA_SECTORS)), None),
        # the weighted sectors of a meta-GGA of a Gamma-point cell (added after 308edad4e)
        ("s_si8td_scan_gamma", si8_td_meta("si8td_sym", steps=0.37, criterion=1.0e-9), None),
        # the sectors under PARSEC_GGA_NUCLEAR_GRADIENT=on (added after 7e1b4e080): the correction is a vector field
        # of the atoms that the operations carry
        ("s_ch4_td_nuc", nuclear(ch4("ch4_td_nuc", perturb=False, criterion=1.0e-9)), None),
        ("s_o2_spin_nuc", nuclear(o2("o2_sym_nuc", symmetric=True, criterion=1.0e-9)), None),
        ("s_ch4_td_pbe0_nuc", nuclear(ch4("ch4_td_pbe0_nuc", perturb=False, criterion=1.0e-9, xc="pbe0")), None),
        ("s_si8td_scan_nuc", nuclear(si8_td_meta("si8td_sym_nuc", steps=0.37, criterion=1.0e-9),
                                     PARSEC_META_GGA_GRADIENT="density"), None),
    ]
    out = []
    for name, structure, reference in checks:
        if reference == "sectors":
            out.append(SymmetryCheck("symmetry", name, "", structure, None, dict(k_off), NO_SYMMETRY_ARGS))
        else:
            out.append(SymmetryCheck("symmetry", name, "", structure, reference))
    # PARSEC_CHEBDAV_COMPLETION (added after c721fcfc8): CHEBDAV first solves whose levels have more members than its
    # block reaches (C64 on the full grid; Si8 on a 4x4x4 mesh with the CHEBDAV first solve of the k-points), the
    # default against the solve without the probe: the same energy and forces
    completion_off = {"PARSEC_CHEBDAV_COMPLETION": "off"}
    c64 = with_chebdav(diamond_supercell("c64_chebdav", "C_POTRE", A_C, "pbe", 2), "c64_chebdav")
    si8k = with_chebdav(diamond("si8_k444_chebdav", "Si_POTRE", A_SI, "ca", 24, move=(0.0, 0.0, 0.0), mesh=(4, 4, 4),
                                criterion=1.0e-9), "si8_k444_chebdav")
    si8k.env = {"PARSEC_KPOINT_FIRST_SOLVE": "chebdav"}
    out.append(SymmetryCheck("symmetry", "s_c64_chebdav_completion", "", c64, None, dict(completion_off), ()))
    out.append(SymmetryCheck("symmetry", "s_si8_k444_chebdav_completion", "", si8k, None,
                             {**completion_off, "PARSEC_KPOINT_FIRST_SOLVE": "chebdav"}, ()))
    return out


def switch_checks():
    c8p = lambda n, f, **k: diamond(n, "C_POTRE", A_C, "pbe", 20, fortran=f, **k)
    table = [
        ("w_c8p_d_grid", c8p("w_c8p_d", False)),
        ("w_c8p_perfect_d", c8p("w_c8p_perfect", False, move=(0.0, 0.0, 0.0), forces=False)),
        # its default run from the atomic start (ANY_SIZE_START)
        ("w_c8p_perfect_start", with_start(c8p("w_c8p_perfect_start", False, move=(0.0, 0.0, 0.0), forces=False))),
        ("w_c8p_perfect_d_4gpu", c8p("w_c8p_perfect4", False, move=(0.0, 0.0, 0.0), forces=False)),
        ("w_c8f_f_5e-4", diamond("w_c8f_f", "C_FHI", A_C, "pbe", 20, fortran=True)),
        ("w_ge8_f", diamond("w_ge8_f", "Ge_POTRE", A_GE, "ca", 24, fortran=True)),
        ("w_ge8_d", diamond("w_ge8_d", "Ge_POTRE", A_GE, "ca", 24, fortran=False)),
        ("w_ge8o_d", diamond("w_ge8o", "Ge_POTRE", A_GE, "ca", 24, soc=True)),
        ("w_bnslab_f", bn_slab("w_bnslab", snap=False)),
        ("w_cwire", c_wire("w_cwire", snap=False)),
        ("w_si8_k333_d", diamond("w_si8_k333", "Si_POTRE", A_SI, "ca", 24, mesh=(3, 3, 3))),
        ("w_si8_k222_d", diamond("w_si8_k222", "Si_POTRE", A_SI, "ca", 24, mesh=(2, 2, 2))),
        ("w_mg2_hcp_k333", hcp_mg2("w_mg2_k333", (3, 3, 3), criterion=1.0e-10)),
        ("w_mg2_hcp_list", hcp_mg2("w_mg2_list", full_mesh_list(
            np.array([[3.209 * BOHR_PER_ANGSTROM, 0, 0], [-0.5 * 3.209 * BOHR_PER_ANGSTROM,
                      0.5 * np.sqrt(3.0) * 3.209 * BOHR_PER_ANGSTROM, 0], [0, 0, 5.211 * BOHR_PER_ANGSTROM]]),
            (3, 3, 2)), criterion=1.0e-10)),
        ("w_ch4_orbits", ch4("w_ch4_orbits", perturb=False, offset_h=3.0e-6)),
        ("w_ag4u_d", ag4("w_ag4u_d", u=True)),
        ("w_ag4u_f", ag4("w_ag4u_f", u=True, fortran=True)),
        ("w_c7n_spin_d", c7n("w_c7n_d")),
        ("w_c7n_spin_f", c7n("w_c7n_f", fortran=True)),
        ("w_o2_spin", o2("w_o2")),
        ("w_si_pbe0_k222", si_pbe0("w_si_pbe0")),
        ("w_c8p_pbe0_gamma", c8_pbe0("w_c8p_pbe0")),
        # atoms on grid points (the Gaussian term of a wire or slab next to its atom)
        ("w_bnslab_f_grid", bn_slab("w_bnslab_grid")),
        ("w_cwire_grid", c_wire("w_cwire_grid")),
        # the default routines of an oblique cell: the wedge, the fold and the force group of a mesh, the fold of a list
        ("w_na2_hcp_k333", hcp_na2("w_na2_k333", (3, 3, 3), criterion=1.0e-10)),
        ("w_na2_hcp_list", hcp_na2("w_na2_list", full_mesh_list(hcp_na2("lattice", (1, 1, 1)).lattice, (3, 3, 3),
                                                                images="centred"), criterion=1.0e-10)),
        # starting polarizations of both signs (PARSEC_SPIN_START); 1e-6 Ry: from the former start (no polarization)
        # the loop stalls near 3e-7 Ry in 400 steps; 1500 steps: a chaotic loop that took 437 from another start
        ("w_o2_broken", o2_broken("w_o2_broken", criterion=1.0e-6, max_iter=1500)),
        # open shells that PARSEC_ATOMIC_START=auto must leave to the random start (added after 0abb15db1), on the
        # full grid: Mn2 ferromagnetic (a spin loop; at 300 K the start reached a state 38 mRy above) and Fe2 without
        # spin on a grid whose basis reaches the size floor (a degenerate pair of the start at the Fermi level; 15.6
        # mRy above at 80 K and h = 0.3; 2000 K here, where the loop of the random start converges).  The pin of the
        # Mn2 case (ALL_OFF) lies 38 mRy above its default run by the Hamiltonian, not by the state: the off values of
        # PARSEC_LOCAL_FILTER (36.0 mRy at h = 0.3) and PARSEC_KB_QUADRATURE (2.4 mRy) alone move it, and each
        # Hamiltonian restarted from the other's converged potential ends at its own value (A100, 2026-11-28).
        ("w_mn2_fm_open", open_dimer("w_mn2_fm_open", "Mn", 3.66, spacing=0.3, spin=True, temperature=300.0)),
        ("w_fe2_open", open_dimer("w_fe2_open", "Fe", 3.8, spacing=0.2, spin=False, temperature=2000.0)),
    ]
    still = {name: {"PARSEC_ATOMIC_START": "off"} for name in ("w_mn2_fm_open", "w_fe2_open")}
    checks = []
    for name, structure in table:
        if name.endswith("_4gpu"):
            structure.gpus = 4
        checks.append(SwitchCheck("switch", name, "", structure, still=still.get(name, {})))
    return checks


def repeat_checks():
    table = [
        ("r_ch4_td", ch4("r_ch4", perturb=False)),
        ("r_c8p_perfect", diamond("r_c8p", "C_POTRE", A_C, "pbe", 20, move=(0.0, 0.0, 0.0), forces=False)),
        # the atomic start of a first solve repeats to the bit (ANY_SIZE_START)
        ("r_c8p_start", with_start(diamond("r_c8p_start", "C_POTRE", A_C, "pbe", 20, move=(0.0, 0.0, 0.0),
                                           forces=False))),
        ("r_si8_k333", diamond("r_si8_k333", "Si_POTRE", A_SI, "ca", 24, mesh=(3, 3, 3))),
        ("r_o2_spin", o2("r_o2")),
        ("r_ge8o_soc", diamond("r_ge8o", "Ge_POTRE", A_GE, "ca", 24, soc=True)),
        ("r_ag4u", ag4("r_ag4u", u=True)),
        ("r_ag4", ag4("r_ag4")),
        ("r_c7n_spin_k222", c7n("r_c7n_k222", mesh=(2, 2, 2))),
        ("r_bnslab", bn_slab("r_bnslab", snap=False)),
        ("r_mg2_hcp_k333", hcp_mg2("r_mg2", (3, 3, 3), criterion=1.0e-10)),
        # the probe of PARSEC_CHEBDAV_COMPLETION draws its own random stream (added after c721fcfc8)
        ("r_c64_chebdav", with_chebdav(diamond_supercell("r_c64_chebdav", "C_POTRE", A_C, "pbe", 2), "r_c64_chebdav")),
    ]
    return [RepeatCheck("repeat", name, "", structure) for name, structure in table]


def trajectory_checks():
    c8 = lambda name, extra: diamond(name, "C_POTRE", A_C, "pbe", 20, criterion=1.0e-9, extra_scf=extra)
    # symmetric starts of the dynamics: the velocity of one atom along the axis of C3v
    restarts = {"ch4": md_restart(["C", "H", "H", "H", "H"], 1, (1.0, 1.0, 1.0)),
                "c8p": md_restart(["C"] * 8, 0, (1.0, 1.0, 1.0))}
    checks = []
    for kind in ("bfgs", "md"):
        for label, make in (("ch4", lambda n, x: ch4_c3v(n, x)), ("c8p", c8)):
            if kind == "bfgs":
                structure = make(f"t_{label}_bfgs", RELAX_LINES)
                symmetric = make(f"t_{label}_bfgs_sym", RELAX_LINES)
                reference = structure
            else:
                # the sectors of the dynamics (PARSEC_MOVING_SECTORS=on: at every size; the default takes them from
                # 2^24 entries on) from a start that keeps C3v, against the full grid; the repeat from seeded random
                # velocities
                symmetric = make(f"t_{label}_md_sym", MD_RESTART_LINES)
                symmetric.extra_files = restarts[label]
                symmetric.env = {"PARSEC_MOVING_SECTORS": "on"}
                reference = make(f"t_{label}_md_full", MD_RESTART_LINES)
                reference.extra_files = restarts[label]
                structure = make(f"t_{label}_md", MD_LINES)
            checks.append(SymmetryCheck("traj", f"t_{label}_{kind}_sym", "", symmetric, reference))
            checks.append(RepeatCheck("traj", f"t_{label}_{kind}_rep", "", structure))
    # an oblique cell on Fortran's general grid (added after a6401263f): its BFGS steps in the sectors of the frame of
    # its grid indices (the floor of the sectors off) against the full grid of those routines (PARSEC_OBLIQUE_SECTORS=
    # off), whose forces and moves are averaged over the operations of those routines too.  (Against --symmetry off,
    # whose forces are not averaged, the paths part by 2.9e-4 bohr in three steps: the operations of these routines
    # include the three-fold axis, which their finite-difference stencil on this grid does not keep exactly.)
    mg2 = replace(hcp_mg2("t_mg2_bfgs", "", criterion=1.0e-9), env={"PARSEC_PERIODIC_SECTOR_FLOOR": "off"})
    mg2 = mg2.with_text("t_mg2_bfgs", lambda text: text + RELAX_LINES)
    checks.append(SymmetryCheck("traj", "t_mg2_bfgs_sym", "", mg2, mg2, reference_env={"PARSEC_OBLIQUE_SECTORS": "off"},
                                reference_args=()))
    # a primitive cubic supercell in the sectors of its full cubic group (PARSEC_OBLIQUE_FULL_GROUP=auto, added after
    # 308edad4e): its BFGS steps against the full grid
    si16 = primitive_cubic("t_si16_bfgs_fg", "fcc", extra=RELAX_LINES)
    checks.append(SymmetryCheck("traj", "t_si16_bfgs_fg", "", si16, si16,
                                reference_env={"PARSEC_OBLIQUE_SECTORS": "off", "PARSEC_OBLIQUE_FULL_GROUP": "off"},
                                reference_args=()))
    # and its dynamics from a start that keeps C2v about z (the moved atom's previous position along z), in the
    # sectors of PARSEC_MOVING_SECTORS=on against the full grid
    si16_md = primitive_cubic("t_si16_md_fg", "fcc", extra=MD_RESTART_LINES)
    si16_md.extra_files = md_restart(["Si"] * 16, 1, (0.0, 0.0, 1.0))
    si16_md.env = dict(si16_md.env, PARSEC_MOVING_SECTORS="on")
    checks.append(SymmetryCheck("traj", "t_si16_md_fg", "", si16_md, si16_md,
                                reference_env={"PARSEC_OBLIQUE_SECTORS": "off", "PARSEC_OBLIQUE_FULL_GROUP": "off",
                                               "PARSEC_MOVING_SECTORS": "off"},
                                reference_args=()))
    # a hybrid of Td (added after 308edad4e): the BFGS steps of CH4 with its bonds 3 % long, PBE0 in the weighted sectors
    # of D2d (PARSEC_ORBITAL_GROUP_HYBRID), the orbitals of a structure building the first operator of the next,
    # against the full grid
    ch4h = ch4("t_ch4_pbe0_bfgs", perturb=False, criterion=1.0e-9, xc="pbe0", scale=1.03, extra=RELAX_LINES)
    checks.append(SymmetryCheck("traj", "t_ch4_pbe0_bfgs_sym", "", ch4h, ch4h))
    return checks


def band_checks():
    no_symmetry = dict(NO_SYMMETRY_ENV, PARSEC_PERIODIC_SECTOR_BANDS="off")
    table = [
        ("b_si8_sym", diamond("b_si8", "Si_POTRE", A_SI, "ca", 24, move=(0.0, 0.0, 0.0), criterion=1.0e-9,
                              forces=False, extra_scf="Bandstruc_Points: 4\n" + BAND_LINES)),
        ("b_c7n_spin_sym", c7n("b_c7n", criterion=1.0e-9, forces=False).with_text(
            "b_c7n", lambda t: t + "Bandstruc_Points: 4\n" + BAND_LINES)),
        ("b_c64_sym", c64_cube("b_c64", move=0.0, forces=False,
                               extra="Bandstruc_Points: 3\nbegin bandstruc\n1 0.0 0.0 0.0  0.5 0.0 0.0  G-X\n"
                                     "end bandstruc\n")),
    ]
    return [SymmetryCheck("band", name, "", structure, None, dict(no_symmetry), NO_SYMMETRY_ARGS)
            for name, structure in table]


def kpoint_checks():
    real_off = {"PARSEC_KPOINT_KINETIC": "trim", "PARSEC_KPOINT_REAL_GAMMA": "off", "PARSEC_KPOINT_TRIM_REAL": "off"}
    real_on = c64_cube("k_c64_real", (2, 2, 2))
    real_on.env = {"PARSEC_KPOINT_KINETIC": "trim"}
    return [
        SymmetryCheck("kpoint", "k_na_guard_list", "", bcc_guarded("k_na_guard", "na", "mesh"),
                      bcc_guarded("k_na_list", "na", "list")),
        SymmetryCheck("kpoint", "k_au_soc_guard_list", "", bcc_guarded("k_au_soc_guard", "au_soc", "mesh"),
                      bcc_guarded("k_au_soc_list", "au_soc", "list")),
        SymmetryCheck("kpoint", "k_c64_k222_real", "", real_on, None, real_off, ()),
        SymmetryCheck("kpoint", "k_c64_k222_sectors", "", c64_cube("k_c64_sectors", (2, 2, 2)), None,
                      {"PARSEC_KPOINT_SECTORS": "off"}, ()),
        # the k-point sectors under PARSEC_GGA_NUCLEAR_GRADIENT=on (added after 7e1b4e080; above their floor)
        SymmetryCheck("kpoint", "k_c64_k222_sectors_nuc", "", nuclear(c64_cube("k_c64_sectors_nuc", (2, 2, 2))), None,
                      {"PARSEC_KPOINT_SECTORS": "off"}, ()),
    ]


def soc_checks():
    checks = []
    for name, make, value in (
        ("o_au2_kramers", lambda n: au2_soc(n), "kramers"),
        ("o_au2_on", lambda n: au2_soc(n), "on"),
        ("o_auh_kramers", lambda n: au2_soc(n, hydride=True), "kramers"),
    ):
        structure = make(name)
        structure.env = {"PARSEC_SOC_SECTORS": value}
        checks.append(SymmetryCheck("soc", name, "", structure, make(name + "_off"), {"PARSEC_SOC_SECTORS": "off"}, ()))
    # (added after 308edad4e) the forces of the device route in the Kramers sector against those of the reference
    # solver (PARSEC_SOC_DEVICE_FORCES=off: its CPU spinor loop on the whole grid and the readable forces)
    positions = [[0.0, 0.0, -1.3995], [0.0, 0.0, 1.35]]
    device = au2_soc("o_auh_forces", hydride=True, criterion=1.0e-10, forces=True, positions=positions,
                     env={"PARSEC_SOC_SECTORS": "kramers"})
    reference = au2_soc("o_auh_forces_reference", hydride=True, criterion=1.0e-10, forces=True, positions=positions)
    checks.append(SymmetryCheck("soc", "o_auh_forces_reference", "", device, reference,
                                {"PARSEC_SOC_DEVICE_FORCES": "off"}, (), force_tolerance=1.0e-7))
    device = au2_soc("o_auh_forces_f", hydride=True, criterion=1.0e-10, forces=True, positions=positions,
                     env={"PARSEC_SOC_SECTORS": "kramers"}, fortran=True)
    reference = au2_soc("o_auh_forces_reference_f", hydride=True, criterion=1.0e-10, forces=True, positions=positions,
                        fortran=True)
    checks.append(SymmetryCheck("soc", "o_auh_forces_reference_f", "", device, reference,
                                {"PARSEC_SOC_DEVICE_FORCES": "off"}, (), force_tolerance=1.0e-7))
    # the double-group sectors of the k-points (PARSEC_SOC_KPOINT_SECTORS): Ge8 with atom 0 moved along z (C2z and the
    # mirrors about z kept), 2 x 2 x 2, forces
    make = lambda n: diamond(n, "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2), move=(0.0, 0.0, 0.05),
                             criterion=1.0e-10)
    structure = make("o_ge8k_soc_sectors")
    structure.env = {"PARSEC_SOC_KPOINT_SECTORS": "on"}
    checks.append(SymmetryCheck("soc", "o_ge8k_soc_sectors", "", structure, make("o_ge8k_soc_sectors_off"),
                                {"PARSEC_SOC_KPOINT_SECTORS": "off"}, ()))
    # (added after 7e1b4e080) the sectors of the magnetic group of non-collinear moments
    # (PARSEC_NONCOLLINEAR_KPOINT_SECTORS): parallel moments along z with atom 0 moved (C2z), forces; antiparallel ones
    # unmoved (the Kramers pairs of the inversion between them); the guard off, whose tests 1 and 3 these decaying
    # moments would fail (the subject is the algebra of the sectors); and O2 from antiparallel moments, where the guard
    # leaves the sectors
    for name, moments, move in (("o_au2k_nc_sectors", [[0, 0, 1], [0, 0, 1]], 0.05),
                                ("o_au2k_nc_pairs", [[0, 0, 1], [0, 0, -1]], 0.0)):
        make = lambda n, moments=moments, move=move: au2_noncollinear(n, moments, move=move, forces=bool(move))
        structure = make(name)
        structure.env = {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on", "PARSEC_KPOINT_SECTOR_GUARD": "off"}
        checks.append(SymmetryCheck("soc", name, "", structure, make(name + "_off"),
                                    {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    structure = o2_noncollinear("o_o2_nc_guard")
    structure.env = {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on"}
    checks.append(SymmetryCheck("soc", "o_o2_nc_guard", "", structure, o2_noncollinear("o_o2_nc_guard_off"),
                                {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    # (added after 2bd841307) the parallel pair with forces under the guard and the stability test of its state
    # (PARSEC_NONCOLLINEAR_SECTOR_STABILITY=auto): a stable state keeps its sectors
    make = lambda n: au2_noncollinear(n, [[0, 0, 1], [0, 0, 1]], move=0.05, forces=True)
    structure = make("o_au2k_nc_stable")
    structure.env = {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on"}
    checks.append(SymmetryCheck("soc", "o_au2k_nc_stable", "", structure, make("o_au2k_nc_stable_off"),
                                {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    # (added after 2bd841307) non-collinear PBE in the collinear frame (PARSEC_NONCOLLINEAR_GGA_FRAME=auto) from
    # collinear moments against the collinear spin driver, energies within 1e-8 Ry and forces within 1e-6 Ry/bohr: O2
    # at Gamma along z (default routines) and along x (Fortran-derived routines), O2 with the 2 x 2 x 2 mesh (the
    # non-collinear k-point loop), the O2 cluster along y, B2 (core correction) along z; and the Au pair with PBE in
    # the sectors of its moments (on, the guard off) against the whole grid
    for name, nc_structure, spin_structure in (
        ("o_o2_nc_pbe_col", o2_nc_pbe("o_o2_nc_pbe_col"), o2_nc_pbe("o_o2_nc_pbe_col_spin", nc=False)),
        ("o_o2_nc_pbe_col_f", o2_nc_pbe("o_o2_nc_pbe_col_f", moments=((1, 0, 0), (1, 0, 0)), fortran=True),
         o2_nc_pbe("o_o2_nc_pbe_col_f_spin", nc=False, fortran=True)),
        ("o_o2k_nc_pbe_col", o2_nc_pbe("o_o2k_nc_pbe_col", mesh=(2, 2, 2)),
         o2_nc_pbe("o_o2k_nc_pbe_col_spin", nc=False, mesh=(2, 2, 2))),
        ("o_o2c_nc_pbe_col", o2_nc_cluster("o_o2c_nc_pbe_col"), o2("o_o2c_nc_pbe_col_spin")),
        ("o_b2_nc_pbe_col", b2_nc_pbe("o_b2_nc_pbe_col"), b2_nc_pbe("o_b2_nc_pbe_col_spin", nc=False)),
    ):
        checks.append(SymmetryCheck("soc", name, "", nc_structure, spin_structure, {}, (), energy_tolerance=1.0e-8,
                                    force_tolerance=1.0e-6))
    make = lambda n: au2_nc_pbe(n, ((0, 0, 1), (0, 0, 1)))
    # (the axis frame after 233d98a0a, whose default takes the multicollinear frame there: o_au2k_nc_pbe_mc_sectors)
    structure = make("o_au2k_nc_pbe_sectors")
    structure.env = {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on", "PARSEC_KPOINT_SECTOR_GUARD": "off", **AXIS_FRAME}
    checks.append(SymmetryCheck("soc", "o_au2k_nc_pbe_sectors", "", structure,
                                axis_frame(make("o_au2k_nc_pbe_sectors_off")),
                                {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    # (added after 46012d489) the multicollinear frame (PARSEC_NONCOLLINEAR_GGA_FRAME=multicollinear) from canted
    # moments, which end in the triplet, against the collinear spin driver (O2 at Gamma on both routine sets, with the
    # 2x2x2 mesh, the O2 cluster), and the Au pair in its sectors against the whole grid (B2 from parallel moments,
    # whose transverse modes the frame frees, does not converge at 1e-10 Ry in 400 iterations, and from canted ones it
    # reaches a state of its own: f_b2_nc_pbe_mc)
    for name, nc_structure, spin_structure in (
        ("o_o2_nc_pbe_mc", multicollinear(o2_nc_pbe("o_o2_nc_pbe_mc", moments=CANTED_45)),
         o2_nc_pbe("o_o2_nc_pbe_mc_spin", nc=False)),
        ("o_o2_nc_pbe_mc_f", multicollinear(o2_nc_pbe("o_o2_nc_pbe_mc_f", moments=((1, 0, 0), (0.6, 0.8, 0)),
                                                      fortran=True)),
         o2_nc_pbe("o_o2_nc_pbe_mc_f_spin", nc=False, fortran=True)),
        ("o_o2k_nc_pbe_mc", multicollinear(o2_nc_pbe("o_o2k_nc_pbe_mc", mesh=(2, 2, 2), moments=CANTED_45)),
         o2_nc_pbe("o_o2k_nc_pbe_mc_spin", nc=False, mesh=(2, 2, 2))),
        ("o_o2c_nc_pbe_mc", multicollinear(o2_nc_cluster("o_o2c_nc_pbe_mc")), o2("o_o2c_nc_pbe_mc_spin")),
    ):
        checks.append(SymmetryCheck("soc", name, "", nc_structure, spin_structure, {}, (), energy_tolerance=1.0e-8,
                                    force_tolerance=1.0e-6))
    # and O2 from canted moments with the 2x2x2 mesh in the sectors of their magnetic group (the guard off) against
    # the whole grid: a magnetic state of the frame in the sectors
    make_o2 = lambda n: multicollinear(o2_nc_pbe(n, mesh=(2, 2, 2), moments=CANTED_45))
    structure = make_o2("o_o2k_nc_pbe_mc_sectors")
    structure.env.update({"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on", "PARSEC_KPOINT_SECTOR_GUARD": "off"})
    checks.append(SymmetryCheck("soc", "o_o2k_nc_pbe_mc_sectors", "", structure, make_o2("o_o2k_nc_pbe_mc_sectors_off"),
                                {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    structure = multicollinear(make("o_au2k_nc_pbe_mc_sectors"))
    structure.env.update({"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on", "PARSEC_KPOINT_SECTOR_GUARD": "off"})
    checks.append(SymmetryCheck("soc", "o_au2k_nc_pbe_mc_sectors", "", structure,
                                multicollinear(make("o_au2k_nc_pbe_mc_sectors_off")),
                                {"PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "off"}, ()))
    return checks


def mpi_checks():
    table = [
        ("m_h2o", h2o("m_h2o"), "runner"),
        # no group: the runner's one sector of the identity against the full grid of one process, at a loose
        # criterion, where the two take the same SCF steps only if they solve the same states (added after
        # a6401263f, PARSEC_IDENTITY_SECTOR_STATES)
        ("m_h2o_nosym", h2o("m_h2o_nosym", criterion=1.0e-5, ignore_symmetry=True), "runner"),
        ("m_c8p_gamma", diamond("m_c8p", "C_POTRE", A_C, "pbe", 20), "runner"),
        # D-infinity-h: the runner divides the sectors of both spin channels over the ranks (a spin run without a
        # group is refused there by name)
        ("m_o2_spin", o2("m_o2", symmetric=True), "runner"),
        # the same with CA, whose spin form the root's device evaluates (PARSEC_DEVICE_SPIN_XC_CLUSTERS, added after
        # e4ef47d5c)
        ("m_o2_spin_ca", o2("m_o2_ca", symmetric=True, xc="ca"), "runner"),
        ("m_c8p_k222", diamond("m_c8p_k222", "C_POTRE", A_C, "pbe", 20, mesh=(2, 2, 2)), "cli"),
        # a band path after a k-point SCF (added after the first run)
        ("m_si8_bands", diamond("m_si8_bands", "Si_POTRE", A_SI, "ca", 24, move=(0.0, 0.0, 0.0), mesh=(2, 2, 2),
                                criterion=1.0e-9, forces=False, extra_scf="Bandstruc_Points: 4\n" + BAND_LINES), "cli"),
        # periodic hybrids on the runner (added 2026-11-23): the sector of the identity below the floor of the
        # sectors, whose small builds the root forms on its GPU, and 32 sectors whose exchange every rank forms in
        # the translation classes of one process (PARSEC_MPI_EXCHANGE_POOL)
        ("m_c8p_pbe0_gamma", c8_pbe0("m_c8p_pbe0", forces=False), "runner"),
        ("m_si64_pbe0_gamma", si64_pbe0("m_si64_pbe0"), "runner"),
        # PARSEC_GGA_NUCLEAR_GRADIENT=on (added after 7e1b4e080)
        ("m_c8p_gamma_nuc", nuclear(diamond("m_c8p_nuc", "C_POTRE", A_C, "pbe", 20)), "runner"),
        ("m_o2_spin_nuc", nuclear(o2("m_o2_nuc", symmetric=True)), "runner"),
        ("m_c8p_k222_nuc", nuclear(diamond("m_c8p_k222_nuc", "C_POTRE", A_C, "pbe", 20, mesh=(2, 2, 2))), "cli"),
        # PARSEC_GGA_HOLE_WEIGHT=on (added after c721fcfc8): Au on a grid point, the cluster on the runner and the cell
        # with its 4x4x4 mesh through --mpi
        ("m_au2c_hole", hole(au2_gga("m_au2c_hole", cluster=True)), "runner"),
        ("m_au2k_hole", hole(au2_gga("m_au2k_hole")), "cli"),
        # a non-collinear cell (added after 7e1b4e080): the rows of the spinors over the ranks against the sectors of
        # the magnetic group of its moments in one process (PARSEC_NONCOLLINEAR_KPOINT_SECTORS=on; no forces, which the
        # row-distributed solver does not form)
        ("m_au2k_nc", au2_noncollinear("m_au2k_nc", [[0, 0, 1], [0, 0, 1]], forces=False), "cli"),
        # the same with PBE in the axis frame of spin-orbit coupling (added after 2bd841307,
        # PARSEC_NONCOLLINEAR_GGA_FRAME=auto; after 233d98a0a under PARSEC_NONCOLLINEAR_MC_SPIN_ORBIT=off)
        ("m_au2k_nc_pbe", axis_frame(au2_nc_pbe("m_au2k_nc_pbe", forces=False)), "cli"),
        # and in the multicollinear frame (added after 46012d489, PARSEC_NONCOLLINEAR_GGA_FRAME=multicollinear)
        ("m_au2k_nc_pbe_mc", multicollinear(au2_nc_pbe("m_au2k_nc_pbe_mc", forces=False)), "cli"),
        # the gradient averaged over the group of the lattice (PARSEC_SYMMETRIC_GRADIENT=on, added after 233d98a0a):
        # diamond in its primitive fcc cell with a 3x3x3 mesh through --mpi (the runner refuses an oblique cell)
        ("m_c2_k333_sg", replace(primitive_c2("m_c2_k333_sg", (3, 3, 3)), env=dict(SYMMETRIC_GRADIENT)), "cli"),
        # and the default after 233d98a0a (no switch set, one task per k-point): the multicollinear frame of collinear
        # moments with spin-orbit coupling where every rank has a device (their agreement), the axis frame otherwise
        ("m_au2k_nc_pbe_auto", au2_nc_pbe("m_au2k_nc_pbe_auto", forces=False), "cli"),
        # the spinors on the k-point pools (PARSEC_MPI_SPINOR_POOLS=auto, added after e4ef47d5c): the forces of
        # spin-orbit cells (also with collinear spin) and of non-collinear ones, which the row-distributed solver does
        # not form (Ge8 with atom 0 moved along z, 2x2x2; the Au pair; O2 from canted moments in the multicollinear
        # frame, 2x2x2)
        ("m_ge8k_soc_f", diamond("m_ge8k_soc_f", "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2),
                                 move=(0.0, 0.0, 0.05)), "cli"),
        # (spin without Zero_Average_Vxc, which takes the Fortran-derived routines: those are m_ge8k_socspin_ff below)
        ("m_ge8k_socspin_f", diamond("m_ge8k_socspin_f", "Ge_POTRE", A_GE, "ca", 24, soc=True, spin=True,
                                     mesh=(2, 2, 2), move=(0.0, 0.0, 0.05)).with_text(
            "m_ge8k_socspin_f", lambda text: text.replace("Zero_Average_Vxc: .true.\n", "")), "cli"),
        # and on the Fortran-derived routines, their Kleinman-Bylander and spin-orbit terms summed by the ranks over
        # their columns (Forces.spin_orbit_fortran; the spin case takes them by its Zero_Average_Vxc)
        ("m_ge8k_soc_ff", diamond("m_ge8k_soc_ff", "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2), fortran=True,
                                  move=(0.0, 0.0, 0.05)), "cli"),
        ("m_ge8k_socspin_ff", diamond("m_ge8k_socspin_ff", "Ge_POTRE", A_GE, "ca", 24, soc=True, spin=True,
                                      mesh=(2, 2, 2), move=(0.0, 0.0, 0.05)), "cli"),
        ("m_au2k_nc_f", au2_noncollinear("m_au2k_nc_f", [[0, 0, 1], [0, 0, 1]]), "cli"),
        # (non-collinear on the Fortran-derived routines with a 4x4x2 mesh, which their group reduces to k-points of
        # unequal weights, 12 of them for the unmoved pair: the terms of every k-point at its own weight; its forces
        # vanish by symmetry; with an atom moved along z the routines keep the whole mesh)
        ("m_au2k442_nc_ff", au2_noncollinear("m_au2k442_nc_ff", [[0, 0, 1], [0, 0, 1]], criterion=1.0e-9,
                                             move=0.0).with_text(
            "m_au2k442_nc_ff", lambda text: text.replace(
                "Lattice_Vector_Scale: 1.0 bohr\n", "Lattice_Vector_Scale: 1.0 bohr\nUse_Fortran_Routines: .true.\n"
            ).replace("\n2 2 2\nend Monkhorst_Pack_Grid", "\n4 4 2\nend Monkhorst_Pack_Grid")), "cli"),
        # a BFGS relaxation of three steps on both routine sets (the warm starts of the moved structures)
        ("m_ge8k_soc_bfgs", diamond("m_ge8k_soc_bfgs", "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2),
                                    move=(0.0, 0.0, 0.05), criterion=1.0e-9, extra_scf=RELAX_LINES), "cli"),
        ("m_ge8k_soc_bfgs_f", diamond("m_ge8k_soc_bfgs_f", "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2),
                                      fortran=True, move=(0.0, 0.0, 0.05), criterion=1.0e-9, extra_scf=RELAX_LINES),
         "cli"),
        # (and at the Gamma point alone: one task, whose basis one pool of every rank shares by columns)
        ("m_ge8_soc_gamma_f", diamond("m_ge8_soc_gamma_f", "Ge_POTRE", A_GE, "ca", 24, soc=True,
                                      move=(0.0, 0.0, 0.05)), "cli"),
        ("m_o2k_nc_pbe_mc_f", multicollinear(o2_nc_pbe("m_o2k_nc_pbe_mc_f", mesh=(2, 2, 2), moments=CANTED_45)),
         "cli"),
        # the sectors of the magnetic group of antiparallel moments, in Kramers pairs, as the tasks of the pools (the
        # guard off, in both runs: PARSEC_NONCOLLINEAR_KPOINT_SECTORS=on)
        ("m_au2k_nc_pairs", au2_noncollinear("m_au2k_nc_pairs", [[0, 0, 1], [0, 0, -1]], move=0.0, forces=False),
         "cli"),
        # the double-group sectors of the k-points as the tasks of the pools (PARSEC_SOC_KPOINT_SECTORS=on at any size,
        # in both runs), with forces
        ("m_ge8k_soc_sectors_f", diamond("m_ge8k_soc_sectors_f", "Ge_POTRE", A_GE, "ca", 24, soc=True, mesh=(2, 2, 2),
                                         move=(0.0, 0.0, 0.05)), "cli"),
        # LDA+U on the k-point pools (added after e4ef47d5c; refused under --mpi before): fcc Ag4 with U = 4 eV and the
        # 2x2x2 mesh, the occupation matrices summed by the ranks over their columns (no forces: those of LDA+U with
        # k-points are not implemented)
        ("m_ag4k_ldau", ag4("m_ag4k_ldau", u=True, mesh=(2, 2, 2), forces=False), "cli"),
        # (and at the Gamma point, which --mpi refused as well: every rank runs the accelerated Gamma route of one
        # process)
        ("m_ag4_ldau_gamma", ag4("m_ag4_ldau_gamma", u=True, forces=False), "cli"),
        # LDA+U on the ranks of the runner (added after c721fcfc8, PARSEC_MPI_LDAU=auto; refused there before): the
        # occupation matrices and the LDA+U forces summed over the sectors of the ranks, the potential matrices written
        # into the sector operators of every rank. The Ag3 triangle (C2v) with forces, with spin under
        # PARSEC_LDAU_SPIN_SECTORS=on (its first loop in the spin sectors, then the route of their guard, which fires in
        # both runs), without symmetry (the one sector of the identity whose basis the ranks share by columns after a
        # CHEBFF first solve, or hold whole after a CHEBDAV one, counted once), three BFGS steps; fcc Ag4 at the Gamma
        # point with forces (the abelian sectors of the Fortran-derived routines)
        ("m_ag3u", ag3_c2v("m_ag3u"), "runner"),
        ("m_ag3u_spin", replace(ag3_c2v("m_ag3u_spin", spin=True), env={"PARSEC_LDAU_SPIN_SECTORS": "on"}), "runner"),
        ("m_ag3u_nosym", ag3_c2v("m_ag3u_nosym", criterion=1.0e-5, ignore_symmetry=True), "runner"),
        ("m_ag3u_nosym_dav", ag3_c2v("m_ag3u_nosym_dav", criterion=1.0e-5, ignore_symmetry=True,
                                     eigensolver="chebdav"), "runner"),
        ("m_ag3u_bfgs", ag3_c2v("m_ag3u_bfgs", criterion=1.0e-9, extra=RELAX_LINES), "runner"),
        ("m_ag4u", ag4("m_ag4u", u=True), "runner"),
        # the opt-in full-grid stability test of the collinear spin k-point loop on the MPI k-point pools (added after
        # c721fcfc8, PARSEC_SPIN_STABILITY_MPI=auto; declined there before): the H chain at the Gamma point (its
        # unstable non-magnetic state continued to the antiferromagnetic one) and with a 2x1x1 mesh, bcc Mn2 from
        # antiparallel labels on a 2x2x2 mesh
        ("m_h2chain_stab", replace(h_chain("m_h2chain_stab"), env=dict(SPIN_KPOINT_TEST)), "cli"),
        ("m_h2chain_k2_stab", replace(h_chain("m_h2chain_k2_stab", mesh=(2, 1, 1)), env=dict(SPIN_KPOINT_TEST)),
         "cli"),
        ("m_mn2k_stab", replace(mn2_afm("m_mn2k_stab"), env=dict(SPIN_KPOINT_TEST)), "cli"),
        # (added after 897077b81) a spin cell at the Gamma point under --mpi: the 1x1x1 k-point loop on the pools (the
        # default) against the Gamma sectors of one process, and (PARSEC_MPI_GAMMA_SPIN=on) every rank solving it as one
        # process does; and the forces of a spin cell with k-points on the Fortran-derived routines, the nonlocal force
        # summed by the ranks over their columns
        ("m_o2_cube_spin", o2_cube("m_o2_cube_spin"), "cli"),
        ("m_o2_cube_spin_on", replace(o2_cube("m_o2_cube_spin_on"), env={"PARSEC_MPI_GAMMA_SPIN": "on"}), "cli"),
        ("m_o2k_spin_ff", o2_cube("m_o2k_spin_ff", forces=True, mesh=(2, 2, 2)), "cli"),
        # oblique cells, slabs and wires on the runner in their sectors (added after e4ef47d5c; refused there before):
        # the 2 x 2 x 2 supercell of primitive fcc Si with forces (the full cubic group of PARSEC_OBLIQUE_FULL_GROUP),
        # hcp Na2 with forces, a rectangular and a hexagonal h-BN slab and a graphene ribbon as a wire (no forces: those
        # of a wire or slab stay with the reference solver)
        ("m_si16_fcc_gamma", primitive_cubic("m_si16_fcc", "fcc"), "runner"),
        ("m_na2_hcp_gamma", hcp_na2("m_na2_hcp", ""), "runner"),
        # (hcp Na2 without its group, PARSEC_PERIODIC_SYMMETRY=off: the one sector of the identity whose basis the ranks
        # share, against the full grid of one process; hcp Mg2 on the general grid of the Fortran-derived routines)
        ("m_na2_hcp_nosym", replace(hcp_na2("m_na2_hcp_nosym", ""), env={"PARSEC_PERIODIC_SYMMETRY": "off"}), "runner"),
        ("m_mg2_hcp_gamma", hcp_mg2("m_mg2_hcp", ""), "runner"),
        ("m_bn_rect_slab", bn_rect_slab("m_bn_rect_slab"), "runner"),
        # (the hexagonal slab with its atoms on their sites, D3h: its sectors in the frame of the grid indices; the
        # displaced one keeps no group, and the runner refuses the one sector of the identity of Fortran's general grid)
        ("m_bn_slab_gamma", replace(bn_slab("m_bn_slab", forces=False),
                                    positions=np.array([[0.0, 0.0, 0.0], [0.0, 2.7308667733, 0.0]])), "runner"),
        ("m_ribbon_wire", ribbon_wire("m_ribbon_wire"), "runner"),
    ]
    checks = [MpiCheck("mpi", name, "", structure, launcher) for name, structure, launcher in table]
    for check in checks:
        if check.name in ("m_au2k_nc", "m_au2k_nc_pbe", "m_au2k_nc_pbe_mc", "m_au2k_nc_pairs"):
            check.structure.env = {**check.structure.env, "PARSEC_NONCOLLINEAR_KPOINT_SECTORS": "on",
                                   "PARSEC_KPOINT_SECTOR_GUARD": "off"}
        if check.name == "m_ge8k_soc_sectors_f":
            check.structure.env = {**check.structure.env, "PARSEC_SOC_KPOINT_SECTORS": "on"}
    return checks


GROUPS = {
    "force": force_checks,
    "symmetry": symmetry_checks,
    "switch": switch_checks,
    "repeat": repeat_checks,
    "mpi": mpi_checks,
    "traj": trajectory_checks,
    "band": band_checks,
    "kpoint": kpoint_checks,
    "soc": soc_checks,
}


def select(groups, patterns):
    checks = []
    for group in groups:
        checks.extend(GROUPS[group]())
    if patterns:
        checks = [c for c in checks if any(fnmatch.fnmatch(c.name, p) for p in patterns)]
    return checks


def report(lines_out, group, name, verdict, text, note=""):
    line = f"CONSIST {group} {name} {verdict} {text}" + (f" | note: {note}" if note and verdict != "PASS" else "")
    print(line, flush=True)
    lines_out.append((verdict, line))


def run_checks(checks, runner: Runner, pins: dict, write_pins: Path | None, prepare: bool):
    structures = [s for check in checks for s in check.structures()]
    if prepare:
        for check in checks:
            for job in check.jobs().values():
                runner.write(job)
        print(f"wrote the inputs of {len(checks)} cases to {runner.out}", flush=True)
        return []
    snap_structures(runner, structures)
    lines = []
    width = max(1, len(runner.free_gpus))
    for check in checks:
        if isinstance(check, SwitchCheck):
            check.pinning = write_pins is not None
    with ThreadPoolExecutor(max_workers=width) as pool:
        submitted = [(check, {key: pool.submit(runner.run, job) for key, job in check.jobs().items()})
                     for check in checks]
        for check, futures in submitted:
            results = {key: future.result() for key, future in futures.items()}
            if isinstance(check, SwitchCheck) and write_pins is not None:
                result = results["off"]
                pins[check.name] = dict(result.record(), commit=os.environ.get("CONSIST_COMMIT", "unknown"))
                report(lines, check.group, check.name, "PINNED", result.summary())
                continue
            verdicts = check.judge(results, pins) if isinstance(check, SwitchCheck) else check.judge(results)
            for verdict, text in verdicts:
                report(lines, check.group, check.name, verdict, text, check.note)
    if write_pins is not None:
        write_pins.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
        print(f"pins written to {write_pins}", flush=True)
    return lines


# ---------------------------------------------------------------------------------------------------------------
# MPI


def _rank_size():
    for rank_key, size_key in (("SLURM_PROCID", "SLURM_NTASKS"), ("PMI_RANK", "PMI_SIZE"),
                               ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE")):
        if rank_key in os.environ and size_key in os.environ:
            return int(os.environ[rank_key]), int(os.environ[size_key])
    return 0, 1


def run_mpi(check: MpiCheck, out: Path, timeout: float, threads: int) -> list:
    """One MPI case: every rank runs it; rank 0 then runs the same input in one process and compares."""

    rank, size = _rank_size()
    folder = out / check.name / f"ranks{size}"
    inputs = folder / "mpi"
    ready = folder / "ready"
    runner = Runner(folder, [0], timeout, threads, keep=False)
    structure = check.structure
    if rank == 0:
        if folder.exists():
            shutil.rmtree(folder)
        runner.write(Job("mpi", structure, structure.positions.copy()))
        ready.write_text("ok")
    else:
        for _ in range(6000):
            if ready.exists():
                break
            time.sleep(0.1)
    started = time.perf_counter()
    os.environ.update(structure.env)
    if check.launcher == "runner":
        from parsec_python.acceleration.benchmarks import mpi_full_scf

        code = mpi_full_scf.main(["--input", str(inputs / "parsec.in"), "--output-dir", str(inputs), "--devices", "0"])
    else:
        from parsec_python.acceleration import cli

        code = cli.main([str(inputs / "parsec.in"), "--mpi"])
    seconds = time.perf_counter() - started
    if rank != 0:
        return []
    lines = []
    mpi = Result(status=code)
    archive = inputs / "parsec_python_results.npz"
    if archive.exists():
        read_archive(archive, temperature_of((inputs / "parsec.in").read_text()), mpi)
    nodes = int(os.environ.get("SLURM_NNODES", os.environ.get("SLURM_JOB_NUM_NODES", "1")) or 1)
    one = runner.run(Job("one", structure, structure.positions.copy(), keep_output=True))
    if not (mpi.ok and one.ok):
        report(lines, "mpi", check.name, "ERROR", f"ranks {size} mpi {mpi.why()} | one {one.why()}")
        return lines
    de = abs(mpi.free - one.free)
    text = (f"ranks {size} nodes {nodes} launcher {check.launcher} E {mpi.free:.12f} one {one.free:.12f} dE {de:.2e} "
            f"it {mpi.iterations}/{one.iterations} seconds {seconds:.1f}/{one.seconds:.1f}")
    df = None
    if mpi.forces is not None and one.forces is not None:
        df = float(np.max(np.abs(mpi.forces - one.forces)))
        text += f" max|dF| {df:.2e}"
    ok = _within(de, MPI_ENERGY_TOLERANCE) and (df is None or _within(df, MPI_FORCE_TOLERANCE))
    extra, extra_ok = compare_extras(mpi, one)
    text += extra
    if extra_ok is False:
        ok = False
    report(lines, "mpi", check.name, "PASS" if ok else "FAIL", text + f" tol {MPI_ENERGY_TOLERANCE:.0e}/{MPI_FORCE_TOLERANCE:.0e}")
    return lines


# ---------------------------------------------------------------------------------------------------------------


def visible_gpus(requested):
    if requested:
        return list(range(int(requested)))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [v for v in visible.split(",") if v.strip()]
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
        count = sum(1 for line in listing.splitlines() if line.startswith("GPU "))
    except (OSError, subprocess.SubprocessError):
        count = 0
    return list(range(max(count, 1)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--group", default="all",
                        help="force, symmetry, switch, repeat, traj, band, kpoint, soc, mpi, or all (every one but mpi)")
    parser.add_argument("--cases", default="", help="comma-separated names or patterns (fnmatch)")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("CONSISTENCY_OUT", "consistency_out")))
    parser.add_argument("--gpus", default=None, help="number of GPUs (default: those the process sees)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per run")
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--write-pins", type=Path, default=None,
                        help="record the switch cases in this file (relative: below --out) instead of judging them")
    parser.add_argument("--keep", action="store_true", help="keep every file of every run")
    parser.add_argument("--prepare", action="store_true", help="write the inputs only")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--cli-args", default="", help="arguments added to every run of the command line")
    parser.add_argument("--from-results", nargs="+", type=Path, default=None, metavar="JSON",
                        help="judge the selected cases from results_*.json files of earlier runs (no runs)")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "HEAD"), default=None,
                        help="judge the switch cases from two files written by --write-pins (no runs)")
    arguments = parser.parse_args(argv)
    groups = (["force", "symmetry", "switch", "repeat", "traj", "band", "kpoint", "soc"] if arguments.group == "all"
              else arguments.group.split(","))
    patterns = [p for p in arguments.cases.split(",") if p]
    checks = select(groups, patterns)
    if arguments.from_results is not None:
        runs = {}
        for path in arguments.from_results:
            runs.update(json.loads(path.read_text())["runs"])
        lines = []
        for check in checks:
            if isinstance(check, (MpiCheck, SwitchCheck)):
                continue
            jobs = check.jobs()
            if not all(job.folder in runs for job in jobs.values()):
                continue
            results = {key: result_of_record(runs[job.folder]) for key, job in jobs.items()}
            for verdict, text in check.judge(results):
                report(lines, check.group, check.name, verdict, text, check.note)
        summarize(lines)
        return 0
    if arguments.compare is not None:
        base = json.loads(arguments.compare[0].read_text())
        head = json.loads(arguments.compare[1].read_text())
        lines = []
        for check in select(["switch"], patterns):
            if check.name in head:
                for verdict, text in check.judge({"off": result_of_record(head[check.name])}, base):
                    report(lines, check.group, check.name, verdict, text + f" head {head[check.name].get('commit', '?')}")
        failed = [line for verdict, line in lines if verdict != "PASS"]
        print(f"CONSIST SUMMARY PASS {len(lines) - len(failed)} FAIL+ERROR {len(failed)}", flush=True)
        return 0
    if arguments.list:
        for check in checks:
            print(check.group, check.name, check.note)
        return 0
    if not checks:
        print("no case selected", flush=True)
        return 2
    out = arguments.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if arguments.write_pins is not None and not arguments.write_pins.is_absolute():
        arguments.write_pins = out / arguments.write_pins  # beside the run folders
    gpus = visible_gpus(arguments.gpus)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    threads = max(1, min(16, cpus // (2 * len(gpus))))
    print(f"consistency matrix: {len(checks)} cases, groups {','.join(groups)}, GPUs {gpus}, {threads} threads a "
          f"GPU, tree {ROOT}", flush=True)
    started = time.perf_counter()
    if groups == ["mpi"]:
        lines = []
        for check in checks:
            lines += run_mpi(check, out, arguments.timeout, threads)
        records = {}
    else:
        pins = {}
        if arguments.write_pins is None and arguments.pins.exists():
            pins = json.loads(arguments.pins.read_text())
        runner = Runner(out, gpus, arguments.timeout, threads, arguments.keep, arguments.cli_args.split())
        lines = run_checks(checks, runner, pins, arguments.write_pins, arguments.prepare)
        records = runner.records
    if _rank_size()[0] == 0:
        (out / f"results_{groups[0]}_{int(time.time())}.json").write_text(
            json.dumps({"lines": [line for _, line in lines], "runs": records}, indent=1) + "\n"
        )
        summarize(lines, time.perf_counter() - started)
    return 0


def summarize(lines, seconds=None):
    counts = {v: sum(1 for verdict, _ in lines if verdict == v) for v in ("PASS", "EXEMPT", "FAIL", "ERROR", "PINNED")}
    print(f"CONSIST SUMMARY {' '.join(f'{k} {n}' for k, n in counts.items())}"
          + ("" if seconds is None else f" seconds {seconds:.0f}"), flush=True)
    for verdict, line in lines:
        if verdict in ("FAIL", "ERROR", "EXEMPT"):
            print("  " + line, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.exit(main())
