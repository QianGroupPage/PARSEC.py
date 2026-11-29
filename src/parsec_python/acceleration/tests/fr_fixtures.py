"""A small periodic cell of a fully relativistic UPF species, for the checks of the row-distributed MPI solver.

The synthetic file of ``tests/unit/test_upf.py`` with a spin-orbit splitting of its ``D_ij`` stands for a
PseudoDojo ``nc-fr`` species: its spin-orbit term is ``Phi M Phi^H`` (projectors of both ``j``), not the ``v_ion`` /
``v_so`` pair of the PARSEC form.  Shared by ``mpi_check.py`` (the ranks) and ``test_kpoint_mpi.py`` (the serial run).
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

from parsec_python import (
    Atom,
    EigensolverSettings,
    HartreeSettings,
    PeriodicCell,
    PeriodicGridSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)
from parsec_python.SCF.kpoints_soc import run_self_consistent_soc_kpoints
from parsec_python.SCF.pbc import prepare_periodic_single_point
from parsec_python.tests.unit.test_upf import _upf_text

BOX = 8.0
K = 2.0 * np.pi / BOX * np.array(
    [[0.25, 0.25, 0.25], [-0.25, 0.25, 0.25], [0.25, -0.25, 0.25], [0.25, 0.25, -0.25]]
)
WEIGHTS = np.full(4, 0.25)

_DIRECTORY: tempfile.TemporaryDirectory | None = None
_PREPARED: dict[str, object] = {}


def upf_path() -> Path:
    """The synthetic fully relativistic file (written once per process)."""
    global _DIRECTORY
    if _DIRECTORY is None:
        _DIRECTORY = tempfile.TemporaryDirectory()
    path = Path(_DIRECTORY.name) / "Xx.upf"
    if not path.exists():
        path.write_text(_upf_text(spin_orbit=True, element="Xx", j_split=0.4), encoding="utf-8")
    return path


def system(**flags):
    """A prepared cell of one ``Xx`` atom (the preparation is made once per process)."""
    criterion = flags.pop("criterion", 2.0e-3)
    problem = SinglePointInput(
        atoms=[Atom("Xx", [BOX / 2] * 3)],
        pseudopotentials={
            "Xx": SpeciesPotential(
                upf_path(), -1, pseudopotential_format="upf", read_valence_density=True, spin_orbit=True
            )
        },
        grid=PeriodicGridSettings(spacing=0.6, expansion_order=6),
        periodic_cell=PeriodicCell(lattice_vectors=BOX * np.eye(3)),
        scf=SCFSettings(
            max_iterations=80, number_of_states=16, convergence_criterion=criterion, xc_functional="pbe", **flags
        ),
        hartree=HartreeSettings(multipole_order=4),
        eigensolver=EigensolverSettings(method="chebff", tolerance=1.0e-6),
    )
    base = _PREPARED.get("fr")
    if base is None:
        base = _PREPARED["fr"] = prepare_periodic_single_point(problem)
    return dataclasses.replace(base, input=problem)


#: name -> (driver, SCF flags), as ``test_kpoint_parallel.DRIVERS`` without the PARSEC-form flag
DRIVERS = {"soc_fr": (run_self_consistent_soc_kpoints, dict(self_consistent_spin_orbit=True))}
