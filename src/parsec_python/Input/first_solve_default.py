"""``PARSEC_DEFAULT_FIRST_SOLVE``: the first solve of an input that names no ``Eigensolver``.

The earlier PARSEC (1.4) starts the SCF of an input without an ``Eigensolver`` line with CHEBDAV, the
Chebyshev-Davidson solver of Zhou and Saad that converges every requested state to ``Diag_Tolerance`` before the
first density is formed, and so did this package.  PARSEC 1.5 changed that default to CHEBFF
(``usrinputfile.F90:2167``, ``esdf_string('eigensolver', 'chebff')``), which filters the first subspace with
``FF_MaxIter`` Chebyshev cycles (default 3) and leaves the rest of the convergence to the SUBSPACE filters of the
following SCF steps.  An input that writes ``Eigensolver`` keeps it; this switch decides only for an input that does
not.

Values:

* ``auto`` (the default): CHEBDAV, and CHEBFF from the pseudo-atomic start in place of CHEBDAV in a first solve of the
  accelerated driver that the start of ``PARSEC_ATOMIC_START`` fills (its gate: a closed shell without spin, a basis
  on one device of one process, a sector of a first solve that reaches ``PARSEC_ATOMIC_START_MIN_SIZE``; the
  eigensolver operators decide it at the first solve, ``acceleration/Eigensolvers/eigval.py``).  From the atomic
  start CHEBFF reaches CHEBDAV's state in a fraction of its time; from random vectors it ends a metal's SCF at the
  criterion with its subspace further from the levels (sodium, copper and aluminium totals up to 6 mRy above), so
  every other first solve (random starts, open shells, spin, k-points, spinors, the MPI runner, the CPU) keeps
  CHEBDAV, bit for bit.  The translation keeps ``Eigensolver: chebdav`` with ``atomic_first_solve``
  (:class:`parsec_python.models.EigensolverSettings`).
* ``on`` (``chebff``): CHEBFF for every such input (``FF_MaxIter`` 3), as PARSEC 1.5.
* ``off`` (``chebdav``): CHEBDAV for every such input, as PARSEC 1.4 and this package before; also under
  ``PARSEC_FORTRAN_NUMERICS=on``, whose comparisons are with the outputs of PARSEC 1.4_DEV that the examples hold (the
  Si28H36 reference ran Chebyshev-Davidson).

A cluster with self-consistent spin-orbit coupling takes CHEBFF under every value: its spinor loop
(``SCF/self_consistent_soc.py``) runs no other first solve.  An unknown value is an error when the input is read.
"""

from __future__ import annotations

DEFAULT_FIRST_SOLVE_SWITCH = "PARSEC_DEFAULT_FIRST_SOLVE"
DEFAULT_FIRST_SOLVE_DEFAULT = "auto"
_ALIASES = {"off": "off", "chebdav": "off", "on": "on", "chebff": "on", "auto": "auto"}
#: ``Boundary_Conditions`` labels and their periodicity (``usrinputfile.F90:392-411``).
_BOUNDARY_PERIODICITY = {
    "cluster": 0, "0d": 0, "wire": 1, "tube": 1, "1d": 1, "slab": 2, "2d": 2, "bulk": 3, "3d": 3, "pbc": 3,
}
#: The ``FF_MaxIter`` of the CHEBFF that runs from the atomic start in place of CHEBDAV under ``auto`` (PARSEC 1.5's
#: default; the cycles of such a solve are those of ``PARSEC_ATOMIC_START_CYCLES``, at most this many).
ATOMIC_FIRST_SOLVE_CYCLES = 3


def default_first_solve_setting() -> str:
    """``PARSEC_DEFAULT_FIRST_SOLVE``: ``auto``, ``on`` or ``off`` (``chebff`` and ``chebdav`` are read as ``on`` and
    ``off``).

    Read through :func:`parsec_python.fortran_numerics.switch_value`, so ``PARSEC_FORTRAN_NUMERICS=on`` gives ``off``
    unless the switch itself is set.  An unknown value is an error.
    """

    from parsec_python.fortran_numerics import switch_value

    value = switch_value(DEFAULT_FIRST_SOLVE_SWITCH, DEFAULT_FIRST_SOLVE_DEFAULT) or DEFAULT_FIRST_SOLVE_DEFAULT
    if value not in _ALIASES:
        raise ValueError(
            f"{DEFAULT_FIRST_SOLVE_SWITCH} must be auto, on, off, chebff or chebdav, not {value!r}"
        )
    return _ALIASES[value]


def default_first_solve(*, spin_orbit_cluster: bool = False) -> tuple[str, bool]:
    """The ``Eigensolver`` of an input that names none and whether its first solves take CHEBFF from the atomic start
    where it fills them (``atomic_first_solve``): ``("chebdav", True)`` under ``auto``, ``("chebff", False)`` under
    ``on``, ``("chebdav", False)`` under ``off``.

    ``spin_orbit_cluster`` says that the input is a cluster with self-consistent spin-orbit coupling
    (``SO_from_scratch`` or ``SCF_SO``), which takes ``("chebff", False)`` under every value.  The setting is read (and
    checked) in any case."""

    value = default_first_solve_setting()
    if spin_orbit_cluster or value == "on":
        return "chebff", False
    return "chebdav", value == "auto"


def default_eigensolver(*, spin_orbit_cluster: bool = False) -> str:
    """The method of :func:`default_first_solve`."""

    return default_first_solve(spin_orbit_cluster=spin_orbit_cluster)[0]


def _truth(text) -> bool:
    words = str(text).split()
    return bool(words) and words[0].strip().lower().strip(".") in ("true", "t", "yes", "y", "1", "on")


def raw_input_eigensolver(items) -> str:
    """The first-solve method of an input from its raw items (``parsec_input._read_items``: objects with ``key`` and
    ``value``), read before the input is parsed (the MPI runner before MPI starts): the first word of its last
    ``Eigensolver`` line, lower case, else :func:`default_eigensolver` (its ``Boundary_Conditions``, a cluster without
    one, and its spin-orbit labels decide the cluster with spin-orbit coupling)."""

    values: dict[str, list] = {}
    for item in items:
        values.setdefault(str(item.key), []).append(item.value)
    named = [str(value) for value in values.get("eigensolver", [])]
    if named and named[-1].split():
        return named[-1].split()[0].strip().lower()
    boundary = str(values.get("boundary_conditions", ["cluster"])[0]).split()
    label = boundary[0].strip().lower().replace(".", "").replace("-", "") if boundary else "cluster"
    cluster = _BOUNDARY_PERIODICITY.get(label, 0) == 0
    spin_orbit = any(_truth(value) for key in ("so_from_scratch", "scf_so") for value in values.get(key, []))
    return default_eigensolver(spin_orbit_cluster=spin_orbit and cluster)


__all__ = [
    "ATOMIC_FIRST_SOLVE_CYCLES",
    "DEFAULT_FIRST_SOLVE_DEFAULT",
    "DEFAULT_FIRST_SOLVE_SWITCH",
    "default_eigensolver",
    "default_first_solve",
    "default_first_solve_setting",
    "raw_input_eigensolver",
]
