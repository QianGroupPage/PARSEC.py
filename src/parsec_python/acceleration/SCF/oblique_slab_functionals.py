"""Hybrids and meta-GGAs of oblique cells, slabs and wires in the Gamma-point sectors.

The sectors of a bulk cell whose lattice vectors are not along the Cartesian axes (``PARSEC_OBLIQUE_SECTORS``: the
frame of its grid indices, :mod:`..Symmetry.oblique_frame`) and of a wire or slab of the Fortran-derived routines
(``PARSEC_SLAB_WIRE_SECTORS``, :mod:`..Symmetry.axis_reflection`) took, until 2026-11-28, an unpolarized native LDA or
GGA alone (``driver._oblique_sector_refusal``, ``driver._wire_slab_sector_refusal``).  Two switches admit the
functionals that read the orbitals, each read in every run of the accelerated driver (an unknown value is an error
before the SCF):

``PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS``
    an unpolarized native hybrid (PBE0, HSE, HF, B3LYP and the others of the device Fock loop; a libxc hybrid keeps
    the refusal of libxc, :func:`functional_refusal`) of an oblique bulk
    cell or a slab at the Gamma point in one process, on the route of the orthorhombic Gamma hybrids
    (``PARSEC_GAMMA_HYBRID_SECTORS=auto``, :mod:`.gamma_hybrid_route`): the orbitals in the real sectors of the
    abelian group of the cell (a hybrid of a cell keeps no weighted sectors, ``driver._orbital_group_refusal``), the
    exchange of the device Fock loop from their orbitals in the coset form of the half-cell translations the sectors
    carry (``Hamiltonian/exchange_translations.py``: the half translations of the box of the grid indices, which an
    oblique cell's frame shares) or unfolded to the full grid of the cell, the slab's included, whose pair densities
    the cuFFT pair solver of the cell solves on its box (padded along the open axis of a slab), folded back to every
    sector.  The floor of that route applies (``gamma_hybrid_route.sector_basis_reached``, 2^24 grid points x
    states), and for a slab the rule of its sectors (``driver._wire_slab_sector_shortfall``).  A wire has no
    exchange kernel (``Hartree/exchange_kernel.py``), so its hybrid keeps the refusal.
``PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS``
    a meta-GGA (native SCAN or a libxc ``mgga_`` functional, which needs ``PARSEC_GAMMA_LIBXC_SECTORS`` as for a
    bulk orthorhombic cell) of an oblique bulk cell, a slab or a wire at the Gamma point in one process, on the route
    of the Gamma meta-GGAs (``PARSEC_GAMMA_META_GGA_SECTORS``, :mod:`.gamma_features`, its floor): ``tau`` of the
    sector orbitals and the term ``-div(vtau grad)`` as the derivatives between the sectors
    (``Hamiltonian/meta_gga_device.py``), whose directions and the vector fields at the orbit representatives turn
    with the Cartesian operations ``S W S^-1`` of the frame of an oblique cell while its rows move with ``W``.  A wire
    or slab takes, in place of the floor of the meta-GGA (under the ``auto`` values of ``PARSEC_PERIODIC_SECTOR_FLOOR``
    and ``PARSEC_GAMMA_META_GGA_FLOOR``), the rule of its sectors with solved sectors of
    :data:`META_GGA_WIRE_SLAB_SECTOR_ENTRIES` grid points x states or more (:func:`wire_slab_sector_entries`).

``auto`` (the default) takes them; ``off`` keeps every such cell on the full grid of one device, as before.  The
other refusals stay: spin, TS, LDA+U, libxc LDA or GGA, ``Symmetrize_Charge_Density`` of a wire or slab, several
MPI ranks, and the Fortran-derived routines' general grid of an oblique bulk cell, whose hybrid and meta-GGA run on
the reference solver (``SCF/periodic_routes.general_grid_reference_only``).

Nothing here prints or opens files.
"""

from __future__ import annotations

import os

HYBRID_SWITCH = "PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS"
META_GGA_SWITCH = "PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS"
#: The default of each switch.
DEFAULTS = {HYBRID_SWITCH: "auto", META_GGA_SWITCH: "auto"}

#: The refusal of a hybrid, as the routes gave it before the switch.
HYBRID_REASON = "a hybrid functional"


def oblique_slab_setting(name: str) -> str:
    """The value of ``name`` (one of :data:`DEFAULTS`): ``auto`` or ``off`` (``0``, ``false``, ``no`` mean ``off``)."""

    if name not in DEFAULTS:
        raise KeyError(name)
    default = DEFAULTS[name]
    value = os.environ.get(name, default).strip().lower() or default
    if value in {"0", "false", "no"}:
        value = "off"
    if value not in ("auto", "off"):
        raise ValueError(f"{name} must be auto or off, not {value!r}")
    return value


def oblique_slab_settings() -> dict[str, str]:
    """Both switches, read (and checked) at once."""

    return {name: oblique_slab_setting(name) for name in DEFAULTS}


def _periodicity(problem) -> int:
    return int(getattr(getattr(problem, "grid", None), "periodicity", 3))


def _general_grid_cell(problem) -> bool:
    """A bulk cell of the Fortran-derived routines, whose oblique or unequal-step grid is Fortran's general grid (its
    hybrid and meta-GGA run on the reference solver from the command line; the sectors do not take them)."""

    return _periodicity(problem) == 3 and bool(getattr(getattr(problem, "grid", None), "fortran_routines", False))


def hybrid_refusal(problem, *, features: bool, hybrid_sectors: bool) -> str | None:
    """The refusal of a hybrid by the sectors of an oblique cell or a wire or slab, or ``None`` (also for no hybrid).

    ``features``: the caller runs one process; ``hybrid_sectors``: it solves the unpolarized hybrid of a cell in the
    real sectors of the Gamma route (``driver._gamma_hybrid_in_sectors``: ``PARSEC_GAMMA_HYBRID_SECTORS=auto`` and the
    floor of that route).  A meta-GGA hybrid, a wire, a cell on Fortran's general grid and
    ``PARSEC_OBLIQUE_SLAB_HYBRID_SECTORS=off`` keep the refusal of before.
    """

    scf = getattr(problem, "scf", None)
    if not bool(getattr(scf, "is_hybrid", False)):
        return None
    if not (features and hybrid_sectors) or oblique_slab_setting(HYBRID_SWITCH) == "off":
        return HYBRID_REASON
    if bool(getattr(scf, "is_meta_gga", False)) or _periodicity(problem) == 1 or _general_grid_cell(problem):
        return HYBRID_REASON
    return None


def functional_refusal(problem, *, features: bool) -> str | None:
    """The refusal of a meta-GGA or libxc functional by the sectors of an oblique cell or a wire or slab, or ``None``.

    A meta-GGA (native or of libxc) under ``PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS=auto`` takes the switches and floors
    of the Gamma meta-GGAs in one process (``features``,
    :func:`.gamma_features.meta_gga_or_libxc_refusal`); every other functional of libxc, every functional on
    Fortran's general grid and every functional under ``off`` keep the refusal of before.
    """

    from .gamma_features import meta_gga_or_libxc_refusal

    scf = getattr(problem, "scf", None)
    if (
        bool(getattr(scf, "is_meta_gga", False))
        and oblique_slab_setting(META_GGA_SWITCH) == "auto"
        and not _general_grid_cell(problem)
    ):
        return meta_gga_or_libxc_refusal(problem, features=features, meta_floor=not _wire_slab_rule(problem))
    return meta_gga_or_libxc_refusal(problem, features=False)


def _wire_slab_rule(problem) -> bool:
    """A wire or slab whose sectors the rule of ``driver._wire_slab_sector_shortfall`` judges in place of the floor of
    the Gamma meta-GGAs: ``PARSEC_PERIODIC_SECTOR_FLOOR=auto`` and ``PARSEC_GAMMA_META_GGA_FLOOR=auto`` (an integer or
    ``former`` of that floor, or an integer or ``off`` of the first, apply as to a bulk cell)."""

    if _periodicity(problem) not in (1, 2):
        return False

    def raw(name: str) -> str:
        return os.environ.get(name, "auto").strip().lower() or "auto"

    return raw("PARSEC_PERIODIC_SECTOR_FLOOR") == "auto" and raw("PARSEC_GAMMA_META_GGA_FLOOR") == "auto"


#: The grid points of the cylinder or slab times states that a solved sector of a wire or slab with a meta-GGA holds at
#: least under ``PARSEC_PERIODIC_SECTOR_FLOOR=auto`` (``driver._wire_slab_sector_shortfall``, three sectors or more),
#: in place of the 2.5e6 of a native LDA or GGA (``driver.WIRE_SLAB_SECTOR_ENTRIES``): a step of the full grid costs
#: more with the meta-GGA (its host functional and the orbital term), so smaller sectors repay their fixed cost.
#: SCAN, one A100, first runs, the full grid -> the sectors (every floor off) against the entries of a solved sector:
#: graphene slabs 3x2 (0.36e6, 16 sectors) 16.0 -> 19.9 s, 4x2 (0.31e6, 32) 19.8 -> 27.8 s, 6x2 (0.68e6, 32) 31.1 ->
#: 32.5 s, 5x2 (0.96e6, 16) 24.6 -> 25.0 s, hexagonal 4x4 (0.93e6, 12) 23.1 -> 22.6 s, 4x4 (1.20e6, 32) 46.1 -> 38.8 s,
#: 4x3 (1.39e6, 16) 39.7 -> 30.6 s, hexagonal h-BN 4x4 (2.0e6, 6) 30.4 -> 25.5 s, a 18-atom graphene ribbon wire
#: (1.25e6, 8) 41.0 -> 36.2 s.
META_GGA_WIRE_SLAB_SECTOR_ENTRIES = 1_200_000


def wire_slab_sector_entries(problem, default: int) -> int:
    """The entries a solved sector of the wire or slab ``problem`` needs: ``default`` (the rule of a native LDA or
    GGA), :data:`META_GGA_WIRE_SLAB_SECTOR_ENTRIES` for a meta-GGA under ``PARSEC_OBLIQUE_SLAB_META_GGA_SECTORS=auto``
    (``off`` keeps it on the full grid at every size)."""

    scf = getattr(problem, "scf", None)
    if bool(getattr(scf, "is_meta_gga", False)) and oblique_slab_setting(META_GGA_SWITCH) == "auto":
        return min(int(default), META_GGA_WIRE_SLAB_SECTOR_ENTRIES)
    return int(default)


__all__ = [
    "DEFAULTS",
    "HYBRID_REASON",
    "HYBRID_SWITCH",
    "META_GGA_SWITCH",
    "META_GGA_WIRE_SLAB_SECTOR_ENTRIES",
    "functional_refusal",
    "hybrid_refusal",
    "oblique_slab_setting",
    "oblique_slab_settings",
    "wire_slab_sector_entries",
]
