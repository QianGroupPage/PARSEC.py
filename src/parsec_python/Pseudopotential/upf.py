"""Norm-conserving pseudopotentials of the Unified Pseudopotential Format (UPF v2), scalar or fully relativistic.

A UPF file of a norm-conserving potential (``pseudo_type`` ``NC`` or ``SL``) holds a local potential ``V_loc(r)`` and
separable projectors ``beta_i(r)`` with a coefficient matrix ``D_ij`` (Ry) that couples projectors of the same ``l``
(and, for a fully relativistic file, the same ``j``): the tables of ONCVPSP (Hamann, Phys. Rev. B 88, 085117 (2013))
and of the PseudoDojo (van Setten et al., Comput. Phys. Commun. 226, 39 (2018)) have two projectors per channel, which
the PARSEC formats (one Kleinman-Bylander projector per channel, made from a semilocal ``V_l``) cannot hold.  The
nonlocal operator of the file is

``V_NL = sum_lm sum_ij |beta_i Y_lm> D_ij <beta_j Y_lm|``                                    (scalar file)

``V_NL = sum_lm sum_ij |beta_i Y_lm> D_ij P_j(i) <beta_j Y_lm|``                            (fully relativistic file)

with ``P_(l+1/2) = (l + 1 + L.sigma)/(2l + 1)`` and ``P_(l-1/2) = (l - L.sigma)/(2l + 1)`` the projectors onto the
total angular momentum ``j`` of a projector (``PP_SPIN_ORB``, ``jjj``), as Quantum ESPRESSO applies them (Dal Corso and
Mosca Conte, Phys. Rev. B 71, 115106 (2005)).  The reader diagonalizes each block of ``D`` (a table of ONCVPSP is
diagonal already) and gives every projector the table ``sqrt|D| beta(r)`` with the sign of ``D``, the convention of the
Kleinman-Bylander projectors of PARSEC (:meth:`~.potre.ParsecPseudopotential.radial_projector`).

The spin-orbit operator of PARSEC (``pls.F90``, :mod:`parsec_python.Eigensolvers.perturbative_soc`) takes, for one pair
of projectors ``chi_+`` (``j = l + 1/2``) and ``chi_-`` (``j = l - 1/2``) of one sign ``s``, the scalar projector
``v_ion = [(l + 1) chi_+ + l chi_-]/(2l + 1)`` and the spin-orbit projector ``v_so = 2 (chi_+ - chi_-)/(2l + 1)``:

``s [|v_ion><v_ion| + l(l+1)/4 |v_so><v_so| + (|v_ion><v_so| + |v_so><v_ion| - |v_so><v_so|/2) L.S]``

is ``s [|chi_+> P_(l+1/2) <chi_+| + |chi_-> P_(l-1/2) <chi_-|]`` exactly, for any two radial functions (one of them
may be zero).  So with the spin-orbit coupling of the species on (``SO_PSP``) the reader pairs the n-th projector of
``j = l - 1/2`` with the n-th of ``j = l + 1/2`` where their signs agree (else each takes a pair of its own with a zero
partner), gives the Kleinman-Bylander operator the ``v_ion`` of every pair (and the projectors of ``l = 0``), and the
spin-orbit operator the pairs, one set of eight columns (``l = 1, 2``) per pair index
(:meth:`UpfPseudopotential.spin_orbit_pair_sets`): the whole operator is the file's.  Without ``SO_PSP`` a fully
relativistic file gives the scalar operator ``sum_i D_i c_j(i) |beta_i><beta_i|`` with ``c_(l+1/2) = (l + 1)/(2l + 1)``
and ``c_(l-1/2) = l/(2l + 1)``: the average over the two spin directions of its operator (its ``L.sigma`` part
dropped), the scalar-relativistic limit of the file.

The radial tables are interpolated (cubic splines of the file's values; ``r beta`` and the reduced wavefunctions ``u``
of ``PP_CHI`` through the origin) onto the logarithmic mesh ``r_k = a (exp(b k) - 1)`` of the PARSEC tables
(:data:`MESH_A`, :data:`MESH_B`) out to :data:`TABLE_RADIUS`: every consumer of a PARSEC table (the local potential and
its slope on every route, the densities, the cubic splines of ``Cubic_Spline``) reads them unchanged.  A projector is
zero beyond its ``cutoff_radius``.  The atomic valence density is the file's (``PP_RHOATOM``; the species reads it as
``Read_VCD`` does), the core density of the nonlinear core correction ``PP_NLCC``.  The reduced radial functions of
the channels (:attr:`~.potre.ParsecPseudopotential.radial_wavefunctions`, for the pseudo-atomic start and the d
orbitals of LDA+U) are the ``PP_CHI`` of the highest principal quantum number of each ``l`` (of a fully relativistic
file the ``(2j + 1)``-weighted average of the two ``j``).

Not read: ultrasoft and PAW files, UPF v1 (the text format before 2010), files with projectors beyond ``l = 2`` (the
spin-orbit operator of PARSEC holds ``l = 1, 2``, and the local potential takes the channel ``l_max + 1``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline

from .potre import ParsecPseudopotential, SeparableChannel

#: Radius (bohr) at which the tables end: beyond it the local potential is ``-2 Z/r`` and the densities are zero, as in
#: the radial integrals of Quantum ESPRESSO (``rcut = 10`` bohr).  The local potentials of ONCVPSP are ``-2 Z/r`` there
#: to the noise of their generation (``r V_loc + 2 Z`` within 1e-4 from 2 bohr on for the Fe table of the PseudoDojo).
TABLE_RADIUS = 10.0
#: ``a`` and ``b`` of the logarithmic mesh ``r_k = a (exp(b k) - 1)`` the tables are interpolated onto: the first
#: radius 5e-7 bohr, the step 0.005 r (0.01 bohr at 2 bohr, the step of the linear meshes of ONCVPSP), 2303 radii to 10
#: bohr.
MESH_A = 1.0e-4
MESH_B = 0.005
#: Relative size of an off-diagonal ``D_ij`` below which a block counts as diagonal (and keeps the file's projectors).
DIAGONAL_TOLERANCE = 1.0e-12
#: The split of the local potential of a UPF file (:func:`_local_tail_split`).  Where the outer half of the table is
#: ``-2 Z/r`` to ``_SPLIT_NOISE_LIMIT x 2 Z`` the split is the Coulomb tail of the noise rule of
#: :func:`parsec_python.V_ion.ionic_potential.coulomb_tail_radius` (``|r V + 2 Z|`` within ten times its largest value
#: over the outer half, never below ``1e-10 x 2 Z``); a table whose outer half deviates more (the PseudoDojo Cu and Zn
#: tables rise to 3e-3 and 3e-4 over their last bohr, the light elements carry 6e-6 to 2e-5) splits after the last
#: sample of its inner half with ``|r V + 2 Z| > _SPLIT_FALLBACK x 2 Z``.
_SPLIT_NOISE_FACTOR = 10.0
_SPLIT_PRECISION = 1.0e-10
_SPLIT_NOISE_LIMIT = 1.0e-6
_SPLIT_FALLBACK = 1.0e-5
#: Samples of the logarithmic mesh that a split keeps below the end of the table, so that the spline of the local
#: potential hands over to ``-2 Z/r`` (``SPLINE_COULOMB_TAIL_ADVANCE`` samples past the split) inside its table.
_SPLIT_MARGIN = 16

_TRUE = {"t", "true", ".true.", "1", "yes"}


@dataclass(frozen=True)
class UpfHeader:
    """What the input reader needs of a UPF file before the run: ``PP_HEADER``."""

    element: str
    pseudo_type: str
    relativistic: str
    has_so: bool
    core_correction: bool
    functional: str
    z_valence: float
    l_max: int
    version: str

    @property
    def fully_relativistic(self) -> bool:
        return self.has_so or self.relativistic == "full"

    @property
    def local_channel(self) -> int:
        """The channel that holds the local potential: ``l_max + 1``, an ``l`` without projectors (``Local_Component``
        of the species)."""

        return self.l_max + 1


@dataclass(frozen=True)
class UpfProjector:
    """One projector of a UPF file after the diagonalization of its block of ``D``: ``beta(r)`` (not ``r beta``) at the
    radii of the potential, its coefficient ``D`` (Ry), ``l`` and, for a fully relativistic file, ``j``."""

    angular_momentum: int
    total_angular_momentum: float | None
    coefficient: float
    table: np.ndarray
    cutoff: float

    @property
    def scaled(self) -> np.ndarray:
        """``sqrt|D| beta(r)``: the projector in the convention of PARSEC (its sign is that of ``D``)."""

        return np.sqrt(abs(self.coefficient)) * self.table

    @property
    def sign(self) -> float:
        return float(np.sign(self.coefficient))


@dataclass(frozen=True)
class SpinOrbitPair:
    """Two projectors ``chi_+`` (``j = l + 1/2``) and ``chi_-`` (``j = l - 1/2``) of one sign (either may be zero)."""

    angular_momentum: int
    plus: np.ndarray
    minus: np.ndarray
    sign: float

    @property
    def ion(self) -> np.ndarray:
        """``v_ion = [(l + 1) chi_+ + l chi_-]/(2l + 1)``."""

        l = self.angular_momentum
        return ((l + 1) * self.plus + l * self.minus) / (2 * l + 1)

    @property
    def spin_orbit(self) -> np.ndarray:
        """``v_so = 2 (chi_+ - chi_-)/(2l + 1)``."""

        l = self.angular_momentum
        return 2.0 * (self.plus - self.minus) / (2 * l + 1)


@dataclass(frozen=True)
class UpfPseudopotential(ParsecPseudopotential):
    """A UPF table with the attributes of a PARSEC table (:class:`~.potre.ParsecPseudopotential`) and its own
    projectors (:meth:`separable_channels`, :meth:`spin_orbit_pair_sets`).

    ``upf_projectors`` are the projectors of the file, ``fully_relativistic`` whether they carry ``j``, and
    ``spin_orbit_requested`` the ``SO_PSP`` of the species, which decides the scalar channels (the module text).
    :meth:`radial_projector` and :meth:`spin_orbit_projectors` (one projector per channel) are refused."""

    upf_projectors: tuple[UpfProjector, ...] = ()
    fully_relativistic: bool = False
    spin_orbit_requested: bool = False
    upf_version: str = ""
    #: The local potential beyond its split (:func:`_local_tail_split`), which the table of :attr:`channel_potentials`
    #: leaves out (``-2 Z/r`` there): ``r V + 2 Z`` of the file at its own radii from the split to ``r(msh)`` (zero
    #: below the split), with Simpson weights times ``dr/di`` (``PP_RAB``) over ``1 ... msh`` as Quantum ESPRESSO
    #: integrates the table (``rcut = 10`` bohr), and the split radius (bohr).  A 3-D periodic cell adds its periodic
    #: sum in reciprocal space (:mod:`parsec_python.V_ion.upf_tail`); ``None`` for a table without one.
    local_tail_radii: np.ndarray | None = None
    local_tail_values: np.ndarray | None = None
    local_tail_weights: np.ndarray | None = None
    local_tail_split: float | None = None

    @property
    def upf_support_radius(self) -> float:
        """The largest ``cutoff_radius`` of the projectors (bohr); the radius of the first sample for none."""

        return max((projector.cutoff for projector in self.upf_projectors), default=float(self.radii[0]))

    @property
    def projector_support_radius(self) -> float:
        """The first radius of the table at or beyond :attr:`upf_support_radius` (``rcore`` of ``nonloc.F90``), or the
        end of the projectors filtered by ``PARSEC_LOCAL_FILTER=all``; at most the second-to-last radius."""

        if self.filtered_projector_radius is not None:
            return float(min(self.filtered_projector_radius, self.interpolation_cutoff))
        index = int(np.searchsorted(self.radii, self.upf_support_radius * (1.0 - 1.0e-12), side="left"))
        index = min(index, self.radii.size - 2)
        return float(self.radii[index])

    @property
    def projector_tail_radius(self) -> float | None:
        # the projectors of the file end at their cutoff radii already (PARSEC_PROJECTOR_TAIL acts on V_l - V_local)
        return None

    @property
    def has_spin_orbit_channels(self) -> bool:
        return bool(self.fully_relativistic and any(p.angular_momentum > 0 for p in self.upf_projectors))

    def radial_projector(self, angular_momentum: int, local_l: int) -> tuple[np.ndarray, float]:
        raise ValueError(
            f"{self.source} is a UPF table with its own projectors (several per channel): its projectors are read by "
            "separable_channels, not radial_projector"
        )

    def spin_orbit_projectors(self, angular_momentum: int, local_l: int) -> tuple[np.ndarray, np.ndarray, float]:
        raise ValueError(
            f"{self.source} is a UPF table with its own projectors: its spin-orbit projectors are read by "
            "spin_orbit_pair_sets, not spin_orbit_projectors"
        )

    def _projector_arrays(self, slopes: bool = False) -> list:
        """``sqrt|D| beta(r)`` of every projector of the file, in its order: the table ``PARSEC_LOCAL_FILTER=all``
        filtered to the grid where it made one (key ``("projector", i)``).  With ``slopes`` the radial derivatives of the
        filtered tables, ``None`` for a projector the filter did not touch."""

        result = []
        for index, projector in enumerate(self.upf_projectors):
            key = ("projector", index)
            if slopes:
                value = self.filtered_projector_slopes.get(key)
                result.append(None if value is None else np.asarray(value, dtype=float))
            else:
                value = self.filtered_projectors.get(key)
                result.append(projector.scaled if value is None else np.asarray(value, dtype=float))
        return result

    def spin_orbit_pairs(self, arrays: list | None = None) -> tuple[SpinOrbitPair, ...]:
        """The pairs of the projectors of ``l > 0`` of a fully relativistic file (the module text), ``l`` ascending,
        then by pair index; their radial functions from ``arrays`` (one per projector, :meth:`_projector_arrays` by
        default: a linear filter of the projectors is the filter of the pairs)."""

        if not self.fully_relativistic:
            return ()
        arrays = self._projector_arrays() if arrays is None else arrays
        indexed = list(enumerate(self.upf_projectors))
        pairs: list[SpinOrbitPair] = []
        for angular_momentum in sorted({p.angular_momentum for p in self.upf_projectors if p.angular_momentum > 0}):
            plus = [(i, p) for i, p in indexed if p.angular_momentum == angular_momentum
                    and p.total_angular_momentum > angular_momentum]
            minus = [(i, p) for i, p in indexed if p.angular_momentum == angular_momentum
                     and p.total_angular_momentum < angular_momentum]
            zero = np.zeros_like(self.radii)
            for index in range(max(len(plus), len(minus))):
                first = plus[index] if index < len(plus) else None
                second = minus[index] if index < len(minus) else None
                if first is not None and second is not None and first[1].sign == second[1].sign:
                    pairs.append(SpinOrbitPair(angular_momentum, arrays[first[0]], arrays[second[0]], first[1].sign))
                    continue
                if first is not None:
                    pairs.append(SpinOrbitPair(angular_momentum, arrays[first[0]], zero, first[1].sign))
                if second is not None:
                    pairs.append(SpinOrbitPair(angular_momentum, zero, arrays[second[0]], second[1].sign))
        return tuple(pairs)

    def _scalar_tables(self, arrays: list) -> list[tuple[int, np.ndarray, float]]:
        """``(l, table, sign)`` of the scalar channels in column order (``l`` ascending, then by projector), from the
        radial functions ``arrays`` of the projectors (:meth:`_projector_arrays`)."""

        tables: list[tuple[int, np.ndarray, float]] = []
        relativistic_pairs = self.fully_relativistic and self.spin_orbit_requested
        pairs = self.spin_orbit_pairs(arrays) if relativistic_pairs else ()
        for angular_momentum in sorted({p.angular_momentum for p in self.upf_projectors}):
            if relativistic_pairs and angular_momentum > 0:
                tables.extend(
                    (angular_momentum, pair.ion, pair.sign) for pair in pairs if pair.angular_momentum == angular_momentum
                )
                continue
            for index, projector in enumerate(self.upf_projectors):
                if projector.angular_momentum != angular_momentum:
                    continue
                weight = 1.0
                if self.fully_relativistic and angular_momentum > 0:
                    # c_j of the average over the spin directions
                    if projector.total_angular_momentum > angular_momentum:
                        weight = (angular_momentum + 1.0) / (2 * angular_momentum + 1)
                    else:
                        weight = angular_momentum / (2.0 * angular_momentum + 1)
                tables.append((angular_momentum, np.sqrt(weight) * arrays[index], projector.sign))
        return tables

    def separable_channels(self, local_l: int) -> tuple[SeparableChannel, ...]:
        """The scalar channels of the file (the module text): key ``(l, n)``, label offset ``n (2l + 1)`` for the n-th
        projector of ``l``; made of the projectors ``PARSEC_LOCAL_FILTER=all`` filtered where the filter made them."""

        self.validate_local_channel(local_l)
        channels: list[SeparableChannel] = []
        counts: dict[int, int] = {}
        for angular_momentum, table, sign in self._scalar_tables(self._projector_arrays()):
            index = counts.get(angular_momentum, 0)
            counts[angular_momentum] = index + 1
            channels.append(
                SeparableChannel(
                    angular_momentum,
                    (angular_momentum, index),
                    index * (2 * angular_momentum + 1),
                    np.array(table, dtype=float),
                    float(sign),
                )
            )
        return tuple(channels)

    def filtered_channel_slopes(self, local_l: int) -> list[np.ndarray] | None:
        """The radial derivatives of the tables of :meth:`separable_channels` where the filter made every projector
        (the same combinations of the derivatives of the filtered projectors), else ``None``."""

        self.validate_local_channel(local_l)
        slopes = self._projector_arrays(slopes=True)
        if not slopes or any(value is None for value in slopes):
            return None
        return [table for _, table, _ in self._scalar_tables(slopes)]

    def spin_orbit_pair_sets(self, local_l: int) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, float]], ...]:
        """``{l: (v_ion, v_so, sign)}`` per pair index: the n-th set holds the n-th pair of ``l = 1`` and of ``l = 2``
        (where they have one).  Empty without the spin-orbit coupling of the species or for a scalar file."""

        self.validate_local_channel(local_l)
        if not (self.fully_relativistic and self.spin_orbit_requested):
            return ()
        by_l: dict[int, list[SpinOrbitPair]] = {}
        for pair in self.spin_orbit_pairs():
            if pair.angular_momentum not in (1, 2):
                raise ValueError(f"{self.source}: the spin-orbit operator holds l = 1 and 2, not l = {pair.angular_momentum}")
            by_l.setdefault(pair.angular_momentum, []).append(pair)
        count = max((len(pairs) for pairs in by_l.values()), default=0)
        return tuple(
            {
                angular_momentum: (pairs[index].ion, pairs[index].spin_orbit, pairs[index].sign)
                for angular_momentum, pairs in sorted(by_l.items())
                if index < len(pairs)
            }
            for index in range(count)
        )


def _boolean(value: str | None) -> bool:
    return str(value or "").strip().lower() in _TRUE


def _values(element: ET.Element | None, name: str, source: Path) -> np.ndarray:
    if element is None or element.text is None:
        raise ValueError(f"{source}: no {name}")
    tokens = element.text.replace("D", "E").replace("d", "e").split()
    try:
        values = np.asarray([float(token) for token in tokens], dtype=float)
    except ValueError as error:
        raise ValueError(f"{source}: {name} holds a value that is not a number ({error})") from error
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{source}: {name} holds a value that is not finite (nan or inf)")
    return values


def _parse(source: Path) -> ET.Element:
    text = source.read_text(encoding="utf-8", errors="replace")
    # a byte-order mark and an XML declaration may come first
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("\ufeff"), count=1)
    if not text.lstrip().startswith("<UPF"):
        raise ValueError(
            f"{source} is not a UPF v2 file (it does not begin with <UPF version=...>): the older text format of UPF v1 "
            "is not read"
        )
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError(f"{source}: a UPF file declares no document type or entities")
    try:
        return ET.fromstring(text)
    except ET.ParseError:
        # the human-readable PP_INFO of some generators holds characters XML does not allow there
        stripped = re.sub(r"<PP_INFO>.*?</PP_INFO>", "", text, flags=re.S)
        try:
            return ET.fromstring(stripped)
        except ET.ParseError as error:
            raise ValueError(f"{source} is not a well-formed UPF v2 file: {error}") from error


def _header(root: ET.Element, source: Path) -> UpfHeader:
    header = root.find("PP_HEADER")
    if header is None:
        raise ValueError(f"{source}: no PP_HEADER")
    attributes = {key.lower(): value.strip() for key, value in header.attrib.items()}
    if _boolean(attributes.get("is_ultrasoft")) or _boolean(attributes.get("is_paw")):
        raise ValueError(f"{source} is an ultrasoft or PAW potential; only norm-conserving UPF files are read")
    pseudo_type = attributes.get("pseudo_type", "").upper()
    if pseudo_type not in ("NC", "SL"):
        raise ValueError(f"{source}: pseudo_type {pseudo_type!r}; only norm-conserving (NC, SL) UPF files are read")
    if _boolean(attributes.get("is_coulomb")):
        raise ValueError(f"{source} is a bare Coulomb potential")
    try:
        z_valence = float(attributes["z_valence"])
        l_max = int(float(attributes.get("l_max", "-1")))
    except (KeyError, ValueError) as error:
        raise ValueError(f"{source}: PP_HEADER needs z_valence and l_max ({error})") from error
    return UpfHeader(
        element=attributes.get("element", "").strip().capitalize(),
        pseudo_type=pseudo_type,
        relativistic=attributes.get("relativistic", "").lower(),
        has_so=_boolean(attributes.get("has_so")),
        core_correction=_boolean(attributes.get("core_correction")),
        functional=" ".join(attributes.get("functional", "").split()),
        z_valence=z_valence,
        l_max=l_max,
        version=root.attrib.get("version", "").strip(),
    )


def read_upf_header(path: str | Path) -> UpfHeader:
    """``PP_HEADER`` of a norm-conserving UPF v2 file (the input reader takes the local channel from it)."""

    source = Path(path)
    header = _header(_parse(source), source)
    if header.local_channel > 3:
        raise ValueError(
            f"{source} has projectors up to l = {header.l_max}: a UPF table is read with projectors up to l = 2 (its "
            "local potential takes the channel l_max + 1)"
        )
    return header


def upf_correlation_label(functional: str) -> str:
    """The correlation label of a PARSEC table for the ``functional`` of a UPF header: ``pb`` for PBE, ``ca`` for the
    LDA of Perdew and Zunger, else the functional in lower case (which the functional check warns about)."""

    words = [word.upper() for word in functional.replace("-", " ").split()]
    if words == ["PBE"] or words[:4] == ["SLA", "PW", "PBX", "PBC"] or words[:4] == ["SLA", "PW", "PBE", "PBE"]:
        return "pb"
    if words in (["PZ"], ["LDA"]) or words[:2] == ["SLA", "PZ"]:
        return "ca"
    return functional.strip().lower() or "unknown"


def _log_mesh(first: float, last: float) -> tuple[np.ndarray, float]:
    """The radii ``a (exp(b k) - 1)``, ``k = 1 ...``, from at least ``first`` to at most ``last``, and ``a``."""

    a = max(MESH_A, first / np.expm1(MESH_B))
    count = int(np.floor(np.log1p(last / a) / MESH_B))
    radii = a * np.expm1(MESH_B * np.arange(1, count + 1))
    if radii.size < 8:
        raise ValueError("the radial mesh of the UPF file is too short")
    return radii, a


def _spline(radii: np.ndarray, values: np.ndarray, target: np.ndarray) -> np.ndarray:
    return CubicSpline(radii, values, bc_type="not-a-knot", extrapolate=True)(target)


def _reduced_spline(radii: np.ndarray, values: np.ndarray, power: int, target: np.ndarray) -> np.ndarray:
    """A reduced radial function ``f = r^power g(r)`` (``r beta`` and ``u`` of a channel ``l``: ``power = l + 1``) at
    ``target``: the spline of the smooth ``g = f / r^power`` on the positive radii of the file times ``r^power``, so that
    ``f / r`` keeps its accuracy at the small radii of the logarithmic mesh (a spline of ``f`` divided by ``r`` loses it
    there: 4e-5 of the largest value at 5e-7 bohr for a linear mesh of 0.01 bohr)."""

    positive = radii > 0.0
    smooth = values[positive] / radii[positive] ** power
    return _spline(radii[positive], smooth, target) * target**power


def _diagonalized(
    betas: list[np.ndarray],
    coefficients: np.ndarray,
    groups: list[tuple[int, float | None]],
    cutoffs: list[float],
    source: Path,
) -> list[tuple[int, float | None, float, np.ndarray, int]]:
    """``(l, j, D, beta, member)`` of every projector after the diagonalization of each ``(l, j)`` block of ``D``;
    ``member`` is the index of the file's projector whose cutoff it takes (that of the largest ``cutoffs`` of the
    block where it is mixed)."""

    count = len(betas)
    scale = float(np.max(np.abs(coefficients))) if coefficients.size else 0.0
    for first in range(count):
        for second in range(count):
            if first != second and groups[first] != groups[second] and abs(coefficients[first, second]) > (
                DIAGONAL_TOLERANCE * max(scale, 1.0)
            ):
                raise ValueError(f"{source}: PP_DIJ couples projectors of different l or j")
    result: list[tuple[int, float | None, float, np.ndarray, int]] = []
    seen: list[tuple[int, float | None]] = []
    for group in groups:
        if group in seen:
            continue
        seen.append(group)
        members = [index for index in range(count) if groups[index] == group]
        block = coefficients[np.ix_(members, members)]
        off = block - np.diag(np.diag(block))
        if np.max(np.abs(off), initial=0.0) <= DIAGONAL_TOLERANCE * max(scale, 1.0):
            for index in members:
                result.append((group[0], group[1], float(coefficients[index, index]), betas[index], index))
            continue
        values, vectors = np.linalg.eigh(0.5 * (block + block.T))
        stacked = np.stack([betas[index] for index in members])
        # the projectors of a mixed block reach as far as its furthest member
        furthest = max(members, key=lambda index: cutoffs[index])
        for column in range(len(members)):
            mixed = vectors[:, column] @ stacked
            result.append((group[0], group[1], float(values[column]), mixed, furthest))
    return result


def _local_tail_split(radii: np.ndarray, local_potential: np.ndarray, charge: float) -> float:
    """The radius (a sample of ``radii``) from which the table of a UPF file is taken as ``-2 Z/r``; the rest of the
    file's local potential out to ``rcut = 10`` bohr is the tail (:attr:`UpfPseudopotential.local_tail_values`).

    ONCVPSP writes ``r V_loc`` with a noise of 1e-6 to 3e-3 out to the end of its table (the PseudoDojo files), which
    Quantum ESPRESSO keeps out to ``rcut`` and ABINIT out to the end of the file.  A real-space sum of that noise over
    the periodic images would reach 10 bohr around every atom (and the clamped end of the spline of the table); the
    split leaves the table to the radius where it differs from ``-2 Z/r`` by more than the noise (the noise rule of
    :func:`parsec_python.V_ion.ionic_potential.coulomb_tail_radius`, 1.7 to 3.2 bohr for the PseudoDojo Fe, Co, Ni,
    Ga and As tables) and the noise beyond it to a sum in reciprocal space.  A table whose outer half deviates by more
    than ``1e-6 x 2 Z`` (30 of the 120 PseudoDojo v0.4 standard files: Cu 2.9e-3 and Zn 2.8e-4 over their last bohr,
    the light elements H to F, Al and Cl 6e-6 to 2e-5) splits after the last sample of its inner half with
    ``|r V + 2 Z| > 1e-5 x 2 Z`` (Cu 1.76, Zn 1.85 bohr).  Never later than :data:`_SPLIT_MARGIN` samples before the
    end of the table.  Before 2026-12-02 such a table had no Coulomb onset and the periodic sums evaluated its cubic
    spline out to ``rs(ns-1)`` in every image (fcc Cu -205, diamond -12.9 meV/atom against Quantum ESPRESSO)."""

    two_z = 2.0 * float(charge)
    scale = max(two_z, 1.0)
    deviation = np.abs(radii * np.asarray(local_potential, dtype=float) + two_z)
    latest = radii.size - 1 - _SPLIT_MARGIN
    outer = radii >= 0.5 * radii[-1]
    floor = float(np.max(deviation[outer], initial=0.0))
    following = None
    if floor <= _SPLIT_NOISE_LIMIT * scale:
        tolerance = max(_SPLIT_NOISE_FACTOR * floor, _SPLIT_PRECISION * scale)
        significant = np.flatnonzero(deviation > tolerance)
        following = int(significant[-1]) + 1 if significant.size else 0
        if following >= radii.size - 1:
            following = None
    if following is None:
        significant = np.flatnonzero((deviation > _SPLIT_FALLBACK * scale) & ~outer)
        following = int(significant[-1]) + 1 if significant.size else 0
    return float(radii[max(0, min(following, latest))])


def _qe_tail_mesh(upf_radii: np.ndarray, upf_rab: np.ndarray | None) -> tuple[int, np.ndarray]:
    """``(msh, w)``: the radii ``1 ... msh`` of the file that Quantum ESPRESSO integrates (``msh`` the first with
    ``r > rcut = 10`` bohr, made odd by ``2 ((msh + 1)/2) - 1``; ``upflib/read_pseudo.f90``) and the weights of its
    ``simpson`` there (``rab/3``, ``4 rab/3``, ``2 rab/3``, ..., ``rab/3``)."""

    count = upf_radii.size
    beyond = np.flatnonzero(upf_radii > TABLE_RADIUS)
    msh = int(beyond[0]) + 1 if beyond.size else count  # 1-based, as QE's loop leaves it
    msh = 2 * ((msh + 1) // 2) - 1
    msh = min(msh, count if count % 2 == 1 else count - 1)
    rab = np.gradient(upf_radii) if upf_rab is None else np.asarray(upf_rab[:count], dtype=float)
    factors = np.zeros(msh)
    for middle in range(1, msh - 1, 2):
        factors[middle - 1] += 1.0 / 3.0
        factors[middle] += 4.0 / 3.0
        factors[middle + 1] += 1.0 / 3.0
    return msh, factors * rab[:msh]


#: A local-only table (no projectors) takes as its cutoff radius the radius from which ``r V_loc`` is ``-2 Z`` to this
#: share of ``2 Z``.
LOCAL_ONLY_TOLERANCE = 1.0e-3


def _channel_cutoffs(projectors, radii, local_potential, charge, local_l) -> dict[int, float]:
    """``channel_cutoffs`` of a UPF table: the largest ``cutoff_radius`` of the projectors of each ``l``.  They set the
    core radius of the compensating Gaussians of a wire or slab (:func:`parsec_python.V_ion.wire_slab.fortran_core_radius`,
    ``rcore`` of ``pseudo.f90``).  A table without projectors takes the radius from which its local potential is
    Coulombic (:data:`LOCAL_ONLY_TOLERANCE`), under the key of its local channel."""

    cutoffs: dict[int, float] = {}
    for projector in projectors:
        l = projector.angular_momentum
        cutoffs[l] = max(cutoffs.get(l, 0.0), float(projector.cutoff))
    if cutoffs:
        return cutoffs
    departure = np.abs(radii * np.asarray(local_potential) + 2.0 * charge) > LOCAL_ONLY_TOLERANCE * 2.0 * charge
    index = int(np.flatnonzero(departure)[-1]) + 1 if np.any(departure) else 0
    return {local_l: float(radii[min(index, radii.size - 2)])}


def read_upf_pseudopotential(path: str | Path, *, spin_orbit: bool = False) -> UpfPseudopotential:
    """Read a norm-conserving UPF v2 file (scalar or fully relativistic) as a :class:`UpfPseudopotential`.

    ``spin_orbit`` is ``SO_PSP`` of the species: with it a fully relativistic file gives the pairs of the spin-orbit
    operator and their scalar part, without it the average of its operator over the spin directions; a scalar file
    with ``spin_orbit`` is refused (as a POTRE file without spin-orbit channels)."""

    source = Path(path)
    root = _parse(source)
    header = _header(root, source)
    if header.local_channel > 3:
        raise ValueError(
            f"{source} has projectors up to l = {header.l_max}: a UPF table is read with projectors up to l = 2"
        )
    if spin_orbit and not header.fully_relativistic:
        raise ValueError(f"{source} is not fully relativistic (relativistic={header.relativistic!r}): no spin-orbit terms")

    mesh = root.find("PP_MESH")
    upf_radii = _values(None if mesh is None else mesh.find("PP_R"), "PP_R", source)
    if upf_radii.size < 8 or np.any(np.diff(upf_radii) <= 0.0) or upf_radii[0] < 0.0:
        raise ValueError(f"{source}: PP_R must increase from a nonnegative radius")
    starts_at_origin = upf_radii[0] == 0.0
    first_positive = float(upf_radii[1] if starts_at_origin else upf_radii[0])
    radii, mesh_a = _log_mesh(0.0 if starts_at_origin else first_positive, min(TABLE_RADIUS, float(upf_radii[-1])))
    positive = upf_radii > 0.0
    size = upf_radii.size

    def table(name: str, element: ET.Element | None) -> np.ndarray:
        values = _values(element, name, source)
        if values.size < size:
            raise ValueError(f"{source}: {name} holds {values.size} values, PP_R {size}")
        return values[:size]

    local = table("PP_LOCAL", root.find("PP_LOCAL"))
    local_potential = _spline(upf_radii, local, radii)
    # the split: the table is -2 Z/r from it on, the file's r V + 2 Z beyond it (to QE's r(msh)) is the tail
    split = _local_tail_split(radii, local_potential, float(header.z_valence))
    local_potential = np.where(radii >= split, -2.0 * float(header.z_valence) / radii, local_potential)
    rab_element = None if mesh is None else mesh.find("PP_RAB")
    upf_rab = None
    if rab_element is not None and rab_element.text and rab_element.text.split():
        upf_rab = _values(rab_element, "PP_RAB", source)
        if upf_rab.size < size:
            upf_rab = None
    msh, tail_weights = _qe_tail_mesh(upf_radii, upf_rab)
    tail_radii = upf_radii[:msh].copy()
    tail_values = np.where(tail_radii >= split, tail_radii * local[:msh] + 2.0 * float(header.z_valence), 0.0)

    nonlocal_block = root.find("PP_NONLOCAL")
    beta_elements = []
    if nonlocal_block is not None:
        beta_elements = sorted(
            (child for child in nonlocal_block if child.tag.upper().startswith("PP_BETA")),
            key=lambda child: int(child.attrib.get("index", child.tag.split(".")[-1]).strip()),
        )
    betas: list[np.ndarray] = []
    angular: list[int] = []
    cutoffs: list[float] = []
    for element in beta_elements:
        try:
            angular_momentum = int(element.attrib["angular_momentum"].strip())
        except (KeyError, ValueError) as error:
            raise ValueError(f"{source}: {element.tag} names no angular_momentum") from error
        if angular_momentum > 2:
            raise ValueError(f"{source}: a projector of l = {angular_momentum}; UPF tables are read up to l = 2")
        values = table(element.tag, element)
        cutoff_index = element.attrib.get("cutoff_radius_index")
        last = int(cutoff_index.strip()) if cutoff_index else int(np.flatnonzero(values)[-1] + 1)
        last = min(max(last, 4), size)
        cutoff = float(element.attrib.get("cutoff_radius", upf_radii[last - 1]))
        cutoff = min(max(cutoff, float(upf_radii[last - 1])), float(radii[-2]))
        # r beta = r^(l+1) g(r) up to its cutoff; zero beyond
        reduced = np.zeros_like(radii)
        inside = radii <= cutoff
        reduced[inside] = _reduced_spline(upf_radii[:last], values[:last], angular_momentum + 1, radii[inside])
        betas.append(reduced / radii)
        angular.append(angular_momentum)
        cutoffs.append(cutoff)
    count = len(betas)
    coefficients = np.zeros((count, count))
    if count:
        dij = _values(nonlocal_block.find("PP_DIJ"), "PP_DIJ", source)
        if dij.size < count * count:
            raise ValueError(f"{source}: PP_DIJ holds {dij.size} values for {count} projectors")
        coefficients = dij[: count * count].reshape(count, count)
        if np.max(np.abs(coefficients - coefficients.T)) > 1.0e-10 * max(1.0, float(np.max(np.abs(coefficients)))):
            raise ValueError(f"{source}: PP_DIJ is not symmetric")

    spin_orbit_block = root.find("PP_SPIN_ORB")
    total_j: list[float | None] = [None] * count
    chi_j: dict[int, float] = {}
    if header.fully_relativistic:
        if spin_orbit_block is None:
            raise ValueError(f"{source}: a fully relativistic file without PP_SPIN_ORB")
        for child in spin_orbit_block:
            tag = child.tag.upper()
            if tag.startswith("PP_RELBETA"):
                index = int(child.attrib.get("index", tag.split(".")[-1]).strip()) - 1
                if 0 <= index < count:
                    if int(child.attrib["lll"].strip()) != angular[index]:
                        raise ValueError(f"{source}: PP_RELBETA.{index + 1} names another l than PP_BETA.{index + 1}")
                    total_j[index] = float(child.attrib["jjj"].strip())
            elif tag.startswith("PP_RELWFC"):
                index = int(child.attrib.get("index", tag.split(".")[-1]).strip()) - 1
                chi_j[index] = float(child.attrib["jchi"].strip())
        for index in range(count):
            j = total_j[index]
            if j is None or abs(abs(j - angular[index]) - 0.5) > 1.0e-6 or (angular[index] == 0 and j < 0.25):
                raise ValueError(f"{source}: projector {index + 1} has no valid j for l = {angular[index]}")
    groups = [(angular[index], total_j[index]) for index in range(count)]
    projectors = tuple(
        UpfProjector(l, j, value, beta, cutoffs[member])
        for l, j, value, beta, member in _diagonalized(betas, coefficients, groups, cutoffs, source)
        if value != 0.0
    )

    # reduced pseudo-wavefunctions: the highest principal number of every l
    wavefunctions: dict[int, np.ndarray] = {}
    occupations: dict[int, float] = {}
    chosen: dict[int, list[tuple[int, float, float, np.ndarray]]] = {}
    pswfc = root.find("PP_PSWFC")
    chi_elements = [] if pswfc is None else [child for child in pswfc if child.tag.upper().startswith("PP_CHI")]
    for position, element in enumerate(chi_elements):
        angular_momentum = int(element.attrib.get("l", "-1").strip())
        if not 0 <= angular_momentum <= 3:
            continue
        label = element.attrib.get("label", "").strip()
        match = re.match(r"(\d+)", label)
        principal = int(match.group(1)) if match else position
        occupation = float(element.attrib.get("occupation", "0").strip())
        values = table(element.tag, element)
        reduced = _reduced_spline(upf_radii, values, angular_momentum + 1, radii)
        index = int(element.attrib.get("index", str(position + 1)).strip()) - 1
        j = chi_j.get(index)
        weight = 1.0 if j is None else 2.0 * j + 1.0
        chosen.setdefault(angular_momentum, []).append((principal, occupation, weight, reduced))
    for angular_momentum, items in chosen.items():
        top = max(item[0] for item in items)
        selected = [item for item in items if item[0] == top]
        total = sum(item[2] for item in selected)
        average = sum(item[2] * item[3] for item in selected) / total
        norm = np.sqrt(np.trapezoid(average * average, radii))
        if norm > 0.0:
            average = average / norm
        wavefunctions[angular_momentum] = average
        occupations[angular_momentum] = float(sum(item[1] for item in selected))
    # a channel without PP_CHI keeps a function for the start (zero: the start leaves it out)
    for projector in projectors:
        wavefunctions.setdefault(projector.angular_momentum, np.zeros_like(radii))
        occupations.setdefault(projector.angular_momentum, 0.0)

    rho_atom = table("PP_RHOATOM", root.find("PP_RHOATOM"))
    density = rho_atom[positive] / (4.0 * np.pi * upf_radii[positive] ** 2)
    valence_density = np.maximum(_spline(upf_radii[positive], density, radii), 0.0)
    if header.core_correction:
        core_density = np.maximum(_spline(upf_radii, table("PP_NLCC", root.find("PP_NLCC")), radii), 0.0)
    else:
        core_density = np.zeros_like(radii)

    local_l = header.local_channel
    labels = " ".join(
        f"{element.attrib.get('label', '?').strip()}({float(element.attrib.get('occupation', '0')):.2f})"
        for element in chi_elements
    )
    return UpfPseudopotential(
        symbol=header.element,
        correlation=upf_correlation_label(header.functional),
        relativity={"full": "rel", "scalar": "isr"}.get(header.relativistic, "nrl"),
        core_marker="pcec" if header.core_correction else "nc",
        comment=f"UPF {header.version} ({header.pseudo_type}, {header.relativistic or 'no'} relativistic, "
        f"{header.functional})",
        configuration=labels,
        number_of_channels=len({p.angular_momentum for p in projectors}) + 1,
        number_of_spin_orbit_channels=len({p.angular_momentum for p in projectors if p.angular_momentum > 0})
        if header.fully_relativistic
        else 0,
        radial_parameter_a=float(mesh_a),
        radial_parameter_b=float(MESH_B),
        ionic_charge=float(header.z_valence),
        radii=radii,
        channel_potentials={local_l: local_potential},
        valence_density=valence_density,
        core_density=core_density,
        radial_wavefunctions=wavefunctions,
        channel_occupations=occupations,
        channel_cutoffs=_channel_cutoffs(projectors, radii, local_potential, float(header.z_valence), local_l),
        source=source,
        file_format="upf",
        upf_projectors=projectors,
        fully_relativistic=header.fully_relativistic,
        spin_orbit_requested=bool(spin_orbit),
        upf_version=header.version,
        local_tail_radii=tail_radii,
        local_tail_values=tail_values,
        local_tail_weights=tail_weights,
        local_tail_split=split,
    )


__all__ = [
    "MESH_A",
    "MESH_B",
    "TABLE_RADIUS",
    "SpinOrbitPair",
    "UpfHeader",
    "UpfProjector",
    "UpfPseudopotential",
    "read_upf_header",
    "read_upf_pseudopotential",
    "upf_correlation_label",
]
