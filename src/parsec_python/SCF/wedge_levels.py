"""The density matrices of a hybrid's irreducible wedge averaged over the operations its images need.

On the irreducible wedge of a mesh (``PARSEC_HYBRID_KPOINT_WEDGE``) the exchange sums over the whole mesh through
the images of the wedge's Bloch factors (:class:`parsec_python.V_xc.bloch_exchange.MeshStars`): the factor at a
point ``k = g_k r`` of the star of the representative ``r`` is ``P_(g_k) u_r`` for the one operation ``g_k`` the stars
chose.  The wedge's sum ``sum_r w_r sum_n f_nr <u_nr|V_x u_nr>`` is the exchange energy of the mesh density matrix of
these images, and the form ``E_x(P, Q)`` of the Fock loop symmetric, only where that density matrix is invariant under
the operations ``g_k`` used: where every ``P_r`` is invariant under the operations ``h = g_(g k)^-1 g g_k`` of its
little group (``MeshStars.needed``, the needed group of ``r``; often smaller than the little group: an fcc Mg4 cube on
2x2x2 needs ``{E, C3, C3^2}`` at Gamma and R and nothing at X and M).  Otherwise the estimate ``dexx = a_x [2 E_x(P,
P0) - E_x(P0) - E_x(P)]``, which is ``-a_x E_x(P - P0, P - P0) >= 0`` for a symmetric form (the kernel is positive and
the ACE a Nystrom approximation of a negative operator), gets a first-order term of either sign.

The needed group fails to keep ``P_r`` where the partners of a level that it relates hold different occupations: a
level partly filled at the Fermi level of a metal, whose partners the eigensolver leaves split by its residual.  The
exchange operator built from such a ``P_r`` is not invariant either, and the Fock loop of the wedge amplifies the
splitting into a state that no density matrix of the mesh has.  Measured on the A100 (2026-11-28, PBE0, 1000 K, the
off value of this switch): fcc Mg4 2x2x2 at SCF and Exx tolerances of 1e-10 Ry: dexx rose from 3e-9 to 1.4e-3 over 15
outer iterations, the triplet at the Fermi level of the Gamma point ended with occupations 0.997, 0.997 and 0.005,
and the loop stopped after 39 outer iterations on dexx -2.2e-7 Ry, 7.76 mRy below the symmetric state that the
time-reversal pairs of the whole mesh (exact for any state) converge to in 5; at the default criteria the same in 51
outer iterations against 3; bcc Na2 4x4x4 at 1e-10 Ry: 65 outer iterations, 1.5 mRy below the pairs' state, which
the pairs reach in 3.

With ``PARSEC_HYBRID_WEDGE_LEVELS=auto`` (the default) the orbital sets of the exchange on a wedge take the group
average of each representative's density matrix on the span ``U`` of its partly filled states (``min(f, 1 - f)``
above :data:`OCCUPATION_SPREAD`): ``P_bar = (1/|H|) sum_h D(h) diag(f) D(h)^H`` over the needed group ``H``, ``D(h) =
U^H T_h U`` with ``T_h u = e^{i G.r} P_h u`` (its complex conjugate for an operation with time reversal), rescaled to
the electrons of ``f`` (which the leakage of ``U`` out of its span would change by its square).  The exchange takes
the natural orbitals of ``P_bar`` (combinations of the columns of ``U``) with its eigenvalues as their occupations,
so that its density matrix is ``P_bar`` itself, which every ``h`` keeps; where ``P_bar`` is diagonal on ``U`` the
columns stay and its diagonal becomes their occupations.  For the partners of a level that is irreducible under ``H``
``P_bar`` is their mean occupation times the identity (Schur's lemma); levels of different representations (A1 and E
of C3v at the same energy, or a solver's mixture of them) are taken apart and never share an occupation; the average
is continuous in the eigensolver's leakage.  Where ``P_bar`` differs from ``diag(f)`` by no more than
:data:`OCCUPATION_SPREAD` the block and its occupations keep their bits (insulators; partners of equal occupations).
The Fermi level and the electron count are kept; the density (symmetrized over the wedge's group already), the band
energy and the entropy of the inner loops keep their own occupations.  ``off``: the orbitals and occupations of the
inner loop, as before (bit for bit).  The time-reversal pairs (no wedge) are never touched: their sources are every
point of the mesh itself.

A state that breaks the needed group for real (a localized level, such as the pi* level of a molecule in a box, which
exact exchange fills unequally) is held in its averaged form, which the wedge's density, symmetrized over the whole
group, takes anyway; only the time-reversal pairs (``PARSEC_HYBRID_KPOINT_WEDGE=off``) hold it.  Where the average
changes a density matrix by more than :data:`LEVEL_CHANGE_NOTE` at the last inner loop of a Fock loop, its NOTE in
``parsec.out`` says so (:meth:`parsec_python.SCF.hybrid_periodic.BlochExchange.after_loop`).
"""

from __future__ import annotations

import os

import numpy as np

#: ``PARSEC_HYBRID_WEDGE_LEVELS``: ``auto`` (default) averages the density matrix of each representative of a hybrid's
#: irreducible wedge over the operations its images need; ``off`` keeps the occupations of the inner loop.
WEDGE_LEVELS_ENV = "PARSEC_HYBRID_WEDGE_LEVELS"
WEDGE_LEVELS_CHOICES = ("auto", "off")
#: Occupations that the average changes by no more than this keep their bits, and only states whose occupation lies
#: this far from 0 and 1 are averaged: the filled and empty levels of an insulator keep their bits.
OCCUPATION_SPREAD = 1.0e-12
#: The end of a Fock loop on a wedge names the change of a density matrix of a k-point by the average where it exceeds
#: this at its last inner loop (:meth:`parsec_python.SCF.hybrid_periodic.BlochExchange.after_loop`).
LEVEL_CHANGE_NOTE = 1.0e-3
# The rows of the operations of the stars in use on each device (``owner``: those stars, held so that their id is not
# taken by others; ``rows``: ``(operation, device) -> device rows``): uploaded once, given up with the next stars.
_DEVICE_ROWS: dict = {"owner": None, "rows": {}}


def _rows_cache(stars) -> dict:
    if _DEVICE_ROWS["owner"] is not stars:
        _DEVICE_ROWS["owner"] = stars
        _DEVICE_ROWS["rows"] = {}
    return _DEVICE_ROWS["rows"]


def wedge_levels_setting() -> str:
    """``auto`` (default) or ``off`` from ``PARSEC_HYBRID_WEDGE_LEVELS``; another value is an error."""

    value = os.environ.get(WEDGE_LEVELS_ENV, "auto").strip().lower() or "auto"
    if value not in WEDGE_LEVELS_CHOICES:
        raise ValueError(f"{WEDGE_LEVELS_ENV} must be one of {', '.join(WEDGE_LEVELS_CHOICES)}, got {value!r}")
    return value


def _phase(xp, shape, steps):
    """``e^{i G.r}`` on the points of a box of ``shape`` (C order) for ``G`` with the integer coordinates ``steps`` in
    the reciprocal lattice of the box."""

    factors = [
        xp.exp(2j * np.pi * float(step) * xp.arange(int(count), dtype=xp.float64) / float(count))
        for step, count in zip(steps, shape)
    ]
    return (factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]).reshape(-1)


def averaged_matrix(block, states, occupations, operations, gathers, shape, cache: dict | None = None):
    """``P_bar = (1/|H|) sum_h D(h) diag(f) D(h)^H`` on the columns ``states`` of ``block`` (a Hermitian NumPy
    matrix), or ``None`` where it cannot be formed.

    ``block`` holds the Bloch factors of one k-point on the box of ``shape`` (rows in C order; NumPy or CuPy),
    ``occupations`` the occupations ``f`` of ``states``, ``operations`` the elements ``(operation, conjugate, steps)``
    of the needed group other than the identity (:attr:`MeshStars.needed`), ``gathers`` the rows of every operation
    they use (``cache``: their device copies by ``(operation, device)``).  The trace is that of ``diag(f)``."""

    from .fock_diis import array_module

    states = np.asarray(states, dtype=np.int64)
    values = np.asarray(occupations, dtype=np.float64)
    if not states.size or not operations or int(block.shape[0]) != int(np.prod(shape)):
        return None
    xp = array_module(block)

    def rows(operation: int):
        found = gathers[int(operation)]
        if xp is np:
            return found
        # (the rows of an operation are uploaded once per device: every outer iteration averages again)
        if cache is None:
            return xp.asarray(found)
        key = (int(operation), int(block.device.id))
        if key not in cache:
            cache[key] = xp.asarray(found)
        return cache[key]

    def average():
        columns = xp.asarray(block[:, states], dtype=xp.complex128)
        norms = xp.sqrt(xp.sum(xp.abs(columns) ** 2, axis=0))
        columns = columns / norms[None, :]
        total = np.diag(values).astype(np.complex128)
        for operation, conjugate, steps in operations:
            moved = columns if int(operation) < 0 else columns[rows(operation)]
            if conjugate:
                moved = xp.conj(moved)
            if any(int(step) for step in steps):
                moved = moved * _phase(xp, shape, steps)[:, None]
            product = columns.conj().T @ moved
            # (complex: ``fock_diis.to_host`` keeps the real part only)
            matrix = np.asarray(product if xp is np else xp.asnumpy(product), dtype=np.complex128)
            total += matrix @ np.diag(values) @ matrix.conj().T
        return total / float(len(operations) + 1)

    if xp is np:
        matrix = average()
    else:
        with xp.cuda.Device(int(block.device.id)):
            matrix = average()
    matrix = 0.5 * (matrix + matrix.conj().T)
    held = float(np.sum(values))
    found = float(np.real(np.trace(matrix)))
    if found > 0.0:
        # (the leakage of the columns out of their span would change the electrons by its square)
        matrix = matrix * (held / found)
    return matrix


def natural_states(matrix, occupations):
    """``(values, rotation)`` of an averaged density matrix of states with the occupations ``occupations``: its
    diagonal and ``None`` where it is diagonal to within :data:`OCCUPATION_SPREAD`, else its eigenvalues (clipped to
    ``[0, 1]``, the largest at the state of the largest occupation) and the unitary matrix whose columns combine the
    states into its natural orbitals."""

    matrix = np.asarray(matrix, dtype=np.complex128)
    off = matrix - np.diag(np.diag(matrix))
    if not off.size or float(np.max(np.abs(off))) <= OCCUPATION_SPREAD:
        return np.clip(np.real(np.diag(matrix)), 0.0, 1.0), None
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(-values, kind="stable")
    places = np.argsort(-np.asarray(occupations, dtype=np.float64), kind="stable")
    sorted_values = np.empty_like(values)
    rotation = np.empty_like(vectors)
    sorted_values[places] = values[order]
    rotation[:, places] = vectors[:, order]
    return np.clip(sorted_values, 0.0, 1.0), rotation


def _rotated(block, states, rotation):
    """A copy of ``block`` whose columns ``states`` are combined by ``rotation`` (NumPy or CuPy, on its device)."""

    from .fock_diis import array_module

    xp = array_module(block)
    if not np.iscomplexobj(block):
        if float(np.max(np.abs(np.imag(rotation)))) <= 1.0e-14:
            rotation = np.real(rotation)
        else:
            block = block.astype(np.complex128)

    def combine():
        copied = block.copy()
        indices = xp.asarray(np.asarray(states, dtype=np.int64))
        copied[:, indices] = block[:, indices] @ xp.asarray(rotation)
        return copied

    if xp is np:
        return combine()
    with xp.cuda.Device(int(block.device.id)):
        return combine()


def averaged_states(blocks, occupations, stars, shape):
    """``(blocks, occupations, change)`` of the representatives of a wedge (``blocks`` their Bloch factors,
    ``occupations`` one array per block): the partly filled states of each block replaced by the natural orbitals of
    their density matrix averaged over the representative's needed group (:func:`averaged_matrix`), with its
    eigenvalues as their occupations; ``change`` the largest eigenvalue of the change of a density matrix on those
    states.  A block whose density matrix changes by no more than :data:`OCCUPATION_SPREAD` is returned as it was,
    with its occupations."""

    needed = getattr(stars, "needed", None) or {}
    gathers = {**dict(getattr(stars, "gathers", {}) or {}), **dict(getattr(stars, "needed_gathers", {}) or {})}
    held_blocks, held_values, change = [], [], 0.0
    for index, (block, values) in enumerate(zip(blocks, occupations)):
        values = np.asarray(values, dtype=np.float64)
        partly = np.flatnonzero(np.minimum(values, 1.0 - values) > OCCUPATION_SPREAD)
        operations = needed.get(index, ())
        matrix = None
        if partly.size >= 2 and operations:
            matrix = averaged_matrix(block, partly, values[partly], operations, gathers, shape, cache=_rows_cache(stars))
        moved = 0.0 if matrix is None else float(np.max(np.abs(np.linalg.eigvalsh(matrix - np.diag(values[partly])))))
        if moved <= OCCUPATION_SPREAD:
            held_blocks.append(block)
            held_values.append(values)
            continue
        change = max(change, moved)
        natural, rotation = natural_states(matrix, values[partly])
        changed = values.copy()
        changed[partly] = natural
        held_blocks.append(block if rotation is None else _rotated(block, partly, rotation))
        held_values.append(changed)
    return held_blocks, held_values, change


def averaged_occupations(blocks, occupations, stars, shape) -> list[np.ndarray]:
    """The occupations of :func:`averaged_states` (their blocks dropped)."""

    return averaged_states(blocks, occupations, stars, shape)[1]


__all__ = [
    "LEVEL_CHANGE_NOTE",
    "OCCUPATION_SPREAD",
    "WEDGE_LEVELS_CHOICES",
    "WEDGE_LEVELS_ENV",
    "averaged_matrix",
    "averaged_occupations",
    "averaged_states",
    "natural_states",
    "wedge_levels_setting",
]
