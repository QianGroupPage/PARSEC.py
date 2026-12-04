"""Composition and application of the real-space Kohn--Sham Hamiltonian.

For the supported real, scalar, isolated calculation, define

``A = -nabla_FD^2``

``V_eff = V_ion,local + V_H + V_xc``

``V_NL = B*diag(sign(D))*B.T``.

The discrete Hamiltonian action on one orbital or a block ``Q`` is

``H Q = A Q + V_eff[:,None]*Q + B*diag(sign(D))*(B.T@Q)``.

``V_eff`` contains only grid-diagonal potentials; the KB nonlocal ionic term
is deliberately kept separate.  Production eigensolvers use this composed
action through a ``LinearOperator`` instead of materializing a full
grid-by-grid Hamiltonian.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from scipy.sparse.linalg import LinearOperator

from ..V_ion import NonlocalProjectorOperator


@dataclass(frozen=True)
class KohnShamHamiltonian:
    """Bind the current local effective potential to the static operators.

    ``negative_laplacian`` and ``nonlocal_operator`` depend only on the grid,
    nuclei, and pseudopotentials, so a single-point calculation builds them
    once.  ``effective_potential`` is the current SCF input field

    ``V_eff^in = V_ion,local + V_H^in + V_xc^in``.

    A new lightweight instance is made when that local field changes.  In
    Rydberg units the kinetic operator is ``-nabla^2`` rather than the
    Hartree-unit ``-nabla^2/2``.

    ``hubbard`` is the LDA+U term of the channel being solved
    (:class:`parsec_python.Hamiltonian.hubbard.HubbardOperator`,
    ``plusu.f90z``), ``None`` without LDA+U or while its potential matrix is
    still zero; it is a fourth low-rank term of :meth:`apply`.

    ``exchange`` is the exact-exchange term ``a_x V_ACE`` of a hybrid
    functional (:class:`parsec_python.V_xc.exchange_operator.CompressedExchange`
    of the channel being solved, built from the orbitals of the outer Fock
    iteration before), ``None`` otherwise; a fifth low-rank term.

    ``kinetic`` is the orbital term ``-div(vtau grad)`` of a meta-GGA
    (:class:`parsec_python.V_xc.meta_gga.KineticPotentialOperator`), ``None``
    otherwise; a sixth term.
    """

    negative_laplacian: sp.csr_matrix
    effective_potential: np.ndarray
    nonlocal_operator: NonlocalProjectorOperator
    hubbard: object | None = None
    exchange: object | None = None
    kinetic: object | None = None

    def __post_init__(self) -> None:
        # This class intentionally represents PARSEC's real scalar path.  The
        # float conversion is not suitable for complex k-point or spin-orbit
        # wavefunctions, which are outside the present implementation scope.
        potential = np.asarray(self.effective_potential, dtype=float)
        size = self.negative_laplacian.shape[0]
        if self.negative_laplacian.shape != (size, size):
            raise ValueError("negative_laplacian must be square")
        if potential.shape != (size,):
            raise ValueError("effective potential does not match the kinetic operator")
        if self.nonlocal_operator.shape != (size, size):
            raise ValueError("nonlocal operator does not match the kinetic operator")
        if self.hubbard is not None and tuple(self.hubbard.shape) != (size, size):
            raise ValueError("LDA+U term does not match the kinetic operator")
        if self.exchange is not None and tuple(self.exchange.shape) != (size, size):
            raise ValueError("exact-exchange term does not match the kinetic operator")
        if self.kinetic is not None and tuple(self.kinetic.shape) != (size, size):
            raise ValueError("meta-GGA orbital term does not match the kinetic operator")
        object.__setattr__(self, "effective_potential", potential)

    @property
    def shape(self) -> tuple[int, int]:
        return self.negative_laplacian.shape

    def without_orbital_term(self) -> "KohnShamHamiltonian":
        """The same Hamiltonian without the meta-GGA orbital term (the bare spectral bound)."""

        from dataclasses import replace

        return self if self.kinetic is None else replace(self, kinetic=None)

    @property
    def spectral_margin(self) -> float:
        """Gershgorin's bound of the meta-GGA orbital term (Ry; 0 without), for the filter's upper bound."""

        return 0.0 if self.kinetic is None else float(self.kinetic.spectral_margin)

    @property
    def spectral_start_vector(self):
        """The Gershgorin row sums of the orbital term (the targeted Lanczos bound's start), ``None`` without it."""

        return None if self.kinetic is None else self.kinetic.spectral_start_vector

    def apply_kinetic(self, vectors: np.ndarray) -> np.ndarray:
        """Apply the complete central and off-diagonal FD ``-nabla^2``."""
        return np.asarray(self.negative_laplacian @ vectors)

    def apply_local(self, vectors: np.ndarray) -> np.ndarray:
        """Apply ``diag(V_eff)`` by pointwise multiplication.

        For a block ``vectors.shape == (n_grid, n_vectors)``, ``[:, None]``
        broadcasts the same grid potential over every orbital column.
        """
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim == 1:
            return self.effective_potential * vectors
        return self.effective_potential[:, None] * vectors

    def apply_nonlocal(self, vectors: np.ndarray) -> np.ndarray:
        """Apply the low-rank KB term ``B*diag(sign(D))*B.T``."""
        return self.nonlocal_operator.apply(vectors)

    def apply(self, vectors: np.ndarray) -> np.ndarray:
        """Apply all Hamiltonian terms without constructing their full sum."""
        result = (
            self.apply_kinetic(vectors)
            + self.apply_local(vectors)
            + self.apply_nonlocal(vectors)
        )
        if self.hubbard is not None:
            result = result + self.hubbard.apply(vectors)
        if self.exchange is not None:
            result = result + self.exchange.apply(vectors)
        if self.kinetic is not None:
            result = result + self.kinetic.apply(vectors)
        return result

    def as_linear_operator(self) -> "LinearOperator":
        """Expose the production matrix-vector/block action to eigensolvers.

        Lanczos spectral estimates and every Chebyshev-filter application
        enter through these callbacks, so they all use exactly the same
        kinetic, local, and nonlocal composition.
        """
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator(
            self.shape,
            matvec=self.apply,
            matmat=self.apply,
            rmatvec=self.apply,
            dtype=float,
        )

    def as_sparse(self) -> sp.csr_matrix:
        """Materialize ``A + diag(V_eff) + V_NL`` for small diagnostics.

        Forming ``V_NL = B*diag(sign(D))*B.T`` can be much denser than storing
        its projector factors.  The SCF/eigensolver path therefore does not
        call this method.
        """
        matrix = (
            self.negative_laplacian
            + sp.diags(self.effective_potential, format="csr")
            + self.nonlocal_operator.as_sparse()
        )
        if self.hubbard is not None:
            matrix = matrix + self.hubbard.as_sparse()
        if self.exchange is not None:
            matrix = matrix + self.exchange.as_sparse()
        if self.kinetic is not None:
            matrix = matrix + self.kinetic.as_sparse()
        return matrix.tocsr()
