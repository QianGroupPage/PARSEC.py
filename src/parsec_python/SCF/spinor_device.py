"""The device pieces of the isolated spinor loops, which the acceleration package installs.

:func:`~parsec_python.SCF.self_consistent_soc.run_self_consistent_soc` and
:func:`~parsec_python.SCF.self_consistent_soc_spin_polarized.run_self_consistent_soc_spin_polarized` take their
eigensolver, Hamiltonian builder and density builder as arguments.  Called without them, they ask
:func:`spinor_device_hooks` whether a device runs this calculation, as the k-point loops ask the parallel backend
(:mod:`parsec_python.SCF.kpoint_solver`): every caller of the loops (single points, relaxation, molecular dynamics,
polarizability, restarts) then runs the eigenproblems on the GPU without naming it.  Without the acceleration package,
or on a host-only run, the answer is ``None`` and the loops are the host ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

_provider: Callable[[Any], "SpinorDeviceHooks | None"] | None = None


@dataclass(frozen=True)
class SpinorDeviceHooks:
    """The callables a loop runs its eigenproblems with on a device.

    ``eigenproblem_solver``, ``spinor_hamiltonian_builder`` and ``orbital_density_builder`` are those of
    :func:`~parsec_python.SCF.self_consistent_soc.run_self_consistent_soc` (the Hamiltonian builder takes
    ``xc_delta=`` too, for the spin-polarized loop); ``spin_density_builder`` returns the up and down densities of
    the spin-polarized loop.  ``synchronize`` is a device barrier and ``to_host`` brings an array of the device back.
    The subspace the eigensolver saves stays on the device in the result (``keep_eigensolver_state``), where the next
    structure of an ionic loop continues from it.
    """

    eigenproblem_solver: Callable[..., object]
    spinor_hamiltonian_builder: Callable[..., object]
    orbital_density_builder: Callable[..., Any]
    spin_density_builder: Callable[..., Any]
    synchronize: Callable[[], None]
    to_host: Callable[[object], Any]
    keep_eigensolver_state: bool = True


def set_spinor_device_provider(provider: Callable[[Any], "SpinorDeviceHooks | None"] | None) -> None:
    """Install (or, with ``None``, remove) the function that answers :func:`spinor_device_hooks`."""
    global _provider
    _provider = provider


def spinor_device_hooks(system) -> SpinorDeviceHooks | None:
    """The device hooks of a spinor loop of ``system``, ``None`` for the host."""
    if _provider is None:
        return None
    return _provider(system)


__all__ = ["SpinorDeviceHooks", "set_spinor_device_provider", "spinor_device_hooks"]
