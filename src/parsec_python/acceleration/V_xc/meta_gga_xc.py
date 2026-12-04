"""The meta-GGA functional of an accelerated SCF, for fields on the full grid or on symmetry orbits.

The reference evaluation (:func:`parsec_python.V_xc.meta_gga.meta_gga_xc`,
``meta_gga_xc_spin``) on full-grid host arrays; fields that the SCF keeps on
one value per symmetry orbit (``SymmetrySCFReducer``) are expanded for it and
the potentials and ``vtau`` reduced again, an exact representation change for
invariant fields (as the host functionals of the sectors are evaluated,
``acceleration/driver.py``).  ``reference_of()`` returns the reference system
of the present atoms.

The orbital form of the density gradient (``density_gradient=`` of the
calls): ``g`` and ``W = de/dg`` are the Cartesian components at the orbit
representatives (:class:`~parsec_python.acceleration.Hamiltonian.meta_gga_device.OrbitVectorFields`),
which the host path expands with the operations of the group; the device
path evaluates the functional pointwise on the orbit values, adds the
gradient of the core density at the representatives and forms ``dE/dn_core``
with the transposed stencil of the GGA flux.
"""

from __future__ import annotations

from dataclasses import replace

from parsec_python.V_xc.nuclear_gradient import share_potentials, spin_shares

import numpy as np


#: Float64 fields of the values that one evaluation of :class:`DeviceMetaGGAOnOrbits` holds at once beside what the
#: evaluator keeps, ``(unpolarized, spin)``, by the class of the functional.  NativeScan: 196.5 and 820.0 fields
#: measured on an A100 (2026-11-28; the bytes CuPy's pool hands out during a call, the density and orbital forms of the
#: gradient alike, on symmetry orbits and on the full grid, 1e5 to 5e5 values), counted with 5 % more.  Up to
#: 2026-11-28 the evaluator counted 50 fields for every functional, a quarter of the unpolarized and a sixteenth of the
#: spin working set of SCAN (the k05 nanodiamond radical in its two sectors: 1.0 -> 8.5 GB on the device of the
#: evaluator when it took the device, against about 0.5 GB counted).
EVALUATION_FIELDS = {"NativeScan": (206, 861)}
#: The count of the functionals not measured (the libxc meta-GGAs on a CUDA build of libxc), as before.
OTHER_EVALUATION_FIELDS = (50, 50)


def device_meta_gga_orbits_setting() -> str:
    """``PARSEC_DEVICE_META_GGA_ORBITS``: ``auto`` (unset or empty) or ``off``.

    ``auto``: the device meta-GGA of a cluster (:class:`DeviceMetaGGAOnOrbits`) also on the orbits of abelian
    sectors whose operations exchange axes (a commuting signed-permutation subgroup: a mirror plane through a diagonal
    of the axes), with the operation table of the stencil that the weighted sectors take; ``off``: such orbits take
    the host functional, expanded to the full grid at every SCF step (:class:`HostMetaGGAOnOrbits`), as up to
    2026-11-28.
    """

    import os

    raw = os.environ.get("PARSEC_DEVICE_META_GGA_ORBITS", "auto").strip().lower()
    if raw in {"", "auto", "on", "device"}:
        return "auto"
    if raw in {"off", "host", "0", "false", "no"}:
        return "off"
    raise ValueError("PARSEC_DEVICE_META_GGA_ORBITS must be auto or off")


def _vector_fields(reference, reducer):
    from ..Hamiltonian.meta_gga_device import orbit_vector_fields

    return orbit_vector_fields(reference.grid, reducer.reduction)


def _expanded(reference, reducer, components):
    values = np.stack([np.asarray(reducer.wedge_values(component), dtype=np.float64) for component in components])
    return tuple(_vector_fields(reference, reducer).expand(values))


def _reduced(reference, reducer, components):
    reduced = _vector_fields(reference, reducer).reduce(np.stack([np.asarray(row) for row in components]))
    return tuple(reducer.field(np.ascontiguousarray(row)) for row in reduced)


class HostMetaGGAOnOrbits:
    """``evaluate_xc(density, tau=...)`` of a meta-GGA for an accelerated system (unpolarized)."""

    def __init__(self, reference_of, reducer=None) -> None:
        self.reference_of = reference_of
        self.reducer = reducer

    def __call__(self, density, tau=None, density_gradient=None):
        reference = self.reference_of()
        if tau is None:
            raise ValueError("a meta-GGA needs the kinetic-energy density of the orbitals")
        reducer = self.reducer
        if reducer is None:
            return reference.evaluate_xc(density, tau=tau, density_gradient=density_gradient)
        gradient = None if density_gradient is None else _expanded(reference, reducer, density_gradient)
        result = reference.evaluate_xc(reducer.to_full(density), tau=reducer.to_full(tau), density_gradient=gradient)
        extra = {}
        if gradient is not None:
            extra = dict(
                gradient_flux=_reduced(reference, reducer, result.gradient_flux),
                core_potential=None if result.core_potential is None else reducer.from_full(result.core_potential),
            )
        return replace(
            result,
            potential=reducer.from_full(result.potential),
            energy_per_electron=reducer.from_full(result.energy_per_electron),
            energy_density=reducer.from_full(result.energy_density),
            kinetic_potential=reducer.from_full(result.kinetic_potential),
            **extra,
        )


class HostMetaGGASpinOnOrbits:
    """``evaluate_spin_xc(up, down, tau_up=..., tau_down=...)`` of a meta-GGA for an accelerated system."""

    def __init__(self, reference_of, reducer=None) -> None:
        self.reference_of = reference_of
        self.reducer = reducer

    def __call__(self, density_up, density_down, tau_up=None, tau_down=None, density_gradients=None):
        reference = self.reference_of()
        if tau_up is None or tau_down is None:
            raise ValueError("a meta-GGA needs the kinetic-energy densities of both channels")
        reducer = self.reducer
        if reducer is None:
            return reference.evaluate_spin_xc(
                density_up, density_down, tau_up=tau_up, tau_down=tau_down, density_gradients=density_gradients
            )
        full = reducer.to_full
        gradients = None
        if density_gradients is not None:
            gradients = tuple(_expanded(reference, reducer, channel) for channel in density_gradients)
        result = reference.evaluate_spin_xc(
            full(density_up), full(density_down), tau_up=full(tau_up), tau_down=full(tau_down),
            density_gradients=gradients,
        )
        extra = {}
        if gradients is not None:
            extra = dict(
                gradient_flux_up=_reduced(reference, reducer, result.gradient_flux_up),
                gradient_flux_down=_reduced(reference, reducer, result.gradient_flux_down),
                core_potential=None if result.core_potential is None else reducer.from_full(result.core_potential),
            )
        return replace(
            result,
            potential_up=reducer.from_full(result.potential_up),
            potential_down=reducer.from_full(result.potential_down),
            kinetic_potential_up=reducer.from_full(result.kinetic_potential_up),
            kinetic_potential_down=reducer.from_full(result.kinetic_potential_down),
            **extra,
        )


class DeviceMetaGGAOnOrbits:
    """A meta-GGA on a CUDA device, on full-grid fields or one value per symmetry orbit.

    The evaluator (``supports_device``, e.g. :class:`parsec_python.V_xc.scan.NativeScan`)
    runs on CuPy arrays; the density gradient and the transpose of the GGA
    flux are those of the device functionals (:mod:`.device_xc`: the stencil of
    ``density_gradient`` on orbit values, the flux of an orbit carried by the
    reflection signs), so the potential is that of
    :func:`parsec_python.V_xc.meta_gga.meta_gga_xc` to round-off.  ``vtau``
    is pointwise.  Evaluators with ``needs_laplacian`` take the host path.
    ``spin`` makes the call ``(up, down, tau_up=, tau_down=)``.  In the
    orbital form (``density_gradient=`` / ``density_gradients=``) the
    potential is ``vrho`` alone, the result holds ``W`` and ``dE/dn_core``,
    and the gradient of the core density at the values is added to ``g``.
    Without ``permutations`` the evaluator refuses the orbit values of a group
    with operations that exchange axes (signed permutations), which then take
    the host path (:class:`HostMetaGGAOnOrbits`): the stencil's reflection
    signs do not carry their fluxes.  The driver passes ``permutations`` for
    the fields of weighted sectors (``PARSEC_ORBITAL_GROUP_META_GGA``) and,
    since 2026-11-28, for those of the abelian sectors of a cluster's commuting
    signed-permutation subgroup (``PARSEC_DEVICE_META_GGA_ORBITS=auto``,
    :func:`device_meta_gga_orbits_setting`; a periodic cell's keep the host
    path): the stencil then reads the flux of a point from its representative
    through the operation table of the GGA kernels
    (``device_xc._StencilGeometry``, an operation index per point), as the
    device GGA of those sectors does.
    """

    def __init__(
        self, evaluator, grid, *, reducer=None, device_id: int = 0, core_density=None, spin: bool = False,
        permutations: bool = False, nuclear_gradient=None,
    ) -> None:
        import numpy as np

        from ..backends.cupy import require_cupy
        from .device_xc import _StencilGeometry, _kernels, device_grid_supported

        if getattr(evaluator, "needs_laplacian", False) or not getattr(evaluator, "supports_device", False):
            raise ValueError("this meta-GGA has no device evaluation")
        if not device_grid_supported(grid):
            raise ValueError("the device XC evaluators need a cluster or orthorhombic grid")
        cp, _ = require_cupy()
        self._cp = cp
        self.evaluator = evaluator
        self.grid = grid
        self.reducer = reducer
        self.spin = bool(spin)
        self.device_id = int(device_id)
        self.volume_element = float(grid.volume_element)
        self._core_source = core_density if callable(core_density) else (lambda: core_density)
        self._core_host = None
        self._core_device = None
        # PARSEC_GGA_NUCLEAR_GRADIENT (the density form of the gradient)
        self._nuclear_source = nuclear_gradient
        reduction = None if reducer is None else reducer.reduction
        operations = getattr(reduction, "operations", None)
        if operations is not None and not permutations and not all(
            np.array_equal(operation, np.diag(np.diag(operation))) for operation in np.asarray(operations)
        ):
            raise ValueError("the device meta-GGA evaluation takes groups of reflections")
        with cp.cuda.Device(self.device_id):
            self._kernels = _kernels(cp, self.device_id, ("xc_adjoint", "xc_gradient"))
            self.geometry = _StencilGeometry(cp, grid, reduction, flips=True)
            self._multiplicities = (
                None if reducer is None else cp.asarray(np.asarray(reduction.multiplicities, dtype=np.float64))
            )
        self.size = int(grid.size if reducer is None else reduction.wedge_size)
        self.statistics = dict(calls=0, seconds=0.0)
        # (xc_implementation of the backend details; without it the driver named the host functional)
        self.implementation_label = (
            f"CuPy float64 {'spin-polarized ' if self.spin else ''}meta-GGA {type(evaluator).__name__}"
            + (" on the symmetry orbits" if reducer is not None else "")
        )

    @property
    def planned_device_bytes(self) -> int:
        """The most bytes the evaluator holds on its device, for the memory rules of the sectors to count.

        What it keeps (the stencil geometry, the orbit multiplicities, the frozen core density) and the float64
        fields of the values that one evaluation holds at once (:data:`EVALUATION_FIELDS`: the complex-step copies of
        the functional's inputs and partials, the gradients, fluxes and potentials; ``g``, ``W`` and ``dE/dn_core`` of
        the orbital form).  From the shapes alone: it reads no state of the device.
        """

        fields = EVALUATION_FIELDS.get(type(self.evaluator).__name__, OTHER_EVALUATION_FIELDS)[1 if self.spin else 0]
        multiplicities = 0 if self._multiplicities is None else int(self._multiplicities.nbytes)
        core = 8 * self.size if self._core_source() is not None else 0
        return int(self.geometry.device_bytes + multiplicities + core + 8 * self.size * fields)

    def _values(self, field):
        import numpy as np

        values = self.reducer.wedge_values(field) if self.reducer is not None else np.asarray(field, dtype=np.float64)
        values = np.ascontiguousarray(values, dtype=np.float64)
        if values.shape != (self.size,):
            raise ValueError("the field does not match the XC grid")
        return self._cp.asarray(values)

    def _core(self):
        core = self._core_source()
        if core is None:
            self._core_host = self._core_device = None
            return None
        if core is not self._core_host:
            self._core_device = self._values(core)
            self._core_host = core
        return self._core_device

    def _integral(self, values) -> float:
        cp = self._cp
        total = cp.sum(values) if self._multiplicities is None else cp.dot(self._multiplicities, values)
        return float(self.volume_element * float(total))

    def _field(self, values):
        host = self._cp.asnumpy(values)
        return host if self.reducer is None else self.reducer.field(host)

    def _clamped_count(self, sigma, density, tau) -> int:
        cp = self._cp
        mask = (density > 1.0e-20) & (sigma > 8.0 * density * tau)
        if self._multiplicities is None:
            return int(cp.count_nonzero(mask))
        return int(cp.sum(self._multiplicities * mask))

    def _nuclear(self, scale: float = 1.0):
        """The correction of the density gradient at the values (``device_xc._DeviceEvaluatorBase._nuclear``)."""

        from .device_xc import _DeviceEvaluatorBase

        return _DeviceEvaluatorBase._nuclear(self, scale)

    def _given_gradient(self, components, core, scale: float):
        """``g`` of the orbital form at the values ``(3, count)``, with ``scale`` times the core density's gradient."""

        cp = self._cp
        gradient = cp.stack([self._values(component) for component in components])
        if core is not None:
            gradient = gradient + self.geometry.gradient(cp, self._kernels, scale * core)
        return gradient

    def _vector(self, values):
        return tuple(self._field(values[axis]) for axis in range(3))

    def __call__(self, *densities, tau=None, tau_up=None, tau_down=None, density_gradient=None, density_gradients=None):
        from time import perf_counter

        from parsec_python.V_xc.meta_gga import (
            MetaGGASpinXCResult,
            MetaGGAXCResult,
            _floored,
            guard_flat_vsigma,
            tau_floor_options,
            weizsaecker_chain,
            weizsaecker_edge,
            weizsaecker_floor,
        )

        cp = self._cp
        started = perf_counter()
        geometry, kernels = self.geometry, self._kernels
        with cp.cuda.Device(self.device_id):
            core = self._core()
            if not self.spin:
                (valence,) = densities
                if tau is None:
                    raise ValueError("a meta-GGA needs the kinetic-energy density of the orbitals")
                density = self._values(valence)
                if core is not None:
                    density = density + core
                kinetic = self._values(tau)
                orbital = density_gradient is not None
                gradient = (
                    self._given_gradient(density_gradient, core, 1.0)
                    if orbital
                    else geometry.gradient(cp, kernels, density)
                )
                nuclear = None if orbital else self._nuclear()
                if nuclear is not None:
                    gradient = gradient + nuclear
                sigma = cp.sum(gradient * gradient, axis=0)
                floored = _floored(self.evaluator)
                given, below = (
                    weizsaecker_floor(
                        cp, density, sigma, kinetic, **tau_floor_options(self.evaluator), edge=weizsaecker_edge(orbital)
                    )
                    if floored
                    else (kinetic, None)
                )
                energy, vrho, vsigma, vtau, _ = self.evaluator.unpolarized(density, sigma, given, None)
                if floored:
                    vrho, vsigma, vtau = weizsaecker_chain(cp, density, sigma, below, vrho, vsigma, vtau)
                flux = cp.ascontiguousarray(2.0 * vsigma[None, :] * gradient)
                vrho = cp.ascontiguousarray(vrho)
                extra = {}
                if orbital:
                    potential = 2.0 * vrho
                    extra = dict(
                        gradient_flux=self._vector(flux),
                        core_potential=self._field(geometry.adjoint(cp, kernels, flux, vrho, 2.0)),
                    )
                else:
                    potential = geometry.adjoint(cp, kernels, flux, vrho, 2.0)
                energy_density = 2.0 * energy
                positive = density > 1.0e-20
                epsilon = cp.where(positive, energy_density / cp.where(positive, density, 1.0), 0.0)
                result = MetaGGAXCResult(
                    potential=self._field(potential),
                    energy_per_electron=self._field(epsilon),
                    energy_density=self._field(energy_density),
                    total_energy=self._integral(energy_density),
                    kinetic_potential=self._field(vtau),
                    fermi_hole_clamped=self._clamped_count(sigma, density, kinetic),
                    **extra,
                )
            else:
                valence_up, valence_down = densities
                if tau_up is None or tau_down is None:
                    raise ValueError("a meta-GGA needs the kinetic-energy densities of both channels")
                up = self._values(valence_up)
                down = self._values(valence_down)
                if core is not None:
                    up = up + 0.5 * core
                    down = down + 0.5 * core
                up = cp.maximum(up, 0.0)
                down = cp.maximum(down, 0.0)
                kinetic_up = self._values(tau_up)
                kinetic_down = self._values(tau_down)
                orbital = density_gradients is not None
                if orbital:
                    grad_up = self._given_gradient(density_gradients[0], core, 0.5)
                    grad_down = self._given_gradient(density_gradients[1], core, 0.5)
                else:
                    grad_up = geometry.gradient(cp, kernels, up)
                    grad_down = geometry.gradient(cp, kernels, down)
                    nuclear = self._nuclear()
                    if nuclear is not None:
                        # the share n_s / n of each channel (parsec_python.V_xc.nuclear_gradient.spin_shares)
                        w_up, w_down = spin_shares(up, down, cp)
                        grad_up = grad_up + w_up * nuclear
                        grad_down = grad_down + w_down * nuclear
                s_uu = cp.sum(grad_up * grad_up, axis=0)
                s_ud = cp.sum(grad_up * grad_down, axis=0)
                s_dd = cp.sum(grad_down * grad_down, axis=0)
                floored = _floored(self.evaluator)
                options = dict(tau_floor_options(self.evaluator), edge=weizsaecker_edge(orbital))
                given_up, below_up = (
                    weizsaecker_floor(cp, up, s_uu, kinetic_up, **options) if floored else (kinetic_up, None)
                )
                given_down, below_down = (
                    weizsaecker_floor(cp, down, s_dd, kinetic_down, **options) if floored else (kinetic_down, None)
                )
                (energy, v_up, v_down, vs_uu, vs_ud, vs_dd, vt_up, vt_down, _, _) = self.evaluator.polarized(
                    up, down, s_uu, s_ud, s_dd, given_up, given_down, None, None
                )
                vs_uu, vs_ud, vs_dd = guard_flat_vsigma(cp, up, down, s_uu, s_dd, vs_uu, vs_ud, vs_dd)
                if floored:
                    v_up, vs_uu, vt_up = weizsaecker_chain(cp, up, s_uu, below_up, v_up, vs_uu, vt_up)
                    v_down, vs_dd, vt_down = weizsaecker_chain(cp, down, s_dd, below_down, v_down, vs_dd, vt_down)
                flux_up = cp.ascontiguousarray(2.0 * vs_uu[None, :] * grad_up + vs_ud[None, :] * grad_down)
                flux_down = cp.ascontiguousarray(2.0 * vs_dd[None, :] * grad_down + vs_ud[None, :] * grad_up)
                if not orbital and nuclear is not None:
                    extra_up, extra_down = share_potentials(up, down, nuclear, flux_up, flux_down, cp)
                    v_up = v_up + extra_up
                    v_down = v_down + extra_down
                v_up = cp.ascontiguousarray(v_up)
                v_down = cp.ascontiguousarray(v_down)
                extra = {}
                if orbital:
                    potential_up = 2.0 * v_up
                    potential_down = 2.0 * v_down
                    # dE/dn_core (Ry): half of the core density in each channel.
                    core_potential = geometry.adjoint(cp, kernels, flux_up, v_up, 1.0) + geometry.adjoint(
                        cp, kernels, flux_down, v_down, 1.0
                    )
                    extra = dict(
                        gradient_flux_up=self._vector(flux_up),
                        gradient_flux_down=self._vector(flux_down),
                        core_potential=self._field(core_potential),
                    )
                else:
                    potential_up = geometry.adjoint(cp, kernels, flux_up, v_up, 2.0)
                    potential_down = geometry.adjoint(cp, kernels, flux_down, v_down, 2.0)
                energy_density = 2.0 * energy
                result = MetaGGASpinXCResult(
                    potential_up=self._field(potential_up),
                    potential_down=self._field(potential_down),
                    energy_density=self._field(energy_density),
                    total_energy=self._integral(energy_density),
                    kinetic_potential_up=self._field(vt_up),
                    kinetic_potential_down=self._field(vt_down),
                    fermi_hole_clamped=self._clamped_count(s_uu, up, kinetic_up)
                    + self._clamped_count(s_dd, down, kinetic_down),
                    **extra,
                )
        self.statistics["calls"] += 1
        self.statistics["seconds"] += perf_counter() - started
        return result


__all__ = ["DeviceMetaGGAOnOrbits", "HostMetaGGAOnOrbits", "HostMetaGGASpinOnOrbits", "device_meta_gga_orbits_setting"]
