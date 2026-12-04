"""The CUDA contexts of the GPUs of one process created on a thread beside its preparation (``main.py``).

The MPI full-SCF runner creates the contexts of a rank's GPUs on a thread while it prepares the host objects
(``PARSEC_OVERLAP_CUDA_CONTEXTS``, ``benchmarks/mpi_full_scf._ContextCreation``), through the CUDA driver library,
which leaves the interpreter lock to the preparation (``PARSEC_CUDA_CONTEXT_CREATION=driver``,
``_DriverContexts``).  One process created them inside its preparation, one GPU after another, where a CuPy call
first needed a device: about 0.2 s each on an A100, under the interpreter lock.  Since 2026-11-29 one process with
several GPUs does as the runner does: a thread retains the primary context of every GPU that the run is to use
through the driver library while the preparation goes on; the CuPy calls of the preparation then find the contexts
(or wait inside the CUDA runtime for one that is being created).  Nothing else changes: the same devices, the same
arrays, the same results.  ``PARSEC_OVERLAP_CUDA_CONTEXTS=0`` or ``PARSEC_CUDA_CONTEXT_CREATION=runtime`` creates
them inside the preparation, as before; one GPU, a CPU run, or no driver library: nothing is done here.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Sequence


def _devices(environ) -> tuple[int, ...] | None:
    """The GPU indices that ``PARSEC_CUPY_DEVICES`` names (all visible GPUs where it is unset or ``auto``)."""

    from .backends.cupy import cupy_available, cupy_device_count

    if not cupy_available():
        return None
    named = str(environ.get("PARSEC_CUPY_DEVICES", "")).strip().lower()
    if named in {"", "auto", "all"}:
        return tuple(range(int(cupy_device_count())))
    try:
        devices = tuple(int(part) for part in named.split(",") if part.strip())
    except ValueError:
        return None
    return devices if devices and len(set(devices)) == len(devices) and min(devices) >= 0 else None


class ContextOverlap:
    """A thread that creates the CUDA contexts of ``devices`` through the driver library (:meth:`start`)."""

    def __init__(self, devices: Sequence[int]) -> None:
        self.devices = tuple(int(device) for device in devices)
        self.created: list[int] = []
        self.seconds = 0.0
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._create, name="parsec-cuda-contexts", daemon=True)

    @classmethod
    def start(cls, *, device: str = "auto", backend: str = "auto", environ=None) -> "ContextOverlap | None":
        """The overlap of a GPU run of several GPUs, started; ``None`` where none is made (the module text)."""

        environ = os.environ if environ is None else environ
        from .benchmarks.mpi_full_scf import _context_overlap_requested, _driver_contexts_requested

        if not _context_overlap_requested() or not _driver_contexts_requested():
            return None
        if str(device).strip().lower() == "cpu" or str(backend).strip().lower() not in {"auto", "cupy"}:
            return None
        try:
            devices = _devices(environ)
        except Exception:  # noqa: BLE001 - the preparation reports a GPU it cannot use, as before
            return None
        if devices is None or len(devices) < 2:
            return None
        overlap = cls(devices)
        overlap._thread.start()
        return overlap

    def _create(self) -> None:
        started = time.perf_counter()
        try:
            import cupy as cp

            from .benchmarks.mpi_full_scf import _DriverContexts

            driver = _DriverContexts()
            if driver.library is None or not driver.start():
                return
            for device in self.devices:
                if driver.create(cp, device):
                    self.created.append(device)
        except BaseException as error:  # noqa: BLE001 - CuPy creates the contexts as before
            self.error = error
        finally:
            self.seconds = time.perf_counter() - started

    def join(self) -> None:
        """Wait for the thread (a failure of it leaves the contexts to CuPy, as before)."""

        self._thread.join()
