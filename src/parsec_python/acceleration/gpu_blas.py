"""The BLAS threads of the host while the SCF loop of a GPU run goes (``PARSEC_GPU_BLAS_THREADS``).

The host does little dense linear algebra in an SCF loop on the GPU (the mixer, small Gram and Ritz matrices, the
records of the step), and the BLAS library that NumPy loads starts a team of as many threads as the process may use
CPUs.  Idle OpenBLAS threads poll for work for about 2^28 cycles before they sleep (``blas_server.c``,
``THREAD_TIMEOUT``; ``OPENBLAS_THREAD_TIMEOUT``), so after each call of a step such a team keeps every CPU of the
run busy beside the OpenMP threads of the native extension and the threads that drive the GPUs.  Nanodiamond k06 on
four A100 (32 CPUs, 28 OpenMP threads, disjoint groups, the kernel cache warm): the SCF outside its eigensolves took
1.9-2.3 s with the library's 32 BLAS threads, 0.71 s with 4, and the run 7.14 against 5.0-5.1 s (4.90 s with 32
threads and ``OPENBLAS_THREAD_TIMEOUT=4``, which lets them sleep at once); on one A100 7.96 against 6.8-7.1 s.  The
launch settings of ``scripts/run_multi_gpu_scf.sh`` run with 4.

``auto`` (the default): the SCF loops of a run whose orbitals the GPU solves (``backend_info.selected == "cupy"``)
take at most :data:`AUTO_THREADS` BLAS threads, where no variable names the count of the library
(``OPENBLAS_NUM_THREADS``, ``GOTO_NUM_THREADS``, ``MKL_NUM_THREADS``, ``BLIS_NUM_THREADS``: a launch that names one
keeps it); the count of before is restored after each loop.  A positive integer: that many threads in those loops,
whatever the variables say.  ``keep``: the library's count, as before.  The BLAS sums of a step can then be summed in
another order (energies of k06 1e-8 Ry apart), so ``keep`` restores the former bits.  The CPU backends keep their own
rule (``PARSEC_CPU_SECTOR_BLAS_THREADS``).  Another value is an error when the loop starts.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any, Iterator

SWITCH = "PARSEC_GPU_BLAS_THREADS"
#: The BLAS threads of an SCF loop on the GPU under ``auto``: those of the launch settings of the MPI runner.
AUTO_THREADS = 4
#: Variables in which a launch names the thread count of a BLAS library.
NAMED = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def gpu_blas_threads_setting() -> str | int:
    """``PARSEC_GPU_BLAS_THREADS``: ``auto`` (default), ``keep`` or a positive count (the module text)."""

    value = os.environ.get(SWITCH, "auto").strip().lower() or "auto"
    if value in {"auto", "keep"}:
        return value
    if value.isdigit() and int(value) >= 1:
        return int(value)
    raise ValueError(f"{SWITCH} must be auto, keep or a positive integer, not {value!r}")


def wanted_threads(setting, available: int, environ=None) -> int | None:
    """The BLAS threads of an SCF loop on the GPU, or ``None`` to leave the library as it is.

    ``available``: the largest count the loaded libraries report."""

    environ = os.environ if environ is None else environ
    if setting == "keep" or int(available) < 1:
        return None
    if isinstance(setting, int):
        return int(setting)
    if any(str(environ.get(name, "")).strip() for name in NAMED):
        return None
    wanted = min(AUTO_THREADS, int(available))
    return None if wanted >= int(available) else wanted


@contextmanager
def gpu_blas_threads(system: Any) -> Iterator[int | None]:
    """The BLAS threads of :func:`wanted_threads` while an SCF loop of ``system`` runs; yields the count set
    (``None``: unchanged)."""

    setting = gpu_blas_threads_setting()
    selected = getattr(getattr(system, "backend_info", None), "selected", None)
    if setting == "keep" or selected != "cupy":
        yield None
        return
    from .Parallel.blas import blas_threads, set_blas_threads

    previous = blas_threads()
    wanted = wanted_threads(setting, max(previous.values(), default=0))
    if wanted is None or not set_blas_threads(wanted):
        yield None
        return
    try:
        yield wanted
    finally:
        restore_blas_threads(previous)


def restore_blas_threads(previous: dict) -> None:
    """Give every library in ``previous`` (what ``Parallel.blas.blas_threads`` returned before the loop) its count
    back; a library that the loop loaded keeps the count it started with."""

    import ctypes

    from .Parallel import blas

    for path, library in blas._libraries():
        if path not in previous:
            continue
        for name in blas._SETTERS:
            function = getattr(library, name, None)
            if function is None:
                continue
            try:
                function.argtypes = [ctypes.c_int]
                function.restype = None
                function(max(1, int(previous[path])))
            except Exception:  # noqa: BLE001 - a library that refuses is left as it is
                continue
