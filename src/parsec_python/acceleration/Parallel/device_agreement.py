"""One kind of device on every rank of an MPI run.

Every rank of an MPI run repeats the SCF driver (:mod:`.mpi`): the exchange-correlation and Hartree steps, the mixer
and the occupations run on every rank, on the CUDA device of the rank where it has one and on the host where it has
none.  Sums on a GPU and on a CPU differ in their last bits, so a run whose ranks compute on different kinds of device
parts ways after a few iterations: the checksum of the effective potentials that every k-point solve compares
(:meth:`.mpi.MPIContext.check_equal`, relative tolerance 1e-9) stops it, after minutes of work (a spin-orbit Au pair
with one rank under ``PARSEC_DEVICE=cpu``: iteration 16, -6292.408092893 against -6292.408080117 Ry).  The command
line therefore asks the ranks before the input is read (:func:`mixed_device_message`) and stops a run whose ranks
disagree with an input error that says how to launch it.  A run whose ranks agree is not changed.
"""

from __future__ import annotations


def process_device_kind() -> str:
    """``gpu`` where this process computes on a CUDA device (CuPy with a device, and neither ``PARSEC_DEVICE=cpu`` nor
    the ``--device cpu`` that sets it), else ``cpu``."""

    from ..resources import device_policy

    if device_policy() == "cpu":
        return "cpu"
    try:
        from ..backends.cupy import require_cupy

        require_cupy()
    except Exception:  # noqa: BLE001 - no CuPy, or no usable device: the host
        return "cpu"
    return "gpu"


def _ranks_text(ranks: list[int]) -> str:
    """``0, 2-5, 7`` for the ranks ``[0, 2, 3, 4, 5, 7]``."""

    pieces: list[str] = []
    start = previous = None
    for rank in sorted(ranks):
        if start is None:
            start = previous = rank
        elif rank == previous + 1:
            previous = rank
        else:
            pieces.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = rank
    if start is not None:
        pieces.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(pieces)


def mixed_device_message(comm, kind: str | None = None) -> str | None:
    """``None`` where every rank of ``comm`` (an mpi4py communicator) computes on the same kind of device
    (:func:`process_device_kind`, or ``kind`` for this rank), else the message of the input error.  Collective: every
    rank calls it at the same place and receives the same answer."""

    if comm is None or int(comm.Get_size()) == 1:
        return None
    kinds = list(comm.allgather(process_device_kind() if kind is None else str(kind)))
    if len(set(kinds)) == 1:
        return None
    gpu = [rank for rank, value in enumerate(kinds) if value == "gpu"]
    cpu = [rank for rank, value in enumerate(kinds) if value != "gpu"]
    return (
        f"the MPI ranks compute on different devices (a CUDA device on rank(s) {_ranks_text(gpu)}, the CPU on rank(s) "
        f"{_ranks_text(cpu)}): every rank repeats the SCF driver, whose sums on a GPU and on a CPU differ in their last "
        "bits, so the ranks would part ways after a few iterations. Give every rank a CUDA device (one GPU per rank: "
        "the GPU binding of the launcher or CUDA_VISIBLE_DEVICES of each rank), or run every rank on the CPU "
        "(--device cpu, or PARSEC_DEVICE=cpu on every rank)"
    )


__all__ = ["mixed_device_message", "process_device_kind"]
