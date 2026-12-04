"""One kind of device on every rank of an MPI run (``Parallel/device_agreement.py``): ranks that compute on a GPU and
on the CPU stop at the command line with an input error, on every rank; ranks that agree run as before."""

from __future__ import annotations

import argparse
import io
import os
import unittest
from contextlib import redirect_stderr
from unittest import mock

from parsec_python.acceleration.Parallel import device_agreement as agreement


class _Communicator:
    """``allgather`` of a run whose other ranks hold ``others``."""

    def __init__(self, others, rank=0):
        self.others = list(others)
        self.rank = rank

    def Get_size(self):
        return len(self.others) + 1

    def allgather(self, value):
        values = list(self.others)
        values.insert(self.rank, value)
        return values


class _Context:
    def __init__(self, comm):
        self.comm = comm
        self.size = comm.Get_size()
        self.rank = comm.rank
        self.is_root = comm.rank == 0


class DeviceAgreementTests(unittest.TestCase):
    def test_ranks_that_agree_pass(self) -> None:
        self.assertIsNone(agreement.mixed_device_message(None, "gpu"))
        self.assertIsNone(agreement.mixed_device_message(_Communicator([]), "cpu"))
        self.assertIsNone(agreement.mixed_device_message(_Communicator(["gpu", "gpu", "gpu"]), "gpu"))
        self.assertIsNone(agreement.mixed_device_message(_Communicator(["cpu"]), "cpu"))

    def test_mixed_ranks_are_named(self) -> None:
        message = agreement.mixed_device_message(_Communicator(["cpu", "gpu", "gpu", "cpu", "cpu"]), "gpu")
        self.assertIn("a CUDA device on rank(s) 0, 2-3, the CPU on rank(s) 1, 4-5", message)
        self.assertIn("--device cpu", message)
        # every rank receives the same answer
        other = agreement.mixed_device_message(_Communicator(["gpu", "gpu", "gpu", "cpu", "cpu"], rank=1), "cpu")
        self.assertEqual(message, other)

    def test_the_kind_of_this_process(self) -> None:
        with mock.patch.dict(os.environ, {"PARSEC_DEVICE": "cpu"}):
            self.assertEqual(agreement.process_device_kind(), "cpu")
        from parsec_python.acceleration.backends import cupy as cupy_backend

        with mock.patch.dict(os.environ, {"PARSEC_DEVICE": "auto"}):
            with mock.patch.object(cupy_backend, "require_cupy", side_effect=cupy_backend.CuPyUnavailableError("none")):
                self.assertEqual(agreement.process_device_kind(), "cpu")
            with mock.patch.object(cupy_backend, "require_cupy", return_value=(None, None)):
                self.assertEqual(agreement.process_device_kind(), "gpu")

    def test_the_command_line_stops_mixed_ranks(self) -> None:
        from parsec_python.acceleration import cli
        from parsec_python.acceleration.Parallel import mpi

        arguments = argparse.Namespace(dry_run=False)
        for rank, kind, others, expected in (
            (0, "gpu", ["cpu"], 2),
            (1, "cpu", ["gpu"], 2),
            (0, "gpu", ["gpu"], None),
            (0, "cpu", ["cpu", "cpu"], None),
        ):
            with self.subTest(rank=rank, kind=kind, others=others):
                context = _Context(_Communicator(others, rank=rank))
                captured = io.StringIO()
                with mock.patch.dict(os.environ, {mpi.MPI_ENV: "1"}), mock.patch.object(
                    mpi, "context", return_value=context
                ), mock.patch.object(agreement, "process_device_kind", return_value=kind), redirect_stderr(captured):
                    status = cli._mpi_device_status(arguments)
                self.assertEqual(status, expected)
                # rank 0 says why; the other ranks are silent
                self.assertEqual("Input error: the MPI ranks compute on different devices" in captured.getvalue(),
                                 expected is not None and rank == 0)
        # not an MPI run, or a dry run: no question to the ranks
        with mock.patch.dict(os.environ, {mpi.MPI_ENV: "0"}):
            self.assertIsNone(cli._mpi_device_status(arguments))
        with mock.patch.dict(os.environ, {mpi.MPI_ENV: "1"}), mock.patch.object(mpi, "context") as context:
            self.assertIsNone(cli._mpi_device_status(argparse.Namespace(dry_run=True)))
            context.assert_not_called()


if __name__ == "__main__":
    unittest.main()
