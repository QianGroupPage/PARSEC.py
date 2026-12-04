"""The BLAS threads of the SCF loops of a GPU run (``PARSEC_GPU_BLAS_THREADS``, ``acceleration/gpu_blas.py``)."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from parsec_python.acceleration import gpu_blas
from parsec_python.acceleration.Parallel import blas


class _Clean:
    def __init__(self, **environment):
        self.environment = environment
        self.patcher = patch.dict(os.environ)

    def __enter__(self):
        self.patcher.start()
        for name in (gpu_blas.SWITCH, *gpu_blas.NAMED):
            os.environ.pop(name, None)
        os.environ.update(self.environment)

    def __exit__(self, *exc):
        self.patcher.stop()


class SettingTests(unittest.TestCase):
    def test_values(self):
        with _Clean():
            self.assertEqual(gpu_blas.gpu_blas_threads_setting(), "auto")
        for value, expected in (("keep", "keep"), (" Auto ", "auto"), ("3", 3), ("", "auto")):
            with _Clean(PARSEC_GPU_BLAS_THREADS=value):
                self.assertEqual(gpu_blas.gpu_blas_threads_setting(), expected)
        for value in ("0", "-2", "all", "1.5"):
            with _Clean(PARSEC_GPU_BLAS_THREADS=value), self.assertRaises(ValueError):
                gpu_blas.gpu_blas_threads_setting()

    def test_the_count(self):
        self.assertEqual(gpu_blas.wanted_threads("auto", 32, {}), 4)
        self.assertIsNone(gpu_blas.wanted_threads("auto", 4, {}))
        self.assertIsNone(gpu_blas.wanted_threads("auto", 2, {}))
        # a launch that names the count keeps it, unless a number is named here
        for name in gpu_blas.NAMED:
            self.assertIsNone(gpu_blas.wanted_threads("auto", 32, {name: "16"}))
            self.assertEqual(gpu_blas.wanted_threads(2, 32, {name: "16"}), 2)
        self.assertIsNone(gpu_blas.wanted_threads("keep", 32, {}))
        self.assertIsNone(gpu_blas.wanted_threads("auto", 0, {}))


class LoopTests(unittest.TestCase):
    def _run(self, selected, **environment):
        calls = []

        def setter(count, *, previous=None):
            calls.append((count, dict(previous or {})))
            return True

        def restore(previous):
            calls.append(("restore", dict(previous)))

        system = SimpleNamespace(backend_info=SimpleNamespace(selected=selected))
        with _Clean(**environment), patch.object(blas, "blas_threads", lambda: {"libopenblas.so": 32}), \
                patch.object(blas, "set_blas_threads", setter), patch.object(gpu_blas, "restore_blas_threads", restore):
            with gpu_blas.gpu_blas_threads(system) as count:
                inside = list(calls)
        return count, inside, calls

    def test_a_gpu_loop_takes_four_and_gives_the_count_back(self):
        count, inside, calls = self._run("cupy")
        self.assertEqual(count, 4)
        self.assertEqual(inside, [(4, {})])
        self.assertEqual(calls[-1], ("restore", {"libopenblas.so": 32}))

    def test_the_restore_touches_only_the_libraries_it_changed(self):
        class Setter:
            def __init__(self):
                self.counts = []

            def __call__(self, count):
                self.counts.append(int(count))

        class Library:
            def __init__(self):
                self.openblas_set_num_threads = Setter()
                self.counts = self.openblas_set_num_threads.counts

        before, loaded = Library(), Library()
        with patch.object(blas, "_libraries", lambda: iter((("before.so", before), ("loaded.so", loaded)))):
            gpu_blas.restore_blas_threads({"before.so": 32})
        self.assertEqual(before.counts, [32])
        self.assertEqual(loaded.counts, [])

    def test_cpu_runs_keep_and_named_counts_stay(self):
        for selected, environment in (("native", {}), ("scipy", {}), ("cupy", {"PARSEC_GPU_BLAS_THREADS": "keep"}),
                                      ("cupy", {"OPENBLAS_NUM_THREADS": "8"})):
            count, inside, calls = self._run(selected, **environment)
            self.assertIsNone(count, (selected, environment))
            self.assertEqual(calls, [])

    def test_a_wrong_value_stops_the_loop_before_it_starts(self):
        with _Clean(PARSEC_GPU_BLAS_THREADS="many"), self.assertRaises(ValueError):
            with gpu_blas.gpu_blas_threads(SimpleNamespace(backend_info=SimpleNamespace(selected="cupy"))):
                pass


if __name__ == "__main__":
    unittest.main()
