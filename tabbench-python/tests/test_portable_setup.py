"""Platform routing, isolated build dependencies and verifiable dataset adjustments."""
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tabcompass import _fire_build as build, _tables, foundation, platform_support
from tabcompass._validation import fold_plan


class PortableSetup(unittest.TestCase):
    def test_xgboost_uses_only_worker_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sklearn" / ".dylibs"
            folder.mkdir(parents=True)
            (folder / "libomp.dylib").touch()
            spec = SimpleNamespace(origin=str(folder.parent / "__init__.py"))
            key = "DYLD_FALLBACK_LIBRARY_PATH"
            old = {key: "/keep"}
            with patch.object(platform_support.sys, "platform", "darwin"), \
                    patch.object(platform_support, "find_spec", return_value=spec):
                env = platform_support.estimator_env("xgboost", old)
                self.assertEqual(old, {key: "/keep"})
                self.assertTrue(env[key].endswith(str(folder.resolve())))
                self.assertEqual(platform_support.estimator_env("catboost", old), old)
                (folder / "libomp.dylib").unlink()
                self.assertEqual(platform_support.estimator_env("xgboost", old), old)

    def test_tabicl_cpu_exception_is_task_and_platform_specific(self):
        with patch("tabcompass._runtime.apple_silicon", return_value=True):
            for device in ("mps", "auto"):
                self.assertEqual(foundation._task_device("tabicl", "regression", device), "cpu")
                self.assertEqual(foundation._task_device("tabicl", "classification", device), device)
                self.assertEqual(foundation._task_device("tabdpt", "regression", device), device)
        with patch("tabcompass._runtime.apple_silicon", return_value=False):
            for device in ("auto", "cpu", "cuda", "mps"):
                self.assertEqual(foundation._task_device("tabicl", "regression", device), device)

    def test_compiler_reuse_and_failed_setup_leave_no_temporary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            with patch.object(build, "_works", return_value=True), patch.object(build, "_unpack") as download:
                build.ensure(prefix)
                download.assert_not_called()
            with patch.object(build.sysconfig, "get_config_var", return_value=build.TRIPLET), \
                    patch.object(build, "_works", return_value=False), \
                    patch.object(build, "_unpack"), patch.object(Path, "is_file", return_value=True):
                with self.assertRaises(RuntimeError):
                    build.ensure(prefix)
            self.assertFalse(list(prefix.iterdir()))

    def test_uci_149_exact_source_corrected_before_sampling(self):
        raw = b"f1,f2,class\n" + b"12,34,van\n" * 752 + b",123,204\n"
        sig = {len(raw): (hashlib.sha256(raw).hexdigest(), "uci_149")}
        with patch.dict(_tables._UCI_ORIGINALS, sig):
            for n in (None, 753):
                frame = _tables.read_stream(io.BytesIO(raw), "test.csv", sample_rows=n)[0]
                self.assertEqual(frame.iloc[-1].tolist(), [123, 204, "bus"])
            frame = _tables.read_stream(io.BytesIO(raw.replace(b"123", b"321")), "test.csv")[0]
            self.assertEqual(frame.iloc[-1]["class"], "204")

    def test_singletons_train_only_without_overlap(self):
        y = np.array(["a", "b", "c", "a", "b", "d"])
        for train, test in fold_plan(y, "classification", "repeated", .75, 12, 3, None, "high", None):
            self.assertEqual(sorted(np.r_[train, test]), list(range(len(y))))
            self.assertEqual(sorted(y[test]), ["a", "b"])
            self.assertEqual(sorted(y[train]), ["a", "b", "c", "d"])
        with self.assertRaises(ValueError):
            list(fold_plan(y[:4], "classification", "random", .75, 42, 1, None, "high", None))
