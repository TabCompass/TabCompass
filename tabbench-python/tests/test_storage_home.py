"""Offline checks for the shared Python/R storage policy."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tabcompass import _storage_home as storage
from tabcompass import _runtime, _foundation_weights, catalog_adapters, model_storage, removal_plan, remove_model


class StorageHomeTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.config = self.base / "settings" / "storage-home.txt"
        self.old = self.base / "old"
        self.old.mkdir()
        self.home = self.base / "工作区 with space"
        for target, value in (("preference_file", self.config), ("default_cache", self.old)):
            p = patch.object(storage, target, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("TABBENCHR_CACHE_DIR", "TABBENCH_HOME", "TABBENCH_LAUNCH_HOME"):
            os.environ.pop(k, None)
        self.addCleanup(storage._configured.cache_clear)
        storage.set_home(self.home)

    def test_new_files_and_child_processes_follow_home(self):
        root = self.home / "models"
        self.assertEqual(_runtime.cache_root(), root)
        self.assertEqual(storage.read_roots(root), (root, self.old))
        env = storage.download_env({"HF_HOME": "user_credentials"})
        self.assertEqual(env["HF_HOME"], "user_credentials")
        for key in ("TMP", "TMPDIR", "TEMP", "HF_HUB_CACHE", "HF_XET_CACHE", "PIP_CACHE_DIR", "TORCH_HOME"):
            self.assertTrue(Path(env[key]).is_relative_to(self.home))
        self.assertEqual(Path(env["TMP"]), self.home / "tmp")
        self.assertEqual(storage._read(self.config), (self.home,))
        with self.assertRaises(ValueError):
            storage.set_home("relative")
        with self.assertRaises(ValueError):
            storage.set_home(self.old / "nested")

    def test_explicit_cache_preserves_isolation(self):
        other = self.base / "isolated"
        with patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(other)):
            self.assertEqual(storage.model_cache(), other)
            self.assertEqual(storage.read_roots(other), (other,))
        with patch.dict(os.environ, TABBENCH_HOME=str(other)):
            self.assertEqual(storage.model_cache(), other / "models")
            self.assertEqual(storage.read_roots(other / "models"), (other / "models",))

    def test_legacy_catalog_read_no_install_to_old_root(self):
        old = self.old / "catalog-v1"
        record = old / "verified/tabpfn_3_5/regression-cpu.json"
        record.parent.mkdir(parents=True)
        record.write_text("{}", encoding="utf-8")
        args = ("tabpfn_3_5", "regression", "cpu")
        self.assertEqual(catalog_adapters._paths(*args)[0], old)
        self.assertEqual(catalog_adapters._paths(*args, installing=True)[0], self.home / "models/catalog-v1")
        self.assertEqual(catalog_adapters._paths(args[0], "classification", "cpu")[0], self.home / "models/catalog-v1")
        with patch.object(_runtime, "_installed_info", return_value={}), patch.object(
                _runtime, "_info", side_effect=lambda root, dev: {"backends":["tabicl"]} if root == self.old else {}):
            self.assertEqual(_runtime.resolve_runtime("cpu", model="tabicl")[0], _runtime._python(self.old,"cpu"))

    def test_weight_fallback_is_read_only_and_old_removal_is_scoped(self):
        name = _foundation_weights.CHECKPOINTS["regression"][0]
        old = self.old / "weights" / name
        old.parent.mkdir()
        old.write_bytes(b"old")
        current = self.home / "models/weights" / name
        self.assertEqual(storage.existing_file(current), old)
        current.parent.mkdir(parents=True)
        current.write_bytes(b"new")
        self.assertEqual(storage.existing_file(current), current)
        report = model_storage()
        self.assertEqual(report["bytes"], 6)
        self.assertEqual(len(report["models"]), 2)
        key = next(row["id"] for row in report["models"] if row["previous"])
        with self.assertRaises(ValueError):
            removal_plan("old-imaginary:tabicl")
        plan = removal_plan(key)
        self.assertEqual(plan["cache"], str(self.old))
        with self.assertRaises(ValueError):
            remove_model("tabicl", plan["token"])
        remove_model(key, plan["token"])
        self.assertEqual(current.read_bytes(), b"new")
        self.assertFalse(old.exists())

    def test_reselection_preserves_previous_paths(self):
        root = storage.model_cache()
        root.mkdir()
        other = self.base / "other"
        storage.set_home(other)
        self.assertEqual(storage.read_roots(storage.model_cache()), (other / "models", root, self.old))
        storage.set_home(self.home)
        self.assertEqual(storage.model_cache(), root)
        self.assertEqual(storage._read(self.config), (self.home, other))

    def test_automatic_windows_choice_is_persisted(self):
        if os.name != "nt":
            self.skipTest("Windows volume selection")
        choice = self.base / "drive"
        with patch.object(storage, "preference_file", return_value=self.base / "first/storage-home.txt"), \
                patch.object(storage, "_windows_home", return_value=choice) as probe:
            self.assertEqual(storage.model_cache(), choice / "models")
            storage._configured.cache_clear()
            self.assertEqual(storage.model_cache(), choice / "models")
            probe.assert_called_once()
        with patch.object(storage, "preference_file", return_value=self.base / "limited/storage-home.txt"), \
                patch.object(storage, "_windows_home", return_value=None):
            self.assertEqual(storage.model_cache(), self.old)
