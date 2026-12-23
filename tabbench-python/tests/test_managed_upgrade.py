"""Offline lock, interrupted update and local distribution tests."""
import importlib.util
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabcompass import _managed as setup
from tabcompass._session import singleton

LIGHT = Path(__file__).resolve().parents[2] / "TabBench-demo/lightweight"


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        env = patch.dict(os.environ, TABBENCH_LAUNCH_HOME=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def test_no_writes_when_edition_owns_lock(self):
        for edition in ("R", "Python"):
            with singleton(edition), self.assertRaisesRegex(ValueError, "busy"), setup.protect():
                self.fail("active workbench not protected")

    def test_same_version_update_needs_matching_files_and_receipt(self):
        marker = self.root / ".tabcompass-wheel"
        package = self.root / "tabcompass"
        package.mkdir()
        payload = package / "entry.py"
        payload.write_bytes(b"original")
        digest = sha256(b"tabcompass/entry.py\0" + sha256(b"original").digest()).hexdigest()
        with patch.dict(setup._INTERNAL_10_RECEIPTS, {"known": digest, "other": "0" * 64}):
            for value in ("other", "unknown"):
                marker.write_text(value)
                self.assertFalse(setup._prior_internal_10(self.root, marker))
            marker.write_text("known")
            self.assertTrue(setup._prior_internal_10(self.root, marker))
            payload.write_bytes(b"edited locally")
            self.assertFalse(setup._prior_internal_10(self.root, marker))

    def test_command_line_model_job_blocks_update(self):
        from tabcompass._model_lock import model_access
        with patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.root / "models")):
            with model_access(self.root / "models"), self.assertRaisesRegex(ValueError, "busy"), setup.protect():
                self.fail("updating while a CLI or R job owns the model lock")

    def test_recover_any_partial_switch(self):
        for count in range(5):
            folder = self.root / str(count)
            site = folder / "site"
            old, new = "tabcompass-1.0.0.dist-info", "tabcompass-1.0.1.dist-info"
            for name in ("tabcompass", old):
                (site/name).mkdir(parents=True)
                (site/name/"old").touch()
            pending = folder / ".tabcompass-pending"
            pending.mkdir()
            setup.write_marker(pending/"state.json", json.dumps(dict(old=old, new=new, marker="before")))
            for name in ["tabcompass",old][:count]:
                (site/name).replace(pending/name)
            for name in ["tabcompass",new][:max(0,count-2)]:
                (site/name).mkdir()
            setup.restore(site, pending)
            self.assertEqual((folder/".tabcompass-wheel").read_text(), "before")
            self.assertFalse((site/new).exists())
            self.assertTrue(all((site/n/"old").is_file() for n in ("tabcompass",old)))

    def release_builder(self):
        if not LIGHT.is_dir():
            self.skipTest("release tools in source checkout")
        with patch.object(sys, "path", [str(LIGHT), *sys.path]):
            spec = importlib.util.spec_from_file_location("tb_builder", LIGHT / "build_release.py")
            builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(builder)
        return builder

    def test_independent_release_history_and_drafts(self):
        builder = self.release_builder()
        self.assertEqual(builder.LEDGER, LIGHT / "tabcompass-releases.json")
        self.assertTrue(builder.LEDGER.is_file())
        legacy = self.root / "published.json"
        original = json.dumps({"1.0.0": sha256(b"old TabBench").hexdigest()})
        legacy.write_text(original)
        ledger = self.root / builder.LEDGER.name
        ledger.write_text("{}")

        def fake_build(stage, dist, *args):
            (dist / (builder.NAME + "-Start.zip")).write_bytes(b"TabCompass")

        def run(flag, subdir):
            args = ["build_release.py", "--starter-only", flag, "--out", str(self.root / subdir)]
            with patch.object(sys, "argv", args):
                builder.main()

        with patch.object(builder, "ROOT", self.root), patch.object(builder, "HERE", self.root), \
                patch.object(builder, "LEDGER", ledger), \
                patch.object(builder, "VERSION", "1.0.0"), patch.object(builder, "build", fake_build):
            with self.assertRaisesRegex(ValueError, "read-only"):
                builder.check_next(legacy, "1.0.1")
            run("--draft", "preview")
            self.assertEqual(ledger.read_text(), "{}")
            run("--record-release", "first")
            with self.assertRaisesRegex(ValueError, "already released"):
                run("--record-release", "again")
            run("--draft", "retest")
        self.assertEqual(legacy.read_text(), original)
        self.assertEqual(json.loads(ledger.read_text()), {"1.0.0": sha256(b"TabCompass").hexdigest()})
        self.assertFalse((self.root / "again").exists())

    def test_patch_minor_and_numeric_ordering(self):
        builder = self.release_builder()
        ledger = self.root / builder.LEDGER.name
        ledger.write_text("{}")
        archive = self.root / "archive.zip"
        for version in ("1.0.0", "1.0.1", "1.0.9", "1.0.10", "1.1.0"):
            archive.write_text(version)
            builder.record(ledger, version, archive, self.root / f"{version}.zip")
        with self.assertRaisesRegex(ValueError, "superseded"):
            builder.check_next(ledger, "1.0.11")
        with self.assertRaisesRegex(ValueError, "Invalid release version"):
            builder.check_next(ledger, "1.2")
        ledger.write_text('{"1.1.0":"bad"}')
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            builder.check_next(ledger, "1.2.0")

    def test_release_never_overwrites_an_archive_or_reuses_version(self):
        builder = self.release_builder()
        archive = self.root / "archive.zip"
        archive.write_bytes(b"preview")
        ledger = self.root / builder.LEDGER.name
        ledger.write_text("{}")
        destination = self.root / "published.zip"
        builder.record(ledger, "1.0.0", archive, destination)
        archive.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            builder.record(ledger, "1.0.0", archive, self.root / "duplicate.zip")
        with self.assertRaises(FileExistsError):
            builder.record(ledger, "1.0.1", archive, destination)
        self.assertEqual(destination.read_bytes(), b"preview")
        self.assertEqual(list(json.loads(ledger.read_text())), ["1.0.0"])
