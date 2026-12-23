"""Offline acceptance tests for the installed CLI and legacy local data."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tabcompass._cli import main
from tabcompass._storage_home import model_cache
from tabcompass.study import Experiments


class AnalysisCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        env = patch.dict(os.environ, TABBENCH_HOME=tmp.name,
                         TABBENCH_HISTORY=str(self.home / "工作 记录"),
                         TABBENCHR_CACHE_DIR=str(self.home / "models"),
                         TABBENCH_INSTALL_MISSING="0")
        env.start()
        self.addCleanup(env.stop)

    def call(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main([*map(str, args), "--json"])
        self.assertEqual(status, code, err.getvalue())
        if code:
            self.assertTrue(err.getvalue())
            return err.getvalue()
        return json.loads(out.getvalue())

    def test_datasets_and_inspect(self):
        self.assertIn("iris", {row["id"] for row in self.call("datasets", "--task", "classification")})
        self.assertTrue(all(row["available"] for row in self.call("datasets")))
        source = self.home / "数据.csv"
        source.write_text("key,y\nprivate,4\nanother,\n", encoding="utf-8")
        report = self.call("inspect", source)
        self.assertEqual(report["columns"][1]["missing"], 1)
        self.assertNotIn("private", str(report))
        self.call("evaluate", "--file", source, code=1)
        self.call("evaluate", "--file", source, "--task", "classification", "--target", "z", code=1)
        self.call("uq", "iris", code=1)
        self.call("uq", "uci_9", "--bootstrap", "5", code=1)

    def test_compare_and_protect_existing_file(self):
        dest = self.home / "report.json"
        report = self.call("evaluate", "iris", "--models", "linear", "tree", "--device", "cpu",
                           "--predictions", "--output", dest)
        self.assertEqual(report, json.loads(dest.read_text("utf-8")))
        self.assertEqual(report["task"], "classification")
        self.assertTrue(all(row["status"] == "ok" for row in report["scores"]))
        self.assertEqual(len(report["predictions"]), 2 * report["n_test"])
        self.assertIn("already exists", self.call("datasets", "--output", dest, code=1))
        self.assertEqual(report, json.loads(dest.read_text("utf-8")))
        self.assertFalse(Experiments().path.exists())

    def test_regression_file(self):
        from tabcompass import tab_dataset
        source = self.home / "data.csv"
        tab_dataset("uci_9").assign(leak="ignore").to_csv(source, index=False)
        report = self.call("evaluate", "--file", source, "--task", "regression", "--target", "mpg",
                           "--models", "linear", "--ignore", "leak")
        self.assertGreater(report["scores"][0]["rmse"], 0)

    def test_separate_prediction_files(self):
        train = self.home / "train.csv"
        test = self.home / "test.csv"
        train.write_text("x,y\n" + "".join(f"{x},{x*2}\n" for x in range(30)), encoding="utf-8")
        test.write_text("x,id\n4,private\n", encoding="utf-8")
        args = ["predict", "--train", train, "--target", "y", "--task", "regression", "--test"]
        report = self.call(*args, test)
        self.assertEqual(report["n_test"], 1)
        self.assertEqual(report["columns"], ["row", "prediction_linear"])
        self.assertNotIn("private", str(report))
        self.call(*args, train, code=1)

    def test_held_out_intervals(self):
        for method in ("split-conformal", "tabcuq"):
            options = ["--bootstrap", "5"] if method == "tabcuq" else ["--calibration-size", "50"]
            data = self.call("uq", "uci_9", "--method", method, "--rows", "2,5-6",
                             "--device", "cpu", *options)
            self.assertEqual([r["row"] for r in data["curve"]], [2, 5, 6])
            self.assertTrue(all(r["lower"] <= r["upper"] for r in data["curve"]))
            self.assertEqual(data.get("empirical_coverage") is not None, method == "split-conformal")

    def test_history_read_only_and_legacy_overrides(self):
        store = Experiments()
        self.assertEqual(self.call("history"), [])
        self.assertFalse(store.path.exists())
        self.assertEqual(model_cache(), self.home / "models")
        for i in range(2):
            key = store.save(dict(task="regression", target="y", models=["tree"], split_mode="random"),
                             dict(dataset="test"), dict(primary_metric="rmse", recommendation=None, n_splits=1))
        before = store.path.read_bytes()
        self.assertEqual([r["id"] for r in self.call("history", "--limit", 1)], [key])
        self.assertEqual(before, store.path.read_bytes())
        self.call("history", "--limit", 0, code=1)
