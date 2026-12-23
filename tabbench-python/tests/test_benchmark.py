import io
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import run_benchmark, tab_dataset, tab_datasets
from tabcompass.web import create_app
from tabcompass._process import run_worker


# One-based original file positions, obtained independently with the R package.
R_TEST_ROWS = {
    "iris": [
        1, 2, 10, 13, 14, 17, 18, 24, 26, 29, 46, 47, 48, 51, 54, 58, 61, 65,
        66, 70, 72, 73, 76, 86, 94, 97, 106, 110, 112, 114, 116, 118, 119, 121,
        126, 133, 140, 146, 148,
    ],
}


class BenchmarkTest(unittest.TestCase):
    def test_catalogue_baselines_and_r_holdouts(self):
        catalogue = tab_datasets()
        self.assertTrue({"iris", "wine", "digits", "uci_165", "palmer_penguins"} <= set(tab_datasets(True).id))
        for row in catalogue.itertuples():
            with self.subTest(dataset=row.id):
                data = tab_dataset(row.id)
                self.assertEqual(data.shape, (row.n, row.p + 1))
                self.assertEqual(data.isna().sum().sum(), row.missing)
                if row.id not in R_TEST_ROWS:
                    continue
                models = ["linear", "tree", "random_forest", "boosting"]
                result = run_benchmark(data, row.target, row.task, models)
                scores = result["scores"].set_index("model")
                self.assertEqual(set(scores.index), set(models))
                self.assertTrue(scores.status.eq("ok").all(), scores.message.to_dict())
                test_rows = result["test_rows"]
                self.assertFalse(set(result["train_rows"]).intersection(test_rows))
                if row.id in R_TEST_ROWS:
                    self.assertEqual(test_rows, R_TEST_ROWS[row.id])
                for model, group in result["predictions"].groupby("model"):
                    self.assertEqual(group.row_id.tolist(), test_rows)
                    self.assertTrue(group.predicted.notna().all())
                    if row.task == "classification":
                        expected = (group.actual == group.predicted).mean()
                        self.assertAlmostEqual(expected, scores.loc[model, "accuracy"])
                        probabilities = result["probabilities"][model]
                        class_idx = [probabilities["classes"].index(label) for label in group.actual]
                        values = np.asarray(probabilities["values"])
                        self.assertTrue(np.allclose(values.sum(axis=1), 1))
                        expected_loss = -np.log(np.maximum(values[np.arange(len(values)), class_idx],
                                                           np.finfo(float).eps)).mean()
                        self.assertAlmostEqual(expected_loss, scores.loc[model, "log_loss"])
                    else:
                        expected = np.sqrt(np.mean((group.actual - group.predicted) ** 2))
                        self.assertAlmostEqual(expected, scores.loc[model, "rmse"])
                metric = "log_loss" if row.task == "classification" else "rmse"
                self.assertAlmostEqual(result["recommendation"]["value"], scores[metric].min())

    def test_unseen_category_missing_test_features_and_original_rows(self):
        frame = pd.DataFrame({
            "x": np.arange(40, dtype=float), "group": ["A", "B"] * 20,
            "y": ["cat", "dog"] * 20,
        }, index=np.arange(100, 140))
        frame.iloc[:2, 2] = [None, " "]
        initial = run_benchmark(frame, "y", "classification", ["linear"])
        test_rows = initial["test_rows"]
        self.assertEqual(initial["omitted_rows"], 2)
        self.assertEqual(sorted(initial["train_rows"] + test_rows), list(range(3, 41)))
        test_idx = np.array(test_rows) - 1
        frame.iloc[test_idx, 1] = "only-in-test"
        frame.iloc[test_idx, 0] = np.nan
        missing = run_benchmark(frame, "y", "classification", ["linear"])
        frame.iloc[test_idx, 0] = frame.iloc[np.array(initial["train_rows"]) - 1].x.median()
        imputed = run_benchmark(frame, "y", "classification", ["linear"])
        self.assertEqual(missing["scores"].iloc[0].status, "ok")
        pd.testing.assert_frame_equal(missing["predictions"], imputed["predictions"])

    def test_foundation_failure_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as empty, patch.dict(os.environ, TABBENCHR_CACHE_DIR=empty):
            result = run_benchmark(tab_dataset("iris"), "Species", "classification", ["tabicl", "tree"], device="cpu",
                                   model_options={"tabicl": {"weights_path": "unsupported.safetensors"}})
        scores = result["scores"].set_index("model")
        self.assertEqual(scores.loc["tabicl", "status"], "error")
        self.assertTrue(scores.loc["tabicl", "message"])
        self.assertEqual(scores.loc["tree", "status"], "ok")
        self.assertEqual(result["predictions"].model.unique().tolist(), ["tree"])

    def test_extrapolation_keeps_equal_values_together(self):
        data = pd.DataFrame({"ordered": np.repeat(np.arange(12.0), 2), "target": ["a", "b"] * 12})
        data.loc[0, "ordered"] = np.nan
        for tail in ("high", "low"):
            with self.subTest(tail=tail):
                result = run_benchmark(data, "target", "classification", "linear", split_mode="extrapolation",
                                       split_column="ordered", tail=tail, train_fraction=0.65)
                self.assertEqual(result["dropped_rows"], [1])
                train = data.iloc[np.array(result["train_rows"]) - 1]
                test = data.iloc[np.array(result["test_rows"]) - 1]
                self.assertEqual(set(train.target), set(test.target))
                if tail == "high":
                    self.assertLess(train.ordered.max(), test.ordered.min())
                else:
                    self.assertGreater(train.ordered.min(), test.ordered.max())
                self.assertEqual(result["recommendation"]["metric"], "roc_auc")
        data["target"] = np.where(data["ordered"] > 5, "high", "low")
        # A one-class test period is valid. Its ROC AUC is undefined.
        result = run_benchmark(data, "target", "classification", "tree", split_mode="extrapolation",
                               split_column="ordered")
        self.assertEqual(result["scores"].iloc[0].status, "ok")
        self.assertTrue(np.isnan(result["scores"].iloc[0].roc_auc))
        self.assertTrue(np.isfinite(result["scores"].iloc[0].brier))
        with self.assertRaises(ValueError):
            run_benchmark(data, "target", "classification", "tree", split_mode="extrapolation",
                          split_column="ordered", cutoff=4)

    def test_deadline_no_recommendation(self):
        data = tab_dataset("iris")
        def short_run(_):
            result = run_benchmark(data, "Species", "classification", "tree", timeout_seconds=0.01)
            self.assertEqual(result["scores"].iloc[0].status, "timeout")
            self.assertIsNone(result["recommendation"])
            self.assertTrue(result["predictions"].empty)
        with tempfile.TemporaryDirectory() as scratch, patch.object(tempfile, "tempdir", scratch):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(short_run, range(12)))
            self.assertEqual(list(Path(scratch).iterdir()), [])

    def test_deadline_kills_descendants(self):
        # The grandchild would write a file after the model's deadline.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            script = (
                "import subprocess,sys,time\n"
                "from pathlib import Path\n"
                "child = 'import sys,time; from pathlib import Path; "
                "Path(sys.argv[1]).touch(); time.sleep(2); Path(sys.argv[2]).touch()'\n"
                "subprocess.Popen([sys.executable, '-c', child, sys.argv[1], sys.argv[2]])\n"
                "time.sleep(20)\n"
            )
            (path / "hang_model.py").write_text(script, encoding="utf-8")
            ready, leaked = path / "spawned", path / "leaked"
            with (path / "log").open("wb") as log, self.assertRaises(subprocess.TimeoutExpired):
                run_worker("hang_model", [str(ready), str(leaked)], 1.5, log, dict(os.environ, PYTHONPATH=tmp))
            self.assertTrue(ready.exists(), "The deadline test must launch a descendant.")
            time.sleep(2.1)
            self.assertFalse(leaked.exists(), "A child survived the timeout.")


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def upload(self, route, filename, blob, **settings):
        return self.client.post(
            route, data=dict(dataset="upload", file=(io.BytesIO(blob), filename), **settings),
            headers={"X-TabCompass": "1"},
        )

    def test_tsv_preview_and_user_csv_benchmark(self):
        data = tab_dataset("iris").rename(columns={"Species": "类别"})
        tsv = data.to_csv(index=False, sep="\t").encode("utf-8-sig")
        preview = self.upload("/preview", "花.tsv", tsv)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json["columns"], list(data))
        self.assertEqual(preview.json["n"], 150)
        run = self.upload("/run", "花.csv", data.to_csv(index=False).encode("utf-8"),
                          target="类别", task="classification", model="tree", fraction=".75", seed="42")
        self.assertEqual(run.status_code, 200)
        self.assertEqual(run.json["scores"][0]["status"], "ok")
        self.assertEqual([row["row_id"] for row in run.json["predictions"]], R_TEST_ROWS["iris"])

    def test_rejects_bad_headers_and_unsupported_type(self):
        for filename, content in (("a.csv", b"x,x\n1,2\n"), ("a.csv", b"x,\n1,2\n"),
                                  ("a.bin", b"x,y\n1,2\n")):
            with self.subTest(filename=filename, content=content):
                response = self.upload("/preview", filename, content)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.json["error"])


if __name__ == "__main__":
    unittest.main()
