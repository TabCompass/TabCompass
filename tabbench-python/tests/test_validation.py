"""Fair split and model-selection invariants for the shared R/Python evaluator."""
import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import run_benchmark, tab_dataset
from tabcompass._validation import validation_mask


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(day=np.arange(1, 21), x=np.arange(20) % 4,
                                      group=np.repeat(np.arange(10), 2),
                                      y=np.isin(np.arange(1, 21), [3, 5]).astype(int)))

    def test_boundary_is_never_moved_for_single_class(self):
        result = run_benchmark(self.data, "y", "classification", "tree", split_mode="extrapolation",
                               column_roles={"day": "time", "group": "id"}, primary_metric="accuracy")
        self.assertEqual(result["train_rows"], list(range(1, 16)))
        self.assertEqual(result["test_rows"], list(range(16, 21)))
        self.assertEqual(result["feature_columns"], ["x"])
        self.assertEqual(result["recommendation"]["metric"], "accuracy")
        row = result["folds"][0]["scores"][0]
        self.assertIsNone(row["roc_auc"])
        self.assertTrue(np.isfinite(row["brier"]))
        json.dumps(result["folds"], allow_nan=False)

    def test_explicit_cutoff_accepts_dates_and_preserves_ties(self):
        self.data["date"] = pd.to_datetime(self.data.group, unit="D", origin="2024-01-01").dt.strftime("%Y-%m-%d")
        result = run_benchmark(self.data, "y", "regression", "tree", split_mode="extrapolation",
                               split_column="date", cutoff="2024-01-04", tail="low")
        self.assertEqual(result["test_rows"], list(range(1, 9)))
        self.assertNotIn("date", result["feature_columns"])
        json.dumps(result["split"])

    @patch("tabcompass.benchmark._run_model")
    def test_multiple_modes(self, worker):
        def predict(work, job, timeout):
            with np.load(work / "data.npz") as inputs:
                self.assertEqual(inputs["train"].shape[1], 1)
                value = 0 if job["model"] == "tree" else 1
                return dict(predictions=np.full(len(inputs["test"]), value), device="cpu")
        worker.side_effect = predict
        for mode in ("repeated", "kfold", "group_kfold", "rolling"):
            with self.subTest(mode=mode):
                events = []
                result = run_benchmark(self.data, "y", "regression", ["tree", "linear"],
                                       column_roles={"day": "time", "group": "group"},
                                       split_mode=mode, n_splits=3, train_fraction=.55,
                                       progress_callback=events.append, primary_metric="mae")
                self.assertEqual(events[-1]["completed"], 6)
                self.assertEqual(len(result["folds"]), 3)
                blocks, losses = [], []
                for fold in result["folds"]:
                    train, test = fold["train_rows"], fold["test_rows"]
                    self.assertFalse(set(train) & set(test))
                    blocks.append(tuple(test))
                    losses.append(fold["scores"][0]["mae"])
                    if mode == "group_kfold":
                        group = self.data.group.to_numpy()
                        self.assertFalse(set(group[np.array(train)-1]) & set(group[np.array(test)-1]))
                    if mode == "rolling":
                        self.assertLess(max(train), min(test))
                        if fold["fold"] > 1:
                            self.assertLess(max(blocks[-2]), min(test))
                self.assertEqual(len(set(blocks)), 3)
                if mode in ("kfold", "group_kfold"):
                    self.assertEqual(sorted(i for block in blocks for i in block), list(range(1, 21)))
                self.assertEqual(result["scores"].iloc[0]["rank"], 1)
                self.assertEqual(result["scores"].iloc[0].win_rate, 1)
                self.assertAlmostEqual(result["scores"].iloc[0].mae, np.mean(losses))
                self.assertAlmostEqual(result["scores"].iloc[0].mae_std, np.std(losses, ddof=1))
                self.assertEqual(result["recommendation"]["direction"], "min")

    def test_group_tuning_uses_disjoint_groups(self):
        groups = self.data.group.to_numpy()
        mask = validation_mask(self.data.y.to_numpy(), "regression", 42, "group_kfold", "high", groups)
        self.assertFalse(set(groups[mask]) & set(groups[~mask]))

    @unittest.skipUnless(find_spec("xgboost") and find_spec("catboost"), "Optional XGBoost and CatBoost")
    def test_primary_metric_and_depth_reuse(self):
        iris = tab_dataset("iris")
        args = dict(data=iris, target="Species", task="classification", models=["xgboost", "catboost"])
        result = run_benchmark(**args, primary_metric="macro_f1", tune=True)
        self.assertTrue(result["scores"].status.eq("ok").all(), result["scores"].message)
        self.assertTrue(result["scores"].validation_metric.eq("macro_f1").all())
        self.assertEqual(result["recommendation"]["metric"], "macro_f1")
        self.assertEqual(result["recommendation"]["direction"], "max")
        options = {s.model: dict(depth=int(s.tuned_depth)) for s in result["scores"].itertuples()}
        replay = run_benchmark(**args, model_options=options)
        self.assertEqual(result["probabilities"], replay["probabilities"])

    def test_failed_fold_does_not_win(self):
        def predict(work, job, timeout):
            if job["model"] == "tree" and worker.call_count == 3:
                raise RuntimeError("No prediction")
            return dict(predictions=np.zeros(10), device="cpu")
        with patch("tabcompass.benchmark._run_model", side_effect=predict) as worker:
            result = run_benchmark(self.data, "y", "regression", ["tree", "linear"], split_mode="kfold", n_splits=2)
        self.assertEqual(result["scores"].iloc[0].successful_folds, 1)
        self.assertTrue(np.isnan(result["scores"].iloc[0]["rank"]))
        self.assertEqual(result["recommendation"]["tied_models"], ["linear"])
