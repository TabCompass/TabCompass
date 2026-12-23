"""Capacity checks must be per fitted model, never a dataset-wide upper bound."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import predict_new_data, run_benchmark
from tabcompass.benchmark import _design
from tabcompass.limits import check_model_limits, model_limits


class ModelLimitsTest(unittest.TestCase):
    def test_task_device_and_cpu_override(self):
        with patch.dict(os.environ, TABPFN_ALLOW_CPU_LARGE_DATASET="0"):
            bounds = model_limits("classification")
            self.assertEqual(bounds["tabpfn_v2"]["max_cpu_rows"], 1_000)
            self.assertNotIn("max_classes", model_limits("regression")["tabpfn_v2"])
            self.assertNotIn("xgboost", bounds)
            self.assertNotIn("catboost", bounds)
            check_model_limits("tabpfn_v2", "classification", "cpu", 1_000, 500, 10)
            check_model_limits("tabpfn_v2", "classification", "cuda", 10_000, 500, 10)
            with patch("tabcompass.limits.catalog_status", return_value={"device": "cpu"}):
                with self.assertRaisesRegex(NotImplementedError, "1,000 training rows on CPU"):
                    check_model_limits("tabpfn_v2", "classification", "auto", 1_001, 500, 10)
            with self.assertRaisesRegex(NotImplementedError, "10 training classes"):
                check_model_limits("tabforestpfn", "classification", "cpu", 100, 2, 11)
        with patch.dict(os.environ, TABPFN_ALLOW_CPU_LARGE_DATASET="1"):
            check_model_limits("tabpfn_v2", "classification", "cpu", 10_000, 500, 10)
            with self.assertRaisesRegex(NotImplementedError, "10,000 training rows"):
                check_model_limits("tabpfn_v2", "classification", "cpu", 10_001, 500, 10)

    def test_large_tables_skip_only_incompatible_models(self):
        x = np.arange(100_000)
        data = pd.DataFrame(dict(x=x, y=2 * x))
        models = ["tabpfn_v2", "linear"]
        result = run_benchmark(data, "y", "regression", models=models, device="cpu")
        self.assertEqual(result["scores"].status.tolist(), ["unsupported", "ok"])
        self.assertIn("75,000", result["scores"].message.iloc[0])
        self.assertEqual(result["recommendation"]["model"], "linear")
        self.assertEqual(len(result["predictions"]), 25_000)
        test = pd.DataFrame(dict(x=x + 1))
        output = predict_new_data(data, test, "y", "regression", models=models, device="cpu")
        self.assertEqual([m["status"] for m in output["models"]], ["unsupported", "ok"])
        self.assertIn("100,000", output["models"][0]["message"])
        np.testing.assert_allclose(output["predictions"].prediction_linear, 2 * test.x)

    def test_capacity_uses_the_fit_after_filtering_and_splitting(self):
        x = np.arange(1_200)
        data = pd.DataFrame(dict(x=x, y=x.astype(float)))
        with patch.dict(os.environ, TABPFN_ALLOW_CPU_LARGE_DATASET="0"):
            with patch("tabcompass.benchmark._run_model", return_value={
                    "predictions": [1.] * 300, "device": "cpu"}) as run:
                result = run_benchmark(data, "y", "regression", models="tabpfn_v2", device="cpu")
                self.assertEqual(result["scores"].status.tolist(), ["ok"])
                run.assert_called_once()
            data.loc[1_000:, "y"] = np.nan
            with patch("tabcompass.prediction._run_model", return_value={
                    "predictions": [1.] * len(data), "device": "cpu"}) as run:
                result = predict_new_data(data, data[["x"]], "y", "regression", "tabpfn_v2", device="cpu")
                self.assertEqual(result["models"][0]["status"], "ok")
                self.assertEqual(result["n_train"], 1_000)
                run.assert_called_once()

    def test_encoded_width_after_removing_constant_and_reference_levels(self):
        data = pd.DataFrame({f"x{i}": np.arange(90) for i in range(99)})
        data = data.assign(constant=1, group=["a", "b", "c"] * 30, y=["a", "b"] * 45)
        with patch("tabcompass.prediction._run_model") as run:
            output = predict_new_data(data, data.iloc[:3], "y", "classification", "tabforestpfn")
            self.assertEqual(output["models"][0]["status"], "unsupported")
            self.assertIn("101", output["models"][0]["message"])
            run.assert_not_called()
        with patch("tabcompass.prediction._run_model", return_value={
                "predictions": ["a"] * 3, "device": "cpu"}) as run:
            output = predict_new_data(data, data.iloc[:3], "y", "classification", "tabforestpfn",
                                      column_roles={"x0": "ignore"})
            self.assertEqual(output["models"][0]["status"], "ok")
            run.assert_called_once()

    def test_wide_tables_allow_models_without_feature_caps(self):
        features = pd.DataFrame({f"x{i}": np.arange(20) for i in range(501)})
        data = features.assign(y=np.arange(20))
        result = run_benchmark(data, "y", "regression", ["tree", "tabpfn_v2"], device="cpu")
        self.assertEqual(result["scores"].status.tolist(), ["ok", "unsupported"])
        self.assertIn("501", result["scores"].message.iloc[1])
        output = predict_new_data(data, features, "y", "regression", "tree")
        self.assertEqual(output["models"][0]["status"], "ok")

    def test_one_hot_memory_guard(self):
        groups = pd.DataFrame(dict(group=["a", "b", "c", "a"]))
        x, y = _design(groups, groups.iloc[:1])
        self.assertEqual(x.shape, (4, 2))
        np.testing.assert_allclose(x[:1], y)
        with patch("tabcompass.benchmark.psutil.virtual_memory") as memory:
            memory.return_value.available = 100
            with self.assertRaisesRegex(ValueError, "memory"):
                _design(groups, groups.iloc[:1])

    def test_source_row_numbers_are_separate_from_local_fold_positions(self):
        x = np.arange(40)
        data = pd.DataFrame(dict(x=x, y=x), index=pd.Index(3 * x, name="__tabbench_source__"))
        with patch("tabcompass.benchmark._run_model", return_value={"predictions": [1.] * 10, "device": "cpu"}):
            result = run_benchmark(data, "y", "regression", "linear")
            local = np.asarray(result["test_rows"])
            np.testing.assert_array_equal(result["folds"][0]["test_rows"], local)
            np.testing.assert_array_equal(result["predictions"].row_id, 3 * (local - 1) + 1)
            for index in [data.index.rename("custom"), data.index - 10,
                          pd.Index(np.zeros(len(data), dtype=int), name="__tabbench_source__")]:
                result = run_benchmark(data.set_axis(index), "y", "regression", "linear")
                np.testing.assert_array_equal(result["predictions"].row_id, local)


if __name__ == "__main__":
    unittest.main()
