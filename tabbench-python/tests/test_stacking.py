"""Scientific invariants for the complete evaluation pipeline, without downloads."""

from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import make_recipe, predict_new_data, run_benchmark, tab_dataset
from tabcompass._stacking import STACK_IDS, categories, crossfit_plan, stack_groups
from tabcompass.benchmark import MODEL_IDS


class StackTest(unittest.TestCase):
    def test_output_terms_apply_to_automatic_stacks_and_fine_tunes(self):
        review = ["tabpfn_2_5", "tabpfn_2_6",
                  "tabpfn_3", "tabpfn_3_5", "tabpfn_3_5_fast", "custom_tabpfn_3_5", "custom_tabpfn_2_6"]
        allowed = ["tabforestpfn", "tabpfn_v2", "sap_rpt_1_oss", "causilo_1_5", "tabicl"]
        all_models = ["linear", "tree"] + review + allowed
        old = all_models.copy()
        for mode in (True, "auto"):
            groups = stack_groups(mode, all_models, "classification")
            self.assertEqual(groups["stack_foundation"], allowed)
            self.assertEqual(groups["stack_all"], ["linear", "tree"] + allowed)
            self.assertEqual(groups["stack_traditional"], ["linear", "tree"])
            self.assertFalse(stack_groups(mode, review + ["linear"], "classification"))
            self.assertFalse(stack_groups(mode, ["custom_tabpfn_3", "tabicl"], "regression"))
        self.assertEqual(all_models, old)
        self.assertEqual(stack_groups(["all"], all_models, "classification")["stack_all"], all_models)

    def test_scopes_and_aliases(self):
        self.assertEqual(set(categories()), set(MODEL_IDS))
        models = ["linear", "logistic_ridge", "custom_fm", "tabicl", "mlp", "tree"]
        scopes = stack_groups("auto", models, "classification")
        self.assertEqual(scopes["stack_traditional"], ["linear", "tree"])
        self.assertEqual(scopes["stack_foundation"], ["custom_fm", "tabicl"])
        self.assertIn("mlp", scopes["stack_all"])
        self.assertNotIn("logistic_ridge", scopes["stack_all"])
        self.assertEqual(len(stack_groups(True, ["linear", "logistic_ridge"], "regression")), 1)
        self.assertFalse(stack_groups(True, ["linear", "logistic_ridge"], "classification"))
        self.assertEqual(stack_groups(["all"], models, "regression"), {"stack_all": models})
        self.assertFalse(stack_groups(False, models, "regression"))
        with self.assertRaises(ValueError):
            stack_groups(["unknown"], models, "regression")

    def test_group_and_forward_crossfitting(self):
        y = np.arange(54, dtype=float)
        tied = np.repeat(np.arange(18), 3)
        for mode, tail in [("rolling", "high"), ("extrapolation", "high"),
                           ("extrapolation", "low"), ("group_kfold", "high"), ("random", "high")]:
            plan = crossfit_plan(y, "regression", 12, mode, tail, tied)
            held = np.concatenate([b for _, b in plan])
            self.assertEqual(len(held), len(set(held)))
            for a, b in plan:
                self.assertFalse(np.intersect1d(a, b).size)
                if mode != "random":
                    self.assertFalse(np.intersect1d(tied[a], tied[b]).size)
                if mode in ("rolling", "extrapolation"):
                    if tail == "low":
                        self.assertGreater(tied[a].min(), tied[b].max())
                    else:
                        self.assertLess(tied[a].max(), tied[b].min())
        with self.assertRaisesRegex(ValueError, "class"):
            crossfit_plan(np.array(["a"] * 11 + ["b"]), "classification", 0, "random", "high", None)

    def test_three_groups_share_inner_predictions_align_classes_and_ignore_outer_labels(self):
        # Controlled adapters allow this check in a clean installation without model files.
        data = pd.DataFrame(dict(time=np.arange(45), signal=np.arange(45) % 5,
                                 y=["a", "b", "c"] * 15))
        models = ["linear", "tree", "tabicl", "tabdpt", "sklearn_mlp"]
        calls = Counter()

        def run(work, job, timeout):
            model = job["model"]
            def predict(directory):
                with np.load(directory / "data.npz", allow_pickle=False) as arrays:
                    x, y = arrays["test"], arrays["y"]
                    self.assertLessEqual(len(y), 36)
                    self.assertEqual(set(y), {"a", "b", "c"})
                    self.assertAlmostEqual(np.abs(arrays["train"].mean(0)).max(), 0)
                label = np.array(["c", "a", "b"])
                p = np.full((len(x), 3), .1)
                p[:, models.index(model) % 3] = .8
                return dict(classes=label, probabilities=p, predictions=label[p.argmax(1)], device="cpu")
            if job.get("oof_parts"):
                calls[model] += 1
                return dict(oof=[predict(work / str(i)) for i in range(len(job["oof_parts"]))])
            return predict(work)

        with patch("tabcompass.benchmark._run_model", side_effect=run):
            runs = []
            for last_label in ("a", "unseen"):
                data.loc[data.time >= 36, "y"] = last_label
                events = []
                out = run_benchmark(data, "y", "classification", models, cutoff=36,
                                    split_mode="extrapolation", split_column="time", column_roles={"time": "time"},
                                    ensemble=True, stacking=["traditional", "foundation", "all"],
                                    primary_metric="log_loss", progress_callback=events.append)
                self.assertTrue(out["scores"].status.eq("ok").all(), out["scores"].message.to_list())
                self.assertEqual(events[-1]["completed"], events[0]["total"])
                self.assertEqual(tuple(out["folds"][0]["stacking"]), STACK_IDS)
                self.assertEqual(len(out["scores"]), len(models) + 4)
                self.assertNotIn("ensemble", out["folds"][0]["stacking"]["stack_all"]["members"])
                runs.append(out)
        self.assertEqual(calls, Counter({m: 2 for m in models}))
        self.assertEqual(runs[0]["folds"][0]["stacking"], runs[1]["folds"][0]["stacking"])
        for stack in STACK_IDS:
            first = np.array(runs[0]["probabilities"][stack]["values"])
            second = np.array(runs[1]["probabilities"][stack]["values"])
            np.testing.assert_allclose(first, second[:, :3])
            np.testing.assert_array_equal(second[:, 3], 0)
            np.testing.assert_allclose(first.sum(1), 1)

    def test_regression_nesting_is_unchanged_by_arbitrary_test_targets(self):
        x = np.arange(70, dtype=float)
        data = pd.DataFrame(dict(x=x, z=np.sin(x), y=np.cos(x/4) + x/5))
        opts = dict(models=["linear", "tree"], split_mode="extrapolation", split_column="x", cutoff=50,
                    tune="auto", stacking=["traditional"], primary_metric="pinball_loss")
        one = run_benchmark(data, "y", "regression", **opts)
        data.loc[50:, "y"] = -1000.
        two = run_benchmark(data, "y", "regression", **opts)
        self.assertEqual(one["folds"][0]["stacking"], two["folds"][0]["stacking"])
        first = make_recipe(one, "stack_traditional")
        self.assertEqual(first, make_recipe(two, "stack_traditional"))
        self.assertIn(first["model_options"]["tree"]["depth"], (2, 4, 6))
        self.assertEqual(first["stacking"]["min_weight"], 1e-6)
        self.assertGreaterEqual(min(first["stacking"]["weights"]), 1e-6)
        self.assertEqual(one["recommendation"]["model"], "stack_traditional")
        self.assertEqual(one["recommendation"]["direction"], "min")
        self.assertGreater(two["recommendation"]["value"], one["recommendation"]["value"])
        np.testing.assert_allclose(one["predictions"].predicted, two["predictions"].predicted)
        scores = one["scores"].set_index("model")
        self.assertTrue(pd.isna(scores.loc["linear", "pinball_loss"]))
        self.assertEqual(scores.loc["tree", "validation_metric"], "mae")
        stack = one["predictions"].query("model=='stack_traditional'")
        np.testing.assert_array_less(stack.quantile_p10.to_numpy() - 1e-12, stack.quantile_p50.to_numpy())
        np.testing.assert_allclose(stack.quantile_p50, stack.predicted)
        self.assertTrue((stack.quantile_p90 >= stack.quantile_p50).all())
        self.assertAlmostEqual(float(stack.pinball_p50.mean()), scores.loc["stack_traditional", "mae"] / 2)
        fresh = predict_new_data(data.iloc[:50], data.iloc[50:], "y", "regression",
                                 recipe=json.loads(json.dumps(first)))
        np.testing.assert_allclose(fresh["predictions"].prediction_stack_traditional, stack.predicted)

    def test_insufficient_group_does_not_block_successful_members(self):
        result = run_benchmark(tab_dataset("iris"), "Species", "classification", ["linear"],
                               stacking=["foundation", "all"])
        statuses = result["scores"].set_index("model").status
        self.assertEqual(statuses["linear"], "ok")
        self.assertEqual(statuses["stack_foundation"], "error")
        self.assertEqual(result["recommendation"]["model"], "linear")
        self.assertEqual(result["folds"][0]["stacking"], {})
