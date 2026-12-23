"""Real estimators: exchanging only the held-out answers must not change forecasts."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import run_benchmark
from tabcompass._validation import fold_plan
from tabcompass.inference import run_tabcuq


class HoldoutIntegrity(TestCase):
    def test_group_tuning_does_not_see_classes_only_in_that_groups_test_rows(self):
        group = np.repeat([0, 1, 2], 40)
        x = np.random.default_rng(95).normal(size=len(group))
        data = pd.DataFrame(dict(g=group, x=x, z=np.sin(x), y=np.arange(len(x)) % 2))
        plan = list(fold_plan(data.y.to_numpy(), "classification", "group_kfold",
                              .75, 42, 3, group, "high", None))
        held = plan[1][1]

        def evaluate():
            result = run_benchmark(data, "y", "classification", "tree", tune=True,
                                   split_mode="group_kfold", split_column="g", n_splits=3)
            fold = result["folds"][1]
            self.assertEqual(fold["test_rows"], (held + 1).tolist())
            score = fold["scores"][0]
            self.assertEqual(score["status"], "ok")
            self.assertEqual(score["validation_metric"], "roc_auc")
            return (score["tuned_depth"], score["validation_score"],
                    result["predictions"].query("fold == 2").predicted.tolist())

        before = evaluate()
        data.loc[held[0], "y"] = 2
        self.assertEqual(before, evaluate())

    def test_tabcuq_manual_queries_do_not_change_the_fit(self):
        x = np.arange(70.)
        data = pd.DataFrame(dict(x=x, z=np.cos(x / 4), y=x + np.sin(x)))
        opts = dict(model="linear", context_size=25, bootstrap=20, data=data,
                    query_rows=[66, 7], target="y", seed=24)
        before = run_tabcuq(**opts)
        data.loc[[65, 6], "y"] = [np.nan, 1e8]
        after = run_tabcuq(**opts)
        self.assertEqual([p["row"] for p in before["curve"]], [66, 7])
        self.assertEqual(before["curve"], after["curve"])

    @patch("tabcompass.benchmark._run_model")
    def test_reject_overlap_before_training(self, worker):
        data = pd.DataFrame(dict(x=np.arange(10), y=np.arange(10) ** 2))
        with patch("tabcompass.benchmark.fold_plan", return_value=[(np.arange(8), np.arange(7, 10))]):
            with self.assertRaisesRegex(ValueError, "overlap"):
                run_benchmark(data, "y", "regression", "tree")
        worker.assert_not_called()
