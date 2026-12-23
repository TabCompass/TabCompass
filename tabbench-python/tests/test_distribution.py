import unittest

import numpy as np

from tabcompass import run_benchmark, tab_dataset
from tabcompass.benchmark import _score_result
from tabcompass.distribution import LEVELS, brier_rows, confidence_calibration, crps_rows, predictive_interval_coverage


class DistributionTest(unittest.TestCase):
    def test_top_label_calibration_boundaries_and_multiclass_alignment(self):
        groups = confidence_calibration(["z", "b", "b"], [[.6, .2, .2], [.1, .9, 0], [0, 0, 1]],
                                        ["z", "a", "b"])
        self.assertEqual([g["count"] for g in groups], [1, 2])
        self.assertEqual([g["lower"] for g in groups], [.6, .9])
        self.assertEqual([g["accuracy"] for g in groups], [1., .5])
        self.assertAlmostEqual(groups[-1]["confidence"], .95)

    def test_coverage_includes_both_endpoints_of_central_intervals(self):
        groups = predictive_interval_coverage([.025, .975, .3, 1.1], np.tile(LEVELS, (4, 1)))
        self.assertEqual([g["nominal"] for g in groups], [.2, .5, .8, .9, .95])
        self.assertEqual([g["coverage"] for g in groups], [0, .25, .25, .25, .75])
        for g in groups:
            self.assertEqual(g["count"], 4)
            self.assertAlmostEqual(g["mean_width"], g["nominal"])

    def test_brier_convention_and_probability_column_order(self):
        labels = np.array(["a", "b"])
        values = np.array([[.75, .25], [.25, .75]])
        _, _, aligned = _score_result(labels, dict(predictions=labels, classes=["b", "a"],
                                                   probabilities=values[:, ::-1]), "classification")
        np.testing.assert_allclose(brier_rows(labels, aligned["values"], aligned["classes"]), .125)
        self.assertAlmostEqual(brier_rows(["c"], [[.1, .2, .7]], ["a","b","c"])[0], .14)

    def test_quantile_crps_examples_and_validation(self):
        score, _ = crps_rows([.5], LEVELS[None, ::-1])
        self.assertAlmostEqual(score[0], 1 / 12, places=4)
        self.assertEqual(crps_rows([3], np.full((1, 199), 3))[0][0], 0)
        with self.assertRaises(ValueError):
            crps_rows([0], np.zeros((1, 2)))

    def test_knn_and_point_only_regression(self):
        data = tab_dataset("uci_165").iloc[:48]
        result = run_benchmark(data, data.columns[-1], "regression", ["linear", "knn"], evaluation="distribution")
        self.assertEqual(result["scores"].status.tolist(), ["unsupported", "ok"])
        self.assertEqual(result["recommendation"]["metric"], "crps")
        self.assertAlmostEqual(result["predictions"].crps.mean(), result["recommendation"]["value"])
        unavailable = run_benchmark(data, data.columns[-1], "regression", ["linear"], evaluation="distribution")
        self.assertIsNone(unavailable["recommendation"])

    def test_new_classifiers_and_ensemble_brier(self):
        result = run_benchmark(tab_dataset("iris"), "Species", "classification",
                               ["extra_trees", "knn", "kernel_svm"], evaluation="distribution", ensemble=True)
        self.assertTrue(result["scores"].status.eq("ok").all())
        for model, group in result["predictions"].groupby("model"):
            row = result["scores"].set_index("model").loc[model]
            self.assertAlmostEqual(group.brier.mean(), row.brier)
        self.assertEqual(result["recommendation"]["metric"], "brier")
        self.assertAlmostEqual(result["recommendation"]["value"], result["scores"].brier.min())

    def test_combined_performance_keeps_point_only_models_and_mixed_ensemble(self):
        data = tab_dataset("uci_165").iloc[:48]
        result = run_benchmark(data, data.columns[-1], "regression", ["linear", "knn"], ensemble=True)
        scores = result["scores"].set_index("model")
        self.assertTrue(scores.status.eq("ok").all())
        self.assertTrue(np.isfinite(scores.rmse).all())
        self.assertTrue(np.isfinite(scores.loc["knn", "crps"]))
        self.assertTrue(np.isnan(scores.loc[["linear", "ensemble"], "crps"]).all())
        self.assertEqual(result["recommendation"]["metric"], "rmse")
        self.assertEqual(set(result["interval_coverage"]), {"knn"})
        self.assertEqual(result["recommendations"]["distribution"]["model"], "knn")

    def test_combined_classifier_reports_brier_and_retains_point_ranking(self):
        result = run_benchmark(tab_dataset("iris"), "Species", "classification", ["linear", "knn"])
        self.assertTrue(np.isfinite(result["scores"][["accuracy", "log_loss", "brier"]]).all().all())
        self.assertEqual(result["recommendation"]["metric"], "log_loss")
        self.assertEqual(result["recommendations"]["point"]["metric"], "accuracy")
        self.assertEqual(result["recommendations"]["distribution"]["metric"], "brier")
        for bins in result["calibration"].values():
            self.assertEqual(sum(group["count"] for group in bins), len(result["test_rows"]))
