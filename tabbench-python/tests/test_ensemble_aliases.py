"""Aliases of the same logistic classifier must not double its vote."""
import unittest

import numpy as np

from tabcompass import make_recipe, run_benchmark, tab_dataset
from tabcompass.benchmark import _combine


class EnsembleAliasTest(unittest.TestCase):
    def test_classification_uses_one_logistic_vote_and_saves_actual_members(self):
        result = run_benchmark(tab_dataset("iris"), "Species", "classification",
                               models=["logistic_ridge", "linear", "tree"], ensemble=True)
        probabilities = result["probabilities"]
        linear = np.asarray(probabilities["linear"]["values"])
        tree = np.asarray(probabilities["tree"]["values"])
        np.testing.assert_allclose(probabilities["logistic_ridge"]["values"], linear)
        self.assertFalse(np.allclose(tree, linear))
        np.testing.assert_allclose(probabilities["ensemble"]["values"], (linear + tree) / 2)
        self.assertEqual(make_recipe(result, "ensemble")["models"], ["linear", "tree"])
        self.assertEqual(make_recipe(result, "logistic_ridge")["models"], ["logistic_ridge"])

        # A saved ensemble from an earlier release still replays its recorded members.
        original = next(row for row in result["folds"][0]["scores"] if row["model"] == "ensemble")
        original["members"] = "linear, logistic_ridge, tree"
        self.assertEqual(make_recipe(result, "ensemble")["models"], ["linear", "logistic_ridge", "tree"])

    def test_single_alias_remains_available(self):
        result = run_benchmark(tab_dataset("iris"), "Species", "classification", models="logistic_ridge")
        self.assertEqual(list(result["probabilities"]), ["logistic_ridge"])
        self.assertEqual(result["scores"].iloc[0].status, "ok")

    def test_either_alias_can_be_the_only_successful_logistic_fit(self):
        logistic = dict(classes=["A", "B"], values=[[0.8, 0.2]])
        tree = dict(classes=["A", "B"], values=[[0.4, 0.6]])
        for alias in ("linear", "logistic_ridge"):
            with self.subTest(alias=alias):
                result = _combine("classification", [], {alias: logistic, "tree": tree})
                self.assertEqual(result["members"], [alias, "tree"])
                np.testing.assert_allclose(result["probabilities"], [[0.6, 0.4]])
        with self.assertRaisesRegex(ValueError, "at least two"):
            _combine("classification", [], {"linear": logistic, "logistic_ridge": logistic})

    def test_regression_keeps_both_ordinary_and_ridge_regression(self):
        data = tab_dataset("uci_291").iloc[:90]
        result = run_benchmark(data, "scaled-sound-pressure", "regression",
                               models=["linear", "logistic_ridge"], ensemble=True)
        predictions = result["predictions"].pivot(index="row_id", columns="model", values="predicted")
        self.assertFalse(np.allclose(predictions.linear, predictions.logistic_ridge))
        np.testing.assert_allclose(predictions.ensemble, (predictions.linear + predictions.logistic_ridge) / 2)
        self.assertEqual(make_recipe(result, "ensemble")["models"], ["linear", "logistic_ridge"])
