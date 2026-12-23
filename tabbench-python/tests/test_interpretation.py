import json
import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from tabcompass.interpretation import interpret_model
from tabcompass.prediction import make_recipe, predict_new_data


def evaluated(task="regression"):
    scores = [dict(model="xgboost", status="ok", tuned_depth=6), dict(model="linear", status="ok"),
              dict(model="ensemble", status="ok", members="linear, xgboost")]
    return dict(task=task, target="y", seed=42, column_roles={"row": "id", "y": "target"},
                feature_columns=["x", "kind"], folds=[dict(fold=1, scores=scores), dict(fold=2, scores=[
                    dict(model="xgboost", status="ok", tuned_depth=2), dict(model="tree", status="timeout")])])


class ExplanationTest(unittest.TestCase):
    def setUp(self):
        x = np.arange(60)
        self.data = pd.DataFrame(dict(row=x + 100, x=x, kind=["a", "b", "c"] * 20, y=x * 3. + 1))
        self.ids = np.arange(1, 61)
        self.train = self.ids[self.ids % 4 != 0]
        self.test = self.ids[self.ids % 4 == 0]

    @unittest.skipUnless(find_spec("xgboost"), "Optional XGBoost")
    def test_recipe_uses_member_order_and_selected_depth(self):
        recipe = make_recipe(evaluated(), "ensemble")
        json.dumps(recipe, allow_nan=False)
        self.assertEqual(make_recipe(evaluated(), "xgboost", 2)["model_options"]["xgboost"]["depth"], 2)
        with self.assertRaises(ValueError):
            make_recipe(evaluated(), "tree", 2)
        out = predict_new_data(self.data, self.data[["x", "kind"]].iloc[:5], "y", "regression", recipe=recipe)
        self.assertEqual(out["n_train"], 60)
        self.assertEqual(out["models"][1]["depth"], 6)
        self.assertEqual(out["models"][-1]["members"], ["linear", "xgboost"])
        p = out["predictions"]
        np.testing.assert_allclose(p.prediction_ensemble, (p.prediction_xgboost + p.prediction_linear) / 2)

    def test_permutation_and_dependence(self):
        def explain(method, **kwargs):
            result = interpret_model(self.data, "y", "regression", make_recipe(evaluated(), "linear"),
                                     self.train, self.test, method=method, **kwargs)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["sample_rows"], self.test.tolist())
            return result
        importance = explain("permutation")
        self.assertAlmostEqual(importance["baseline"], 0)
        self.assertGreater(importance["importance"][0]["value"], 1)
        self.assertEqual([row["feature"] for row in importance["importance"]], ["x", "kind"])
        effect = explain("dependence", feature="x", grid_size=5)
        np.testing.assert_allclose(np.asarray(effect["grid"]) * 3 + 1, effect["pdp"])
        np.testing.assert_allclose(np.mean(effect["ice"], axis=0), effect["pdp"])
        effect = explain("dependence", feature="kind")
        self.assertEqual(set(effect["grid"]), {"a", "b", "c"})
        self.assertFalse(effect["numeric"])
        with self.assertRaises(ValueError):
            explain("dependence", feature="row")

    @unittest.skipUnless(find_spec("xgboost"), "Optional XGBoost")
    def test_classification_ensemble_probability_and_shap(self):
        data = self.data.assign(y=np.where(self.data.x > 24, "high", "low"))
        setting = evaluated("classification")
        output = predict_new_data(data, data.iloc[:8], "y", "classification", recipe=make_recipe(setting, "ensemble"))
        p = output["predictions"]
        np.testing.assert_allclose(p.probability_ensemble_high, (p.probability_xgboost_high + p.probability_linear_high) / 2)
        recipe = make_recipe(setting, "xgboost")
        shap = interpret_model(data, "y", "classification", recipe, self.train, self.test,
                               method="shap", class_label="high")
        self.assertEqual(shap["feature_columns"], ["x", "kind"])
        self.assertEqual(shap["importance"][0]["feature"], "x")
        self.assertEqual(shap["class_label"], "high")
        logits = np.asarray(shap["contributions"]).sum(axis=1) + np.asarray(shap["base_values"])
        pred = predict_new_data(data.iloc[self.train - 1], data.iloc[self.test - 1], "y", "classification", recipe=recipe)
        np.testing.assert_allclose(1 / (1 + np.exp(-logits)), pred["predictions"].probability_xgboost_high, atol=1e-6)
        effect = interpret_model(data, "y", "classification", recipe, self.train, self.test,
                                 method="dependence", feature="x", class_label="low")
        self.assertGreater(effect["pdp"][0], effect["pdp"][-1])

    def test_rare_feature_grid_and_original_sample_identifiers(self):
        # All central quantiles equal zero even though several values exist.
        x = np.zeros(126)
        x[1:5] = [1., 2., 3., 4.]
        data = pd.DataFrame({"x": x, "kind": "a", "row": np.arange(len(x)), "y": 1 + 2*x})
        data.index = pd.Index(1000 + 5*np.arange(len(x)), name="__tabbench_source__")
        test = [124, 125, 126]
        obj = interpret_model(data, "y", "regression", make_recipe(evaluated(), "linear"),
                              np.arange(1,124), test, method="dependence", feature="x", grid_size=3)
        self.assertEqual(obj["grid"], [0., 4.])
        self.assertEqual(obj["sample_rows"], [1616, 1621, 1626])
        self.assertEqual((obj["n_train"], obj["n_test"], obj["n_features"]), (123, 3, 2))
        np.testing.assert_allclose(np.mean(obj["ice"], axis=0), obj["pdp"])
        self.assertGreater(obj["pdp"][-1], obj["pdp"][0])

    def test_invalid_test_outcomes_are_not_valid_permutation_losses(self):
        recipe = make_recipe(evaluated(), "linear")
        data = self.data.copy()
        for missing in [np.nan, np.inf]:
            data.loc[self.test - 1, "y"] = missing
            with self.assertRaisesRegex(ValueError, "test targets"):
                interpret_model(data, "y", "regression", recipe, self.train, self.test)
        with self.assertRaisesRegex(ValueError, "held-out rows"):
            interpret_model(self.data, "y", "regression", recipe, self.train, self.test[:1])

    @unittest.skipUnless(find_spec("xgboost"), "Optional XGBoost")
    def test_multiclass_shap_contributions_recover_each_class_probability(self):
        data = self.data.assign(y=np.where(self.data.x < 20, "A", np.where(self.data.x < 40, "B", "C")))
        recipe = make_recipe(evaluated("classification"), "xgboost")
        test = self.test[[0, 6, -1]]
        explained = [interpret_model(data, "y", "classification", recipe, self.train, test,
                                     method="shap", class_label=label) for label in ("A","B","C")]
        raw = np.column_stack([np.asarray(s["contributions"]).sum(1) + s["base_values"] for s in explained])
        exp = np.exp(raw - raw.max(1, keepdims=True))
        prob = exp / exp.sum(1, keepdims=True)
        predicted = predict_new_data(data.iloc[self.train-1], data.iloc[test-1], "y",
                                     "classification", recipe=recipe)
        cols = ["probability_xgboost_" + label for label in ("A","B","C")]
        np.testing.assert_allclose(prob, predicted["predictions"][cols], atol=1e-6)

    def test_detect_overlap_and_non_xgboost_shap(self):
        recipe = make_recipe(evaluated(), "linear")
        with self.assertRaises(ValueError):
            interpret_model(self.data, "y", "regression", recipe, self.train, self.train)
        with self.assertRaises(ValueError):
            interpret_model(self.data, "y", "regression", recipe, self.train, self.test, method="shap")
