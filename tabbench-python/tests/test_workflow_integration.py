"""Exercise fold isolation and saved stack reuse via the same API as both UIs."""

import ast
import io
import json
import tempfile
import unittest

import numpy as np

from tabcompass.web import create_app


class StackWorkflowTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = folder.name
        self.client = create_app(history_dir=self.directory).test_client()

    def post(self, url, **fields):
        response = self.client.post(url, data=fields, headers={"X-TabCompass": "1", "X-TabCompass-Language": "en"})
        self.assertEqual(response.status_code, 200, response.data[:300])
        if url.endswith("/stream"):
            return [json.loads(line) for line in response.data.splitlines()]
        return response.get_json()

    def test_quantile_stack_survives_two_group_folds_history_refit_and_interpretation(self):
        # Unequal group and fold sizes expose accidental pooling of fold metrics.
        text = "patient,x,y\n" + "".join(
            f"{group},{j},{group + j * j + (group % 3) * j}\n"
            for group in range(9) for j in range(group % 3 + 6)
        )

        def table():
            return io.BytesIO(text.encode()), "measurements.csv"

        events = self.post("/run/stream", dataset="upload", file=table(), task="regression",
                           target="y", model=["tree", "knn"], fraction=".75", seed="42",
                           split_mode="group_kfold", split_column="patient", n_splits="2",
                           primary_metric="pinball_p90", tune="auto", stacking="all")
        self.assertEqual(events[-1]["type"], "result", events[-1].get("error"))
        done = [e["completed"] for e in events if e["type"] == "finished"]
        self.assertEqual(done, list(range(1, events[0]["total"] + 1)))
        result = events[-1]["result"]
        self.assertEqual(result["feature_columns"], ["x"])
        self.assertEqual(result["recommendation"]["metric"], "pinball_p90")
        self.assertEqual(result["recommendation"]["direction"], "min")
        final = {row["model"]: row for row in result["scores"]}
        self.assertIsNone(final["tree"]["pinball_p90"])
        self.assertEqual(final["stack_all"]["successful_folds"], 2)
        patients = text.splitlines()[1:]
        losses = []
        for fold in result["folds"]:
            train = {patients[i-1].split(",")[0] for i in fold["train_rows"]}
            test = {patients[i-1].split(",")[0] for i in fold["test_rows"]}
            self.assertTrue(train.isdisjoint(test))
            layer = fold["stacking"]["stack_all"]
            self.assertEqual(layer["members"], ["tree", "knn"])
            self.assertEqual(layer["n_rows"], len(fold["train_rows"]))
            self.assertAlmostEqual(sum(layer["weights"]), 1)
            self.assertEqual(len(layer["intercepts"]), 199)
            self.assertTrue(np.all(np.diff(layer["intercepts"]) >= 0))
            losses.append(np.mean([row["pinball_p90"] for row in result["predictions"]
                                   if row["fold"] == fold["fold"] and row["model"] == "stack_all"]))
        self.assertAlmostEqual(final["stack_all"]["pinball_p90"], np.mean(losses))
        for model in ("knn", "stack_all"):
            self.assertTrue(all(g["count"] == len(patients) for g in result["interval_coverage"][model]))

        # Cross-edition restore must not need any model object from the original app.
        self.client = create_app("R", history_dir=self.directory).test_client()
        end = "/experiments/" + result["experiment_id"]
        record = self.post(end)
        self.assertEqual(record["result"]["folds"], result["folds"])
        python = self.post(end + "/code", language="Python")["code"]
        ast.parse(python)
        r = self.post(end + "/code", language="R")["code"]
        for script in (r, python):
            for key in ("stacking=", "pinball_p90", "tune=", "group_kfold", "patient"):
                self.assertIn(key, script)
        selected = dict(experiment_id=result["experiment_id"], recipe_model="stack_all", fold=2)
        detail = result["folds"][1]
        layer = detail["stacking"]["stack_all"]
        prediction = self.post("/predict", file=table(), test_file=(io.BytesIO(b"x\n1\n4\n"), "new.csv"), **selected)
        self.assertEqual(prediction["n_train"], len(patients))
        self.assertEqual(prediction["models"][0]["depth"], detail["scores"][0]["tuned_depth"])
        for row in prediction["predictions"]:
            values = [row["prediction_" + key] for key in layer["members"]]
            expected = np.dot(values, layer["weights"]) + layer["intercepts"][99]
            self.assertAlmostEqual(row["prediction_stack_all"], expected)
        explanation = self.post("/api/interpret", file=table(), method="permutation", sample_size=100,
                                repeats=1, **selected)
        self.assertEqual(explanation["sample_rows"], detail["test_rows"])
        self.assertAlmostEqual(explanation["baseline"], detail["scores"][-1]["rmse"])

    def test_quantile_member_alone_keeps_stacking_disabled_across_folds(self):
        events = self.post("/run/stream", dataset="uci_165", task="regression", model="knn",
                           target="Concrete compressive strength", split_mode="kfold", n_splits=2,
                           primary_metric="crps", fraction=".75", seed="13")
        self.assertEqual(events[-1]["type"], "result", events[-1].get("error"))
        result = events[-1]["result"]
        self.assertEqual([s["model"] for s in result["scores"]], ["knn"])
        self.assertTrue(all(not fold.get("stacking") for fold in result["folds"]))
        self.assertEqual(events[-2]["completed"], events[0]["total"])
