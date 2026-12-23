"""Browser API through the on-disk history, using only private temporary directories."""

import ast
import io
import json
import tempfile
import unittest
from importlib.util import find_spec

import numpy as np
from openpyxl import Workbook

from tabcompass import tab_dataset
from tabcompass.study import Experiments
from tabcompass.web import create_app


def upload(blob, name="data.csv"):
    return io.BytesIO(blob), name


def strict_json(raw):
    def invalid(token):
        raise ValueError("Unexpected non-finite number " + token)
    return json.loads(raw, parse_constant=invalid)


class ExperimentWorkflowTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.client = create_app(history_dir=self.folder).test_client()
        self.headers = {"X-TabCompass": "1", "X-TabCompass-Language": "en"}

    def post(self, url, expected=200, **params):
        response = self.client.post(url, data=params, headers=self.headers)
        self.assertEqual(response.status_code, expected, response.data[:500])
        return strict_json(response.data)

    def test_clear_shared_history_only_deletes_confirmed_snapshot(self):
        history = Experiments(self.folder)
        def save_run():
            return history.save(dict(task="regression", target="y", models=["tree"], split_mode="random"),
                                dict(dataset="test"), dict(primary_metric="rmse", recommendation=None, n_splits=1))

        first = save_run()
        uq = history.save(dict(scenario="U1", model="linear", context_size=20),
                          dict(dataset="simulation"), dict(evaluation="inference"))
        ids = [r["id"] for r in self.post("/experiments")]
        self.assertCountEqual(ids, [first, uq])
        recent = save_run()  # A concurrent evaluation finished while confirmation was open.
        url = "/experiments/clear"
        self.assertEqual(self.client.post(url, data={"ids": json.dumps(ids)}).status_code, 403)
        for wrong in ("", "null", "[]", "{}", json.dumps([first, None])):
            self.post(url, expected=400, ids=wrong)
        self.assertEqual(len(history.listing()), 3)
        self.assertTrue(self.post(url, ids=json.dumps(ids))["ok"])
        self.client = create_app("R", history_dir=self.folder).test_client()
        self.assertEqual([r["id"] for r in self.post("/experiments")], [recent])
        self.post(url, ids=json.dumps([recent]))
        self.assertEqual(self.post("/experiments"), [])

    def test_workbook_select_before_header_validation(self):
        book = Workbook()
        book.active.title = "Notes"
        book.active.append(["Choose the second worksheet"])
        sheet = book.create_sheet("测量")
        sheet.append(["x", "y"])
        for x in range(12):
            sheet.append([x, x ** 2])
        stream = io.BytesIO()
        book.save(stream)
        book.close()
        raw = stream.getvalue()
        for path, fields in (("/preview", dict(dataset="upload")), ("/predict/preview", dict(role="train")),
                             ("/predict/preview", dict(role="test"))):
            with self.subTest(path=path, fields=fields):
                info = self.post(path, file=upload(raw, "测量.xlsx"), **fields)
                self.assertTrue(info["choose_sheet"])
                self.assertEqual(info["sheets"], ["Notes", "测量"])
                preview = self.post(path, file=upload(raw, "测量.xlsx"), sheet="测量", **fields)
                self.assertEqual(preview["columns"], ["x", "y"])
                self.assertEqual(preview["n"], 12)
        run = self.post("/run", dataset="upload", file=upload(raw, "测量.xlsx"), sheet="测量",
                        model="linear", task="regression", target="y", fraction=".75", seed="7")
        self.assertEqual(run["source"]["sheet"], "测量")
        code = self.post("/experiments/" + run["experiment_id"] + "/code", language="Python")["code"]
        ast.parse(code)
        self.assertIn('sheet="测量"', code)

    def test_literal_na_profiles_leakage_and_shift(self):
        train = b"zone,x,y,copy\nNA,1,2,2\nEU,2,4,4\nNA,1,2,2\n,3,6,6\n"
        test = b"zone,x,copy\nNA,1,2\nAP,80,6\n"
        profile = self.post("/preview", dataset="upload", file=upload(train))
        self.assertEqual(profile["rows"][0]["zone"], "NA")
        self.assertEqual(profile["missing"], 1)
        self.assertEqual(profile["checks"]["duplicates"], 1)
        self.assertIn("copy", profile["checks"]["columns"][2]["same_as"])
        for role, raw in (("train", train), ("test", test)):
            preview = self.post("/predict/preview", role=role, file=upload(raw))
            self.assertEqual(preview["rows"][0]["zone"], "NA")
        checks = self.post("/predict/checks", train_file=upload(train), test_file=upload(test), target="y")
        self.assertEqual(checks["overlap"], 1)
        self.assertIn("x", [c["column"] for c in checks["changes"]])
        self.assertIn("zone", [c["column"] for c in checks["changes"]])

    def test_multi_fold_history_reconnect_interpret_and_delete(self):
        data = tab_dataset("iris")
        data["record_id"] = ["privateRow" + str(i) for i in range(len(data))]
        raw = data.to_csv(index=False).encode("utf-8")
        args = dict(dataset="upload", file=upload(raw), task="classification", target="Species",
                    fraction=".75", seed="7", model="tree", primary_metric="accuracy",
                    column_roles=json.dumps({"record_id": "id"}), split_mode="kfold", n_splits="2")
        response = self.client.post("/run/stream", data=args, headers=self.headers)
        events = [strict_json(line) for line in response.data.splitlines()]
        self.assertEqual(events[-1]["type"], "result", events[-1].get("error"))
        result = events[-1]["result"]
        self.assertEqual(len(result["folds"]), 2)
        self.assertEqual(result["scores"][0]["successful_folds"], 2)
        self.assertIsNotNone(result["scores"][0]["accuracy_std"])
        self.assertEqual(result["scores"][0]["rank"], 1)
        self.assertEqual(sorted(row["row_id"] for row in result["predictions"]), list(range(1, 151)))
        self.assertNotIn("record_id", result["feature_columns"])
        key = result["experiment_id"]
        url = "/experiments/" + key

        # Use an entirely new app to guarantee that restoration does not depend on process state.
        self.client = create_app("R", history_dir=self.folder).test_client()
        self.assertEqual(self.client.post("/experiments").status_code, 403)
        self.assertEqual([item["id"] for item in self.post("/experiments")], [key])
        entry = self.post(url)
        self.assertEqual(entry["settings"]["column_roles"], {"record_id": "id"})
        self.assertEqual(entry["result"]["folds"], result["folds"])
        self.assertEqual(entry["result"]["predictions"], result["predictions"])
        self.assertNotIn("privateRow", json.dumps(entry))
        py = self.post(url + "/code", language="Python")["code"]
        ast.parse(py)
        self.assertIn("read_table(", py)
        self.assertIn("n_splits=2", py)
        self.assertIn(result["source"]["fingerprint"], py)
        r = self.post(url + "/code", language="R")["code"]
        self.assertIn("read_tabcompass_table(", r)
        self.assertIn("run_benchmark(", r)
        self.assertIn("record_id", r)
        args = dict(experiment_id=key, recipe_model="tree", fold="2")
        changed = raw.replace(b"privateRow1", b"differentRow1")
        for route in ("/api/interpret", "/predict"):
            error = self.post(route, expected=400, file=upload(changed), **args)
            self.assertIn("exact file", error["error"])
        info = self.post("/api/interpret", file=upload(raw), method="dependence", sample_size=6,
                         feature="Sepal.Length", grid_size=4, **args)
        self.assertEqual(info["fold"], 2)
        self.assertTrue(set(info["sample_rows"]).issubset(result["folds"][1]["test_rows"]))
        np.testing.assert_allclose(np.mean(info["ice"], axis=0), info["pdp"])
        self.assertTrue(self.post(url + "/delete")["ok"])
        self.assertEqual(self.post("/experiments"), [])
        self.post(url, expected=400)

    @unittest.skipUnless(find_spec("catboost"), "Optional CatBoost")
    def test_tuned_ensemble_refits_full_data_with_selected_depth(self):
        train = tab_dataset("uci_165")
        target = train.columns[-1]
        run = self.post("/run", dataset="uci_165", task="regression", target=target,
                        model=["catboost", "tree"], fraction=".75", seed="42", tune="on", ensemble="on")
        self.assertEqual([s["status"] for s in run["scores"]], ["ok"] * 3, run["scores"])
        depth = run["folds"][0]["scores"][0]["tuned_depth"]
        test = train.drop(columns=[target]).head(3).to_csv(index=False).encode()
        pred = self.post("/predict", experiment_id=run["experiment_id"], recipe_model="ensemble",
                         fold=1, test_file=upload(test), seed="77")
        self.assertEqual(pred["n_train"], len(train))
        self.assertEqual([row["model"] for row in pred["models"]], ["catboost", "tree", "ensemble"])
        self.assertEqual(pred["models"][0]["depth"], depth)
        self.assertEqual(pred["models"][-1]["members"], ["catboost", "tree"])
        for row in pred["predictions"]:
            self.assertAlmostEqual(row["prediction_ensemble"], (row["prediction_catboost"] + row["prediction_tree"]) / 2)
