"""The workbench offers both interval methods on regression tables."""
import io
import json
import tempfile
import time
import unittest

from tabcompass.web import create_app


class RealCuqWebTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.client = create_app(history_dir=temp.name).test_client()

    def post(self, path, **data):
        return self.client.post(path, data=data, headers={"X-TabCompass": "1"})

    def test_workbench_uses_the_dataset_picker_for_both_methods(self):
        page = self.client.get("/").get_data(as_text=True)
        picker = page.split('id="intervalMethod"', 1)[1].split("</select>", 1)[0]
        self.assertEqual(picker.count("<option"), 2)
        self.assertIn('value="tabcuq"', picker)
        self.assertIn('value="split_conformal"', picker)
        self.assertIn('name="scenario" value="real"', page)
        self.assertIn('id="dataset"', page)
        for removed in ("inferenceScenario", "contextRepeats", "cuqFormulaDetails", "primaryMetric"):
            self.assertNotIn(f'id="{removed}"', page)

    def test_upload_intervals_jobs_history_and_code(self):
        raw = "x,group,note,y\n" + "".join(f"{i},A,DO_NOT_PERSIST,{i*i}\n" for i in range(32))
        response = self.post("/inference/jobs", dataset="upload", scenario="real", target="y",
                             file=(io.BytesIO(raw.encode()), "values.csv"), context_size="10, 15",
                             column_roles=json.dumps({"note": "ignore"}), repetitions=500,
                             bootstrap=3, query_size=4)
        self.assertEqual(response.status_code, 202, response.get_data())
        task = response.json
        self.assertEqual(task["total"], 18)
        self.assertEqual(task["settings"]["features"], ["x", "group"])
        self.assertNotIn(b"DO_NOT_PERSIST", self.client.get("/inference/jobs").data)
        endpoint = "/inference/jobs/" + task["id"] + "/result"
        until = time.monotonic() + 25
        while time.monotonic() < until:
            result = self.client.get(endpoint)
            if result.status_code != 409 or result.json.get("error") not in {"queued", "running"}:
                break
            time.sleep(.05)
        self.assertEqual(result.status_code, 200, result.get_data())
        out = result.json
        self.assertEqual(out["source"]["name"], "values.csv")
        self.assertNotIn("coverage", json.dumps(out))
        for setting in out["results"]:
            self.assertEqual(len(setting["curve"]), 4)
            self.assertTrue(all(set(r) == {"row", "lower", "upper"} for r in setting["curve"]))
        path = "/experiments/" + out["experiment_id"]
        record = self.post(path)
        self.assertNotIn(b"DO_NOT_PERSIST", record.data)
        self.assertNotIn(b"coverage", record.data)
        for lang in ("Python", "R"):
            code = self.post(path + "/code", language=lang).json["code"]
            self.assertIn("values.csv", code)
            self.assertIn("data=data", code)
            self.assertIn("query_size=4", code)
            self.assertNotIn("scenario=", code)
            if lang == "Python":
                compile(code, "replay.py", "exec")

    def test_validate_real_data_before_enqueue(self):
        for bad in (dict(dataset="iris", target="Species"), dict(context_size=1030),
                    dict(query_size=0), dict(target="unknown"), dict(dataset=""), dict(query_rows=""),
                    dict(query_rows="4-6,5"), dict(query_rows="1031"), dict(query_rows="1-1020")):
            settings = dict(dataset="uci_165", scenario="real", target="Concrete compressive strength", context_size=15)
            self.assertEqual(self.post("/inference/jobs", **{**settings, **bad}).status_code, 400)
        self.assertEqual(self.client.get("/inference/jobs").json, [])

    def test_selected_rows_in_export(self):
        response = self.post("/run", dataset="uci_165", target="Concrete compressive strength", scenario="real",
                             evaluation="inference", query_rows="27, 2, 9-10", context_size=15, bootstrap=3)
        self.assertEqual(response.status_code, 200, response.get_data())
        out = response.json
        self.assertEqual([point["row"] for point in out["curve"]], [27, 2, 9, 10])
        path = "/experiments/" + out["experiment_id"] + "/code"
        for lang in ("Python", "R"):
            code = self.post(path, language=lang).json["code"]
            self.assertIn("query_rows=", code)
            self.assertNotIn("query_size=", code)
            if lang == "Python":
                namespace = {}
                exec(compile(code, "replay.py", "exec"), namespace)
                self.assertEqual(namespace["result"]["curve"], out["curve"])

    def test_builtin_sync_and_script(self):
        response = self.post("/run", dataset="uci_165", target="Concrete compressive strength", scenario="real",
                             evaluation="inference", query_size=3, context_size=15, bootstrap=3)
        self.assertEqual(response.status_code, 200, response.get_data())
        out = response.json
        self.assertNotIn("coverage", json.dumps(out))
        code = self.post("/experiments/" + out["experiment_id"] + "/code", language="Python").json["code"]
        namespace = {}
        exec(compile(code, "replay.py", "exec"), namespace)
        self.assertEqual(namespace["result"]["curve"], out["curve"])
