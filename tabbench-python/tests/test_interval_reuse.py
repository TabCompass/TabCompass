"""Incremental interval jobs, persisted in the ordinary local history."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from tabcompass.web import create_app


class IntervalReuseTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.client = create_app(history_dir=self.path).test_client()
        self.args = dict(dataset="uci_9", scenario="real", target="mpg", context_size="50,200",
                         bootstrap=3, query_size=4, seed=42, inference_model=["linear", "tree"])
        self.calls = []
        self.to_fail = set()

        def run(cfg, callback, *, split):
            key = cfg["model"], cfg["context_size"]
            self.calls.append(key)
            if key in self.to_fail:
                raise TimeoutError("Time budget exhausted")
            values = [dict(row=int(i), lower=1., upper=2.) for i in split[-1]]
            if cfg.get("method") == "split_conformal":
                for value in values:
                    value["prediction"] = 1.5
            return dict(cfg, curve=values, evaluation="inference", nominal=cfg["confidence"], seconds=1)

        mock = patch("tabcompass.inference._run_one", side_effect=run)
        mock.start()
        self.addCleanup(mock.stop)

    def post(self, **changes):
        return self.client.post("/inference/jobs", headers={"X-TabCompass": "1"},
                                data=dict(self.args, **changes))

    def submit(self, **changes):
        response = self.post(**changes)
        self.assertEqual(response.status_code, 202, response.get_data())
        job = response.json
        deadline = monotonic() + 8
        while monotonic() < deadline:
            status = next(x for x in self.client.get("/inference/jobs").json if x["id"] == job["id"])
            if status["state"] not in ("queued", "running"):
                result = self.client.get("/inference/jobs/" + job["id"] + "/result")
                self.assertEqual(result.status_code, 200, status)
                return status, result.json
            sleep(.01)
        self.fail("Timed out")

    def test_new_models_and_retries_do_not_rerun_successful_fits(self):
        self.to_fail.add(("tree", 200))
        first, base = self.submit()
        self.assertEqual(first["settings"]["timeout_seconds"], 120)
        self.assertEqual(first["state"], "partial")
        self.calls.clear()
        models = ["knn", "tree", "linear"]
        added, combined = self.submit(reuse_experiment=base["experiment_id"], inference_model=models)
        self.assertEqual(self.calls, [("knn", 50), ("knn", 200)])
        self.assertEqual((added["total"], added["completed"]), (18, 18))
        self.assertEqual(added["interval_reuse"]["skipped"], 1)
        self.assertEqual(added["interval_reuse"]["reused"], 3)
        self.assertEqual(len(combined["results"]), 6)
        self.assertEqual(combined["results"][2]["curve"], base["results"][0]["curve"])
        self.assertEqual(base, self.client.get("/inference/jobs/" + first["id"] + "/result").json)
        self.calls.clear()
        self.to_fail.clear()
        # Re-open in another session to ensure archived results are self-contained.
        self.client = create_app(history_dir=self.path).test_client()
        final, merged = self.submit(reuse_experiment=combined["experiment_id"],
                                    timeout_seconds=240, inference_model=models)
        self.assertEqual(self.calls, [("tree", 200)])
        self.assertEqual((final["total"], final["completed"], final["state"]), (9, 9, "completed"))
        self.assertEqual(merged["succeeded"], 6)
        self.assertEqual(merged["interval_reuse"]["reused"], 5)

    def test_conformal_single_to_multiple_and_changed_inputs(self):
        self.args.update(method="split_conformal", calibration_size=50, context_size="200",
                         inference_model=["linear"], query_rows="2, 8, 5")
        _, base = self.submit()
        self.assertNotIn("results", base)
        self.args.update(inference_model=["tree", "linear"], reuse_experiment=base["experiment_id"])
        self.calls.clear()
        for change in [dict(calibration_size=40), dict(confidence=.9), dict(seed=23),
                       dict(query_rows="8, 2, 5"), dict(method="tabcuq", calibration_size=""),
                       dict(context_size="100"), dict(target="weight"),
                       dict(column_roles='{"origin":"ignore"}'), dict(device="cpu")]:
            with self.subTest(change):
                self.assertEqual(self.post(**change).status_code, 400)
        self.assertEqual(self.calls, [])
        job, result = self.submit()
        self.assertEqual(job["total"], 1)
        self.assertEqual(self.calls, [("tree", 200)])
        self.assertEqual(result["results"][1]["curve"], base["curve"])
        self.assertEqual([row["row"] for row in result["results"][0]["curve"]], [2, 8, 5])
        self.assertEqual(self.post(reuse_experiment=result["experiment_id"]).status_code, 400)

    def test_same_filename_changed_data_cannot_reuse(self):
        from io import BytesIO
        def sample(first):
            body = "x,y\n" + "".join(f"{i},{first+i}\n" for i in range(40))
            return (BytesIO(body.encode()), "table.csv")
        self.args.update(dataset="upload", target="y", context_size=10)
        _, base = self.submit(file=sample(1))
        self.calls.clear()
        request = dict(inference_model=["linear", "tree", "knn"], reuse_experiment=base["experiment_id"])
        self.assertEqual(self.post(file=sample(2), **request).status_code, 400)
        self.assertFalse(self.calls)
        _, result = self.submit(file=sample(1), **request)
        self.assertEqual(self.calls, [("knn", 10)])
        self.assertEqual(result["interval_reuse"]["reused"], 2)
