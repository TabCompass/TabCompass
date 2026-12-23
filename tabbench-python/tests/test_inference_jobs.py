import tempfile
import threading
import time
import unittest

from tabcompass._inference_jobs import InferenceJobs
from tabcompass.web import create_app

SETTINGS = dict(model="kernel", context_size=30, bootstrap=4, repetitions=2, seed=42,
                device="auto", timeout_seconds=60, scenario="U8", confidence=.9)


class InferenceJobTest(unittest.TestCase):
    def test_queue_cancel_and_continue_after_error(self):
        entered, release = threading.Event(), threading.Event()
        order = []

        def evaluate(seed, progress_callback, **kwargs):
            order.append(seed)
            if seed == 1:
                entered.set()
                release.wait(4)
                progress_callback(dict(completed=1))
            if seed == 3:
                raise TimeoutError("time budget")
            if seed == 4:
                raise ValueError("invalid model configuration")
            return seed

        jobs = InferenceJobs(evaluate)
        ids = [jobs.submit(dict(SETTINGS, seed=i))["id"] for i in range(1, 6)]
        self.assertTrue(entered.wait(4))
        self.assertEqual(jobs.cancel(ids[1])["state"], "cancelled")
        self.assertEqual(jobs.cancel(ids[0])["state"], "cancelling")
        release.set()
        deadline = time.monotonic() + 5
        while jobs.get(ids[-1])["state"] != "completed" and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(order, [1, 3, 4, 5])
        self.assertEqual([jobs.get(i)["state"] for i in ids], ["cancelled", "cancelled", "timeout", "failed", "completed"])
        self.assertEqual(jobs.get(ids[-1])["result"], 5)
        self.assertFalse(any("result" in j for j in jobs.list()))

    def test_web_job_survives_client_and_rejects_invalid_setting(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        app = create_app(history_dir=folder.name)
        headers = {"X-TabCompass": "1"}
        with app.test_client() as client:
            self.assertEqual(client.post("/inference/jobs", data={"scenario": "bad"}, headers=headers).status_code, 400)
            response = client.post("/inference/jobs", data=SETTINGS, headers=headers)
            self.assertEqual(response.status_code, 202)
            job = response.json["id"]
        with app.test_client() as client:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                summary, = client.get("/inference/jobs").json
                if summary["state"] not in ("queued", "running"):
                    break
                time.sleep(.05)
            self.assertEqual(summary["state"], "completed", summary)
            self.assertEqual(summary["completed"], 20)
            result = client.get(f"/inference/jobs/{job}/result").json
            self.assertEqual((result["scenario"], result["nominal"], len(result["curve"])), ("U8", .9, 20))
