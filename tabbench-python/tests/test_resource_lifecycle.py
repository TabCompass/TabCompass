"""Regression checks for cleanup, GPU retry and shared TabCUQ results. No downloads."""
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd

from tabcompass import benchmark, inference
from tabcompass._inference_jobs import InferenceJobs
from tabcompass._process import run_probe, run_with_fallback
from tabcompass._session import Activity, singleton
from tabcompass.web import create_app

SETTINGS = dict(model="kernel", context_size=20, bootstrap=2, repetitions=1, seed=42,
                device="auto", timeout_seconds=20, scenario="U1", confidence=.95)


class ResourceLifecycle(unittest.TestCase):
    def test_only_auto_retries_and_respects_one_deadline(self):
        seen = []

        def attempt(device, budget):
            seen.append((device, budget))
            if device == "cpu":
                return {"device": device}
            raise RuntimeError("CUDA error: unknown error")

        with patch("tabcompass._process.time.monotonic", side_effect=[11, 15]):
            result = run_with_fallback("auto", 9, attempt)
        self.assertEqual(seen, [("auto", 9), ("cpu", 5)])
        self.assertEqual(result["fallback"], "cuda_to_cpu")
        with self.assertRaises(RuntimeError):
            run_with_fallback("cuda", 9, attempt)
        self.assertEqual(len(seen), 3)
        with patch("tabcompass._process.time.monotonic", side_effect=[0, 10]), self.assertRaises(TimeoutError):
            run_with_fallback("auto", 9, attempt)
        self.assertEqual(len(seen), 4)
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            run_with_fallback("auto", 9, lambda *_: (_ for _ in ()).throw(RuntimeError("invalid checkpoint")))

    def test_evaluation_and_inference_restart_in_a_fresh_worker(self):
        oom = "GPU memory is insufficient. Close other GPU jobs, use fewer rows or switch to CPU."
        for mod, name in [(benchmark, "_run_model_once"), (inference, "_run_attempt")]:
            with self.subTest(mod=mod), patch.object(mod, name, side_effect=[RuntimeError(oom), {}]) as calls:
                if mod is benchmark:
                    out = benchmark._run_model(None, dict(device="auto"), 20)
                    settings = [call.args[1] for call in calls.call_args_list]
                else:
                    out = inference.run_tabcuq(**dict(SETTINGS, model="tabicl"))
                    settings = [call.args[0] for call in calls.call_args_list]
                self.assertEqual([job["device"] for job in settings], ["auto", "cpu"])
                self.assertEqual(out["device"], "cpu")
                self.assertIn("CPU", out["message"])

    def test_active_jobs_and_streams_keep_session_alive(self):
        jobs = InferenceJobs()
        activity = Activity(jobs)
        with patch("tabcompass._session.time.monotonic", return_value=100):
            activity.last = 0
            self.assertTrue(activity.expired(10))
            jobs.working = True
            self.assertFalse(activity.expired(10))
            jobs.working = False
            with activity.task():
                activity.last = 0
                self.assertFalse(activity.expired(10))
            self.assertFalse(activity.expired(10))

    def test_stale_session_file_is_not_reused(self):
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, TABBENCH_LAUNCH_HOME=path):
            marker = Path(path) / "sessions" / "Python.json"
            marker.parent.mkdir()
            marker.write_text("invalid", encoding="utf8")
            with singleton("Python") as (url, publish):
                self.assertIsNone(url)
                publish(39999, "test")
                self.assertTrue(marker.is_file())
            self.assertFalse(marker.exists())

    def test_probe_kills_its_own_descendants_on_timeout(self):
        import psutil
        with tempfile.TemporaryDirectory() as path:
            log = Path(path) / "child"
            code = ("import time,sys,subprocess,pathlib; p=subprocess.Popen([sys.executable,'-c',"
                    "'import time; time.sleep(15)']); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(15)")
            with self.assertRaises(subprocess.TimeoutExpired):
                run_probe(sys.executable, code, [str(log)], timeout=2)
            pid = int(log.read_text())
            for _ in range(40):
                # The child can exit between a PID check and reading status.
                try:
                    if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                        return
                except psutil.NoSuchProcess:
                    return
                time.sleep(.05)
            self.fail("An import probe left a child running")

    def test_only_selected_rows_survive_the_request(self):
        jobs = InferenceJobs()
        jobs.working = True  # inspect a queued job before the worker can take it
        frame = pd.DataFrame({"a": range(600), "unused": ["x"]*600, "y": range(600)})
        reference = weakref.ref(frame)
        entry = jobs.submit(dict(SETTINGS, scenario="real", features=["a"], target="y", query_rows=[8, 9]),
                            data=frame)
        key = entry["id"]
        del frame
        gc.collect()
        self.assertIsNone(reference())
        x, y, q, rows = jobs.jobs[key]["_split"]
        self.assertEqual((x.shape, q.shape), ((20, 1), (2, 1)))
        self.assertFalse(np.isin(y, [7, 8]).any())
        self.assertEqual(rows.tolist(), [8, 9])
        jobs.cancel(key)
        self.assertNotIn("_split", jobs.jobs[key])
        self.assertFalse(jobs.pending)

    def test_partial_downloads_from_history_and_releases_curves(self):
        with tempfile.TemporaryDirectory() as path, patch("tabcompass.inference.foundation_status",
                return_value={"ready": False, "device": "cpu"}):
            app = create_app(history_dir=path)
            endpoint = "/inference/jobs"
            with app.test_client() as client:
                headers = {"X-TabCompass": "1"}
                reply = client.post(endpoint, data=dict(SETTINGS, inference_model=["kernel", "tabicl"]), headers=headers)
                key = reply.json["id"]
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    entry, = client.get(endpoint).json
                    if entry["state"] not in ("running", "queued"):
                        break
                    time.sleep(.03)
                self.assertEqual(entry["state"], "partial", entry)
                self.assertEqual((entry["succeeded"], entry["failed"], entry["completed"]), (1, 1, 8))
                self.assertNotIn("result", app.extensions["tabcompass"].jobs.jobs[key])
                output = client.get(f"{endpoint}/{key}/result").json
                self.assertEqual(output["results"][0]["status"], "ok")
                self.assertEqual(output["results"][1]["status"], "error")
                self.assertTrue(output["results"][0]["curve"])
                self.assertIn("experiment_id", output)
                client.post("/experiments/" + output["experiment_id"] + "/delete", headers=headers)
                self.assertEqual(client.get(endpoint).json, [])

    def test_library_and_inference_use_the_same_regressors(self):
        self.assertTrue(set(inference.UQ_MODELS) - {"kernel"} <= set(benchmark.MODEL_IDS))
        self.assertTrue({"mlp", "tabm", "xgboost", "catboost", "linear", "tree"} <= set(inference.UQ_MODELS))
        with tempfile.TemporaryDirectory() as path, patch("tabcompass.web.foundation.foundation_status",
                return_value={"ready": False, "device": "cpu"}), patch("tabcompass.platform_support.cpu_status",
                return_value={"ready": True, "device": "cpu"}) as probe:
            with create_app(history_dir=path).test_client() as client:
                status = client.get("/models?scope=inference&selected=xgboost").json
                self.assertTrue(status["statuses"]["xgboost"]["ready"])
                self.assertTrue(status["statuses"]["linear"]["ready"])
                self.assertEqual(probe.call_count, 1)
