"""Exercise single/combined TabCUQ simulations without downloading models."""

import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from tabcompass import run_tabcuq
from tabcompass._inference_jobs import InferenceJobs
from tabcompass.web import create_app


SETTINGS = dict(model="kernel", context_size=[12, 24], bootstrap=3, repetitions=1,
                device="auto", scenario="U6", confidence=.9, timeout_seconds=20, seed=137)


class TabCUQGridTest(unittest.TestCase):
    def test_legacy_and_combined_shapes(self):
        events = []
        out = run_tabcuq(**SETTINGS, progress_callback=events.append)
        standalone = run_tabcuq(**dict(SETTINGS, model=["kernel"], context_size=[24, 24]))
        self.assertNotIn("results", standalone)
        self.assertEqual(out["results"][1]["curve"], standalone["curve"])
        self.assertEqual([len(r["first_context"]) for r in out["results"]], [12, 24])
        self.assertEqual([r["status"] for r in out["comparison"]], ["ok", "ok"])
        self.assertTrue(all(e["total"] == 18 for e in events))
        self.assertEqual([e["completed"] for e in events if e["type"] == "finished"], [9, 18])
        for invalid in [dict(model=[]), dict(model=["kernel", "unknown"]), dict(context_size=[]),
                        dict(context_size=[12, 1]), dict(context_size=[24, False])]:
            with self.assertRaises(ValueError):
                run_tabcuq(**dict(SETTINGS, **invalid))

    def test_empty_error_still_explains_the_failed_combination(self):
        for message in ("", "'"):
            with patch("tabcompass.inference._run_one", side_effect=RuntimeError(message)):
                with self.assertRaisesRegex(ValueError, r"tabicl \(n=200\): RuntimeError without details"):
                    run_tabcuq(**dict(SETTINGS, model=["tabicl", "kernel"], context_size=200))

    def test_auto_retries_native_metal_exit_on_cpu_for_both_methods(self):
        from pathlib import Path
        import sys
        from tabcompass.inference import _run_one

        def status(task, model, device):
            return dict(ready=True, weight_path="unused", device="cpu" if device == "cpu" else "mps")

        def worker(module, folders, timeout, log, env, **kwargs):
            budgets.append(timeout)
            if len(budgets) == 1:
                return -6, None  # Native abort with no Python exception or stderr.
            (Path(folders[0]) / "result.json").write_text("{}", encoding="utf-8")
            return 0, None

        with patch("tabcompass.inference.foundation_status", side_effect=status), \
             patch("tabcompass.inference.resolve_runtime", side_effect=lambda d, **kw: (sys.executable, d)), \
             patch("tabcompass.inference.run_worker", side_effect=worker):
            for method in ("tabcuq", "split_conformal"):
                cfg = dict(SETTINGS, context_size=200, model="tabicl", method=method, calibration_size=20)
                budgets = []
                row = _run_one(cfg, None)
                self.assertEqual((row["device"], row["fallback"]), ("cpu", "mps_to_cpu"))
                self.assertEqual(len(budgets), 2)
                self.assertLessEqual(budgets[1], cfg["timeout_seconds"])
                budgets = []
                with self.assertRaisesRegex(RuntimeError, "exited with code -6"):
                    _run_one(dict(cfg, device="mps"), None)
                self.assertEqual(len(budgets), 1)

    def test_unavailable_model_does_not_erase_comparable_results(self):
        with patch("tabcompass.inference.foundation_status", return_value=dict(ready=False, device="cpu")):
            out = run_tabcuq(**dict(SETTINGS, model=("tabicl", "kernel")))
        self.assertEqual([(r["model"], r["context_size"], r["status"]) for r in out["results"]],
                         [("tabicl", 12, "error"), ("kernel", 12, "ok"),
                          ("tabicl", 24, "error"), ("kernel", 24, "ok")])

    def test_background_restore_and_export(self):
        headers = {"X-TabCompass": "1"}
        with tempfile.TemporaryDirectory() as history, create_app(history_dir=history).test_client() as client:
            response = client.post("/inference/jobs", data=dict(SETTINGS, inference_model="kernel",
                                   context_size="12， 24, 12"), headers=headers)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json["total"], 18)
            self.assertEqual(response.json["settings"]["context_size"], [12, 24])
            endpoint = "/inference/jobs/" + response.json["id"] + "/result"
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                report = client.get(endpoint)
                if report.status_code == 200:
                    break
                time.sleep(.05)
            self.assertEqual(report.status_code, 200)
            self.assertEqual(len(report.json["results"]), 2)
            self.assertIn("experiment_id", report.json)
            for sizes in ["", "10.5", "10,abc", "2 3"]:
                self.assertEqual(client.post("/inference/jobs", data={"context_size": sizes},
                                             headers=headers).status_code, 400)

    def test_cancellation_covers_all_combinations(self):
        archived, started = [], []
        active, resume = threading.Event(), threading.Event()
        def one(cfg, callback):
            started.append(cfg["context_size"])
            active.set()
            resume.wait(5)
            callback(dict(type="running", completed=1))
            return dict(model=cfg["model"], context_size=cfg["context_size"])
        with patch("tabcompass.inference._run_one", side_effect=one):
            jobs = InferenceJobs(on_result=lambda *args: archived.append(args))
            id_ = jobs.submit(SETTINGS)["id"]
            self.assertTrue(active.wait(5))
            self.assertEqual(jobs.cancel(id_)["state"], "cancelling")
            resume.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and jobs.get(id_)["state"] != "cancelled":
                time.sleep(.01)
            self.assertEqual(jobs.get(id_)["state"], "cancelled")
            self.assertEqual(started, [12])
            self.assertFalse(archived)
