"""The UI may evaluate a ready model while a setup request is pending."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from tabcompass import catalog_adapters, web


class ConcurrentPreparationTest(unittest.TestCase):
    def test_inference_scope_only_probes_its_regression_backends(self):
        with TemporaryDirectory() as folder, patch.object(web.foundation, "foundation_status",
                return_value={"ready": True, "device": "cpu"}) as status, \
                patch("tabcompass.platform_support.cpu_status", side_effect=AssertionError("Unrelated CPU probe")), \
                patch.object(catalog_adapters, "catalog_status", side_effect=AssertionError("Unrelated adapter")):
            app = web.create_app(history_dir=folder)
            response = app.test_client().get("/models?task=regression&device=auto&scope=inference")
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertTrue({"tabicl", "tabdpt", "kumo"}.issubset(payload["statuses"]))
            self.assertTrue(all(c.args == ("regression",) for c in status.call_args_list))

    def test_both_launchers_enable_threaded_requests(self):
        # No actual socket or browser. Both editions use the same web server.
        for edition in ("Python", "R"):
            with self.subTest(edition=edition), patch.object(
                sys, "argv", ["tabcompass", "--edition", edition, "--no-browser"]
            ), patch.object(web, "make_server") as serve, patch.object(web, "create_app") as create, patch("builtins.print"):
                create.return_value.extensions["tabcompass"].nonce = "a" * 32
                web.main()
                create.assert_called_once_with(edition)
                self.assertIs(serve.call_args.kwargs["threaded"], True)

    def test_setup_does_not_block_live_status_and_streamed_evaluation(self):
        for edition in ("Python", "R"):
            with self.subTest(edition=edition), TemporaryDirectory() as folder, patch.dict(
                os.environ, TABBENCHR_CACHE_DIR=str(Path(folder) / "cache"), HF_HUB_OFFLINE="1", PIP_NO_INDEX="1"
            ):
                app = web.create_app(edition, history_dir=Path(folder) / "history")
                started, release = Event(), Event()
                headers = {"X-TabCompass": "1"}

                def prepare(model, task, device, weights_path):
                    started.set()
                    if not release.wait(90):
                        raise TimeoutError("The test never released model preparation.")
                    return {"ready": True, "device": device}

                def setup_request():
                    with app.test_client() as client:
                        return client.post("/prepare/classification", headers=headers,
                                           data={"model": "lightpfn_2", "device": "cpu"})

                def evaluate():
                    with app.test_client() as client:
                        status = client.get("/models?task=classification&device=cpu")
                        run = client.post("/run/stream", headers=headers, buffered=True, data={
                            "dataset": "iris", "target": "Species", "task": "classification",
                            "model": "tree", "fraction": "0.75", "seed": "42", "device": "cpu",
                        })
                    return status, run

                # Separate in-memory clients exercise the actual routes. Only
                # the installer is mocked, so no downloads or live server.
                with patch.object(catalog_adapters, "prepare_catalog_model", side_effect=prepare) as setup, \
                        ThreadPoolExecutor(max_workers=2) as pool:
                    pending = pool.submit(setup_request)
                    try:
                        self.assertTrue(started.wait(5))
                        status, run = pool.submit(evaluate).result(timeout=60)
                        self.assertEqual(status.status_code, 200)
                        self.assertFalse(status.json["statuses"]["lightpfn_2"]["ready"])
                        self.assertEqual(run.status_code, 200)
                        events = [json.loads(line) for line in run.data.splitlines()]
                        self.assertEqual(events[-1]["type"], "result", events[-1])
                        scores = events[-1]["result"]["scores"]
                        self.assertEqual([(r["model"], r["status"]) for r in scores], [("tree", "ok")])
                        self.assertFalse(pending.done(), "Setup must still be waiting when the result is returned.")
                    finally:
                        release.set()
                    response = pending.result(timeout=5)
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.json["ready"])
                    setup.assert_called_once_with("lightpfn_2", "classification", "cpu", None)


if __name__ == "__main__":
    unittest.main()

