"""Progress fallback for a browser that buffers the original response."""
import json
from threading import Event
import tempfile
import unittest
from unittest.mock import patch

from tabcompass.web import create_app


class ProgressSnapshotTest(unittest.TestCase):
    def test_one_snapshot_per_tab_and_run_is_released_even_on_error(self):
        ready, finish = Event(), Event()

        def work(progress_callback, **kwargs):
            for model, status, reused in [("tree", "ok", True), ("linear", "error", False)]:
                progress_callback(dict(type="finished", model=model, status=status, reused=reused,
                                       message="sensitive", raw_data="never in a snapshot"))
            progress_callback(dict(type="running", model="forest", completed=2, total=3,
                                   private_path="/example/input", predictions=[1, 2]))
            ready.set()
            finish.wait(10)
            raise RuntimeError("simulated failure")

        with tempfile.TemporaryDirectory() as home, patch("tabcompass.web.run_inference", work):
            app = create_app(history_dir=home)
            client = app.test_client()
            headers = {"X-TabCompass": "1", "X-TabCompass-Page": "a" * 32, "X-TabCompass-Progress": "c" * 32}
            other = {**headers, "X-TabCompass-Page": "b" * 32}
            wrong = {**headers, "X-TabCompass-Progress": "d" * 32}
            path = "/_workspace?action=progress"
            for h in (headers, other):
                self.assertEqual(client.post("/_workspace?action=open", headers=h).status_code, 200)
            self.assertEqual(client.post(path, headers={"X-TabCompass": "1"}).status_code, 400)
            response = client.post("/run/stream", headers=headers, data={"evaluation": "inference"}, buffered=False)
            try:
                self.assertTrue(ready.wait(5))
                self.assertIsNone(client.post(path, headers=other).get_json())
                self.assertIsNone(client.post(path, headers=wrong).get_json())
                snapshot = client.post(path, headers=headers).get_json()
                self.assertEqual(snapshot, dict(type="running", model="forest", completed=2,
                                                total=3, sequence=3, failures=1, reused_steps=1))
            finally:
                finish.set()
            lines = [json.loads(line) for line in response.data.splitlines()]
            response.close()
            self.assertEqual([line["sequence"] for line in lines[:-1]], [1, 2, 3])
            self.assertEqual(lines[-1]["type"], "error")
            self.assertIsNone(client.post(path, headers=headers).get_json())
