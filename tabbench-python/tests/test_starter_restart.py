"""A starter can replace a workbench, but never act on a stale PID or port."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock, skipUnless

from tabcompass._session import Activity, singleton

START = Path(__file__).resolve().parents[2] / "TabBench-demo/lightweight/start_tabcompass.py"


@skipUnless(START.is_file(), "requires cross-platform starter source")
class StarterTests(TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("starter", START)
        self.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launch)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = mock.patch.dict(os.environ, TABBENCH_LAUNCH_HOME=folder.name)
        env.start()
        self.addCleanup(env.stop)
        self.folder = Path(folder.name) / "sessions"
        self.folder.mkdir()

    def test_only_current_lock_owner_accepts_stop(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with singleton("Python") as (_, publish):
                stop = publish(35124, "a" * 32)
                (self.folder / ("Python-" + "b" * 32 + ".stop")).touch()
                self.assertFalse(stop())
                future = pool.submit(self.launch.close_workbenches)
                for _ in range(100):
                    if stop():
                        break
                    Event().wait(.02)
                self.assertTrue(stop())
                self.assertFalse(future.done())
            future.result(timeout=3)
            self.assertFalse(stop())

    def test_stale_marker_does_nothing(self):
        marker = self.folder / "R.json"
        marker.write_text(json.dumps(dict(pid=os.getpid(), nonce="0"*32, port=3344)))
        (self.folder / "R.lock").touch()
        self.launch.close_workbenches()
        self.assertFalse(list(self.folder.glob("*.stop")))
        marker.write_text(json.dumps(dict(pid=55, nonce="../file", port=3344)))
        self.assertIsNone(self.launch.read_session(marker))

    def test_drain_waits_for_request_and_jobs(self):
        jobs = mock.Mock(working=True)
        jobs.list.return_value = [dict(id="one", state="running"), dict(id="two", state="done")]
        activity = Activity(jobs)
        event = Event()
        with activity.task(event):
            self.assertFalse(activity.drain())
            self.assertTrue(event.is_set())
            jobs.cancel.assert_called_once_with("one")
            jobs.list.return_value = []
        self.assertFalse(activity.drain())
        jobs.working = False
        self.assertTrue(activity.drain())

    def test_restart_even_when_idle_timeout_disabled(self):
        jobs = mock.Mock(working=False)
        jobs.list.return_value = []
        shutdown = Event()
        activity = Activity(jobs)
        with activity.monitor(mock.Mock(shutdown=shutdown.set), 0, lambda: True):
            self.assertTrue(shutdown.wait(3))

    def test_busy_restart_refused_without_cancelling_an_active_fit(self):
        jobs = mock.Mock(working=False)
        jobs.list.return_value = []
        activity = Activity(jobs)
        server = mock.Mock()
        with singleton("Python") as (_, publish):
            request = publish(35124, activity.nonce)
            event = Event()
            with activity.task(event), activity.monitor(server, 0, request):
                with self.assertRaisesRegex(ValueError, "busy"):
                    self.launch.close_workbenches()
                self.assertFalse(event.is_set())
                self.assertFalse(activity.stopping)
                self.assertFalse(request())
                server.shutdown.assert_not_called()
                jobs.cancel.assert_not_called()

    def test_queued_restart_refused_and_pre_guarded_releases_left_alone(self):
        jobs = mock.Mock(working=True)
        jobs.list.return_value = [dict(id="one", state="queued")]
        activity = Activity(jobs)
        with singleton("R") as (_, publish):
            request = publish(35124, activity.nonce)
            with activity.monitor(mock.Mock(), 0, request):
                with self.assertRaisesRegex(ValueError, "busy"):
                    self.launch.close_workbenches()
                jobs.cancel.assert_not_called()
                marker = self.folder / "R.json"
                data = json.loads(marker.read_text())
                data.pop("safe_restart")
                marker.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "older"):
                    self.launch.close_workbenches()
                self.assertFalse(request())
