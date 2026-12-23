"""Offline checks for closing the last browser page and cancelling its work."""
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

from tabcompass._session import Activity, desktop_prompt
from tabcompass.web import create_app


class WorkspaceExitTests(unittest.TestCase):
    def setUp(self):
        self.jobs = Mock(working=False)
        self.jobs.list.return_value = []
        self.activity = Activity(self.jobs)
        self.page = self.activity.page_action

    def test_reload_and_other_pages_prevent_shutdown(self):
        with patch("tabcompass._session.time.monotonic", return_value=100) as now:
            self.activity.last = 100
            self.page("one", "open")
            self.page("two", "open")
            self.assertEqual(self.page("one", "leave")["others"], 1)
            now.return_value = 110
            self.assertFalse(self.activity.expired(300))
            self.page("two", "leave")
            now.return_value = 114
            self.assertFalse(self.activity.expired(300))
            self.page("reloaded", "open")
            now.return_value = 120
            self.assertFalse(self.activity.expired(300))
            self.page("reloaded", "leave")
            now.return_value = 126
            self.assertTrue(self.activity.expired(300))

    def test_leave_never_cancels_active_work(self):
        self.page("one", "open")
        stop = self.activity.page_stop("one")
        self.page("one", "leave")
        self.jobs.working = True
        with patch("tabcompass._session.time.monotonic", return_value=self.activity.last + 60):
            self.assertFalse(self.activity.expired(300))
            self.jobs.working = False
            with self.activity.task():
                self.assertFalse(self.activity.expired(300))
            self.assertTrue(self.activity.expired(300))
        self.assertFalse(stop.is_set())
        self.jobs.cancel.assert_not_called()

    def test_stop_is_limited_to_one_page(self):
        for token in ("one", "two"):
            self.page(token, "open")
            self.activity.remember_job(token, token)
        self.jobs.list.return_value = [dict(id="one", state="queued"), dict(id="two", state="running")]
        self.assertEqual(self.page("one", "status"), dict(others=1, jobs=1))
        self.jobs.cancel.assert_not_called()
        self.page("one", "stop")
        self.jobs.cancel.assert_called_once_with("one")
        self.assertTrue(self.activity.page_stop("one").is_set())
        self.assertFalse(self.activity.page_stop("two").is_set())

    def test_desktop_question_after_last_close(self):
        for choice in ("stop", "continue", "reopen", "unavailable"):
            with self.subTest(choice=choice):
                self.jobs.reset_mock()
                self.jobs.working = True
                self.jobs.list.return_value = [dict(id="one", state="running"), dict(id="two", state="queued")]
                def question(language, dismissed):
                    if choice == "reopen":
                        self.page("one", "open")
                    if choice == "unavailable":
                        raise OSError("headless")
                    return choice in ("stop", "reopen")

                self.activity.ask = Mock(side_effect=question)
                self.page("one", "open")
                stop = self.activity.page_stop("one")
                with self.activity.task(stop):
                    self.page("one", "leave", "zh")
                    self.assertFalse(self.activity.expired(300))
                    self.activity.ask.assert_not_called()
                    with patch("tabcompass._session.time.monotonic", return_value=self.activity.close_after + 1):
                        self.assertFalse(self.activity.expired(300))
                        self.activity.dialog.join(timeout=2)
                        self.assertFalse(self.activity.dialog.is_alive())
                        self.assertFalse(self.activity.expired(300))
                    self.activity.ask.assert_called_once_with("zh", self.activity.dismissed)
                    self.assertEqual(stop.is_set(), choice == "stop")
                    self.assertEqual(self.jobs.cancel.call_count, 2 if choice == "stop" else 0)

    def test_macos_dialog_needs_explicit_stop(self):
        with patch("tabcompass._session.sys.platform", "darwin"), patch("tabcompass._session.Path.is_file", return_value=True), \
                patch("tabcompass._session.subprocess.Popen") as launch:
            process = launch.return_value.__enter__.return_value
            process.poll.return_value = 0
            ask = desktop_prompt()
            for code, output, result in [(0, b"keep", False), (1, b"", False), (0, b"stop\n", True)]:
                process.returncode = code
                process.stdout.read.return_value = output
                self.assertIs(ask("zh", Event()), result)
            script = launch.call_args.args[0][-1]
            self.assertIn("继续运行", script)
            self.assertIn("default button 2", script)

    def test_stream_disconnection_waits_for_desktop_choice(self):
        resume, interrupted = Event(), Event()
        def work(progress_callback, **kwargs):
            progress_callback({"type": "running"})
            resume.wait(3)
            try:
                progress_callback({"type": "running"})
            except RuntimeError:
                interrupted.set()
                raise
            raise AssertionError("expected stop at progress callback")

        with tempfile.TemporaryDirectory() as home, patch("tabcompass.web.run_inference", work):
            app = create_app(history_dir=home)
            client = app.test_client()
            activity = app.extensions["tabcompass"]
            activity.ask = Mock(return_value=True)
            headers = {"X-TabCompass": "1", "X-TabCompass-Page": "e" * 32}
            client.post("/_workspace?action=open", headers=headers)
            response = client.post("/run/stream", headers=headers, data={"evaluation": "inference"}, buffered=False)
            self.assertEqual(response.status_code, 200)
            response.close()
            client.post("/_workspace?action=leave", headers=headers)
            try:
                self.assertFalse(activity.expired(300))
                activity.ask.assert_not_called()
                with patch("tabcompass._session.time.monotonic", return_value=activity.close_after + 1):
                    self.assertFalse(activity.expired(300))
                    activity.dialog.join(timeout=2)
                activity.ask.assert_called_once()
            finally:
                resume.set()
            self.assertTrue(interrupted.wait(2))

    def test_session_actions_require_local_headers_and_a_registered_page(self):
        with tempfile.TemporaryDirectory() as home:
            client = create_app(history_dir=home).test_client()
            headers = {"X-TabCompass": "1", "X-TabCompass-Page": "b" * 32}
            self.assertEqual(client.post("/_workspace?action=open").status_code, 403)
            self.assertEqual(client.post("/_workspace?action=open",
                headers={**headers, "Origin": "https://example.com"}).status_code, 403)
            self.assertEqual(client.post("/_workspace?action=stop", headers=headers).status_code, 409)
            for action in ("open", "status", "exit"):
                self.assertEqual(client.post("/_workspace?action=" + action, headers=headers).status_code, 200)
            self.assertEqual(client.post("/_workspace?action=stop", headers=headers).status_code, 409)
