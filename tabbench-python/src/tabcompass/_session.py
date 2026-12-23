"""One managed loopback workbench per edition and user. No persistent daemon."""
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from threading import Event, Lock, Thread
import time

from ._release import VERSION
from ._runtime import cache_root


def _try_lock(handle):
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    return True


def _existing(path):
    try:
        item = json.loads(path.read_text("utf-8"))
        port = int(item["port"])
        if not 0 < port < 65536:
            return
        client = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            client.request("GET", "/_session")
            response = client.getresponse()
            if response.status == 200 and response.read(128).decode("ascii") == item["nonce"]:
                if item.get("version") != VERSION or item.get("package") != "tabcompass":
                    raise RuntimeError("A different TabCompass version is still open. Close it after any running jobs "
                                       "finish and start this version again.")
                return f"http://127.0.0.1:{port}/"
        finally:
            client.close()
    except (HTTPException, ValueError, TypeError, KeyError, OSError):
        return


@contextmanager
def singleton(edition, isolated=False):
    """An OS lock dies with its owner. A stale port alone can never count as a match."""
    if isolated:
        yield None, lambda port, nonce: None
        return
    override = os.environ.get("TABBENCH_LAUNCH_HOME")
    folder = (Path(override) if override else cache_root()) / "sessions"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = folder / (edition + ".json")
    with (folder / (edition + ".lock")).open("a+b") as handle:
        deadline = time.monotonic() + 45
        while not _try_lock(handle):
            url = _existing(marker)
            if url:
                yield url, None
                return
            if time.monotonic() > deadline:
                raise RuntimeError("A workbench is starting or unresponsive. Retry shortly.")
            time.sleep(.15)
        stage = marker.with_suffix(".tmp")
        marker.unlink(missing_ok=True)

        signal = None

        def publish(port, nonce):
            nonlocal signal
            # Only the current, lock-owning session consumes this private
            # request. Stale requests cannot stop a subsequent instance.
            signal = folder / f"{edition}-{nonce}.stop"
            stage.write_text(json.dumps(dict(port=int(port), nonce=nonce, pid=os.getpid(), package="tabcompass", version=VERSION, restart=1, safe_restart=True)), "utf-8")
            stage.replace(marker)
            def request():
                return signal.is_file()

            def reject():
                signal.unlink(missing_ok=True)
                signal.with_suffix(".busy").touch()

            request.reject = reject
            return request

        try:
            yield None, publish
        finally:
            marker.unlink(missing_ok=True)
            stage.unlink(missing_ok=True)
            if signal is not None:
                signal.unlink(missing_ok=True)
                signal.with_suffix(".busy").unlink(missing_ok=True)


def desktop_prompt():
    """Return a local desktop question, or None for a headless session."""
    if sys.platform == "darwin":
        if not Path("/usr/bin/osascript").is_file():
            return None
    elif sys.platform != "win32":
        if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")) or not shutil.which("zenity"):
            return None

    def ask(language, dismissed):
        zh = language == "zh"
        question = ("最后一个 TabCompass 页面已关闭，仍有任务在运行。是否结束任务并退出？"
                    if zh else "The last TabCompass tab closed with tasks still running. Stop tasks and exit?")
        keep = "继续运行" if zh else "Keep running"
        stop = "结束任务并退出" if zh else "Stop tasks and exit"
        if sys.platform == "win32":
            import ctypes
            hint = "选择“否”可让任务继续运行。" if zh else "Choose No to keep tasks running."
            # Yes/No, default No. The dialog belongs to this server process.
            return ctypes.windll.user32.MessageBoxW(None, question + "\n" + hint, "TabCompass", 0x10124) == 6
        if sys.platform == "darwin":
            # Fixed, translated strings only. No uploaded or user-supplied text.
            script = (f'set choice to display dialog "{question}" with title "TabCompass" buttons {{"{stop}", "{keep}"}} '
                      'default button 2 cancel button 2 giving up after 60\n'
                      'if gave up of choice then return "keep"\n'
                      f'if (button returned of choice) is "{stop}" then return "stop"')
            cmd = ["/usr/bin/osascript", "-e", script]
        else:
            cmd = ["zenity", "--question", "--title=TabCompass", "--text=" + question,
                   "--ok-label=" + stop, "--cancel-label=" + keep, "--default-cancel", "--timeout=60"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            while proc.poll() is None:
                if dismissed.wait(.2):
                    if proc.poll() is None:
                        proc.terminate()
                    return False
            return proc.returncode == 0 and (sys.platform != "darwin" or proc.stdout.read().strip() == b"stop")

    return ask


class Activity:
    """Cover request bodies, streamed responses, disconnections and background work."""
    def __init__(self, jobs):
        self.nonce = secrets.token_hex(16)
        self.jobs = jobs
        self.lock = Lock()
        self.active = 0
        self.last = time.monotonic()
        self.pages = {}
        self.close_after = None
        self.ask = None
        self.last_language = None
        self.streams = {}
        self.dismissed = Event()
        self.dialog = None
        self.stopping = False

    def page_action(self, token, action, language="en"):
        """A page has a unique lifetime, independent of its URL or window name."""
        with self.lock:
            if action == "open":
                self.dismissed.set()
                self.pages.setdefault(token, (Event(), set()))
                self.close_after = None
                self.last_language = None
            if action in ("leave", "exit"):
                removed = self.pages.pop(token, None)
                if removed and not self.pages:
                    # Reload and back/forward navigation also send pagehide.
                    self.close_after = time.monotonic() + (5 if action == "leave" else .25)
                    self.last_language = language if action == "leave" and self.ask else None
                return dict(others=len(self.pages))
            if token not in self.pages:
                raise KeyError(token)
            others = len(self.pages) - 1
            stop, submitted = self.pages[token]
            pending = [job["id"] for job in self.jobs.list()
                       if job["state"] in ("running", "queued", "cancelling")]
            submitted.intersection_update(pending)
            # Only the last page may request cancellation of orphaned jobs.
            owned = [key for key in pending if not others or key in submitted]
            streams = [event for event in self.streams.values() if not others or event is stop]
            if action == "stop":
                stop.set()
                for event in streams:
                    event.set()
                self._cancel(owned)
            return dict(others=others, jobs=len(owned) + len(streams))

    def _cancel(self, keys):
        for key in keys:
            try:
                self.jobs.cancel(key)
            except KeyError:  # Completed and trimmed between snapshots.
                pass

    def _confirm_close(self, dismissed, language, streams, jobs):
        try:
            if dismissed.is_set() or not self.ask(language, dismissed):
                return
        except (OSError, subprocess.SubprocessError):
            return  # A missing dialog never means consent to stop work.
        with self.lock:
            if self.pages or dismissed.is_set():
                return  # The user has reopened the workbench.
            for stop in streams:
                stop.set()
            self._cancel(jobs)

    def page_stop(self, token):
        with self.lock:
            page = self.pages.get(token)
            return page[0] if page else None

    def remember_job(self, token, key):
        with self.lock:
            if token in self.pages:
                self.pages[token][1].add(key)

    @contextmanager
    def task(self, stop=None):
        identity = object()
        with self.lock:
            self.active += 1
            if stop is not None:
                self.streams[identity] = stop
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1
                self.streams.pop(identity, None)
                self.last = time.monotonic()

    def wrap(self, app):
        def serve(environ, start_response):
            with self.task():
                if self.stopping:
                    start_response("503 Service Unavailable", [("Content-Type", "text/plain")])
                    yield b"TabCompass is restarting. Use the newly opened workbench."
                    return
                response = app(environ, start_response)
                try:
                    yield from response
                finally:
                    if hasattr(response, "close"):
                        response.close()
        return serve

    def expired(self, seconds):
        with self.lock:
            now = time.monotonic()
            if self.last_language and not self.pages and now >= self.close_after:
                language, self.last_language = self.last_language, None
                jobs = [job["id"] for job in self.jobs.list() if job["state"] in ("running", "queued")]
                if jobs or self.streams:
                    self.dismissed = Event()
                    self.dialog = Thread(target=self._confirm_close, name="TabCompass exit prompt", daemon=True,
                                         args=(self.dismissed, language, tuple(self.streams.values()), jobs))
                    self.dialog.start()
            if self.active or self.jobs.working:
                self.last = now
                return False
            if self.close_after is not None and not self.pages:
                return now >= self.close_after
            # Preserve the original idle timeout for clients that disappear
            # without a pagehide event, or never finish loading the app.
            return now - self.last >= seconds

    def drain(self):
        """Stop queued jobs and let in-flight writes and current fits unwind."""
        with self.lock:
            self.stopping = True
            self.dismissed.set()
            for stop in self.streams.values():
                stop.set()
            for stop, _ in self.pages.values():
                stop.set()
            self._cancel([job["id"] for job in self.jobs.list() if job["state"] in ("queued", "running")])
            return not self.active and not self.jobs.working

    @contextmanager
    def monitor(self, server, seconds, restart=None):
        done = Event()

        def watch():
            while not done.wait(min(.5, max(.1, seconds / 4)) if seconds else .5):
                if restart and restart() and not self.stopping:
                    # Check and close admission under the same mutex as task().
                    # A restart must never cancel a fit, queued job or file write.
                    with self.lock:
                        if self.active or self.streams or self.jobs.working or any(
                                j["state"] in ("running", "queued") for j in self.jobs.list()):
                            if hasattr(restart, "reject"):
                                restart.reject()
                            continue
                        self.stopping = True
                if self.stopping:
                    if not self.drain():
                        continue
                elif not seconds or not self.expired(seconds):
                    continue
                server.shutdown()
                return
        if seconds or restart:
            Thread(target=watch, daemon=True, name="TabCompass session monitor").start()
        try:
            yield
        finally:
            done.set()
            self.dismissed.set()
            if self.dialog and sys.platform != "win32":
                self.dialog.join(timeout=1)
