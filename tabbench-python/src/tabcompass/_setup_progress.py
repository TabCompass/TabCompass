"""Per-install progress for the workbench and CLI. No global jobs or listeners."""
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

_sink = ContextVar("setup_progress", default=None)


@contextmanager
def tracking(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


def report(phase, **fields):
    callback = _sink.get()
    if callback:
        callback(phase=phase, **fields)


def copy_weight(source, output, name, size, attempt):
    """Count bytes actually received. Every retry starts a fresh file."""
    done, last = 0, time.monotonic()
    read = getattr(source, "read1", source.read)
    while True:
        block = read(256 * 1024)
        if not block:
            return
        output.write(block)
        done += len(block)
        now = time.monotonic()
        if done == len(block) or done >= size or now - last >= .3:
            report("weights", artifact=name, received=done, expected=size, attempt=attempt)
            last = now


def hub_download(*args, **kwargs):
    """Runs inside an isolated adapter. Use the Hub's own transfer counter."""
    from huggingface_hub import hf_hub_download
    if os.getenv("TABBENCH_TRANSFER_EVENTS") != "1":
        return hf_hub_download(*args, **kwargs)
    filename = kwargs["filename"] if "filename" in kwargs else args[1]

    def send(done, total):
        print("TB_TRANSFER " + json.dumps([Path(filename).name, int(done), int(total or 0)]), flush=True)
    send(0, 0)
    try:
        supports_counter = "tqdm_class" in inspect.signature(hf_hub_download).parameters
    except (TypeError, ValueError):
        supports_counter = False
    if supports_counter:
        from tqdm.auto import tqdm

        class Transfer(tqdm):
            def __init__(self, *a, **kw):
                kw.update(disable=False, leave=False)
                super().__init__(*a, **kw)
                self._last_sent = time.monotonic()
                send(self.n, self.total)

            def display(self, *a, **kw):
                pass

            def update(self, n=1):
                value = super().update(n)
                now = time.monotonic()
                if self.n == self.total or now - self._last_sent >= .3:
                    send(self.n, self.total)
                    self._last_sent = now
                return value

        kwargs["tqdm_class"] = Transfer
    return hf_hub_download(*args, **kwargs)


def _read_event(line, artifact):
    """Accept only byte counts and safe public basenames, never raw installer logs."""
    if line.startswith("TB_TRANSFER "):
        try:
            name, done, total = json.loads(line[12:])
        except (ValueError, TypeError):
            return artifact
        if (isinstance(name, str) and re.fullmatch(r"[\w.+-]{1,240}", name)
                and type(done) is int and type(total) is int and 0 <= done < 2**53 and 0 <= total < 2**53):
            report("weights", artifact=name, received=done, expected=total)
    elif line.startswith("Downloading "):
        match = re.match(r"Downloading (?:\S+/)?([\w.+%-]{1,240})\s+\(", line)
        artifact = match[1] if match else ""
        report("package", artifact=artifact)
    elif match := re.fullmatch(r"Progress (\d{1,16}) of (\d{1,16})", line):
        report("package", artifact=artifact, received=int(match[1]), expected=int(match[2]))
    elif line.startswith("Installing collected packages:"):
        report("installing")
    return artifact


def _pip_raw(exe, env):
    # Older environments may have a pip without raw progress reporting.
    try:
        probe = subprocess.run([exe, "-I", "-m", "pip", "install", "--help"], env=env,
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
        return probe.returncode == 0 and b"raw" in probe.stdout.partition(b"--progress-bar")[2][:240]
    except (OSError, subprocess.TimeoutExpired):
        return False


def _environment_step(prefix):
    """Observe venv milestones without exposing the local directory or installer output."""
    if not (prefix / "pyvenv.cfg").is_file():
        return 0
    tools = prefix / ("Scripts" if os.name == "nt" else "bin")
    if not (tools / ("python.exe" if os.name == "nt" else "python")).is_file():
        return 1
    return 3 if (tools / ("pip.exe" if os.name == "nt" else "pip")).is_file() else 2


def run_setup(args, *, env, cwd=None, timeout=None, check=False, stdout=None, **options):
    """Keep existing non-streaming behavior and deadlines. Never pipe stderr to the browser."""
    if not _sink.get():
        if stdout is not None:
            options["stdout"] = stdout
        return subprocess.run(args, env=env, cwd=cwd, timeout=timeout, check=check, **options)
    prefix = None
    pip = "pip" in args and "install" in args
    if pip:
        report("dependencies")
        if "uv" not in args and _pip_raw(args[0], env):
            args = [*args, "--progress-bar", "raw"]
    elif "verify" in args or "verify_mps" in args:
        report("verifying")
    elif "venv" in args:
        prefix = Path(args[-1])
        env_step = 0
        report("environment", env_step=env_step)
    else:
        report("assets")
        env = dict(env, TABBENCH_TRANSFER_EVENTS="1")
    # Use a private log so a slow consumer cannot block the child's stdout.
    # Keep the last diagnostic for callers that implement retries.
    with tempfile.TemporaryDirectory(prefix="tabcompass-transfer-") as folder:
        path = Path(folder) / "output.log"
        with path.open("wb") as dest, path.open("rb") as reader, subprocess.Popen(
                args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=dest, stderr=subprocess.STDOUT) as proc:
            start, pending, artifact = time.monotonic(), b"", ""
            try:
                while True:
                    finished = proc.poll() is not None
                    if prefix is not None:
                        step = 4 if finished and proc.returncode == 0 else _environment_step(prefix)
                        if step > env_step:
                            env_step = step
                            report("environment", env_step=step)
                    chunk = reader.read(65536)
                    if chunk:
                        lines = (pending + chunk).split(b"\n")
                        pending = lines.pop()[-4096:]
                        for line in lines:
                            artifact = _read_event(line.decode("utf8", "replace").strip(), artifact)
                    elif finished:
                        break
                    if timeout is not None and time.monotonic() - start >= timeout:
                        raise subprocess.TimeoutExpired(args, timeout)
                    if not chunk:
                        time.sleep(.2)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            reader.seek(max(0, reader.tell() - 6000))
            tail = reader.read()
            if stdout is not None:
                stdout.write(tail)
            result = subprocess.CompletedProcess(args, proc.returncode, tail.decode("utf8", "replace"), "")
            if check:
                result.check_returncode()
            return result
