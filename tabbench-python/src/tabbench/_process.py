"""Run a local model with a wall-clock deadline and a dedicated process tree."""

from contextlib import contextmanager
import ctypes
import os
import re
import signal
import subprocess
import sys
import time


# Native Metal assertions can span several lines and be followed by shutdown
# warnings. Recognize only the specific buffer assertion, before log reduction.
_MPS_BUFFER = re.compile(r"MPSNDArray.{0,2048}?buffer\s+is\s+not\s+large\s+enough", re.I | re.S)


def worker_failure(log, fallback):
    """Keep an actionable exception when a model appends CUDA debugging advice."""
    if _MPS_BUFFER.search(log or ""):
        return "MPS backend: MPSNDArray buffer is not large enough."
    lines = (log or "").strip().splitlines()
    for line in reversed(lines):
        lower = line.lower()
        if "winerror 1455" in lower or "paging file is too small" in lower:
            return ("Windows ran out of virtual memory. Close unused sessions and retry one model at a time.")
        if "cuda out of memory" in lower or "cuda error: out of memory" in lower:
            return ("GPU memory is insufficient. Close other GPU jobs, use fewer rows or switch to CPU.")
        if "cuda error:" in lower:
            reason = line[lower.index("cuda error:"):].strip()
            return reason + " Try one model at a time or switch to CPU."
    # A multiline exception can end with just a closing quote. Keep the
    # exception and its first useful continuation, not an unrelated exit warning.
    def meaningful(line):
        return any(c.isalnum() for c in line)

    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if re.match(r"^[\w.]*(?:Error|Exception):", line):
            title, _, message = line.partition(":")
            if meaningful(message):
                return line[:1200]
            extra = next((part.strip() for part in lines[i + 1:] if meaningful(part)), "")
            return f"{title}: {extra or fallback}"[:1200]
    return next((line.strip()[:1200] for line in reversed(lines) if meaningful(line)), fallback)


def run_with_fallback(device, timeout, attempt):
    """Retry a failed automatic CUDA or Apple GPU selection once, after its worker has exited."""
    started = time.monotonic()
    try:
        return attempt(device, timeout)
    except RuntimeError as exc:
        message = str(exc)
        markers = ("cuda error:", "cuda out of memory", "gpu memory is insufficient",
                   "cuda driver", "cuda initialization", "cuda runtime error", "cuda is not available",
                   "cuda is unavailable", "torch not compiled with cuda enabled",
                   "cublas_status_alloc_failed", "cudnn_status_alloc_failed", "cuda-capable device")
        text = message.lower()
        metal = bool(_MPS_BUFFER.search(text)) or ("mps" in text and any(key in text for key in
                 ("out of memory", "not implemented", "not supported", "not currently supported",
                  "not available", "unavailable", "placeholder storage", "mps backend", "not linked",
                  "mps device", "float64", "mps framework", "metal command buffer", "mpsgraph")))
        if device != "auto" or not (metal or any(key in text for key in markers)):
            raise
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("GPU failed and the time limit expired before CPU retry.") from exc
        try:
            result = attempt("cpu", remaining)
        except (RuntimeError, ValueError, OSError) as retry:
            if isinstance(retry, TimeoutError):
                raise
            raise RuntimeError(f"GPU failed ({message}). CPU retry failed ({retry}).") from retry
        result["device"] = "cpu"
        result["fallback"] = "mps_to_cpu" if metal else "cuda_to_cpu"
        result["message"] = " ".join(filter(None, ("GPU failed. Retried on CPU.", result.get("message"))))
        return result


@contextmanager
def _windows_job():
    from ctypes import wintypes as w

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
            ("flags", w.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("max_processes", w.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
        ]

    class Limits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", ctypes.c_ulonglong * 6),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t),
        ]

    class Accounting(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_longlong * 4), ("page_faults", w.DWORD),
            ("total", w.DWORD), ("active", w.DWORD), ("terminated", w.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
    kernel.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, w.LPVOID]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = Limits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

        def attach(process):
            if not kernel.AssignProcessToJobObject(handle, int(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            # A Windows venv launcher can create a second python.exe before
            # any Python bytecode runs. Start it suspended, assign the job,
            # then resume it so even that first child inherits containment.
            resume = ctypes.WinDLL("ntdll").NtResumeProcess
            resume.argtypes = [w.HANDLE]
            resume.restype = ctypes.c_long
            status = resume(int(process._handle))
            if status != 0:
                raise OSError(f"Could not resume contained worker (NTSTATUS {status:#x}).")

        yield attach
    finally:
        try:
            # Wait for descendants to release any temporary datasets they
            # still have open before the caller removes the scratch directory.
            if kernel.TerminateJobObject(handle, 1):
                stats = Accounting()
                grace = time.monotonic() + 3
                while (time.monotonic() < grace and
                       kernel.QueryInformationJobObject(handle, 1, ctypes.byref(stats), ctypes.sizeof(stats), None)):
                    if not stats.active:
                        break
                    time.sleep(0.005)
        finally:
            kernel.CloseHandle(handle)


def run_probe(python, code, arguments=(), *, env=None, timeout=45, isolated=True, check=False):
    """Apply the same timeout and process-tree ownership to native import probes."""
    status, data = run_worker(None, [code, *arguments], timeout, None, env,
                              python=python, isolated=isolated)
    result = subprocess.CompletedProcess([str(python), "-c", "<environment check>"], status,
                                         data.decode("utf-8", errors="replace"), "")
    if check:
        result.check_returncode()
    return result


def run_worker(module, arguments, timeout, log, env, *, python=None, on_poll=None, isolated=False):
    """Gate Python before module import until the model is in its process group."""
    start = time.monotonic()
    gate = (
        "import runpy,sys; "
        "sys.stdin.buffer.read(1)==b'1' or sys.exit(2); "
        "module=sys.argv.pop(1); runpy.run_module(module,run_name='__main__',alter_sys=True)"
    )
    options = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE if log is None else log,
                   stderr=subprocess.STDOUT, env=env)
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | 0x00000004  # CREATE_SUSPENDED
    else:
        options["start_new_session"] = True
    command = [python or sys.executable]
    if isolated:
        command.append("-I")
    if module is None:
        code, *args = arguments
        command.extend(["-c", "import sys; sys.stdin.buffer.read(1)==b'1' or sys.exit(2)\n" + code, *args])
    else:
        command.extend(["-c", gate, module, *arguments])
    process = subprocess.Popen(command, **options)

    def communicate():
        permit = b"1"
        while True:
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(module, timeout)
            try:
                return process.communicate(permit, timeout=min(.4, remaining) if on_poll else remaining)
            except subprocess.TimeoutExpired:
                if not on_poll:
                    raise
                permit = None
                on_poll()
    try:
        if os.name == "nt":
            with _windows_job() as attach:
                attach(process)
                output, _ = communicate()
        else:
            output, _ = communicate()
    finally:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()
    return process.returncode, output
