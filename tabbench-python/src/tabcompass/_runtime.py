"""Use installed inference packages or an existing isolated CPU/CUDA/Metal runtime."""

from contextlib import contextmanager
from functools import lru_cache
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock

from ._model_lock import using_models
from ._storage_home import model_cache as cache_root, read_roots
from ._process import run_probe
import time


# (distribution, supported version, required import names). Check the actual
# interpreter, not setup markers left behind by earlier TabCompass releases.
BACKENDS = {
    "tabicl": ("tabicl", "2.2.1", ("tabicl", "einops", "sklearn", "scipy", "psutil",
                                  "tokenizers", "huggingface_hub", "tqdm")),
    "tabdpt": ("tabdpt", "1.3.2", ("tabdpt", "faiss", "omegaconf", "safetensors",
                                  "sklearn", "scipy", "huggingface_hub", "tqdm")),
    "tabm": ("tabm", "0.0.3", ("tabm", "rtdl_num_embeddings")),
    "kumo": ("structured-data-models", "0.3.0", ("sdm", "pandas", "pyarrow", "safetensors", "huggingface_hub")),
}


MPS_MODELS = frozenset({"mlp", "tabm", "tabicl"})
TABPFN_MPS = frozenset({"tabpfn_v2", "tabpfn_2_5", "tabpfn_2_6", "tabpfn_3",
                       "tabpfn_3_5", "tabpfn_3_5_fast"})


def apple_silicon():
    from .platform_support import host_info
    host = host_info()
    return host["system"] == "Darwin" and host["arch"] == "arm64" and not host.get("translated")


def _family(model):
    return "tabdpt" if model == "custom_tabdpt" else model if model in BACKENDS else None


def _python(cache, kind, *, recovery=None, model=None):
    directory = "tabicl-2.2.1-cuda" if kind == "cuda" else "tabicl-2.2.1"
    family = _family(model)
    if family:
        # Local pip writes are confined to one family. Large immutable wheels are
        # linked separately by ABI and compute device. Never install into a legacy
        # multi-model venv just because it can import torch.
        directory = f"backend-{family}-{BACKENDS[family][1]}-{kind}"
    # Keep the original path for healthy installations and old receipts.
    # A single deterministic fallback is used only for a broken interpreter
    # (e.g. a macOS Homebrew upgrade left a dangling bin/python).
    from ._shared_deps import abi
    alternate = cache / (directory + "-repair-" + abi())
    if recovery is None:
        recovery = (alternate / "pyvenv.cfg").is_file()
    return (alternate if recovery else cache / directory) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _model_interpreter(cache, kind, python, *, model=None):
    from ._shared_deps import installer_env, verify_environment, UnavailableInterpreter
    exe = _python(cache, kind, model=model)
    prefix = exe.parent.parent
    if (prefix.is_symlink() or prefix.resolve().parent != cache.resolve()
            or prefix.resolve() in (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())):
        raise RuntimeError("The setup cache overlaps another environment. Choose a separate cache.")
    if (prefix / "pyvenv.cfg").is_file():
        try:
            verify_environment(exe, cache)
            return exe
        except UnavailableInterpreter:
            if exe == _python(cache, kind, recovery=True, model=model):
                raise
            exe = _python(cache, kind, recovery=True, model=model)
            prefix = exe.parent.parent
            # Leave the original environment and all checkpoints untouched.
            python = sys.executable
    if exe.exists() or prefix.is_symlink() or prefix.resolve().parent != cache.resolve():
        raise RuntimeError("Expected a private virtual environment. Check the model folder " + str(prefix))
    base = python or os.environ.get("TABBENCHR_PYTHON") or sys.executable
    env = installer_env(os.environ, [])
    subprocess.run([base, "-I", "-c", "import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), "
                    "'Setup requires Python 3.10 through 3.13.'"], check=True, env=env)
    from ._setup_progress import run_setup
    run_setup([base, "-I", "-m", "venv", str(prefix)], check=True, env=env)
    verify_environment(exe, cache)
    return exe


@contextmanager
def setup_lock(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "prepare.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another setup is running. Retry after it finishes.") from exc
        yield


# A Shiny or browser session can request the classification and regression
# catalogues together. A cold native import is expensive and uses the same
# interpreter for both. Serialize cache misses, never a fit or installation.
_probe_lock = Lock()


@lru_cache(maxsize=24)
def _probe(executable, package_stamp, interval):
    script = """
import json, sys, numpy, torch
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
torch.zeros(1).numpy()
backends = []
for model, (package, required, names) in json.loads(sys.argv[1]).items():
    try:
        if version(package) == required and all(find_spec(name) for name in names):
            # An installed distribution can still have unloadable native code.
            import_module(names[0])
            if model == "tabdpt":
                import_module("faiss")
            backends.append(model)
    except Exception:
        pass
available = sys.platform != "darwin" and torch.cuda.is_available()
metal = False
if sys.platform == "darwin":
    try:
        if torch.backends.mps.is_available():
            # Smoke test forward, backward and a synchronized readback. Do
            # this in the disposable probe process, never in the UI server.
            layer = torch.nn.Linear(2, 1).to("mps")
            y = layer(torch.ones((3, 2), dtype=torch.float32, device="mps"))
            y.square().mean().backward()
            torch.mps.synchronize()
            metal = bool(torch.isfinite(layer.weight.grad.cpu()).all())
    except (RuntimeError, AttributeError, TypeError, NotImplementedError):
        pass
print(json.dumps(dict(cuda=available, mps=metal, name=torch.cuda.get_device_name(0) if available else '', backends=backends)))
"""
    try:
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        run = run_probe(executable, script, [json.dumps(BACKENDS)], env=env,
                        isolated=Path(executable) != Path(sys.executable))
        if run.returncode or not run.stdout.strip():
            return {}
        return json.loads(run.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}


def _info(cache, kind, model=None):
    executable = _python(cache, kind, model=model)
    if not executable.is_file():
        return {}
    prefix = executable.parent.parent
    from ._shared_deps import layer_dirs, site
    try:
        directories = [site(prefix), *layer_dirs(prefix, cache)]
    except (OSError, ValueError):
        return {}
    records = [next((p for root in directories for p in root.glob(name + "-*.dist-info/RECORD")), None)
               for name in ("torch", "numpy")]
    if any(record is None for record in records):
        return {}
    # Installing an adapter also changes the site-packages directory, even
    # when pip leaves the underlying torch and numpy untouched.
    try:
        stamps = tuple(p.stat().st_mtime_ns for p in (*records, *directories))
    except OSError:
        return {}
    with _probe_lock:
        return _probe(executable, stamps, int(time.monotonic() // 300))


def _installed_info():
    if find_spec("torch") is None:
        return {}
    with _probe_lock:
        return _probe(Path(sys.executable), None, int(time.monotonic() // 300))


def _gpu_info(cache):
    info = {}
    for root in read_roots(cache):
        info = _gpu_info_at(root)
        if info.get("cuda") or info.get("mps"):
            break
    return info


def _accelerated(cache, kind, capability):
    info = _info(cache, kind)
    if info.get(capability):
        return info
    for family in BACKENDS:
        if _python(cache, kind, model=family).is_file():
            candidate = _info(cache, kind, family)
            if candidate.get(capability):
                return candidate
    return info


def _gpu_info_at(cache):
    installed = _installed_info()
    if apple_silicon():
        if installed.get("mps"):
            return installed
        info = _accelerated(cache, "cpu", "mps")
        if info.get("mps"):
            return info
        # TabPFN may be the only locally installed torch environment.
        exe = cache / "catalog-v1/envs/tabpfn-cpu/bin/python"
        if exe.is_file():
            with _probe_lock:
                return _probe(exe, None, int(time.monotonic() // 300))
        return info
    return installed if installed.get("cuda") else _accelerated(cache, "cuda", "cuda")


def _device_id(device):
    if device not in ("cpu", "cuda", "mps", "auto"):
        raise ValueError("device must be auto, cpu, cuda or mps")
    if device == "mps" and not apple_silicon():
        raise ValueError("MPS 需要原生 Apple Silicon Python。 / MPS requires native Apple Silicon Python.")
    return device


def selected_device(device, cache, *, model="mlp"):
    _device_id(device)
    if apple_silicon() and device == "auto":
        return "mps" if model in MPS_MODELS and _gpu_info(cache).get("mps") else "cpu"
    if device == "mps" and model not in MPS_MODELS:
        return "cpu"
    if device == "auto":
        return "cuda" if _gpu_info(cache).get("cuda") else "cpu"
    return device


def resolve_runtime(device="auto", cache_dir=None, *, model="mlp"):
    """Select the fastest verified backend for this model. On Apple Silicon,
    CPU and Metal use the same interpreter, binaries and checkpoints.
    """
    cache = cache_root(cache_dir)
    _device_id(device)
    backend = "tabdpt" if model == "custom_tabdpt" else model
    installed = _installed_info()
    metal = apple_silicon() and model in MPS_MODELS
    if device == "mps" and model not in MPS_MODELS:
        device = "cpu"
    def supports(info, kind):
        return (bool(info) and (kind == "cpu" or info.get(kind))
                and (kind != "mps" or metal)
                and (backend == "mlp" or backend in info.get("backends", ())))

    candidates = ("mps", "cpu") if metal else ("cpu",) if apple_silicon() else ("cuda", "cpu")
    def private(kind, storage):
        if backend in BACKENDS:
            for root in read_roots(cache):
                exe = _python(root, storage, model=backend)
                if exe.is_file() and supports(_info(root, storage, backend), kind):
                    return exe, kind

    for kind in (candidates if device == "auto" else (device,)):
        found = private(kind, "cpu" if kind == "mps" else kind)
        if found:
            return found
        if supports(installed, kind):
            return Path(sys.executable), kind
        storage = "cpu" if kind == "mps" else kind
        for root in read_roots(cache):
            if supports(_info(root, storage), kind):
                return _python(root, storage), kind
    # A CUDA build of PyTorch can also run CPU operations.
    if device in ("cpu", "auto") and not apple_silicon():
        found = private("cpu", "cuda")
        if found:
            return found
        for root in read_roots(cache):
            if supports(_info(root, "cuda"), "cpu"):
                return _python(root, "cuda"), "cpu"
    raise RuntimeError(f"Prepare the {selected_device(device, cache, model=model).upper()} PyTorch runtime for {model}.")


@lru_cache(maxsize=4)
def _nvidia_name(interval):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ""
    try:
        result = subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=4)
        names = result.stdout.splitlines()
        return names[0].strip() if result.returncode == 0 and names else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def device_options(cache_dir=None):
    cache = cache_root(cache_dir)
    from .platform_support import host_info
    if host_info()["system"] == "Darwin":
        native = apple_silicon()
        ready = bool(native and _gpu_info(cache).get("mps"))
        options = [
            {"id":"auto", "label":"Auto", "available":True, "detail":"MPS / CPU" if ready else "CPU"},
            {"id":"cpu", "label":"CPU", "available":True, "detail":"CPU"},
        ]
        if native:
            options.append({"id":"mps", "label":"Apple GPU (MPS)", "available":ready,
                            "hardware_detected":True, "hardware_name":"Apple Silicon",
                            "detail":"Apple GPU (MPS)" if ready else "Requires a working PyTorch Metal backend."})
        return options
    gpu = _gpu_info(cache)
    hardware = gpu.get("name") or _nvidia_name(int(time.monotonic() // 300))
    actual = "CUDA" if gpu.get("cuda") else "CPU"
    return [
        {"id": "auto", "label": "Auto", "available": True, "detail": actual},
        {"id": "cpu", "label": "CPU", "available": True, "detail": "CPU"},
        {"id": "cuda", "label": "NVIDIA GPU (CUDA)", "available": bool(gpu.get("cuda")),
         "hardware_detected": bool(hardware), "hardware_name": hardware,
         "detail": gpu.get("name") or "Requires a compatible NVIDIA GPU and the CUDA runtime."},
    ]


def install_backend(executable, *packages):
    """Add a verified backend only to the selected isolated tensor runtime."""
    from ._shared_deps import installer_env
    args = [str(executable), "-I", "-m", "pip", "--require-virtualenv", "install",
            "--no-cache-dir", "--no-compile", "--disable-pip-version-check", *packages]
    from ._setup_progress import run_setup
    run_setup(args, env=installer_env(os.environ, args), check=True)


def prepare_runtime(device="auto", cache_dir=None, python=None):
    """Return a ready tensor runtime, preparing an isolated one if needed."""
    try:
        return resolve_runtime(device, cache_dir)
    except RuntimeError:
        return prepare_isolated_runtime(device, cache_dir, python)


@using_models
def prepare_isolated_runtime(device="auto", cache_dir=None, python=None, *, model="mlp"):
    """Only this path may be used as a pip target by adapter installers."""
    from .platform_support import installer_requirement
    cache = cache_root(cache_dir)
    requested = selected_device(device, cache, model=model)
    kind = "cpu" if requested == "mps" else requested
    if kind == "cuda" and sys.platform == "darwin":
        raise RuntimeError("The CUDA runtime requires Windows or Linux and a compatible NVIDIA GPU.")
    requirement = installer_requirement(model, requested)
    if requirement and (requested == "mps" or not _info(cache, kind, _family(model))):
        raise RuntimeError(f"Automatic PyTorch setup requires {requirement}.")
    with setup_lock(cache):
        from ._setup_progress import run_setup, report
        report("environment")
        from ._shared_deps import attach, installer_env, RUNTIME
        interpreter = _model_interpreter(cache, kind, python, model=_family(model))
        if not _info(cache, kind, _family(model)):
            pip = [str(interpreter), "-I", "-m", "pip", "--require-virtualenv", "install", "--no-cache-dir",
                   "--disable-pip-version-check", "--only-binary=:all:"]
            attach(cache, interpreter.parent.parent,
                   lambda args: run_setup([*pip, *args], check=True, env=installer_env(os.environ, args)),
                   torch=RUNTIME, device=kind)
        report("verifying")
        _probe.cache_clear()
        # Callers may invoke pip on this path. Never return the user's
        # installation here, even when it already has a compatible PyTorch.
        info = _info(cache, kind, _family(model))
        if not info or (kind == "cuda" and not info.get("cuda")):
            raise RuntimeError(f"The isolated {kind.upper()} PyTorch runtime is unavailable.")
        if requested == "mps" and not info.get("mps"):
            raise RuntimeError("The PyTorch MPS check failed. Select CPU in the device settings.")
        if device in ("auto", "mps") and model in MPS_MODELS and apple_silicon() and info.get("mps"):
            return interpreter, "mps"
        return interpreter, kind
