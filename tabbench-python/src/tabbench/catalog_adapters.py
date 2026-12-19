"""Provision optional catalog estimators on the user's machine."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ._model_lock import using_models
from ._runtime import TABPFN_MPS, apple_silicon, cache_root, resolve_runtime, selected_device, setup_lock
from ._catalog_assets import MICROSOFT
from .model_access import OPEN, MANUAL, manual_message
from .datasets import model_library
from .platform_support import OPTIONAL_CPU_MODELS, installer_requirement, prepare_cpu


DIRECT = ("logistic_ridge", "lasso", "elastic_net", "sklearn_mlp")
GROUPS = {
    "lightgbm": ("lightgbm",), "ngboost": ("ngboost",), "ebm": ("ebm",),
    "tabpfn": ("tabpfn_v2", "tabpfn_2_5", "tabpfn_2_6", "tabpfn_3", "tabpfn_3_5", "tabpfn_3_5_fast"),
    "kumo": ("kumo_medium", "kumo_large"),
    "lightpfn": ("lightpfn_2",), "tabsil": ("tabsil_1_5",),
    "causilo": ("causilo_1_5",), "firepfn": ("firepfn",),
    "autogluon": ("mitra_v2", "tabpfnmix_1_0"), "tabforest": ("tabforestpfn",),
    "sap": ("sap_rpt_1_oss",),
    "tabstar": ("tabstar_v1_1",), "ticl": ("mothernet", "tabflex"),
    "pytabkit": ("realmlp", "rtdl_resnet", "ft_transformer", "tabr"),
    "tabnet": ("tabnet",), "node": ("node",), "saint": ("saint",),
}
OPTIONAL = {model: group for group, ids in GROUPS.items() for model in ids}
PACKAGES = {
    "kumo": ["structured-data-models==0.3.0", "pandas>=2,<4"],
    "lightpfn": ["lightpfn==2.0.1"], "tabsil": ["tabsil==0.2.6"],
    "causilo": ["causilo==1.5.1"], "firepfn": ["firepfn==0.0.4"],
    "lightgbm": ["lightgbm==4.7.0"], "ngboost": ["ngboost==0.6.1"], "ebm": ["interpret-core==0.7.8"],
    "tabpfn": ["tabpfn==10.3.0", "scikit-learn==1.7.2"], "autogluon": ["autogluon.tabular[mitra,tabpfnmix]==1.6.3"],
    "tabforest": ["einops"],
    "sap": ["https://github.com/SAP-samples/sap-rpt-1-oss/archive/a0067b3c9db56bc35a6dcab09a9223a3ff0821e0.zip"],
    "tabstar": ["tabstar==1.2.2"],
    "ticl": ["https://github.com/microsoft/ticl/archive/4d60af2dcec2182b389d24bc889a0a32b7984e37.zip", "requests",
             "tqdm", "einops", "wandb", "cloudpickle", "gpytorch", "scikit-learn==1.5.2",
             "pandas<3", "mlflow-skinny>=2.8,<3", "interpret-core==0.6.9"],
    "pytabkit": ["pytabkit==1.8.0", "faiss-cpu", "skorch", "einops"],
    "tabnet": ["pytorch-tabnet==4.1.0", "pandas"], "node": ["pytorch-tabular==1.2.0", "requests"],
    "saint": ["einops>=0.8,<1"],
}
CPU = {"lightgbm", "ngboost", "ebm"}
TORCH = {
    "autogluon": "2.10.0", "ticl": "2.9.1",
    "lightpfn": "2.8.0", "kumo": "2.8.0", "tabsil": "2.11.0",
    "causilo": "2.13.0", "firepfn": "2.9.1",
}
HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def _catalog():
    return {m["workbench_id"]: m for m in model_library() if m.get("adapter")}


@lru_cache(maxsize=1)
def _weights():
    return json.loads((HERE / "data/catalog_weights.json").read_text(encoding="utf-8"))


def supports_task(model, task):
    return model not in _catalog() or task in _catalog()[model]["tasks"]


def _platform_requirement(model, device="cpu"):
    group = OPTIONAL[model]
    if group == "firepfn" and (sys.platform != "linux" or not (3, 12) <= sys.version_info[:2] <= (3, 13)):
        return "Linux · Python 3.12–3.13 · CUDA"
    if model == "tabflex" or group == "firepfn":
        device = "cuda"
    return installer_requirement(model, device, torch=group not in CPU)


def _tabpfn_metal(model):
    # Use a single native interpreter and a single asset store. Only a
    # successful offline fit in the specific task enables Metal in its receipt.
    return (model in TABPFN_MPS and apple_silicon()
            and not installer_requirement(model, "mps", torch=True))


def _installed_family(model, device):
    """Only a matching managed environment may be reused, and never as a pip target."""
    from ._storage_home import read_roots
    from ._shared_deps import FILE, site, linked_layers
    group = OPTIONAL[model]
    if group == "ticl":  # These adapters store assets inside their environment.
        return None
    for base in read_roots(cache_root()):
        prefix = base / "catalog-v1/envs" / (group + "-" + device)
        exe = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        try:
            if (not exe.is_file() or not (prefix / "pyvenv.cfg").is_file()
                    or prefix.resolve() != base.resolve() / "catalog-v1/envs" / prefix.name
                    or json.loads((prefix / ".tabbench-deps").read_text("utf-8")) != PACKAGES[group]
                    or (site(prefix) / FILE).exists() and not linked_layers(prefix, base)):
                continue
            return exe
        except (OSError, ValueError):
            continue
    return None


def _paths(model, task, device, *, installing=False):
    if model not in OPTIONAL or task not in ("classification", "regression") or device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Choose a supported catalog model, task and device.")
    group = OPTIONAL[model]
    actual = "cpu" if group in CPU else selected_device(device, cache_root(), model=model)
    if device == "auto" and actual == "cuda" and not catalog_status(model, task, "cuda")["ready"]:
        if catalog_status(model, task, "cpu")["ready"] or (
                group not in ("firepfn", "ticl") and not _installed_family(model, "cuda")
                and _installed_family(model, "cpu")):
            actual = "cpu"
    from ._storage_home import read_roots
    base = cache_root()
    record = Path("verified") / model / (task + "-" + actual + ".json")
    # Receipts are bound to the interpreter and files in their original root.
    # Never run an installer in a discovered older environment.
    if not installing:
        base = next((p for p in read_roots(base) if (p / "catalog-v1" / record).is_file()), base)
    root = base / "catalog-v1"
    env = root / "envs" / (group + "-" + actual)
    exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    state = root / record
    return root, exe, state, actual


def _backend(model, actual, isolated):
    # Medium and Large can reuse Small's backend. Never run pip in a shared environment.
    if OPTIONAL[model] == "kumo":
        try:
            return resolve_runtime(actual, model="kumo")[0]
        except RuntimeError:
            pass
    if not isolated.is_file() or not (isolated.parent.parent / ".tabbench-deps").is_file():
        return _installed_family(model, actual) or isolated
    return isolated


def group_without_assets(model):
    return OPTIONAL[model] in CPU | {"pytabkit", "tabnet", "node"}


def _release_key(model, task):
    """Bind verification to a specific adapter and publisher release, not the app version."""
    group = OPTIONAL[model]
    info = dict(packages=PACKAGES[group], task=task, model=model, torch=TORCH.get(group),
                manifest=_weights().get(model, {}).get(task), microsoft=MICROSOFT.get(model))
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def _weight_store(root, model, task):
    folder = root / "weights" / model
    manifests = _weights().get(model, {})
    if manifests.get(task) and manifests.get("classification") == manifests.get("regression"):
        # A regression-only legacy installation may already have the entire
        # checkpoint. Use that directory in place, even when adding classification.
        if (folder / "regression").is_dir() and not (folder / "classification").exists():
            return folder / "regression"
        return folder / "classification"
    return folder / task


def catalog_status(model, task, device="auto"):
    root, exe, state, actual = _paths(model, task, device)
    files = _weights().get(model, {}).get(task, {})
    out = dict(ready=False, device=actual, supported=task in _catalog()[model]["tasks"],
               weighted=_catalog()[model]["category"] == "foundation", files=[])
    for f in files.get("files", []):
        item = dict(name=f["name"], size=f["size"])
        if model in OPEN:
            item["url"] = f"https://huggingface.co/{files['repo']}/resolve/{files['revision']}/{f['name']}"
        elif model == "tabforestpfn":
            item["sha256"] = f["digest"]
        out["files"].append(item)
    if model in MICROSOFT and task == "classification":
        out["files"] = [dict(name=name) for name in MICROSOFT[model]]
    if model in MANUAL and "repo" in files:
        # A link to the release page never grants access or starts a transfer.
        out["publisher_page"] = f"https://huggingface.co/{files['repo']}/tree/{files['revision']}"
        if model == "tabpfn_v2":
            out["task_terms"] = f"https://huggingface.co/{files['repo']}/blob/{files['revision']}/LICENSE.txt"
    if model == "tabflex" or OPTIONAL[model] == "firepfn":
        out["requires_cuda"] = True
    exe = _backend(model, actual, exe)
    out["backend_ready"] = exe.is_file() and (
        exe.parent.parent.parent != root / "envs" or (exe.parent.parent / ".tabbench-deps").is_file())
    if out["supported"] and exe.is_file():
        try:
            record = json.loads(state.read_text(encoding="utf-8"))
            # Early receipts for methods with no assets recorded an empty list
            # after a successful offline fit. Require the matching private install.
            legacy = (record == {"assets": {}, "checked": []} and group_without_assets(model)
                      and (exe.parent.parent / ".tabbench-deps").read_text("utf-8") == json.dumps(PACKAGES[OPTIONAL[model]]))
            out["ready"] = legacy or bool(record["checked"]) and all(
                Path(p).stat().st_size == size and Path(p).stat().st_mtime_ns == stamp
                for p, size, stamp in record["checked"])
            if out["ready"]:
                # Unversioned receipts remain valid for legacy installations. Never
                # silently label a different pinned release as already verified.
                out["version_tracked"] = "release" in record
                if "release" in record and record["release"] != _release_key(model, task):
                    out.update(ready=False, needs_update=True)
                elif not out["version_tracked"] and exe == _paths(model, task, actual)[1]:
                    marker = exe.parent.parent / ".tabbench-deps"
                    if marker.is_file() and marker.read_text("utf-8") != json.dumps(PACKAGES[OPTIONAL[model]]):
                        out.update(ready=False, needs_update=True)
            if out["ready"] and record.get("layers"):
                from ._shared_deps import linked_layers
                out["ready"] = record["layers"] == linked_layers(exe.parent.parent, root.parent)
            if record.get("borrowed") and record["borrowed"] != str(exe):
                out["ready"] = False
            if out["ready"] and device in ("mps", "auto") and actual == "cpu" and _tabpfn_metal(model):
                if record.get("mps_checked") is True:
                    out["device"] = "mps"
                elif device == "mps":
                    out.update(ready=False, needs_mps_check=True)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            out["ready"] = False
    if not out["ready"]:
        requirement = _platform_requirement(model, "mps" if device == "mps" and model in TABPFN_MPS else actual)
        if requirement:
            out["requires_platform"] = requirement
    return out


def _environment(actual, offline):
    env = {k: v for k, v in os.environ.items() if k not in
           ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__", "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER")}
    env.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HF_HUB_DISABLE_TELEMETRY="1", TABPFN_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", WANDB_MODE="disabled")
    if actual == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        return env
    from ._storage_home import download_env
    return download_env(env)


def _invoke(args, env, cwd=None):
    from ._setup_progress import run_setup, report
    installing = "pip" in args and "install" in args
    for attempt in range(2):
        with tempfile.TemporaryFile() as log:
            if attempt:
                report("retry", attempt=attempt + 1)
            proc = run_setup(args, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            if not proc.returncode:
                return
            log.seek(max(0, log.tell() - 6000))
            reason = log.read().decode("utf-8", errors="replace").strip()
        slow = any(msg in reason.lower() for msg in (
            "readtimeout", "read timed out", "read operation timed out", "connection reset",
            "connecttimeout", "incompleteread", "incomplete-download", "connection timed out"))
        if not slow:
            raise RuntimeError(reason[-3500:] or f"Exit {proc.returncode}")
        if installing and not attempt:
            # Older pip versions do not resume a connection lost mid-wheel.
            continue
        if installing:
            raise RuntimeError("Dependency download timed out. Check package access or select CPU and retry.")
        if "prepare" in args:
            raise RuntimeError("Model file download timed out. Retry or import the official files.")
        raise RuntimeError(reason[-3500:])


@using_models
def prepare_catalog_model(model, task, device="auto", weights_path=None):
    """Install the fixed upstream implementation and verify an offline fit/predict."""
    if task not in ("classification", "regression") or device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Choose classification or regression and auto, cpu, cuda or mps.")
    model = {"tabpfn": "tabpfn_3_5"}.get(model, model)
    if model in OPTIONAL_CPU_MODELS:
        if weights_path:
            raise ValueError("Use the model import panel for custom weights.")
        return prepare_cpu(model)
    if model not in OPTIONAL and model not in DIRECT:
        if model in ("tabdpt", "tabicl", "kumo"):
            from .foundation import prepare_foundation, prepare_from_file, official_file
            if weights_path:
                path = Path(weights_path).expanduser()
                if path.is_dir():
                    path = path / official_file(model, task)["name"]
                return prepare_from_file(model, task, device, path)
            return prepare_foundation(task, model=model, device=device)
        if weights_path:
            raise ValueError("Use the existing model card to import or prepare this model.")
        if model == "mlp":
            from ._runtime import prepare_runtime
            _, actual = prepare_runtime(device)
            return dict(ready=True, device=actual)
        if model == "kernel":
            if task != "regression":
                raise ValueError("Kernel smoothing is only available for regression inference.")
            return dict(ready=True, device="cpu")
        if model == "tabm":
            from .tabm_adapter import prepare
            return prepare(device=device)
        if model in ("random_forest", "extra_trees", "boosting", "linear", "kernel_svm", "knn", "tree"):
            return dict(ready=True, device="cpu")
        raise ValueError("Unknown catalog workbench_id: " + str(model))
    if model in DIRECT:
        if task not in _catalog()[model]["tasks"]:
            raise ValueError("Unsupported task for this model.")
        return dict(ready=True, device="cpu")
    root, exe, state, actual = _paths(model, task, device, installing=True)
    status = catalog_status(model, task, device)
    if not status["supported"]:
        raise ValueError("Unsupported task for this model.")
    if status.get("requires_platform"):
        raise ValueError(f"{model} requires {status['requires_platform']}.")
    if status.get("requires_cuda") and actual != "cuda":
        raise ValueError(f"The {model} adapter requires CUDA.")
    if weights_path:
        if not status["weighted"]:
            raise ValueError("This estimator trains on the selected dataset and takes no pretrained weights.")
        weights_path = Path(str(weights_path).strip().strip('"')).expanduser().resolve(strict=True)
    if status["ready"] and not weights_path:
        return status
    from ._weight_cache import cached_files
    cached = cached_files(model, task) if status["weighted"] and not weights_path else {}
    if status["weighted"] and model not in OPEN and not weights_path:
        if not status["files"] or not all(f["name"] in cached for f in status["files"]):
            raise ValueError(manual_message(model))
    group = OPTIONAL[model]
    prefix = exe.parent.parent
    isolated = exe
    exe = _backend(model, actual, isolated)
    shared = exe != isolated
    env = _environment(actual, offline=False)
    with setup_lock(prefix.parent / (prefix.name + "-setup")):
        if not shared and not exe.is_file():
            base = os.environ.get("TABBENCHR_PYTHON") or sys.executable
            _invoke([base, "-I", "-m", "venv", str(prefix)], env)
        from ._shared_deps import attach, installer_env, site, linked_layers, RUNTIME, verify_environment
        if not shared:
            verify_environment(exe, cache_root())
        if group == "firepfn" and not shared:
            from ._fire_build import ensure
            ensure(prefix)
        deps = exe if shared else prefix / ".tabbench-deps"
        spec = json.dumps(PACKAGES[group])
        private = group == "autogluon" or any(site(prefix).glob("numpy-*.dist-info"))
        needs_layers = not private and not shared and not linked_layers(prefix, cache_root())
        if not shared and (needs_layers or not deps.is_file() or deps.read_text(encoding="utf-8") != spec):
            pip = [str(exe), "-I", "-m", "pip", "--require-virtualenv", "install", "--no-cache-dir", "--disable-pip-version-check"]
            env = installer_env(env, pip)
            pip.append("--no-compile")
            torch_version = None if group in CPU else TORCH.get(group, RUNTIME)
            if _tabpfn_metal(model):
                torch_version = "2.13.0"
            torch_spec = f"torch=={torch_version}"
            cuda = "cu130" if group == "causilo" else "cu128"
            # AutoGluon uses a separate uv resolver. Preserve established
            # environments instead of overlaying an unrelated dependency set.
            if not private:
                attach(cache_root(), prefix, lambda args: _invoke([*pip, *args], installer_env(env, args)),
                       torch=torch_version, device=actual, cuda=cuda)
            elif group not in CPU:
                index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/" + (cuda if actual == "cuda" else "cpu")]
                _invoke([*pip, torch_spec, *index], env)
            dependencies = ["numpy", "scikit-learn", *PACKAGES[group]]
            if group not in CPU and group in TORCH:
                dependencies.append(torch_spec)
            if status["weighted"] and model not in MICROSOFT:
                dependencies.append("huggingface-hub")
            if group == "autogluon":
                # Resolve the combined AutoGluon extras without pip's long backtracking on Python 3.12.
                _invoke([*pip, "uv==0.13.14"], env)
                _invoke([str(exe), "-m", "uv", "--no-cache", "pip", "install", "--python", str(exe),
                         *dependencies], env)
            else:
                _invoke([*pip, *dependencies], env)
            deps.write_text(spec, encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="tabbench-setup-", dir=env.get("TMPDIR")) as folder:
            work = Path(folder)
            manifests = _weights().get(model, {})
            manifest = manifests.get(task, {})
            job = dict(model=model, task=task, device=actual, seed=42, manifest=manifest,
                       cached={name: str(file) for name, file in cached.items()},
                       local=str(Path(weights_path).expanduser().resolve(strict=True)) if weights_path else None,
                       store=str(_weight_store(root, model, task)))
            path = work / "setup.json"
            path.write_text(json.dumps(job), encoding="utf-8")
            _invoke([str(exe), str(HERE / "_catalog_worker.py"), "prepare", str(work)], env, cwd=work)
            _invoke([str(exe), str(HERE / "_catalog_worker.py"), "verify", str(work)], _environment(actual, True), cwd=work)
            state.parent.mkdir(parents=True, exist_ok=True)
            tmp = state.with_suffix(".tmp")
            record = json.loads((work / "receipt.json").read_text(encoding="utf-8"))
            if device in ("auto", "mps") and actual == "cpu" and _tabpfn_metal(model):
                try:
                    _invoke([str(exe), str(HERE / "_catalog_worker.py"), "verify_mps", str(work)],
                            _environment("mps", True), cwd=work)
                    record["mps_checked"] = True
                except (RuntimeError, OSError):
                    # CPU verification succeeded. Never discard a working
                    # CPU installation if a Metal operation is unsupported.
                    record["mps_checked"] = False
            record["release"] = _release_key(model, task)
            if shared and exe.parent.parent.parent != root / "envs":
                record["borrowed"] = str(exe)
            record["checked"].append([str(deps), deps.stat().st_size, deps.stat().st_mtime_ns])
            if not shared:
                record["layers"] = linked_layers(prefix, cache_root())
            tmp.write_text(json.dumps(record), encoding="utf-8")
            tmp.replace(state)
            if device == "mps" and record.get("mps_checked") is False:
                raise RuntimeError("The TabPFN MPS check failed. CPU preparation succeeded. Select CPU.")
    return catalog_status(model, task, device)


def catalog_runtime(name, task, device):
    """Resolve a prepared adapter for prediction or inference without running an installer."""
    _, exe, state, actual = _paths(name, task, device)
    status = catalog_status(name, task, device)
    actual = status["device"]
    if not status["supported"]:
        raise ValueError(f"{name} does not support {task}.")
    if status.get("requires_cuda") and actual != "cuda":
        raise ValueError(f"The {name} adapter requires CUDA.")
    if not status["ready"]:
        raise ValueError(f"Prepare {name} for {task} on {actual} in the model library first.")
    record = json.loads(state.read_text(encoding="utf-8"))
    return _backend(name, actual, exe), actual, record["assets"]


def evaluate_catalog(work, job):
    name, task = job["model"], job["task"]
    exe, actual, assets = catalog_runtime(name, task, job["device"])
    args = dict(model=name, task=task, target_name=job.get("target_name", "target"), device=actual, seed=job["seed"], assets=assets,
                distribution=job["distribution"], levels=job.get("levels", []))
    (work / "catalog-job.json").write_text(json.dumps(args), encoding="utf-8")
    _invoke([str(exe), str(HERE / "_catalog_worker.py"), "evaluate", str(work)], _environment(actual, True), cwd=work)
    return json.loads((work / "catalog-output.json").read_text(encoding="utf-8"))
