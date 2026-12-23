"""Local tabular foundation-model registry, setup and prediction APIs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from ._model_lock import using_models
from ._process import worker_failure, run_probe
from ._foundation_weights import (
    CHECKPOINTS, DPT_REV, ICL_REV, TABDPT_REPO, TABICL_REPO, checkpoint,
    download_weight, file_hash, packaged_weight, store_custom, validate_custom, weight_path,
)
from ._runtime import (BACKENDS as RUNTIME_BACKENDS, cache_root, device_options,
                       prepare_isolated_runtime, prepare_runtime, resolve_runtime, selected_device, setup_lock)

BACKENDS = {key: RUNTIME_BACKENDS[key][:2] for key in ("tabicl", "tabdpt")}
BACKENDS["custom_tabdpt"] = BACKENDS["tabdpt"]


def official_file(model, task):
    if model == "kumo":
        from .kumo import FILES, REV, SOURCE
        name, size, digest = FILES[task]
        url = f"{SOURCE}/resolve/{REV}/small/{name}"
    else:
        name, size, digest, url = checkpoint(model, task)
    return dict(name=name, size=size, digest=digest, url=url)


@using_models
def prepare_from_file(model, task, device, path, cache_dir=None):
    """Import an exact publisher checkpoint, then provision missing dependencies."""
    if model not in ("tabicl", "tabdpt", "kumo"):
        raise ValueError("Select an official model to import its release file.")
    cache = cache_root(cache_dir)
    _store_release(model, official_file(model, task), path, cache)
    return prepare_foundation(task, cache, model=model, device=device)


def _store_release(model, spec, path, cache):
    from ._setup_progress import report
    report("importing", artifact=spec["name"])
    folder = cache / ("kumo-small" if model == "kumo" else "weights")
    folder.mkdir(parents=True, exist_ok=True)
    with setup_lock(cache), tempfile.TemporaryDirectory(dir=folder) as staging:
        partial = Path(staging) / spec["name"]
        shutil.copyfile(path, partial)
        if partial.stat().st_size != spec["size"] or file_hash(partial) != spec["digest"]:
            raise ValueError(f"Expected the official release file {spec['name']}.")
        os.replace(partial, folder / spec["name"])


def model_cards(lang="en"):
    zh = str(lang).lower().startswith("zh")
    tasks = list(CHECKPOINTS)
    cards = []
    for model, name, license_id, source, license_url, description, instructions in [
        ("tabicl", "TabICLv2", "BSD-3-Clause", TABICL_REPO,
         f"{TABICL_REPO}/blob/{ICL_REV}/README.md",
         "通过上下文示例进行预测，分类和回归各有一个权重文件。" if zh else
         "In-context tabular learning with separate classifier and regressor checkpoints.",
         "默认同时准备分类（约 110 MB）和回归（约 114 MB）。也可按任务导入官方文件。"
         if zh else "Set up classification (110 MB) and regression (114 MB) together, or import official files by task."),
        ("tabdpt", "TabDPT 1.3", "Apache-2.0", TABDPT_REPO,
         f"{TABDPT_REPO}/blob/{DPT_REV}/LICENSE",
         "在真实表格数据上预训练，分类和回归共用一个模型。" if zh else
         "Pretrained on real tables with a shared classification and regression checkpoint.",
         "下载或导入 Layer 6 官方权重。分类与回归共用约 252 MB 的文件。"
         if zh else "Download or import the 252 MB Layer 6 file. Both tasks use the same file."),
        ("custom_tabdpt", "自定义 TabDPT 1.3" if zh else "Custom TabDPT 1.3",
         "由权重作者指定" if zh else "Specified by weight owner", TABDPT_REPO,
         f"{TABDPT_REPO}/blob/{DPT_REV}/LICENSE",
         "使用同一 TabDPT 1.3 架构的本地微调权重，许可由权重提供者确定。"
         if zh else "Run locally fine-tuned TabDPT 1.3 weights, subject to the weight owner's terms.",
         "点击「使用官方示例」，或导入包含完整 TabDPT 1.3 float32 参数的 .safetensors 文件（最大 270 MB）。"
         if zh else "Use the official example or import a complete float32 TabDPT 1.3 .safetensors file (270 MB maximum)."),
    ]:
        cards.append(dict(id=model, name=name, category="foundation", weights_bundled=False,
                          tasks=tasks, license=license_id, license_url=license_url, url=source,
                          source=source, description=description, instructions=instructions,
                          downloads={task: checkpoint(model, task)[3] for task in tasks}))
    from .kumo import model_card
    cards.append(model_card(lang))
    return cards


def _marker(cache, model, device):
    package, version = BACKENDS[model]
    if package == "tabicl" and device == "cpu":
        return cache / "ready-2.2.1"  # v0.1 cache
    return cache / f"ready-{package}-{version}-{device}"


def _task_device(model, task, device):
    # TabICL 2.2.1 regression can abort inside MPSNDArray. Its CPU path uses
    # the same Apple Silicon environment and checkpoint, including for TabCUQ.
    if model == "tabicl" and task == "regression" and device in ("auto", "mps"):
        from ._runtime import apple_silicon
        if apple_silicon():
            return "cpu"
    return device


def foundation_status(task, cache_dir=None, *, model="tabicl", device="auto"):
    device = _task_device(model, task, device)
    if model == "kumo":
        from . import kumo
        return kumo.status(task, cache_dir=cache_dir, device=device)
    name, size, _, _ = checkpoint(model, task)
    cache = cache_root(cache_dir)
    weights = weight_path(model, name, cache / "weights" / name)
    try:
        _, actual = resolve_runtime(device, cache, model=model)
        ready_backend = True
    except RuntimeError:
        actual = selected_device(device, cache, model=model)
        ready_backend = False
    ready_weights = model == "custom_tabdpt" or (weights.is_file() and weights.stat().st_size == size)
    ready = ready_backend and ready_weights
    message = f"Ready on {actual.upper()}." if ready else f"Prepare {model} on {actual.upper()} for {task}."
    return {"ready": ready, "message": message, "cache_dir": str(cache), "device": actual,
            "files": [official_file(model, task)] if model != "custom_tabdpt" else [],
            "backend_ready": ready_backend, "weights_ready": ready_weights, "weight_path": str(weights),
            "weights_bundled": model != "custom_tabdpt" and weights == packaged_weight(model, name)}


@using_models
def prepare_foundation(task, cache_dir=None, python=None, *, model="tabicl", device="auto"):
    if cache_dir is None and model in ("tabicl", "tabdpt", "kumo"):
        from ._weight_cache import cached_files
        spec = official_file(model, task)
        cached = cached_files(model, task).get(spec["name"])
        cache = cache_root()
        folder = "kumo-small" if model == "kumo" else "weights"
        if cached and cached != weight_path(model, spec["name"], cache / folder / spec["name"]):
            _store_release(model, spec, cached, cache)
    if model == "kumo":
        from . import kumo
        return kumo.prepare(task, cache_dir=cache_dir, python=python, device=device)
    cache = cache_root(cache_dir)
    from ._setup_progress import report
    report("checking")
    current = foundation_status(task, cache, model=model, device=device)
    if current["backend_ready"]:
        if model != "custom_tabdpt":
            if current["weights_bundled"]:
                download_weight(model, task, cache)  # verify the read-only checkpoint
            else:
                with setup_lock(cache):
                    download_weight(model, task, cache)
        return foundation_status(task, cache, model=model, device=device)
    device = _task_device(model, task, device)
    interpreter, actual = prepare_isolated_runtime(device, cache, python, model=model)
    package, version = BACKENDS[model]
    with setup_lock(cache):
        check = ("from importlib.metadata import version; import " + package +
                 f"; assert version('{package}') == '{version}'")
        marker = _marker(cache, model, "cpu" if actual == "mps" else actual)
        if run_probe(interpreter, check).returncode:
            marker.unlink(missing_ok=True)
            from ._runtime import install_backend
            install_backend(interpreter, f"{package}=={version}")
            report("verifying")
            run_probe(interpreter, check, check=True)
        marker.touch()
        if model != "custom_tabdpt":
            download_weight(model, task, cache)
    return foundation_status(task, cache, model=model, device=actual)


def import_custom_weights(path, cache_dir=None):
    """Store a validated, compatible TabDPT fine-tune and return its local path and digest."""
    return store_custom(path, cache_root(cache_dir))


@using_models
def predict_foundation(x_train, y_train, x_test, task, seed=42, cache_dir=None, *,
                       model="tabicl", device="auto", weights_path=None, return_details=False, quantile_levels=None):
    if model == "kumo":
        from . import kumo
        return kumo.predict(x_train, y_train, x_test, task, seed=seed, cache_dir=cache_dir,
                            device=device, return_details=return_details, quantile_levels=quantile_levels)
    import numpy as np

    status = foundation_status(task, cache_dir, model=model, device=device)
    if not status["ready"]:
        raise RuntimeError(status["message"])
    cache = Path(status["cache_dir"])
    interpreter, actual = resolve_runtime(status["device"], cache, model=model)
    if model == "custom_tabdpt":
        if not weights_path:
            raise ValueError("Select a TabDPT 1.3 safetensors weight file.")
        path = Path(weights_path).resolve(strict=True)
        validate_custom(path)
    else:
        if weights_path is not None:
            raise ValueError("Select custom_tabdpt to use your own weights.")
        path = Path(status["weight_path"])
    labels = [value.item() if isinstance(value, np.generic) else value for value in y_train]
    classes = None
    if task == "classification":
        classes = list(dict.fromkeys(labels))
        codes = {label: i for i, label in enumerate(classes)}
        target = np.asarray([codes[label] for label in labels], dtype=np.int64)
    else:
        target = np.asarray(labels, dtype=float)
    with tempfile.TemporaryDirectory(prefix="tabcompass-predict-") as folder:
        work = Path(folder)
        np.savez(work / "input.npz", train=np.asarray(x_train, dtype=float),
                 target=target, test=np.asarray(x_test, dtype=float))
        config = dict(model=model, task=task, device=actual, seed=int(seed), weights=str(path), levels=quantile_levels)
        (work / "run.json").write_text(json.dumps(config), encoding="utf-8")
        worker = Path(__file__).with_name("_foundation_worker.py")
        result = subprocess.run([str(interpreter), str(worker), str(work)], capture_output=True,
                                encoding="utf-8", errors="replace",
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1",
                                     "HF_HUB_DISABLE_TELEMETRY": "1"})
        if result.returncode:
            log = "\n".join(s for s in (result.stdout, result.stderr) if s)
            reason = worker_failure(log, f"{model} exited with {result.returncode}.")
            # macOS can abort inside Metal without a Python exception. Only
            # signal deaths on the actual MPS device qualify, never data errors.
            if device == "auto" and actual == "mps" and result.returncode in (-6, -11):
                reason = f"MPS backend exited with code {result.returncode}. {reason}"
            raise RuntimeError(reason)
        predictions = np.load(work / "predictions.npy", allow_pickle=False).tolist()
        probabilities = None
        details = {}
        if quantile_levels is not None:
            details["quantiles"] = np.load(work / "quantiles.npy", allow_pickle=False)
        if task == "classification":
            predictions = [classes[i] for i in predictions]
            if return_details:
                probabilities = np.load(work / "probabilities.npy", allow_pickle=False).tolist()
    if return_details:
        return {"predictions": predictions, "probabilities": probabilities, "classes": classes, "device": actual, **details}
    return predictions
