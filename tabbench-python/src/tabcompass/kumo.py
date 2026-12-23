"""On-demand Kumo Tabular Small and shared local SDM inference for all sizes."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REV = "c5893d418e162b9f841ae179dc767afefff73831"
REPO = "nvidia/Kumo-Tabular"
SOURCE = "https://huggingface.co/" + REPO
FILES = {
    "classification": ("classifier.pt", 109936978, "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617"),
    "regression": ("regressor.pt", 113968523, "fc672f536501d64356036050ac2acea7e46927f7b9ad38366abe048f88e7d423"),
}


def model_card(lang="en"):
    zh = lang.startswith("zh")
    return dict(id="kumo", name="Kumo Tabular Small", category="foundation", weights_bundled=False,
                tasks=list(FILES), license="OpenMDW-1.1",
                source=SOURCE, url=SOURCE, license_url=f"{SOURCE}/blob/{REV}/LICENSE",
                description="NVIDIA 单表基础模型。回归取预测中位数。" if zh else
                "NVIDIA's single-table model. Regression returns the predictive median.",
                instructions="需要 Python 3.11 或更高版本。默认同时准备分类（约 110 MB）和回归（约 114 MB），也可按任务导入。" if zh else
                "Requires Python 3.11 or later. Set up classification (110 MB) and regression (114 MB) together, or import files by task.",
                downloads={task: f"{SOURCE}/resolve/{REV}/small/{item[0]}" for task, item in FILES.items()})


def _weight(cache_dir, task):
    from ._runtime import cache_root
    from ._foundation_weights import weight_path
    name = FILES[task][0]
    return weight_path("kumo", name, cache_root(cache_dir) / "kumo-small" / name)


def status(task, cache_dir=None, device="auto"):
    from .foundation import official_file, resolve_runtime
    from ._foundation_weights import packaged_weight
    from ._runtime import cache_root
    weight = _weight(cache_dir, task)
    backend_ready = False
    actual = "cpu" if device == "mps" else device
    try:
        _, actual = resolve_runtime(device=device, cache_dir=cache_dir, model="kumo")
        backend_ready = True
    except (ValueError, RuntimeError, OSError):
        pass
    weights_ready = weight.is_file() and weight.stat().st_size == FILES[task][1]
    ready = backend_ready and weights_ready
    return dict(ready=ready, device=actual, backend_ready=backend_ready, weights_ready=weights_ready,
                files=[official_file("kumo", task)],
                cache_dir=str(cache_root(cache_dir)), weight_path=str(weight),
                weights_bundled=weight == packaged_weight("kumo", FILES[task][0]),
                message="Ready" if ready else "Prepare Kumo and the SDM runtime.")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(task, cache_dir=None, python=None, device="auto"):
    from ._runtime import BACKENDS, prepare_isolated_runtime, resolve_runtime, setup_lock, cache_root
    path = _weight(cache_dir, task)
    current = status(task, cache_dir, device)
    if current["ready"] and _digest(path) == FILES[task][2]:
        return current
    if current["backend_ready"]:
        exe, _ = resolve_runtime(device, cache_dir, model="kumo")
    else:
        exe, _ = prepare_isolated_runtime(device, cache_dir, python, model="kumo")
    with setup_lock(cache_root(cache_dir)):
        if not current["backend_ready"]:
            package, version, _ = BACKENDS["kumo"]
            from ._runtime import install_backend
            install_backend(exe, f"{package}=={version}", "pandas>=2,<4")
            from ._process import run_probe
            run_probe(exe, "from sdm.models import KumoTabular", check=True)
        if not path.is_file() or _digest(path) != FILES[task][2]:
            if current["weights_bundled"]:
                raise ValueError("Bundled Kumo checkpoint failed verification. Reinstall TabCompass.")
            from ._storage_home import download_env
            from .model_access import approved_checkpoint
            if not approved_checkpoint("kumo", REPO, REV):
                raise ValueError("Kumo revision not approved for automatic download.")
            path = cache_root(cache_dir) / "kumo-small" / path.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                from ._setup_progress import run_setup, report
                snippet = ("import sys; sys.path.insert(0, sys.argv[5]); from _setup_progress import hub_download; "
                           "hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3], local_dir=sys.argv[4])")
                rel = "small/" + path.name
                run_setup([str(exe), "-c", snippet, REPO, rel, REV, temp, str(Path(__file__).resolve().parent)],
                          check=True, env=download_env(os.environ))
                report("verifying", artifact=path.name)
                fetched = Path(temp) / rel
                if _digest(fetched) != FILES[task][2]:
                    raise ValueError("Kumo checkpoint checksum mismatch")
                os.replace(fetched, path)
    return status(task, cache_dir, device)


def predict(x_train, y_train, x_test, task, seed=42, cache_dir=None, device="auto", return_details=False, quantile_levels=None):
    from .foundation import resolve_runtime
    import numpy as np
    exe, actual_device = resolve_runtime(device=device, cache_dir=cache_dir, model="kumo")
    path = _weight(cache_dir, task)
    if not path.is_file() or _digest(path) != FILES[task][2]:
        raise ValueError("Prepare Kumo Tabular Small for this task first.")
    target = np.asarray(y_train)
    classes = None
    if task == "classification":
        classes, target = np.unique(target.astype(str), return_inverse=True)
    with tempfile.TemporaryDirectory() as temp:
        np.savez(Path(temp) / "input.npz", x=x_train, y=target, q=x_test, levels=quantile_levels or [])
        proc = subprocess.run([str(exe), str(Path(__file__).resolve()), temp, str(path), task, actual_device, str(seed)],
                              capture_output=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "HF_HUB_OFFLINE": "1"})
        if proc.returncode:
            from ._process import worker_failure
            raise RuntimeError(worker_failure(proc.stderr, "Kumo worker failed"))
        output = np.load(Path(temp) / "output.npy", allow_pickle=False)
        details = {}
        if quantile_levels:
            details["quantiles"] = np.load(Path(temp) / "quantiles.npy", allow_pickle=False)
    predictions = classes[output.argmax(axis=1)].tolist() if classes is not None else output.tolist()
    if return_details:
        return dict(predictions=predictions, probabilities=output.tolist() if classes is not None else None,
                    classes=classes.tolist() if classes is not None else None, device=actual_device, **details)
    return predictions


def _worker(directory, weight, task, device, seed):
    import numpy as np
    with np.load(Path(directory) / "input.npz", allow_pickle=False) as data:
        values, grid = _predict_local(data["x"], data["y"], data["q"], task, "small", weight,
                                      device, seed, data["levels"])
    if grid is not None:
        np.save(Path(directory) / "quantiles.npy", grid, allow_pickle=False)
    np.save(Path(directory) / "output.npy", values, allow_pickle=False)


def _predict_local(x, y, q, task, size, weight, device, seed, levels=()):
    """Run one verified local checkpoint. Classification labels must be encoded 0, ..., K-1."""
    import numpy as np
    import pandas as pd
    import torch
    import sdm
    torch.manual_seed(int(seed))
    torch.set_num_threads(min(4, torch.get_num_threads()))

    def table(values):
        df = pd.DataFrame(values, columns=[f"x{i}" for i in range(values.shape[1])])
        return sdm.TableTensor.from_pandas(df=df, stypes={c: "numerical" for c in df}, device=device)
    target = sdm.TableTensor.from_pandas(df=pd.DataFrame({"y": y}), device=device,
                                         stypes={"y": "categorical" if task == "classification" else "numerical"})
    # Match SDM's loading strategy without triggering its Hub download or
    # allocating a second copy of the larger models during initialization.
    model = sdm.models.KumoTabular(task=task, size=size, pretrained=False, device="meta")
    model.models[task].load_state_dict(torch.load(weight, weights_only=True, map_location=device), assign=True)
    with torch.inference_mode():
        answer = model(x_context=table(x), y_context=target, x_query=table(q), num_estimators=1)
    columns = [str(i) for i in range(len(np.unique(y)))] if task == "classification" else ["q500"]
    # SDM may permute class columns between runs. TableTensor selection keeps
    # storage order, so explicitly reorder the numeric array by column name.
    names = list(answer.columns[sdm.Stype.numerical])
    grid = None
    if len(levels):
        indices = [names.index(f"q{round(level * 1000):03d}") for level in levels]
        grid = answer.numerical[:, indices].detach().cpu().numpy()
    values = answer.numerical[:, [names.index(c) for c in columns]].detach().cpu().numpy()
    return (values if task == "classification" else values.reshape(-1)), grid


if __name__ == "__main__":
    _worker(*sys.argv[1:])
