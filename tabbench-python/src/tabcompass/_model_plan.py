"""One installation plan for the Python, R, web and command-line interfaces.

Inspect only local metadata to make plans. The task installers are responsible
for the full publisher integrity checks and per-task offline tests.
"""
from pathlib import Path
import subprocess

from ._model_lock import using_models
from .model_access import policy, MANUAL, manual_message

VERSIONS = {"2": "tabpfn_v2", "2.5": "tabpfn_2_5", "2.6": "tabpfn_2_6",
            "3": "tabpfn_3", "3.5": "tabpfn_3_5", "3.5-fast": "tabpfn_3_5_fast"}
DEFAULT_PFN = "3.5"


def _registry():
    from .datasets import model_library
    entries = {m["workbench_id"]: m for m in model_library()}
    for key, name, tasks in [("tree", "Decision Tree", ["classification", "regression"]),
                             ("mlp", "Residual MLP", ["classification", "regression"]),
                             ("kernel", "Gaussian kernel (UQ)", ["regression"])]:
        entries[key] = dict(name=name, tasks=tasks)
    entries["tree"].update(source="https://scikit-learn.org/stable/modules/tree.html",
                           terms="https://github.com/scikit-learn/scikit-learn/blob/main/COPYING")
    entries["mlp"].update(source="https://pytorch.org/", terms="https://github.com/pytorch/pytorch/blob/main/LICENSE")
    # The workbench exposes the classification alias only once (linear).
    entries["logistic_ridge"] = dict(entries["logistic_ridge"], tasks=["regression"], name="Ridge regression")
    return entries


def _key(value, version=None):
    if not isinstance(value, str) or (version is not None and version not in VERSIONS):
        raise ValueError("Unknown model or release. Use tabcompass versions.")
    key = value.lower().replace("-", "_")
    if version is not None and key != "tabpfn":
        raise ValueError("--version applies to the tabpfn family only.")
    if key == "tabpfn":
        return VERSIONS[version or DEFAULT_PFN]
    return {"kumo_small": "kumo", "tabiclv2": "tabicl"}.get(key, key)


def _status(key, task, device):
    from . import catalog_adapters as catalog, foundation, platform_support, tabm_adapter
    if key in catalog.OPTIONAL:
        return catalog.catalog_status(key, task, device)
    if key in platform_support.OPTIONAL_CPU_MODELS:
        return platform_support.cpu_status(key)
    if key in ("tabicl", "tabdpt", "kumo"):
        state = foundation.foundation_status(task, model=key, device=device)
    elif key == "tabm":
        state = tabm_adapter.status(device)
    elif key == "mlp":
        try:
            _, actual = foundation.resolve_runtime(device)
            return dict(ready=True, device=actual)
        except RuntimeError:
            state = dict(ready=False, device=device)
    else:
        return dict(ready=True, device="cpu", bundled=True)
    platform_support.add_platform_status({key: state}, task, device, include_cpu_models=False)
    return state


def _shared_release(key):
    """One publisher file may serve both tasks (TabDPT and recent TabPFNs)."""
    if key == "tabdpt":
        return True
    from .catalog_adapters import _weights
    entry = _weights().get(key, {})
    common = entry.get("classification", {})
    return bool(common.get("files")) and common == entry.get("regression")


def _same_checkpoint(key):
    from .catalog_adapters import _weights
    return key == "tabdpt" or (_shared_release(key) and
        len(_weights()[key]["classification"]["files"]) == 1)



def _requests(model, task=None, device="auto", version=None, weights_path=None):
    key = _key(model, version)
    meta = _registry().get(key)
    if not meta:
        raise ValueError(f"Unknown model {key}. Run tabcompass models for the list.")
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Choose auto, cpu, cuda or mps.")
    if device == "mps":
        from ._runtime import _device_id
        _device_id(device)
    supported = meta["tasks"]
    if task in ("both", None):
        tasks = list(supported)
    elif task in supported:
        tasks = [task]
    else:
        raise ValueError(f"{key} does not support {task}.")
    if weights_path:
        path = Path(weights_path).expanduser()
        if not (path.is_file() or path.is_dir()):
            raise ValueError("Weights path not found.")
        if meta.get("category") != "foundation":
            raise ValueError("This method does not use pretrained weights.")
        if path.is_file() and len(tasks) > 1 and _shared_release(key) and not _same_checkpoint(key):
            raise ValueError("Provide the folder containing all official files for this release.")
        if path.is_file() and len(tasks) > 1 and not _same_checkpoint(key):
            raise ValueError("For a single file specify --task classification or --task regression.")
    return key, meta, tasks


def separate_weights(key):
    from .catalog_adapters import _weights
    tasks = _weights().get(key, {})
    return key in ("tabicl", "kumo") or (
        all(tasks.get(t, {}).get("files") for t in ("classification","regression"))
        and not _shared_release(key))


def _on_disk(key, task, file, state):
    if state.get("ready"):
        return True
    from ._weight_cache import cached_files
    return bool(file.get("name")) and file["name"] in cached_files(key, task)


def model_plan(model, task=None, device="auto", version=None, *, _lookup=None):
    """Preview supported tasks, publisher terms and distinct files without downloading."""
    from .catalog_adapters import _weights, OPTIONAL, PACKAGES
    from ._runtime import BACKENDS
    from .inference import UQ_MODELS
    key, meta, tasks = _requests(model, task, device, version)
    lookup = _lookup or _status
    releases = _weights().get(key, {})
    files = {}
    checks = []
    hint = None
    install_spec = None
    for t in tasks:
        state = lookup(key, t, device)
        install_spec = install_spec or state.get("install_spec")
        hint = hint or state.get("install_hint")
        requested = state.get("device") or device
        requirement = state.get("requires_platform")
        if state.get("requires_cuda") and requested != "cuda":
            requirement = requirement or "an NVIDIA GPU and --device cuda"
        spec = releases.get(t, {})
        source = "https://huggingface.co/" + spec["repo"] if "repo" in spec else meta.get("source")
        revision = spec.get("revision")
        if not revision and state.get("files"):
            url = state["files"][0].get("url", "")
            if "/resolve/" in url:
                revision = url.split("/resolve/", 1)[1].split("/")[0]
        checks.append(dict(task=t, terms=state.get("task_terms") or meta.get("terms"), ready=bool(state.get("ready")), device=requested, source=state.get("publisher_page") or source,
                           revision=revision, requirement=requirement, needs_update=bool(state.get("needs_update")),
                           version_tracked=state.get("version_tracked"),
                           backend_ready=bool(state.get("backend_ready") or state.get("ready"))))
        for item in state.get("files", []):
            link = item.get("url","")
            if key in MANUAL:
                link = ""
            ident = link or (spec.get("repo", t), revision, item.get("name"))
            seen = _on_disk(key,t,item,state)
            if ident not in files:
                files[ident] = dict(name=item.get("name",link.rsplit("/",1)[-1]), url=link,
                                    size=item.get("size"), tasks=[], cached=seen)
            entry = files[ident]
            if item.get("sha256"):
                entry["sha256"] = item["sha256"]
            entry["cached"] |= seen
            entry["tasks"].append(t)
    items = list(files.values())
    missing = [f for f in items if not f["cached"]]
    total = sum(f["size"] for f in missing) if all(f["size"] for f in missing) else None
    packages = list(PACKAGES[OPTIONAL[key]]) if key in OPTIONAL else []
    if install_spec:
        packages = [install_spec]
    if key in BACKENDS:
        packages = ["==".join(BACKENDS[key][:2])]
    if key == "mlp":
        from ._shared_deps import RUNTIME
        packages = ["torch==" + RUNTIME]
    plan = dict(id=key, name=meta["name"], tasks=checks, files=items, source=meta.get("source"),
                terms=(state.get("task_terms") if len(tasks) == 1 else None) or meta.get("terms"), uq=key in UQ_MODELS, packages=packages,
                ready=all(v["ready"] for v in checks), estimated_bytes=total,
                separate_weights=separate_weights(key), shared_files=sum(len(f["tasks"])>1 for f in items),
                implementation=meta.get("implementation"), access=policy(key), install_hint=hint, manual=key in MANUAL and bool(missing))
    if key == "xgboost" and not plan["ready"]:
        from .platform_support import xgboost_preflight
        plan.update(xgboost_preflight())
    return plan


def _step_result(task, state, status, message=None):
    return {"task":task, "device":state.get("device","auto"), "status":status,
            "ready":status in ("ready","reused"), "message":message}


@using_models
def _execute(key, tasks, device, weights_path, progress, lookup):
    """Keep partial successes. Re-check each task once earlier installs have completed."""
    from .catalog_adapters import prepare_catalog_model
    from ._setup_progress import tracking
    results = []
    common = _shared_release(key)
    shared_failed = False
    def emit(stage, task, **fields):
        if progress:
            progress(dict(type=stage, model=key, task=task, total=len(tasks), completed=len(results), **fields))
    for task in tasks:
        state = lookup(key,task,device)
        emit("prepare",task,device=state.get("device", device))
        requirement = state.get("requires_platform")
        if state.get("requires_cuda") and state.get("device") != "cuda":
            requirement = requirement or "an NVIDIA GPU and --device cuda"
        if state.get("ready") and (not weights_path or common and results and results[0]["ready"]):
            row = _step_result(task,state,"reused")
        elif key in MANUAL and not weights_path and not (
                state.get("files") and all(_on_disk(key,task,f,state) for f in state["files"])):
            row = _step_result(task,state,"blocked",manual_message(key))
        elif requirement:
            row = _step_result(task,state,"blocked","Requires " + requirement)
        elif shared_failed:
            row = _step_result(task,state,"skipped",f"Shared checkpoint setup failed. Retry with --task {task}.")
        else:
            try:
                local = weights_path
                if local and separate_weights(key):
                    subfolder = Path(local).expanduser() / task
                    if subfolder.is_dir():
                        local = subfolder
                if progress:
                    with tracking(lambda **fields: emit("setup", task, **fields)):
                        info = prepare_catalog_model(key, task, device=device, weights_path=local)
                else:
                    info = prepare_catalog_model(key, task, device=device, weights_path=local)
                if not info["ready"]:
                    raise RuntimeError("Local setup did not pass verification.")
                row = _step_result(task,info,"ready")
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, ImportError) as exc:
                shared_failed = common
                row = _step_result(task,state,"failed",str(exc))
        results.append(row)
        emit("prepared",task,status=row["status"],device=row["device"],message=row["message"])
    ready = [r["task"] for r in results if r["ready"]]
    return dict(id=key, ready=len(ready)==len(tasks), ready_tasks=ready, results=results,
                device=results[0]["device"], message="\n".join(r["task"] + ": " + r["message"]
                for r in results if r["message"]))


def prepare_model(model, task=None, device="auto", version=None, weights_path=None, *, progress_callback=None):
    """Prepare both supported tasks unless one is explicitly selected. Never run from a preview."""
    key, _, tasks = _requests(model,task,device,version,weights_path)
    return _execute(key,tasks,device,weights_path,progress_callback,_status)
