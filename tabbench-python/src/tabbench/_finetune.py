"""Task-bound local fine-tunes. Only the original model plan can install dependencies."""
import json
import subprocess
from pathlib import Path
import tempfile

from ._model_lock import using_models


# Each adapter below explicitly consumes a local file, model directory or isolated Hub.
# TabDPT retains its standalone pinned schema. Other releases must be prepared first.
BASES = ("tabicl", "tabpfn_v2", "tabpfn_2_5", "tabpfn_2_6", "tabpfn_3",
         "tabpfn_3_5", "tabpfn_3_5_fast", "kumo", "kumo_medium", "kumo_large",
         "lightpfn_2", "tabsil_1_5", "causilo_1_5", "mitra_v2", "tabpfnmix_1_0",
         "tabforestpfn", "tabstar_v1_1", "sap_rpt_1_oss", "firepfn")
TUNED = {"custom_" + key: key for key in BASES}
MAX_BYTES = 1536 * 1024**2


def architectures():
    from .datasets import model_library
    info = {row["workbench_id"]: row for row in model_library()}
    return {key: dict(base=base, name=info[base]["name"], tasks=info[base]["tasks"])
            for key, base in TUNED.items()}


def _reference(model, task, device):
    from . import foundation, kumo
    from .catalog_adapters import catalog_runtime, supports_task, _weights

    if task not in ("classification", "regression") or not supports_task(model, task):
        raise ValueError("This architecture does not support the selected task.")
    if model in ("tabicl", "kumo"):
        state = foundation.foundation_status(task, model=model, device=device)
        if not state["ready"]:
            raise ValueError("Prepare the matching base model and device first.")
        exe, actual = foundation.resolve_runtime(state["device"], model=model)
        name, size, digest = (kumo.FILES[task] if model == "kumo" else foundation.CHECKPOINTS[task])
        return exe, actual, {"file": state["weight_path"]}, [{"name": name, "size": size, "digest": digest}]
    exe, actual, assets = catalog_runtime(model, task, device)
    return exe, actual, assets, _weights()[model][task]["files"]


@using_models
def run_tuned(model, task, device, path, *, work=None, seed=42, levels=(), target_name="target"):
    """Probe on synthetic inputs at import and recheck the file in every isolated worker."""
    from .catalog_adapters import _invoke, _environment
    from ._process import run_probe, worker_failure
    if model not in TUNED or not path:
        raise ValueError("Select a supported architecture and a full .safetensors file.")
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".safetensors" or not path.is_file() or not 8 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("Choose one .safetensors file up to 1,536 MiB.")
    base = TUNED[model]
    exe, actual, assets, specs = _reference(base, task, device)
    with tempfile.TemporaryDirectory(prefix="tb-ft-", dir=work) as folder:
        scratch = Path(folder)
        job = dict(model=base, task=task, device=actual, seed=seed, assets=assets, specs=specs,
                   weights=str(path), target_name=target_name, levels=list(levels),
                   work=str(Path(work).resolve()) if work is not None else None)
        (scratch / "job.json").write_text(json.dumps(job), encoding="utf8")
        env = _environment(actual, True)
        env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
        worker = Path(__file__).with_name("_tuned_worker.py").resolve()
        if work is not None:
            # Already inside the evaluation worker's process group and deadline.
            _invoke([str(exe), str(worker), str(scratch)], env, cwd=scratch)
            return json.loads((scratch / "output.json").read_text(encoding="utf8"))
        code = ("import os, runpy, sys; sys.argv.pop(0); os.chdir(sys.argv[1]); "
                "sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name='__main__')")
        try:
            test = run_probe(exe, code, [str(worker), str(scratch)], env=env, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Local validation timed out after 5 minutes.") from exc
        if test.returncode:
            raise RuntimeError(worker_failure(test.stdout, "Local validation failed."))
        return actual
