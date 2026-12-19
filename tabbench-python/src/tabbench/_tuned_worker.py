"""Offline tensor import. No executable object, configuration or metadata from an upload."""
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np


DTYPES = {"BOOL": "bool", "I8": "int8", "U8": "uint8", "I16": "int16",
          "I32": "int32", "I64": "int64", "F16": "float16", "BF16": "bfloat16",
          "F32": "float32", "F64": "float64"}
WIDTH = {"BOOL": 1, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8,
         "F16": 2, "BF16": 2, "F32": 4, "F64": 8}
MISMATCH = "Weights do not match the selected architecture and task. Check tensor names, shapes and dtypes."


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate safetensors key.")
    return result


def header(stream):
    length = int.from_bytes(stream.read(8), "little")
    if not 2 <= length <= 8 * 1024**2:
        raise ValueError("Invalid safetensors header.")
    obj = json.loads(stream.read(length).decode("utf8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError("Invalid tensor table.")
    meta = obj.pop("__metadata__", None)
    cursor = 0
    for name, spec in sorted(obj.items(), key=lambda item: item[1]["data_offsets"]):
        shape, dtype = spec["shape"], spec["dtype"]
        start, end = spec["data_offsets"]
        if (not name or dtype not in WIDTH or not isinstance(shape, list) or len(shape) > 32
                or any(type(i) is not int or not 0 <= i <= 2**31 for i in shape)
                or type(start) is not int or type(end) is not int or start != cursor
                or end - start != math.prod(shape) * WIDTH[dtype]):
            raise ValueError("Invalid safetensors layout.")
        cursor = end
    start = stream.tell()
    if not obj or not cursor or stream.seek(0, 2) != start + cursor:
        raise ValueError("Truncated or invalid safetensors payload.")
    stream.seek(start)
    return obj, meta


def _signature(specs):
    return {key: (s["dtype"], s["shape"]) for key, s in specs.items()}


def _copy_safe(template, upload, specs, output):
    # Retain only publisher metadata, including the TabPFN 3.5 inference configuration.
    with template.open("rb") as base:
        expected, metadata = header(base)
    if _signature(expected) != _signature(specs):
        raise ValueError(MISMATCH)
    safe = {k: {field: s[field] for field in ("dtype", "shape", "data_offsets")} for k, s in specs.items()}
    if metadata is not None:
        safe["__metadata__"] = metadata
    raw = json.dumps(safe, separators=(",", ":")).encode("utf8")
    raw += b" " * (-len(raw) % 8)
    with output.open("xb") as out:
        out.write(len(raw).to_bytes(8, "little"))
        out.write(raw)
        shutil.copyfileobj(upload, out, length=1024**2)


def _copy_torch(template, upload, specs, output):
    import torch
    # Only the hash-verified publisher file reaches torch.load. The user's file
    # supplies raw tensor bytes, never a pickle, loader, global or Python module.
    reference = torch.load(template, map_location="meta", weights_only=True)
    state = reference.get("state_dict", reference)
    if not isinstance(state, dict) or state.keys() != specs.keys():
        raise ValueError(MISMATCH)
    for name, value in state.items():
        spec = specs[name]
        if (not isinstance(value, torch.Tensor) or list(value.shape) != spec["shape"]
                or value.dtype != getattr(torch, DTYPES[spec["dtype"]])):
            raise ValueError(MISMATCH)
    offset = upload.tell()
    for name, spec in specs.items():
        start, end = spec["data_offsets"]
        upload.seek(offset + start)
        dtype = state[name].dtype
        data = bytearray(upload.read(end - start))
        state[name] = (torch.frombuffer(data, dtype=dtype).reshape(spec["shape"]) if data
                       else torch.empty(spec["shape"], dtype=dtype))
    torch.save(reference, output)


def materialize(job, folder):
    if __package__:
        from ._catalog_assets import valid
    else:
        from _catalog_assets import valid
    assets = dict(job["assets"])
    files = job["specs"]
    tensors, = [s for s in files if s["name"].endswith((".safetensors", ".ckpt", ".pt"))]
    root = folder / "model"
    if job["model"] in ("sap_rpt_1_oss", "tabstar_v1_1"):
        # Both libraries resolve a repository identifier even during offline inference.
        # Their private Hub contains only the tuned head and the prepared text encoder.
        if __package__:
            from .model_access import ENCODERS
        else:
            from model_access import ENCODERS
        hub = folder / "hub"
        repo = hub / ("models--" + assets["repo"].replace("/", "--"))
        root = repo / "snapshots" / ("0" * 40)
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text("0" * 40, encoding="ascii")
        encoder, revision = ENCODERS[job["model"]]
        subdir = "models--" + encoder.replace("/", "--")
        snapshot = Path(subdir) / "snapshots" / revision
        (hub / snapshot).mkdir(parents=True)
        (hub / subdir / "refs").mkdir()
        (hub / subdir / "refs/main").write_text(revision, encoding="ascii")
        for name in ("config.json", "model.safetensors", "tokenizer_config.json",
                     "tokenizer.json", "special_tokens_map.json", "vocab.txt"):
            shutil.copyfile(Path(assets["hub"]) / snapshot / name, hub / snapshot / name)
        assets["hub"] = str(hub)
    for spec in files:
        name = spec["name"]
        original = Path(assets["root"]) / name if "root" in assets else Path(assets["file"])
        if not valid(original, spec):
            raise ValueError("The base file failed verification. Prepare the matching official release again.")
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if spec is not tensors:
            if dest.name != "config.json":
                raise ValueError("Unsupported auxiliary model file.")
            shutil.copyfile(original, dest)
            continue
        with Path(job["weights"]).open("rb") as upload:
            specs, _ = header(upload)
            convert = _copy_safe if dest.suffix == ".safetensors" else _copy_torch
            convert(original, upload, specs, dest)
        assets["file"] = str(dest)
    assets["root"] = str(root)
    return assets


def main(folder):
    from _catalog_worker import offline, probe, run
    sys.addaudithook(offline)
    job = json.loads((folder / "job.json").read_text("utf8"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    job["assets"] = materialize(job, folder)
    if not job["work"]:
        probe(job, folder)
        return
    work = Path(job["work"])
    if job["model"] in ("tabstar_v1_1", "sap_rpt_1_oss"):
        import pandas as pd
        train, test = [pd.read_json(work / f"catalog-{part}.json", orient="split", convert_dates=False, dtype=False)
                       for part in ("train", "test")]
        result = run(job, train, np.load(work / "catalog-target.npy", allow_pickle=False), test, folder)
    else:
        with np.load(work / "data.npz", allow_pickle=False) as data:
            result = run(job, data["train"], data["y"], data["test"], folder)
    (folder / "output.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except Exception as error:
        sys.exit(f"{type(error).__name__}: {error}")
