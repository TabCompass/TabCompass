"""Pinned released checkpoints and schema for TabDPT 1.3 fine-tunes."""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError


TABICL_REPO = "https://huggingface.co/jingang/TabICL"
TABDPT_REPO = "https://huggingface.co/Layer6/TabDPT"
ICL_REV = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
DPT_REV = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
CHECKPOINTS = {
    "classification": ("tabicl-classifier-v2-20260212.ckpt", 110368038,
                       "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"),
    "regression": ("tabicl-regressor-v2-20260212.ckpt", 114324594,
                   "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
}
DPT_CHECKPOINT = ("tabdpt1_3.safetensors", 252233296,
                  "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb")
# Digest of the sorted tensor names, dtypes and shapes in the pinned 1.3 header.
DPT_SCHEMA_HASH = "0a4a0134957f66e9f89fe6442400d3a88fc4a0fd178fab93dbcc7e65057918ef"
CUSTOM_MAX_BYTES = 270_000_000
DPT_CONFIG = {
    "emsize": 512, "max_num_classes": 16, "regression_bin_count": 2048,
    "regression_bin_min": -10, "regression_bin_max": 10, "max_num_features": 128,
    "max_eval_context": 1048576, "min_eval_context": 64, "nhead": 8, "ff_dim": 512,
    "nlayers": 32, "y_encoder_dim": 128, "enc_cell_dim": -1, "num_col_attn_layers": 2,
    "n_thinking_rows": 64, "clip_n_sigma": 8,
}


def checkpoint(model, task):
    if task not in CHECKPOINTS:
        raise ValueError("task must be classification or regression")
    if model == "tabicl":
        name, size, digest = CHECKPOINTS[task]
        repo, rev = TABICL_REPO, ICL_REV
    elif model in ("tabdpt", "custom_tabdpt"):
        name, size, digest = DPT_CHECKPOINT
        repo, rev = TABDPT_REPO, DPT_REV
    else:
        raise ValueError("Unknown foundation model.")
    return name, size, digest, f"{repo}/resolve/{rev}/{name}"


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def packaged_weight(model, name):
    # pip and the R bridge install unpacked wheels. Share their read-only files
    # across runtimes, including CPU and CUDA, without creating another copy.
    folder = "tabdpt" if model == "custom_tabdpt" else model
    return Path(__file__).with_name("checkpoints") / folder / name


def weight_path(model, name, cached):
    packaged = packaged_weight(model, name)
    from ._storage_home import existing_file
    return packaged if packaged.is_file() else existing_file(cached)


def download_weight(model, task, cache):
    from ._setup_progress import report, copy_weight
    report("checking")
    name, size, digest, url = checkpoint(model, task)
    packaged = packaged_weight(model, name)
    if packaged.is_file():
        if packaged.stat().st_size != size or file_hash(packaged) != digest:
            raise ValueError(f"Bundled checkpoint {name} failed verification. Reinstall TabCompass.")
        return packaged
    from ._storage_home import existing_file
    folder = cache / "weights"
    final = folder / name
    existing = existing_file(final)
    if existing.is_file() and existing.stat().st_size == size and file_hash(existing) == digest:
        return existing
    from .model_access import approved_checkpoint
    repo, revision = url.removeprefix("https://huggingface.co/").split("/resolve/", 1)
    if not url.startswith("https://huggingface.co/") or not approved_checkpoint(model, repo, revision.split("/")[0]):
        raise ValueError("Checkpoint revision not approved for automatic download.")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        for attempt in range(3):
            report("weights", artifact=name, received=0, expected=size, attempt=attempt + 1)
            try:
                with urllib.request.urlopen(url, timeout=120) as src, partial.open("wb") as dst:
                    copy_weight(src, dst, name, size, attempt + 1)
                if partial.stat().st_size == size:
                    break
            except (TimeoutError, ConnectionError, IncompleteRead, URLError) as exc:
                if attempt == 2 or isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                    raise
            if attempt < 2:
                time.sleep(1 + attempt)
        report("verifying", artifact=name)
        if partial.stat().st_size != size or file_hash(partial) != digest:
            raise ValueError(f"Checksum mismatch for {name}. Retry setup.")
        os.replace(partial, final)
    finally:
        partial.unlink(missing_ok=True)
    return final


def validate_custom(path):
    path = Path(path)
    size = path.stat().st_size
    if not 8 < size <= CUSTOM_MAX_BYTES:
        raise ValueError("TabDPT 1.3 weights must be a safetensors file of at most 270 MB.")
    with path.open("rb") as src:
        length = int.from_bytes(src.read(8), "little")
        if not 0 < length <= min(256_000, size - 8):
            raise ValueError("Invalid safetensors header.")
        try:
            tensors = json.loads(src.read(length))
            tensors.pop("__metadata__", None)
            signature = {k: [v["dtype"], v["shape"]] for k, v in tensors.items()}
            canonical = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
            if hashlib.sha256(canonical).hexdigest() != DPT_SCHEMA_HASH:
                raise ValueError("Expected float32 weights for the TabDPT 1.3 architecture.")
            cursor = 0
            for spec in sorted(tensors.values(), key=lambda spec: spec["data_offsets"][0]):
                begin, end = spec["data_offsets"]
                if begin != cursor or end - begin != 4 * math.prod(spec["shape"]):
                    raise ValueError("Invalid safetensors data layout.")
                cursor = end
            if cursor + 8 + length != size:
                raise ValueError("Truncated safetensors payload or trailing data.")
        except (AttributeError, KeyError, TypeError, IndexError, UnicodeError) as exc:
            raise ValueError("Invalid TabDPT safetensors header.") from exc


def store_custom(path, cache):
    src = Path(path)
    if src.stat().st_size > CUSTOM_MAX_BYTES:
        raise ValueError("TabDPT safetensors upload exceeds 270 MB.")
    directory = cache / "custom"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        shutil.copyfile(src, partial)
        validate_custom(partial)
        digest = file_hash(partial)
        final = directory / f"{digest}.safetensors"
        os.replace(partial, final)
        return {"path": str(final), "sha256": digest, "name": src.name, "size": final.stat().st_size}
    finally:
        partial.unlink(missing_ok=True)
