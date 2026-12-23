"""Replay successful held-out predictions without keeping estimators or feature matrices.

A result carries portable, bounded numeric records. The web application saves them
privately in the local history and sends the browser only the reuse summary.
"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import pandas as pd

from ._release import VERSION, release_info
from ._stacking import TUNABLE
from .study import fingerprint


# Bound the extra data independently of the ordinary scores and prediction table.
# Only this audited set of releases shares the same fit / score payload.
# Still check the exact split, model runtime, tuning parameters and dependencies.
_CATALOG_016 = "48da75f1fd4f176db78f7f7551a8ee00553b18523d5bbf956894726b3a60a2f0"

MAX_PART = 16 * 1024**2
MAX_STATE = 24 * 1024**2
MAX_HISTORY = 64 * 1024**2
_NUMERIC = ("quantiles", "probabilities", "oof")
_FIELDS = ("predictions", "classes", "device", "message", "tuned_depth",
           "validation_metric", "validation_score", "legacy")


def _json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    raise TypeError("Unsupported reuse value")


def _encode(item):
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False, default=_json).encode("utf-8")


def _digest(item):
    return hashlib.sha256(_encode(item)).hexdigest()


def _pack(key, result, seconds):
    # No pickle, model object, path to a checkpoint or training table.
    data = {k: result[k] for k in _FIELDS if k in result}
    arrays, size = {}, 0
    for name in _NUMERIC:
        if result.get(name) is not None:
            a = np.asarray(result[name], dtype="<f8")
            size += a.nbytes
            if size > MAX_PART:
                return None
            arrays[name] = a
    header = _encode([key, seconds, data, [(n, a.shape) for n, a in arrays.items()]]) + b"\n"
    if len(header) + size > MAX_PART:
        return None
    compressor = zlib.compressobj(3)
    chunks = [compressor.compress(header)]
    chunks.extend(compressor.compress(np.ascontiguousarray(a)) for a in arrays.values())
    chunks.append(compressor.flush())
    return base64.b64encode(b"".join(chunks)).decode("ascii")


def _unpack(key, encoded):
    """A malformed or truncated entry is a miss, never an input to a fitting process."""
    if not isinstance(encoded, str) or len(encoded) > MAX_STATE:
        return None
    try:
        stream = zlib.decompressobj()
        raw = stream.decompress(base64.b64decode(encoded, validate=True), MAX_PART + 1)
        if len(raw) > MAX_PART or not stream.eof or stream.unused_data:
            return None
        offset = raw.index(b"\n") + 1
        stamp, seconds, result, arrays = json.loads(raw[:offset])
        if (stamp != key or not isinstance(result, dict) or set(result).difference(_FIELDS)
                or not math.isfinite(seconds) or seconds < 0):
            return None
        for name, shape in arrays:
            if name not in _NUMERIC or len(shape) not in (1, 2) or not all(
                    type(n) is int and 0 < n <= MAX_PART // 8 for n in shape):
                return None
            count = math.prod(shape)
            if count * 8 > len(raw) - offset:
                return None
            result[name] = np.frombuffer(raw, dtype="<f8", offset=offset, count=count).reshape(shape)
            offset += count * 8
        if offset == len(raw):
            return result, seconds
    except (ValueError, TypeError, OverflowError, zlib.error, RecursionError):
        pass
    return None


def _file_id(path):
    """Use a content digest for user-supplied files, which may be replaced in place."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def _stat(path):
    try:
        info = Path(path).stat()
        return info.st_size, info.st_mtime_ns, info.st_ino
    except OSError:
        return None


def _runtime_id(model, task, device):
    # Local release receipts and the pinned manifest distinguish model updates.
    # Do not read gigabytes of official checkpoint data or initialize a GPU.
    from ._finetune import TUNED
    model = TUNED.get(model, model)
    from .catalog_adapters import OPTIONAL, _paths
    from .platform_support import OPTIONAL_CPU_MODELS, _resolve
    if model in OPTIONAL:
        _, exe, receipt, actual = _paths(model, task, device)
        return actual, _stat(exe), _stat(receipt), _file_id(receipt) if receipt.is_file() else None
    if model in OPTIONAL_CPU_MODELS:
        exe, version, _ = _resolve(model)
        return version, _stat(exe) if exe else None
    if model in ("tabicl", "tabdpt", "custom_tabdpt", "kumo", "tabm", "mlp", "custom_fm"):
        from ._model_plan import _status
        state = _status(model, task, device)
        weight = state.get("weight_path")
        return state.get("ready"), state.get("device"), _stat(weight) if weight else None
    return None


class Reuse:
    def __init__(self, data, plan, row_ids, models, options, defaults, config, previous, started):
        self.started = started
        self.parts = {}
        self.size = 0
        self.skipped = False
        self.hits = set()
        self.previous = previous is not None
        if self.previous and not isinstance(previous, dict):
            raise ValueError("previous_result must be a previous run_benchmark result.")
        self.old = (previous or {}).get("reuse_state") or {}
        if not isinstance(self.old, dict):
            raise ValueError("Invalid previous_result.")
        self.models = models
        self.count = len(plan)
        self.keys = {}
        self.legacy = {}
        self.summary_models = set()
        self.legacy_extra = {}
        self.required = set((previous or {}).get("_expected", ())).intersection(models)
        self.task = defaults["task"]
        import scipy
        import sklearn
        try:
            rows = hashlib.sha256()
            for split in plan:
                for indices in split:
                    ids = row_ids[indices].astype("<i8", copy=False)
                    rows.update(len(ids).to_bytes(8, "little"))
                    rows.update(ids.tobytes())
            if data.index.name == "__tabbench_source__":
                rows.update(data.index.to_numpy(dtype="<i8").tobytes())
            signature = [np.__version__, pd.__version__, scipy.__version__, sklearn.__version__,
                         fingerprint(data), rows.hexdigest(), config, defaults["seed"], self.task, defaults["device"]]
            common = _digest([1, VERSION, release_info()["catalog_sha256"], *signature])
            previous_keys = []
            if self.old and VERSION in ("0.17.0", "1.0.0"):
                # 1.0 keeps 0.17's fit schema. The split-specific tuning
                # signature still excludes older incompatible fits.
                if VERSION == "1.0.0":
                    # Internal preview used the same estimator signatures and catalog.
                    previous_keys.append(_digest([1, "1.0.0", "816da4b74479a591fe0d41d4ac1e365c49eac79bbd9359bf6518984bb493ea60", *signature]))
                    previous_keys.append(_digest([1, "0.17.0", "816da4b74479a591fe0d41d4ac1e365c49eac79bbd9359bf6518984bb493ea60", *signature]))
                previous_keys.append(_digest([1, "0.16.0", _CATALOG_016, *signature]))
        except (ValueError, OSError, TypeError, OverflowError):
            self.skipped = True
            return
        for m in models:
            try:
                params = dict(options.get(m, {}))
                if params.get("weights_path") is not None:
                    params["weights_path"] = _file_id(params["weights_path"])
                tuning = defaults["tune"] if m in TUNABLE else False
                spec = [m, params, tuning, defaults["primary_metric"] if tuning else None,
                        _runtime_id(m, self.task, defaults["device"])]
                self.keys[m] = _digest([common, *spec])
                if self.key(m, 1, "base") not in self.old:
                    for old_common in previous_keys:
                        legacy_key = _digest([old_common, *spec])
                        if f"{m}:1:base:" + _digest([legacy_key, 1, "base"]) in self.old:
                            self.keys[m] = legacy_key
                            break
            except (OSError, ValueError, RuntimeError, TypeError, OverflowError, ImportError):
                # An unavailable adapter must not prevent unrelated models from running.
                self.skipped = True
        if (previous or {}).get("_legacy"):
            self._legacy(previous["_legacy"], plan, row_ids, data, config, defaults, options)

    def key(self, model, fold, kind):
        if model not in self.keys:
            return None
        # A readable index lets history check for evicted folds without
        # decompressing predictions or exposing their contents to the UI.
        return f"{model}:{fold}:{kind}:" + _digest([self.keys[model], fold, kind])

    def take(self, model, fold, kind="base"):
        key = self.key(model, fold, kind)
        result = _unpack(key, self.old.get(key)) if key else None
        if result is None and kind == "base":
            result = self.legacy.get((model, fold))
        return result

    def remember(self, model, fold, result, seconds, reused, kind="base"):
        if reused:
            self.hits.add((model, fold, kind))
        if result.get("legacy"):
            self.summary_models.add(model)
        key = self.key(model, fold, kind)
        if not key:
            return
        try:
            packed = self.old.get(key) if reused else None
            if not packed:
                packed = _pack(key, result, seconds)
            if not packed or self.size + len(packed) > MAX_STATE:
                self.skipped = True
                return
            self.size += len(packed)
            self.parts[key] = packed
        except (ValueError, TypeError, OverflowError, zlib.error):
            self.skipped = True

    def check_requested(self, ensemble, stacking_models):
        """Web opt-in must never silently turn 'add one model' into a full run."""
        for model in self.required:
            for fold in range(1, self.count + 1):
                key = self.key(model, fold, "base")
                if (model, fold) not in self.legacy and (not key or key not in self.old):
                    raise ValueError("已有结果与当前设置不匹配或缓存已过期。请恢复原设置或取消复用后重新运行。 / "
                                     "Results no longer match or have expired. Restore settings or turn off reuse to rerun.")
                if (model, fold) in self.legacy and (ensemble or model in stacking_models):
                    raise ValueError("旧记录缺少组合所需的预测。请关闭堆叠和等权集成，或取消复用后重新运行。 / "
                                     "This older run lacks combination inputs. Turn off stacking and averaging, or rerun without reuse.")

    def summary(self):
        def complete(m, phase):
            return all((m, i, phase) in self.hits for i in range(1, self.count+1))

        def stored(m, phase):
            return all(self.key(m, i, phase) in self.parts for i in range(1, self.count+1))

        return dict(requested=self.previous, models=[m for m in self.models if complete(m, "base")],
                    folds=sum(part == "base" for _, _, part in self.hits),
                    crossfits=sum(part == "oof" for _, _, part in self.hits),
                    available=[m for m in self.models if stored(m, "base")],
                    oof_available=[m for m in self.models if stored(m, "oof")],
                    summaries=sorted(self.summary_models), limited=self.skipped,
                    elapsed=perf_counter() - self.started)

    def _legacy(self, rec, plan, row_ids, data, config, defaults, options):
        """0.15 kept display rows but no class matrices, full quantile grid or OOF fits.

        Import complete base rows only, without claiming that we can use these
        rows as inputs to a new stack or probability ensemble.
        """
        if rec.get("version") != "0.15.0" or "tuning_metrics" in config:
            return
        old, cfg, source = rec["result"], rec["settings"], rec["source"]
        if (source.get("fingerprint") != fingerprint(data) or old.get("evaluation") != config["evaluation"]
                or old.get("task") != self.task or old.get("target") != config["target"]
                or old.get("column_roles") != config["roles"] or old.get("feature_columns") != config["features"]
                or len(old.get("folds", [])) != len(plan) or old.get("seed") != defaults["seed"]
                or old.get("device") != defaults["device"] or old.get("timeout_seconds") != config["timeout"]
                or old.get("train_fraction") != config["fraction"] or cfg.get("split_mode") != config["mode"]
                or cfg.get("split_column") != config["column"] or cfg.get("tail") != config["tail"]):
            return
        for fold, (train, test) in zip(old["folds"], plan):
            if fold["train_rows"] != row_ids[train].tolist() or fold["test_rows"] != row_ids[test].tolist():
                return
        rows = {}
        for row in old.get("predictions", ()):
            rows.setdefault((row["model"], row.get("fold", 1)), []).append(row)
        for m in self.models:
            if m not in self.keys or m not in cfg["models"]:
                continue
            if m in TUNABLE and (old.get("tune") != defaults["tune"] or
                                  (defaults["tune"] and old.get("primary_metric") != defaults["primary_metric"])):
                continue
            if m in options:
                path = options[m].get("weights_path")
                if not path or _file_id(path) != source.get("weights", {}).get(m):
                    continue
            temp = {}
            for number, fold in enumerate(old["folds"], 1):
                score = next((s for s in fold["scores"] if s["model"] == m and s["status"] == "ok"), None)
                values = rows.get((m, number), [])
                test_ids = fold["test_rows"]
                if data.index.name == "__tabbench_source__":
                    test_ids = (data.index.to_numpy()[np.array(test_ids)-1] + 1).tolist()
                if not score or [v["row_id"] for v in values] != test_ids:
                    break
                legacy = dict(score=score, rows=values,
                              calibration=old.get("calibration", {}).get(m),
                              coverage=old.get("interval_coverage", {}).get(m))
                temp[(m, number)] = ({"legacy": legacy}, score["seconds"])
            if len(temp) == len(plan):
                self.legacy.update(temp)
