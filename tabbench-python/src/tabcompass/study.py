"""Local research records. No feature matrix, upload bytes or executable objects on disk."""
from contextlib import closing
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import zlib

import pandas as pd

from ._release import VERSION


def fingerprint(frame):
    digest = hashlib.sha256()
    digest.update(json.dumps(list(zip(frame.columns, map(str, frame.dtypes)))).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    if frame.attrs.get("file_sha256"):
        digest.update(bytes.fromhex(frame.attrs["file_sha256"]))
        digest.update(frame.index.to_numpy(dtype="<i8").tobytes())
    return digest.hexdigest()


def summary(record):
    cfg, output = record["settings"], record["result"]
    keys = ("id", "created", "source", "version")
    item = {key: record[key] for key in keys}
    if output.get("evaluation") == "inference":
        item.update(task="inference", target=cfg.get("target", cfg["scenario"]), models=cfg["model"],
                    contexts=cfg["context_size"], settings=cfg)
    else:
        item.update(task=cfg["task"], target=cfg["target"], models=cfg["models"],
                    metric=output["primary_metric"], best=output["recommendation"],
                    split_mode=cfg["split_mode"], n_splits=output["n_splits"],
                    successful=[s["model"] for s in output.get("scores", ())
                                if s.get("status") == "ok" and s["model"] in cfg["models"]])
    return item


class Experiments:
    """Use separate short-lived connections so R and Python sessions can share the history."""
    def __init__(self, directory=None):
        folder = directory or os.environ.get("TABBENCH_HISTORY") or Path.home() / ".tabbench"
        self.path = Path(folder) / "experiments.sqlite3"

    def connection(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, info TEXT, payload BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS replay_parts (digest TEXT PRIMARY KEY, data BLOB NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS replay_links (run TEXT, slot TEXT, digest TEXT, PRIMARY KEY(run, slot))")
        db.execute("CREATE INDEX IF NOT EXISTS replay_digest ON replay_links(digest)")
        return db

    @staticmethod
    def _save_parts(db, key, state):
        from ._reuse import MAX_HISTORY
        # Multiple snapshots can share the same numeric predictions. No
        # pickle, uploaded features, weights or live workers enter this store.
        for slot, encoded in state.items():
            part = base64.b64decode(encoded, validate=True)
            digest = hashlib.sha256(part).hexdigest()
            db.execute("INSERT OR IGNORE INTO replay_parts VALUES (?,?)", (digest, part))
            db.execute("INSERT INTO replay_links VALUES (?,?,?)", (key, slot, digest))
        size = db.execute("SELECT coalesce(sum(length(data)),0) FROM replay_parts").fetchone()[0]
        if size > MAX_HISTORY:
            # Evict the least recently referenced blobs. Ordinary history is
            # independent and still opens after an auxiliary entry expires.
            order = db.execute("SELECT digest,length(data) FROM replay_parts JOIN "
                               "(SELECT digest,max(rowid) AS touched FROM replay_links GROUP BY digest) "
                               "USING(digest) ORDER BY touched").fetchall()
            for digest, n in order:
                if size <= MAX_HISTORY:
                    break
                db.execute("DELETE FROM replay_links WHERE digest=?", (digest,))
                db.execute("DELETE FROM replay_parts WHERE digest=?", (digest,))
                size -= n

    def save(self, settings, source, result, *, reuse_state=None):
        record = dict(id=secrets.token_hex(12), created=datetime.now(timezone.utc).isoformat(),
                      version=VERSION, settings=settings, source=source, result=result)
        info = json.dumps(summary(record), ensure_ascii=False, allow_nan=False)
        blob = zlib.compress(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                       separators=(",", ":")).encode(), 3)
        with closing(self.connection()) as db, db:
            db.execute("INSERT INTO runs VALUES (?, ?, ?)", (record["id"], info, blob))
            if reuse_state:
                self._save_parts(db, record["id"], reuse_state)
        return record["id"]

    def reusable(self, key, selected):
        """Retrieve only the explicitly chosen local run, never a global match."""
        selected = set(selected)
        with closing(self.connection()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT info FROM runs WHERE id=?", (key,)).fetchone()
            if row is None:
                raise ValueError("之前的记录已删除，请重新评估。 / The previous experiment was deleted. Rerun the comparison.")
            info = json.loads(row[0])
            if info["task"] == "inference":
                raise ValueError("请选择预测评估记录。 / Choose a prediction comparison.")
            records = db.execute("SELECT slot, digest, data FROM replay_links JOIN replay_parts "
                                 "USING(digest) WHERE run=?", (key,))
            parts = {slot: base64.b64encode(data).decode("ascii") for slot, digest, data in records
                     if slot.partition(":")[0] in selected and hashlib.sha256(data).hexdigest() == digest}
        previous = dict(reuse_state=parts)
        successful = info.get("successful", ())
        if info.get("version") == "0.15.0":
            record = self.load(key)
            previous["_legacy"] = record
            successful = [r["model"] for r in record["result"]["scores"]
                          if r["status"] == "ok" and r["model"] in record["settings"]["models"]]
        previous["_expected"] = sorted(set(successful).intersection(selected))
        if not previous["_expected"]:
            raise ValueError("未找到可复用的模型，请重新评估。 / No matching successful model. Run a fresh comparison.")
        return previous

    def listing(self, limit=None):
        if limit is not None and limit < 1:
            raise ValueError("History limit must be positive.")
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'").fetchone():
                return []
            entries = [json.loads(row[0]) for row in db.execute(
                "SELECT info FROM runs ORDER BY rowid DESC LIMIT ?", (-1 if limit is None else limit,))]
        # Avoid decompressing potentially large histories just to list them.
        for item in entries:
            if item.get("metric") == "r_squared":
                item.update(metric="pearson_r2", best=None, recomputed_primary=True)
        return entries

    def load(self, key):
        with closing(self.connection()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT payload FROM runs WHERE id=?", (key,)).fetchone()
            if row is None:
                raise ValueError("Experiment not found. / 找不到这条实验记录。")
            slots = {s.rsplit(":", 1)[0] for s, in db.execute(
                "SELECT slot FROM replay_links JOIN replay_parts USING(digest) WHERE run=?", (key,))}
        record = json.loads(zlib.decompress(row[0]))
        # The cache has its own lifetime. Never promise reuse after eviction.
        reuse = record["result"].get("reuse")
        if reuse:
            for field, kind in (("available", "base"), ("oof_available", "oof")):
                saved = reuse.get(field, [])
                reuse[field] = [m for m in saved if all(f"{m}:{fold}:{kind}" in slots
                                for fold in range(1, record["result"]["n_splits"] + 1))]
                if len(reuse[field]) != len(saved):
                    reuse["limited"] = True
        _refresh_metrics(record)
        return record

    def delete(self, key):
        self.delete_many([key])

    def delete_many(self, keys):
        """Delete just the confirmed snapshot, atomically across R and Python sessions."""
        with closing(self.connection()) as db, db:
            ids = [(key,) for key in keys]
            db.executemany("DELETE FROM replay_links WHERE run=?", ids)
            db.executemany("DELETE FROM runs WHERE id=?", ids)
            db.execute("DELETE FROM replay_parts WHERE NOT EXISTS "
                       "(SELECT 1 FROM replay_links WHERE replay_links.digest=replay_parts.digest)")


def _refresh_metrics(record):
    """Upgrade only the in-memory view. Never rewrite archived results or reuse an old score."""
    from collections import defaultdict
    from statistics import fmean, stdev
    from math import isfinite
    from .benchmark import _best_on_metric, _pearson_r2, _rank_summaries

    output = record["result"]
    rows = output.get("scores", [])
    if not rows or output.get("evaluation") == "inference":
        return
    old_primary = output.get("primary_metric") == "r_squared"
    if not old_primary and not any("r_squared" in row for row in rows):
        return

    def clean(row):
        row.pop("r_squared", None)
        row.pop("r_squared_std", None)
        if row.get("validation_metric") == "r_squared":
            row.pop("validation_score", None)
            row.pop("validation_metric", None)

    folds = output.get("folds") or [{"fold": 1, "scores": rows}]
    for item in [output, *folds]:
        clean(item.get("baseline") or {})
        for row in item["scores"]:
            clean(row)
    if output.get("task") != "regression":
        return

    predictions = defaultdict(list)
    for pred in output.get("predictions", []):
        predictions[pred.get("fold", 1), pred["model"]].append(pred)
    per_model = defaultdict(list)
    details = []
    for fold in folds:
        for score in fold["scores"]:
            model = score["model"]
            pairs = predictions.pop((fold["fold"], model), [])
            value = None
            expected = score.get("n_test", len(fold.get("test_rows", pairs)))
            if score["status"] == "ok" and pairs and len(pairs) == expected:
                r2 = _pearson_r2([p["actual"] for p in pairs], [p["predicted"] for p in pairs])
                if isfinite(r2):
                    value = r2
            score["pearson_r2"] = value
            per_model[model].append(value)
            details.append(dict(fold=fold["fold"], model=model, pearson_r2=value))
    for row in rows:
        values = per_model[row["model"]]
        valid = len(values) == output.get("n_splits", len(folds)) and None not in values
        row.update(pearson_r2=fmean(values) if valid else None,
                   pearson_r2_std=stdev(values) if valid and len(values) > 1 else None)
    if old_primary:
        key = "pearson_r2"
        record["settings"]["primary_metric"] = key
        output.update(primary_metric=key, recomputed_primary=True)
        ranked = _rank_summaries(pd.DataFrame(rows), pd.DataFrame(details), key)
        for row, stat in zip(rows, ranked.itertuples()):
            row.update(rank=None if pd.isna(stat.rank) else stat.rank,
                       win_rate=None if pd.isna(stat.win_rate) else stat.win_rate)
        output["recommendation"] = _best_on_metric(ranked[ranked.status == "ok"], key)
        output.setdefault("recommendations", {})["point"] = output["recommendation"]


def export_script(record, language):
    """Quote data and field names as JSON strings, never as program text."""
    is_r = language == "R"
    src = record["source"]
    cfg = {k: v for k, v in record["settings"].items() if v is not None and v != {}}
    def literal(value):
        return json.dumps(value, ensure_ascii=False)
    def formatted(value):
        if not is_r:
            return repr(value)
        if isinstance(value, list):
            return "c(" + ", ".join(map(formatted, value)) + ")"
        if isinstance(value, dict):
            return "setNames(list(" + ", ".join(map(formatted, value.values())) + "), " + formatted(list(value)) + ")"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        return literal(value)

    lines = ["# TabCompass " + record["version"] + "  " + record["created"]]
    if record["result"].get("recomputed_primary"):
        lines.append("# Pearson r² was recomputed from saved predictions. Rerunning may select new tuning parameters.")
    assign = " <- " if is_r else " = "
    conformal = cfg.get("method") == "split_conformal" and record["result"].get("evaluation") == "inference"
    if conformal:
        cfg.pop("method")
        if cfg.get("calibration_size") is None:
            cfg.pop("calibration_size", None)
    if is_r:
        lines.append("library(tabcompass)")
    else:
        lines.append("from tabcompass import tab_dataset, read_table, run_benchmark, " +
                     ("run_split_conformal" if conformal else "run_tabcuq"))
    is_cuq = record["result"].get("evaluation") == "inference"
    real_cuq = is_cuq and cfg.get("scenario") == "real"
    if real_cuq:
        cfg.pop("scenario")
    if not is_cuq or real_cuq:
        if src["dataset"] == "upload":
            lines.append("# Supply the original file in this directory. Verify its contents before running.")
            reader = "read_tabcompass_table" if is_r else "read_table"
            expr = reader + "(" + literal(src["name"])
            if src.get("sheet"):
                expr += ", sheet=" + literal(src["sheet"])
            if src.get("file_limit_mib", 200) != 200:
                expr += ", file_limit_mib=" + literal(src["file_limit_mib"])
            if src.get("sample_rows") is not None:
                expr += ", sample_rows=" + literal(src["sample_rows"])
                expr += ", sample_seed=" + literal(src["sample_seed"])
            expr += ")"
        else:
            expr = "tab_dataset(" + literal(src["dataset"])
            if src.get("sample_rows") is not None:
                expr += ", sample_rows=" + literal(src["sample_rows"]) + ", sample_seed=" + literal(src["sample_seed"])
            expr += ")"
        lines.append("data" + assign + expr)
        lines.append("# Original data fingerprint: " + src["fingerprint"])
    if src.get("weights"):
        lines.append("# Supply the local paths to the original imported checkpoints below.")
        cfg["model_options"] = {}
        for model, sha in src["weights"].items():
            lines.append("# " + model + " SHA256 " + sha)
            cfg["model_options"][model] = {"weights_path": "PATH_TO_" + model}
    function = "run_split_conformal" if conformal else "run_tabcuq" if is_cuq else "run_benchmark"
    inputs = (["data=data"] if real_cuq else []) if is_cuq else ["data"]
    args = inputs + [k + "=" + formatted(v) for k, v in cfg.items()]
    lines.append("result" + assign + function + "(\n    " + ",\n    ".join(args) + "\n)")
    if is_cuq:
        lines.append("print(result)")
    else:
        lines.append("print(result$scores)" if is_r else 'print(result["scores"])')
    return "\n".join(lines) + "\n"

