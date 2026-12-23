"""TabCUQ conditional-mean intervals and split conformal prediction intervals."""
from functools import partial
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._model_lock import using_models
from ._foundation_weights import checkpoint
from ._inference_worker import SCENARIOS, BOOSTERS, FOUNDATIONS, NETWORKS, CATALOG_MODELS, UQ_MODELS
from ._process import run_worker, worker_failure, run_with_fallback
from ._tables import SOURCE_INDEX, _text
from .benchmark import SEMANTIC_MODELS, _design, _scratch
from .catalog_adapters import catalog_runtime, _environment
from .limits import check_model_limits
from .foundation import foundation_status, resolve_runtime


def _choices(value):
    return list(value) if isinstance(value, (tuple, list, range)) else [value]


def _compact(values):
    unique = list(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else unique


def combination_count(settings):
    return len(_choices(settings["model"])) * len(_choices(settings["context_size"]))


def model_calls(settings):
    per_sample = 1 if settings.get("method") == "split_conformal" else settings["bootstrap"] + 6
    return settings["repetitions"] * per_sample


def validate_settings(model, context_size, bootstrap, repetitions, seed, device,
                      timeout_seconds, scenario, confidence, method="tabcuq", calibration_size=None):
    def integer(value, name, minimum, maximum):
        if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
        return int(value)

    sizes = [integer(n, "context_size", 5, 2000) for n in _choices(context_size)]
    if not sizes:
        raise ValueError("Choose one or more context sizes.")
    context_size = _compact(sizes)
    if method not in ("tabcuq", "split_conformal"):
        raise ValueError(_text("请选择有效的区间估计方法。", "Choose a valid interval method."))
    if method == "tabcuq":
        bootstrap = integer(bootstrap, "bootstrap", 2, 10000)
        if calibration_size is not None:
            raise ValueError("calibration_size applies only to split conformal prediction.")
    repetitions = 1 if scenario == "real" else integer(repetitions, "repetitions", 1, 10000)
    seed = integer(seed, "seed", 0, 2147483646)
    models = _choices(model)
    if not models or any(m not in UQ_MODELS for m in models):
        raise ValueError("Choose a regressor from: " + ", ".join(UQ_MODELS))
    model = _compact(models)
    if device not in ("cpu", "cuda", "mps", "auto"):
        raise ValueError("Choose auto, cpu, cuda or mps.")
    if device == "mps":
        from ._runtime import _device_id
        _device_id(device)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, Real) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite.")
    if scenario not in SCENARIOS and scenario != "real":
        raise ValueError("Choose a simulation or provide real data.")
    if confidence not in (.90, .95, .99):
        raise ValueError("Choose a confidence level of 0.90, 0.95 or 0.99.")
    cfg = dict(model=model, context_size=context_size, repetitions=repetitions,
               seed=seed, device=device, timeout_seconds=float(timeout_seconds), scenario=scenario, confidence=confidence)
    if method == "tabcuq":
        return dict(cfg, bootstrap=bootstrap)
    if calibration_size is not None:
        calibration_size = integer(calibration_size, "calibration_size", 1, 2000)
        if calibration_size < minimum_calibration(confidence):
            raise calibration_error(confidence)
    return dict(cfg, method=method, calibration_size=calibration_size)


def minimum_calibration(confidence):
    # Smallest m with ceil((m+1) * confidence) <= m for supported levels.
    return {.90: 9, .95: 19, .99: 99}[confidence]


def calibration_error(confidence):
    minimum = minimum_calibration(confidence)
    pct = round(100 * confidence)
    return ValueError(_text(
        f"{pct}% 预测区间至少需要 {minimum} 行独立校准数据。请增加校准行数或降低目标覆盖率。",
        f"A {pct}% prediction interval needs at least {minimum} separate calibration rows. "
        "Increase the calibration size or lower the target coverage."))


def parse_query_rows(value):
    """Normalize one-based source row numbers, preserving the requested order."""
    invalid = _text("请填写从 1 开始的行号或升序范围，例如 2, 5, 8-10。",
                    "Enter row numbers starting at 1 or ascending ranges, e.g. 2, 5, 8-10.")
    too_many = _text("每次最多指定 2000 行。", "Select at most 2000 rows per run.")
    rows = []
    if isinstance(value, str):
        text = re.sub(r"(?<=[0-9])\s*[-–—]\s*(?=[0-9])", "-", value.strip())
        for token in re.split(r"[\s,，、]+", text):
            if not re.fullmatch(r"[0-9]{1,15}(?:-[0-9]{1,15})?", token):
                raise ValueError(invalid)
            first, _, last = token.partition("-")
            start, end = int(first), int(last or first)
            if not 1 <= start <= end:
                raise ValueError(invalid)
            if end - start + 1 > 2000 - len(rows):
                raise ValueError(too_many)
            rows.extend(range(start, end + 1))
    else:
        if isinstance(value, (np.ndarray, pd.Index, pd.Series)):
            if value.ndim != 1:
                raise ValueError(invalid)
            value = value.tolist()
        values = value if isinstance(value, (tuple, list, range)) else [value]
        if len(values) > 2000:
            raise ValueError(too_many)
        for row in values:
            if isinstance(row, bool) or not isinstance(row, Integral) or not 1 <= row < 10**15:
                raise ValueError(invalid)
            rows.append(int(row))
    if not rows:
        raise ValueError(invalid)
    if len(set(rows)) != len(rows):
        raise ValueError(_text("指定的行号有重复，请检查行号和范围。", "Remove duplicate row numbers or overlapping ranges."))
    return rows


def _check_table(data, target, features, context_size, query_size, query_rows=None, *, reserve=0):
    if (not isinstance(data, pd.DataFrame) or not data.columns.is_unique
            or not isinstance(target, str) or target not in data):
        raise ValueError(_text("请提供列名不重复的表格，并选择数值目标列。",
                               "Provide a table with unique column names and choose a numeric target."))
    if features is None:
        features = [column for column in data if column != target]
    elif isinstance(features, str):
        features = [features]
    else:
        features = list(features)
    if (not features or any(column not in data or column == target for column in features)
            or len(features) != len(set(features))):
        raise ValueError(_text("请至少选择一个有效特征，不要包含目标列或重复列。",
                               "Select at least one feature. Exclude the target and duplicate columns."))
    if query_rows is None and (isinstance(query_size, bool) or not isinstance(query_size, Integral)
                               or not 1 <= query_size <= 2000):
        raise ValueError(_text("查询行数应为 1 至 2000 之间的整数。",
                               "query_size must be an integer between 1 and 2000."))
    sizes = _choices(context_size)
    if not sizes or any(isinstance(n, bool) or not isinstance(n, Integral) or not 5 <= n <= 2000 for n in sizes):
        raise ValueError(_text("上下文样本量应为 5 至 2000 之间的整数。",
                               "context_size must contain integers between 5 and 2000."))
    series = data[target]
    numeric_error = _text("真实数据推断需要数值型回归目标。", "Real-data inference requires a numeric regression target.")
    if pd.api.types.is_bool_dtype(series) or series.dtype.kind in "mMc":
        raise ValueError(numeric_error)
    if not pd.api.types.is_numeric_dtype(series):
        series = series.replace(r"^\s*$", np.nan, regex=True)
    y = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if np.any(series.notna().to_numpy() & ~np.isfinite(y)):
        raise ValueError(numeric_error)
    labelled = np.isfinite(y)
    if data.index.name == SOURCE_INDEX and (not data.index.is_unique
            or not pd.api.types.is_integer_dtype(data.index.dtype)
            or data.index.hasnans or (data.index < 0).any()):
        raise ValueError(_text("原始行号无效，请重新读取数据。", "Invalid source row numbers. Reload the data."))
    if query_rows is not None:
        requested = parse_query_rows(query_rows)
        # An ordinary DataFrame index may be arbitrary. Only TabCompass's
        # reserved index maps a subsample back to the original source.
        source = data.index if data.index.name == SOURCE_INDEX else pd.RangeIndex(len(data))
        positions = source.get_indexer(np.asarray(requested, dtype=np.int64) - 1)
        if (positions < 0).any():
            row = requested[np.flatnonzero(positions < 0)[0]]
            if data.index.name == SOURCE_INDEX:
                raise ValueError(_text(f"原始第 {row} 行不在当前样本中。请选择样本内的行号，或关闭随机抽样。",
                                       f"Source row {row} is outside this sample. Select a sampled row or turn off random sampling."))
            raise ValueError(_text(f"第 {row} 行超出范围。可选行号为 1 至 {len(data)}。",
                                   f"Row {row} is out of range. Choose rows from 1 to {len(data)}."))
        # A user-selected row can have a missing outcome. Even if it is
        # labelled it must not contribute to fitting or preprocessing.
        labelled[positions] = False
        valid = np.flatnonzero(labelled)
        if reserve and len(valid) < max(sizes) + reserve:
            raise _insufficient_rows(len(valid), max(sizes), reserve, manual=True)
        if len(valid) < max(sizes):
            raise ValueError(_text(f"留出指定行后，只有 {len(valid)} 行目标值可用于拟合。请减少指定行数或上下文样本量。",
                                   f"Only {len(valid)} labelled rows remain for fitting. Select fewer rows or reduce the context size."))
        return features, y, valid, positions, len(positions)
    valid = np.flatnonzero(labelled)
    remaining = len(valid) - max(sizes) - reserve
    if reserve and remaining < 1:
        raise _insufficient_rows(len(valid), max(sizes), reserve, manual=False)
    if remaining < 1:
        raise ValueError(_text(f"有 {len(valid)} 行目标值可用。请减小上下文样本量，至少留出一行用于查询。",
                               f"{len(valid)} rows have valid targets. Reduce the context size to leave at least one query row."))
    return features, y, valid, None, int(min(query_size, remaining))


def _insufficient_rows(available, train, reserve, manual):
    query = 0 if manual else 1
    return ValueError(_text(
        f"可用目标值共 {available} 行。拟合需 {train} 行，校准需至少 {reserve} 行，"
        f"另需留出至少 {query} 行用于随机查询。请减小训练样本量或降低目标覆盖率。" if not manual else
        f"留出指定行后仅剩 {available} 行。拟合需 {train} 行，校准需至少 {reserve} 行。请减少训练行数或指定行数。",
        f"{available} labelled rows remain. Need {train} for fitting and at least {reserve} for calibration"
        + ("." if manual else ", plus at least one query row.")
        + " Reduce the training size or lower the target coverage."))


def validate_real_data(data, target=None, features=None, context_size=50, query_size=20, query_rows=None):
    """Check the input before queueing a background job and return its query count."""
    return _check_table(data, target, features, context_size, query_size, query_rows)[-1]


def _real_split(data, target, features, context_size, seed, query_size, query_rows=None):
    features, y, valid, query, count = _check_table(data, target, features, context_size, query_size, query_rows)
    # The two ends of one permutation give nested contexts and disjoint,
    # shared queries. No held-out targets go to the estimation worker.
    np.random.default_rng(seed).shuffle(valid)
    context = valid[:max(_choices(context_size))]
    if query is None:
        query = np.sort(valid[-count:])
    rows = data.index.to_numpy(dtype=np.int64)[query] if data.index.name == SOURCE_INDEX else query
    columns = data.columns.get_indexer(features)
    return data.iloc[context, columns], y[context], data.iloc[query, columns], rows + 1


class _ConformalSplit(NamedTuple):
    train: pd.DataFrame
    train_y: np.ndarray
    calibration: pd.DataFrame
    calibration_y: np.ndarray
    query: pd.DataFrame
    query_y: np.ndarray  # For scoring in the parent process only.
    rows: np.ndarray


def _conformal_split(data, cfg, target, features, query_size, query_rows):
    """Leave query outcomes out of both calibration and training."""
    n = max(_choices(cfg["context_size"]))
    requested = cfg["calibration_size"]
    reserve = requested if requested is not None else minimum_calibration(cfg["confidence"])
    names, y, valid, query, count = _check_table(
        data, target, features, cfg["context_size"], query_size, query_rows, reserve=reserve)
    np.random.default_rng(cfg["seed"]).shuffle(valid)
    if query is None:
        query = np.sort(valid[-count:])
        valid = valid[:-count]
    m = requested if requested is not None else min(100, len(valid) - n)
    # Same calibration rows, query rows and nested training prefixes for every setting.
    train, cal = valid[:n], valid[-m:]
    cols = data.columns.get_indexer(names)
    rows = data.index.to_numpy(dtype=np.int64)[query] if data.index.name == SOURCE_INDEX else query
    cfg.update(calibration_size=m, target=target, query_size=len(rows))
    if query_rows is not None:
        cfg["query_rows"] = (rows + 1).tolist()
    return _ConformalSplit(data.iloc[train, cols], y[train], data.iloc[cal, cols], y[cal],
                           data.iloc[query, cols], y[query], rows + 1)


def _score_conformal(result, split):
    """Evaluate fixed intervals without sending query outcomes to the model or history."""
    if not isinstance(split, _ConformalSplit) or not result.get("curve"):
        return result
    curve = result["curve"]
    if [point["row"] for point in curve] != split.rows.tolist():
        raise ValueError("Prediction intervals do not match the held-out rows.")
    observed = np.isfinite(split.query_y)
    count = int(observed.sum())
    outside = [int(p["row"]) for p, y, known in zip(curve, split.query_y, observed)
               if known and not p["lower"] <= y <= p["upper"]]
    missing = [int(p["row"]) for p, known in zip(curve, observed) if not known]
    hits = count - len(outside)
    return dict(result, observation_count=count, covered_count=hits,
                outside_rows=outside, missing_rows=missing,
                empirical_coverage=hits / count if count else None)


def prepare_conformal(settings, data):
    """Validate before queueing. Use the same splits in the API, R and the UI."""
    options = settings.copy()
    query_size = options.pop("query_size", 20)
    query_rows = options.pop("query_rows", None)
    target = options.pop("target", None)
    features = options.pop("features", None)
    if data is not None:
        options["scenario"] = "real"
    elif options.get("scenario") == "real" or any(x is not None for x in (target, features, query_rows)):
        raise ValueError("Provide a data frame for real-data prediction intervals.")
    cfg = validate_settings(**options, bootstrap=None)
    if data is not None:
        split = _conformal_split(data, cfg, target, features, query_size, query_rows)
        return cfg, split
    if isinstance(query_size, bool) or not isinstance(query_size, Integral) or not 1 <= query_size <= 2000:
        raise ValueError("query_size must be an integer between 1 and 2000.")
    cfg.update(calibration_size=cfg["calibration_size"] or 100, query_size=int(query_size))
    return cfg, None


def run_inference(*, method="tabcuq", **kwargs):
    if method == "split_conformal":
        return run_split_conformal(**kwargs)
    if method != "tabcuq":
        raise ValueError("Unknown interval method.")
    return run_tabcuq(**kwargs)


@using_models
def run_split_conformal(model="kernel", context_size=50, calibration_size=None, repetitions=5, seed=42,
                        device="auto", timeout_seconds=120, progress_callback=None, scenario="U1", confidence=.95,
                        data=None, target=None, features=None, query_size=20, query_rows=None):
    """Predict new numeric outcomes using absolute-error split conformal intervals.

    context_size is the number of fitting rows. A separate calibration set
    defaults to 100 rows, reduced if necessary on real data. The radius is
    absolute residual number ceil((m+1)*confidence) in ascending order.
    For a fixed model and exchangeable calibration and new observations,
    coverage is marginal, not conditional on a feature value. Manually
    chosen rows or distribution shift can invalidate that interpretation.

    Use data, target and optional one-based query_rows for real data. Query
    outcomes never enter fitting or calibration. After prediction, empirical_coverage
    is the fraction of observed query outcomes inside their intervals, or None
    if all are missing. Without data, empirical coverage on independent
    simulated outcomes is summarized across repetitions. The curve shows
    the first repetition. Multiple models and context sizes share splits.
    """
    options = dict(method="split_conformal", model=model, context_size=context_size,
                   calibration_size=calibration_size, repetitions=repetitions, seed=seed,
                   device=device, timeout_seconds=timeout_seconds, scenario=scenario, confidence=confidence,
                   target=target, features=features, query_size=query_size, query_rows=query_rows)
    cfg, split = prepare_conformal(options, data)
    return _evaluate_settings(cfg, progress_callback, split)


@using_models
def run_tabcuq(model="kernel", context_size=50, bootstrap=20, repetitions=5, seed=42,
               device="auto", timeout_seconds=120, progress_callback=None, scenario="U1", confidence=.95,
               data=None, target=None, features=None, query_size=20, query_rows=None):
    """Estimate pointwise conditional-mean intervals on a local table or a simulation.

    With data and a numeric target, select up to query_size held-out rows
    from those with observed targets, leaving room for the largest context.
    Alternatively pass query_rows=[2, 5, 8] or "2, 5, 8-10" to choose
    specific one-based source rows in order. This overrides query_size.
    Their target values can be missing and are never used for fitting.
    All models and context sizes use the same queries. Each result's curve
    contains only one-based source row numbers and lower and upper bounds.
    Repetitions and coverage apply only to simulations.
    Use the catalog workbench_id for any regression adapter, after local
    preparation. EBM uses main effects, two outer bags and at most 300 rounds
    for each TabCUQ fit. Each context takes bootstrap + 6 model calls.

    U1 is the linear demonstration. Set scenario="sine_mean" to replay the original default.
    In simulations the displayed interval and context come from replication one. Coverage and
    mean width at each x use all independent contexts. bootstrap is the number
    of Rademacher perturbations per context, separate from repetitions.

    For example, model=["kernel", "tabicl"], context_size=[25, 50] runs four
    settings in sequence with a separate timeout per combination. Models at
    the same size share simulated samples, folds and bootstrap signs. A single
    combination returns the original curve structure. Otherwise comparison
    holds summaries and results holds detailed curves or per-setting errors.
    """
    if data is not None:
        scenario = "real"
    elif scenario == "real" or target is not None or features is not None or query_rows is not None:
        raise ValueError("Provide a data frame for real-data inference.")
    cfg = validate_settings(model, context_size, bootstrap, repetitions, seed, device, timeout_seconds, scenario, confidence)
    split = None
    if scenario == "real":
        split = _real_split(data, target, features, cfg["context_size"], seed, query_size, query_rows)
        cfg.update(target=target, query_size=len(split[-1]))
        if query_rows is not None:
            cfg["query_rows"] = split[-1].tolist()
    return _evaluate_settings(cfg, progress_callback, split)


def _failure_reason(exc):
    message = str(exc).strip()
    if any(c.isalnum() for c in message):
        return message
    return f"{type(exc).__name__} without details. Retry one model on CPU and check its regression setup."


@using_models
def _evaluate_settings(cfg, progress_callback, split=None, *, retained=None):
    """Run an already-validated grid with only its selected context and queries."""
    scenario = cfg["scenario"]
    confidence = cfg["confidence"]
    run_one = _run_one if split is None else partial(_run_one, split=split)
    count = combination_count(cfg)
    retained = retained or {}
    pending = count - len(retained)
    if count == 1 and not retained:
        return _score_conformal(run_one(cfg, progress_callback), split)

    start = monotonic()
    steps = model_calls(cfg)
    results = []
    summaries = []
    keys = ["model", "context_size", "status", "seconds", "device", "error", "fallback"]
    if cfg.get("method") == "split_conformal":
        keys.extend(["calibration_size", "mean_width", "empirical_coverage", "covered_count", "observation_count"])
    elif scenario != "real":
        keys.extend(["mean_pointwise_coverage", "mean_width"])
    # A fresh worker for each combination isolates device memory and the
    # timeout, and replays the same seed for fair within-size comparisons.
    index = 0
    for n in _choices(cfg["context_size"]):
        for name in _choices(cfg["model"]):
            if (name, n) in retained:
                # Previously saved intervals may predate observed coverage.
                row = _score_conformal(retained[name, n], split)
                results.append(row)
                summaries.append({**{k: row.get(k) for k in keys}, "retained": True})
                continue
            current = dict(cfg, context_size=n, model=name)

            def progress(event):
                progress_callback(dict(event, model=name, context_size=n, index=index + 1, combinations=pending,
                                       completed=index * steps + event["completed"], total=pending * steps))

            before = monotonic()
            try:
                row = _score_conformal(run_one(current, progress if progress_callback else None), split)
                row["status"] = "ok"
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                status = "timeout" if isinstance(exc, TimeoutError) else "error"
                row = dict(model=name, context_size=n, status=status, error=_failure_reason(exc), seconds=monotonic() - before)
                if progress_callback:
                    progress(dict(type="finished", status=status, completed=steps))
            index += 1
            results.append(row)
            summaries.append({k: row.get(k) for k in keys})
    if not any(row["status"] == "ok" for row in results):
        message = " | ".join(f"{row['model']} (n={row['context_size']}): {row['error']}" for row in results)
        if all(row["status"] == "timeout" for row in results):
            raise TimeoutError(message)
        raise ValueError(message)
    successful = sum(r["status"] == "ok" for r in results)
    return dict(cfg, evaluation="inference", dataset=scenario, nominal=confidence,
                status="ok" if successful == count else "partial", succeeded=successful, failed=count - successful,
                comparison=summaries, results=results, seconds=monotonic() - start)


def _run_one(settings, progress_callback, *, split=None):
    started = monotonic()

    def attempt(device, budget):
        return _run_attempt(dict(settings, device=device, timeout_seconds=budget), progress_callback, split=split)

    result = run_with_fallback(settings["device"], settings["timeout_seconds"], attempt)
    result["seconds"] = monotonic() - started
    return result


def _run_attempt(settings, progress_callback, *, split=None):
    cfg = settings.copy()
    model, context_size, device = cfg["model"], cfg["context_size"], cfg["device"]
    repetitions, seed = cfg["repetitions"], cfg["seed"]
    conformal = cfg.get("method") == "split_conformal"
    timeout_seconds, scenario = cfg["timeout_seconds"], cfg["scenario"]
    start = monotonic()
    total = model_calls(cfg)
    cfg.update(device="cpu", total=total)
    if progress_callback:
        progress_callback(dict(type="preparing", completed=0, total=total))
    exe = sys.executable
    if model in CATALOG_MODELS:
        exe, cfg["device"], cfg["catalog_assets"] = catalog_runtime(model, "regression", device)
        cfg["semantic"] = model in SEMANTIC_MODELS
        if model in ("kumo_medium", "kumo_large"):
            cfg["weight_path"] = cfg["catalog_assets"]["file"]
    elif model in BOOSTERS:
        from .platform_support import cpu_runtime
        exe = cpu_runtime(model)
    elif model in NETWORKS:
        exe, cfg["device"] = resolve_runtime(device, model=model)
    elif model in FOUNDATIONS:
        status = foundation_status("regression", model=model, device=device)
        if not status["ready"]:
            raise ValueError(f"Prepare {model} for regression on {status['device']} in the model library first.")
        exe, cfg["device"] = resolve_runtime(status["device"], model=model)
        if model == "kumo":
            from .kumo import FILES
            digest = FILES["regression"][2]
        else:
            digest = checkpoint(model, "regression")[2]
        cfg.update(weight_path=status["weight_path"], sha256=digest)
    with _scratch("tabcompass-inference-") as folder:
        work = Path(folder)
        n_features = 1
        if split is not None:
            extra = {}
            if conformal:
                features, y, rows = split.train, split.train_y, split.rows
                query = pd.concat([split.calibration, split.query], ignore_index=True)
                extra["calibration_y"] = split.calibration_y
            else:
                features, y, query, rows = split
            context = features.iloc[:context_size]
            if cfg.get("semantic"):
                # Preserve column names and mixed types. No held-out targets
                # are written, including when the user specified query rows.
                for part, frame in (("context", context), ("queries", query)):
                    frame.to_json(work / (part + ".json"), orient="split", index=False, double_precision=15)
                x = grid = np.empty(0)
                n_features = context.shape[1]
            else:
                x, grid = _design(context, query)
                n_features = x.shape[1]
            np.savez(work / "input.npz", x=x, y=y[:context_size], grid=grid, rows=rows, **extra)
        check_model_limits(model, "regression", cfg["device"], context_size, n_features, None)
        (work / "job.json").write_text(json.dumps(cfg), encoding="utf-8")
        progress = work / "progress"
        progress.touch()
        observed = 0
        def poll():
            nonlocal observed
            with progress.open("rb") as f:
                f.seek(max(0, progress.stat().st_size - 64))
                lines = f.read().split(b"\n")
            if len(lines) >= 2:
                last_complete = lines[-2].rstrip(b"\r")
                if last_complete.isdigit():
                    observed = int(last_complete)
            progress_callback(dict(type="running", model=model, completed=observed, total=total))

        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parent.resolve()), os.environ.get("PYTHONPATH", "")]),
                   HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if model in CATALOG_MODELS:
            env = _environment(cfg["device"], offline=True)
            env.update(PYTHONPATH=str(Path(__file__).parent.resolve()), PYTHONIOENCODING="utf-8")
        env.update(TEMP=str(work), TMP=str(work), TMPDIR=str(work), NUMEXPR_NUM_THREADS="1")
        if model in BOOSTERS:
            from .platform_support import estimator_env
            env = estimator_env(model, env)
        if exe != sys.executable:
            env.pop("PYTHONHOME", None)
            env.pop("VIRTUAL_ENV", None)
        try:
            with (work / "worker.log").open("wb") as log:
                code, _ = run_worker("_inference_worker", [folder], timeout_seconds - (monotonic() - start),
                                     log, env, python=exe, on_poll=poll if progress_callback else None)
        except subprocess.TimeoutExpired:
            if conformal:
                raise TimeoutError(f"Split conformal reached the {timeout_seconds:g} s limit. "
                                   "Increase the time limit or reduce the training size.") from None
            hint = "reduce B" if split is not None else "reduce repetitions or B"
            raise TimeoutError(f"TabCUQ reached the {timeout_seconds:g} s limit. Increase the time limit or {hint}.") from None
        if code:
            detail = (work / "worker.log").read_text(encoding="utf-8", errors="replace")
            label = "Split conformal" if conformal else "TabCUQ"
            reason = worker_failure(detail, f"{label} worker exited with code {code}.")
            # Metal can exit in native code with no useful device information.
            # Tag actual MPS worker failures so Auto can retry the same input on
            # CPU. Explicit choices, validation errors and timeouts stay final.
            if cfg["device"] == "mps" and device == "auto":
                reason = f"MPS backend exited with code {code}. {reason}"
            raise RuntimeError(reason)
        result = json.loads((work / "result.json").read_text(encoding="utf-8"))
        if "query_rows" in cfg:
            result["query_rows"] = cfg["query_rows"]
    if progress_callback:
        progress_callback(dict(type="finished", model=model, status="ok", completed=total, total=total))
    method = (dict(method="split_conformal", calibration_size=cfg["calibration_size"]) if conformal
              else dict(bootstrap=cfg["bootstrap"]))
    return dict(evaluation="inference", dataset=scenario, scenario=scenario, model=model, device=cfg["device"],
                context_size=context_size, repetitions=repetitions, seed=seed,
                seconds=monotonic() - start, **method, **result)
