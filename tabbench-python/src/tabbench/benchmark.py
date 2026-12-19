"""Evaluate models on the same reproducible, held-out rows."""

from contextlib import contextmanager
import json
from numbers import Integral, Real
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter, sleep

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss,
    mean_absolute_error, roc_auc_score,
)

from ._model_lock import using_models
from ._reuse import Reuse
from ._process import run_worker, run_with_fallback
from ._validation import (METRICS, MINIMIZE, REGRESSION_DISTRIBUTION, _ordered_holdout, _split, describe_split, fold_plan,
                          prepare_columns)
from .catalog_adapters import DIRECT, OPTIONAL, supports_task
from .distribution import (QUANTILE_MODELS, brier_rows, confidence_calibration, quantile_scores,
                           predictive_interval_coverage)
from .limits import check_model_limits
from .platform_support import OPTIONAL_CPU_MODELS, cpu_runtime
from ._stacking import CrossFit, STACK_IDS, TUNABLE, stack_groups, stack_output, validation_inputs


from ._finetune import TUNED

MODEL_IDS = ("tabicl", "tabdpt", "custom_tabdpt", "kumo", "custom_fm", "mlp", "tabm", "custom_mlp",
             "random_forest", "boosting", "xgboost", "catboost", "tree", "linear", "extra_trees", "kernel_svm", "knn",
             *DIRECT, *OPTIONAL, *TUNED)
SCORE_NAMES = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "log_loss", "rmse", "mae", "pearson_r2")
RAW_MODELS = {"custom_mlp", "custom_fm"}
SEMANTIC_MODELS = {"tabstar_v1_1", "sap_rpt_1_oss", "custom_tabstar_v1_1", "custom_sap_rpt_1_oss"}


def _design(x_train, x_test, column_sources=None):
    """Train-only median, modal reference coding and sample standard deviation."""
    frame = pd.concat([x_train, x_test], ignore_index=True)
    n_train = len(x_train)
    # Guard dense one-hot expansion against available memory. Stacking the
    # columns briefly requires two copies of the encoded table.
    available = psutil.virtual_memory().available
    bytes_per_column = len(frame) * np.dtype(float).itemsize
    columns = []
    for name, series in frame.items():
        before = len(columns)
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=float, na_value=np.nan, copy=True)
            observed = values[:n_train][np.isfinite(values[:n_train])]
            if len(observed) and np.ptp(observed) > 0:
                values[~np.isfinite(values)] = np.median(observed)
                columns.append(values)
        else:
            values = series.astype("string").fillna("")
            observed = values.iloc[:n_train]
            counts = observed[observed.str.strip().ne("")].value_counts()
            if len(counts) > 100:
                raise ValueError(f"{name} 有超过 100 个训练类别，请先移除标识符或高基数文本列。")
            # Unseen and missing values receive the modal reference category.
            levels = sorted(counts.index, key=lambda level: (-counts[level], level))
            columns.extend(values.eq(level).to_numpy(dtype=bool) for level in levels[1:])
        if 2 * bytes_per_column * len(columns) > available:
            raise ValueError("Not enough free memory to encode the data. Use fewer rows or features.")
        if column_sources is not None:
            column_sources.extend([name] * (len(columns) - before))
    if not columns:
        raise ValueError("训练集中没有取值变化的预测变量。")
    x = np.stack(columns, axis=1, dtype=float)
    del columns, frame
    train = x[:n_train]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=1)
    x -= mean
    x /= std
    if not np.isfinite(x).all():
        raise ValueError("特征缩放后出现非有限值，请检查数值单位。")
    return x[:n_train], x[n_train:]


def _write_model_inputs(work, x_train, x_test, y_train, task, models):
    """Write each selected adapter's prediction inputs using only training targets."""
    y = np.asarray(y_train, dtype=str if task == "classification" else float)
    if SEMANTIC_MODELS.intersection(models):
        for name, features in (("train", x_train), ("test", x_test)):
            features.to_json(work / f"catalog-{name}.json", orient="split", index=False, double_precision=15)
        np.save(work / "catalog-target.npy", y, allow_pickle=False)
    design_error = n_features = None
    if any(model not in SEMANTIC_MODELS and model != "custom_mlp" for model in models):
        try:
            train, test = _design(x_train, x_test)
            n_features = train.shape[1]
            np.savez(work / "data.npz", train=train, y=y, test=test)
            del train, test
        except ValueError as exc:
            design_error = str(exc)
    raw_numeric = all(pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t)
                      for t in x_train.dtypes)
    if RAW_MODELS.intersection(models) and raw_numeric:
        names = np.asarray(x_train.columns, dtype=str)
        test = x_test.to_numpy(dtype=float, na_value=np.nan)
        if "custom_mlp" in models:
            np.savez(work / "raw-test.npz", columns=names, test=test)
        if "custom_fm" in models:
            np.savez(work / "raw-fm.npz", columns=names, train=x_train.to_numpy(dtype=float, na_value=np.nan),
                     y=y, test=test)
    return design_error, raw_numeric, n_features


def _prediction_values(result, task, n_test, labels):
    predicted = np.asarray(result["predictions"])
    if predicted.shape != (n_test,):
        raise ValueError("模型返回的预测行数与测试集不一致。")
    if task == "regression":
        predicted = predicted.astype(float)
        if not np.isfinite(predicted).all():
            raise ValueError("回归预测包含缺失值或无穷值。")
        return predicted, None
    if not np.isin(predicted, labels).all():
        raise ValueError("模型返回了未在训练集中出现的类别。")
    if result.get("probabilities") is None:
        return predicted, None
    classes = list(result["classes"])
    if len(classes) != len(labels) or set(classes) != set(labels):
        raise ValueError("模型概率列与训练类别不匹配。")
    probabilities = np.asarray(result["probabilities"], dtype=float)
    if (probabilities.shape != (n_test, len(labels)) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-5, atol=1e-7)):
        raise ValueError("类别概率无效。")
    probabilities = probabilities[:, [classes.index(label) for label in labels]]
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return predicted, probabilities


def _pearson_r2(actual, predicted):
    """Squared Pearson correlation for one held-out fold, undefined for constants."""
    def centered_unit(values):
        a = np.asarray(values, dtype=float)
        if a.size < 2 or not np.isfinite(a).all() or np.all(a == a[0]):
            return None
        # Remove a large common offset before centering. Rescale before taking
        # a norm so very small or very large units do not change the result.
        with np.errstate(over="ignore"):
            delta = a - a[0]
        if not np.isfinite(delta).all():
            delta = a / np.max(np.abs(a))
        delta /= np.max(np.abs(delta))
        delta -= delta.mean()
        length = np.linalg.norm(delta)
        return delta / length if length else None

    y, p = centered_unit(actual), centered_unit(predicted)
    if y is None or p is None:
        return np.nan
    # The dot product of unit vectors can exceed one by a rounding error.
    return min(1.0, float(y @ p) ** 2)


def _score_result(actual, result, task, labels=None, vocabulary=None):
    actual = np.asarray(actual)
    if labels is None and task == "classification":
        labels = np.unique(result["classes"] if result.get("classes") is not None else actual)
    predicted, probabilities = _prediction_values(result, task, len(actual), labels)
    if task == "regression":
        scores = dict(rmse=float(np.sqrt(np.mean((actual - predicted) ** 2))),
                      mae=mean_absolute_error(actual, predicted),
                      pearson_r2=_pearson_r2(actual, predicted))
        return predicted, scores, None
    observed = np.unique(actual)
    correct = actual == predicted
    recall = np.mean([correct[actual == label].mean() for label in observed])
    scores = dict(accuracy=accuracy_score(actual, predicted), balanced_accuracy=float(recall),
                  macro_f1=f1_score(actual, predicted, average="macro", zero_division=0))
    if probabilities is None:
        return predicted, scores, None
    # A later time period or unseen group can introduce a class missing in training.
    # Align only after fitting, assigning no predicted mass to unseen labels.
    if vocabulary is not None and len(vocabulary) > len(labels):
        padded = np.zeros((len(actual), len(vocabulary)))
        padded[:, np.searchsorted(vocabulary, labels)] = probabilities
        labels, probabilities = vocabulary, padded
    scores["log_loss"] = log_loss(actual, probabilities, labels=labels)
    scores["roc_auc"] = np.nan
    if len(observed) == len(labels):
        scores["roc_auc"] = (roc_auc_score(actual, probabilities[:, 1]) if len(labels) == 2 else
                             roc_auc_score(actual, probabilities, labels=labels, multi_class="ovr", average="macro"))
    return predicted, scores, dict(classes=labels.tolist(), values=probabilities.tolist())


def _best_on_metric(candidates, metric):
    if metric not in candidates:
        return None
    values = candidates.set_index("model")[metric].dropna()
    if values.empty:
        return None
    minimize = metric in MINIMIZE
    best = float(values.min() if minimize else values.max())
    tied = values.index[np.isclose(values, best, rtol=1e-12, atol=1e-12)].tolist()
    return dict(model=tied[0], metric=metric, value=best,
                direction="min" if minimize else "max", tied_models=tied)


def _run_model(work, job, timeout):
    def attempt(device, budget):
        return _run_model_once(work, dict(job, device=device), budget)
    return run_with_fallback(job.get("device", "auto"), timeout, attempt)


def _run_model_once(work, job, timeout):
    model = job["model"]
    (work / f"{model}.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    env = os.environ.copy()
    # Also works from a source checkout or an R library with a vendored engine.
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    # Own nested libraries' temporary data, including after a hard timeout.
    env.update(TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    python = cpu_runtime(model) if model in OPTIONAL_CPU_MODELS else None
    if python:
        from .platform_support import estimator_env
        env = estimator_env(model, env)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env.pop("PYTHONHOME", None)
        env.pop("VIRTUAL_ENV", None)
    code, output = run_worker("tabbench._worker", [str(work), model], timeout, None, env, python=python)
    detail = (output or b"")[-3000:].decode("utf-8", errors="replace").strip()
    if code:
        raise RuntimeError(detail or f"Worker exited with code {code}")
    result = json.loads((work / f"{model}-result.json").read_text(encoding="utf-8"))
    if "error" in result:
        raise RuntimeError("\n".join(filter(None, (result["error"], detail))))
    if (work / f"{model}-quantiles.npy").is_file():
        result["quantiles"] = np.load(work / f"{model}-quantiles.npy", allow_pickle=False)
    return result


@contextmanager
def _scratch(prefix="tabbench-eval-"):
    folder = tempfile.TemporaryDirectory(prefix=prefix)
    try:
        yield Path(folder.name)
    finally:
        # Windows filesystem filters can briefly retain a ZIP/NPY file after
        # the entire model job has exited. Retry the same owned directory.
        for attempt in range(9):
            try:
                folder.cleanup()
                break
            except PermissionError as exc:
                if os.name != "nt" or exc.winerror not in (5, 32, 33) or attempt == 8:
                    raise
                sleep(min(0.02 * 2 ** attempt, 0.5))


def _combine(task, predictions, probabilities):
    if task == "classification":
        members = list(probabilities)
        # Both IDs fit the same logistic classifier. Keep both individual
        # results, but count its vote only once when both fits succeeded.
        if "linear" in probabilities and "logistic_ridge" in probabilities:
            members.remove("logistic_ridge")
    else:
        members = [frame.model.iloc[0] for frame in predictions]
    if len(members) < 2:
        raise ValueError("Ensembling requires at least two successful models with compatible predictions.")
    if task == "classification":
        # _score_result has already aligned each set of columns to the same sorted vocabulary.
        labels = probabilities[members[0]]["classes"]
        values = np.mean([probabilities[m]["values"] for m in members], axis=0)
        return dict(classes=labels, predictions=np.asarray(labels)[values.argmax(axis=1)].tolist(),
                    probabilities=values, device="cpu", members=members)
    return dict(predictions=np.mean([f.predicted.to_numpy() for f in predictions], axis=0),
                device="cpu", members=members)


def _reference_predictions(y, train, test, task):
    """Constants are estimated on training rows. No reference enters the model ranking."""
    if task == "classification":
        classes, counts = np.unique(y[train], return_counts=True)
        return {"accuracy": float(np.mean(y[test] == classes[counts.argmax()]))}
    actual = y[test]
    mean = float(np.mean(y[train]))
    median = float(np.median(y[train]))
    return {"rmse": float(np.sqrt(np.mean((actual - mean)**2))),
            "mae": float(np.mean(np.abs(actual - median)))}


def _reference_summary(folds):
    # Follow the unweighted, complete-fold convention used for candidates.
    result = {}
    for metric in folds[0]["baseline"]:
        values = [item["baseline"][metric] for item in folds]
        if all(value is not None and np.isfinite(value) for value in values):
            result[metric] = float(np.mean(values))
    return result


@using_models
def run_benchmark(data, target, task, models=("linear", "tree", "knn"), train_fraction=0.75, seed=42,
                  *, split_mode="random", split_column=None, tail="high", timeout_seconds=120,
                  device="auto", model_options=None, tune=False, ensemble=False, progress_callback=None,
                  evaluation="performance", column_roles=None, primary_metric=None, n_splits=5, cutoff=None,
                  stacking=False, previous_result=None):
    """Evaluate selected models and return scores, predictions, and one-based source row IDs.

    Pass previous_result from an earlier run and the complete desired model
    list to reuse matching successful predictions. Omitting it forces a fresh
    evaluation. Changed inputs are fitted again. No estimator is retained.
    Non-feature roles (id, group, time, ignore) are excluded from model inputs.
    For classification, linear and logistic_ridge share one ensemble vote.
    For ordered extrapolation, a cutoff denotes the inclusive edge of the test
    set. Rolling evaluation always expands into later periods. Repeated, kfold,
    group_kfold and rolling return per-fold scores and row IDs under folds.
    Top-level row IDs describe the first fold. Fold predictions carry a fold ID.
    Each metric is an unweighted fold mean, with its sample standard deviation.
    For regression, pearson_r2 is squared Pearson correlation on each test
    fold (0 to 1, undefined for constant values). It ignores shifts, scale
    and direction. Check RMSE or MAE to assess the size of errors.
    The baseline contains training-mean RMSE, training-median MAE, or
    training-majority accuracy, evaluated on the same held-out rows.
    Only complete, comparable runs are ranked. A tie counts as a win for each
    tied model. Set tune="auto" to select tree depth on a nested validation
    split. Set stacking="auto" to fit distinct eligible scopes or pass a list
    of "traditional", "foundation" and "all". Each meta-learner uses only
    held-out predictions within the training fold, with shared member fits.
    """
    started = perf_counter()
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or target not in data:
        raise ValueError("请选择数据中存在的目标列，所有列名必须唯一。")
    if task not in ("classification", "regression"):
        raise ValueError("请选择分类或回归任务。")
    if evaluation not in ("performance", "prediction", "distribution"):
        raise ValueError("evaluation must be performance, prediction or distribution.")
    features, roles, split_column, split_values, cutoff = prepare_columns(
        data, target, column_roles, split_mode, split_column, cutoff)
    if not isinstance(timeout_seconds, Real) or isinstance(timeout_seconds, bool) or not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("每个模型的时限必须为大于 0 的有限秒数。")
    device = "cuda" if device == "gpu" else device
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("设备必须是 auto、cpu、cuda 或 mps。")
    if device == "mps":
        from ._runtime import _device_id
        _device_id(device)
    if not isinstance(seed, Integral) or not 0 <= seed <= 2147483647:
        raise ValueError("随机种子应为 0 至 2147483647 的整数。")
    if not 0 < train_fraction < 1:
        raise ValueError("训练比例必须位于 0 和 1 之间。")
    models = [models] if isinstance(models, str) else list(dict.fromkeys(models))
    if not models or any(m not in MODEL_IDS for m in models):
        raise ValueError("请至少选择一种支持的模型。")
    if not (isinstance(tune, bool) or tune == "auto") or not isinstance(ensemble, bool):
        raise ValueError("tune must be boolean or 'auto', and ensemble must be boolean.")
    if ensemble and len(models) < 2:
        raise ValueError("Ensembling requires at least two selected models.")
    if not TUNABLE.intersection(models):
        tune = False
    options = {} if model_options is None else model_options
    if not isinstance(options, dict) or any(k not in MODEL_IDS or not isinstance(v, dict) for k,v in options.items()):
        raise ValueError("model_options 必须按模型 ID 提供选项。")
    groups = stack_groups(stacking, models, task, options)
    series = data[target]
    present = series.notna() & series.astype("string").str.strip().ne("").fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        present &= np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))
    if split_values is not None:
        present &= split_values.notna()
    row_ids = np.flatnonzero(present.to_numpy(dtype=bool)) + 1
    if len(row_ids) < 4:
        raise ValueError("至少需要四条目标值完整的记录。")
    y = series.iloc[row_ids - 1]
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("回归目标必须是有限的数值。")
    else:
        y = y.astype(str).to_numpy()
    vocabulary = np.unique(y) if task == "classification" else None
    if vocabulary is not None and not 2 <= len(vocabulary) <= 50:
        raise ValueError("Classification requires 2–50 classes.")
    x = data[features].iloc[row_ids - 1]
    values = split_values.iloc[row_ids - 1].to_numpy() if split_values is not None else None
    plan = list(fold_plan(y, task, split_mode, train_fraction, int(seed), n_splits, values, tail, cutoff))
    for fold, (train, test) in enumerate(plan, 1):
        # Enforce the holdout boundary before any fit, cache lookup or scoring.
        if np.intersect1d(train, test, assume_unique=True).size:
            raise ValueError(f"Split {fold}: training and test rows overlap.")
        if len(train) < 2 or not len(test):
            raise ValueError(f"Split {fold} requires at least two training rows and one test row.")
        if task == "classification" and len(np.unique(y[train])) < 2:
            raise ValueError(f"Split {fold} has only one training class. Choose a different training range.")

    # A new class appearing only after the cutoff must not change the tuning objective.
    distribution_metric = "brier" if task == "classification" else "crps"
    default = "rmse"
    if task == "classification":
        default = "roc_auc" if len(np.unique(y[plan[0][0]])) == 2 else "log_loss"
    primary = primary_metric if primary_metric is not None else (
        distribution_metric if evaluation == "distribution" else default)
    distribution_metrics = ("brier",) if task == "classification" else REGRESSION_DISTRIBUTION
    if (primary not in METRICS[task] or (evaluation == "distribution" and primary not in distribution_metrics)
            or (evaluation == "prediction" and primary in distribution_metrics)):
        raise ValueError("Select a primary metric available for this task and evaluation type.")
    if primary in distribution_metrics:
        distribution_metric = primary
    folds, records, predictions, probabilities = [], [], [], {}
    coverage = {}
    stacking_models = list(dict.fromkeys(m for group in groups.values() if len(group) >= 2 for m in group))
    total = (len(models) + int(ensemble) + len(stacking_models) + len(groups)) * len(plan)
    job_defaults = dict(task=task, target_name=str(target), seed=int(seed), device=device,
                        tune=tune, primary_metric=primary)
    if progress_callback:
        progress_callback(dict(type="preparing", completed=0, total=total))
    config = dict(target=target, features=features, roles=roles, mode=split_mode, column=split_column,
                  cutoff=str(cutoff), tail=tail, fraction=float(train_fraction), evaluation=evaluation,
                  timeout=float(timeout_seconds))
    # The reporting metric is shared. For automatic tuning, the first training
    # fold can include later folds' test labels, including entirely new classes.
    # Derive each tuning objective solely from that fold's training vocabulary.
    tuning_metrics = [primary] * len(plan)
    if tune and task == "classification" and primary_metric is None and evaluation != "distribution":
        tuning_metrics = ["roc_auc" if len(np.unique(y[fit])) == 2 else "log_loss" for fit, _ in plan]
        if len(set(tuning_metrics)) > 1:
            config["tuning_metrics"] = tuning_metrics
    reuse = Reuse(data, plan, row_ids, models, options, job_defaults, config, previous_result, started)
    reuse.check_requested(ensemble, stacking_models)
    for fold, (train, test) in enumerate(plan, 1):
        split = describe_split(split_mode, split_column, values, train, test, tail, cutoff)
        if task == "classification" and split_mode in ("random", "repeated"):
            untested = np.setdiff1d(vocabulary, y[test])
            if len(untested):
                split["training_only_classes"] = untested.tolist()
        scores, outputs, proba, intervals, layers = _evaluate_fold(
            x, y, row_ids, train, test, vocabulary, models,
            dict(job_defaults, primary_metric=tuning_metrics[fold - 1]), options, split_mode=split_mode,
            values=values, tail=tail, ensemble=ensemble, evaluation=evaluation, timeout_seconds=timeout_seconds,
            progress_callback=progress_callback, fold=fold, total=total, groups=groups, stacking_models=stacking_models, reuse=reuse)
        records.extend(scores)
        predictions.extend(outputs)
        for model, group in proba.items():
            entry = probabilities.setdefault(model, dict(classes=group["classes"], values=[]))
            entry["values"].extend(group["values"])
        for model, interval_rows in intervals.items():
            coverage.setdefault(model, []).append(interval_rows)
        # Keep the nested records portable to both R/jsonlite and Flask.
        portable = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in scores]
        folds.append(dict(fold=fold, seed=int(seed), train_rows=row_ids[train].tolist(), test_rows=row_ids[test].tolist(),
                          split=split, scores=portable, stacking=layers,
                          class_labels=np.unique(y[train]).tolist() if task == "classification" else [],
                          baseline=_reference_predictions(y, train, test, task)))

    score_frame = _summarize(pd.DataFrame(records), primary, len(plan))
    eligible = score_frame[score_frame.status == "ok"]
    prediction_frame = (pd.concat(predictions, ignore_index=True) if predictions else
                        pd.DataFrame(columns=["model", "row_id", "actual", "predicted", "fold"]))
    # Uploaded samples retain source positions for the prediction export.
    # Internal fold indices still refer to positions within the sampled table.
    source = data.index
    if (not prediction_frame.empty and source.name == "__tabbench_source__"
            and pd.api.types.is_integer_dtype(source.dtype) and source.is_unique
            and not source.hasnans and source.min() >= 0):
        prediction_frame["row_id"] = source.to_numpy()[prediction_frame.row_id.to_numpy() - 1] + 1
    calibration = {}
    if task == "classification" and evaluation != "prediction":
        for model, group in probabilities.items():
            actual = prediction_frame.loc[prediction_frame.model == model, "actual"]
            calibration[model] = confidence_calibration(actual, group["values"], group["classes"])
    intervals = _pool_coverage(coverage)
    for model, (cal, cov) in reuse.legacy_extra.items():
        if cal is not None:
            calibration[model] = cal
        if cov is not None:
            intervals[model] = cov
    # Keep the historical prediction-view default when no primary metric was specified.
    point_metric = "accuracy" if task == "classification" else "rmse"
    if primary_metric is not None and primary_metric not in distribution_metrics:
        point_metric = primary_metric
    return dict(scores=score_frame, predictions=prediction_frame, column_roles=roles, feature_columns=features,
                train_rows=folds[0]["train_rows"], test_rows=folds[0]["test_rows"], folds=folds, n_splits=len(plan),
                task=task, evaluation=evaluation, target=target, seed=int(seed), train_fraction=train_fraction,
                stacking=list(groups), tune=tune,
                split=folds[0]["split"], device=device, timeout_seconds=float(timeout_seconds),
                probabilities=probabilities, calibration=calibration, interval_coverage=intervals,
                reuse_state=reuse.parts, reuse=reuse.summary(),
                primary_metric=primary, recommendation=_best_on_metric(eligible, primary),
                baseline=_reference_summary(folds),
                recommendations=dict(point=_best_on_metric(eligible, point_metric),
                                     distribution=_best_on_metric(eligible, distribution_metric)),
                dropped_rows=(np.flatnonzero(~present.to_numpy(dtype=bool)) + 1).tolist(),
                omitted_rows=len(data) - len(y))


def _pool_coverage(coverage):
    pooled = {}
    for model, groups in coverage.items():
        results = []
        for rows in zip(*groups):
            weights = [row["count"] for row in rows]
            means = {key: float(np.average([row[key] for row in rows], weights=weights))
                     for key in ("coverage", "mean_width")}
            results.append(dict(nominal=rows[0]["nominal"], count=sum(weights), **means))
        pooled[model] = results
    return pooled


def _summarize(records, primary, n_folds):
    """Do not reward a model for skipping hard folds or changing ensemble members."""
    summaries = []
    metrics = [name for name in (*SCORE_NAMES, "brier", *REGRESSION_DISTRIBUTION) if name in records]
    for model, rows in records.groupby("model", sort=False):
        summary = rows.iloc[0].drop("fold").to_dict()
        complete = rows.status.eq("ok")
        summary.update(successful_folds=int(complete.sum()), n_folds=n_folds,
                       seconds=float(rows.seconds.sum()), message=" ".join(dict.fromkeys(rows.message)).strip())
        if "reused" in rows:
            summary.update(reused=bool(rows.reused.all()), reused_folds=int(rows.reused.sum()))
        if not complete.all():
            summary["status"] = rows.loc[~complete, "status"].iloc[0]
        if model in ("ensemble", *STACK_IDS) and "members" in rows and rows.members.nunique() > 1:
            summary.update(status="error", message="Ensemble members changed across folds.")
        if model in STACK_IDS and n_folds > 1:
            summary.update(stack_weights=None, oof_rows=int(rows.oof_rows.sum()) if "oof_rows" in rows else None,
                           meta_loss=rows.meta_loss.mean(skipna=False) if "meta_loss" in rows else None)
        if "tuned_depth" in rows and rows.tuned_depth.notna().any():
            summary.update(tuned_depth=int(rows.tuned_depth.mode().iloc[0]),
                           validation_score=float(rows.validation_score.mean()))
        for name in metrics:
            summary[name] = rows[name].mean(skipna=False)
            summary[name + "_std"] = rows[name].std(skipna=False) if n_folds > 1 else np.nan
        summaries.append(summary)
    return _rank_summaries(pd.DataFrame(summaries), records, primary)


def _rank_summaries(out, records, primary):
    valid = out.status.eq("ok") & out[primary].notna()
    minimize = primary in MINIMIZE
    # Keep numerical ties consistent with recommendations and the result table.
    out["rank"] = np.nan
    group = None
    for position, (index, value) in enumerate(
            out.loc[valid, primary].sort_values(ascending=minimize, kind="stable").items(), 1):
        if group is None or not np.isclose(value, group, rtol=1e-12, atol=1e-12):
            rank, group = position, value
        out.at[index, "rank"] = rank
    out["win_rate"] = np.nan
    if valid.any():
        paired = records[records.model.isin(out.loc[valid, "model"])].pivot(
            index="fold", columns="model", values=primary)
        best = paired.min(axis=1) if minimize else paired.max(axis=1)
        wins = np.isclose(paired.to_numpy(), best.to_numpy()[:, None], rtol=1e-12, atol=1e-12)
        out["win_rate"] = out.model.map(dict(zip(paired.columns, wins.mean(axis=0))))
    return out


def _evaluate_fold(x, y, row_ids, train, test, vocabulary, models, job_defaults, options, *,
                   split_mode, values, tail, ensemble, evaluation, timeout_seconds, progress_callback, fold, total,
                   groups, stacking_models, reuse):
    actual = y[test]
    task = job_defaults["task"]
    base_steps = models + (["ensemble"] if ensemble else [])
    steps = base_steps + ["oof:" + m for m in stacking_models] + list(groups)
    train_labels = np.unique(y[train]) if vocabulary is not None else None
    offset = (fold - 1) * len(steps)
    scores, predictions, probabilities = [], [], {}
    interval_coverage = {}
    include_distribution = evaluation != "prediction"
    require_distribution = evaluation == "distribution"
    distribution_metrics = ("brier",) if task == "classification" else REGRESSION_DISTRIBUTION
    member_quantiles = []
    # Only predictions and job parameters cross the boundary into stacking.
    # Test targets, scores and rankings do not participate in layer fitting.
    jobs, base_values, errors, layers, seconds = {}, {}, {}, {}, {}
    crossfit, plan_error = None, None
    train_values = values[train] if values is not None else None
    with _scratch() as work:
        design_error, raw_numeric, n_features = _write_model_inputs(
            work, x.iloc[train], x.iloc[test], y[train], task, models)
        tune_error = None
        if job_defaults["tune"]:
            tune_error = validation_inputs(work, x.iloc[train], y[train], task, job_defaults["seed"],
                                           split_mode, tail, train_values)
        for index, key in enumerate(steps):
            is_oof = key.startswith("oof:")
            model = key[4:] if is_oof else key
            is_stack = model in groups
            aggregate = model == "ensemble" or is_stack
            event = dict(total=total, model=model, fold=fold, phase="crossfit" if is_oof else "evaluate")
            cached = None if aggregate else reuse.take(model, fold, "oof" if is_oof else "base")
            if cached and cached[0].get("legacy") and (ensemble or model in stacking_models):
                if model in reuse.required:
                    raise ValueError("组合所需的数据不完整。请关闭堆叠和等权集成，或取消复用。 / "
                                     "Missing combination inputs. Disable stacking and averaging or rerun without reuse.")
                cached = None
            if not cached and not aggregate and not is_oof and model in reuse.required:
                raise ValueError("缓存不可用，请取消复用后重新评估。 / Saved predictions unavailable. Turn off reuse to rerun.")
            if progress_callback:
                progress_callback(dict(type="running", completed=offset + index, reused=bool(cached), **event))
            start = perf_counter()
            if is_oof:
                if crossfit is None and plan_error is None:
                    try:
                        crossfit = CrossFit(work / "oof", x.iloc[train], y[train], task, job_defaults["seed"],
                                            split_mode, tail, train_values, stacking_models, job_defaults["tune"])
                    except Exception as exc:
                        plan_error = str(exc)
                if model in jobs and crossfit is not None:
                    try:
                        if cached:
                            values = cached[0]["oof"]
                            if values.shape != (len(crossfit.y),) or not np.isfinite(values).all():
                                raise ValueError("Invalid held-out training predictions.")
                            crossfit.features[model] = values
                        else:
                            crossfit.add(jobs[model], float(timeout_seconds))
                        reuse.remember(model, fold, {"oof": crossfit.features[model]},
                                       cached[1] if cached else perf_counter() - start, bool(cached), "oof")
                    except subprocess.TimeoutExpired:
                        errors[model] = f"Out-of-fold fitting exceeded {timeout_seconds:g} seconds."
                    except Exception as exc:
                        errors[model] = str(exc)
                seconds[model] = seconds.get(model, 0) + (cached[1] if cached else perf_counter() - start)
                if progress_callback:
                    status = "ok" if crossfit is not None and model in crossfit.features else "skipped"
                    progress_callback(dict(type="finished", completed=offset + index + 1, status=status,
                                           reused=bool(cached) and status == "ok", **event))
                continue
            if cached and cached[0].get("legacy"):
                previous = cached[0]["legacy"]
                score = dict(previous["score"], reused=True)
                frame = pd.DataFrame(previous["rows"])
                frame["row_id"] = row_ids[test]  # sample offsets are restored after pooling
                predictions.append(frame)
                reuse.legacy_extra[model] = (previous.get("calibration"), previous.get("coverage"))
                reuse.remember(model, fold, cached[0], cached[1], True)
                seconds[model] = cached[1]
                scores.append(score)
                if progress_callback:
                    progress_callback(dict(type="finished", completed=offset + index + 1, status="ok",
                                           reused=True, **event))
                continue
            score = dict(fold=fold, model=model, status="ok", n_train=len(train), n_test=len(actual), reused=False,
                         **dict.fromkeys(SCORE_NAMES, np.nan), device=None, message="",
                         fit_mode=("stacking" if is_stack else "aggregation" if aggregate else
                                   "pretrained" if model in RAW_MODELS else "train_split"))
            if include_distribution:
                score.update(dict.fromkeys(distribution_metrics, np.nan))
            try:
                if is_stack:
                    if plan_error:
                        raise ValueError(plan_error)
                    if crossfit is None or len(groups[model]) < 2:
                        raise ValueError("Stacking requires two distinct models in the selected group.")
                    layer = crossfit.fit(groups[model], errors)
                    result = stack_output(task, base_values, layer, train_labels, include_distribution)
                    if layer["excluded"]:
                        result["message"] = "Excluded from stacking: " + ", ".join(layer["excluded"])
                    layers[model] = layer
                    score.update(objective=layer["objective"], oof_rows=layer["n_rows"], meta_loss=layer["loss"],
                                 stack_weights=json.dumps(dict(zip(layer["members"], layer["weights"]))))
                elif model == "ensemble":
                    result = _combine(task, predictions, probabilities)
                else:
                    if not supports_task(model, task):
                        raise NotImplementedError(f"{model} does not support {task}.")
                    check_model_limits(model, task, job_defaults["device"], len(train), n_features,
                                       len(train_labels) if train_labels is not None else None)
                    if (require_distribution and task == "regression"
                            and model not in QUANTILE_MODELS and model not in stacking_models):
                        raise NotImplementedError("This adapter provides point predictions only. CRPS requires predictive quantiles.")
                    if model == "custom_mlp" and not raw_numeric:
                        raise ValueError("The portable model expects named raw numeric predictors only.")
                    if model not in RAW_MODELS | SEMANTIC_MODELS and design_error:
                        raise ValueError(design_error)
                    settings = dict(options.get(model, {}))
                    if settings.get("weights_path") is not None:
                        settings["weights_path"] = os.fspath(settings["weights_path"])
                    job = dict(job_defaults, model=model, options=settings, tune_error=tune_error,
                               design_error=design_error, distribution=include_distribution and
                               (task == "regression" and model in QUANTILE_MODELS or task == "classification" and require_distribution))
                    result = cached[0] if cached else _run_model(work, job, float(timeout_seconds))
                    if model in stacking_models:
                        point, prob = _prediction_values(result, task, len(test), train_labels)
                        if task == "classification" and prob is None:
                            errors[model] = "This model does not provide class probabilities."
                        else:
                            jobs[model] = job
                            base_values[model] = prob if task == "classification" else point
                predicted, metrics, proba = _score_result(
                    actual, result, task, vocabulary if model == "ensemble" else train_labels, vocabulary)
                row_scores = {}
                if include_distribution and task == "classification":
                    if proba is not None:
                        losses = brier_rows(actual, proba["values"], proba["classes"])
                        metrics["brier"] = float(np.mean(losses))
                        row_scores["brier"] = losses
                    elif require_distribution:
                        raise NotImplementedError("Brier score requires class probabilities.")
                elif include_distribution:
                    grid = result.get("quantiles")
                    if model == "ensemble" and len(member_quantiles) == len(result["members"]):
                        grid = np.mean(member_quantiles, axis=0)
                    if grid is not None:
                        distribution, row_scores, ordered = quantile_scores(actual, grid)
                        metrics.update(distribution)
                        for level in (10, 50, 90):
                            row_scores[f"quantile_p{level}"] = ordered[:, level * 2 - 1].copy()
                        interval_coverage[model] = predictive_interval_coverage(actual, ordered)
                        if ensemble and not aggregate:
                            member_quantiles.append(ordered)
                    elif require_distribution and model not in stacking_models:
                        raise NotImplementedError("CRPS requires predictive quantiles.")
                if proba is not None:
                    probabilities[model] = proba
                score.update(metrics, device=result["device"], message=result.get("message", ""))
                for name in ("tuned_depth", "validation_metric", "validation_score"):
                    if name in result:
                        score[name] = result[name]
                if aggregate:
                    score["members"] = ", ".join(result["members"])
                predictions.append(pd.DataFrame(dict(model=model, row_id=row_ids[test], actual=actual,
                                                      predicted=predicted, fold=fold, **row_scores)))
            except NotImplementedError as exc:
                score.update(status="unsupported", message=str(exc))
            except subprocess.TimeoutExpired:
                score.update(status="timeout", message=f"已达到 {timeout_seconds:g} 秒时限并终止该模型进程。")
            except Exception as exc:
                score.update(status="error", message=str(exc))
            if score["status"] != "ok":
                errors[model] = score["message"]
            score["seconds"] = cached[1] if cached else perf_counter() - start
            if not aggregate and score["status"] == "ok":
                score["reused"] = bool(cached)
                reuse.remember(model, fold, result, score["seconds"], bool(cached))
            if aggregate and score["status"] == "ok":
                # Report a standalone cost for each stack, not just the final optimization.
                score["seconds"] += sum(seconds[m] for m in result["members"])
            seconds[model] = score["seconds"]
            scores.append(score)
            if progress_callback:
                progress_callback(dict(type="finished", completed=offset + index + 1, status=score["status"],
                                       reused=score["reused"], **event))
    return scores, predictions, probabilities, interval_coverage, layers
