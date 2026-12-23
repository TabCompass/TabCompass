"""Fit on an uploaded training table and predict every row in a separate table."""

import json
from numbers import Integral, Real
import os
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from ._model_lock import using_models
from .benchmark import (MODEL_IDS, RAW_MODELS, SEMANTIC_MODELS, _prediction_values,
                        _run_model, _scratch, _write_model_inputs)
from .catalog_adapters import supports_task
from .limits import check_model_limits
from ._stacking import STACK_IDS, TUNABLE, stack_output
from ._prediction_outputs import PredictionOutputs
from .distribution import QUANTILE_MODELS


class PredictionInputError(ValueError):
    def __init__(self, english, chinese):
        super().__init__(english)
        self.chinese = chinese


def make_recipe(result, model, fold=1, model_options=None):
    """Capture one successful evaluation fit's settings for full-data refitting.

    Pass the original model_options to retain local custom checkpoint references.
    The returned settings retain the fitted stacking layer where applicable.
    No fitted base model object or training rows are stored.
    """
    if isinstance(fold, bool) or not isinstance(fold, Integral) or fold < 1:
        raise ValueError("Choose a valid evaluation fold.")
    folds = result.get("folds") or [dict(fold=1, scores=result["scores"])]
    selected = next((item for item in folds if item["fold"] == fold), None)
    if not selected:
        raise ValueError("The requested evaluation fold is missing.")
    scores = selected["scores"]
    if isinstance(scores, pd.DataFrame):
        scores = scores.to_dict(orient="records")
    valid = {row["model"]: row for row in scores if row["status"] == "ok"}
    if model not in valid:
        raise ValueError("Select a model with a successful fit in this fold.")
    members = valid[model]["members"] if model in ("ensemble", *STACK_IDS) else [model]
    if isinstance(members, str):
        members = [name.strip() for name in members.split(",")]
    if not members or any(name not in valid or name not in MODEL_IDS for name in members):
        raise ValueError("This fold does not contain all required models.")
    options = {}
    for name in members:
        settings = dict((model_options or {}).get(name, {}))
        if settings.get("weights_path") is not None:
            settings["weights_path"] = os.fspath(settings["weights_path"])
        depth = valid[name].get("tuned_depth")
        if name in TUNABLE and pd.notna(depth):
            settings["depth"] = int(depth)
        if settings:
            options[name] = settings
    recipe = dict(model=model, models=list(members), fold=int(fold), model_options=options,
                  target=result["target"], task=result["task"], column_roles=result.get("column_roles") or {},
                  feature_columns=result.get("feature_columns"), device=result.get("device", "auto"),
                  seed=int(selected.get("seed", result["seed"])), timeout_seconds=float(result.get("timeout_seconds", 120)))
    if model in STACK_IDS:
        layer = (selected.get("stacking") or {}).get(model)
        if not layer or layer["members"] != recipe["models"]:
            raise ValueError("The saved stacking weights do not match this fold's members.")
        recipe["stacking"] = {key: layer[key] for key in ("members", "weights", "intercepts", "objective")}
        if "min_weight" in layer:
            recipe["stacking"]["min_weight"] = layer["min_weight"]
    return json.loads(json.dumps(recipe, allow_nan=False))


def _inputs(train, test, target, task, column_roles=None, feature_columns=None):
    for frame in (train, test):
        if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or
                any(not isinstance(c, str) or not c.strip() for c in frame)):
            raise PredictionInputError("Use tables with unique, nonempty column names.",
                                       "训练集和测试集均须有非空且唯一的列名。")
    if len(train) < 2 or len(test) < 1 or len(train.columns) < 2 or len(test.columns) < 1:
        raise PredictionInputError("Use at least two training rows and one test row with at least one feature.",
                                   "训练集至少需要两行，测试集至少需要一行，两张表均须包含至少一个特征。")
    if target not in train or task not in ("regression", "classification"):
        raise PredictionInputError("Choose a training target and a classification or regression task.",
                                   "请选择训练集中的目标列及分类或回归任务。")
    roles = {} if column_roles is None else column_roles
    if not isinstance(roles, dict) or any(
            name not in train or role not in ("target", "feature", "ignore", "id", "time", "group")
            or role == "target" and name != target for name, role in roles.items()):
        raise PredictionInputError("Check column names and roles.", "请检查列名和列角色。")
    features = [c for c in train if c != target and roles.get(c, "feature") == "feature"]
    if feature_columns is not None:
        if (not isinstance(feature_columns, list) or len(set(feature_columns)) != len(feature_columns)
                or not set(feature_columns).issubset(features)):
            raise PredictionInputError("The training table must contain the experiment features.",
                                       "训练集须包含实验中使用的全部特征。")
        features = feature_columns
    if not features:
        raise PredictionInputError("Choose at least one feature.", "请至少保留一个特征。")
    missing = [c for c in features if c not in test]
    if missing:
        names = ", ".join(missing)
        raise PredictionInputError("Test set is missing training features: " + names, "测试集缺少训练特征列：" + names)
    series = train[target]
    keep = series.notna() & series.astype("string").str.strip().ne("").fillna(False)
    if keep.sum() < 2:
        raise PredictionInputError("At least two training rows need an observed target.", "至少两条训练记录须有目标值。")
    y = series[keep]
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(y).all():
            raise PredictionInputError("Regression training targets must be finite numbers.", "回归训练目标值必须是有限数值。")
    else:
        y = y.astype(str).to_numpy()
        if not 2 <= len(np.unique(y)) <= 50:
            raise PredictionInputError("Classification needs 2–50 classes in the training set.", "训练集需包含 2–50 个类别。")
    x_train = train.loc[keep, features].copy()
    x_test = test.loc[:, features].copy()
    for c in features:
        if pd.api.types.is_numeric_dtype(x_train[c]) and not pd.api.types.is_bool_dtype(x_train[c]):
            values = x_test[c]
            numeric = pd.to_numeric(values, errors="coerce")
            invalid = numeric.isna() & values.notna() & values.astype("string").str.strip().ne("")
            if invalid.any():
                raise PredictionInputError(f"Test feature '{c}' contains a non-numeric value.",
                                           f"测试特征「{c}」含有无法转换为数值的内容。")
            x_test[c] = numeric
        else:
            # Use the same explicit strings on both sides, including categorical IDs.
            x_train[c] = x_train[c].astype("string")
            x_test[c] = x_test[c].astype("string").replace(r"^\s*$", pd.NA, regex=True)
    return x_train, y, x_test


def _available_name(name, existing):
    candidate = name
    suffix = 2
    while candidate in existing:
        candidate = f"{name}_{suffix}"
        suffix += 1
    return candidate


@using_models
def predict_new_data(train, test, target, task, models=("linear",), *, device="auto", seed=42,
                     timeout_seconds=120, model_options=None, progress_callback=None,
                     column_roles=None, recipe=None, outputs=None, confidence=.95,
                     calibration_size=None, threshold=None, positive_class=None,
                     context_size=None, bootstrap=20, query_rows=None):
    """Return original test rows with model predictions and any available class probabilities.

    Optional outputs include interval, quantiles and mean_ci for regression and
    probabilities, prediction_set and a binary threshold for classification.
    Quantiles include the native equal-tail bounds at confidence (P2.5 and
    P97.5 by default) and P10, P50 and P90. These bounds are uncalibrated.
    Split conformal reserves calibration rows from the training file. TabCUQ
    uses one-based test query_rows (first 20 by default). Otherwise all labeled
    training rows are used. Test features are matched by name, while any
    test target and extra columns are carried through to the result. A failing model
    is recorded separately so other selections can finish. A recipe from make_recipe
    selects the original fold's models, features, seed, device, limit and settings.
    """
    ensemble = False
    layer = None
    feature_columns = None
    if recipe is not None:
        if (not isinstance(recipe, dict) or recipe.get("target") != target or recipe.get("task") != task
                or not isinstance(recipe.get("models"), list)):
            raise PredictionInputError("Choose a recipe matching the target and task.", "请选择与目标列和任务一致的方案。")
        models = recipe["models"]
        ensemble = recipe.get("model") in ("ensemble", *STACK_IDS)
        if recipe.get("model") in STACK_IDS:
            layer = recipe.get("stacking")
            if not isinstance(layer, dict) or layer.get("members") != models:
                raise PredictionInputError("The stacking layer is missing or invalid.", "缺少有效的堆叠权重。")
        if (ensemble and (len(set(models)) < 2 or len(set(models)) != len(models))) or (not ensemble and models != [recipe.get("model")]):
            raise PredictionInputError("The recipe has invalid model members.", "方案中的模型成员不正确。")
        seed, device = recipe["seed"], recipe["device"]
        timeout_seconds = recipe["timeout_seconds"]
        column_roles, feature_columns = recipe.get("column_roles"), recipe.get("feature_columns")
        model_options = recipe.get("model_options")
    x_train, y, x_test = _inputs(train, test, target, task, column_roles, feature_columns)
    models = [models] if isinstance(models, str) else list(dict.fromkeys(models))
    if not models or any(m not in MODEL_IDS for m in models):
        raise PredictionInputError("Select at least one supported model.", "请至少选择一种支持的模型。")
    device = "cuda" if device == "gpu" else device
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise PredictionInputError("Choose auto, cpu, cuda or mps.", "请选择自动、CPU、CUDA 或 MPS 设备。")
    if device == "mps":
        from ._runtime import _device_id
        _device_id(device)
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed <= 2147483647:
        raise PredictionInputError("Use an integer seed from 0 to 2147483647.", "随机种子须为 0 至 2147483647 的整数。")
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, Real) or
            not np.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise PredictionInputError("Use a positive, finite time limit in seconds.", "每个模型的时限须为大于零的有限秒数。")
    options = {} if model_options is None else model_options
    if not isinstance(options, dict) or any(k not in MODEL_IDS or not isinstance(v, dict) for k, v in options.items()):
        raise PredictionInputError("Supply model_options keyed by model ID.", "请按模型 ID 提供 model_options。")
    labels = np.unique(y) if task == "classification" else None
    extra = PredictionOutputs(x_train, y, x_test, test, target, labels, models, recipe, seed, outputs,
                              confidence, calibration_size, threshold, positive_class, context_size,
                              bootstrap, query_rows)
    x_train, y, x_test = extra.train, extra.y, extra.query
    outcomes, added = [], {}
    taken = set(test.columns)
    steps = models + ([recipe["model"]] if ensemble else [])
    member_values = {}
    if progress_callback:
        progress_callback(dict(type="preparing", completed=0, total=len(steps)))
    with _scratch("tabcompass-predict-") as work:
        design_error, raw_numeric, n_features = _write_model_inputs(work, x_train, x_test, y, task, models)
        for index, model in enumerate(steps):
            if progress_callback:
                progress_callback(dict(type="running", completed=index, total=len(steps), model=model))
            start = perf_counter()
            info = dict(model=model, status="ok", message="", device=None)
            try:
                if not supports_task(model, task):
                    raise NotImplementedError(f"{model} does not support {task}.")
                check_model_limits(model, task, device, len(y), n_features,
                                   len(labels) if labels is not None else None)
                if model == "custom_mlp" and not raw_numeric:
                    raise ValueError("The portable model expects named raw numeric predictors only.")
                if model not in ("ensemble", *STACK_IDS) and model not in RAW_MODELS | SEMANTIC_MODELS and design_error:
                    raise ValueError(design_error)
                settings = dict(options.get(model, {}))
                if settings.get("weights_path") is not None:
                    settings["weights_path"] = os.fspath(settings["weights_path"])
                job = dict(model=model, task=task, target_name=target, seed=int(seed), device=device,
                           options=settings, tune=False, design_error=design_error,
                           distribution="quantiles" in extra.keys and model in QUANTILE_MODELS)
                if model in ("ensemble", *STACK_IDS):
                    if len(member_values) != len(models):
                        raise ValueError("All original members must succeed to reproduce the ensemble.")
                    if layer is not None:
                        result = stack_output(task, member_values, layer, labels, distribution=False)
                        predicted, probabilities = _prediction_values(result, task, len(test), labels)
                        info["stack_weights"] = dict(zip(models, layer["weights"]))
                    else:
                        mean = np.mean(list(member_values.values()), axis=0)
                        probabilities = mean if labels is not None else None
                        predicted = labels[mean.argmax(axis=1)] if labels is not None else mean
                    info["members"] = list(models)
                    result = {"device": "cpu"}
                else:
                    try:
                        result = _run_model(work, job, float(timeout_seconds))
                    except (RuntimeError, ValueError, NotImplementedError) as exc:
                        remaining = timeout_seconds - (perf_counter() - start)
                        if not job["distribution"] or remaining <= 0:
                            raise
                        info["quantile_error"] = str(exc)
                        result = _run_model(work, dict(job, distribution=False), remaining)
                    predicted, probabilities = _prediction_values(result, task, len(x_test), labels)
                    if ensemble and (labels is None or probabilities is not None):
                        member_values[model] = predicted if labels is None else probabilities
                    if model in ("catboost", "xgboost") or (model in TUNABLE and "depth" in settings):
                        info["depth"] = settings.get("depth", 4)
                info.update(device=result.get("device"), message=result.get("message", ""))
                pending = {}
                def add(prefix, values, suffix=""):
                    column = _available_name(prefix + "_" + model + suffix, taken)
                    pending[column] = values
                    taken.add(column)
                    return column

                def run_ci():
                    def tick(event):
                        if progress_callback:
                            progress_callback(dict(type="running", phase="tabcuq", model=model,
                                                   completed=index, total=len(steps),
                                                   calls=event["completed"], call_total=event["total"]))
                    return extra.mean_intervals(model, seed, device, timeout_seconds, tick)

                extra.append(info, predicted, probabilities, result.get("quantiles"), add, run_ci)
                added.update(pending)
            except NotImplementedError as exc:
                info.update(status="unsupported", message=str(exc))
            except subprocess.TimeoutExpired:
                info.update(status="timeout", message=f"Model exceeded its {timeout_seconds:g} second time limit.")
            except Exception as exc:
                info.update(status="error", message=str(exc))
            info["elapsed_seconds"] = perf_counter() - start
            outcomes.append(info)
            if progress_callback:
                progress_callback(dict(type="finished", completed=index + 1, total=len(steps), model=model,
                                       status=info["status"]))
    output = pd.concat([test, pd.DataFrame(added, index=test.index)], axis=1)
    return dict(predictions=output, columns=output.columns.tolist(), models=outcomes, n_train=len(y),
                n_test=len(test), omitted=len(train) - len(y) - extra.cal_size, target=target, task=task,
                **extra.metadata())
