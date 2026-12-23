"""Out-of-sample explanations for one evaluated fold, refitted on its training rows."""

from numbers import Integral
import subprocess

import numpy as np
import pandas as pd

from ._model_lock import using_models
from .benchmark import _design, _run_model, _scratch
from .prediction import PredictionInputError, _inputs, predict_new_data


def _rows(index, n):
    rows = np.atleast_1d(index)
    if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu" or rows.min() < 1
            or rows.max() > n or len(np.unique(rows)) != len(rows)):
        raise PredictionInputError("Provide unique, valid one-based source row numbers.",
                                   "请提供不重复、从 1 开始的有效原始行号。")
    return rows.astype(int) - 1


def _predict(train, blocks, recipe, class_label=None):
    # One job per member for all perturbations. Keep the same fitted model for
    # the reference and perturbed examples, even when refits are stochastic.
    output = predict_new_data(train, pd.concat(blocks, ignore_index=True), recipe["target"],
                              recipe["task"], recipe=recipe)
    for row in output["models"]:
        if row["status"] != "ok":
            raise ValueError(f"{row['model']} · {row['message']}")
    info = output["models"][-1]
    column = info["prediction_column"]
    if class_label is not None:
        column = info.get("probability_columns", {}).get(class_label)
        if column is None:
            raise PredictionInputError("This method needs a model that supplies probabilities.",
                                       "此分析需要能输出类别概率的模型。")
    return output["predictions"][column].to_numpy().reshape(len(blocks), -1)


def _permutation(train, x, actual, recipe, repeats, rng):
    if len(x) < 2:
        raise PredictionInputError("Permutation needs at least two held-out rows.",
                                   "置换重要性需要至少两条测试记录。")
    blocks = [x]
    for column in x:
        for _ in range(repeats):
            changed = x.copy(deep=False)
            changed[column] = x[column].array.take(rng.permutation(len(x)))
            blocks.append(changed)
    predictions = _predict(train, blocks, recipe)
    if recipe["task"] == "classification":
        metric = "error_rate"
        losses = np.mean(predictions != actual, axis=1)
    else:
        metric = "rmse"
        losses = np.sqrt(np.mean((predictions.astype(float) - actual) ** 2, axis=1))
    changes = (losses[1:] - losses[0]).reshape(len(x.columns), repeats)
    rows = [dict(feature=c, value=float(v.mean()), sd=float(v.std(ddof=1)) if repeats > 1 else None)
            for c, v in zip(x.columns, changes)]
    return dict(metric=metric, baseline=float(losses[0]), repeats=int(repeats),
                importance=sorted(rows, key=lambda row: -row["value"]))


def _dependence(train, x, recipe, feature, grid_size, class_label):
    if feature not in x:
        raise PredictionInputError("Choose an evaluated feature.", "请选择本次评估的特征。")
    series = train[feature]
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if numeric:
        raw = series.to_numpy(dtype=float, na_value=np.nan)
        values = raw[np.isfinite(raw)]
        unique = np.unique(values)
        grid = (unique if len(unique) <= grid_size else
                np.unique(np.quantile(values, np.linspace(.05, .95, grid_size)))).tolist()
        # With rare values both inner quantiles may equal the mode. Retain
        # observed endpoints instead of reporting a constant training column.
        if len(grid) < 2 and len(unique) > 1:
            grid = [float(unique[0]), float(unique[-1])]
    else:
        values = series.astype("string").dropna()
        grid = values[values.str.strip() != ""].value_counts().head(grid_size).index.tolist()
    if len(grid) < 2:
        raise PredictionInputError("Choose a feature with at least two observed training values.",
                                   "请选择在训练集中至少有两个不同观测值的特征。")
    blocks = []
    for value in grid:
        changed = x.copy(deep=False)
        changed[feature] = value
        blocks.append(changed)
    output = _predict(train, blocks, recipe, class_label).astype(float)
    return dict(feature=feature, numeric=bool(numeric), grid=grid,
                pdp=output.mean(axis=1).tolist(), ice=output.T.tolist())


def _shap(x_train, y, x, recipe, labels, label):
    if recipe["model"] != "xgboost":
        raise PredictionInputError("Select XGBoost to compute native Tree SHAP.", "原生 Tree SHAP 目前支持 XGBoost。")
    sources = []
    train, test = _design(x_train, x, column_sources=sources)
    job = dict(model="xgboost", task=recipe["task"], seed=recipe["seed"], device="cpu",
               options=(recipe.get("model_options") or {}).get("xgboost", {}), shap=True, tune=False, distribution=False)
    with _scratch("tabcompass-interpret-") as work:
        np.savez(work / "data.npz", train=train, y=y.astype(str) if labels else y, test=test)
        try:
            result = _run_model(work, job, recipe["timeout_seconds"])
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            raise ValueError(str(exc)) from exc
    # XGBoost supplies binary log-odds for the positive class; take their
    # negative for the complementary class. Multiclass outputs are raw margins.
    output = np.asarray(result["contributions"], dtype=float)
    index = labels.index(label) if len(labels) > 2 else 0
    values = output[:, index, :]
    if len(labels) == 2 and label == labels[0]:
        values = -values
    # Sum signed dummy contributions within each source feature before
    # computing mean absolute importance. This preserves per-row additivity.
    per_feature = np.zeros((len(x), len(x.columns)), dtype=float)
    for j, source in enumerate(sources):
        per_feature[:, x.columns.get_loc(source)] += values[:, j]
    rows = [dict(feature=c, value=float(abs(v).mean())) for c, v in zip(x.columns, per_feature.T)]
    return dict(metric="margin" if labels else "prediction", feature_columns=x.columns.tolist(),
                importance=sorted(rows, key=lambda row: -row["value"]),
                contributions=per_feature.tolist(), base_values=values[:, -1].tolist())


@using_models
def interpret_model(data, target, task, recipe, train_rows, test_rows, *, method="permutation",
                    feature=None, class_label=None, sample_size=64, repeats=3, grid_size=9):
    """Explain a fitted configuration on a seeded subset of the evaluation fold.

    train_rows and test_rows are disjoint one-based indices into data. Permutation
    reports increases in RMSE or classification error. Dependence reports PDP and
    ICE estimates for a selected feature. XGBoost Tree SHAP uses raw margins.
    The per-job prediction budget caps the effective sample at 10,000 divided by
    the number of perturbation blocks. sample_rows identifies every included row.
    """
    if (method not in ("permutation", "dependence", "shap") or recipe.get("target") != target
            or recipe.get("task") != task):
        raise PredictionInputError("Check the method, target and task.", "请检查解释方法、目标列和任务类型。")
    for number, low, high, name in ((sample_size, 1, 128, "sample_size"), (repeats, 1, 10, "repeats"),
                                    (grid_size, 3, 15, "grid_size")):
        if isinstance(number, bool) or not isinstance(number, Integral) or not low <= number <= high:
            raise PredictionInputError(f"{name} must be an integer from {low} to {high}.",
                                       f"{name} 应为 {low} 到 {high} 的整数。")
    ids = _rows(train_rows, len(data))
    holdout = _rows(test_rows, len(data))
    if np.intersect1d(ids, holdout).size:
        raise PredictionInputError("Training and test rows overlap.", "训练行和测试行不能重叠。")
    train = data.iloc[ids]
    x_train, y, x = _inputs(train, data.iloc[holdout], target, task,
                            recipe.get("column_roles"), recipe.get("feature_columns"))
    blocks = 1 + repeats * len(x.columns) if method == "permutation" else 1
    n = min(len(holdout), sample_size, 10000 // blocks)
    if not n:
        raise PredictionInputError("Reduce the number of features or permutation repeats for interpretation.",
                                   "请减少待解释的特征数或置换次数。")
    rng = np.random.default_rng(recipe["seed"])
    indices = np.sort(rng.choice(len(holdout), size=n, replace=False))
    x = x.iloc[indices].reset_index(drop=True)
    selected = holdout[indices]
    labels = np.unique(y).tolist() if task == "classification" else []
    label = None
    if labels and method != "permutation":
        label = labels[-1] if class_label is None else str(class_label)
        if label not in labels:
            raise PredictionInputError("Choose a class seen in this fold's training set.",
                                       "请选择本轮训练集中的类别。")
    if method == "permutation":
        observed = data[target].iloc[selected]
        if observed.isna().any():
            raise PredictionInputError("Permutation needs observed test targets.", "置换分析需要已知的测试目标值。")
        actual = observed.astype(str if labels else float).to_numpy()
        if not labels and not np.isfinite(actual).all():
            raise PredictionInputError("Use finite test targets.", "请使用有限的测试目标值。")
        result = _permutation(train, x, actual, recipe, repeats, rng)
    elif method == "dependence":
        result = _dependence(train, x, recipe, feature, grid_size, label)
    else:
        result = _shap(x_train, y, x, recipe, labels, label)
    if data.index.name == "__tabbench_source__":
        selected = data.index.to_numpy()[selected]
    return dict(method=method, target=target, task=task, model=recipe["model"], fold=recipe["fold"],
                sample_rows=(selected + 1).tolist(), n_test=len(holdout), n_train=len(y),
                seed=int(recipe["seed"]), requested_sample=int(sample_size), n_features=len(x.columns),
                classes=labels, class_label=label, **result)
