"""Optional, training-only calibration and test-set reporting for Prediction."""
import json
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .distribution import LEVELS, QUANTILE_MODELS
from .inference import UQ_MODELS, _run_one, minimum_calibration, parse_query_rows, validate_settings
from ._inference_worker import _conformal_bounds


def _require(test, en, zh):
    if not test:
        from .prediction import PredictionInputError
        raise PredictionInputError(en, zh)


def _observations(test, target, classification, labels):
    if target not in test:
        return None, None
    y = test[target]
    if not classification:
        actual = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        return actual, np.isfinite(actual)
    known = (y.notna() & y.astype("string").str.strip().ne("").fillna(False)).to_numpy(dtype=bool)
    actual = y.astype(str).to_numpy().copy()
    # Missing values can turn integer class labels into floats. Preserve literal
    # string IDs and never collapse two distinct training labels.
    for label in labels:
        integer = label[:-2] if label.endswith(".0") else label
        if integer.removeprefix("-").isdecimal() and len(integer) < 18 and str(int(integer)) == integer:
            alternate = integer if label.endswith(".0") else integer + ".0"
            if alternate not in labels:
                actual[actual == alternate] = label
    return actual, known


class PredictionOutputs:
    def __init__(self, train, y, query, test, target, labels, models, recipe, seed, outputs,
                 confidence, calibration_size, threshold, positive_class, context_size, bootstrap, query_rows):
        self.cls = labels is not None
        self.labels = labels
        self.target = target
        self.n = len(query)
        self.test_x = query
        self.train, self.y, self.query = train, y, query
        self.keys = {outputs} if isinstance(outputs, str) else set(outputs or [])
        available = ({"probabilities", "prediction_set"} if self.cls else {"interval", "quantiles", "mean_ci"})
        _require(self.keys <= available | {"point"}, "Choose outputs for this task.", "请为当前任务选择有效的预测输出。")
        _require(confidence in (.90, .95, .99), "Choose 90%, 95% or 99%.", "请选择 90%、95% 或 99%。")
        self.confidence = confidence
        self.threshold = threshold
        if threshold is not None:
            _require(self.cls and len(labels) == 2 and isinstance(threshold, Real)
                     and not isinstance(threshold, bool) and 0 <= threshold <= 1,
                     "Choose a binary threshold from 0 to 1.", "二分类阈值须介于 0 和 1 之间。")
            self.positive = str(positive_class) if positive_class is not None else str(labels[-1])
            _require(self.positive in labels, "Select a positive class from the training labels.", "请选择训练集中的正类。")
            self.keys.add("probabilities")
        self.cal_y, self.restore = None, None
        self.cal_size = 0
        rng = np.random.default_rng(seed)
        if self.keys & {"interval", "prediction_set"}:
            _require(not recipe, "Use manual prediction to reserve independent calibration rows.",
                     "请切换到手动选择，为校准留出独立的训练行。")
            minimum = minimum_calibration(confidence)
            m = max(minimum, (len(y)+4)//5) if calibration_size is None else calibration_size
            _require(isinstance(m, Integral) and not isinstance(m, bool) and minimum <= m <= len(y)-2,
                     f"Reserve at least {minimum} calibration rows and leave at least 2 training rows. "
                     "Add data or reduce coverage.",
                     f"至少需要 {minimum} 行独立校准数据和 2 行拟合数据。请增加数据或降低目标覆盖率。")
            self.cal_size = int(m)
            indices = rng.permutation(len(y))
            cal, fit = indices[:m], indices[m:]
            self.train, self.y, self.cal_y = train.iloc[fit], y[fit], y[cal]
            _require(not self.cls or np.array_equal(np.unique(self.y), labels),
                     "The training split lost a class. Add examples or reserve fewer calibration rows.",
                     "留出校准数据后，拟合集缺少类别。请增加样本或减少校准行数。")
            combined = pd.concat([query, train.iloc[cal]], ignore_index=True)
            order = rng.permutation(len(combined))
            self.query, self.restore = combined.iloc[order].reset_index(drop=True), np.argsort(order)
        self.ci_models = []
        self.rows = []
        if "mean_ci" in self.keys:
            self.ci_models = [m for m in models if m in UQ_MODELS and not recipe]
            _require(bool(self.ci_models), "Choose a compatible regressor in manual mode for TabCUQ.",
                     "请在手动选择模式中选择支持 TabCUQ 的回归模型。")
            self.context_size = min(100, len(self.y)) if context_size is None else context_size
            _require(isinstance(self.context_size, Integral) and not isinstance(self.context_size, bool)
                     and 5 <= self.context_size <= min(len(self.y), 2000),
                     f"TabCUQ needs 5–2,000 context rows within the {len(self.y)} fitting rows.",
                     f"TabCUQ 需要 5–2,000 行上下文样本，且不能超过 {len(self.y)} 行拟合数据。")
            _require(isinstance(bootstrap, Integral) and not isinstance(bootstrap, bool) and 2 <= bootstrap <= 10000,
                     "Choose 2–10,000 bootstrap draws.", "请选择 2–10,000 次自助抽样。")
            self.bootstrap = int(bootstrap)
            try:
                self.rows = list(range(1, min(self.n, 20) + 1)) if query_rows is None else parse_query_rows(query_rows)
            except ValueError as exc:
                _require(False, str(exc), "请填写不重复的测试行号或升序范围，例如 2, 5, 8-10，最多 2,000 行。")
            _require(bool(self.rows) and max(self.rows) <= self.n,
                     f"Select test rows between 1 and {self.n}.", f"请选择第 1 至 {self.n} 行测试记录。")
            self.context = rng.permutation(len(self.y))[:self.context_size]
        self.actual, self.known = _observations(test, target, self.cls, labels)

    def metadata(self):
        meta = dict(outputs=sorted(self.keys | {"point"}), calibration_size=self.cal_size,
                    confidence=self.confidence, query_rows=self.rows)
        if self.rows:
            meta.update(context_size=int(self.context_size), bootstrap=self.bootstrap)
        if self.threshold is not None:
            meta.update(threshold=float(self.threshold), positive_class=self.positive)
        return meta

    def order(self, values):
        return values if self.restore is None else values[self.restore]

    def append(self, info, predicted, proba, grid, add, run_ci):
        model, n = info["model"], self.n
        predicted = self.order(predicted)
        warnings = info["output_notes"] = []
        test_pred = predicted[:n]
        level = round(100 * self.confidence)
        suffix = f"_{level}pct"
        inside = None
        if self.cls:
            if proba is not None:
                proba = self.order(proba)
            if proba is None and (self.keys & {"probabilities", "prediction_set"}):
                warnings.append("no_probabilities")
            if self.threshold is not None and proba is not None:
                j = list(self.labels).index(self.positive)
                test_pred = np.where(proba[:n,j] >= self.threshold, self.labels[j], self.labels[1-j])
        info["prediction_column"] = add("prediction", test_pred)
        if proba is not None:
            info["probability_columns"] = {str(label): add("probability", proba[:n,j], "_" + str(label))
                                           for j, label in enumerate(self.labels)}
        if self.cal_size and not self.cls:
            low, high, radius, _ = _conformal_bounds(self.cal_y, predicted[n:], test_pred, self.confidence)
            info.update(lower_column=add("pi_lower", low, suffix), upper_column=add("pi_upper", high, suffix), radius=radius)
            if self.actual is not None:
                inside = (low <= self.actual) & (self.actual <= high)
        if self.cal_size and self.cls and proba is not None:
            # Nonconformity is 1 - probability assigned to the true class.
            index = np.searchsorted(self.labels, self.cal_y)
            scores = 1 - proba[n:][np.arange(self.cal_size), index]
            k = ((self.cal_size+1)*level+99)//100
            cutoff = np.partition(scores, k-1)[k-1]
            membership = 1 - proba[:n] <= cutoff
            sets = [json.dumps(self.labels[mask].tolist(), ensure_ascii=False) for mask in membership]
            info.update(set_column=add("prediction_set", sets, suffix), mean_set_size=float(membership.sum(axis=1).mean()))
            if self.actual is not None:
                inside = np.zeros(n, dtype=bool)
                for j, label in enumerate(self.labels):
                    inside |= membership[:, j] & (self.actual == label)
        if "quantiles" in self.keys:
            if model in QUANTILE_MODELS and grid is not None and grid.shape == (len(predicted),len(LEVELS)) and np.isfinite(grid).all():
                ordered = np.sort(self.order(grid)[:n], axis=1)
                # Equal tails. The 199-point LEVELS grid runs from P0.5 to P99.5.
                lower, upper = (100 - level) / 2, (100 + level) / 2
                info["quantile_interval"] = [f"{lower:g}", f"{upper:g}"]
                info["quantile_columns"] = {
                    f"{q:g}": add(f"p{q:g}", ordered[:, int(2*q)-1], suffix if q in (lower, upper) else "")
                    for q in (lower, 10, 50, 90, upper)
                }
            else:
                warnings.append("no_quantiles")
        if self.rows:
            if model not in self.ci_models:
                warnings.append("no_tabcuq")
            else:
                try:
                    ci = run_ci()
                    positions = np.array(self.rows)-1
                    bounds = np.full((2,n), np.nan)
                    if [r["row"] for r in ci["curve"]] != self.rows:
                        raise ValueError("Mismatched TabCUQ test rows.")
                    bounds[:,positions] = [[r[key] for r in ci["curve"]] for key in ("lower","upper")]
                    if not np.isfinite(bounds[:,positions]).all():
                        raise ValueError("Non-finite TabCUQ intervals.")
                    info.update(ci_lower_column=add("mean_lower", bounds[0], suffix),
                                ci_upper_column=add("mean_upper", bounds[1], suffix))
                except Exception as exc:
                    info["ci_error"] = str(exc) or type(exc).__name__
        if self.known is None:
            return
        valid = self.known
        info["known_count"] = int(valid.sum())
        if not valid.any():
            return
        if self.cls:
            correct = test_pred == self.actual
            info.update(accuracy=float(correct[valid].mean()),
                        correct_column=add("correct", pd.array(np.where(valid, correct, None),dtype="boolean")))
        else:
            errors = np.where(valid, np.abs(test_pred-self.actual), np.nan)
            info.update(mae=float(errors[valid].mean()), error_column=add("abs_error", errors))
        if inside is not None:
            info.update(covered_count=int(inside[valid].sum()), coverage=float(inside[valid].mean()),
                        covered_column=add("covered", pd.array(np.where(valid, inside, None),dtype="boolean"), suffix))

    def mean_intervals(self, model, seed, device, budget, progress):
        cfg = validate_settings(model, self.context_size, self.bootstrap, 1, seed, device,
                                budget, "real", self.confidence)
        cfg.update(target=self.target, query_size=len(self.rows))
        rows = np.asarray(self.rows)
        split = (self.train.iloc[self.context], self.y[self.context],
                 self.test_x.iloc[rows-1], rows)
        return _run_one(cfg, progress, split=split)
