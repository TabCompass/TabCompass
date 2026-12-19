"""Build held-out folds independently of model fitting and metric calculation."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold

from .distribution import QUANTILE_METRICS

REGRESSION_DISTRIBUTION = ("crps", *QUANTILE_METRICS)
MINIMIZE = {"brier", "log_loss", "mae", "rmse", *REGRESSION_DISTRIBUTION}
METRICS = {"classification": ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "log_loss", "brier"),
           "regression": ("rmse", "mae", "pearson_r2", *REGRESSION_DISTRIBUTION)}
MULTIPLE = {"repeated", "kfold", "group_kfold", "rolling"}
ORDERED = {"extrapolation", "rolling"}


def _split(y, task, fraction, seed):
    """Match the portable seeded split in the R package."""
    state = seed % 2147483646 + 1
    keys = []
    for i in range(len(y) + 3):
        state = (16807 * state) % 2147483647
        if i >= 3:
            keys.append(state)
    keys = np.array(keys)
    train = np.zeros(len(y), dtype=bool)
    groups = [np.arange(len(y))]
    if task == "classification":
        groups = [np.flatnonzero(y == label) for label in np.unique(y)]
        if not 2 <= len(groups) <= 50:
            raise ValueError("Classification requires 2–50 classes.")
        # Singletons stay in training. Never duplicate them into the test set.
        if sum(len(rows) >= 2 for rows in groups) < 2:
            from ._tables import _text
            raise ValueError(_text(
                "分层划分要求至少两个类别各有两条记录。请核对标签、增加样本或扩大抽样范围。",
                "Stratified splitting requires at least two classes with two or more rows each. "
                "Check the labels or add observations."))
    for rows in groups:
        count = max(1, min(len(rows) - 1, int(np.floor(len(rows) * fraction))))
        train[rows[np.argsort(keys[rows])[:count]]] = True
    return train


def _ordered_holdout(y, values, task, fraction, tail, cutoff=None):
    """Keep ties together. Neither the labels nor their composition can move a boundary."""
    if cutoff is not None:
        train = values < cutoff if tail == "high" else values > cutoff
        if train.sum() < 2 or train.all():
            raise ValueError("The cutoff must leave at least two training rows and one test row.")
        return train
    levels, counts = np.unique(values, return_counts=True)
    sizes = counts.cumsum()[:-1]
    if tail == "low":
        sizes = len(values) - sizes
    feasible = np.flatnonzero(sizes >= 2)
    if not len(feasible):
        raise ValueError("Cannot form non-overlapping training and test ranges on this column.")
    best = feasible[np.argmin(np.abs(sizes[feasible] - len(values) * fraction))]
    return values < levels[best + 1] if tail == "high" else values >= levels[best + 1]


def _ordered_values(series, cutoff):
    """Coerce numeric or date-like values and their cutoff on exactly the same scale."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError("Choose a numeric or datetime split column.")
    is_date = pd.api.types.is_datetime64_any_dtype(series)
    numeric = None if is_date else pd.to_numeric(series, errors="coerce")
    if not is_date and not (numeric.isna() & series.notna()).any():
        numeric = numeric.where(np.isfinite(numeric))
        if cutoff is not None:
            cutoff = float(cutoff)
            if not np.isfinite(cutoff):
                raise ValueError("The cutoff must be finite.")
        return numeric, cutoff
    dates = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    if (dates.isna() & series.notna()).any():
        raise ValueError("The split column must contain numeric values or valid dates.")
    if cutoff is not None:
        cutoff = pd.to_datetime(cutoff, utc=True)
        if pd.isna(cutoff):
            raise ValueError("Enter a valid date as the cutoff.")
    return dates, cutoff


def prepare_columns(data, target, column_roles, mode, column, cutoff):
    if column_roles is None:
        column_roles = {}
    if not isinstance(column_roles, dict):
        raise ValueError("column_roles must map column names to roles.")
    roles = dict.fromkeys(data.columns, "feature")
    for key, role in column_roles.items():
        if key not in data or role not in ("feature", "target", "id", "time", "group", "ignore"):
            raise ValueError(f"Unknown column or role: {key} ({role}).")
        if role == "target" and key != target:
            raise ValueError("Only the selected target can have the target role.")
        roles[key] = role
    roles[target] = "target"
    if mode not in MULTIPLE | {"extrapolation", "random"}:
        raise ValueError("Unknown split mode.")
    if cutoff is not None and mode != "extrapolation":
        raise ValueError("A cutoff is available only for extrapolation.")
    values = None
    if mode in ORDERED or mode == "group_kfold":
        expected = "group" if mode == "group_kfold" else "time"
        if column is None:
            tagged = [key for key, role in roles.items() if role == expected]
            if len(tagged) == 1:
                column = tagged[0]
        if column == target or column not in data:
            raise ValueError("Select a split column other than the target.")
        values = data[column]
        if mode in ORDERED:
            values, cutoff = _ordered_values(values, cutoff)
            if pd.api.types.is_datetime64_any_dtype(values):
                roles[column] = "time"
        else:
            roles[column] = "group"
            values = values.astype("string").str.strip().replace("", pd.NA)
    else:
        column = None
    features = [key for key, role in roles.items() if role == "feature"]
    if not features:
        raise ValueError("Choose at least one feature column.")
    return features, roles, column, values, cutoff


def _rolling(values, fraction, n_splits):
    # Expand the training window, testing the next block of distinct times.
    levels, counts = np.unique(values, return_counts=True)
    feasible = np.flatnonzero(counts.cumsum() >= 2)
    starts = feasible[feasible + n_splits < len(levels)]
    if not len(starts):
        raise ValueError("Too few distinct times for this number of rolling windows.")
    start = starts[np.argmin(abs(counts.cumsum()[starts] - len(values) * fraction))] + 1
    for block in np.array_split(levels[start:], n_splits):
        yield np.flatnonzero(values < block[0]), np.flatnonzero((values >= block[0]) & (values <= block[-1]))


def fold_plan(y, task, mode, fraction, seed, n_splits, values, tail, cutoff):
    if tail not in ("high", "low") or (mode == "rolling" and tail != "high"):
        raise ValueError("Choose high or low for extrapolation. Rolling always tests later rows.")
    if mode in MULTIPLE:
        if not isinstance(n_splits, Integral) or not 2 <= n_splits <= 20:
            raise ValueError("Choose 2–20 splits.")
        n_splits = int(n_splits)
    if mode == "rolling":
        yield from _rolling(values, fraction, n_splits)
    elif mode == "kfold":
        splitter = StratifiedKFold if task == "classification" else KFold
        yield from splitter(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y)
    elif mode == "group_kfold":
        if len(np.unique(values)) < n_splits:
            raise ValueError("The number of distinct groups must be at least the fold count.")
        yield from GroupKFold(n_splits=n_splits).split(y, groups=values)
    else:
        for i in range(n_splits if mode == "repeated" else 1):
            mask = (_ordered_holdout(y, values, task, fraction, tail, cutoff) if mode == "extrapolation"
                    else _split(y, task, fraction, seed + i))
            yield np.flatnonzero(mask), np.flatnonzero(~mask)


def validation_mask(y, task, seed, mode, tail, values):
    if mode in ORDERED:
        return _ordered_holdout(y, values, task, 0.8, tail)
    if mode == "group_kfold":
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, _ = next(splitter.split(y, groups=values))
        return np.isin(np.arange(len(y)), train)
    return _split(y, task, 0.8, seed)


def _native(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value


def describe_split(mode, column, values, train, test, tail, cutoff):
    split = dict(mode=mode, column=column, tail=None, train_range=None, test_range=None)
    if mode in ORDERED:
        def bounds(rows):
            return [_native(values[rows].min()), _native(values[rows].max())]
        split.update(tail=tail, train_range=bounds(train), test_range=bounds(test), cutoff=_native(cutoff))
    if mode == "group_kfold":
        split.update(train_groups=len(np.unique(values[train])), test_groups=len(np.unique(values[test])))
    return split
