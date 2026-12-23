"""Small descriptive checks. Alerts are prompts for inspection, never automatic exclusions."""
from hashlib import sha256

import numpy as np
import pandas as pd


def _clean(s):
    return s.replace(r"^\s*$", np.nan, regex=True) if not pd.api.types.is_numeric_dtype(s) else s


def _text(series):
    return _clean(series).astype("string").str.strip()


def _profile_values(series, numeric):
    # Numeric counts normally match counts of the displayed values. Signed
    # zero is an exception: 0.0 and -0.0 compare equal but display differently.
    if not numeric or pd.api.types.is_complex_dtype(series):
        return _text(series)
    if pd.api.types.is_float_dtype(series):
        values = series.to_numpy(dtype=float, na_value=np.nan)
        if np.any((values == 0) & np.signbit(values)):
            return _text(series)
    return series


def _duplicates(frame):
    # Any repeated row must also be repeated in a subset of its columns.
    # Avoid factorizing every column of a wide table if the first few suffice.
    if frame.shape[1] > 8:
        candidates = frame.iloc[:, :8].duplicated(keep=False)
        if not candidates.any():
            return 0
        if candidates.sum() < len(frame) // 2:
            frame = frame.loc[candidates]
    return int(frame.duplicated().sum())


def _finite_values(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    infinite = np.isinf(values)
    if infinite.any():
        values = np.where(infinite, np.nan, values)
    return pd.Series(values, index=series.index, copy=False)


def inspect_data(frame):
    """Return column summaries and exact matching columns without persisting feature values."""
    candidates, columns = {}, []
    probe = np.linspace(0, len(frame) - 1, min(len(frame), 16), dtype=int)
    for i, (name, original) in enumerate(frame.items()):
        numeric = pd.api.types.is_numeric_dtype(original)
        series = _profile_values(original, numeric)
        counts = series.value_counts(sort=False)
        missing = int(series.isna().sum())
        columns.append(dict(name=name, missing=missing, unique=len(counts),
                            largest=int(counts.max()) if len(counts) else 0, numeric=bool(numeric),
                            constant=len(counts) < 2,
                            high_cardinality=not numeric and len(counts) > 100,
                            possible_id=(len(counts) == len(series) and
                                         (not numeric or name.lower().endswith(("_id", "编号")) or name.lower() == "id")),
                            same_as=[name]))
        # A short probe can rule out matches, never confirm them. Compare
        # normalized text so e.g. a numeric target also matches a text copy.
        sample = series.iloc[probe].astype("string").to_numpy(dtype=object, na_value=None)
        candidates.setdefault((missing, len(counts), tuple(sample)), []).append(i)
    dtypes = frame.dtypes
    for group in candidates.values():
        if len(group) < 2:
            continue
        native = all(columns[i]["numeric"] and not columns[i]["missing"]
                     and dtypes.iloc[i] == dtypes.iloc[group[0]] for i in group)
        same = {}
        for i in group:
            column, series = columns[i], frame.iloc[:, i]
            values = series if native else _text(series)
            signature = sha256(pd.util.hash_pandas_object(values, index=False).to_numpy()).digest()
            column["same_as"] = same.setdefault(signature, [])
            column["same_as"].append(column["name"])
    return dict(n=len(frame), duplicates=_duplicates(frame), columns=columns)


def compare_data(train, test, features):
    """Flag shifts by mean difference in training SDs, or by category total variation."""
    changes, left, right = [], {}, {}
    for col in features:
        if col not in test:
            continue
        a, b = _clean(train[col]), _clean(test[col])
        missing = float(b.isna().mean() - a.isna().mean())
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            a, b = _finite_values(a), _finite_values(b)
            sd = a.std(ddof=0)
            change = abs(b.mean() - a.mean())
            value = change / sd if sd > 0 else None
            shifted = (value >= .5 if value is not None else pd.notna(change) and change > 0)
            kind = "mean"
        else:
            a, b = a.astype("string"), b.astype("string")
            dif = a.value_counts(normalize=True).sub(b.value_counts(normalize=True), fill_value=0)
            value = dif.abs().sum() / 2 if a.notna().any() and b.notna().any() else None
            shifted = value is not None and value >= .2
            kind = "category"
        left[col], right[col] = a, b
        if shifted or abs(missing) >= .1:
            changes.append(dict(column=col, kind=kind,
                                value=float(value) if value is not None and np.isfinite(value) else None,
                                missing_change=missing))
    def hashes(parts):
        return pd.util.hash_pandas_object(pd.DataFrame(parts, copy=False), index=False)
    overlap = int(hashes(right).isin(hashes(left)).sum()) if left else 0
    return dict(changes=changes, overlap=overlap, n_test=len(test))

