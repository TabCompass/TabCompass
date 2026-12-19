"""Distribution scores following the SYH handoff and TabReliBench convention."""
import numpy as np

from .catalog_adapters import GROUPS
from ._finetune import TUNED


LEVELS = np.arange(1, 200) / 200
_PINBALL_COLUMNS = {f"pinball_p{percent}": int(np.searchsorted(LEVELS, percent / 100))
                    for percent in (10, 50, 90)}
QUANTILE_METRICS = ("pinball_loss", *_PINBALL_COLUMNS, "quantile_calibration_error")
QUANTILE_MODELS = ("tabicl", "tabdpt", "custom_tabdpt", "kumo", *GROUPS["kumo"], *GROUPS["tabpfn"], "knn")
QUANTILE_MODELS += tuple(k for k, base in TUNED.items() if base in QUANTILE_MODELS)


def brier_rows(actual, probabilities, classes):
    observed = np.asarray(actual)[:, None] == np.asarray(classes)[None, :]
    return np.square(np.asarray(probabilities) - observed).sum(axis=1)


def confidence_calibration(actual, probabilities, classes):
    """Group holdout cases by the confidence of their highest-probability class."""
    values = np.asarray(probabilities)
    winner = values.argmax(axis=1)
    confidence = values[np.arange(len(winner)), winner]
    correct = np.asarray(classes)[winner] == np.asarray(actual)
    edges = np.arange(11) / 10
    # [lower, upper), with 1.0 included in the final bin.
    bins = np.searchsorted(edges[1:-1], confidence, side="right")
    groups = []
    for i in np.unique(bins):
        mask = bins == i
        groups.append(dict(lower=float(edges[i]), upper=float(edges[i + 1]), count=int(mask.sum()),
                           confidence=float(confidence[mask].mean()), accuracy=float(correct[mask].mean())))
    return groups


def predictive_interval_coverage(actual, ordered):
    """Compare central predictive intervals with held-out outcomes using the same quantiles as CRPS."""
    actual = np.asarray(actual)
    groups = []
    for percent in (20, 50, 80, 90, 95):
        # LEVELS[j] = (j + 1) / 200. Both equal-tail endpoints land on the grid.
        lower = ordered[:, 100 - percent - 1]
        upper = ordered[:, 100 + percent - 1]
        covered = (lower <= actual) & (actual <= upper)
        groups.append(dict(nominal=percent / 100, coverage=float(covered.mean()), count=len(actual),
                           mean_width=float(np.mean(upper - lower))))
    return groups


def quantile_scores(actual, quantiles):
    """Return split scores, per-row losses and monotonically rearranged quantiles.

    At level t the pinball loss is t * (y - q) for y >= q and (1 - t) * (q - y)
    otherwise. The overall pinball loss gives all 199 levels equal weight.
    Calibration error averages |fraction(y <= q_t) - t| over the same levels.
    It is a property of the split, so it has no per-row counterpart. Ties count
    as covered, which matters for discrete targets.
    """
    actual = np.asarray(actual, dtype=float)
    if actual.ndim != 1 or not actual.size or not np.isfinite(actual).all():
        raise ValueError("Expected a nonempty vector of finite test outcomes.")
    quantiles = np.asarray(quantiles, dtype=float)
    if quantiles.shape != (len(actual), len(LEVELS)) or not np.isfinite(quantiles).all():
        raise ValueError("Expected 199 finite predictive quantiles for each test row.")
    ordered = np.sort(quantiles, axis=1)
    rows = {key: np.empty(len(actual)) for key in ("crps", "pinball_loss", *_PINBALL_COLUMNS)}
    counts = np.zeros(len(LEVELS), dtype=np.int64)
    # Bound temporary memory for large uploaded test sets.
    for start in range(0, len(actual), 4096):
        part = slice(start, start + 4096)
        residual = actual[part, None] - ordered[part]
        counts += np.count_nonzero(residual <= 0, axis=0)
        loss = np.maximum(LEVELS * residual, (LEVELS - 1) * residual)
        rows["pinball_loss"][part] = loss.mean(axis=1)
        for key, column in _PINBALL_COLUMNS.items():
            rows[key][part] = loss[:, column]
        # Preserve the original CRPS approximation, twice the trapezoid integral.
        rows["crps"][part] = ((loss[:, 1:] + loss[:, :-1]) * np.diff(LEVELS)).sum(axis=1)
    scores = {key: float(values.mean()) for key, values in rows.items()}
    scores["quantile_calibration_error"] = float(np.abs(counts / len(actual) - LEVELS).mean())
    return scores, rows, ordered


def crps_rows(actual, quantiles):
    """Compatibility wrapper for callers that only need CRPS and the sorted grid."""
    _, rows, ordered = quantile_scores(actual, quantiles)
    return rows["crps"], ordered
