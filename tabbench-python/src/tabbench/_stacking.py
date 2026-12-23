"""Train linear stacks exclusively on predictions for held-out training rows."""

from functools import lru_cache

import numpy as np

from ._validation import ORDERED, fold_plan
from .datasets import model_library
from .limits import check_model_limits


GROUPS = ("traditional", "foundation", "all")
STACK_IDS = tuple("stack_" + name for name in GROUPS)
TUNABLE = {"tree", "random_forest", "extra_trees", "boosting", "xgboost", "catboost"}


@lru_cache(maxsize=1)
def categories():
    keys = {entry["workbench_id"]: entry["category"] for entry in model_library()}
    keys.update(tree="traditional", custom_fm="foundation", custom_tabdpt="foundation",
                custom_mlp="neural", mlp="neural")
    from ._finetune import TUNED
    keys.update(dict.fromkeys(TUNED, "foundation"))
    return keys


def stack_groups(requested, models, task, model_options=None):
    """Keep explicit scopes. In automatic mode avoid identical and singleton stacks."""
    if requested is False or requested is None:
        return {}
    auto = requested is True or (isinstance(requested, str) and requested == "auto")
    if auto:
        requested = GROUPS
    if isinstance(requested, str):
        requested = [requested]
    if not isinstance(requested, (list, tuple)) or any(g not in GROUPS for g in requested):
        raise ValueError("Use stacking='auto', False, or a selection of traditional, foundation and all.")
    unique = list(dict.fromkeys(models))
    if auto:
        from .model_access import REVIEW_STACKING
        unique = [m for m in unique if m.removeprefix("custom_") not in REVIEW_STACKING]
    kinds = categories().copy()
    if "custom_mlp" in unique and model_options:
        from .custom_mlp import _read, _load
        try:
            path = model_options.get("custom_mlp", {}).get("weights_path")
            if path:
                meta, _ = _load(_read(path))
                if meta["layers"] == 1:
                    kinds["custom_mlp"] = "traditional"
        except (ValueError, TypeError, OSError):
            # The worker reports an invalid upload without blocking other models.
            pass
    if task == "classification" and "linear" in unique and "logistic_ridge" in unique:
        unique.remove("logistic_ridge")
    groups = {}
    for group in GROUPS:
        if group not in requested:
            continue
        selected = [model for model in unique if group == "all" or kinds[model] == group]
        if auto and (len(selected) < 2 or selected in groups.values()):
            continue
        groups["stack_" + group] = selected
    return groups


def crossfit_plan(y, task, seed, mode, tail, values):
    """Inner folds are indices into the outer training table, never the test table."""
    if len(y) < 4:
        raise ValueError("Stacking requires at least four training rows.")
    labels, counts = np.unique(y, return_counts=True)
    count = 3
    inner_mode = "kfold"
    if mode in ORDERED:
        # A low-tail extrapolation experiment predicts earlier values from later ones.
        inner_mode = "rolling"
        if tail == "low":
            _, codes = np.unique(values, return_inverse=True)
            values = -codes
        count = min(count, len(np.unique(values)) - 1)
    elif mode == "group_kfold":
        inner_mode = mode
        count = min(count, len(np.unique(values)))
    elif task == "classification":
        count = min(count, int(counts.min()))
    if count < 2:
        raise ValueError("Stacking needs at least two training examples per class or two disjoint validation folds.")
    # Reduce the number of forward blocks if the first time has too few rows.
    while True:
        try:
            plan = list(fold_plan(y, task, inner_mode, 0.4, seed, count, values, "high", None))
            break
        except ValueError:
            if count <= 2 or inner_mode != "rolling":
                raise
            count -= 1
    if any(len(a) < 2 or len(b) < 1 for a, b in plan):
        raise ValueError("Not enough observations for disjoint inner training and validation sets.")
    if task == "classification" and any(len(np.unique(y[a])) != len(labels) for a, _ in plan):
        raise ValueError("An inner training fold lacks a class. Stacking was skipped without moving the split.")
    return plan


def validation_inputs(work, x, y, task, seed, mode, tail, values):
    """Compute preprocessing again for each inner tuning split."""
    from .benchmark import _design
    from ._validation import validation_mask

    try:
        mask = validation_mask(y, task, seed, mode, tail, values)
        inner, valid = _design(x.iloc[mask], x.iloc[~mask])
        np.savez(work / "validation.npz", train=inner, valid=valid, mask=mask)
    except ValueError as exc:
        return f"Cannot form an inner validation split: {exc}"
    return None


class CrossFit:
    """One cache for all requested scopes. No outer test inputs or labels are used."""

    def __init__(self, work, x, y, task, seed, mode, tail, values, models, tune):
        from .benchmark import _write_model_inputs

        self.work = work
        self.task = task
        self.parts = []
        self.features = {}
        self.labels = np.unique(y) if task == "classification" else None
        plan = crossfit_plan(y, task, seed, mode, tail, values)
        self.y = np.concatenate([y[b] for _, b in plan])
        work.mkdir()
        for i, (fit, hold) in enumerate(plan):
            directory = work / str(i)
            directory.mkdir()
            train = x.iloc[fit]
            error, _, width = _write_model_inputs(directory, train, x.iloc[hold], y[fit], task, models)
            tune_error = None
            if tune and TUNABLE.intersection(models):
                tune_error = validation_inputs(directory, train, y[fit], task, seed, mode, tail,
                                               values[fit] if values is not None else None)
            self.parts.append((len(fit), len(hold), width, dict(design_error=error, tune_error=tune_error)))

    def add(self, job, timeout):
        from .benchmark import _run_model, _prediction_values, RAW_MODELS, SEMANTIC_MODELS

        model = job["model"]
        for n_train, _, width, info in self.parts:
            if info["design_error"] and model not in RAW_MODELS | SEMANTIC_MODELS:
                raise ValueError(info["design_error"])
            check_model_limits(model, self.task, job["device"], n_train, width,
                               len(self.labels) if self.labels is not None else None)
        config = dict(job, distribution=False, oof_parts=[info for *_, info in self.parts])
        # A single isolated process per member amortizes import time over the inner folds.
        outputs = _run_model(self.work, config, timeout)["oof"]
        if len(outputs) != len(self.parts):
            raise ValueError("Incomplete cross-validation predictions.")
        features = []
        for (_, n, _, _), result in zip(self.parts, outputs):
            predicted, probabilities = _prediction_values(result, self.task, n, self.labels)
            if self.task == "classification":
                if probabilities is None:
                    raise ValueError("Classification stacking requires class probabilities.")
                features.append(probabilities)
            else:
                features.append(predicted)
        values = np.concatenate(features)
        if self.task == "classification":
            # Cross-entropy needs just the probability assigned to each observed
            # class. Never retain an n-by-class matrix between evaluations.
            true = np.searchsorted(self.labels, self.y)
            values = values[np.arange(len(true)), true]
        self.features[model] = values

    def fit(self, candidates, errors):
        from ._stack_math import fit_weights

        members = [m for m in candidates if m in self.features]
        skipped = {m: errors.get(m, "No compatible predictions.") for m in candidates if m not in members}
        if len(members) < 2:
            reason = " ".join(f"{m}: {why}" for m, why in skipped.items())
            raise ValueError(("Stacking requires two distinct models with complete out-of-fold predictions. "
                              + reason).strip())
        features = np.column_stack([self.features[m] for m in members])
        fit = fit_weights(self.task, self.y, features)
        return dict(fit, members=members, excluded=skipped, n_rows=len(self.y), n_splits=len(self.parts))


def stack_output(task, predictions, fit, labels, distribution):
    """Use the frozen layer on refitted member predictions."""
    from ._stack_math import combine

    features = np.stack([predictions[m] for m in fit["members"]], axis=1)
    values, quantiles = combine(task, features, fit, distribution=distribution)
    result = dict(device="cpu", members=fit["members"])
    if task == "classification":
        result.update(probabilities=values, predictions=labels[values.argmax(axis=1)], classes=list(labels))
    else:
        result["predictions"] = values
        if quantiles is not None:
            result["quantiles"] = quantiles
    return result
