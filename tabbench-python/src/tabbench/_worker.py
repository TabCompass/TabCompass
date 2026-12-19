"""One local fit-and-predict job. The parent enforces the deadline."""

import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from ._estimators import _baseline, booster
from .distribution import LEVELS, QUANTILE_METRICS, brier_rows
from ._stacking import TUNABLE


def _boosted(work, job, train, y, test):
    from .benchmark import _score_result
    from ._validation import MINIMIZE

    classification = job["task"] == "classification"
    labels, target = np.unique(y, return_inverse=True) if classification else (None, y)
    if job["model"] in ("xgboost", "catboost"):
        estimator, base, depth_key = booster(job["model"], classification, job["seed"])
    else:
        def estimator(**params):
            return _baseline(job["model"], job["task"], job["seed"], len(y)).set_params(**params)
        base, depth_key = {}, "max_depth"
    depth, details = job["options"].get("depth", 4), {}
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 16:
        raise ValueError("depth must be an integer from 1 to 16.")
    if job["tune"]:
        metric = job["primary_metric"]
        # A point-only tree cannot optimize a distribution score. Report this
        # surrogate explicitly and keep ranking on the requested metric.
        if metric in ("crps", *QUANTILE_METRICS):
            metric = "mae"
        skip = job.get("tune_error")
        if not skip:
            with np.load(work / "validation.npz", allow_pickle=False) as v:
                inner, valid, mask = v["train"], v["valid"], v["mask"]
            if classification and len(np.unique(target[mask])) < len(labels):
                skip = "The inner training split lacks a class."
        if not skip:
            trials = []
            for candidate in (2, 4, 6):
                fit = estimator(**base, **{depth_key: candidate}).fit(inner, target[mask])
                if classification:
                    values = fit.predict_proba(valid)
                    trial = dict(predictions=labels[values.argmax(axis=1)], probabilities=values, classes=labels)
                else:
                    trial = dict(predictions=fit.predict(valid).reshape(-1))
                _, metrics, proba = _score_result(y[~mask], trial, job["task"], labels)
                score = (brier_rows(y[~mask], proba["values"], proba["classes"]).mean()
                         if metric == "brier" else metrics[metric])
                # A shallow tree may be constant even when a deeper one is not.
                if np.isfinite(score):
                    trials.append((float(score), candidate))
            if not trials:
                skip = f"{metric} is undefined on the validation split."
        if skip:
            if job["tune"] != "auto":
                raise ValueError(skip)
            warnings.warn(f"Automatic tuning skipped. {skip}")
            return _evaluate(work, dict(job, tune=False))
        value, depth = min(trials, key=lambda t: t[0] if metric in MINIMIZE else -t[0])
        details = dict(tuned_depth=depth, validation_metric=metric, validation_score=value)
    fitted = estimator(**base, **{depth_key: depth}).fit(train, target)
    if job.get("shap") and job["model"] == "xgboost":
        from xgboost import DMatrix
        values = fitted.get_booster().predict(DMatrix(test), pred_contribs=True, strict_shape=True)
        return dict(contributions=values.tolist(), classes=None if labels is None else labels.tolist(), device="cpu")
    if classification:
        probabilities = fitted.predict_proba(test)
        return dict(predictions=labels[probabilities.argmax(axis=1)].tolist(), classes=labels.tolist(),
                    probabilities=probabilities.tolist(), device="cpu", **details)
    return dict(predictions=fitted.predict(test).reshape(-1).tolist(), device="cpu", **details)


def _evaluate(work, job):
    from .catalog_adapters import OPTIONAL, evaluate_catalog
    model, task, seed = job["model"], job["task"], job["seed"]
    from ._finetune import TUNED, run_tuned
    if model in TUNED:
        from .distribution import QUANTILE_MODELS
        quantiles = model in QUANTILE_MODELS and task == "regression" and job["distribution"]
        return run_tuned(model, task, job["device"], job["options"].get("weights_path"),
                         work=work, seed=seed, levels=LEVELS.tolist() if quantiles else (),
                         target_name=job.get("target_name", "target"))
    if model in OPTIONAL:
        if OPTIONAL[model] in ("kumo", "tabpfn") and task == "regression" and job["distribution"]:
            job["levels"] = LEVELS.tolist()
        return evaluate_catalog(work, job)
    if model == "custom_fm":
        from .custom_fm import predict
        path = job["options"].get("weights_path")
        if not path:
            raise ValueError("Choose an ONNX file for your trained FM.")
        return predict(path, work, task, job.get("design_error"))
    if model == "custom_mlp":
        from .custom_mlp import predict_custom_mlp
        path = job["options"].get("weights_path")
        if not path:
            raise ValueError("Select an exported portable model (.npz).")
        with np.load(work / "raw-test.npz", allow_pickle=False) as data:
            return predict_custom_mlp(path, data["columns"].tolist(), data["test"], task)
    with np.load(work / "data.npz", allow_pickle=False) as data:
        train, y, test = data["train"], data["y"], data["test"]
    if model in ("xgboost", "catboost") or (model in TUNABLE and (job["tune"] or "depth" in job["options"])):
        return _boosted(work, job, train, y, test)
    if model in {"tabicl", "tabdpt", "custom_tabdpt", "kumo"}:
        from .foundation import predict_foundation
        return predict_foundation(train, y, test, task, seed=seed, model=model,
                                  device=job["device"], return_details=True,
                                  quantile_levels=LEVELS.tolist() if job["distribution"] and task == "regression" else None,
                                  **job["options"])
    if model in ("mlp", "tabm"):
        from .foundation import resolve_runtime
        python, device = resolve_runtime(job["device"], model=model)
        script = Path(__file__).with_name("_resnet.py")
        subprocess.run([str(python), str(script), str(work), task, str(seed), device, model], check=True)
        return json.loads((work / "resnet.json").read_text(encoding="utf-8"))
    fitted = _baseline(model, task, seed, len(train)).fit(train, y)
    output = dict(predictions=fitted.predict(test).tolist(), device="cpu", classes=None, probabilities=None)
    if task == "classification":
        output.update(classes=fitted.classes_.tolist(), probabilities=fitted.predict_proba(test).tolist())
    elif model == "knn" and job["distribution"]:
        neighbors = fitted.kneighbors(test, return_distance=False)
        output["quantiles"] = np.quantile(y[neighbors], LEVELS, axis=1, method="inverted_cdf").T
    return output


def main():
    work, model = Path(sys.argv[1]), sys.argv[2]
    job = json.loads((work / f"{model}.json").read_text(encoding="utf-8"))
    try:
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            parts = job.pop("oof_parts", None)
            if parts is None:
                result = _evaluate(work, job)
            else:
                results = []
                for index, overrides in enumerate(parts):
                    row = _evaluate(work / str(index), {**job, **overrides})
                    results.append({k: row.get(k) for k in ("predictions", "classes", "probabilities")})
                result = dict(oof=results)
        if "quantiles" in result:
            np.save(work / f"{model}-quantiles.npy", result.pop("quantiles"), allow_pickle=False)
        result["message"] = " ".join(dict.fromkeys(str(item.message) for item in notices))
    except Exception as exc:
        # Nested process errors also appear in the parent's per-job log.
        result = {"error": str(exc)}
    (work / f"{model}-result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
