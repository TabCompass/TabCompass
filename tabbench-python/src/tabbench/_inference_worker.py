"""TabCUQ for a conditional mean or split conformal for a future observation."""
import json
from pathlib import Path
from statistics import NormalDist
import sys
import time

import numpy as np


# Shared with validation and the model library. Only include estimators that can
# refit on each perturbed regression target, without access to held-out labels.
FOUNDATIONS = ("tabicl", "tabdpt", "kumo")
NETWORKS = ("mlp", "tabm")
BOOSTERS = ("xgboost", "catboost")
CLASSICAL = ("linear", "logistic_ridge", "lasso", "elastic_net", "tree", "knn",
             "random_forest", "extra_trees", "boosting", "kernel_svm", "sklearn_mlp")
CORE_MODELS = ("kernel", *FOUNDATIONS, *CLASSICAL, *BOOSTERS, *NETWORKS)
if __package__:
    # Resolve from the same task registry as evaluation. Worker interpreters
    # need only NumPy and the selected adapter, not the entire web package.
    from .catalog_adapters import OPTIONAL, supports_task
    CATALOG_MODELS = tuple(key for key in OPTIONAL if supports_task(key, "regression"))
    UQ_MODELS = (*CORE_MODELS, *CATALOG_MODELS)

SCENARIOS = {
    "sine_mean": ("正弦演示 · 异方差", "Sine demo · heteroskedastic", "sin(πx) + 0.5x", "(0.3 + 0.2|x|)Z"),
    "U1": ("线性 · 正态噪声", "Linear · Gaussian", "x", "Z"),
    "U2": ("二次 · 正态噪声", "Quadratic · Gaussian", "x²", "Z"),
    "U3": ("线性 · 双峰噪声", "Linear · bimodal", "x", "1.5U + Z"),
    "U4": ("线性 · 异方差", "Linear · heteroskedastic", "x", "(1 + |x|)Z"),
    "U5": ("绝对值 · 正态噪声", "Absolute value · Gaussian", "|x|", "Z"),
    "U6": ("正弦 · 正态噪声", "Sine · Gaussian", "sin(πx)", "Z"),
    "U7": ("阶跃 · 正态噪声", "Step · Gaussian", "2·𝟙{x ≥ 0} − 1", "Z"),
    "U8": ("二次 · 异方差", "Quadratic · heteroskedastic", "x²", "(1 + |x|)Z"),
}


def mean_curve(x, scenario="sine_mean"):
    if scenario in ("U1", "U3", "U4"):
        return x
    if scenario in ("U2", "U8"):
        return x ** 2
    if scenario == "U5":
        return np.abs(x)
    if scenario == "U6":
        return np.sin(np.pi * x)
    if scenario == "U7":
        return np.where(x >= 0, 1., -1.)
    return np.sin(np.pi * x) + 0.5 * x


def interval(estimate, draws, confidence=.95):
    se = np.std(draws, axis=0, ddof=1)
    cushion = np.max(np.abs(draws - estimate), axis=0)
    return _bounds(estimate, se, cushion, confidence)


def _bounds(estimate, se, cushion, confidence):
    radius = NormalDist().inv_cdf((1 + confidence) / 2) * se + cushion
    return estimate - radius, estimate + radius, se, cushion


def _estimate(x, y, grid, predict, tick, fold_rng, wild_rng, b, confidence):
    """The same cross-fitting and wild perturbations apply to both data sources."""
    def fit(train_x, train_y, query):
        values = np.asarray(predict(train_x, train_y, query), dtype=float).reshape(-1)
        if len(values) != len(query) or not np.isfinite(values).all():
            raise ValueError("The model returned invalid conditional means.")
        tick()
        return values

    estimate = fit(x, y, grid)
    n = len(y)
    oof = np.empty(n)
    for held in np.array_split(fold_rng.permutation(n), 5):
        train = np.ones(n, dtype=bool)
        train[held] = False
        if hasattr(x, "iloc"):
            oof[held] = fit(x.iloc[train], y[train], x.iloc[held])
        else:
            oof[held] = fit(x[train], y[train], x[held])
    residual = y - oof
    residual -= residual.mean()
    def draw():
        pseudo_y = oof + wild_rng.choice([-1, 1], size=n) * residual
        return fit(x, pseudo_y, grid)

    if x.ndim == 1:
        # Keep the simulation's original numerical reduction order.
        draws = np.empty((b, len(grid)))
        for i in range(b):
            draws[i] = draw()
        return estimate, interval(estimate, draws, confidence)

    # A real table can have thousands of queries. Welford's online variance
    # and the maximum deviation need only one vector apiece regardless of B.
    mean, m2, cushion = (np.zeros_like(estimate) for _ in range(3))
    for count in range(1, b + 1):
        values = draw()
        delta = values - mean
        mean += delta / count
        m2 += delta * (values - mean)
        cushion = np.maximum(cushion, np.abs(values - estimate))
    return estimate, _bounds(estimate, np.sqrt(m2 / (b - 1)), cushion, confidence)


def _conformal_bounds(cal_y, cal_prediction, prediction, confidence):
    """Use the finite-sample order statistic with no interpolation or clipping."""
    m = len(cal_y)
    if confidence not in (.90, .95, .99):
        raise ValueError("Unsupported coverage level.")
    k = ((m + 1) * round(100 * confidence) + 99) // 100
    if not 1 <= k <= m:
        raise ValueError("Too few calibration rows for a finite prediction interval.")
    if cal_y.shape != cal_prediction.shape or cal_y.ndim != 1 or prediction.ndim != 1:
        raise ValueError("Expected one numeric prediction for each row.")
    residuals = np.abs(cal_y - cal_prediction)
    if not np.isfinite(residuals).all():
        raise ValueError("Calibration errors must be finite.")
    radius = float(np.partition(residuals, k - 1)[k - 1])
    lower, upper = prediction - radius, prediction + radius
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Non-finite prediction interval. Check the scale of the target.")
    return lower, upper, radius, k


def _predict_intervals(x, y, grid, cal_y, predict, tick, rng, confidence):
    # Predict both sets in one call, with the roles hidden from the adapter.
    # In particular, no calibration outcome is passed to a model or encoder.
    order = rng.permutation(len(grid))
    combined = grid.iloc[order].reset_index(drop=True) if hasattr(grid, "iloc") else grid[order]
    predictions = np.asarray(predict(x, y, combined), dtype=float).reshape(-1)
    if predictions.size != len(grid) or not np.isfinite(predictions).all():
        raise ValueError("The model must return one finite prediction per row.")
    tick()
    values = np.empty_like(predictions)
    values[order] = predictions
    m = len(cal_y)
    low, high, radius, k = _conformal_bounds(cal_y, values[:m], values[m:], confidence)
    return values[m:], low, high, radius, k


def _conformal_rows(rows, predictions, low, high):
    return [dict(row=int(i), prediction=float(v), lower=float(l), upper=float(h))
            for i, v, l, h in zip(rows, predictions, low, high)]


def real_intervals(cfg, work, predict, tick):
    with np.load(work / "input.npz", allow_pickle=False) as table:
        x, y, grid, rows = (table[k] for k in ("x", "y", "grid", "rows"))
        if cfg.get("method") == "split_conformal":
            cal_y = table["calibration_y"]
    if cfg.get("semantic"):
        import pandas as pd
        x, grid = (pd.read_json(work / (part + ".json"), orient="split", convert_dates=False, dtype=False)
                   for part in ("context", "queries"))
    if cfg.get("method") == "split_conformal":
        if len(cal_y) != cfg["calibration_size"] or len(grid) != len(cal_y) + len(rows):
            raise ValueError("Invalid calibration or query size.")
        rng = np.random.default_rng(np.random.SeedSequence(cfg["seed"]).spawn(1)[0])
        pred, low, high, radius, k = _predict_intervals(x, y, grid, cal_y, predict, tick, rng, cfg["confidence"])
        return dict(target=cfg["target"], query_size=len(rows), nominal=cfg["confidence"],
                    radius=radius, calibration_rank=k, mean_width=2 * radius,
                    curve=_conformal_rows(rows, pred, low, high))
    fold_rng, wild_rng = map(np.random.default_rng, np.random.SeedSequence(cfg["seed"]).spawn(2))
    _, (low, high, _, _) = _estimate(x, y, grid, predict, tick, fold_rng, wild_rng, cfg["bootstrap"], cfg["confidence"])
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Non-finite interval bounds. Check the scale of the target.")
    return dict(target=cfg["target"], query_size=len(grid), nominal=cfg["confidence"],
                curve=[dict(row=int(row), lower=float(l), upper=float(h)) for row, l, h in zip(rows, low, high)])


def _sample(rng, n, scenario):
    demo = scenario == "sine_mean"
    x = rng.uniform(-1, 1, n) if demo else rng.normal(size=n)
    noise = rng.normal(size=n)
    if demo:
        noise *= .3 + .2 * np.abs(x)
    elif scenario in ("U4", "U8"):
        noise *= 1 + np.abs(x)
    elif scenario == "U3":
        noise += 1.5 * rng.choice([-1, 1], size=n)
    return x, mean_curve(x, scenario) + noise


def _simulate_conformal(cfg, predict, tick):
    n, m, q = cfg["context_size"], cfg["calibration_size"], cfg["query_size"]
    hits, total_width = 0, 0.
    # Shared random streams keep the calibration and test samples identical
    # across models and context sizes. No fixed grid or latent mean is scored.
    for rep, sequence in enumerate(np.random.SeedSequence(cfg["seed"]).spawn(cfg["repetitions"])):
        train, calibration, test, order = map(np.random.default_rng, sequence.spawn(4))
        x, y = _sample(train, n, cfg["scenario"])
        cal_x, cal_y = _sample(calibration, m, cfg["scenario"])
        qx, observed = _sample(test, q, cfg["scenario"])
        grid = np.concatenate((cal_x, qx))
        pred, low, high, radius, k = _predict_intervals(
            x, y, grid, cal_y, predict, tick, order, cfg["confidence"])
        covered = (low <= observed) & (observed <= high)
        hits += int(covered.sum())
        total_width += 2 * radius
        if rep == 0:
            rows = _conformal_rows(range(1, q + 1), pred, low, high)
            for i, point in enumerate(rows):
                point.update(x=float(qx[i]), actual=float(observed[i]), covered=bool(covered[i]))
            first_radius = radius
    total = q * cfg["repetitions"]
    return dict(curve=rows, query_size=q, nominal=cfg["confidence"], radius=first_radius,
                calibration_rank=k, covered_count=hits, observation_count=total,
                empirical_coverage=hits / total, mean_width=total_width / cfg["repetitions"])


def simulate(cfg, predict, tick):
    if cfg.get("method") == "split_conformal":
        return _simulate_conformal(cfg, predict, tick)
    n, b, repeats = (cfg[k] for k in ("context_size", "bootstrap", "repetitions"))
    scenario = cfg.get("scenario", "sine_mean")
    confidence = cfg.get("confidence", .95)
    demo = scenario == "sine_mean"
    grid = np.linspace(-1, 1, 41) if demo else np.linspace(-3, 3, 20)
    truth = mean_curve(grid, scenario)
    hits = np.zeros(grid.size, dtype=int)
    widths = np.zeros(grid.size)
    for rep, sequence in enumerate(np.random.SeedSequence(cfg["seed"]).spawn(repeats)):
        data_rng, fold_rng, wild_rng = map(np.random.default_rng, sequence.spawn(3))
        x, y = _sample(data_rng, n, scenario)

        estimate, (low, high, se, cushion) = _estimate(x, y, grid, predict, tick, fold_rng, wild_rng, b, confidence)
        hits += (low <= truth) & (truth <= high)
        widths += high - low
        if rep == 0:
            rows = [dict(x=float(q), truth=float(t), estimate=float(m), lower=float(l), upper=float(h),
                         bootstrap_se=float(s), bias_cushion=float(r))
                    for q, t, m, l, h, s, r in zip(grid, truth, estimate, low, high, se, cushion)]
            context = [dict(x=float(a), y=float(c)) for a, c in zip(x, y)]
    for row, count, width in zip(rows, hits, widths):
        row.update(covered_contexts=int(count), coverage=float(count / repeats), mean_width=float(width / repeats))
    return dict(curve=rows, first_context=context, nominal=confidence, mean_pointwise_coverage=float(hits.mean() / repeats),
                mean_width=float(widths.mean() / repeats))


def predictor(cfg, work=None):
    model = cfg["model"]
    if "catalog_assets" in cfg and model not in ("kumo_medium", "kumo_large"):
        if __package__:
            from ._uq_catalog import catalog_predictor
        else:
            from _uq_catalog import catalog_predictor
        return catalog_predictor(cfg, work)
    if model == "kernel":
        cached_x = cached_query = cached_weights = None
        def smooth(x, y, query):
            nonlocal cached_x, cached_query, cached_weights
            if x is cached_x and query is cached_query:
                return cached_weights @ y
            if x.ndim == 1:
                # Retain the simulation's fixed bandwidth in x units.
                logits = -.5 * ((query[:, None] - x) / .15) ** 2
            else:
                # Scott's bandwidth in standardized coordinates. Pairwise
                # squared distances need no query × context × feature tensor.
                h = len(x) ** (-1 / (4 + x.shape[1]))
                logits = query @ x.T
                # A query-only term cancels in the normalized kernel weights.
                logits -= .5 * np.einsum("ij,ij->i", x, x)
                logits /= h * h
                logits -= logits.max(axis=1, keepdims=True)
                np.exp(logits, out=logits)
                logits /= logits.sum(axis=1, keepdims=True)
                # Only the responses change between wild draws. Keep the
                # full-context weights while computing the five smaller fits.
                if cached_x is None:
                    cached_x, cached_query, cached_weights = x, query, logits
                return logits @ y
            w = np.exp(logits - logits.max(axis=1, keepdims=True))
            return (w @ y) / w.sum(axis=1)
        return smooth

    if model in CLASSICAL or model in BOOSTERS:
        if __package__:
            from ._estimators import _baseline, booster
        else:
            from _estimators import _baseline, booster
        seed = cfg["seed"]

        def predict_classical(x, y, query):
            if model in BOOSTERS:
                factory, options, depth_key = booster(model, False, seed)
                estimator = factory(**options, **{depth_key: 4})
            else:
                estimator = _baseline(model, "regression", seed, len(y))
            estimator.fit(x.reshape(len(x), -1), y)
            return estimator.predict(query.reshape(len(query), -1))
        return predict_classical

    if model in NETWORKS:
        from _resnet import fit_network

        def predict_net(x, y, query):
            result = fit_network(x.reshape(len(x), -1), y, query.reshape(len(query), -1),
                                 "regression", cfg["seed"], cfg["device"], model)
            return result["predictions"]
        return predict_net

    import torch
    from _foundation_weights import file_hash
    path, device, seed = Path(cfg["weight_path"]), cfg["device"], cfg["seed"]
    if "sha256" in cfg and file_hash(path) != cfg["sha256"]:
        raise ValueError("Checkpoint SHA-256 verification failed.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if model in ("kumo", "kumo_medium", "kumo_large"):
        import pandas as pd
        import sdm
        size = "small" if model == "kumo" else model.removeprefix("kumo_")
        network = sdm.models.KumoTabular(task="regression", size=size, pretrained=False, device="meta")
        network.models["regression"].load_state_dict(torch.load(path, weights_only=True, map_location=device), assign=True)
        network.eval()

        def tensor(values, name):
            df = pd.DataFrame({name: values}) if values.ndim == 1 else pd.DataFrame(
                values, columns=[f"{name}{i}" for i in range(values.shape[1])])
            return sdm.TableTensor.from_pandas(df=df, stypes={k: "numerical" for k in df}, device=device)

        def predict_kumo(x, y, query):
            torch.manual_seed(seed)
            np.random.seed(seed)
            with torch.inference_mode():
                answer = network(x_context=tensor(x, "x"), y_context=tensor(y, "y"), x_query=tensor(query, "x"), num_estimators=1)
            names = list(answer.columns[sdm.Stype.numerical])
            lookup = {key: i for i, key in enumerate(names)}
            quantiles = answer.numerical[:, [lookup[f"q{i:03d}"] for i in range(1, 1000)]].detach().cpu().numpy().astype(float)
            # Integrate the quantile function, extending its end values to 0 and 1.
            return (quantiles.sum(axis=1) + .5 * (quantiles[:, 0] + quantiles[:, -1])) / 1000
        return predict_kumo

    from _foundation_worker import _estimator
    estimator = _estimator(model, "regression", path, device, seed)

    def predict_fm(x, y, query):
        torch.manual_seed(seed)
        np.random.seed(seed)
        estimator.fit(x.reshape(len(x), -1), y)
        options = {} if model == "tabicl" else dict(n_ensembles=1, context_size=min(512, len(y)), batch_size=128, seed=seed)
        return estimator.predict(query.reshape(len(query), -1), **options)
    return predict_fm


def main(work):
    cfg = json.loads((work / "job.json").read_text(encoding="utf-8"))
    if "catalog_assets" in cfg:
        import os
        from _catalog_worker import offline
        sys.addaudithook(offline)
        os.chdir(work)
    completed, last = 0, 0.
    with (work / "progress").open("a", encoding="ascii") as progress:
        def tick():
            nonlocal completed, last
            completed += 1
            now = time.monotonic()
            if now - last >= .25 or completed == cfg["total"]:
                progress.write(f"{completed}\n")
                progress.flush()
                last = now
        if cfg["scenario"] == "real":
            result = real_intervals(cfg, work, predictor(cfg, work), tick)
        else:
            result = simulate(cfg, predictor(cfg, work), tick)
    (work / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
