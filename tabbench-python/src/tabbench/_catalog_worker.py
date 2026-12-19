"""Local protocol for separately installed third-party estimators."""
import ipaddress
import json
import os
from pathlib import Path
import sys

import numpy as np


def offline(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
        if host == "localhost":
            return
        try:
            if ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
        raise PermissionError("External network access is disabled during local evaluation.")


def run(job, train, target, test, work):
    if __package__:
        from ._catalog_estimators import predict
    else:
        from _catalog_estimators import predict
    classification = job["task"] == "classification"
    labels, y = np.unique(target, return_inverse=True) if classification else (None, target.astype(float))
    if classification and job["model"] in ("sap_rpt_1_oss", "tabstar_v1_1"):
        y = target
    assets = job["assets"]
    if "hub" in assets:
        os.environ["HF_HUB_CACHE"] = assets["hub"]
    if assets.get("restricted_load"):
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    if isinstance(train, np.ndarray):
        train, test = train.astype("float32"), test.astype("float32")
    values = predict(job, train, y, test, work)
    extra = {}
    if job.get("levels"):
        values, quantiles = values
        quantiles = np.asarray(quantiles)
        if quantiles.shape != (len(test), len(job["levels"])) or not np.isfinite(quantiles).all():
            raise ValueError("Unexpected predictive quantiles.")
        extra["quantiles"] = quantiles.tolist()
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("The model returned non-finite predictions.")
    if classification:
        if (values.shape != (len(test), len(labels)) or np.any(values < 0) or
                not np.allclose(values.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Unexpected class probability shape or values.")
        values = values.astype(float)
        values /= values.sum(axis=1, keepdims=True)
        return dict(classes=labels.tolist(), predictions=labels[values.argmax(axis=1)].tolist(),
                    probabilities=values.tolist(), device=job["device"])
    if values.shape not in ((len(test),), (len(test), 1)):
        raise ValueError("Unexpected regression result dimensions.")
    return dict(predictions=values.reshape(-1).astype(float).tolist(), device=job["device"], **extra)


def probe(job, work):
    rng = np.random.default_rng(job["seed"])
    x = rng.normal(size=(156, 6))
    y = np.digitize(x[:, 0], [-0.4, 0.4]) if job["task"] == "classification" else x[:, 0] + x[:, 1]
    return run(job, x[:144], y[:144], x[144:], work)


def main(action, work):
    if action == "evaluate":
        sys.addaudithook(offline)
        job = json.loads((work / "catalog-job.json").read_text(encoding="utf-8"))
        if job["model"] in ("sap_rpt_1_oss", "tabstar_v1_1"):
            import pandas as pd
            frames = [pd.read_json(work / f"catalog-{part}.json", orient="split", convert_dates=False, dtype=False)
                      for part in ("train", "test")]
            result = run(job, frames[0], np.load(work / "catalog-target.npy", allow_pickle=False), frames[1], work)
        else:
            with np.load(work / "data.npz", allow_pickle=False) as data:
                result = run(job, data["train"], data["y"], data["test"], work)
        (work / "catalog-output.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return
    job = json.loads((work / "setup.json").read_text(encoding="utf-8"))
    receipt = work / "receipt.json"
    if action == "prepare":
        from _catalog_assets import prepare_assets
        record = prepare_assets(job)
        receipt.write_text(json.dumps(record), encoding="utf-8")
    elif action in ("verify", "verify_mps"):
        sys.addaudithook(offline)
        if action == "verify_mps":
            import torch
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS is unavailable.")
            job["device"] = "mps"
        record = json.loads(receipt.read_text(encoding="utf-8"))
        run_dir = work / action
        run_dir.mkdir()
        os.chdir(run_dir)
        probe(dict(job, assets=record["assets"]), run_dir)
    else:
        raise ValueError("Unknown catalog operation.")


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]))
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
