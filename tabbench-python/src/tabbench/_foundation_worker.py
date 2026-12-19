"""Inference entry point run in the selected, isolated torch environment."""

import json
from pathlib import Path
import sys

from _foundation_weights import DPT_CONFIG, checkpoint, file_hash, validate_custom


def _estimator(model, task, path, device, seed):
    if model == "tabicl":
        from tabicl import TabICLClassifier, TabICLRegressor
        cls = TabICLClassifier if task == "classification" else TabICLRegressor
        return cls(device=device, n_estimators=1, random_state=seed, model_path=str(path),
                   checkpoint_version=path.name, allow_auto_download=False, use_amp=False)
    from tabdpt import TabDPTClassifier, TabDPTRegressor
    cls = TabDPTClassifier if task == "classification" else TabDPTRegressor
    if model == "custom_tabdpt":
        from omegaconf import OmegaConf
        from safetensors import safe_open
        from tabdpt.model import TabDPTModel

        # Fine-tunes supply tensors only. Build the known architecture from our
        # pinned configuration, ignoring all metadata supplied with the upload.
        class LocalTabDPT(cls):
            def _load_model(self):
                self.path = self.model_weight_path
                config = OmegaConf.create({"env": {"device": self.device},
                                           "training": {"dropout": 0.0}, "model": DPT_CONFIG})
                with safe_open(self.path, framework="pt", device="cpu") as weights:
                    state = {key: weights.get_tensor(key) for key in weights.keys()}
                self.model = TabDPTModel.load(state, config, self.use_flash, self.clip_sigma)

        cls = LocalTabDPT
    return cls(device=device, model_weight_path=str(path), compile=False, use_flash=False, verbose=False)


def run(work):
    import numpy as np
    import torch
    args = json.loads((work / "run.json").read_text(encoding="utf-8"))
    task, model, device, seed = (args[key] for key in ("task", "model", "device", "seed"))
    path = Path(args["weights"])
    if model == "custom_tabdpt":
        validate_custom(path)
    elif file_hash(path) != checkpoint(model, task)[2]:
        raise ValueError("Checkpoint SHA-256 verification failed. Prepare the model again.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in the selected runtime.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected runtime.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    np.random.seed(seed)
    with np.load(work / "input.npz", allow_pickle=False) as arrays:
        x, y, test = (arrays[key] for key in ("train", "target", "test"))
    estimator = _estimator(model, task, path, device, seed)
    estimator.fit(x, y)
    options = {} if model == "tabicl" else {"context_size": min(512, len(y)), "batch_size": 128, "seed": seed}
    if task == "classification":
        probabilities = np.asarray(estimator.predict_proba(test, **options), dtype=float)
        count = len(np.unique(y))
        if (probabilities.shape != (len(test), count) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("The checkpoint returned invalid class probabilities.")
        predictions = probabilities.argmax(axis=1)
        np.save(work / "probabilities.npy", probabilities, allow_pickle=False)
    else:
        if model != "tabicl":
            options["n_ensembles"] = 1
        levels = args.get("levels")
        if levels and model == "tabicl":
            outputs = estimator.predict(test, output_type=["mean", "quantiles"], alphas=levels)
            point, quantiles = outputs["mean"], outputs["quantiles"]
        elif levels:
            from tabdpt.bar_distribution import distribution_mean, distribution_quantiles
            distribution = estimator.predict(test, output_type="full", **options)
            point = distribution_mean(distribution)
            quantiles = np.column_stack(distribution_quantiles(distribution, levels))
        else:
            point = estimator.predict(test, **options)
        if levels:
            np.save(work / "quantiles.npy", quantiles, allow_pickle=False)
        predictions = np.asarray(point, dtype=float).reshape(-1)
        if len(predictions) != len(test) or not np.isfinite(predictions).all():
            raise ValueError("The checkpoint returned invalid target predictions.")
    np.save(work / "predictions.npy", predictions, allow_pickle=False)


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]))
    except Exception as error:
        sys.exit(f"Foundation inference failed: {error}")
