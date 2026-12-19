"""One offline worker per catalog regressor and context size."""
import gc
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


def catalog_predictor(cfg, work):
    if __package__:
        from ._catalog_worker import run
    else:
        from _catalog_worker import run
    job = dict(model=cfg["model"], task="regression", target_name=cfg.get("target", "target"),
               seed=cfg["seed"], assets=cfg["catalog_assets"], device=cfg["device"],
               levels=[], distribution=False, tabcuq=True)
    # Avoid mutating the shared context or a fold through a third-party fit.
    def matrix(values):
        if hasattr(values, "iloc"):
            return values.reset_index(drop=True).copy(deep=True)
        return np.array(values, copy=True).reshape(len(values), -1)

    def predict(x, y, query):
        previous = Path.cwd()
        # AutoGluon and TabSTAR save checkpoints by default. Never let another
        # fold or another wild draw read these files or retain B copies.
        with TemporaryDirectory(dir=work, prefix="fit-") as directory:
            try:
                os.chdir(directory)
                result = run(job, matrix(x), y.copy(), matrix(query), Path(directory))
                return result["predictions"]
            finally:
                os.chdir(previous)
                if "torch" in sys.modules:
                    gc.collect()
                    if job["device"] == "cuda":
                        sys.modules["torch"].cuda.empty_cache()
                    elif job["device"] == "mps":
                        sys.modules["torch"].mps.empty_cache()
    return predict
