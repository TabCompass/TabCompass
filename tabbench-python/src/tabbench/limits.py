"""Input limits enforced by the local model adapters and their pinned checkpoints."""

import os

from .catalog_adapters import catalog_status


def model_limits(task):
    """Return limits for a single fit. Omitted keys have no known hard limit.

    Rows exclude the test set. Columns count the actual encoded training
    features after dropping constant and reference levels.
    """
    if task not in ("classification", "regression"):
        raise ValueError("Choose classification or regression.")

    # TabPFN 10.3.0: inference_config.py for v2 and v2.5, the inference
    # configuration in the pinned checkpoint for v2.6 and newer.
    limits = {
        "tabpfn_v2": dict(max_rows=10_000, max_features=500, max_classes=10),
        "tabpfn_2_5": dict(max_rows=50_000, max_features=2_000, max_classes=10),
        "tabpfn_2_6": dict(max_rows=100_000, max_features=2_000, max_classes=10),
        "tabpfn_3": dict(max_rows=1_000_000, max_features=2_000, max_classes=160),
        "tabpfn_3_5": dict(max_rows=1_000_000, max_features=20_000, max_classes=160),
        "tabpfn_3_5_fast": dict(max_rows=1_000_000, max_features=20_000, max_classes=160),
    }
    allow_cpu = os.getenv("TABPFN_ALLOW_CPU_LARGE_DATASET", "").strip().lower()
    for name, bound in limits.items():
        if allow_cpu not in {"1", "true", "yes", "on", "y", "t"}:
            bound["max_cpu_rows"] = 5_000 if name.startswith("tabpfn_3") else 1_000
        if task == "regression":
            del bound["max_classes"]
    if task == "classification":
        limits.update(
            tabforestpfn=dict(max_features=100, max_classes=10),
            mothernet=dict(max_classes=10),
            tabpfnmix_1_0=dict(max_classes=10),
            mitra_v2=dict(max_classes=10),
        )
    from ._finetune import TUNED
    limits.update({key: limits[base] for key, base in TUNED.items() if base in limits})
    return limits


def check_model_limits(model, task, device, n_train, n_features, n_classes):
    """Skip an incompatible model without aborting the rest of the run."""
    from ._finetune import TUNED
    model = TUNED.get(model, model)
    limits = model_limits(task).get(model)
    if not limits:
        return
    for key, size, label in (
        ("max_rows", n_train, "training rows"),
        ("max_features", n_features, "encoded features"),
        ("max_classes", n_classes, "training classes"),
        ("max_cpu_rows", n_train, "training rows on CPU"),
    ):
        maximum = limits.get(key)
        if maximum is None or size is None or size <= maximum:
            continue
        if key == "max_cpu_rows":
            actual = catalog_status(model, task)["device"] if device == "auto" else device
            if actual != "cpu":
                continue
        raise NotImplementedError(f"{model} supports up to {maximum:,} {label}. This fit has {size:,}.")
