"""Portable numeric tabular models. Format v1 stores only JSON and numeric arrays."""

from hashlib import sha256
from io import BytesIO
import json
from math import prod
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from scipy.special import expit, softmax

from ._runtime import cache_root


MAX_BYTES = 32 * 1024 * 1024
ACTIVATIONS = {"identity", "relu", "tanh", "logistic"}


def _names(items, maximum):
    return (isinstance(items, list) and 1 <= len(items) <= maximum
            and all(isinstance(item, str) and 0 < len(item.strip()) <= 1024 for item in items)
            and len(set(items)) == len(items))


def _check(meta, arrays):
    if not isinstance(meta, dict) or meta.get("format") != "tabbench-dense-v1":
        raise ValueError("Expected a tabbench-dense-v1 model exported with export_custom_mlp().")
    features, classes = meta.get("features"), meta.get("classes")
    task, layers = meta.get("task"), meta.get("layers")
    if not _names(features, 100) or type(layers) is not int or not 1 <= layers <= 8:
        raise ValueError("Invalid feature names or number of model layers.")
    output = meta.get("output")
    if task == "regression" and classes is None and output == "identity":
        outputs = 1
    elif task == "classification" and _names(classes, 50) and len(classes) >= 2:
        if output == "logistic" and len(classes) == 2:
            outputs = 1
        elif output == "softmax":
            outputs = len(classes)
        else:
            raise ValueError("Classifier output activation does not match its classes.")
    else:
        raise ValueError("Model task, classes or output activation are invalid.")
    if meta.get("activation") not in ACTIVATIONS or type(meta.get("impute")) is not bool:
        raise ValueError("Invalid hidden activation or preprocessing configuration.")
    expected = {"center", "scale"} | ({"fill"} if meta["impute"] else set())
    for i in range(layers):
        expected.update((f"W{i}", f"b{i}"))
    if set(arrays) != expected or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Model arrays are missing, unexpected or non-finite.")
    width = len(features)
    for key in ("center", "scale", "fill"):
        if key in arrays and arrays[key].shape != (width,):
            raise ValueError("Stored preprocessing does not match the named inputs.")
    if (arrays["scale"] <= 0).any():
        raise ValueError("Scale values must be positive.")
    for i in range(layers):
        weights, bias = arrays[f"W{i}"], arrays[f"b{i}"]
        if (weights.ndim != 2 or weights.shape[0] != width or bias.shape != (weights.shape[1],)
                or not 1 <= weights.shape[1] <= 2048):
            raise ValueError("Model layer dimensions are incompatible.")
        width = weights.shape[1]
    if width != outputs:
        raise ValueError("Final layer does not match the declared prediction task.")


def _load(blob):
    # Check NPY headers against the actual ZIP entry lengths before NumPy can
    # allocate based on an untrusted shape. Object arrays are never loaded.
    arrays = {}
    try:
        with ZipFile(BytesIO(blob)) as bundle:
            infos = bundle.infolist()
            if not 1 <= len(infos) <= 20 or sum(i.file_size for i in infos) > MAX_BYTES:
                raise ValueError("The expanded model exceeds its file or size limit.")
            for entry in infos:
                name = entry.filename.removesuffix(".npy")
                if (entry.filename != name + ".npy" or name in arrays or not name.isalnum()
                        or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
                    raise ValueError("Invalid NPZ archive member.")
                with bundle.open(entry) as src:
                    version = np.lib.format.read_magic(src)
                    if version not in ((1, 0), (2, 0)):
                        raise ValueError("Unsupported NPY header version.")
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = reader(src)
                    if (not 1 <= len(shape) <= 2 or any(n < 1 for n in shape)
                            or prod(shape) * dtype.itemsize != entry.file_size - src.tell()):
                        raise ValueError("Invalid numeric model array dimensions.")
                    if name == "metadata":
                        if dtype != np.uint8 or len(shape) != 1 or shape[0] > 131072:
                            raise ValueError("Invalid model metadata.")
                    elif dtype.kind != "f" or dtype.itemsize not in (4, 8):
                        raise ValueError("Model weights must be numeric float32 or float64 arrays.")
                    raw = src.read()
                    arrays[name] = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran else "C")
        meta = json.loads(arrays.pop("metadata").tobytes().decode("utf-8"))
        _check(meta, arrays)
    except (BadZipFile, KeyError, UnicodeError, TypeError, OSError, EOFError) as exc:
        raise ValueError("Invalid portable model archive.") from exc
    return meta, arrays


def _read(path):
    with Path(path).open("rb") as stream:
        blob = stream.read(MAX_BYTES + 1)
    if len(blob) > MAX_BYTES:
        raise ValueError("The portable model exceeds 32 MiB.")
    return blob


def import_custom_mlp(path, cache_dir=None):
    """Validate and locally cache a portable model, addressed by its SHA-256."""
    blob = _read(path)
    meta, _ = _load(blob)
    digest = sha256(blob).hexdigest()
    folder = cache_root(cache_dir) / "custom" / "dense"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{digest}.npz"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        name = tmp.name
        tmp.write(blob)
    try:
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)
    return dict(path=str(dest), name=Path(path).name, sha256=digest, task=meta["task"],
                features=meta["features"], classes=meta["classes"],
                category="traditional" if meta["layers"] == 1 else "neural")


def export_custom_mlp(estimator, path, *, feature_names=None):
    """Export a fitted sklearn dense estimator and its fitted numeric preprocessing.

    Supports MLPClassifier, single-target MLPRegressor, LinearRegression and
    LogisticRegression. A Pipeline may start with a median SimpleImputer
    followed by a StandardScaler. Both preprocessing steps are optional.
    Fit on a named DataFrame or explicitly pass the raw training feature order.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(estimator)
    fitted_names = getattr(estimator, "feature_names_in_", None)
    if feature_names is None:
        feature_names = fitted_names
    if feature_names is None:
        raise ValueError("Pass feature_names in the same raw column order used during fitting.")
    features = list(feature_names)
    if (not _names(features, 100) or len(features) != estimator.n_features_in_
            or (fitted_names is not None and features != list(fitted_names))):
        raise ValueError("Provided feature names do not match the fitted input.")
    steps = [step for _, step in estimator.steps] if isinstance(estimator, Pipeline) else [estimator]
    fitted = steps.pop()
    width = len(features)
    arrays = {"center": np.zeros(width), "scale": np.ones(width)}
    if steps and isinstance(steps[0], SimpleImputer):
        imputer = steps.pop(0)
        if (imputer.strategy != "median" or imputer.add_indicator
                or not isinstance(imputer.missing_values, (float, np.floating))
                or not np.isnan(imputer.missing_values)):
            raise ValueError("Only median SimpleImputer for NaNs without missing indicators is supported.")
        arrays["fill"] = imputer.statistics_
    if steps and isinstance(steps[0], StandardScaler):
        scaler = steps.pop(0)
        arrays["center"] = scaler.mean_ if scaler.with_mean else np.zeros(width)
        arrays["scale"] = scaler.scale_ if scaler.with_std else np.ones(width)
    if steps:
        raise ValueError("Supported preprocessing order is median SimpleImputer then StandardScaler.")
    classification = isinstance(fitted, (MLPClassifier, LogisticRegression))
    classes = [str(label) for label in fitted.classes_] if classification else None
    activation = "identity"
    if isinstance(fitted, (MLPClassifier, MLPRegressor)):
        weights, biases = fitted.coefs_, fitted.intercepts_
        output, activation = fitted.out_activation_, fitted.activation
        if classification and getattr(fitted, "_label_binarizer").y_type_ == "multilabel-indicator":
            raise ValueError("Multilabel classification is not supported.")
    elif isinstance(fitted, LogisticRegression):
        coef = np.asarray(fitted.coef_, dtype=float).T
        intercept = np.broadcast_to(fitted.intercept_, (coef.shape[1],))
        multi = getattr(fitted, "multi_class", "auto")
        if len(classes) > 2 and (fitted.solver == "liblinear" or multi == "ovr"):
            raise ValueError("Multiclass logistic models require a multinomial softmax.")
        if len(classes) == 2 and multi == "multinomial":
            coef, intercept = 2 * coef, 2 * intercept
        weights, biases = [coef], [intercept]
        output = "logistic" if len(classes) == 2 else "softmax"
    elif isinstance(fitted, LinearRegression) and fitted.coef_.ndim == 1:
        weights, biases = [fitted.coef_[:, None]], [np.atleast_1d(fitted.intercept_)]
        output = "identity"
    else:
        raise ValueError("Expected a supported single-target sklearn linear model or MLP.")
    meta = dict(format="tabbench-dense-v1", features=features, classes=classes,
                layers=len(weights), task="classification" if classification else "regression",
                activation=activation, output=output, impute="fill" in arrays)
    for i, (weight, bias) in enumerate(zip(weights, biases)):
        arrays[f"W{i}"], arrays[f"b{i}"] = weight, bias
    arrays = {key: np.asarray(value, dtype=float) for key, value in arrays.items()}
    _check(meta, arrays)
    if sum(a.nbytes for a in arrays.values()) > MAX_BYTES:
        raise ValueError("Model is too large to export.")
    metadata = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    buf = BytesIO()
    np.savez_compressed(buf, metadata=metadata, **arrays)
    blob = buf.getvalue()
    if len(blob) > MAX_BYTES:
        raise ValueError("Model is too large to export.")
    _load(blob)
    Path(path).write_bytes(blob)
    return str(path)


def predict_custom_mlp(path, raw_names, values, task):
    meta, arrays = _load(_read(path))
    if meta["task"] != task or set(raw_names) != set(meta["features"]):
        raise ValueError("Uploaded model task or raw predictor names do not match this dataset.")
    x = np.asarray(values[:, [raw_names.index(n) for n in meta["features"]]], dtype=float)
    if np.isinf(x).any():
        raise ValueError("The uploaded model expects finite numeric predictors.")
    if np.isnan(x).any():
        if "fill" not in arrays:
            raise ValueError("Missing predictors require an imputer stored in the exported model.")
        x = np.where(np.isnan(x), arrays["fill"], x)
    x = (x - arrays["center"]) / arrays["scale"]
    for i in range(meta["layers"]):
        x = x @ arrays[f"W{i}"] + arrays[f"b{i}"]
        if i + 1 < meta["layers"]:
            activate = {"relu": lambda z: np.maximum(z, 0), "tanh": np.tanh, "logistic": expit}
            if meta["activation"] != "identity":
                x = activate[meta["activation"]](x)
    if not np.isfinite(x).all():
        raise ValueError("The uploaded model produced non-finite outputs.")
    probabilities = None
    if task == "regression":
        predicted = x[:, 0]
    else:
        if meta["output"] == "logistic":
            p = expit(x[:, 0])
            probabilities = np.column_stack((1 - p, p))
        else:
            probabilities = softmax(x, axis=1)
        predicted = np.asarray(meta["classes"])[probabilities.argmax(axis=1)]
    return dict(predictions=predicted.tolist(), probabilities=None if probabilities is None else probabilities.tolist(),
                classes=meta["classes"], device="cpu")
