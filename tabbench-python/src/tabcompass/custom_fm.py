"""Portable local inference for user-trained tabular models in ONNX format."""
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ._foundation_weights import file_hash
from ._runtime import cache_root

MAX_BYTES = 512 * 1024 ** 2


def _names(value, field):
    if (not isinstance(value, list) or not value or
            any(not isinstance(v, str) or not v.strip() for v in value) or len(set(value)) != len(value)):
        raise ValueError(f"{field} must contain unique, nonempty strings.")
    return value


def _inspect(model):
    import onnx
    from onnx.external_data_helper import _get_all_tensors

    if any(t.data_location == onnx.TensorProto.EXTERNAL or t.external_data for t in _get_all_tensors(model)):
        raise ValueError("Export a single ONNX file with embedded weights (external_data=False).")
    onnx.checker.check_model(model)
    metadata = {p.key: p.value for p in model.metadata_props}
    task = metadata.get("tabbench_task")
    if task not in ("classification", "regression"):
        raise ValueError("Set tabbench_task with tabcompass.custom_fm.label_onnx().")
    feature_schema = json.loads(metadata.get("tabbench_features", "null"))
    features = None if feature_schema == "*" else _names(feature_schema, "tabbench_features")
    inputs = {v.name: v.type.tensor_type for v in model.graph.input}
    context = set(inputs) == {"x", "x_train", "y_train"}
    if not context and set(inputs) != {"x"}:
        raise ValueError("Use inputs x, or x + x_train + y_train for in-context prediction.")
    if features is None and not context:
        raise ValueError("Automatic feature encoding requires an in-context graph.")
    for name, spec in inputs.items():
        kind = onnx.TensorProto.INT64 if name == "y_train" and task == "classification" else onnx.TensorProto.FLOAT
        rank = 1 if name == "y_train" else 2
        if spec.elem_type != kind or len(spec.shape.dim) != rank:
            raise ValueError(f"Invalid type or rank for {name}. See the ONNX guide.")
        if rank == 2 and spec.shape.dim[1].HasField("dim_value"):
            if features is None or spec.shape.dim[1].dim_value != len(features):
                raise ValueError(f"The width of {name} differs from tabbench_features.")
    classes = None
    if task == "classification" and (not context or "tabbench_classes" in metadata):
        classes = _names(json.loads(metadata.get("tabbench_classes", "null")), "tabbench_classes")
    output = "probabilities" if task == "classification" else "predictions"
    if output not in {v.name for v in model.graph.output}:
        raise ValueError(f"Export a model output named {output}.")
    return dict(task=task, features=features, classes=classes, context=context)


def label_onnx(source, destination, *, task, features=None, classes=None):
    """Label an exported graph. Omit features for a variable-width in-context model."""
    import onnx

    model = onnx.load(source, load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props if not p.key.startswith("tabcompass_")}
    props.update(tabbench_task=task, tabbench_features=json.dumps("*" if features is None else list(features)))
    if classes is not None:
        props["tabbench_classes"] = json.dumps(list(classes))
    onnx.helper.set_model_props(model, props)
    _inspect(model)
    onnx.save(model, destination)


def import_custom_fm(path, cache_dir=None):
    import onnx

    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("Use a single ONNX file up to 512 MiB.")
    info = _inspect(onnx.load(path, load_external_data=False))
    digest = file_hash(path)
    folder = cache_root(cache_dir) / "custom"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / (digest + ".onnx")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        shutil.copyfile(path, partial)
        os.replace(partial, final)
    finally:
        partial.unlink(missing_ok=True)
    return dict(info, path=str(final), sha256=digest)


def predict(path, work, task, design_error=None):
    import onnx
    import onnxruntime as ort

    raw = Path(path).read_bytes()
    info = _inspect(onnx.load_from_string(raw))
    if task != info["task"]:
        raise ValueError("Dataset task differs from the ONNX model schema.")
    if info["features"] is None:
        if design_error:
            raise ValueError(design_error)
        with np.load(work / "data.npz", allow_pickle=False) as data:
            train, test, y = data["train"], data["test"], data["y"]
    else:
        if not (work / "raw-fm.npz").is_file():
            raise ValueError("This ONNX graph expects named raw numeric predictors only.")
        with np.load(work / "raw-fm.npz", allow_pickle=False) as data:
            columns = data["columns"].tolist()
            if set(columns) != set(info["features"]):
                raise ValueError("Dataset feature names differ from the ONNX model schema.")
            positions = [columns.index(name) for name in info["features"]]
            train, test, y = data["train"][:, positions], data["test"][:, positions], data["y"]
    feed = {"x": np.ascontiguousarray(test, dtype=np.float32)}
    labels = info["classes"] or np.unique(y).tolist()
    if task == "classification" and set(labels) != set(y):
        raise ValueError("Dataset class labels differ from the ONNX model vocabulary.")
    if info["context"]:
        feed["x_train"] = np.ascontiguousarray(train, dtype=np.float32)
        feed["y_train"] = (np.array([labels.index(value) for value in y], dtype=np.int64)
                           if task == "classification" else y.astype(np.float32))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
    key = "probabilities" if task == "classification" else "predictions"
    values, = session.run([key], feed)
    if task == "classification":
        if values.shape != (len(test), len(labels)):
            raise ValueError("Expected one probability column per class and one row per test case.")
        return dict(predictions=np.asarray(labels)[values.argmax(axis=1)].tolist(), classes=labels,
                    probabilities=values.tolist(), device="cpu")
    if values.shape not in ((len(test),), (len(test), 1)):
        raise ValueError("Expected one regression prediction per test row.")
    return dict(predictions=values.reshape(-1).tolist(), device="cpu")
