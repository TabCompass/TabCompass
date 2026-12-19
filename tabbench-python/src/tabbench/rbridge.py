"""File-based R interface to the same local engine used by the browser."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    from .__main__ import configure_process
    configure_process()

import pandas as pd

from .benchmark import run_benchmark
from ._tables import SOURCE_INDEX, read_table
from .prediction import make_recipe, predict_new_data
from .interpretation import interpret_model
from .data_checks import compare_data, inspect_data
from .catalog_adapters import prepare_catalog_model
from ._model_storage import model_storage, removal_plan, remove_model
from ._model_plan import model_plan, prepare_model
from .model_access import check_model_network
from ._release import diagnostics, release_info
from .inference import run_inference
from .foundation import device_options, foundation_status, model_cards, prepare_foundation
from ._runtime import prepare_runtime
from .tabm_adapter import prepare as prepare_tabm


def main(action, request_path, output_path):
    args = json.loads(Path(request_path).read_text(encoding="utf-8-sig"))
    if action in ("run", "interpret") or (action == "inference" and args.get("data") is not None):
        args["data"] = pd.DataFrame(args["data"])
        rows = args.pop("source_rows", None)
        if rows is not None:
            args["data"].index = pd.Index(rows, name=SOURCE_INDEX)
    if action == "run":
        previous = args.pop("previous_result", None)
        if previous is not None:
            args["previous_result"] = {"reuse_state": json.loads(previous)}
        result = run_benchmark(**args)
        # jsonlite otherwise simplifies 1-element vectors and numeric keys.
        result["reuse_state"] = json.dumps(result["reuse_state"], separators=(",", ":"))
        # Keep the nested, variable-length fold tables as separate lists in R.
        result["folds"] = {str(f["fold"]): f for f in result["folds"]}
        for key in ("scores", "predictions"):
            result[key] = json.loads(result[key].to_json(orient="records", double_precision=15))
    elif action == "recipe":
        settings = args["result"]
        settings["folds"] = [dict(fold=args["fold"], scores=pd.DataFrame(settings.pop("scores")),
                                  stacking=settings.pop("stacking", None))]
        result = make_recipe(**args)
    elif action == "interpret":
        result = interpret_model(**args)
    elif action == "inspect_data":
        result = inspect_data(pd.DataFrame(args["frame"]))
    elif action == "compare_data":
        result = compare_data(pd.DataFrame(args["train"]), pd.DataFrame(args["test"]), args["features"])
    elif action in ("dataset_status", "download_dataset", "remove_dataset"):
        from .datasets import download_dataset, remove_dataset, tab_datasets
        if action == "dataset_status":
            result = tab_datasets(True)[["id", "can_download", "download_bytes", "cached", "doi", "download"]].fillna("").to_dict("records")
        elif action == "download_dataset":
            result = download_dataset(**args)
        else:
            remove_dataset(**args)
            result = True
    elif action in ("read_table", "tab_dataset"):
        from .datasets import tab_dataset
        frame = (tab_dataset if action == "tab_dataset" else read_table)(**args)
        result = dict(data=json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15)),
                      source_rows=frame.index.tolist() if frame.index.name == SOURCE_INDEX else None)
    elif action == "predict":
        for part in ("train", "test"):
            args[part] = pd.DataFrame(args[part])
        result = predict_new_data(**args)
        result["predictions"] = json.loads(result["predictions"].to_json(orient="records", double_precision=15))
    elif action == "runtime":
        executable, device = prepare_runtime(**args)
        result = dict(executable=str(executable), device=device)
    else:
        call = {"check_model_network": check_model_network, "model_plan": model_plan, "prepare_model": prepare_model,
                "diagnostics": diagnostics, "release": release_info,
                "inference": run_inference, "status": foundation_status, "prepare": prepare_foundation,
                "cards": model_cards, "devices": device_options, "tabm": prepare_tabm,
                "storage": model_storage, "removal_plan": removal_plan, "remove_model": remove_model,
                "prepare_catalog": prepare_catalog_model}[action]
        result = call(**(args or {}))
        if action == "inference" and "results" in result:
            # Named lists keep each combination's curves intact in jsonlite.
            result["results"] = {f"{row['model']}@{row['context_size']}": row for row in result["results"]}
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as exc:
        sys.exit(str(exc))
