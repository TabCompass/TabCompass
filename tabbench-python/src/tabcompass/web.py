"""Loopback-only browser workbench for the Python and R entry points."""
import argparse
from contextlib import ExitStack
from time import monotonic
import csv
import json
from pathlib import Path
from queue import Queue
import secrets
import sqlite3
import tempfile
from threading import Event, Lock, Thread, Timer
from urllib.parse import urlsplit
import webbrowser
from weakref import finalize

import numpy as np
import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.serving import make_server, WSGIRequestHandler

from ._catalog_upload import WorkbenchRequest, configure_upload, prepare_selected
from .benchmark import run_benchmark
from . import _finetune
from .platform_support import OPTIONAL_CPU_MODELS, add_platform_status, import_custom_fm
from .prediction import PredictionInputError, predict_new_data
from .inference import parse_query_rows, run_inference
from ._inference_jobs import InferenceJobs
from ._inference_worker import UQ_MODELS, CATALOG_MODELS, CLASSICAL, FOUNDATIONS, NETWORKS, BOOSTERS
from .catalog_adapters import CPU, OPTIONAL
from ._session import Activity, desktop_prompt, singleton
from .distribution import QUANTILE_MODELS
from .datasets import model_library, tab_dataset, tab_datasets
from . import foundation
from .study import Experiments, fingerprint, export_script
from .data_checks import inspect_data, compare_data

from ._tables import DEFAULT_FILE_MIB, MIB, SOURCE_INDEX, _language, _text, file_limit, read_stream, read_table
from .limits import model_limits

DATA_LIMIT = DEFAULT_FILE_MIB * MIB
WEIGHT_LIMIT = 270_000_000


class _TemporaryCSV:
    """Keep a file open only while it is cached or has a download in flight."""
    def __init__(self, output):
        self.created = monotonic()
        self.shape = output.shape
        self.kinds = [dtype.kind for dtype in output.dtypes]
        self.handle = tempfile.TemporaryFile(mode="w+b")
        cleanup = finalize(self, self.handle.close)
        try:
            output.to_csv(self.handle, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL,
                          lineterminator="\r\n", chunksize=max(1, 100000 // len(output.columns)))
            self.handle.flush()
        except Exception:
            cleanup()
            raise


def _excel_prediction(export, chunks):
    """Build the workbook only on demand. A shared cached CSV stays available for retries."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.utils.exceptions import IllegalCharacterError
    rows, cols = export.shape
    if rows >= 1048576 or cols > 16384:
        raise ValueError(_text("结果超过 Excel 工作表上限，请使用 CSV。",
                               "The result exceeds Excel's worksheet limits. Use CSV."))
    book = Workbook(write_only=True)
    sheet = book.create_sheet("Predictions")
    sheet.freeze_panes = "A2"
    dest = tempfile.TemporaryFile(mode="w+b")
    try:
        with tempfile.TemporaryFile(mode="w+b") as src:
            for chunk in chunks():
                src.write(chunk)
            src.seek(0)
            for frame in pd.read_csv(src, header=None, encoding="utf-8-sig", dtype=str, na_filter=False,
                                     skip_blank_lines=False, chunksize=max(1, 50000 // cols)):
                for line in frame.itertuples(index=True, name=None):
                    cells = []
                    for kind, text in zip(export.kinds, line[1:]):
                        if not text:
                            cells.append(None)
                        elif line[0] and kind in "iuf" and not (kind in "iu" and len(text)>15):
                            cells.append(float(text))
                        elif line[0] and kind == "b":
                            cells.append(text == "True")
                        else:
                            if len(text)>32767 or ILLEGAL_CHARACTERS_RE.search(text):
                                raise IllegalCharacterError()
                            cell = WriteOnlyCell(sheet, value=text)
                            cell.data_type = "s"  # Never treat an uploaded string as a spreadsheet formula.
                            cells.append(cell)
                    sheet.append(cells)
        book.save(dest)
        dest.seek(0)
        return dest
    except IllegalCharacterError:
        book.save(dest)
        dest.close()
        raise ValueError(_text("有单元格超出 Excel 文本限制，请使用 CSV。",
                               "A cell exceeds Excel text limits. Use CSV.")) from None
    except Exception:
        dest.close()
        raise
    finally:
        book.close()


def _upload_limit():
    return file_limit(request.headers.get("X-TabCompass-File-MiB", DEFAULT_FILE_MIB))


def _read_data(list_first=False):
    dataset_id = request.form.get("dataset", "iris")
    if dataset_id != "upload":
        return tab_dataset(dataset_id, sample_rows=request.form.get("sample_rows"),
                           sample_seed=request.form.get("sample_seed", 42)), [], None
    return _read_upload(request.files.get("file"), request.form.get("sheet"), list_first=list_first)


def _read_upload(upload, requested_sheet, role="evaluation", list_first=False, *, sampling=None):
    if not upload or not upload.filename:
        raise ValueError(_text("请先选择数据文件。", "Choose a data file first."))
    settings = request.form if sampling is None else sampling
    return read_stream(upload.stream, upload.filename, requested_sheet, role, list_first,
                       file_limit_mib=_upload_limit(), sample_rows=settings.get("sample_rows"),
                       sample_seed=settings.get("sample_seed", 42))


def _sample_info(frame):
    return dict(original_n=frame.attrs.get("original_n", len(frame)),
                sample_rows=frame.attrs.get("sample_rows"), sample_seed=frame.attrs.get("sample_seed", 42),
                file_limit_mib=frame.attrs.get("file_limit_mib", DEFAULT_FILE_MIB))


def _target_profile(series):
    if pd.api.types.is_numeric_dtype(series):
        values = series[np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))]
        classes = values.value_counts()
        finite = True
    else:
        present = series.notna() & series.astype("string").str.strip().ne("").fillna(False)
        values = series[present]
        classes = values.astype(str).value_counts()
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite = bool(np.isfinite(numeric).all())
    singleton = str(classes.index[-1])[:80] if len(classes) and classes.iloc[-1] == 1 and len(classes) <= 50 else None
    return dict(singleton=singleton, rows=len(values), classes=len(classes),
                binary_labels=sorted(map(str, classes.index)) if len(classes) == 2 else None,
                min_class=int(classes.min()) if len(classes) else 0,
                finite_numeric=finite, class_counts=classes.tolist() if len(classes) <= 50 else None)


def _records(frame):
    # Preserve tiny probability losses and errors at full precision for CSV.
    data = frame.astype(object).replace([float("inf"), float("-inf")], None)
    return data.where(data.notna(), None).to_dict(orient="records")


def create_app(edition="Python", *, history_dir=None):
    app = Flask(__name__, static_folder="assets", template_folder="assets")
    app.request_class = WorkbenchRequest
    app.config.update(MAX_CONTENT_LENGTH=DATA_LIMIT + 1024 * 1024,
                      TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"])
    # Only tokens issued by this local process can address an imported checkpoint.
    imported = {}
    history = Experiments(history_dir)
    exports, export_lock = {}, Lock()
    data_endpoints = {"preview", "prediction_preview", "predict", "predict_checks", "run", "interpret", "submit_job"}

    def archive(settings, source, output, reuse_state=None):
        try:
            output["experiment_id"] = history.save(settings, source, output, reuse_state=reuse_state)
        except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
            if reuse_state:
                # Predictions are expendable. Keep a completed comparison even
                # when the additional cache will not fit or cannot be stored.
                app.logger.warning("Could not save reusable predictions: %s", exc)
                output["reuse"].update(available=[], oof_available=[], limited=True)
                return archive(settings, source, output)
            app.logger.warning("Could not save local experiment: %s", exc)
            output["history_error"] = True

    def save_cuq(args, output):
        archive(args, output.get("source") or dict(dataset="simulation", name=args["scenario"]), output)

    jobs = InferenceJobs(on_result=save_cuq, load_result=lambda key: history.load(key)["result"])
    activity = app.extensions["tabcompass"] = Activity(jobs)
    app.wsgi_app = activity.wrap(app.wsgi_app)
    # Some local proxies buffer NDJSON until the entire response is ready.
    # Keep one small, non-data event per active request, never its inputs,
    # predictions or exception details. Scope it to the registered tab.
    latest_progress = {}
    progress_lock = Lock()

    def progress_key(stop):
        code = request.headers.get("X-TabCompass-Progress", "")
        if stop is not None and len(code) == 32 and all(c in "0123456789abcdef" for c in code):
            return stop, code

    @app.get("/_session")
    def session_check():
        return activity.nonce, 200, {"Cache-Control": "no-store"}

    @app.post("/_workspace")
    def workspace():
        token = request.headers.get("X-TabCompass-Page", "")
        action = request.args.get("action")
        if (len(token) != 32 or any(c not in "0123456789abcdef" for c in token)
                or action not in {"open", "status", "stop", "leave", "exit", "progress"}):
            abort(400)
        try:
            if action == "progress":
                key = progress_key(activity.page_stop(token))
                if key is None:
                    abort(409)
                with progress_lock:
                    snapshot = latest_progress.get(key)
                return jsonify(snapshot)
            state = activity.page_action(token, action, _language())
            if action == "open":
                state["desktopPrompt"] = bool(activity.ask)
            return jsonify(state)
        except KeyError:
            abort(409)

    @app.before_request
    def require_local_post():
        # The browser's existing job poll also releases idle temporary exports.
        with export_lock:
            for token, export in list(exports.items()):
                if monotonic() - export.created > 900:
                    del exports[token]
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if (origin and urlsplit(origin).netloc != request.host) or request.headers.get("X-TabCompass") != "1":
                abort(403)
            if request.endpoint == "prepare" and "model" in request.args:
                configure_upload(request.args["model"], request.view_args["task"])
            elif request.endpoint == "import_weights":
                from .custom_fm import MAX_BYTES
                name = request.args.get("model")
                if name in _finetune.TUNED:
                    request.max_form_parts = 3
                    request.max_content_length = _finetune.MAX_BYTES + MIB
                else:
                    request.max_content_length = (MAX_BYTES if name == "custom_fm" else WEIGHT_LIMIT) + MIB
            elif request.endpoint in data_endpoints:
                nfiles = 2 if request.endpoint in ("predict", "predict_checks") else 1
                request.max_content_length = nfiles * _upload_limit() * MIB + MIB
                request.max_form_memory_size = MIB
        if request.path.startswith("/experiments") and request.headers.get("X-TabCompass") != "1":
            abort(403)

    @app.errorhandler(ValueError)
    def bad_input(error):
        message = _text(error.chinese, str(error)) if isinstance(error, PredictionInputError) else str(error)
        return jsonify(error=message), 400

    @app.errorhandler(413)
    def too_large(_error):
        if request.endpoint == "prepare":
            return jsonify(error=_text("文件数量或大小超出要求。请只选择当前任务列出的模型文件。",
                                       "Too many files or too much data. Select only the model files listed for this task.")), 413
        if request.endpoint in data_endpoints:
            limit = _upload_limit()
            return jsonify(error=_text(f"每个文件上限为 {limit} MiB。请调整上限或缩小文件。",
                                       f"The limit is {limit} MiB per file. Adjust it or use a smaller file.")), 413
        return jsonify(error=_text("文件超过此上传入口的大小限制。", "This file exceeds the upload size limit.")), 413

    @app.get("/")
    def index():
        from ._release import VERSION
        from .model_access import REVIEW_STACKING
        return render_template("index.html", review_stacking=sorted(REVIEW_STACKING),
                               catalog=_records(tab_datasets(include_external=True)),
                               model_library=model_library(), architectures=_finetune.architectures(),
                               quantile_models=QUANTILE_MODELS, uq_models=UQ_MODELS,
                               uq_accelerated=(*FOUNDATIONS, *NETWORKS,
                                               *(m for m in CATALOG_MODELS if OPTIONAL[m] not in CPU)),
                               edition=edition, version=VERSION, bulk_history=True)

    @app.get("/datasets/status")
    def dataset_status():
        catalog = tab_datasets()
        return jsonify(cached=catalog.loc[catalog.cached, "id"].tolist())

    @app.post("/datasets/<key>/<operation>")
    def dataset_action(key, operation):
        from .datasets import download_dataset, remove_dataset
        if operation == "download":
            download_dataset(key)
        elif operation == "remove" and request.form.get("confirm") == key:
            remove_dataset(key)
        else:
            abort(400)
        return dataset_status()

    @app.post("/preview")
    def preview():
        return preview_data(*_read_data(list_first=True))

    @app.post("/predict/preview")
    def prediction_preview():
        role = request.form.get("role", "train")
        if role not in ("train", "test"):
            raise ValueError(_text("请指定训练集或测试集。", "Choose the training or test set."))
        return preview_data(*_read_upload(request.files.get("file"), request.form.get("sheet"), role, True))

    def preview_data(data, sheets, sheet):
        if data is None:
            return jsonify(sheets=sheets, sheet=None, choose_sheet=True)
        row_ids = data.index[:10] if data.index.name == SOURCE_INDEX else range(min(len(data), 10))
        return jsonify(catalog_source=data.attrs.get("catalog_source"), columns=list(data), numeric=list(data.select_dtypes("number")),
                       row_numbers=[int(i) + 1 for i in row_ids],
                       checks=inspect_data(data), fingerprint=fingerprint(data),
                       targets={c: _target_profile(data[c]) for c in data},
                       distinct=[int(data[c].nunique(dropna=True)) for c in data],
                       rows=_records(data.head(10)), n=len(data), missing=int(data.isna().sum().sum()),
                       sheets=sheets, sheet=sheet, **_sample_info(data))

    @app.get("/models")
    def models():
        from . import tabm_adapter
        from .catalog_adapters import catalog_status
        task, device = request.args.get("task", "classification"), request.args.get("device", "auto")
        cuq = request.args.get("scope") == "inference"
        if cuq:
            task = "regression"
        cards = foundation.model_cards(lang=_language())
        statuses = {c["id"]: foundation.foundation_status(task, model=c["id"], device=device)
                    for c in cards if task in c["tasks"] and (not cuq or c["id"] in FOUNDATIONS)}
        if cuq:
            from .platform_support import cpu_status
            statuses.update({key: dict(ready=True, device="cpu") for key in ("kernel", *CLASSICAL)})
            # Probe optional backends only when selected. Browsing the full
            # catalogue uses the same status resolvers for both destinations.
            selected = set(request.args.getlist("selected"))
            for name in selected.intersection(CATALOG_MODELS):
                statuses[name] = catalog_status(name, task, device)
            for name in selected.intersection(BOOSTERS):
                statuses[name] = cpu_status(name, _language())
            for name in selected.intersection(NETWORKS):
                if name == "tabm":
                    statuses[name] = tabm_adapter.status(device=device)
                else:
                    try:
                        _, actual = foundation.resolve_runtime(device)
                        statuses[name] = dict(ready=True, device=actual)
                    except RuntimeError:
                        statuses[name] = dict(ready=False)
            add_platform_status(statuses, task, device, _language(), include_cpu_models=False)
            return jsonify(statuses=statuses, uq_models=UQ_MODELS)
        try:
            _, actual = foundation.resolve_runtime(device)
            statuses["mlp"] = {"ready": True, "device": actual}
        except RuntimeError:
            statuses["mlp"] = {"ready": False}
        statuses["tabm"] = tabm_adapter.status(device=device)
        statuses.update({name: catalog_status(name, task, device) for name in OPTIONAL})
        host = add_platform_status(statuses, task, device, _language())
        # A model that was set up for just one task in an older release
        # should also offer setup for the missing task from this same page.
        from ._model_plan import _registry, _status, _shared_release, separate_weights
        other = "regression" if task == "classification" else "classification"
        from .model_access import policy
        for key, entry in _registry().items():
            current = statuses.get(key)
            if current is not None:
                current["access"] = policy(key)
            if current and _shared_release(key):
                current["shared_release"] = True
            if current and separate_weights(key):
                current["separate_weights"] = True
                current["other_ready"] = _status(key, other, device)["ready"]
            elif (current and current.get("ready") and
                    len(entry["tasks"]) == 2 and (key in OPTIONAL or key in ("tabicl","tabdpt","kumo"))):
                current["other_ready"] = _status(key, other, device)["ready"]
        return jsonify(cards=cards, statuses=statuses, uq_models=UQ_MODELS, devices=foundation.device_options(), limits=model_limits(task),
                       platform=host)

    @app.get("/models/plan")
    def setup_preview():
        from ._model_plan import model_plan
        return jsonify(model_plan(request.args.get("model"), request.args.get("task"),
                                  request.args.get("device","auto")))

    @app.post("/models/network")
    def model_network():
        from .model_access import check_model_network
        if (set(request.form) - {"model","task","device"} or request.args or request.files or
                any(len(request.form.getlist(k)) != 1 for k in request.form)):
            raise ValueError("Select a catalog model, task and device.")
        return jsonify(check_model_network(request.form.get("model"), request.form.get("task"),
                                           request.form.get("device","auto")))

    @app.post("/models/setup")
    @app.post("/models/setup/stream")
    def setup_model():
        from ._model_plan import _requests, prepare_model, model_plan
        if (set(request.form) - {"model","task","device"} or request.files or
                any(len(request.form.getlist(k)) != 1 for k in request.form)):
            raise ValueError("Use model, task and device for an automatic setup.")
        device = request.form.get("device","auto")
        task = request.form.get("task","both")
        key, _, _ = _requests(request.form.get("model"), task, device)
        from .model_access import MANUAL, policy
        if key in MANUAL and model_plan(key, task, device)["manual"]:
            raise ValueError(_text(policy(key)["zh"],policy(key)["en"]))
        return respond(lambda progress=None: prepare_model(key, task, device, progress_callback=progress))

    @app.post("/models/storage")
    def storage():
        from ._model_storage import model_storage, removal_plan, remove_model, removable_models
        from ._model_lock import ModelBusy
        action = request.form.get("action")
        key = request.form.get("id", "")
        try:
            if action == "entries":
                return jsonify(entries=removable_models())
            if action == "list":
                return jsonify(model_storage())
            if action == "preview":
                return jsonify(removal_plan(key))
            if action == "remove" and request.form.get("confirm") == "remove":
                if jobs.working:
                    raise ModelBusy("An inference job is still running.")
                return jsonify(remove_model(key, request.form.get("token")))
        except (OSError, ModelBusy, RuntimeError, ValueError) as exc:
            if isinstance(exc, ModelBusy):
                message = _text("当前仍有安装或计算任务。请待任务结束后重试。",
                                "A setup or model job is running. Wait for it to finish and try again.")
            elif isinstance(exc, ValueError):
                message = _text("本机文件已变更或无法安全移除。请刷新列表后重试。", str(exc))
            else:
                message = _text("文件正在使用或无法访问。请检查本机模型目录后重试。",
                                "Model files are in use or inaccessible. Check the model directory and retry.")
            return jsonify(error=message), 409
        raise ValueError(_text("请先预览待移除的文件。", "Preview the files before removing them."))

    @app.get("/foundation/<task>")
    def status(task):
        return jsonify(foundation.foundation_status(task, model=request.args.get("model", "tabicl"),
                                                     device=request.args.get("device", "auto")))

    @app.post("/prepare/<task>")
    def prepare(task):
        # Multipart files must stay on the request thread. The browser can
        # poll the same per-page progress channel as streamed setup jobs.
        from ._setup_progress import tracking
        key = progress_key(activity.page_stop(request.headers.get("X-TabCompass-Page")))
        if not key:
            return prepare_files(task)
        sequence = 0
        began = monotonic()

        def update(**fields):
            nonlocal sequence
            sequence += 1
            with progress_lock:
                latest_progress[key] = dict(type="setup", task=task, completed=0, total=1,
                                            sequence=sequence, setup_time=monotonic() - began, **fields)

        try:
            with tracking(update):
                return prepare_files(task)
        finally:
            with progress_lock:
                latest_progress.pop(key, None)

    def prepare_files(task):
        try:
            from .catalog_adapters import OPTIONAL, DIRECT, prepare_catalog_model
            if "model" in request.args:
                return jsonify(prepare_selected(request.args["model"], task, prepare_catalog_model))
            if request.files or "weights" in request.form:
                raise ValueError(_text("请在对应模型下重新选择文件。", "Select the files again under the matching model."))
            name = request.form.get("model")
            from .model_access import MANUAL, policy
            if name in MANUAL and not request.form.get("weights_path"):
                raise ValueError(_text(policy(name)["zh"], policy(name)["en"]))
            if name in OPTIONAL or name in DIRECT or name in OPTIONAL_CPU_MODELS:
                return jsonify(prepare_catalog_model(name, task, request.form.get("device", "auto"),
                                                     request.form.get("weights_path") or None))
            if request.form.get("model") == "tabm":
                from . import tabm_adapter
                return jsonify(tabm_adapter.prepare(device=request.form.get("device", "auto")))
            if request.form.get("model") == "mlp":
                _, device = foundation.prepare_runtime(request.form.get("device", "auto"))
                return jsonify(ready=True, device=device)
            return jsonify(foundation.prepare_foundation(task, model=request.form.get("model", "tabicl"),
                                                         device=request.form.get("device", "auto")))
        except RequestEntityTooLarge:
            raise
        except Exception as exc:
            return jsonify(error=str(exc)), 400

    def import_tuned(model):
        # Stage once on the same volume. Keep only successful files for this process.
        with export_lock:
            if "tuned" not in app.extensions:
                app.extensions["tuned"] = tempfile.TemporaryDirectory(prefix="tb-import-")
            home = Path(app.extensions["tuned"].name)
        with tempfile.TemporaryDirectory(dir=home) as folder, ExitStack() as stack:
            request.catalog_stage = (folder, stack)
            uploads = request.files.getlist("weights")
            task = request.form.get("task")
            device = request.form.get("device", "auto")
            if (len(uploads) != 1 or set(request.files) != {"weights"} or set(request.form) - {"task", "device"}
                    or any(len(request.form.getlist(k)) != 1 for k in request.form)
                    or task not in _finetune.architectures()[model]["tasks"]
                    or device not in ("auto", "cuda", "cpu", "mps")
                    or Path(uploads[0].filename or "").suffix.lower() != ".safetensors"):
                raise ValueError(_text("请选择该架构支持的任务，并提供一个完整的 .safetensors 文件。",
                                       "Choose a supported task and one full .safetensors file."))
            upload = uploads[0]
            path = Path(folder) / "input.safetensors"
            source = Path(upload.stream.name)
            upload.close()
            source.replace(path)
            try:
                _finetune.run_tuned(model, task, device, path)
            except (ValueError, RuntimeError, OSError) as exc:
                if "Weights do not match" in str(exc):
                    raise ValueError(_text("参数名、形状或数据类型与所选架构或任务不一致。请核对版本并导出完整权重。",
                                           "Tensor names, shapes or dtypes differ. Check the version and task, then export all weights.")) from exc
                raise ValueError(_text("未导入。请检查模型版本、任务、环境和完整权重。",
                                       "Import failed. Check the model version, task, runtime and full weights. ")
                                 + str(exc)[-900:]) from exc
            digest = foundation.file_hash(path)
            stored = home / (digest + ".safetensors")
            with export_lock:
                if not stored.exists():
                    path.replace(stored)
            info = dict(path=str(stored), sha256=digest, task=task, category="foundation")
            return register(model, info, Path(upload.filename).name, stored.stat().st_size)

    @app.post("/weights")
    def import_weights():
        model = request.args.get("model")
        if model in _finetune.TUNED:
            return import_tuned(model)
        if model not in ("custom_tabdpt", "custom_mlp", "custom_fm"):
            raise ValueError(_text("请选择支持的模型架构。", "Choose a supported model architecture."))
        from .custom_fm import MAX_BYTES
        suffix, limit = { "custom_mlp": (".npz", 32 * 1024 ** 2),
                          "custom_fm": (".onnx", MAX_BYTES),
                          "custom_tabdpt": (".safetensors", WEIGHT_LIMIT)}[model]
        upload = request.files.get("weights")
        if not upload or Path(upload.filename or "").suffix.lower() != suffix:
            raise ValueError(_text(f"该架构需要 {suffix} 文件。", f"Choose a {suffix} file for this architecture."))
        with tempfile.TemporaryDirectory(prefix="tabcompass-weight-import-") as directory:
            path = Path(directory) / ("model" + suffix)
            count = 0
            with path.open("wb") as dst:
                for chunk in iter(lambda: upload.stream.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > limit:
                        raise ValueError(_text("权重超过此架构的大小限制。", "The checkpoint exceeds this architecture's file size limit."))
                    dst.write(chunk)
            try:
                if model == "custom_mlp":
                    from .custom_mlp import import_custom_mlp
                    info = import_custom_mlp(path)
                elif model == "custom_fm":
                    info = import_custom_fm(path)
                else:
                    info = foundation.import_custom_weights(path)
            except Exception as exc:
                raise ValueError(str(exc)) from exc
        return register(model, info, Path(upload.filename).name, count)

    def register(model, info, name, size):
        token = secrets.token_urlsafe(24)
        imported[token] = (model, info["path"], info["sha256"], info.get("task"))
        return jsonify(token=token, name=name, size=size, sha256=info["sha256"],
                       task=info.get("task"), features=info.get("features"), category=info.get("category"))

    @app.post("/weights/example")
    def example_weights():
        task, device = request.form.get("task", "classification"), request.form.get("device", "auto")
        model = "custom_tabdpt"
        try:
            if not foundation.foundation_status(task, model=model, device=device)["ready"]:
                foundation.prepare_foundation(task, model=model, device=device)
            path = foundation.download_weight("tabdpt", task, foundation.cache_root())
            foundation.validate_custom(path)
            _, size, digest, _ = foundation.checkpoint("tabdpt", task)
        except Exception as exc:
            raise ValueError(str(exc)) from exc
        return register(model, dict(path=str(path), sha256=digest), path.name, size)

    def inference_args():
        form = request.form
        raw_sizes = form.getlist("context_size") or ["50"]
        values = [item for raw in raw_sizes for item in raw.replace("，", ",").replace(",", " ").split()]
        if not values or any(not item.isdecimal() for item in values):
            raise ValueError(_text("请填写上下文样本量，多个整数用逗号分隔。",
                                   "Enter one or more integer context sizes separated by commas."))
        scenario = form.get("scenario", "U1")
        args = dict(model=form.getlist("inference_model") or ["kernel"], device=form.get("device", "auto"),
                    context_size=[int(value) for value in values],
                    repetitions=1 if scenario == "real" else int(form.get("repetitions", 5)), seed=int(form.get("seed", 42)),
                    timeout_seconds=float(form.get("timeout_seconds", 120)), scenario=scenario,
                    confidence=float(form.get("confidence", .95)))
        method = form.get("method", "tabcuq")
        if method == "split_conformal":
            calibration = form.get("calibration_size", "").strip()
            if calibration and (not calibration.isdecimal() or len(calibration) > 4):
                raise ValueError(_text("校准行数应为整数。", "Enter a whole number of calibration rows."))
            args.update(method=method, calibration_size=int(calibration) if calibration else None)
            if scenario != "real":
                args["query_size"] = int(form.get("query_size", 20))
        elif method == "tabcuq":
            args["bootstrap"] = int(form.get("bootstrap", 20))
        else:
            raise ValueError(_text("请选择有效的区间估计方法。", "Choose a valid interval method."))
        if scenario != "real":
            return args, None, None
        dataset = form.get("dataset")
        if not dataset:
            raise ValueError(_text("请选择数据集或上传文件。", "Choose a dataset or upload a file."))
        data, _, sheet = _read_data()
        target = form.get("target")
        if target not in data or not _target_profile(data[target])["finite_numeric"]:
            raise ValueError(_text("请选择数值型回归目标。", "Choose a numeric regression target."))
        roles = json.loads(form.get("column_roles") or "{}")
        if not isinstance(roles, dict):
            raise ValueError(_text("请核对特征选择。", "Check your feature selection."))
        features = [c for c in data if c != target and roles.get(c, "feature") == "feature"]
        args.update(target=target, features=features)
        if "query_rows" in form:
            args["query_rows"] = parse_query_rows(",".join(form.getlist("query_rows")))
        else:
            args["query_size"] = int(form.get("query_size", 20))
        source = dict(dataset=dataset, name=Path(request.files["file"].filename).name if dataset == "upload" else dataset,
                      sheet=sheet, fingerprint=fingerprint(data), **_sample_info(data))
        return args, data, source

    @app.post("/inference/jobs")
    def submit_job():
        args, data, source = inference_args()
        key = request.form.get("reuse_experiment")
        previous = history.load(key) if key else None
        job = jobs.submit(args, data=data, source=source, previous=previous)
        activity.remember_job(request.headers.get("X-TabCompass-Page"), job["id"])
        return jsonify(job), 202

    @app.get("/inference/jobs")
    def job_list():
        return jsonify(jobs.list()), 200, {"Cache-Control": "no-store"}

    @app.get("/inference/jobs/<id>/result")
    def job_result(id):
        try:
            job = jobs.get(id)
        except KeyError:
            abort(404)
        if job["state"] not in ("completed", "partial"):
            return jsonify(error=job.get("error", job["state"])), 409
        return jsonify(job["result"])

    @app.post("/inference/jobs/<id>/cancel")
    def cancel_job(id):
        try:
            return jsonify(jobs.cancel(id))
        except KeyError:
            abort(404)

    def weight_options(models, task=None):
        options = {}
        for model in ("custom_tabdpt", "custom_mlp", "custom_fm", *_finetune.TUNED):
            if model not in models:
                continue
            checkpoint = imported.get(request.form.get("weight_" + model))
            if not checkpoint or checkpoint[0] != model:
                raise ValueError(_text("请先在模型库中导入自己的权重。", "Import your checkpoint in Models first."))
            if checkpoint[3] and checkpoint[3] != (task or request.form.get("task")):
                raise ValueError(_text("权重与本次任务不匹配。", "These weights belong to a different task."))
            options[model] = {"weights_path": checkpoint[1]}
        return options

    @app.post("/experiments")
    def experiments():
        return jsonify(history.listing())

    @app.post("/experiments/<key>")
    def experiment(key):
        return jsonify(history.load(key))

    @app.post("/experiments/<key>/delete")
    def delete_experiment(key):
        history.delete(key)
        jobs.forget(key)
        return jsonify(ok=True)

    @app.post("/experiments/clear")
    def clear_experiments():
        try:
            keys = json.loads(request.form.get("ids", "null"))
        except json.JSONDecodeError:
            keys = None
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
            raise ValueError(_text("请刷新后重新确认要删除的历史记录。",
                                   "Refresh and confirm the history entries to delete."))
        history.delete_many(keys)
        for key in keys:
            jobs.forget(key)
        return jsonify(ok=True)

    @app.post("/experiments/<key>/code")
    def code(key):
        return jsonify(code=export_script(history.load(key), request.form.get("language")))

    def saved_inputs():
        from .prediction import make_recipe
        form = request.form
        entry = history.load(form["experiment_id"])
        src, cfg, out = entry["source"], entry["settings"], entry["result"]
        if out.get("evaluation") == "inference":
            raise ValueError(_text("请选择预测评估结果。", "Choose a predictive performance experiment."))
        if src["dataset"] == "upload":
            data, _, _ = _read_upload(request.files.get("file"), src["sheet"], sampling=src)
        else:
            data = tab_dataset(src["dataset"], sample_rows=src.get("sample_rows"), sample_seed=src.get("sample_seed", 42))
        if fingerprint(data) != src["fingerprint"]:
            raise ValueError(_text("数据与评估时不一致，请重新选择原文件。", "Please reconnect the exact file used in evaluation."))
        fold = int(form.get("fold", 1))
        if not 1 <= fold <= len(out["folds"]):
            raise ValueError("Invalid fold")
        selected = form.get("recipe_model") or form.get("model")
        detail = out["folds"][fold-1]
        row = next((r for r in detail["scores"] if r["model"] == selected and r["status"] == "ok"), None)
        if not row:
            raise ValueError(_text("请选该轮成功的模型。", "Select a model that completed this split."))
        members = row["members"].split(", ") if row.get("members") else [selected]
        options = weight_options(members, cfg["task"])
        for model in options:
            if imported[form["weight_" + model]][2] != src["weights"].get(model):
                raise ValueError(_text("请重新导入评估时的原始权重。", "Reimport the original weights from this experiment."))
        recipe = make_recipe(out, selected, fold=fold, model_options=options)
        return data, recipe, detail

    @app.post("/api/interpret")
    def interpret():
        from .interpretation import interpret_model
        data, recipe, detail = saved_inputs()
        form = request.form
        try:
            return jsonify(interpret_model(
                data, recipe["target"], recipe["task"], recipe, detail["train_rows"], detail["test_rows"],
                feature=form.get("feature") or None, class_label=form.get("class_label") or None,
                sample_size=int(form.get("sample_size", 64)), repeats=int(form.get("repeats", 3)),
                grid_size=int(form.get("grid_size", 9)), method=form.get("method", "permutation")))
        except (RuntimeError, TimeoutError) as exc:
            return jsonify(error=str(exc)), 400

    def prediction_data():
        form = request.form
        recipe = None
        if form.get("experiment_id"):
            train, recipe, _ = saved_inputs()
        else:
            train, _, _ = _read_upload(request.files.get("train_file"), form.get("train_sheet"), "train")
        test, _, _ = _read_upload(request.files.get("test_file"), form.get("test_sheet"), "test")
        return train, test, recipe

    @app.post("/predict/checks")
    def predict_checks():
        train, test, recipe = prediction_data()
        features = recipe["feature_columns"] if recipe else [c for c in train if c != request.form.get("target")]
        return jsonify(compare_data(train, test, features))

    @app.post("/predict")
    @app.post("/predict/stream")
    def predict():
        form = request.form
        preview_only = form.get("preview_only") == "1"
        offer_excel = form.get("excel_export") == "1"
        train, test, recipe = prediction_data()
        models = form.getlist("model")
        args = dict(target=form.get("target"), task=form.get("task"), models=models,
                    device=form.get("device", "auto"), seed=int(form.get("seed", 42)),
                    outputs=form.getlist("output"), confidence=float(form.get("confidence", .95)),
                    calibration_size=int(form["calibration_size"]) if form.get("calibration_size") else None,
                    threshold=float(form["threshold"]) if form.get("threshold") else None,
                    positive_class=form.get("positive_class"), bootstrap=int(form.get("bootstrap", 20)),
                    context_size=int(form["context_size"]) if form.get("context_size") else None,
                    query_rows=form.get("query_rows") or None,
                    timeout_seconds=float(form.get("timeout_seconds", 120)), model_options={} if recipe else weight_options(models))

        if recipe:
            args.update(recipe=recipe, target=recipe["target"], task=recipe["task"], models=recipe["models"],
                        seed=recipe["seed"], device=recipe["device"], model_options=recipe["model_options"])

        def run_prediction(progress=None):
            result = predict_new_data(train, test, **args, progress_callback=progress)
            output = result["predictions"]
            result.update(n=len(train), original_n=train.attrs.get("original_n", len(train)),
                          input_columns=list(test.columns), recipe_model=recipe["model"] if recipe else None,
                          prediction_count=len(output))
            if preview_only and (offer_excel or len(output) > 1000 or output.size > 50000):
                token = secrets.token_urlsafe(24)
                export = _TemporaryCSV(output)
                with export_lock:
                    exports[token] = export
                    # An active streaming response holds its own reference until it finishes.
                    if len(exports) > 3:
                        del exports[next(iter(exports))]
                result["download_token"] = token
                requested = result.get("query_rows") or []
                indexes = sorted(list(dict.fromkeys([*requested, *range(1, min(len(output),100)+1)]))[:100])
                result["preview_rows"] = indexes
                output = output.iloc[np.asarray(indexes)-1]
            result["predictions"] = _records(output)
            return result

        return respond(run_prediction)

    @app.post("/predict/export/<token>")
    def download_prediction(token):
        with export_lock:
            export = exports.get(token)
        if export is None:
            return jsonify(error=_text("下载已过期，请重新运行预测。",
                                       "This download expired. Run prediction again.")), 404

        def chunks():
            offset = 0
            while True:
                with export_lock:
                    export.handle.seek(offset)
                    chunk = export.handle.read(MIB)
                if not chunk:
                    break
                offset += len(chunk)
                yield chunk

        if request.args.get("format") == "xlsx":
            book = _excel_prediction(export, chunks)
            def workbook_bytes():
                with book:
                    yield from iter(lambda: book.read(MIB), b"")
            response = Response(workbook_bytes(), mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                headers={"Content-Disposition": 'attachment; filename="tabcompass-predictions.xlsx"',
                                         "Cache-Control": "no-store"})
            response.call_on_close(book.close)
            return response
        return Response(chunks(), mimetype="text/csv", headers={
            "Content-Disposition": 'attachment; filename="tabcompass-predictions.csv"', "Cache-Control": "no-store"})

    @app.post("/run/stream")
    @app.post("/run")
    def run():
        if request.form.get("evaluation") == "inference":
            args, frame, source = inference_args()
            def simulate(progress=None):
                output = run_inference(**args, data=frame, progress_callback=progress)
                if source:
                    output["source"] = source
                save_cuq(args, output)
                return output
            return respond(simulate)
        data, _, sheet = _read_data()
        models = request.form.getlist("model")
        options = weight_options(models)
        args = dict(target=request.form.get("target"), task=request.form.get("task"), models=models,
                    train_fraction=float(request.form["fraction"]), seed=int(request.form["seed"]),
                    split_mode=request.form.get("split_mode", "random"), split_column=request.form.get("split_column") or None,
                    tail=request.form.get("tail", "high"), timeout_seconds=float(request.form.get("timeout_seconds", 120)),
                    device=request.form.get("device", "auto"), model_options=options,
                    evaluation=request.form.get("evaluation", "performance"),
                    column_roles=json.loads(request.form.get("column_roles") or "{}"),
                    primary_metric=request.form.get("primary_metric") or None,
                    n_splits=int(request.form.get("n_splits", 5)), cutoff=request.form.get("cutoff") or None,
                    tune="auto" if request.form.get("tune") == "auto" else request.form.get("tune") == "on",
                    stacking=("auto" if request.form.get("stacking") == "auto" else
                              request.form.getlist("stacking") or False),
                    ensemble=request.form.get("ensemble") == "on")
        dataset = request.form.get("dataset", "iris")
        source = dict(dataset=dataset, name=Path(request.files["file"].filename).name if dataset == "upload" else dataset,
                      sheet=sheet, fingerprint=fingerprint(data),
                      weights={m: imported[request.form["weight_" + m]][2] for m in options})
        source.update(_sample_info(data))
        if args["target"] in data.columns:
            refit = _target_profile(data[args["target"]])
            source.update(refit_rows=refit["rows"], refit_classes=refit["classes"])
        settings = {k: v for k, v in args.items() if k != "model_options"}

        previous_id = request.form.get("reuse_experiment")
        requested_reuse = request.form.getlist("reuse_model") or models
        if not set(requested_reuse).issubset(models):
            raise ValueError("要复用的模型必须包含在本次选择中。 / Select the models to reuse.")

        def evaluate(progress=None):
            previous = history.reusable(previous_id, requested_reuse) if previous_id else None
            result = run_benchmark(data, **args, progress_callback=progress, previous_result=previous)
            state = result.pop("reuse_state", {})
            payload = {k: v for k, v in result.items() if k not in ("probabilities", "scores", "predictions")}
            payload.update(scores=_records(result["scores"]), predictions=_records(result["predictions"]),
                           n_train=len(result["train_rows"]), n_test=len(result["test_rows"]),
                           omitted=result["omitted_rows"], source=source, original_n=source["original_n"])
            payload["checks"] = compare_data(data.iloc[np.asarray(result["train_rows"])-1],
                                             data.iloc[np.asarray(result["test_rows"])-1], result["feature_columns"])
            archive(settings, source, payload, state)
            return payload

        return respond(evaluate)

    def respond(evaluate):
        if not request.path.endswith("/stream"):
            try:
                return jsonify(evaluate())
            except TimeoutError as exc:
                return jsonify(error=str(exc)), 408

        events, disconnected = Queue(), Event()
        language = _language()
        stop = activity.page_stop(request.headers.get("X-TabCompass-Page"))
        key = progress_key(stop)
        sequence = failures = reused = 0
        began = monotonic()

        def send(event):
            nonlocal sequence, failures, reused
            if (stop is not None and stop.is_set()) or (stop is None and disconnected.is_set()):
                raise RuntimeError("Comparison closed.")
            # A registered tab can leave work running after it disconnects.
            if not disconnected.is_set():
                if event.get("type") == "setup":
                    event = dict(event, setup_time=monotonic() - began)
                if key:
                    sequence += 1
                    if event.get("type") == "finished":
                        failures += int(event.get("status") not in ("ok", "skipped"))
                        reused += int(bool(event.get("reused")))
                    event = dict(event, sequence=sequence, failures=failures, reused_steps=reused)
                    fields = ("type", "model", "task", "completed", "total", "phase", "status",
                              "reused", "sequence", "failures", "reused_steps", "device", "fold",
                              "received", "expected", "artifact", "attempt", "setup_time", "env_step")
                    with progress_lock:
                        latest_progress[key] = {name: event[name] for name in fields if name in event}
                events.put(event)

        def worker():
            try:
                with activity.task(stop):
                    events.put(dict(type="result", result=evaluate(send)))
            except Exception as exc:
                message = exc.chinese if language == "zh" and isinstance(exc, PredictionInputError) else str(exc)
                events.put(dict(type="error", error=message))
            finally:
                if key:
                    with progress_lock:
                        latest_progress.pop(key, None)

        def stream():
            Thread(target=worker, daemon=True).start()
            try:
                while True:
                    event = events.get()
                    yield app.json.dumps(event) + "\n"
                    if event["type"] in ("result", "error"):
                        break
            finally:
                disconnected.set()

        return Response(stream(), mimetype="application/x-ndjson", headers={
            "Cache-Control": "no-store, no-transform", "X-Content-Type-Options": "nosniff",
            "X-Accel-Buffering": "no"})

    return app


class _WorkbenchHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        # Polls are also page heartbeats. Never accumulate a log line per heartbeat.
        if str(code) == "200" and ((self.command == "GET" and self.path in ("/inference/jobs", "/_session"))
                                   or (self.command == "POST" and self.path == "/_workspace?action=progress")):
            return
        super().log_request(code, size)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Open the local TabCompass workbench")
    parser.add_argument("--port", type=int, default=0, help="local port (default: automatically chosen)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--edition", choices=["R", "Python"], default="Python")
    parser.add_argument("--idle-timeout", type=int, default=300,
                        help="stop after this many seconds without a client or task (0 keeps serving)")
    parser.add_argument("--isolated", action="store_true", help="start an independent workbench")
    args = parser.parse_args(argv)
    if args.idle_timeout < 0:
        parser.error("--idle-timeout must be nonnegative")
    with singleton(args.edition, args.isolated) as (existing, publish):
        if existing:
            print(f"TabCompass {args.edition} reused  {existing}", flush=True)
            if not args.no_browser:
                webbrowser.open(existing)
            return
        app = create_app(args.edition)
        activity = app.extensions["tabcompass"]
        if args.idle_timeout and (not args.no_browser or args.edition == "R"):
            activity.ask = desktop_prompt()
        server = make_server("127.0.0.1", args.port, app, threaded=True, request_handler=_WorkbenchHandler)
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            restart = publish(server.server_port, str(activity.nonce))
            print(f"TabCompass {args.edition}  {url}", flush=True)
            if not args.no_browser:
                Timer(0.3, webbrowser.open, args=(url,)).start()
            with activity.monitor(server, args.idle_timeout, restart):
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
