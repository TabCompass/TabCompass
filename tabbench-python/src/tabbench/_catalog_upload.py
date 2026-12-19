"""Local file selection for fixed, task-specific model releases."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from flask import Request, request

from ._catalog_assets import MICROSOFT, copy_checked, valid
from ._tables import MIB, _text


class WorkbenchRequest(Request):
    """Stream large catalog files to staging once, including on Windows."""

    def _get_file_stream(self, *args, **kwargs):
        if getattr(self, "catalog_stage", None) is None:
            return super()._get_file_stream(*args, **kwargs)
        folder, stack = self.catalog_stage
        return stack.enter_context(NamedTemporaryFile(dir=folder, delete=False))


def configure_upload(model, task):
    # Use only the server's fixed manifest to set limits before multipart parsing.
    from .catalog_adapters import OPTIONAL, _weights, supports_task

    specs = []
    if model in ("tabicl", "tabdpt", "kumo") and task in ("classification", "regression"):
        from .foundation import official_file
        specs = [official_file(model, task)]
    elif model in OPTIONAL and supports_task(model, task):
        if model in MICROSOFT:
            specs = [dict(name=name) for name in MICROSOFT[model]]
        else:
            specs = _weights().get(model, {}).get(task, {}).get("files", [])
    if not specs:
        raise ValueError(_text("这个模型和任务不支持导入官方文件。", "This model and task do not accept local release files."))
    request.catalog_files = {Path(f["name"]).name: f for f in specs}
    # Microsoft publishes no pinned sizes in our catalog. Bound each checkpoint.
    request.max_content_length = sum(f.get("size", 1024 * MIB) for f in specs) + MIB
    request.max_form_parts = len(specs) + 2


def prepare_selected(model, task, prepare):
    with TemporaryDirectory(prefix="tabbench-files-") as folder, ExitStack() as stack:
        request.catalog_stage = (folder, stack)
        expected = request.catalog_files
        uploads = request.files.getlist("weights")
        names = [f.filename for f in uploads]
        missing = set(expected) - set(names)
        from ._weight_cache import cached_files
        cached = cached_files(model, task) if missing else {}
        if (request.form.getlist("model") != [model] or set(request.form) - {"model", "device"}
                or set(request.files) != {"weights"} or len(names) != len(set(names))
                or not set(names) <= set(expected) or any(expected[n]["name"] not in cached for n in missing)):
            raise ValueError(_text("请重新选择当前任务列出的全部文件，每个文件只选一次。",
                                   "Select all files listed for this task, each exactly once."))
        for name in missing:
            spec = expected[name]
            copy_checked(Path(folder) / spec["name"], cached[spec["name"]].open("rb"), lambda p: valid(p, spec))
        for upload in uploads:
            spec = expected[upload.filename]
            tmp = Path(upload.stream.name)
            upload.close()
            dest = Path(folder) / spec["name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(dest)
            # For unpinned Microsoft files the isolated worker verifies the
            # publisher digest or uses restricted checkpoint loading.
            if not 0 < dest.stat().st_size <= spec.get("size", 1024 * MIB) or (
                    "digest" in spec and not valid(dest, spec)):
                name = spec["name"]
                raise ValueError(_text(f"{name} 与所选版本或任务不匹配，请核对已获准的文件。",
                                       f"{name} does not match this release or task. Check your authorized local file."))
        from ._model_plan import _shared_release, prepare_model
        if _shared_release(model):
            return prepare_model(model, device=request.form.get("device", "auto"), weights_path=folder)
        if model in ("tabicl", "tabdpt", "kumo"):
            from .foundation import prepare_from_file
            return prepare_from_file(model, task, request.form.get("device", "auto"), dest)
        return prepare(model, task, request.form.get("device", "auto"), folder)
