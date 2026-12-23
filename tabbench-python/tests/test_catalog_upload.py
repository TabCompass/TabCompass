"""Exercise local release selection without installing models or fetching weights."""
from contextlib import ExitStack
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabcompass import _catalog_upload, catalog_adapters
from tabcompass._tables import MIB
from tabcompass.web import create_app


def spec(name, data):
    if name.endswith(".json"):
        digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    else:
        digest = hashlib.sha256(data).hexdigest()
    return dict(name=name, size=len(data), digest=digest)


SINGLE = ("classifier.ckpt", b"checkpoint")
CONFIG = ("config.json", b"{}")
WEIGHTS = ("model.safetensors", b"model")
MANIFEST = {
    "tabpfn_v2": {"classification": {"files": [spec(*SINGLE)]}},
    "lightpfn_2": {
        "classification": {"files": [spec("classifier/" + name, data) for name, data in (CONFIG, WEIGHTS)]},
        "regression": {"files": [spec("regressor/config.json", b"{}"), spec("regressor/model.safetensors", b"other")]},
    },
}


class CatalogUploadTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.client = create_app(history_dir=stack.enter_context(TemporaryDirectory())).test_client()
        self.stage = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(_catalog_upload, "TemporaryDirectory",
                                         side_effect=lambda **opts: TemporaryDirectory(dir=self.stage, **opts)))
        stack.enter_context(patch.object(catalog_adapters, "_weights", return_value=MANIFEST))
        self.prepare = stack.enter_context(patch.object(catalog_adapters, "prepare_catalog_model", autospec=True))
        self.prepare.return_value = {"ready": True}

    def post(self, model, *files, task="classification", form_model=None, selection=True, lang="en"):
        url = f"/prepare/{task}" + (f"?model={model}" if selection else "")
        form = dict(model=form_model or model, device="cpu")
        if files:
            form["weights"] = [(io.BytesIO(content), name) for name, content in files]
        response = self.client.post(url, data=form, headers={"X-TabCompass": "1", "X-TabCompass-Language": lang})
        self.addCleanup(response.request.input_stream.close)
        self.assertEqual(list(self.stage.iterdir()), [], "Staged files must be removed before returning")
        return response

    def test_single_and_multiple_files_reconstruct_the_release(self):
        for model, files, prefix in (("tabpfn_v2", [SINGLE], ""), ("lightpfn_2", [WEIGHTS, CONFIG], "classifier/")):
            with self.subTest(model=model):
                def inspect(name, task, device, weights_path):
                    self.assertEqual((name, task, device), (model, "classification", "cpu"))
                    folder = Path(weights_path)
                    self.assertEqual(folder.parent, self.stage)
                    actual = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
                    self.assertEqual(actual, {prefix + key: value for key, value in files})
                    return {"ready": True}

                self.prepare.side_effect = inspect
                response = self.post(model, *files)
                self.assertEqual(response.status_code, 200, response.get_json())
                self.assertTrue(response.get_json()["ready"])
                self.prepare.assert_called_once()
                self.prepare.reset_mock()

    def test_reject_missing_duplicate_unexpected_and_path_names(self):
        for files in ((), (CONFIG,), (CONFIG, CONFIG), (CONFIG, ("extra.pt", b"model")),
                      (CONFIG, ("../model.safetensors", b"model")), (CONFIG, (r"folder\model.safetensors", b"model"))):
            with self.subTest(files=files):
                response = self.post("lightpfn_2", *files)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        self.prepare.assert_not_called()

    def test_reject_incorrect_digests_and_mismatched_model_or_task(self):
        for files, options in (
            ((CONFIG, (WEIGHTS[0], b"wrong")), {}),
            (((CONFIG[0], b"[]"), WEIGHTS), {}),
            ((CONFIG, WEIGHTS), {"task": "regression"}),
            ((CONFIG, WEIGHTS), {"form_model": "tabpfn_v2"}),
        ):
            with self.subTest(files=files, options=options):
                self.assertEqual(self.post("lightpfn_2", *files, **options).status_code, 400)
        self.assertEqual(self.post("tabpfn_v2", SINGLE, task="regression").status_code, 400)
        self.assertEqual(self.post("tabpfn_v2", SINGLE, selection=False).status_code, 400)
        self.prepare.assert_not_called()

    def test_upload_limits_are_enforced_before_preparation(self):
        for files in ((SINGLE, SINGLE), ((SINGLE[0], b"x" * (MIB + 100)),)):
            response = self.post("tabpfn_v2", *files, lang="zh")
            self.assertEqual(response.status_code, 413)
            self.assertIn("文件", response.get_json()["error"])
        self.prepare.assert_not_called()

    def test_cleanup_after_adapter_failure(self):
        self.prepare.side_effect = RuntimeError("Could not verify model")
        response = self.post("tabpfn_v2", SINGLE)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Could not verify model", response.get_json()["error"])
        self.prepare.assert_called_once()

    def test_manual_requires_selection_but_open_still_supports_setup(self):
        self.assertEqual(self.post("tabpfn_v2", selection=False).status_code,400)
        self.prepare.assert_not_called()
        response = self.post("lightpfn_2", selection=False)
        self.assertEqual(response.status_code, 200)
        self.prepare.assert_called_once_with("lightpfn_2", "classification", "cpu", None)
