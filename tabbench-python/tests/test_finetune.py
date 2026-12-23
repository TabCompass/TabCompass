"""Offline tests for the explicit, task-bound custom model import."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _finetune as ft
from tabcompass._stacking import categories
from tabcompass._tuned_worker import header, materialize
from tabcompass.benchmark import MODEL_IDS
from tabcompass.distribution import QUANTILE_MODELS
from tabcompass.limits import model_limits
from tabcompass.web import create_app


def weights(name="weight", metadata="official", data=b"1234", shape=None):
    content = {name: {"dtype": "F32", "shape": shape or [1], "data_offsets": [0, 4]},
               "__metadata__": {"config": metadata}}
    raw = json.dumps(content).encode()
    return len(raw).to_bytes(8, "little") + raw + data


class FineTuneTest(unittest.TestCase):
    def test_registry(self):
        from tabcompass.catalog_adapters import _weights
        self.assertEqual(set(ft.BASES), {"kumo", "tabicl", *_weights()})
        for key, item in ft.architectures().items():
            self.assertIn(key, MODEL_IDS)
            self.assertEqual(categories()[key], "foundation")
            self.assertEqual(key in QUANTILE_MODELS, item["base"] in QUANTILE_MODELS)
            for task in item["tasks"]:
                limits = model_limits(task)
                self.assertEqual(limits.get(key), limits.get(item["base"]))

    def test_only_tensors_change(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            base = folder / "release"
            base.mkdir()
            files = []
            for name, content in (("config.json", b'{"task":"r"}'), ("model.safetensors", weights())):
                (base / name).write_bytes(content)
                files.append(dict(name=name, digest=sha256(content).hexdigest(), size=len(content)))
            upload = folder / "upload.safetensors"
            upload.write_bytes(weights(metadata="ignored", data=b"5678"))
            job = dict(model="mitra_v2", specs=files, assets=dict(root=str(base)), weights=str(upload))
            original = (base / "model.safetensors").read_bytes()
            assets = materialize(job, folder / "sandbox")
            with Path(assets["file"]).open("rb") as f:
                self.assertEqual(header(f)[1]["config"], "official")
                self.assertEqual(f.read(), b"5678")
            self.assertEqual((Path(assets["root"]) / "config.json").read_bytes(), b'{"task":"r"}')
            self.assertEqual((base / "model.safetensors").read_bytes(), original)
            upload.write_bytes(weights("different"))
            with self.assertRaisesRegex(ValueError, "do not match"):
                materialize(job, folder / "bad")
            (base / "config.json").write_bytes(b'{"task":"x"}')
            with self.assertRaisesRegex(ValueError, "base file"):
                materialize(job, folder / "tampered")

    def test_malformed_tensors(self):
        for payload in (b"not safe", weights()[:-1], weights()+b"x", weights(shape=[2]), weights(shape=[-1])):
            with self.assertRaises(ValueError):
                header(io.BytesIO(payload))

    def test_both_editions_and_languages(self):
        with tempfile.TemporaryDirectory() as d:
            for edition in ("R", "Python"):
                app = create_app(edition, history_dir=d)
                client = app.test_client()
                for lang, label in (("zh", "请选择架构或格式"), ("en", "Choose an architecture or format")):
                    page = client.get("/?lang=" + lang).get_data(as_text=True)
                    self.assertIn(label, page)
                    self.assertIn('id="importArchitecture"', page)
                    self.assertIn('id="fineTuneJson"', page)
                    self.assertIn("fine-tuned.safetensors", page)
                    for key in ft.TUNED:
                        self.assertIn('value="' + key + '"', page)
                with patch.object(ft, "run_tuned", return_value="cpu") as probe:
                    def send(key, name="own.safetensors", task="classification"):
                        return client.post("/weights?model=" + key, headers={"X-TabCompass":"1"},
                                           data=dict(weights=(io.BytesIO(weights()), name), task=task, device="cpu"))
                    for bad in ["custom_mothernet", "custom_unknown", "", "tabicl"]:
                        self.assertEqual(send(bad).status_code, 400)
                    self.assertEqual(send("custom_tabicl", "unknown.ckpt").status_code, 400)
                    self.assertEqual(send("custom_firepfn", task="regression").status_code, 400)
                    probe.assert_not_called()
                    reply = send("custom_tabicl")
                    self.assertEqual(reply.status_code, 200, reply.data)
                    self.assertNotIn("path", reply.json)
                    self.assertEqual(probe.call_args.args[:3], ("custom_tabicl","classification","cpu"))
                    probe.side_effect = RuntimeError("Weights do not match")
                    self.assertEqual(send("custom_tabicl").status_code, 400)
                    self.assertEqual(len(list(Path(app.extensions["tuned"].name).glob("*.safetensors"))), 1)
                    for key, task in (("custom_tabicl", "regression"), ("custom_kumo","classification")):
                        response = client.post("/run", headers={"X-TabCompass":"1"}, data={
                            "task":task, "model":key, "dataset":"iris", "weight_"+key:reply.json["token"]})
                        self.assertEqual(response.status_code, 400, response.data)
                        self.assertTrue("different task" in response.json["error"] or "checkpoint" in response.json["error"])
                app.extensions["tuned"].cleanup()


if __name__ == "__main__":
    unittest.main()
