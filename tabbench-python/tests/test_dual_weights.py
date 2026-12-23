"""Task-specific setup plans, immutable caches and download recovery. No external network."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _model_plan as plan, catalog_adapters as catalog, _storage_home as storage
from tabcompass._catalog_assets import prepare_assets
from tabcompass._weight_cache import cached_files
from tabcompass.web import create_app


class DualWeights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.hub = self.home / "hub"
        self.cache = self.home / "models"
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache), HF_HUB_CACHE=str(self.hub),
                         HF_HOME=str(self.home), HUGGINGFACE_HUB_CACHE="")
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def file(name, blob):
        return dict(name=name, size=len(blob), digest=hashlib.sha256(blob).hexdigest())

    def release(self, name, blob):
        return dict(repo="pinned/test", revision="release", files=[self.file(name, blob)])

    def store(self, spec, blob):
        path = self.hub / "models--pinned--test/snapshots/release" / spec["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return path

    def test_all_distinct_checkpoints_offer_both_tasks_from_either_view(self):
        client = create_app(history_dir=self.home / "history").test_client()
        distinct = {k for k, row in catalog._weights().items()
                    if row.get("classification") and row.get("regression")
                    and row["classification"] != row["regression"]} | {"tabicl", "kumo"}
        for task in ("classification", "regression"):
            states = client.get("/models?task=" + task + "&device=cpu").get_json()["statuses"]
            self.assertEqual({k for k, row in states.items() if row.get("separate_weights")}, distinct)
            for key in distinct:
                self.assertIn("other_ready", states[key])
                result = plan.model_plan(key, device="cpu")
                self.assertTrue(result["separate_weights"])
                self.assertEqual({row["task"] for row in result["tasks"]}, {"classification", "regression"})

    def test_repaired_checkpoint_same_size_and_timestamp(self):
        import os
        good = b"b" * 65536
        spec = self.release("preview.ckpt", good)
        path = self.store(spec["files"][0], b"a"*len(good))
        before = path.stat()
        with patch.dict(catalog._weights()["tabpfn_2_5"], regression=spec):
            self.assertEqual(cached_files("tabpfn_2_5", "regression"), {})
            path.write_bytes(good)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(cached_files("tabpfn_2_5", "regression"), {"preview.ckpt":path})

    def test_prior_hub_cache_is_rechecked_and_reused_without_publisher_download(self):
        spec = self.release("default.ckpt", b"good")
        model = "tabpfn_2_5"
        path = self.store(spec["files"][0], b"fake")
        with patch.dict(catalog._weights()[model], regression=spec):
            self.assertEqual(cached_files(model,"regression"), {})
            path.write_bytes(b"good")
            self.assertEqual(cached_files(model,"regression"), {"default.ckpt":path})
            preview = plan.model_plan(model, device="cpu")
            self.assertTrue(preview["manual"])
            self.assertNotIn(str(self.home), json.dumps(preview))
            self.assertFalse(plan.model_plan(model, task="regression", device="cpu")["manual"])
            job = dict(model=model, manifest=spec, task="regression", store=str(self.cache / "r"),
                       cached={"default.ckpt":str(path)})
            record = prepare_assets(job)
            self.assertEqual(Path(record["assets"]["file"]).read_bytes(), b"good")
            path.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                prepare_assets(job)

    def test_partial_upload_uses_only_correct_task_cache(self):
        model = "causilo_1_5"
        manifest = self.release("regressor/config.json", b"one")
        manifest["files"].append(self.file("regressor/model.safetensors", b"two"))
        self.store(manifest["files"][0], b"one")
        client = create_app(history_dir=self.home / "history").test_client()
        def check(key, task, device, folder):
            self.assertEqual((key,task),(model,"regression"))
            self.assertEqual((Path(folder)/"regressor/config.json").read_bytes(), b"one")
            self.assertEqual((Path(folder)/"regressor/model.safetensors").read_bytes(),b"two")
            return {"ready":True}
        with patch.dict(catalog._weights()[model], regression=manifest), \
             patch.object(catalog,"prepare_catalog_model",side_effect=check) as prepare:
            response = client.post("/prepare/regression?model="+model, headers={"X-TabCompass":"1"},
                data=dict(model=model,weights=(io.BytesIO(b"two"),"model.safetensors")))
            self.assertEqual(response.status_code,200,response.get_data())
            prepare.assert_called_once()

    def test_builtin_setup_uses_verified_hub_files_from_public_api(self):
        from tabcompass import foundation, kumo
        for model, repo, revision, prefix, manifest in (
            ("tabicl", "jingang--TabICL", foundation.ICL_REV, "", foundation.CHECKPOINTS),
            ("kumo", "nvidia--Kumo-Tabular", kumo.REV, "small", kumo.FILES),
        ):
            for task in ("classification", "regression"):
                blob = (model + task).encode()
                name = task + ".pt"
                source = self.hub / ("models--" + repo) / "snapshots" / revision / prefix / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(blob)
                value = (name, len(blob), hashlib.sha256(blob).hexdigest())
                with patch.dict(manifest, {task:value}), \
                     patch.object(foundation, "resolve_runtime", return_value=("python","cpu")), \
                     patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                    state = foundation.prepare_foundation(task, model=model, device="cpu")
                    self.assertTrue(state["ready"])
                    self.assertEqual(Path(state["weight_path"]).read_bytes(), blob)
                    with patch.object(foundation, "_store_release", side_effect=AssertionError("copied twice")):
                        self.assertTrue(plan.prepare_model(model, task, device="cpu")["ready"])

    def test_same_filename_in_two_task_folders(self):
        for task in ("classification", "regression"):
            (self.home / task).mkdir()
            (self.home / task / "model.safetensors").write_text(task, encoding="utf-8")
        def check(key, task, device, weights_path):
            self.assertEqual((Path(weights_path) / "model.safetensors").read_text(encoding="utf-8"), task)
            return dict(ready=True, device=device)
        with patch.object(catalog, "prepare_catalog_model", side_effect=check) as prepare:
            self.assertTrue(plan.prepare_model("causilo_1_5", weights_path=self.home, device="cpu")["ready"])
            self.assertEqual(prepare.call_count, 2)

    def test_compatible_old_family_is_read_only_and_explicit_gpu_is_respected(self):
        old = self.home / "previous"
        prefix = old / "catalog-v1/envs/tabpfn-cpu"
        exe = prefix / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
        exe.parent.mkdir(parents=True)
        exe.touch()
        (prefix/"pyvenv.cfg").touch()
        marker = prefix/".tabbench-deps"
        marker.write_text(json.dumps(catalog.PACKAGES["tabpfn"]),encoding="utf-8")
        with patch.object(storage,"read_roots",return_value=(self.cache,old)), \
             patch.object(catalog,"selected_device",side_effect=lambda d,*a,**kw:"cuda" if d=="auto" else d):
            model = "tabpfn_2_5"
            root, target, receipt, actual = catalog._paths(model,"classification","auto",installing=True)
            self.assertEqual(actual,"cpu")
            self.assertTrue(receipt.is_relative_to(self.cache))
            self.assertEqual(catalog._backend(model,actual,target),exe)
            self.assertEqual(catalog._paths(model,"classification","cuda")[3],"cuda")
            marker.write_text("[]", encoding="utf-8")
            self.assertEqual(catalog._paths(model,"classification","auto")[3],"cuda")

    def test_retry_only_transient_install_errors(self):
        def fail(*a, **kw):
            kw["stdout"].write(b"TimeoutError: The read operation timed out")
            return type("Process", (), dict(returncode=1))
        with patch.object(catalog.subprocess,"run",side_effect=fail) as run:
            with self.assertRaisesRegex(RuntimeError, "Dependency download timed out"):
                catalog._invoke(["venv","-m","pip","install","torch"],{})
            self.assertEqual(run.call_count,2)
        self.assertEqual(storage.download_env({"HF_HUB_DOWNLOAD_TIMEOUT":"305"})["HF_HUB_DOWNLOAD_TIMEOUT"],"305")
