"""Only exercise ephemeral synthetic model stores."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import model_storage, removal_plan, remove_model
from tabcompass import _shared_deps as shared
from tabcompass._foundation_weights import CHECKPOINTS, DPT_CHECKPOINT
from tabcompass._model_lock import model_access, ModelBusy
from tabcompass._runtime import setup_lock
from tabcompass.web import create_app


class ManagedFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.cache = self.base / "cache"
        self.cache.mkdir()
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache))
        env.start()
        self.addCleanup(env.stop)

    def write(self, path, data="test"):
        p = self.cache / path
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(data, "utf8")
        return p

    def runtime(self, relative):
        prefix = self.cache / relative
        self.write(relative + "/pyvenv.cfg", "version = 3.12")
        self.write(relative + ("/Scripts/python.exe" if os.name == "nt" else "/bin/python"))
        shared.site(prefix).mkdir(parents=True)
        return prefix

    def remove(self, key):
        plan = removal_plan(key)
        return remove_model(key, plan["token"])

    def test_multiple_checkpoints_and_user_files(self):
        old = self.write("custom/my-finetune.onnx")
        original = self.write("weights/do-not-remove.bin")
        log = self.write("experiments/results.sqlite3")
        dpt = self.write("weights/" + DPT_CHECKPOINT[0])
        icl = [self.write("weights/" + spec[0]) for spec in CHECKPOINTS.values()]
        runtime = self.runtime("tabicl-2.2.1")
        plan = self.remove("tabicl")
        self.assertEqual(plan["bytes"], 8)
        self.assertTrue(all(not p.exists() for p in icl))
        self.assertTrue(all(p.exists() for p in (old, original, log, dpt, runtime)))
        self.remove("runtime-cpu")
        self.assertFalse(runtime.exists())
        self.assertTrue(dpt.exists())

    def test_shared_catalog_receipts_and_private_weight_paths(self):
        a = self.runtime("catalog-v1/envs/tabpfn-cpu")
        b = self.runtime("catalog-v1/envs/tabpfn-cuda")
        for name, task in (("tabpfn_3", "classification-cpu"), ("tabpfn_3", "regression-cuda"),
                           ("tabpfn_v2", "regression-cpu")):
            self.write("catalog-v1/verified/" + name + "/" + task + ".json", "{}")
        one = self.write("catalog-v1/weights/tabpfn_3/regression/hub/model.ckpt")
        other = self.write("catalog-v1/weights/tabpfn_v2/regression/hub/model.ckpt")
        plan = self.remove("tabpfn_3")
        self.assertEqual(plan["shared"], ["tabpfn_v2"])
        self.assertTrue(a.exists() and other.exists())
        self.assertFalse(b.exists() or one.exists())
        self.remove("tabpfn_v2")
        self.assertFalse(a.exists() or other.exists())

    def test_stale_confirmation_and_invalid_key(self):
        path = self.write("weights/" + DPT_CHECKPOINT[0])
        original = removal_plan("tabdpt")
        path.write_text("new download")
        with self.assertRaisesRegex(ValueError, "changed"):
            remove_model("tabdpt", original["token"])
        for key in ("../weights", str(self.base), "weights", "custom_tabdpt", "unknown", "linear"):
            with self.assertRaises(ValueError):
                remove_model(key, original["token"])
        self.assertTrue(path.exists())

    def test_removal_skips_symlinks_and_untrusted_receipts(self):
        target = self.write("custom/own-file.pt")
        receipt = self.write("catalog-v1/verified/lightgbm/regression-cpu.json",
                             json.dumps({"assets": {"file": str(target)}, "checked": [[str(target), 4, 1]]}))
        self.remove("lightgbm")
        self.assertTrue(target.exists())
        self.assertFalse(receipt.exists())
        weights = self.cache / "weights"
        weights.mkdir()
        try:
            (weights / DPT_CHECKPOINT[0]).symlink_to(target)
        except OSError:
            # Standard Windows users cannot create symlinks. Simulate the
            # reparse attribute returned by lstat on a directory junction.
            from types import SimpleNamespace
            from tabcompass._model_storage import _linked
            self.assertTrue(_linked(SimpleNamespace(st_mode=0, st_file_attributes=1024)))
            fake = self.write("weights/" + DPT_CHECKPOINT[0])
            original = Path.lstat
            def linked(p):
                if p == fake:
                    return SimpleNamespace(st_mode=0, st_file_attributes=1024)
                return original(p)
            with patch.object(Path, "lstat", linked), self.assertRaises(ValueError):
                removal_plan("tabdpt")
            self.assertTrue(target.exists())
            return
        with self.assertRaises(ValueError):
            removal_plan("tabdpt")
        self.assertTrue(target.exists())

    def test_process_and_setup_locks(self):
        path = self.write("weights/" + DPT_CHECKPOINT[0])
        token = removal_plan("tabdpt")["token"]
        with model_access(self.cache), model_access(self.cache):
            with self.assertRaises(ModelBusy):
                remove_model("tabdpt", token)
        with setup_lock(self.cache):
            with self.assertRaises(RuntimeError):
                remove_model("tabdpt", token)
        self.assertTrue(path.exists())
        self.remove("tabdpt")
        self.assertFalse(path.exists())

    def test_shared_math_is_counted_once_and_kept_until_last_consumer(self):
        layer = shared.pool(self.cache) / "math"
        self.write(layer / shared.MARK, json.dumps(dict(name="math", abi=shared.abi())))
        for pkg in ("numpy", "scipy", "scikit_learn"):
            self.write(layer / (pkg+"-1.dist-info") / "RECORD")
        self.write(layer / "large.so", "x"*10000)
        for model in ("lightgbm", "ebm"):
            prefix = self.runtime(f"catalog-v1/envs/{model}-cpu")
            self.write(shared.site(prefix) / shared.FILE, os.path.relpath(layer, shared.site(prefix))+"\n")
            self.write(f"catalog-v1/verified/{model}/regression-cpu.json", "{}")
        info = model_storage()
        self.assertEqual(info["bytes"], sum(row["bytes"] for row in info["models"]) + info["shared_bytes"])
        self.assertGreater(info["shared_bytes"], 10000)
        self.remove("lightgbm")
        self.assertTrue(layer.exists())
        self.assertGreater(self.remove("ebm")["bytes"], 10000)
        self.assertFalse(layer.exists())
        self.assertEqual(model_storage()["bytes"], 0)

    def test_failed_rename_rolls_back(self):
        paths = [self.write("weights/"+entry[0]) for entry in CHECKPOINTS.values()]
        before = Path.rename
        def fail(path, dest):
            if path == paths[1]:
                raise PermissionError("in use")
            return before(path, dest)
        with patch.object(Path, "rename", fail):
            with self.assertRaises(PermissionError):
                self.remove("tabicl")
        self.assertTrue(all(p.exists() for p in paths))

    def test_web_requires_local_confirmation_for_each_entry(self):
        for edition in ("Python", "R"):
            with self.subTest(edition=edition):
                path = self.write("weights/" + DPT_CHECKPOINT[0])
                app = create_app(edition, history_dir=self.base/"history")
                client = app.test_client()
                url = "/models/storage"
                self.assertEqual(client.post(url, data={"action":"list"}).status_code, 403)
                headers = {"X-TabCompass":"1"}
                def call(action, **params):
                    return client.post(url, data=dict(id="tabdpt", action=action, **params), headers=headers)
                with patch("tabcompass._model_storage._measure", side_effect=AssertionError("slow disk scan")):
                    self.assertEqual(call("entries").json, {"entries": ["tabdpt"]})
                self.assertEqual(call("list").json["models"][0]["id"], "tabdpt")
                self.assertEqual(call("remove").status_code, 400)
                token = call("preview").json["token"]
                self.assertEqual(call("remove", confirm="remove", token="fake").status_code, 409)
                self.assertTrue(path.exists())
                self.assertEqual(call("remove", confirm="remove", token=token).status_code, 200)
                self.assertEqual(call("entries").json, {"entries": []})
                self.assertFalse(path.exists())
