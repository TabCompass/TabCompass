"""Dual setup, re-entry, compatibility and privacy checks. No external files."""
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabcompass import model_plan, prepare_model
from tabcompass import _model_plan as plans, catalog_adapters as catalog
from tabcompass.web import create_app

BOTH = ["classification", "regression"]


class ModelPlanTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.cache = self.folder / "models"
        stack.enter_context(patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache)))
        stack.enter_context(patch("tabcompass._runtime._installed_info", return_value={}))
        self.client = create_app(history_dir=self.folder/"history").test_client()
        self.headers = {"X-TabCompass":"1", "X-TabCompass-Language":"en"}

    def test_offline_plan_both_shared_distinct_and_single_task(self):
        with patch.object(catalog, "prepare_catalog_model") as setup:
            plan = model_plan("tabpfn", device="cpu")
            self.assertEqual([x["task"] for x in plan["tasks"]], BOTH)
            self.assertEqual(plan["shared_files"], 1)
            self.assertEqual(plan["estimated_bytes"], 876027932)
            self.assertEqual(plan["files"][0]["tasks"], BOTH)
            self.assertTrue(plan["terms"].startswith("https://"))
            self.assertEqual(len(model_plan("tabpfn",version="2.5",device="cpu")["files"]), 2)
            self.assertEqual(len(model_plan("tabpfn",task="regression", version="2.5",device="cpu")["files"]),1)
            self.assertEqual(len(model_plan("tabforestpfn",device="cpu")["tasks"]),1)
            self.assertEqual(model_plan("tabforestpfn",device="cpu")["estimated_bytes"],155866764)
            self.assertTrue(model_plan("sap_rpt_1_oss",device="cpu")["manual"])
            self.assertFalse(prepare_model("sap_rpt_1_oss",device="cpu")["ready"])
            self.assertFalse(self.cache.exists())
            setup.assert_not_called()

    def test_catalog_integrity_and_all_registered_plans(self):
        for k,meta in plans._registry().items():
            with self.subTest(model=k):
                plan=model_plan(k,device="cpu")
                self.assertEqual([t["task"] for t in plan["tasks"]],meta["tasks"])
                self.assertEqual(len({f["url"] or (f["name"],tuple(f["tasks"])) for f in plan["files"]}),len(plan["files"]))
                self.assertFalse(any(t["task"] not in BOTH for t in plan["tasks"]))
                if meta.get("category")=="foundation":
                    self.assertTrue(plan["files"])
                    self.assertTrue(plan["terms"].startswith("https://"))

    def test_partial_success_retry_reuses_ready_task(self):
        ready=set()
        def status(key,task,device):
            return dict(ready=task in ready,device=device)
        def prepare(key,task,device,weights_path):
            if task=="regression" and len(calls)==2:
                raise RuntimeError("regression verification failed")
            ready.add(task)
            return {"ready":True,"device":"cpu"}
        calls=[]
        with patch.object(plans,"_status",side_effect=status), patch.object(
                catalog,"prepare_catalog_model",side_effect=prepare) as setup:
            def record(e):
                if e["type"]=="prepare":
                    calls.append(e["task"])
            partial=prepare_model("tabicl", device="cpu",progress_callback=record)
            self.assertFalse(partial["ready"])
            self.assertEqual(partial["ready_tasks"],["classification"])
            self.assertIn("regression verification failed",partial["message"])
            again=prepare_model("tabicl",device="cpu",progress_callback=record)
            self.assertTrue(again["ready"])
            self.assertEqual([r["status"] for r in again["results"]],["reused","ready"])
            self.assertEqual(again["ready_tasks"],BOTH)
            self.assertEqual(setup.call_count,3)

    def test_old_regression_only_weights_not_downloaded_again(self):
        model="tabpfn_3_5"
        root=self.cache/"catalog-v1"
        path=root/"weights"/model/"regression"
        spec=catalog._weights()[model]["regression"]
        name=spec["files"][0]["name"]
        self.assertEqual(catalog._weight_store(root,model,"regression").name,"classification")
        rootfile=path/"hub"/("models--"+spec["repo"].replace("/","--"))/"snapshots"/spec["revision"]/name
        rootfile.parent.mkdir(parents=True)
        rootfile.write_bytes(b"tiny")
        self.assertEqual(catalog._weight_store(root,model,"classification"),path)
        # A valid cached release still requires an offline runtime check.
        pinned = dict(size=4, digest=hashlib.sha256(b"tiny").hexdigest())
        with patch.dict(spec["files"][0], pinned), patch.dict(catalog._weights()[model]["classification"]["files"][0], pinned):
            plan=model_plan(model,device="cpu")
            self.assertEqual(plan["estimated_bytes"],0)
            self.assertFalse(plan["ready"])
            rootfile.write_bytes(b"fake")
            self.assertEqual(model_plan(model,device="cpu")["estimated_bytes"],4)

    def test_receipt_tracks_model_release_not_application_version(self):
        model,task="lightgbm","classification"
        root,exe,state,_=catalog._paths(model,task,"cpu")
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"virtual interpreter")
        state.parent.mkdir(parents=True)
        checked=[str(exe),exe.stat().st_size,exe.stat().st_mtime_ns]
        def record(**kwargs):
            state.write_text(json.dumps(dict(checked=[checked],assets={},**kwargs)),encoding="utf-8")
        record()
        self.assertTrue(catalog.catalog_status(model,task,"cpu")["ready"])
        record(release=catalog._release_key(model,task))
        self.assertTrue(catalog.catalog_status(model,task,"cpu")["version_tracked"])
        with patch.dict(catalog.PACKAGES,lightgbm=["lightgbm==0.0.test"]):
            new=catalog.catalog_status(model,task,"cpu")
            self.assertFalse(new["ready"])
            self.assertTrue(new["needs_update"])

    def test_stream_defaults_to_both_and_rejects_untrusted_requests(self):
        for edition in ("Python","R"):
            client=create_app(edition,history_dir=self.folder/edition).test_client()
            preview=client.get("/models/plan?model=tabpfn&device=cpu").get_json()
            self.assertEqual(preview["shared_files"],1)
            req={"model":"tabicl","device":"cpu"}
            with patch.object(plans,"_status",return_value={"device":"cpu","ready":False}), \
                    patch.object(catalog,"prepare_catalog_model",return_value={"device":"cpu","ready":True}) as setup:
                self.assertEqual(client.post("/models/setup",data=req).status_code,403)
                for invalid in (dict(req,extra="x"),dict(req,task="unknown"),dict(req,device="unknown-device"),{}):
                    self.assertEqual(client.post("/models/setup",data=invalid,headers=self.headers).status_code,400)
                setup.assert_not_called()
                response=client.post("/models/setup/stream",data=req,headers=self.headers)
                self.assertEqual(response.status_code,200)
                events=[json.loads(x) for x in response.data.splitlines()]
                self.assertEqual([e["type"] for e in events],["prepare","prepared","prepare","prepared","result"])
                self.assertEqual(events[-1]["result"]["ready_tasks"], BOTH)
                self.assertEqual(events[-2]["completed"],2)
                self.assertEqual(setup.call_count,2)
                single=client.post("/models/setup",data=dict(req,task="regression"),headers=self.headers)
                self.assertEqual(single.get_json()["ready_tasks"],["regression"])

    def test_shared_upload_is_verified_for_both_in_one_staging_folder(self):
        key="tabpfn_3_5"
        content=b"test fixture"
        spec=dict(name="model.safetensors",size=len(content),digest=hashlib.sha256(content).hexdigest())
        common=dict(files=[spec],repo="example/workbench",revision="a"*40)
        folders=[]
        def install(model,task,device,weights_path):
            folders.append(Path(weights_path))
            self.assertEqual((folders[-1]/spec["name"]).read_bytes(),content)
            return {"ready":True,"device":"cpu"}
        with patch.object(catalog,"_weights",return_value={key:{t:common for t in BOTH}}), \
                patch.object(catalog,"prepare_catalog_model",side_effect=install):
            response=self.client.post("/prepare/classification?model="+key,
                    data={"model":key,"device":"cpu","weights":(BytesIO(content),spec["name"])},headers=self.headers)
            self.addCleanup(response.request.input_stream.close)
            self.assertEqual(response.get_json()["ready_tasks"],BOTH)
            self.assertEqual(len(set(folders)),1)
            self.assertFalse(folders[0].exists())
