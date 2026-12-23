"""No network or model installations in this suite."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import os
import ssl
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from tabcompass import model_access as access
from tabcompass._model_plan import model_plan, prepare_model, _registry
from tabcompass.catalog_adapters import prepare_catalog_model
from tabcompass.web import create_app


class Access(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home=Path(folder.name)
        env=patch.dict(os.environ,TABBENCHR_CACHE_DIR=str(self.home/"models"))
        env.start()
        self.addCleanup(env.stop)

    def test_full_catalog_has_policy_and_no_publisher_io_on_preview(self):
        with patch.object(access,"_head",side_effect=AssertionError("network")), \
             patch("tabcompass._runtime._installed_info",return_value={}):
            ids={key for key,row in _registry().items() if row.get("category")=="foundation"}
            self.assertEqual(ids, set(access.MANUAL)|set(access.OPEN))
            for key in ids:
                plan=model_plan(key,device="cpu")
                self.assertEqual(plan["manual"],key in access.MANUAL)
                self.assertTrue(plan["terms"].startswith("https://"))
                self.assertTrue(plan["access"]["zh"] and plan["access"]["en"])
                self.assertNotEqual(plan["access"]["mode"],"software")
                if key in access.MANUAL:
                    self.assertTrue(all(not f.get("url") for f in plan["files"]))
                    self.assertFalse(any("resolve/" in url for _,url in access._targets(plan)))
            self.assertEqual(len(access.OPEN), 11)
            self.assertEqual(len(access.MANUAL), 8)
            self.assertFalse(access.MANUAL.intersection(access.OPEN))
            self.assertTrue(set(access.LIMITED) <= access.MANUAL)
            for key in ("google_tabfm","limix","limix_2","limix_2_1016"):
                with self.assertRaises(ValueError):
                    model_plan(key,device="cpu")
            self.assertFalse(access.check_model_network("linear",device="cpu")["checks"])

    def test_forest_release_and_implementation_notices(self):
        from tabcompass._catalog_assets import prepare_assets
        from tabcompass.catalog_adapters import _weights
        plan = model_plan("tabforestpfn", device="cpu")
        self.assertEqual(plan["access"]["license"], "MIT")
        self.assertFalse(plan["manual"])
        self.assertEqual([t["task"] for t in plan["tasks"]], ["classification"])
        item, = plan["files"]
        self.assertEqual(item["size"], 155866764)
        self.assertEqual(item["sha256"], "a2969acf2eaee33e92496bb03acd07a84c8f8a5f517aeb6508a1f3dfbb8c4229")
        self.assertIn("/FelixdenBreejen/TabForestPFN/resolve/9c7138857460a25f86d20034cb034a7abf4230ac/tabforestpfn.pt", item["url"])
        spec = _weights()["tabforestpfn"]["classification"]
        job = dict(model="tabforestpfn", task="classification", store=str(self.home), manifest=dict(spec, revision="main"))
        with self.assertRaisesRegex(ValueError, "publisher permission"):
            prepare_assets(job)
        old = self.home / "old.pt"
        old.write_bytes(b"old checkpoint")
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare_assets(dict(job, manifest=spec, local=str(old)))
        self.assertEqual(old.read_bytes(), b"old checkpoint")
        for key in ("rtdl_resnet", "ft_transformer", "tabr", "node"):
            plan = model_plan(key, device="cpu")
            self.assertIn("pytorch_tabular" if key == "node" else "pytabkit", plan["terms"])
            self.assertNotEqual(plan["source"], plan["terms"])

    def test_both_task_terms_and_output_notices(self):
        for key in ("tabpfn_v2", "mitra_v2", "tabpfnmix_1_0"):
            tasks = model_plan(key, device="cpu")["tasks"]
            self.assertEqual(len({task["terms"] for task in tasks}), 2)
            for task in tasks:
                self.assertIn(task["revision"], task["terms"])
        for key in access.LIMITED:
            self.assertIn("商业", access.policy(key)["zh"])
            self.assertIn("outputs", access.policy(key)["en"])
        self.assertTrue(access.policy("custom_tabpfn_v2")["auto_stack"])
        self.assertFalse(access.policy("custom_tabpfn_3_5")["auto_stack"])

    def test_retired_models_have_no_entry_points(self):
        from tabcompass.benchmark import MODEL_IDS
        from tabcompass.inference import UQ_MODELS
        from tabcompass.catalog_adapters import OPTIONAL, _weights
        from tabcompass._finetune import TUNED
        from tabcompass._stacking import categories
        retired = {"tabstar_v1_1", "mothernet", "tabflex", "custom_tabstar_v1_1"}
        for table in (_registry(), _weights(), MODEL_IDS, UQ_MODELS, OPTIONAL, TUNED, categories(),
                      access.OPEN, access.MANUAL, access.ENCODERS, access.REVIEW_STACKING):
            self.assertTrue(retired.isdisjoint(table))
        with patch("tabcompass.catalog_adapters._invoke", side_effect=AssertionError("installer")):
            for key in retired:
                with self.assertRaises(ValueError):
                    model_plan(key, device="cpu")
            for edition in ("Python", "R"):
                client = create_app(edition, history_dir=self.home/edition).test_client()
                page = client.get("/").get_data(as_text=True).lower()
                for key in retired:
                    self.assertNotIn(key, page)
                    result = client.post("/models/setup", data={"model":key, "device":"cpu"},
                                         headers={"X-TabCompass":"1"})
                    self.assertEqual(result.status_code, 400, key)

    def test_manual_missing_is_blocked_before_creating_any_environments(self):
        with patch("tabcompass.catalog_adapters._invoke", side_effect=AssertionError("installer")), \
             patch("tabcompass.catalog_adapters._platform_requirement",return_value=None):
            for key in access.MANUAL:
                task=_registry()[key]["tasks"][0]
                out=prepare_model(key,task,device="cpu")
                self.assertFalse(out["ready"])
                self.assertEqual(out["results"][0]["status"],"blocked")
                with self.assertRaises(ValueError):
                    prepare_catalog_model(key,task,device="cpu")
        self.assertFalse((self.home/"models/catalog-v1/envs").exists())

    def test_probe_uses_head_and_never_sends_credentials_or_follows_redirects(self):
        url="https://huggingface.co/org/model"
        with patch.object(access,"build_opener") as build, patch.dict(os.environ, HF_TOKEN="unused-test-value"):
            session=build.return_value
            for code, label in [(302,"redirect"),(401,"access"),(403,"access"),(404,"http_error"),
                                (405,"head_unsupported"),(407,"proxy"),(429,"limited")]:
                session.open.side_effect=HTTPError(url,code,"",{},None)
                out=access._head(("both",url))
                self.assertEqual(out["status"],label)
                self.assertNotIn("unused-test-value",str(out))
                args=session.open.call_args[0][0]
                self.assertEqual(args.get_method(),"HEAD")
                self.assertNotIn("Authorization",args.headers)
            self.assertIsNone(build.call_args[0][0]().redirect_request())
            session.open.side_effect=URLError(ssl.SSLError())
            self.assertEqual(access._head(("both",url))["status"],"tls")
            before=session.open.call_count
            for dest in ["file:///here","https://huggingface.co@other.invalid","http://pypi.org/simple/"]:
                with self.assertRaises(ValueError):
                    access._head(("index",dest))
            self.assertEqual(session.open.call_count,before)

    def test_distinct_weights_and_macos_package_paths(self):
        direct=model_plan("tabicl",device="cpu")
        shared=model_plan("tabdpt",device="cpu")
        with patch("tabcompass.platform_support.host_info",return_value={"system":"Darwin"}):
            self.assertEqual([kind for kind,_ in access._targets(shared)],["index","packages","both"])
            self.assertEqual(set(k for k,_ in access._targets(direct)),{"index","packages","classification","regression"})

    def test_ui_checks_are_explicit_and_allowlisted(self):
        headers={"X-TabCompass":"1"}
        for edition in ("Python","R"):
            client=create_app(edition,history_dir=self.home/edition).test_client()
            args=dict(model="tabicl",device="cpu")
            with patch.object(access,"_head",return_value={"kind":"index","host":"pypi.org","status":"ok"}) as send:
                self.assertEqual(client.post("/models/network",data=args).status_code,403)
                for extra in (dict(url="https://other.invalid"),dict(model="unknown-id"),dict(task="other")):
                    self.assertEqual(client.post("/models/network",data={**args,**extra},headers=headers).status_code,400)
                send.assert_not_called()
                out=client.post("/models/network",data=args,headers=headers)
                self.assertGreater(len(out.get_json()["checks"]),1)
                self.assertEqual(client.post("/models/setup",data={"model":"sap_rpt_1_oss","device":"cpu"},headers=headers).status_code,400)

    def test_unclear_external_datasets_have_no_direct_link(self):
        path=Path(access.__file__).parent/"data/catalog.csv"
        with path.open(encoding="utf8") as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),73)
        self.assertTrue(all(d["license"] in {"CC-BY-4.0","CC0-1.0"} for d in records))
        self.assertNotIn("uci_360",{d["id"] for d in records})
        self.assertTrue(all(d["source"].startswith("https://archive.ics.uci.edu/") for d in records if d["access"]=="external"))
        self.assertTrue(all(d["license_url"] and d["creators"] for d in records if d["access"]=="bundled"))
        self.assertTrue(all(not d["download"] for d in records if d["access"]=="external" and not d["license_url"]))

    def test_manual_entries_never_offer_a_weight_download(self):
        headers = {"X-TabCompass": "1"}
        with patch("tabcompass.catalog_adapters._invoke", side_effect=AssertionError("installer")):
            for edition in ("R", "Python"):
                client = create_app(edition, history_dir=self.home/edition).test_client()
                states = client.get("/models?task=classification&device=cpu").get_json()["statuses"]
                for key in access.MANUAL:
                    self.assertTrue(states[key]["access"]["manual"])
                    self.assertTrue(all(not item.get("url") for item in states[key]["files"]))
                    for endpoint in ["/models/setup", "/prepare/classification"]:
                        self.assertEqual(client.post(endpoint,data={"model":key,"device":"cpu"},
                                                     headers=headers).status_code,400,key)
                self.assertEqual(states["tabforestpfn"]["access"]["mode"], "publisher")
                self.assertTrue(states["tabforestpfn"]["access"]["auto_stack"])
                page = client.get("/").get_data(as_text=True)
                self.assertIn('id="stackPolicy"', page)
                self.assertIn('data-review=', page)
                for model in access.REVIEW_STACKING:
                    self.assertFalse(states[model]["access"]["auto_stack"])
                self.assertIn("/tree/", states["tabpfn_3_5"]["publisher_page"])

    def test_import_can_fetch_only_allowlisted_encoder_files(self):
        import sys
        from types import SimpleNamespace
        from tabcompass._catalog_assets import prepare_assets
        from tabcompass.catalog_adapters import _weights
        seen = []
        def download(repo_id, filename, revision, cache_dir):
            self.assertIn((repo_id,revision),access.ENCODERS.values())
            seen.append(repo_id)
            path = Path(cache_dir) / ("models--" + repo_id.replace("/","--")) / "snapshots" / revision / filename
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"encoder")
            return str(path)
        with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(hf_hub_download=download)):
            for key in access.MANUAL:
                job = dict(model=key,task="classification",store=str(self.home/key),local=None,
                           manifest=_weights()[key]["classification"])
                with self.assertRaisesRegex(ValueError, "import"):
                    prepare_assets(job)
            self.assertFalse(seen)
            for key, (repo,_) in access.ENCODERS.items():
                local = self.home / ("input-" + key)
                local.mkdir()
                manifest = _weights()[key]["classification"]
                for file in manifest["files"]:
                    (local / file["name"]).write_bytes(b"fixture")
                with patch("tabcompass._catalog_assets.valid",side_effect=lambda f, _: f.is_file()):
                    prepare_assets(dict(model=key,task="classification",store=str(self.home/key),
                                        local=str(local),manifest=manifest))
                self.assertEqual(seen,[repo]*6)
                seen.clear()
