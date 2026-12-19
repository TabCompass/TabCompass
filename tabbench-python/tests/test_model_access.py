"""No network or model installations in this suite."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import os
import ssl
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from tabbench import model_access as access
from tabbench._model_plan import model_plan, prepare_model, _registry
from tabbench.catalog_adapters import prepare_catalog_model
from tabbench.web import create_app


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
             patch("tabbench._runtime._installed_info",return_value={}):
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
            self.assertEqual(len(access.OPEN), 10)
            self.assertEqual(len(access.MANUAL), 12)
            self.assertFalse(access.MANUAL.intersection(access.OPEN))
            self.assertTrue(set(access.LIMITED) <= access.MANUAL)
            for key in ("google_tabfm","limix","limix_2","limix_2_1016"):
                with self.assertRaises(ValueError):
                    model_plan(key,device="cpu")
            self.assertFalse(access.check_model_network("linear",device="cpu")["checks"])

    def test_manual_missing_is_blocked_before_creating_any_environments(self):
        with patch("tabbench.catalog_adapters._invoke", side_effect=AssertionError("installer")), \
             patch("tabbench.catalog_adapters._platform_requirement",return_value=None):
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
        with patch("tabbench.platform_support.host_info",return_value={"system":"Darwin"}):
            self.assertEqual([kind for kind,_ in access._targets(shared)],["index","packages","both"])
            self.assertEqual(set(k for k,_ in access._targets(direct)),{"index","packages","classification","regression"})

    def test_ui_checks_are_explicit_and_allowlisted(self):
        headers={"X-TabBench":"1"}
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
                self.assertEqual(client.post("/models/setup",data={"model":"tabstar_v1_1","device":"cpu"},headers=headers).status_code,400)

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
        headers = {"X-TabBench": "1"}
        with patch("tabbench.catalog_adapters._invoke", side_effect=AssertionError("installer")):
            for edition in ("R", "Python"):
                client = create_app(edition, history_dir=self.home/edition).test_client()
                states = client.get("/models?task=classification&device=cpu").get_json()["statuses"]
                for key in access.MANUAL:
                    self.assertTrue(states[key]["access"]["manual"])
                    self.assertTrue(all(not item.get("url") for item in states[key]["files"]))
                    for endpoint in ["/models/setup", "/prepare/classification"]:
                        self.assertEqual(client.post(endpoint,data={"model":key,"device":"cpu"},
                                                     headers=headers).status_code,400,key)
                self.assertNotIn("publisher_page",states["tabforestpfn"])
                self.assertIn("/tree/", states["tabpfn_3_5"]["publisher_page"])

    def test_import_can_fetch_only_allowlisted_encoder_files(self):
        import sys
        from types import SimpleNamespace
        from tabbench._catalog_assets import prepare_assets
        from tabbench.catalog_adapters import _weights
        seen = []
        def download(repo_id, filename, revision, cache_dir):
            self.assertIn((repo_id,revision),access.ENCODERS.values())
            seen.append(repo_id)
            path = Path(cache_dir) / ("models--" + repo_id.replace("/","--")) / "snapshots" / revision / filename
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"encoder")
            return str(path)
        with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(hf_hub_download=download)):
            for key in access.MANUAL - {"mothernet","tabflex","tabforestpfn"}:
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
                with patch("tabbench._catalog_assets.valid",side_effect=lambda f, _: f.is_file()):
                    prepare_assets(dict(model=key,task="classification",store=str(self.home/key),
                                        local=str(local),manifest=manifest))
                self.assertEqual(seen,[repo]*6)
                seen.clear()
