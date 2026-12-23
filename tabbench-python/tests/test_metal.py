"""Platform policy simulations. These cannot replace native Apple GPU tests."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabcompass import _runtime as runtime
from tabcompass import platform_support as ps
from tabcompass import catalog_adapters as cat
from tabcompass._model_plan import _requests
from tabcompass._process import run_with_fallback


def host(os="Darwin", arch="arm64", mac="14.6", translated=False):
    return dict(system=os, arch=arch, release=mac, python="3.12.12", bits=64,
                implementation="CPython", free_threaded=False, translated=translated)


class Devices(unittest.TestCase):
    def test_mac_selective_routing_and_storage(self):
        state = dict(mps=True, cuda=False, backends=["tabicl", "tabdpt", "tabm", "kumo"])
        with patch.object(ps, "host_info", return_value=host()), \
             patch.object(runtime, "_installed_info", return_value={}), \
             patch.object(runtime, "_info", side_effect=lambda c,k: state if k=="cpu" else {}):
            self.assertEqual([d["id"] for d in runtime.device_options()], ["auto", "cpu", "mps"])
            for model in runtime.MPS_MODELS:
                exe, actual = runtime.resolve_runtime(model=model)
                self.assertEqual(actual,"mps")
                self.assertEqual(runtime.resolve_runtime("cpu",model=model),(exe,"cpu"))
            self.assertEqual(_requests("tabicl",device="mps")[0],"tabicl")
            for model in ["kumo","tabdpt","custom_tabdpt"]:
                for dev in ("auto","mps"):
                    self.assertEqual(runtime.resolve_runtime(dev,model=model)[1],"cpu")
            self.assertEqual(cat._paths("tabpfn_3_5","regression","cpu"),
                             cat._paths("tabpfn_3_5","regression","mps"))
            self.assertTrue(cat._tabpfn_metal("tabpfn_3_5"))
            self.assertFalse(cat._tabpfn_metal("firepfn"))
            self.assertTrue(cat._platform_requirement("firepfn"))
            self.assertEqual(ps._packages("xgboost",host()),["xgboost==3.4.1"])
            self.assertIsNone(ps.installer_requirement("xgboost",host=host()))

    def test_mac_missing_metal_or_translated(self):
        with patch.object(ps, "host_info", return_value=host(mac="13.4")), \
             patch.object(runtime, "_installed_info", return_value={"mps":False}), \
             patch.object(runtime, "_info", return_value={}):
            self.assertFalse(runtime.device_options()[-1]["available"])
            self.assertEqual(runtime.resolve_runtime()[1],"cpu")
            self.assertFalse(cat._tabpfn_metal("tabpfn_3_5"))
            with self.assertRaises(RuntimeError):
                runtime.resolve_runtime("mps")
        with patch.object(ps, "host_info", return_value=host(arch="x86_64",translated=True)):
            self.assertEqual([d["id"] for d in runtime.device_options()],["auto","cpu"])
            with self.assertRaises(ValueError):
                _requests("tabicl",device="mps")
        with patch.object(ps, "host_info", return_value=host(os="Windows")):
            self.assertTrue(ps.installer_requirement("tabsil_1_5",torch=True))
            with self.assertRaisesRegex(ValueError,"Apple Silicon"):
                _requests("tabicl",device="mps")

    def test_tabpfn_requires_individual_task_receipts_and_respects_explicit_cpu(self):
        model = "tabpfn_3_5"
        with TemporaryDirectory() as tmp, patch.object(ps, "host_info", return_value=host()), \
             patch.object(cat, "cache_root", return_value=Path(tmp)):
            for task,metal in [("classification",True),("regression",False)]:
                root,exe,receipt,_ = cat._paths(model,task,"auto")
                exe.parent.mkdir(parents=True,exist_ok=True)
                exe.touch()
                weight = root/"model"
                if not weight.exists():
                    weight.write_bytes(b"local-test-file")
                receipt.parent.mkdir(parents=True,exist_ok=True)
                receipt.write_text(json.dumps({"checked":[[str(weight),weight.stat().st_size,weight.stat().st_mtime_ns]],
                                              "assets":{"file":str(weight)},"mps_checked":metal,
                                              "release":cat._release_key(model,task)}),"utf-8")
                self.assertEqual(cat.catalog_runtime(model,task,"auto")[1],"mps" if metal else "cpu")
                self.assertEqual(cat.catalog_runtime(model,task,"cpu")[1],"cpu")
                self.assertEqual(cat.catalog_status(model,task,"mps")["ready"],metal)
            weight.write_bytes(b"changed")
            self.assertFalse(cat.catalog_status(model,"classification","mps")["ready"])

    def test_worker_unavailable_message_preserves_explicit_device_choice(self):
        def attempt(device, remaining):
            if device != "cpu":
                raise RuntimeError("CUDA is unavailable in the selected runtime.")
            return {"device":"cpu"}
        self.assertEqual(run_with_fallback("auto",30,attempt)["fallback"],"cuda_to_cpu")
        with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
            run_with_fallback("cuda",30,attempt)

    def test_failed_metal_operation_retries_once_inside_existing_budget(self):
        called=[]
        def attempt(device, timeout):
            called.append((device,timeout))
            if device!="cpu":
                raise RuntimeError("MPS backend out of memory")
            return {}
        out=run_with_fallback("auto",30,attempt)
        self.assertEqual(out["fallback"],"mps_to_cpu")
        self.assertEqual([row[0] for row in called],["auto","cpu"])
        self.assertTrue(0<called[-1][1]<=30)
        with self.assertRaises(RuntimeError):
            run_with_fallback("mps",30,attempt)
        self.assertEqual(len(called),3)
