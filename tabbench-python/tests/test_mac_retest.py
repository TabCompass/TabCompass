"""Offline checks for the 1.0 Mac retest, including both workbench entry points."""
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _process, _tables, foundation, platform_support as ps
from tabcompass._model_plan import model_plan
from tabcompass.web import create_app


class MacRetest(unittest.TestCase):
    def test_auto_metal_retry_with_full_native_log(self):
        for log in ("MPSNDArray buffer is not large enough. Must be 39552 bytes",
                    "MPSNDArray: assertion failed\nbuffer is not large enough\nResource tracker warning"):
            calls = []
            def attempt(device, budget):
                calls.append(device)
                if device == "cpu":
                    self.assertTrue(0 < budget <= 30)
                    return {}
                raise RuntimeError(_process.worker_failure(log, "abort"))
            self.assertEqual(_process.run_with_fallback("auto", 30, attempt)["fallback"], "mps_to_cpu")
            self.assertEqual(calls, ["auto", "cpu"])
            with self.assertRaises(RuntimeError):
                _process.run_with_fallback("mps", 30, attempt)
            self.assertEqual(calls[-1], "mps")
        for error in (RuntimeError("buffer is not large enough"), RuntimeError("invalid input"),
                      TimeoutError("time limit")):
            def fail(device, budget):
                self.assertEqual(device, "auto")
                raise error
            with self.assertRaises(type(error)):
                _process.run_with_fallback("auto", 30, fail)

    def test_abort_tag_requires_auto_and_actual_metal(self):
        with tempfile.TemporaryDirectory() as temp:
            for selected, actual, code, retry in [("auto","mps",-6,True), ("auto","mps",-11,True),
                                                  ("auto","mps",1,False), ("auto","cpu",-6,False),
                                                  ("mps","mps",-6,False)]:
                state = dict(ready=True, device=actual, cache_dir=temp, weight_path="fixture")
                with patch.object(foundation, "foundation_status", return_value=state), \
                        patch.object(foundation, "resolve_runtime", return_value=("fixture", actual)), \
                        patch.object(foundation.subprocess, "run", return_value=subprocess.CompletedProcess(
                            [], code, stdout="", stderr="")), self.assertRaises(RuntimeError) as failure:
                    foundation.predict_foundation([[1.],[2.]], [1.,2.], [[3.]], "regression", device=selected)
                self.assertEqual("MPS backend" in str(failure.exception), retry)

    def test_macos_openmp_preview_never_installs(self):
        for os_name in ("Windows", "Linux", "Darwin"):
            for state in ("missing", "found", "unloadable", "unknown"):
                with patch.object(ps, "host_info", return_value=dict(system=os_name, arch="arm64", python="3.12.0")), \
                        patch.object(ps, "_run_install") as install, \
                        patch.object(ps, "run_probe", return_value=subprocess.CompletedProcess([], 0, state)) as probe:
                    info = model_plan("xgboost", _lookup=lambda *_: dict(ready=False))
                    install.assert_not_called()
                    self.assertEqual(probe.call_count, int(os_name == "Darwin"))
                    if os_name == "Darwin":
                        self.assertEqual(info["openmp"], state)
                        for key in ("install_hint", "install_hint_zh"):
                            self.assertIn("arm64", info[key])
                            self.assertEqual("brew install libomp" in info[key], state in ("missing", "unloadable"))
                    else:
                        self.assertNotIn("openmp", info)

    def test_csv_adjustments_need_exact_content(self):
        raw = b"feature,wtoeg\n1,t,won\n2,n,nowin\n3,t,won\n4,n,nowin\n"
        signature = {len(raw):(hashlib.sha256(raw).hexdigest(),"uci_22")}
        with patch.dict(_tables._UCI_ORIGINALS, signature):
            for size in (None,4):
                frame = _tables.read_stream(io.BytesIO(raw),"renamed.csv", sample_rows=size)[0]
                self.assertEqual(frame.columns.tolist(),["feature","wtoeg","class"])
                self.assertEqual(frame["class"].iloc[0],"won")
            with self.assertRaises(ValueError):
                _tables.read_stream(io.BytesIO(raw.replace(b"1,t",b"5,t")), "data.csv")
        raw = b"feature,class\n?,yes\nNaN,no\n3,no\n4,yes\n"
        untouched = _tables.read_stream(io.BytesIO(raw),"data.csv")[0]
        self.assertEqual(list(untouched.feature[:2]),["?","NaN"])

    def test_preview_names_singleton_before_evaluation(self):
        for edition in ("Python","R"):
            with tempfile.TemporaryDirectory() as td:
                client = create_app(edition,history_dir=td).test_client()
                raw = b"X,Y\n1,a\n2,a\n3,b\n4,b\n5,204\n"
                result = client.post("/preview", headers={"X-TabCompass":"1"}, data=dict(
                    dataset="upload",file=(io.BytesIO(raw),"data.csv"))).get_json()
                self.assertEqual(result["targets"]["Y"]["singleton"], "204")
                self.assertEqual(result["n"], 5)
