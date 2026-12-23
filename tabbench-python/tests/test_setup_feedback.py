"""Setup progress and R discovery without downloads, registry writes or new environments."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabcompass import _foundation_weights as weights, _model_plan as plans, _setup_progress as progress
from tabcompass import catalog_adapters
from tabcompass.web import create_app

START = Path(__file__).resolve().parents[2] / "TabBench-demo/lightweight/start_tabcompass.py"


@unittest.skipUnless(START.is_file(), "requires starter source")
class Discovery(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("launcher", START)
        self.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.app)
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.app.cache = lambda: self.base
        self.binary = "Rscript.exe" if os.name == "nt" else "Rscript"
        self.custom = self.base / "统计 programs/R-4.3.0/bin" / self.binary
        self.custom.parent.mkdir(parents=True)
        self.custom.touch()

    def test_ignores_broken_launchers_and_persists_manual_choice(self):
        bad = self.base / "old/bin" / self.binary
        bad.parent.mkdir(parents=True)
        bad.touch()
        with patch.dict(os.environ, {"R_HOME": str(bad.parent.parent), "PATH": "", "TABBENCH_RSCRIPT": ""}), \
                patch.object(self.app, "_r_locations", return_value=[bad]), \
                patch.object(self.app, "_choose_r", return_value=str(self.custom.parent.parent)), \
                patch.object(subprocess, "call", side_effect=[subprocess.TimeoutExpired("R",12), 0]) as probe:
            self.assertEqual(self.app.rscript(interactive=True), self.custom)
            self.assertNotIn("R_HOME", probe.call_args.kwargs["env"])
        with patch.dict(os.environ, {"R_HOME":"","PATH":"","TABBENCH_RSCRIPT":""}), \
                patch.object(subprocess, "call", return_value=0):
            self.assertEqual(self.app.rscript(), self.custom)

    @unittest.skipUnless(os.name == "nt", "Windows registry")
    def test_registered_home_without_environment_or_default_path(self):
        import winreg
        with patch.dict(os.environ, {"R_HOME":"","PATH":"","TABBENCH_RSCRIPT":""}), \
                patch.object(winreg,"OpenKey") as keys, patch.object(winreg,"QueryInfoKey",return_value=(1,1,1)), \
                patch.object(winreg,"EnumKey",return_value="4.3.0"), \
                patch.object(winreg,"QueryValueEx",side_effect=[FileNotFoundError(),(str(self.custom.parent.parent),1)]), \
                patch.object(subprocess,"call",return_value=0) as probe:
            self.assertEqual(self.app.rscript(), self.custom)
            self.assertIn(r"R-core\R\4.3.0", keys.call_args.args[1])
            self.assertIn('getRversion() < "4.1"', probe.call_args.args[0][-1])

    def test_unattended_version_failure_never_prompts(self):
        with patch.object(self.app, "_r_locations", return_value=[self.custom]), \
                patch.object(self.app, "_choose_r", side_effect=AssertionError()), \
                patch.object(subprocess,"call",return_value=1):
            with self.assertRaisesRegex(ValueError,"TABBENCH_RSCRIPT"):
                self.app.rscript()


class SetupEvents(unittest.TestCase):
    def test_environment_milestones_and_failure(self):
        with TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "private-location"
            tools = prefix / ("Scripts" if os.name == "nt" else "bin")
            tools.mkdir(parents=True)
            self.assertEqual(progress._environment_step(prefix), 0)
            (prefix / "pyvenv.cfg").touch()
            self.assertEqual(progress._environment_step(prefix), 1)
            (tools / ("python.exe" if os.name == "nt" else "python")).touch()
            self.assertEqual(progress._environment_step(prefix), 2)
            (tools / ("pip.exe" if os.name == "nt" else "pip")).touch()
            self.assertEqual(progress._environment_step(prefix), 3)
            for status in [0, 1]:
                events = []
                with progress.tracking(lambda **event: events.append(event)):
                    progress.run_setup([sys.executable, "-I", "-c", f"raise SystemExit({status})",
                                        "venv", str(prefix)], env=os.environ.copy(), timeout=8)
                steps = [e["env_step"] for e in events if e["phase"] == "environment"]
                self.assertEqual(steps, sorted(set(steps)))
                self.assertEqual(steps[0], 0)
                self.assertEqual(steps[-1], 4 if status == 0 else 3)
                self.assertNotIn("private-location", json.dumps(events))

    def test_real_child_output_and_failure(self):
        events = []
        script = ("print('Downloading https://example.invalid/private/torch-3.whl (4 MB)'); "
                  "print('Progress 1024 of 4096'); print('Installing collected packages: torch'); "
                  "print('TB_TRANSFER [\"weights.pt\", 8, 16]'); print('failed check'); raise SystemExit(3)")
        with progress.tracking(lambda **fields: events.append(fields)):
            result = progress.run_setup([sys.executable, "-I", "-c", script],env=os.environ.copy(),timeout=8)
        self.assertEqual(result.returncode,3)
        self.assertIn('failed check', result.stdout)
        self.assertNotIn("private", json.dumps(events))
        self.assertIn(dict(phase="package", artifact="torch-3.whl", received=1024, expected=4096),events)
        self.assertEqual(events[-1],dict(phase="weights",artifact="weights.pt",received=8,expected=16))
        progress.report("outside")
        self.assertEqual(events[-1]["phase"], "weights")

    def test_streamed_weights_both_editions_and_retry(self):
        body = b"X" * (512 * 1024)
        spec = ("model.ckpt",len(body),hashlib.sha256(body).hexdigest(),"https://huggingface.co/a/resolve/b/m")
        with TemporaryDirectory() as tmp:
            for ed in ("Python","R"):
                root = Path(tmp)/ed
                app=create_app(ed,history_dir=root/"history")
                def prepare(model,task,**kwargs):
                    progress.report("environment", env_step=2)
                    dest=weights.download_weight(model,task,root)
                    self.assertEqual(dest.read_bytes(),body)
                    return dict(ready=True,device="cpu")
                with patch.object(plans,"_status",return_value=dict(ready=False)), \
                    patch.object(catalog_adapters,"prepare_catalog_model",side_effect=prepare), \
                    patch.object(weights,"checkpoint",return_value=spec), \
                    patch("tabcompass.model_access.approved_checkpoint",return_value=True), \
                    patch("urllib.request.urlopen",side_effect=[io.BytesIO(b"X"),io.BytesIO(body)]), \
                    patch.object(weights.time,"sleep"):
                    response=app.test_client().post("/models/setup/stream",headers={"X-TabCompass":"1"},
                        data=dict(model="tabicl",task="classification",device="cpu"))
                    events=[json.loads(line) for line in response.data.splitlines()]
                    self.assertTrue(events[-1]['result']['ready'])
                    steps = [e.get("env_step") for e in events if e.get("phase") == "environment"]
                    self.assertEqual(steps, [2])
                    reports=[e for e in events if e.get("phase")=="weights"]
                    self.assertEqual([e['attempt'] for e in reports if e['received']==0],[1,2])
                    self.assertEqual([e['received'] for e in reports[-2:]],[262144,len(body)])
                    self.assertEqual(reports[-1]["expected"],len(body))
                    self.assertEqual(events[-3]["phase"],"verifying")
                    self.assertEqual(events[-2]['type'],"prepared")
