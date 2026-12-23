"""Local CLI checks. Do not fetch weights or start a real server here."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _cli
from tabcompass._foundation_weights import DPT_CHECKPOINT


class CLITest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "models"
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache))
        env.start()
        self.addCleanup(env.stop)

    def command(self, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = _cli.main(args)
        return code, out.getvalue()

    def test_run_and_legacy_launcher(self):
        with patch("tabcompass.web.main") as serve:
            _cli.main(["run", "--no-browser", "--port", "0"])
            serve.assert_called_once_with(["--no-browser", "--port", "0"])
            _cli.main(["--edition", "R"])
            serve.assert_called_with(["--edition", "R"])
            _cli.main([])
            serve.assert_called_with([])

    def test_all_models_and_no_download_on_preview(self):
        with patch("tabcompass.catalog_adapters.prepare_catalog_model") as setup, \
                patch("tabcompass._runtime._installed_info", return_value={}), \
                patch("tabcompass.platform_support._resolve", return_value=(None, "", "")):
            code, output = self.command("models", "--json")
            self.assertEqual(code, 0)
            result = json.loads(output)
            self.assertEqual(len(result), 45)
            self.assertEqual(sum(bool(row["uq"]) for row in result), 43)
            code, out = self.command("install", "TabICL", "tabpfn", "tabdpt", "--task", "regression", "--dry-run")
            self.assertEqual(code, 0)
            self.assertIn("tabpfn_3_5 / regression", out)
            self.assertIn("huggingface.co", out)
            self.assertNotIn("/ classification", out)
            self.assertFalse(self.cache.exists())
            setup.assert_not_called()

    def test_multi_model_default_and_pfn_releases(self):
        with patch("tabcompass.catalog_adapters.prepare_catalog_model", return_value={"ready":True}) as install, \
                patch("tabcompass._cli._status", return_value={"ready":False}):
            self.assertEqual(self.command("install", "tabicl", "tabdpt")[0], 0)
            self.assertEqual([c.args for c in install.call_args_list], [
                (model, task) for model in ("tabicl","tabdpt") for task in ("classification","regression")])
            local = self.cache.parent / "authorized.ckpt"
            local.write_bytes(b"fixture")
            for version, key in _cli.VERSIONS.items():
                install.reset_mock()
                cmd = ["install","tabpfn","--version",version,"--task","regression"]
                self.assertNotEqual(self.command(*cmd)[0],0)
                install.assert_not_called()
                self.assertEqual(self.command(*cmd,"--weights",str(local))[0],0)
                install.assert_called_once_with(key,"regression",device="auto",weights_path=local)
            install.reset_mock()
            self.assertNotEqual(self.command("install", "tabicl", "nonsense")[0],0)
            self.assertNotEqual(self.command("install", "tabforestpfn", "--task", "regression")[0],0)
            for retired in ("mothernet", "tabflex", "tabstar_v1_1"):
                self.assertNotEqual(self.command("install", retired)[0],0)
            install.assert_not_called()

    def test_setup_failure_returns_nonzero_and_shows_next_step(self):
        with patch("tabcompass.catalog_adapters.prepare_catalog_model", side_effect=RuntimeError("gated")), \
                patch("tabcompass._cli._status", return_value={"ready":False,"files":[{"url":"https://example.org"}]}):
            code, text = self.command("install", "tabpfn", "--task", "regression")
            self.assertEqual(code, 1)
            self.assertIn("--weights",text)

    def test_shared_weights_are_accepted_and_failures_are_not_retried(self):
        local = self.cache.parent/"publisher.safetensors"
        local.write_bytes(b"test")
        with patch("tabcompass.catalog_adapters.prepare_catalog_model", return_value={"ready":True}) as setup, \
                patch("tabcompass._cli._status", return_value={"ready":False}):
            for model in ("tabpfn", "tabpfn_3_5_fast", "tabdpt"):
                setup.reset_mock()
                code, _ = self.command("install", model, "--weights", str(local))
                self.assertEqual(code,0)
                self.assertEqual([c.args[1] for c in setup.call_args_list], ["classification","regression"])
            setup.reset_mock()
            self.assertEqual(self.command("install","tabicl","--weights",str(local))[0],1)
            setup.assert_not_called()
            setup.side_effect = RuntimeError("gated")
            code, log = self.command("install","tabpfn","--weights",str(local))
            self.assertEqual(code,1)
            self.assertEqual(setup.call_count,1)
            self.assertIn("--task regression",log)

    def test_unavailable_platform_is_reported_before_installation(self):
        with patch("tabcompass.catalog_adapters.prepare_catalog_model") as setup, \
                patch("tabcompass._cli._status", return_value={"ready":False,"requires_platform":"other OS"}):
            code, log = self.command("install","tabicl")
            self.assertEqual(code,1)
            self.assertIn("Requires other OS",log)
            setup.assert_not_called()

    def test_preview_cancel_and_confirm(self):
        path = self.cache/"weights"/DPT_CHECKPOINT[0]
        path.parent.mkdir(parents=True)
        path.write_text("local")
        self.assertEqual(self.command("storage","--json")[0],0)
        self.assertEqual(self.command("remove","tabdpt","--dry-run")[0],0)
        with patch("sys.stdin.isatty",return_value=True),patch("builtins.input",return_value="n"):
            self.assertEqual(self.command("remove","tabdpt")[0],0)
        self.assertTrue(path.exists())
        with patch("sys.stdin.isatty",return_value=False):
            self.assertNotEqual(self.command("remove","tabdpt")[0],0)
        self.assertTrue(path.exists())
        self.assertEqual(self.command("uninstall","tabdpt","--yes")[0],0)
        self.assertFalse(path.exists())
