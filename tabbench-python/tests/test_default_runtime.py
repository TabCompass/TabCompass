"""Device and interpreter selection must work before and after optional setup."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _runtime, foundation, tabm_adapter


class DefaultRuntimeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name).resolve() / "empty"
        self.installed = Path(sys.executable)
        self.complete = dict(cuda=False, backends=list(_runtime.BACKENDS))
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache))
        env.start()
        self.addCleanup(env.stop)

    def test_installed_backends_need_no_cache_markers_or_setup(self):
        with patch.object(_runtime, "_installed_info", return_value=self.complete), \
                patch("subprocess.run", side_effect=AssertionError("Unexpected installation")):
            for model in ("tabicl", "tabdpt", "custom_tabdpt", "kumo", "mlp", "tabm"):
                self.assertEqual(_runtime.resolve_runtime(model=model), (self.installed, "cpu"))
            for model in ("tabicl", "tabdpt", "custom_tabdpt", "kumo"):
                for task in ("classification", "regression"):
                    status = foundation.foundation_status(task, model=model)
                    self.assertTrue(status["backend_ready"], (model, task))
                    self.assertEqual(status["device"], "cpu")
            self.assertTrue(tabm_adapter.prepare()["ready"])
            self.assertEqual(_runtime.prepare_runtime(), (self.installed, "cpu"))
            self.assertFalse(self.cache.exists())

    def test_marker_without_installed_package_is_not_ready(self):
        self.cache.mkdir()
        foundation._marker(self.cache, "tabicl", "cpu").touch()
        with patch.object(_runtime, "_installed_info", return_value={}), \
                patch.object(_runtime, "_info", return_value=dict(cuda=False, backends=[])):
            self.assertFalse(foundation.foundation_status("classification", device="cpu")["backend_ready"])
            self.assertFalse(tabm_adapter.status("cpu")["ready"])
            self.assertEqual(_runtime.resolve_runtime("cpu"), (_runtime._python(self.cache, "cpu"), "cpu"))

    @patch("tabcompass.platform_support.host_info", return_value={"system": "Linux", "arch": "x86_64"})
    @patch.object(_runtime, "apple_silicon", return_value=False)
    def test_partial_cuda_cache_falls_back_by_model_only_for_auto(self, _apple, _host):
        def cached(cache, kind):
            return dict(cuda=True, backends=["tabicl"]) if kind == "cuda" else {}

        with patch.object(_runtime, "_installed_info", return_value=self.complete), \
                patch.object(_runtime, "_info", side_effect=cached):
            self.assertEqual(_runtime.resolve_runtime(model="tabicl"), (_runtime._python(self.cache, "cuda"), "cuda"))
            for model in ("tabdpt", "custom_tabdpt", "kumo", "tabm"):
                self.assertEqual(_runtime.resolve_runtime(model=model), (self.installed, "cpu"))
                with self.assertRaises(RuntimeError):
                    _runtime.resolve_runtime("cuda", model=model)
            self.assertEqual(foundation.foundation_status("regression", model="tabdpt")["device"], "cpu")

    @patch("tabcompass.platform_support.host_info", return_value={"system": "Linux", "arch": "x86_64"})
    @patch.object(_runtime, "apple_silicon", return_value=False)
    def test_installed_cuda_works_without_cache(self, _apple, _host):
        with patch.object(_runtime, "_installed_info", return_value=dict(self.complete, cuda=True, name="GPU")):
            self.assertEqual(_runtime.resolve_runtime(model="kumo"), (self.installed, "cuda"))
            self.assertTrue(_runtime.device_options()[2]["available"])
            self.assertEqual(_runtime.resolve_runtime("cpu", model="tabicl"), (self.installed, "cpu"))

    def test_partial_installation_can_use_cached_backend(self):
        with patch.object(_runtime, "_installed_info", return_value=dict(cuda=False, backends=[])), \
                patch.object(_runtime, "_info", return_value=self.complete):
            for model in ("tabdpt", "custom_tabdpt", "tabicl", "kumo", "tabm"):
                self.assertEqual(_runtime.resolve_runtime("cpu", model=model), (_runtime._python(self.cache, "cpu"), "cpu"))

    def test_optional_installation_never_targets_the_running_python(self):
        private = _runtime._python(self.cache, "cpu")
        with patch.object(_runtime, "_installed_info", return_value=dict(cuda=False, backends=[])), \
                patch.object(tabm_adapter, "prepare_isolated_runtime", return_value=(private, "cpu")), \
                patch("tabcompass._process.run_probe") as probe, patch("subprocess.run") as run:
            tabm_adapter.prepare("cpu")
            probe.assert_called_once_with(private, "from tabm import TabM", check=True)
            self.assertEqual(run.call_args_list[0].args[0][:6], [str(private), "-I", "-m", "pip",
                                                                    "--require-virtualenv", "install"])
            self.assertIn("--no-cache-dir", run.call_args_list[0].args[0])
            self.assertNotEqual(private, self.installed)


if __name__ == "__main__":
    unittest.main()
