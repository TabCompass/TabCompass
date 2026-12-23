"""Offline checks. No packages, system libraries or model weights are downloaded."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import platform_support as ps
from tabcompass.catalog_adapters import prepare_catalog_model


def host(system="Windows", arch="x86_64", python="3.12.3", release="14.0", glibc="2.35"):
    return dict(system=system, arch=arch, python=python, release=release,
                implementation="CPython", bits=64, free_threaded=False, glibc=glibc)


class InstallerCompatibility(unittest.TestCase):
    def test_macos_cpu_packages_and_apple_silicon(self):
        intel = host("Darwin")
        arm = host("Darwin", "arm64")
        self.assertEqual(ps._packages("xgboost", intel), ["xgboost==3.4.1"])
        self.assertEqual(ps._packages("xgboost", dict(arm, python="3.11.9")), ["xgboost==3.2.0"])
        for platform in (intel, arm):
            self.assertIsNone(ps.installer_requirement("xgboost", host=platform))
            self.assertIsNone(ps.installer_requirement("catboost", host=platform))
            self.assertIn("CUDA", ps.installer_requirement("tabicl", "cuda", host=platform))
        self.assertIn("Apple Silicon", ps.installer_requirement("mlp", host=intel))
        self.assertIsNone(ps.installer_requirement("tabdpt", host=arm))
        self.assertIn("14.0", ps.installer_requirement("tabdpt", host=dict(arm, release="13.6")))
        self.assertIn("12.0", ps.installer_requirement("xgboost", host=dict(arm, release="11.7")))
        self.assertIn("onnxruntime==1.23.2", ps._packages("custom_fm", intel))
        self.assertIn("onnxruntime==1.32.0", ps._packages("custom_fm", arm))

    def test_windows_linux_architecture_and_python(self):
        for os_name in ("Windows", "Linux"):
            self.assertEqual(ps._packages("xgboost", host(os_name)), ["xgboost-cpu==3.4.1"])
            self.assertEqual(ps._packages("xgboost", host(os_name, python="3.10.4")), ["xgboost-cpu==3.2.0"])
        self.assertIn("Windows x86_64", ps.installer_requirement("catboost", host=host(arch="arm64")))
        self.assertIsNone(ps.installer_requirement("mlp", host=host(python="3.10.9")))
        self.assertIn("3.11", ps.installer_requirement("kumo", host=host(python="3.10.9")))
        self.assertIn("64-bit", ps.installer_requirement("xgboost", host=dict(host(), bits=32)))
        self.assertIn("CPython", ps.installer_requirement("custom_fm", host=dict(host(), free_threaded=True)))
        self.assertIn("glibc", ps.installer_requirement("xgboost", host=host("Linux", glibc="")))
        self.assertEqual(ps._packages("xgboost", host("Linux", glibc="2.17")), ["xgboost-cpu==2.1.4"])
        self.assertIn("2.28", ps.installer_requirement("tabicl", host=host("Linux", glibc="2.27")))

    def test_actionable_errors(self):
        for lang in ("en", "zh"):
            self.assertIn("brew install libomp", ps._hint("xgboost", "libomp.dylib", lang, host("Darwin")))
            self.assertIn("Visual C++", ps._hint("xgboost", "DLL not found", lang, host()))
            self.assertNotIn("libomp", ps._hint("xgboost", "incompatible architecture libomp", lang, host("Darwin")))


class LocalSetup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cache = patch.dict(os.environ, TABBENCHR_CACHE_DIR=temp.name)
        cache.start()
        self.addCleanup(cache.stop)
        machine = patch.object(ps, "host_info", return_value=host())
        machine.start()
        self.addCleanup(machine.stop)
        self.addCleanup(ps._probe.cache_clear)

    def test_status_and_prediction_never_install(self):
        with patch.object(ps, "find_spec", return_value=None), patch.object(ps, "_run_install") as install:
            statuses = {}
            machine = ps.add_platform_status(statuses, "classification", "auto")
            self.assertEqual(machine["arch"], "x86_64")
            for name in ps.OPTIONAL_CPU_MODELS:
                self.assertFalse(statuses[name]["ready"])
                with self.assertRaisesRegex(RuntimeError, "model library"):
                    ps.cpu_runtime(name)
            install.assert_not_called()

    def test_unloadable_native_module_is_not_ready(self):
        with patch.object(ps, "find_spec") as module, patch.object(ps, "_probe", return_value=("", "DLL load failed")):
            module.return_value.origin = None
            status = ps.cpu_status("xgboost", "zh")
            self.assertFalse(status["ready"])
            self.assertIn("Visual C++", status["diagnostic"])

    def test_ready_model_and_unsupported_platform_do_not_install(self):
        with patch.object(ps, "_run_install") as install:
            with patch.object(ps, "_resolve", return_value=(Path(sys.executable), "3.4.1", "")):
                self.assertTrue(prepare_catalog_model("xgboost", "classification")["ready"])
            with patch.object(ps, "_resolve", return_value=(None, "", "")), \
                    patch.object(ps, "host_info", return_value=host(arch="arm64")):
                with self.assertRaisesRegex(ValueError, "Windows x86_64"):
                    prepare_catalog_model("catboost", "classification")
            with self.assertRaises(ValueError):
                prepare_catalog_model("catboost", "classification", weights_path="file")
            install.assert_not_called()

    def test_installation_is_private_and_verified(self):
        exe = ps._private_python("xgboost")
        current = (exe, "3.4.1", "")

        def simulate(args, timeout):
            if "venv" in args:
                exe.parent.mkdir(parents=True)
                exe.touch()
                (exe.parent.parent / "pyvenv.cfg").touch()

        with patch.object(ps, "_run_install", side_effect=simulate) as install, \
                patch("tabcompass._shared_deps.verify_environment", return_value=exe.parent) as verify, \
                patch("tabcompass._shared_deps.attach") as attach, \
                patch.object(ps, "_resolve", side_effect=[(None, "", ""), current, current]), \
                patch.dict(os.environ, PIP_TARGET="external", PIP_PREFIX="external", PYTHONPATH="external"):
            self.assertTrue(prepare_catalog_model("xgboost", "classification", "cuda")["ready"])
            verify.assert_called_once_with(exe, ps.cache_root())
            attach.assert_called_once()
            command = install.call_args_list[-1].args[0]
            self.assertEqual(command[0], str(exe))
            self.assertIn("--only-binary=:all:", command)
            self.assertIn("--require-virtualenv", command)
            self.assertIn("xgboost-cpu==3.4.1", command)
            self.assertNotEqual(command[0], sys.executable)
            for name in ("PIP_TARGET", "PIP_PREFIX", "PYTHONPATH"):
                self.assertNotIn(name, ps._environment())

    def test_failed_verification_never_reports_ready(self):
        exe = ps._private_python("catboost")
        exe.parent.mkdir(parents=True)
        exe.touch()
        (exe.parent.parent / "pyvenv.cfg").touch()
        with patch.object(ps, "_run_install"), patch("tabcompass._shared_deps.attach"), \
                patch("tabcompass._shared_deps.verify_environment", return_value=exe.parent), \
                patch.object(ps, "_resolve", return_value=(None, "", "DLL missing")):
            with self.assertRaisesRegex(RuntimeError, "Visual C\\+\\+"):
                prepare_catalog_model("catboost", "regression")


if __name__ == "__main__":
    unittest.main()
