"""Installer regression tests. No model downloads or access to user caches."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _shared_deps as deps, _runtime as runtime
from tabcompass._model_storage import model_storage
from tabcompass._process import run_probe


class ManagedEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name).resolve() / "test space 数据"
        self.exe = runtime._python(self.cache, "cpu")
        self.prefix = self.exe.parent.parent
        self.exe.parent.mkdir(parents=True)
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache), PIP_NO_INDEX="1",
                         TABBENCH_HOME=str(self.cache.parent / "home"))
        env.start()
        self.addCleanup(env.stop)
        self.installs = []

    def metadata(self, **fields):
        # Reproduce an older Python environment reused by a newer Mac launcher.
        data = dict(prefix=str(self.prefix), base=str(self.cache.parent), arch=platform.machine(),
                    abi="cpython-311-macosx-11.0-arm64", site="lib/python3.11/site-packages",
                    bits=64, free=False, pip=True)
        data.update(fields)
        return subprocess.CompletedProcess([], 0, json.dumps(data), "")

    def install(self, args):
        destination = Path(args[args.index("--target") + 1])
        self.assertEqual(destination.parent.parent, self.cache)
        self.assertNotIn("--index-url", args)
        self.installs.append(destination.name)
        for package in deps._records(destination.name):
            info = destination / (package + "-1.dist-info")
            info.mkdir(parents=True)
            (info / "RECORD").touch()

    def test_mac_python_minor_difference_shared_once_and_found_after_restart(self):
        self.exe.touch()
        (self.prefix / "pyvenv.cfg").write_text("version = 3.11.9\n")
        folder = self.prefix / "lib/python3.11/site-packages"
        folder.mkdir(parents=True)
        with patch("tabcompass._process.run_probe", return_value=self.metadata()), \
                patch.object(sys, "platform", "darwin"), patch.object(deps, "abi", return_value="cpython-312-macosx-14.0-arm64"):
            self.assertEqual(deps.verify_environment(self.exe, self.cache), folder)
            files = deps.attach(self.cache, self.prefix, self.install, torch=deps.RUNTIME)
            self.assertEqual(files, deps.attach(self.cache, self.prefix, self.install, torch=deps.RUNTIME))
        self.assertEqual(self.installs, ["math", "torch-2.8.0-cpu"])
        self.assertEqual(files[0].parent.name, "cpython-311-macosx-11.0-arm64")
        self.assertTrue((folder / deps.FILE).is_file())
        self.assertEqual(deps.linked_layers(self.prefix, self.cache), self.installs)
        with patch.object(runtime, "_probe", return_value=dict(mps=True, backends=["tabicl", "tabdpt"])):
            self.assertEqual(runtime._info(self.cache, "cpu")["backends"], ["tabicl", "tabdpt"])
        self.assertIn("runtime-cpu", [r["id"] for r in model_storage()["models"]])

    def test_real_private_interpreter_and_missing_folder(self):
        # No pip download: the real venv is deliberately created without pip.
        subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(self.prefix)],
                       check=True, env=deps.installer_env(os.environ, []), timeout=60)
        child = run_probe(self.exe, deps._LAYOUT_CHECK, check=True)
        directory = self.prefix / json.loads(child.stdout.strip().splitlines()[-1])["site"]
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        with patch("subprocess.run") as ensure:
            actual = deps.verify_environment(self.exe, self.cache)
        self.assertEqual(actual, directory)
        self.assertTrue(actual.is_dir())
        self.assertEqual(ensure.call_args.args[0], [str(self.exe), "-I", "-m", "ensurepip", "--upgrade"])
        files = deps.attach(self.cache, self.prefix, self.install)
        # A fresh isolated process must see the layer, not just the receipt.
        (files[0] / "sample_tabcompass_module.py").write_text("value = 123\n")
        crt = run_probe(self.exe, "import sample_tabcompass_module as m; print(m.value)", check=True)
        self.assertEqual(crt.stdout.strip(), "123")

    def test_no_global_install_or_arbitrary_receipt_path(self):
        with patch("tabcompass._process.run_probe") as check:
            with self.assertRaisesRegex(RuntimeError, "private virtual environment"):
                deps.verify_environment(self.exe, self.cache)
            check.assert_not_called()
        (self.prefix / "pyvenv.cfg").touch()
        for problem in (dict(prefix=sys.prefix), dict(base=str(self.prefix)), dict(site="../outside"),
                        dict(site="lib/python3.11/site-packages/../../.."), dict(abi="other/invalid"),
                        dict(arch="not-the-host"), dict(free=True), dict(bits=32)):
            with self.subTest(problem=problem), \
                    patch("tabcompass._process.run_probe", return_value=self.metadata(**problem)), \
                    self.assertRaisesRegex(RuntimeError, "verify the model Python"):
                deps.verify_environment(self.exe, self.cache)
        self.assertFalse((self.prefix / deps.LAYOUT).exists())
        (self.prefix / deps.LAYOUT).write_text(json.dumps(dict(site="../outside", abi=deps.abi())))
        with self.assertRaisesRegex(ValueError, "Invalid TabCompass"):
            deps.site(self.prefix)
        self.assertFalse((self.prefix.parent / "outside").exists())

    def test_apple_launcher_variables_cannot_override_the_child(self):
        env = deps.installer_env({"__PYVENV_LAUNCHER__": "/wrong/python", "PIP_PREFIX": "/wrong",
                                  "VIRTUAL_ENV": "/wrong", "HTTPS_PROXY": "kept"}, [])
        self.assertNotIn("__PYVENV_LAUNCHER__", env)
        self.assertNotIn("PIP_PREFIX", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertEqual(env["HTTPS_PROXY"], "kept")

    def test_missing_old_python_recovery_is_reused_and_keeps_checkpoints(self):
        # A macOS package manager may retire the interpreter a venv points at.
        cfg = self.prefix / "pyvenv.cfg"
        cfg.write_text("version = 3.11.3\n", encoding="utf-8")
        deps.site(self.prefix).mkdir(parents=True)
        original = self.prefix / "original.txt"
        original.write_bytes(b"old environment")
        checkpoint = self.cache / "weights" / "model.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"checkpoint")
        exe = runtime._model_interpreter(self.cache, "cpu", None)
        self.assertNotEqual(exe, self.exe)
        self.assertTrue(exe.is_file())
        self.assertEqual(runtime._python(self.cache, "cpu"), exe)
        self.assertEqual(runtime._model_interpreter(self.cache, "cpu", None), exe)
        self.assertEqual(len(list(self.cache.glob("*-repair-*"))), 1)
        self.assertEqual(original.read_bytes(), b"old environment")
        self.assertEqual(checkpoint.read_bytes(), b"checkpoint")
        self.assertEqual(cfg.read_text(encoding="utf-8"), "version = 3.11.3\n")
        ids = {r["id"] for r in model_storage()["models"]}
        self.assertEqual(ids, {"runtime-cpu", "runtime-cpu-previous"})

    def test_unmanaged_executable_is_never_changed_or_run(self):
        self.exe.write_bytes(b"unrelated")
        with patch("tabcompass._process.run_probe") as probe, patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "private virtual environment"):
                runtime._model_interpreter(self.cache, "cpu", None)
            probe.assert_not_called()
            run.assert_not_called()
        self.assertEqual(self.exe.read_bytes(), b"unrelated")
