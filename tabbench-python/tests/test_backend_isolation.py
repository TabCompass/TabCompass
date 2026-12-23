"""Independent adapters over shared read-only heavy packages, without downloads."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tabcompass import _runtime as runtime, _shared_deps as deps
from tabcompass._model_storage import removal_plan


class BackendTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def test_private_targets_and_legacy_fallback(self):
        family = lambda name: runtime._python(self.root, "cpu", model=name)
        self.assertEqual(family("custom_tabdpt"), family("tabdpt"))
        self.assertEqual(len({family(name) for name in (*runtime.BACKENDS, "mlp")}), 5)
        for key in runtime.BACKENDS:
            self.assertNotEqual(family(key), runtime._python(self.root, "cuda", model=key))
        with patch.object(runtime, "_installed_info", return_value={}), patch.object(
                runtime, "_info", return_value=dict(backends=["tabdpt"])):
            self.assertEqual(runtime.resolve_runtime("cpu", model="tabdpt")[0], family("mlp"))
            family("tabdpt").parent.mkdir(parents=True)
            family("tabdpt").touch()
            self.assertEqual(runtime.resolve_runtime("cpu", model="custom_tabdpt")[0], family("tabdpt"))

    def test_same_dependency_name_has_independent_values_and_shared_wheels_survive_removal(self):
        def seed(args):
            folder = Path(args[args.index("--target")+1])
            for name in deps._records(folder.name):
                file = folder/(name + "-1.dist-info")/"RECORD"
                file.parent.mkdir(parents=True)
                file.touch()
        envs = {}
        for model in ("tabicl", "tabdpt"):
            exe = runtime._python(self.root, "cpu", model=model)
            folder = exe.parent.parent
            subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(folder)], check=True)
            layers = deps.attach(self.root, folder, seed, torch=deps.RUNTIME)
            (deps.site(folder)/"demo_dependency.py").write_text("NAME=" + repr(model))
            envs[model] = exe
        for name, exe in envs.items():
            val = subprocess.check_output([str(exe), "-I", "-c",
                "import demo_dependency;print(demo_dependency.NAME)"], text=True)
            self.assertEqual(val.strip(), name)
        plan = removal_plan("tabicl")
        self.assertIn("tabdpt", plan["shared"])
        self.assertFalse(any("shared-v1" in path for path in plan["paths"]))
        self.assertTrue(all(p.is_dir() for p in layers))
