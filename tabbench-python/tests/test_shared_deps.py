"""Sharing across compatible model families, without network access."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tabcompass import _shared_deps as deps


class SharingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name).resolve()
        self.installs = []

    def prefix(self, key):
        prefix = self.cache / "envs" / key
        deps.site(prefix).mkdir(parents=True)
        (prefix/"pyvenv.cfg").touch()
        return prefix

    def install(self, args):
        target = Path(args[args.index("--target")+1])
        self.assertTrue(target.is_relative_to(self.cache))
        self.installs.append(target.name)
        for pkg in deps._records(target.name):
            folder = target/(pkg+"-1.dist-info")
            folder.mkdir(parents=True)
            (folder/"RECORD").touch()

    def test_reuse_compatible_wheels_and_isolate_different_torch_builds(self):
        first = self.prefix("a")
        second = self.prefix("b")
        a = deps.attach(self.cache, first, self.install, torch="2.8.0")
        b = deps.attach(self.cache, second, self.install, torch="2.8.0")
        self.assertEqual(a, b)
        self.assertEqual(deps.layer_dirs(first,self.cache), a)
        self.assertEqual(deps.layer_dirs(second,self.cache), a)
        c = deps.attach(self.cache,self.prefix("c"),self.install,torch="2.9.1")
        d = deps.attach(self.cache,self.prefix("d"),self.install,torch="2.8.0",device="cuda")
        self.assertEqual(a[0],c[0])
        self.assertEqual(len({a[1],c[1],d[1]}),3)
        self.assertEqual(self.installs,["math","torch-2.8.0-cpu","torch-2.9.1-cpu","torch-2.8.0-cu128"])
        self.assertNotIn("import ",(deps.site(first)/deps.FILE).read_text())

    def test_cpu_uses_existing_compatible_cuda_build(self):
        with patch.object(sys,"platform","linux"):
            a = deps.attach(self.cache,self.prefix("gpu"),self.install,torch="2.8.0",device="cuda")
            b = deps.attach(self.cache,self.prefix("cpu"),self.install,torch="2.8.0")
        self.assertEqual(a,b)
        self.assertEqual(len(self.installs),2)

    def test_concurrent_preparation_publishes_only_once(self):
        started, finish = threading.Event(), threading.Event()
        def first(args):
            started.set()
            finish.wait(5)
            self.install(args)
        with ThreadPoolExecutor(max_workers=2) as executor:
            one=executor.submit(deps.attach,self.cache,self.prefix("a"),first)
            self.assertTrue(started.wait(5))
            two=executor.submit(deps.attach,self.cache,self.prefix("b"),self.install)
            finish.set()
            self.assertEqual(one.result(),two.result())
        self.assertEqual(self.installs,["math"])

    def test_failed_install_never_publishes_an_incomplete_layer(self):
        prefix=self.prefix("trial")
        def fail(args):
            self.install(args)
            raise RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            deps.attach(self.cache,prefix,fail)
        self.assertFalse((deps.pool(self.cache)/"math").exists())
        self.assertFalse((deps.site(prefix)/deps.FILE).exists())
        self.assertFalse(any(self.cache.glob(".tb-*")))
        deps.attach(self.cache,prefix,self.install)
        self.assertTrue(deps.ready(deps.pool(self.cache)/"math"))

    def test_pip_temp_follows_target_and_inherited_paths_do_not_redirect_setup(self):
        original = dict(PIP_TARGET="oops", PIP_ROOT="oops", PIP_PREFIX="oops", PIP_USER="1",
                        PYTHONPATH="oops", PYTHONHOME="oops", VIRTUAL_ENV="oops", HTTPS_PROXY="keep")
        target = self.cache / "stage" / "math"
        for cmd in (["install","wheel"], ["install","--target",str(target)]):
            result = deps.installer_env(original,cmd)
            self.assertFalse(set(original).difference({"HTTPS_PROXY"}).intersection(result))
            self.assertEqual(result["HTTPS_PROXY"],"keep")
            self.assertEqual(result["PIP_CONFIG_FILE"],os.devnull)
            if "--target" in cmd:
                self.assertTrue(all(result[name]==str(target.parent) for name in ("TEMP","TMP","TMPDIR")))

    def test_catalog_does_not_claim_ready_if_its_shared_layer_disappears(self):
        from tabcompass import catalog_adapters as catalog
        import json
        with patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.cache)):
            _, exe, receipt, _ = catalog._paths("lightgbm", "regression", "cpu")
            prefix = exe.parent.parent
            exe.parent.mkdir(parents=True)
            exe.touch()
            (prefix/"pyvenv.cfg").touch()
            deps.site(prefix).mkdir(parents=True)
            root, = deps.attach(self.cache, prefix, self.install)
            receipt.parent.mkdir(parents=True)
            receipt.write_text(json.dumps(dict(layers=["math"], checked=[[str(exe),0,exe.stat().st_mtime_ns]])))
            self.assertTrue(catalog.catalog_status("lightgbm","regression","cpu")["ready"])
            (root/deps.MARK).unlink()
            self.assertFalse(catalog.catalog_status("lightgbm","regression","cpu")["ready"])

    def test_invalid_pth_reference_rejected(self):
        prefix=self.prefix("badpath")
        (deps.site(prefix)/deps.FILE).write_text(os.path.join("..","elsewhere","math")+"\n")
        with self.assertRaises(ValueError):
            deps.layer_dirs(prefix,self.cache)
