"""Offline checks for the starter kit. No downloads or workbench launches."""
from contextlib import nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock, skipUnless

START = Path(__file__).resolve().parents[2] / "TabBench-demo/lightweight"


@skipUnless((START / "start_tabcompass.py").is_file(), "requires starter source")
class Runtimes(TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("starter", START / "start_tabcompass.py")
        self.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launch)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "trial folder"
        self.root.mkdir()
        self.launch.cache = lambda: self.root

    def test_python_entry_reuses_interpreter_without_setup(self):
        name = "Start Windows.cmd" if os.name == "nt" else "Start macOS and Linux.command"
        starter = self.root / name
        shutil.copyfile(START / name, starter)
        packages = self.root / "packages"
        packages.mkdir()
        (packages / "start_tabcompass.py").write_text(
            "import sys,json;print(json.dumps([sys.executable,sys.flags.isolated,sys.argv[1:]]))", "utf8")
        args = ([str(starter)] if os.name == "nt" else ["/bin/sh", str(starter)]) + ["--r", "--setup"]
        result = subprocess.run(args, check=True, capture_output=True, text=True, timeout=20,
            env=dict(os.environ, TABBENCH_PYTHON=sys.executable, TABBENCH_LAUNCH_HOME=str(self.root),
                     TABBENCH_INSTALL_MISSING="0"))
        exe, isolated, flags = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertTrue(Path(exe).samefile(sys.executable))
        self.assertEqual((isolated, flags), (1, ["--r", "--setup"]))
        self.assertFalse((self.root / "interpreters").exists())

    def test_uses_private_engine_and_never_installs_into_active_venv(self):
        wheel = self.root / "a.whl"
        with mock.patch.object(self.launch, "checked_file", return_value=(wheel, "abc")), \
             mock.patch("tabcompass._managed.engine", return_value=nullcontext("private")) as create, \
             mock.patch.dict(os.environ, VIRTUAL_ENV=str(self.root)):
            with self.launch.engine() as engine:
                self.assertEqual(engine, "private")
            create.assert_called_once_with(wheel, self.launch.VERSION)

    def test_r_discovery_precedes_download_and_preserves_environment(self):
        home = self.root / "existing R"
        r = next(self.launch._r_paths(home))
        r.parent.mkdir(parents=True)
        r.touch()
        with mock.patch.dict(os.environ, TABBENCH_INSTALL_MISSING="1", TABBENCH_RSCRIPT=str(r),
                             R_LIBS_USER="personal", R_HOME="stale", PYTHONPATH="old",
                             RENV_PROJECT="project", R_LIBS_SITE="site", TABBENCH_R_PREPARED="1"), \
             mock.patch.object(self.launch, "_install_r", side_effect=AssertionError()), \
             mock.patch.object(subprocess, "call", return_value=0) as probe:
            self.assertEqual(self.launch.rscript(), r)
            child = probe.call_args.kwargs["env"]
            for key in ("PYTHONPATH", "R_HOME", "RENV_PROJECT", "TABBENCH_R_PREPARED"):
                self.assertNotIn(key, child)
            self.assertEqual(child["R_LIBS_SITE"], "NULL")
            self.assertEqual(child["R_LIBS_USER"], "NULL")
            self.assertEqual(os.environ["R_LIBS_USER"], "personal")

    def test_missing_r_requires_consent(self):
        with mock.patch.object(self.launch, "_r_locations", return_value=[]), \
             mock.patch.object(self.launch, "_install_r", side_effect=AssertionError()), \
             mock.patch.dict(os.environ, TABBENCH_INSTALL_MISSING=""), \
             mock.patch("builtins.input", return_value=""):
            with self.assertRaises(ValueError):
                self.launch.rscript(interactive=True)
            with self.assertRaises(ValueError):
                self.launch.rscript()

    @skipUnless(sys.platform == "linux", "processx uses Linux FIFOs")
    def test_r_uses_native_temp_when_shared_drive_rejects_fifo(self):
        shared = str(self.root.parent)
        # This also works if the test directory itself lives on a WSL mount.
        mkfifo = os.mkfifo
        def try_fifo(path, mode):
            if Path(path).parent.parent == self.root.parent:
                raise OSError("Operation not supported")
            mkfifo(path, mode)
        with mock.patch.dict(os.environ, TMPDIR=shared, TEMP=shared, TMP=shared,
                             TABBENCH_HOME=shared, TABBENCH_HISTORY=shared + "/history"), \
             mock.patch.object(os, "mkfifo", side_effect=try_fifo) as probe:
            child = self.launch._r_environment(Path("/usr/bin/Rscript"))
            self.assertEqual(probe.call_count, 2)
            self.assertEqual({child[k] for k in ("TMPDIR", "TEMP", "TMP")}, {"/tmp"})
            for key in ("TABBENCH_HOME", "TABBENCH_HISTORY"):
                self.assertEqual(child[key], os.environ[key])
            self.assertEqual(os.environ["TMPDIR"], shared)
            self.assertTrue(all(not Path(c.args[0]).parent.exists() for c in probe.call_args_list))

    @skipUnless(sys.platform == "linux", "processx uses Linux FIFOs")
    def test_r_keeps_compatible_temp_and_explains_unavailable_fifo(self):
        with TemporaryDirectory(dir="/tmp") as native:
            self.assertEqual(self.launch._linux_r_tmpdir({"TMPDIR": native}), native)
            self.assertFalse(list(Path(native).iterdir()))
        with mock.patch.object(os, "mkfifo", side_effect=PermissionError()):
            with self.assertRaisesRegex(ValueError, "named pipe"):
                self.launch._linux_r_tmpdir({})

    def test_non_linux_r_keeps_caller_temp_paths(self):
        locations = {"TMP": "a", "TEMP": "b", "TMPDIR": "c"}
        with mock.patch.dict(os.environ, locations), \
             mock.patch.object(self.launch, "_linux_r_tmpdir", side_effect=AssertionError()):
            for platform in ("darwin", "win32"):
                with mock.patch.object(sys, "platform", platform):
                    child = self.launch._r_environment(self.root / "Rscript")
                    self.assertEqual({k: child[k] for k in locations}, locations)

    def test_bootstrap_is_private_reusable_and_does_not_use_user_conda(self):
        r = next(self.launch._private_r())
        def create(command, **kwargs):
            self.assertIn("--no-rc", command)
            self.assertIn("--no-env", command)
            self.assertNotIn("CONDA_PREFIX", kwargs["env"])
            self.assertTrue(Path(kwargs["env"]["HOME"]).is_relative_to(self.root))
            self.assertEqual(Path(command[command.index("-p")+1]), self.launch._private_prefix())
            r.parent.mkdir(parents=True)
            r.touch()
        with mock.patch.dict(os.environ, TABBENCH_INSTALL_MISSING="1", CONDA_PREFIX="personal"), \
             mock.patch.object(self.launch, "_r_locations", side_effect=lambda _: self.launch._private_r()), \
             mock.patch("tabcompass._managed.setup_lock", return_value=nullcontext()), \
             mock.patch("platform.machine", return_value="x86_64"), \
             mock.patch("platform.libc_ver", return_value=("glibc", "2.35")), \
             mock.patch.object(self.launch, "_download_mamba") as dl, \
             mock.patch.object(subprocess, "run", side_effect=create) as install, \
             mock.patch.object(subprocess, "call", return_value=0):
            self.assertEqual(self.launch.rscript(), r)
            self.assertEqual(self.launch.rscript(), r)
            dl.assert_called_once()
            install.assert_called_once()
            self.assertEqual(self.launch._r_environment(r)["TABBENCH_PRIVATE_R"], "1")
            self.assertEqual(os.environ["CONDA_PREFIX"], "personal")

    def test_pinned_download_fails_closed(self):
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(b"unexpected bytes")), \
             mock.patch.object(subprocess, "run", side_effect=AssertionError()):
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.launch._download_mamba(self.root / "helper", "win-64")

    def test_platforms(self):
        cases = {("win32", "AMD64"): "win-64", ("darwin", "arm64"): "osx-arm64",
                 ("darwin", "x86_64"): "osx-64", ("linux", "x86_64"): "linux-64",
                 ("linux", "aarch64"): "linux-aarch64"}
        for pair, artifact in cases.items():
            self.assertEqual(self.launch._r_platform(*pair), artifact)
            self.assertRegex(self.launch._MAMBA[artifact], r"^[0-9a-f]{64}$")
        self.assertIsNone(self.launch._r_platform("linux", "i386"))
