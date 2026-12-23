"""Exercise the Python wheel and the R package from a trusted local draft build."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(starter, fresh=False):
    r_home = os.getenv("R_HOME")
    r = str(Path(r_home) / "bin" / ("R.exe" if os.name == "nt" else "R")) if r_home else "R"
    rscript = os.environ.get("TABBENCH_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Set TABBENCH_RSCRIPT or put Rscript on PATH.")
    with TemporaryDirectory(prefix="tabcompass-smoke-") as temp:
        work = Path(temp)
        lib = work / "rlib"
        lib.mkdir()
        engine = work / "engine"
        env = dict(os.environ, PYTHONPATH=str(engine), TABBENCH_WORKBENCH_PYTHON=sys.executable,
                   TABBENCH_HOME=str(work / "home"), TABBENCH_HISTORY=str(work / "history"),
                   TABBENCH_LAUNCH_HOME=str(work / "launch"), TABBENCH_INSTALL_MISSING="0",
                   TABBENCHR_CACHE_DIR=str(work / "cache"), R_USER_CACHE_DIR=str(work / "rcache"),
                   R_LIBS=os.pathsep.join(filter(None, (str(lib), os.getenv("R_LIBS")))))
        with ZipFile(starter) as archive:
            names = archive.namelist()
            for name in ("Start Windows.cmd", "Start macOS.command", "Start Linux.sh"):
                for prefix in ("", "R/"):
                    if not any(n.split("/", 1)[-1] == prefix + name for n in names):
                        raise ValueError(f"Missing launcher {prefix}{name}")
            wheel, = [n for n in names if n.endswith(".whl")]
            rpkg, = [n for n in names if n.endswith(".tar.gz")]
            pkg = work / Path(rpkg).name
            pkg.write_bytes(archive.read(rpkg))
            wheel_file = work / Path(wheel).name
            wheel_file.write_bytes(archive.read(wheel))
            if fresh:
                archive.extractall(work / "fresh")
                folder = work / "fresh" / wheel.split("/")[0]

        def run(*args):
            subprocess.run(args, cwd=work, env=env, check=True)

        run(sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", engine, wheel_file)
        scripts = engine / ("Scripts" if (engine / "Scripts").is_dir() else "bin")
        cli = scripts / ("tabcompass.exe" if os.name == "nt" else "tabcompass")
        if not cli.is_file() or list(scripts.glob("tabbench*")):
            raise ValueError(f"Unexpected console scripts in the wheel: {list(engine.iterdir())}, {list(scripts.glob('*'))}")
        run(cli, "--version")
        run(sys.executable, "-B", ROOT / "examples/quickstart.py")
        run(r, "CMD", "INSTALL", "--no-multiarch", "-l", lib, pkg)
        run(rscript, "--vanilla", ROOT / "examples/quickstart.R")
        if fresh:
            # The actual starter must work without a checkout or an importable development package.
            env.pop("PYTHONPATH", None)
            env.pop("TABBENCH_WORKBENCH_PYTHON", None)
            env["TABBENCH_PYTHON"] = sys.executable
            if os.name == "nt":
                shortcut = [folder / "Start Windows.cmd"]
            else:
                name = "Start macOS.command" if sys.platform == "darwin" else "Start Linux.sh"
                shortcut = ["/bin/sh", folder / name]
            run(*shortcut, "--setup")
            launch = [sys.executable, "-I", folder / "packages/start_tabcompass.py"]
            raw = subprocess.check_output([*launch, "evaluate", "iris", "--models", "linear", "--json"],
                                          cwd=work, env=env)
            if json.loads(raw)["scores"][0]["status"] != "ok":
                raise ValueError("Fresh managed installation did not run a classification")
            receipts = list((work / "launch").glob("*/.tabcompass-wheel"))
            if len(receipts) != 1:
                raise ValueError("Expected one shared managed engine")
            exe = receipts[0].parent / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            run(exe, "-I", "-c", "import importlib.util, tabcompass; assert importlib.util.find_spec('tabbench') is None")
            env["TABBENCH_WORKBENCH_PYTHON"] = str(exe)
            run(rscript, "--vanilla", ROOT / "examples/quickstart.R")


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) >= 2 else ROOT / "dist"
    draft, = directory.glob("TabCompass-*-Start.zip")
    check(draft, fresh="--fresh" in sys.argv[2:])
