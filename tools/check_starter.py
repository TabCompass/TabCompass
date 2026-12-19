"""Exercise the Python wheel and the R package from a trusted local draft build."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(starter):
    r_home = os.getenv("R_HOME")
    r = str(Path(r_home) / "bin" / ("R.exe" if os.name == "nt" else "R")) if r_home else "R"
    rscript = os.environ.get("TABBENCH_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Set TABBENCH_RSCRIPT or put Rscript on PATH.")
    with TemporaryDirectory(prefix="tabbench-smoke-") as temp:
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
            with archive.open(wheel) as data, ZipFile(data) as z:
                z.extractall(engine)

        def run(*args):
            subprocess.run(args, cwd=work, env=env, check=True)

        run(sys.executable, "-B", ROOT / "examples/quickstart.py")
        run(r, "CMD", "INSTALL", "--no-multiarch", "-l", lib, pkg)
        run(rscript, "--vanilla", ROOT / "examples/quickstart.R")


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "dist"
    draft, = directory.glob("TabBench-*-Start.zip")
    check(draft)
