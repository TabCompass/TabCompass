"""Offline application updates for private TabCompass engines. Standard library only.

Nothing here installs an optional model, opens history, or removes an environment.
A managed environment owns its interpreter and dependencies. An update replaces
only tabcompass and its wheel metadata after verifying a staged import.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import errno
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from zipfile import ZipFile

from ._storage_home import model_cache, storage_home

PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def location():
    override = os.getenv("TABBENCH_LAUNCH_HOME")
    if override:
        return Path(override).expanduser().resolve()
    home = storage_home()
    if home:
        return home / "quickstart"
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "TabBench" / "quickstart"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/TabBench/quickstart"
    return Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "tabbench/quickstart"


def exclusive(stack, path, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = stack.enter_context(path.open("a+b"))
    deadline = time.monotonic() + (900 if wait else 0)
    while True:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if time.monotonic() >= deadline:
                raise ValueError("TabCompass is busy. Finish running tasks and close the workbench before updating.") from error
            time.sleep(.3)


@contextmanager
def setup_lock():
    with ExitStack() as stack:
        exclusive(stack, location() / "setup.lock", True)
        yield


@contextmanager
def protect():
    # Reserve both workbench slots across the actual switch, including R setup.
    folder = (location() if os.getenv("TABBENCH_LAUNCH_HOME") else model_cache()) / "sessions"
    with ExitStack() as stack:
        for name in ("Python.lock", "R.lock"):
            exclusive(stack, folder / name)
        from ._model_lock import ModelBusy, model_access
        from ._storage_home import read_roots
        try:
            for root in read_roots(model_cache()):
                if root.exists():
                    stack.enter_context(model_access(root, exclusive=True))
        except ModelBusy as error:
            raise ValueError("TabCompass is busy with a model or a command-line job. Retry when it finishes.") from error
        yield


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in
           ("PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_ROOT", "VIRTUAL_ENV",
            "__PYVENV_LAUNCHER__", "PYTHONPATH", "PYTHONHOME")}
    return dict(env, PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(exe, *args, **kwargs):
    return subprocess.run([str(exe), "-I", *map(str, args)], check=True, env=clean_env(), **kwargs)


def pip(exe, *args):
    run(exe, "-m", "pip", "--require-virtualenv", "--disable-pip-version-check",
        "install", "--no-cache-dir", "--only-binary=:all:", *args, stdout=sys.stderr)


VERIFY = """
import pathlib, sys, zipfile
from importlib import metadata
if sys.argv[3]:
    sys.path.insert(0, sys.argv[3])
from tabcompass._release import VERSION
import tabcompass, flask, numpy, pandas, scipy, sklearn, openpyxl, psutil
from tabcompass.web import create_app
base = pathlib.Path(tabcompass.__file__).parent.parent
if VERSION != sys.argv[2] or metadata.version('tabcompass') != VERSION:
    sys.exit('Installed engine version mismatch')
with zipfile.ZipFile(sys.argv[1]) as bundle:
    for name in bundle.namelist():
        if name.startswith('tabcompass/') and not name.endswith('/') and (base / name).read_bytes() != bundle.read(name):
            sys.exit('Mismatched application file: ' + name)
"""


def verify(exe, wheel, version, stage="", quiet=False):
    run(exe, "-B", "-c", VERIFY, wheel, version, stage, timeout=90, capture_output=quiet)


def compatible(exe, wheel):
    code = """
import sys, sysconfig, zipfile, email
from importlib.metadata import version
try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
if sys.implementation.cache_tag + '-' + sysconfig.get_platform() != sys.argv[2]:
    sys.exit(1)
with zipfile.ZipFile(sys.argv[1]) as z:
    meta = email.message_from_bytes(z.read(next(f for f in z.namelist() if f.endswith('.dist-info/METADATA'))))
for text in meta.get_all('Requires-Dist', []):
    req = Requirement(text)
    if not req.marker or req.marker.evaluate():
        if version(req.name) not in req.specifier:
            sys.exit(1)
print(sysconfig.get_path('purelib'))
"""
    try:
        result = run(exe, "-X", "utf8", "-B", "-c", code, wheel, abi(), capture_output=True, timeout=25,
                     encoding="utf-8", errors="replace")
        site = Path(result.stdout.strip().splitlines()[-1])
        if site.is_dir() and site.resolve().is_relative_to(exe.parent.parent.resolve()):
            return site
    except (OSError, subprocess.SubprocessError, IndexError):
        pass


def abi():
    return f"{sys.implementation.cache_tag}-{sysconfig.get_platform()}"


def candidates():
    root = location()
    tag = abi() + "-tabcompass"
    # Never mutate an activated user venv, a model runtime or a downloaded .venv.
    yield root / tag
    if root.is_dir():
        yield from sorted(root.glob(tag + "-deps-*"))
        yield from sorted(root.glob("*.*.*-" + tag), reverse=True)
    if not os.getenv("TABBENCH_LAUNCH_HOME"):
        home = storage_home()
        if home:
            yield from sorted((home / "engine").glob("workbench-*"), reverse=True)
        if not os.getenv("TABBENCHR_CACHE_DIR") and not os.getenv("TABBENCH_HOME"):
            if os.name == "nt":
                old = Path(os.environ["LOCALAPPDATA"]) / "tabbenchR/Cache"
            elif sys.platform == "darwin":
                old = Path.home() / "Library/Caches/org.R-project.R/R/tabbenchR"
            else:
                old = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "R/tabbenchR"
            yield from sorted(old.glob("workbench-*"), reverse=True)


def select(wheel):
    root = location()
    tag = abi() + "-tabcompass"
    for folder in candidates():
        exe = folder / PYTHON
        if not (folder / "pyvenv.cfg").is_file() or not exe.is_file() or folder.resolve() != folder.parent.resolve() / folder.name:
            continue
        if folder.name != tag and not (folder / ".tabcompass-wheel").is_file() and not re.fullmatch(
                r"workbench-\d+\.\d+\.\d+", folder.name):
            continue
        site = compatible(exe, wheel)
        if site and ((site / "tabcompass").is_dir() or (folder / ".tabcompass-pending").is_dir()):
            return folder, site
    folder = root / tag
    if (folder / ".tabcompass-wheel").exists() or (folder / ".tabcompass-pending").exists():
        # Leave incompatible dependencies intact. Use one fallback per requirement set, not per release.
        with ZipFile(wheel) as z:
            meta = z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA")))
        deps = b"\n".join(s for s in meta.splitlines() if s.startswith(b"Requires-Dist:"))
        folder = root / (tag + "-deps-" + sha256(deps).hexdigest()[:12])
        if (folder / ".tabcompass-wheel").exists():
            site = compatible(folder / PYTHON, wheel)
            if not site:
                raise ValueError("The managed fallback environment needs repair. No existing files were changed.")
            return folder, site
    if folder.resolve() != folder.parent.resolve() / folder.name:
        raise ValueError("Refusing to install into a linked environment.")
    return folder, None


def write_marker(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(data, encoding="ascii")
    temp.replace(path)


def remove_private(path, parent):
    if not path.exists():
        return
    if (path.parent != parent or path.resolve() != parent.resolve() / path.name
            or not path.is_dir() or path.is_symlink()):
        raise ValueError(f"Unexpected application backup path: {path}")
    shutil.rmtree(path)


def restore(site, pending):
    """Undo any completed subset of the directory moves after an interruption."""
    data = json.loads((pending / "state.json").read_text("ascii"))
    for key in ("old", "new"):
        if not re.fullmatch(r"tabcompass-\d+\.\d+\.\d+\.dist-info", data[key]):
            raise ValueError("Invalid rollback metadata")
    for src, dst in (("tabcompass", "tabcompass"), (data["old"], data["new"])):
        if (pending / src).is_dir():
            if (site / dst).exists():
                (site / dst).replace(pending / ("failed-" + dst))
            (pending / src).replace(site / src)
    marker = pending.parent / ".tabcompass-wheel"
    if data["marker"] is None:
        marker.unlink(missing_ok=True)
    else:
        write_marker(marker, data["marker"])
    remove_private(pending, pending.parent)


# Internal 1.0 kits only. Each wheel receipt is paired with the digest of its
# installed package tree. Never accept a version string or a receipt alone.
_INTERNAL_10_RECEIPTS = {
    "874d7f816e18e355235073c3c8808abd9580942020b22b787fd7381c70555a79":
        "9574d7d0f61e15a85dd6a01117726295a4942a3f72e4907bf6a55507accf0156",
    "2dd06bc6e830d5eb6910ec70a1578cfeed93138bd77dbff83dd146c78da16d92":
        "649e1cc3d239bd4c34d1ca563e30da68cf210994de90230e76d905602c6f9a2b",
    "0a37851e9d331c801991fc5de48546a35966760290c91d1a93d12898f055f15e":
        "f0dbfcb63a9ad8aebd3fd0fe981675a948b323343ccb6a12d57916e9cefeb4e2",
    "fb5fb525b1f34b2b8db03b7446d8dcd08ef497a9614f6cedbdf78d23a6b22af7":
        "331e8e7a7a850211ebef2f796eefd12c5be7dac63c898a254d212f56f9df8310",
}


def _prior_internal_10(site, marker):
    """Only known, unmodified internal kits can be updated in place."""
    if not marker.is_file() or marker.is_symlink() or (site / "tabcompass").is_symlink():
        return False
    expected = _INTERNAL_10_RECEIPTS.get(marker.read_text("ascii").strip())
    if expected is None:
        return False
    digest = sha256()
    files = sorted((site / "tabcompass").rglob("*"), key=lambda p: p.as_posix())
    for path in files:
        if path.is_symlink():
            return False
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
            digest.update(path.relative_to(site).as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest() == expected


@contextmanager
def engine(wheel, version):
    """Caller owns setup_lock. Keep the rollback window open during R preparation."""
    wheel = Path(wheel).resolve()
    fingerprint = sha256(wheel.read_bytes()).hexdigest()
    folder, site = select(wheel)
    exe = folder / PYTHON
    marker = folder / ".tabcompass-wheel"
    pending = folder / ".tabcompass-pending"
    previous = folder / ".tabcompass-previous"
    if site and pending.exists():
        with protect():
            if (pending / "state.json").is_file():
                restore(site, pending)
            elif not any(pending.iterdir()):
                pending.rmdir()
            else:
                raise ValueError("Check interrupted update in " + str(pending))
    if site and marker.is_file() and marker.read_text("ascii").strip() == fingerprint:
        verify(exe, wheel, version)
        yield exe
        return

    with protect():
        if site is None:
            if not exe.is_file():
                run(sys.executable, "-m", "venv", folder)
            if not (folder / "pyvenv.cfg").is_file():
                raise ValueError("A private virtual environment is required.")
            # Never change dependencies underneath an already installed application.
            existing = run(exe, "-X", "utf8", "-c", "import sysconfig;print(sysconfig.get_path('purelib'))",
                           capture_output=True, encoding="utf-8").stdout.strip()
            if not Path(existing).resolve().is_relative_to(folder.resolve()):
                raise ValueError("The selected Python does not belong to the managed environment.")
            if (Path(existing) / "tabcompass").exists():
                raise ValueError("Unexpected existing application. No changes made.")
            pip(exe, wheel)
            verify(exe, wheel, version)
            write_marker(marker, fingerprint)
            write_marker(folder / ".tabcompass-release", version)
            yield exe
            return

        old = list(site.glob("tabcompass-*.dist-info"))
        if len(old) != 1 or not (site / "tabcompass").is_dir():
            raise ValueError("Expected one managed TabCompass installation.")
        if not re.fullmatch(r"tabcompass-\d+\.\d+\.\d+\.dist-info", old[0].name):
            raise ValueError("Unsupported previous version.")
        new = "tabcompass-" + version + ".dist-info"
        if old[0].name == new:
            try:
                verify(exe, wheel, version, quiet=True)
            except subprocess.CalledProcessError:
                # Preserve support for the unmarked preview. For a marked kit,
                # require both the old wheel receipt and the installed file hashes.
                if version != "1.0.0" or ((folder / ".tabcompass-release").exists()
                                          and not _prior_internal_10(site, marker)):
                    raise ValueError("Different application under the same version. Use a new patch release.")
            else:
                write_marker(marker, fingerprint)
                yield exe
                return
        if tuple(map(int, old[0].name.removeprefix("tabcompass-").removesuffix(".dist-info").split("."))) > tuple(map(int, version.split("."))):
            raise ValueError("A newer TabCompass is installed. Use the newer launcher.")
        with tempfile.TemporaryDirectory(prefix=".tabcompass-stage-", dir=folder) as stage:
            staged = Path(stage)
            pip(exe, "--no-index", "--no-deps", "--no-compile", "--target", staged, wheel)
            verify(exe, wheel, version, staged)
            # The console entry is stable. Leave its executable and external RECORD entries intact.
            entry = "entry_points.txt"
            if (old[0] / entry).read_bytes() != (staged / new / entry).read_bytes():
                raise ValueError("Console script changed. Use a fresh environment.")
            record = staged / new / "RECORD"
            lines = [s for s in record.read_bytes().splitlines() if not s.startswith(b"../")]
            lines.extend(s for s in (old[0] / "RECORD").read_bytes().splitlines() if s.startswith(b"../"))
            record.write_bytes(b"\n".join(lines) + b"\n")
            pending.mkdir(mode=0o700)
            state = dict(old=old[0].name, new=new,
                         marker=marker.read_text("ascii") if marker.is_file() else None)
            write_marker(pending / "state.json", json.dumps(state))
            try:
                (site / "tabcompass").replace(pending / "tabcompass")
                old[0].replace(pending / old[0].name)
                (staged / "tabcompass").replace(site / "tabcompass")
                (staged / new).replace(site / new)
                verify(exe, wheel, version)
                yield exe
                write_marker(marker, fingerprint)
                if previous.exists():
                    if not (previous / "state.json").is_file():
                        raise ValueError("Unexpected previous application folder.")
                    remove_private(previous, folder)
                pending.replace(previous)
                # Once the preview has been replaced, only distinct releases may update it.
                try:
                    write_marker(folder / ".tabcompass-release", version)
                except OSError:
                    pass
            except BaseException:
                restore(site, pending)
                raise


def setup_from_r(wheel, version):
    from ._storage_home import configure_owned_process
    configure_owned_process()
    with setup_lock(), engine(wheel, version) as exe:
        print(exe, flush=True)
