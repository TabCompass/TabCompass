"""Shared, immutable dependency directories for new managed installations.

Each model family keeps a small private site-packages.  A data-only .pth
adds common wheels *after* that directory, so pip can satisfy a conflicting
requirement locally. No executable lines, system site-packages or pip writes
into an already published layer. Old environments keep working as installed.
"""
import json
import os
from pathlib import Path
import re
import sys
import sysconfig
from tempfile import TemporaryDirectory
import time

from ._runtime import setup_lock

FILE = "tabbench-shared.pth"
MARK = ".tabbench-layer.json"
RUNTIME = "2.8.0"
MATH = ("numpy>=1.25,<3", "scipy>=1.10,<2", "scikit-learn>=1.4,<2")


def abi():
    return f"{sys.implementation.cache_tag}-{sysconfig.get_platform()}"


LAYOUT = ".tabbench-layout.json"


def _default_site(prefix):
    if os.name == "nt":
        return prefix / "Lib" / "site-packages"
    return prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"


def _valid_layout(relative, tag):
    # Accept only private venv layouts, never arbitrary receipt paths.
    return (isinstance(relative, str) and isinstance(tag, str)
            and re.fullmatch(r"(?:Lib|(?:local/)?lib(?:64)?/python3\.1[0-3])/site-packages", relative)
            and re.fullmatch(r"cpython-31[0-3]-[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}", tag))


def _layout(prefix):
    # Read-only probes (including the storage inventory) must never launch
    # interpreters. Only non-default layouts need a persistent override.
    receipt = prefix / LAYOUT
    if not receipt.is_file():
        return _default_site(prefix), abi()
    try:
        info = json.loads(receipt.read_text("utf-8"))
        relative, tag = info["site"], info["abi"]
        if _valid_layout(relative, tag):
            return prefix / relative, tag
    except (KeyError, TypeError, ValueError):
        pass
    raise ValueError("Invalid TabCompass environment layout. Retry setup for " + str(prefix))


def pool(cache, prefix=None):
    return cache / "shared-v1" / (_layout(prefix)[1] if prefix is not None else abi())


def site(prefix):
    return _layout(prefix)[0]


# Ask the child. On macOS the launcher, R and a previously created model
# environment need not use the same Python minor version or install scheme.
_LAYOUT_CHECK = """
import importlib.util, json, platform, site, sys, sysconfig
from pathlib import Path
root = Path(sys.prefix).resolve()
paths = [sysconfig.get_path('purelib'), *site.getsitepackages()]
folders = [Path(p).resolve() for p in paths if p and Path(p).name == 'site-packages' and Path(p).resolve().is_relative_to(root)]
chosen = next((p for p in folders if p.is_dir() and str(p) in sys.path), folders[0] if folders else None)
print(json.dumps(dict(prefix=str(root), base=str(Path(sys.base_prefix).resolve()),
                      site=chosen.relative_to(root).as_posix() if chosen else None,
                      abi=sys.implementation.cache_tag + '-' + sysconfig.get_platform(),
                      arch=platform.machine(), bits=64 if sys.maxsize>2**32 else 32,
                      free=bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
                      pip=importlib.util.find_spec('pip') is not None)))
"""


class UnavailableInterpreter(RuntimeError):
    """A previously managed environment can no longer run its interpreter."""


def verify_environment(executable, cache):
    """Verify the *model* Python before writing any wheel, even on a retry."""
    from ._process import run_probe
    import platform
    import subprocess
    prefix = executable.parent.parent
    root = prefix.resolve()
    if (not root.is_relative_to(cache.resolve()) or root == cache.resolve()
            or root in (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
            or prefix.is_symlink() or not (prefix / "pyvenv.cfg").is_file()):
        raise RuntimeError("Expected a private virtual environment under the model cache: " + str(prefix))
    env = installer_env(os.environ, [])
    try:
        check = run_probe(executable, _LAYOUT_CHECK, env=env, timeout=30)
        if check.returncode:
            raise ValueError("interpreter failed")
        data = json.loads(check.stdout.strip().splitlines()[-1])
        relative, tag = data["site"], data["abi"]
        if (Path(data["prefix"]).resolve() != root or Path(data["base"]).resolve() == root
                or data["bits"] != 64 or data["free"] or data["arch"].lower() != platform.machine().lower()
                or not _valid_layout(relative, tag)):
            raise ValueError("incompatible Python or site directory")
    except (OSError, IndexError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        raise UnavailableInterpreter("Could not verify the model Python in " + str(prefix)
                           + ". Use standard 64-bit Python 3.10–3.13 with the same architecture as TabCompass.") from exc
    folder = prefix / relative
    if folder.resolve() != root / relative:
        raise UnavailableInterpreter("The model packages directory must stay inside its private environment.")
    # An interrupted venv creation can leave the executable and pyvenv.cfg,
    # but no library directory or pip. Repair only the verified private venv.
    folder.mkdir(parents=True, exist_ok=True)
    if not data["pip"]:
        subprocess.run([str(executable), "-I", "-m", "ensurepip", "--upgrade"], env=env, timeout=120, check=True)
    receipt = prefix / LAYOUT
    if folder != _default_site(prefix) or tag != abi() or receipt.exists():
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile("w", encoding="utf-8", dir=prefix, delete=False) as output:
            json.dump(dict(site=relative, abi=tag), output)
        Path(output.name).replace(receipt)
    return folder


def valid_id(name):
    return bool(re.fullmatch(r"math|torch-[0-9]+[.][0-9]+[.][0-9]+-(cpu|cu[0-9]+)", name))


def layer_dirs(prefix, cache):
    """Resolve only our own relative names. Never trust a path from a receipt."""
    file = site(prefix) / FILE
    if not file.is_file():
        return []
    found = []
    base = pool(cache, prefix)
    for line in file.read_text("ascii").splitlines():
        name = Path(line).name
        if not valid_id(name) or line != os.path.relpath(base / name, file.parent):
            raise ValueError("Unrecognized shared dependency path. Check " + str(file))
        found.append(base / name)
    return found


def installer_env(env, args):
    # Large wheel downloads and extraction should follow the selected model
    # drive. This also lets pip rename within one volume when publishing.
    # Never let inherited Python or pip settings redirect managed files into
    # a user/global environment. Preserve proxies and custom package indexes.
    env = {k:v for k,v in env.items() if k not in {
        "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"}}
    from ._storage_home import download_env
    env = download_env(env)
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PIP_NO_COMPILE="1")
    if "PIP_TIMEOUT" not in env:
        env.setdefault("PIP_DEFAULT_TIMEOUT", "120")
    env.setdefault("PIP_RETRIES", "4")
    env.setdefault("PIP_RESUME_RETRIES", "4")
    if "--target" not in args:
        return env
    stage = str(Path(args[args.index("--target") + 1]).parent)
    return dict(env, TEMP=stage, TMP=stage, TMPDIR=stage)


def _records(name):
    return ("numpy", "scipy", "scikit_learn") if name == "math" else ("torch",)


def ready(path, tag=None):
    try:
        info = json.loads((path / MARK).read_text("utf-8"))
        expected = tag or (path.parent.name if path.parent.parent.name == "shared-v1" else abi())
        return (info == {"abi": expected, "name": path.name}
                and all(any(path.glob(package + "-*.dist-info/RECORD")) for package in _records(path.name)))
    except (OSError, ValueError):
        return False


def linked_layers(prefix, cache):
    """Return validated layer names for a receipt or an empty list on a broken link."""
    try:
        folders = layer_dirs(prefix, cache)
        return [p.name for p in folders] if all(ready(p) for p in folders) else []
    except (ValueError, OSError):
        return []


def _provision(base, name, packages, index, install):
    dest = base / name
    if ready(dest):
        return dest
    # Serialize a cold install of the *same* layer. Different families may
    # request it at once from a CLI and a browser. Never download it twice.
    from contextlib import ExitStack
    with ExitStack() as stack:
        deadline = time.monotonic() + 1800
        while True:
            try:
                stack.enter_context(setup_lock(dest.parent / (name + "-setup")))
                break
            except RuntimeError:
                if ready(dest):
                    return dest
                if time.monotonic() > deadline:
                    raise
                time.sleep(.4)
        if ready(dest):
            return dest
        if dest.exists():
            raise RuntimeError("Incomplete shared dependencies. Close all jobs, move the damaged folder "
                               "aside, then retry installation: " + str(dest))
        # pip adds its own deep pip-target tree. Stage on the same volume
        # at the cache root to leave room for long wheel paths on Windows.
        with TemporaryDirectory(dir=base.parent.parent, prefix=".tb-") as staging:
            target = Path(staging) / name
            install(["--target", str(target), "--no-compile", "--only-binary=:all:", *index, *packages])
            (target / MARK).write_text(json.dumps(dict(name=name, abi=base.name)), "utf-8")
            if not ready(target, base.name):
                raise RuntimeError("The downloaded dependency layer is incomplete: " + name)
            target.rename(dest)
    return dest


def attach(cache, prefix, install, *, math=True, torch=None, device="cpu", cuda="cu128"):
    """Link common packages by search path, never by copying an environment."""
    folder = site(prefix)
    if not folder.is_dir() or not (prefix / "pyvenv.cfg").is_file():
        raise RuntimeError("The private model environment is incomplete. Retry setup to repair " + str(prefix))
    if prefix.resolve() in (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()):
        raise RuntimeError("The running Python installation is not a managed model environment.")
    base = pool(cache, prefix)
    roots = []
    if math:
        roots.append(_provision(base, "math", MATH, [], install))
    if torch:
        flavor = cuda if device == "cuda" else "cpu"
        name = f"torch-{torch}-{flavor}"
        if not valid_id(name):
            raise ValueError("Unsupported torch version or device.")
        # A working CUDA build can also serve a CPU-only process. The
        # launcher's device choice still controls the actual computation.
        gpu = base / f"torch-{torch}-{cuda}"
        if device == "cpu" and sys.platform != "darwin" and ready(gpu):
            roots.append(gpu)
        else:
            index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/" + flavor]
            roots.append(_provision(base, name, ["torch==" + torch], index, install))
    text = "".join(os.path.relpath(path, folder) + "\n" for path in roots)
    temp = folder / (FILE + ".tmp")
    temp.write_text(text, encoding="ascii")
    temp.replace(folder / FILE)
    return roots
