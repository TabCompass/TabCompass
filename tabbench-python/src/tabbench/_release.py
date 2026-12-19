"""Offline package and catalog identification. No network, probes or installs on import."""
from functools import lru_cache
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import re
import shutil
import sys


def _version():
    path = Path(__file__).resolve()
    project = path.parents[2] / "pyproject.toml"
    if path.parents[1].name == "src" and project.is_file():
        match = re.search(r'^version\s*=\s*"([^"]+)"', project.read_text("utf-8"), re.M)
        if match:
            return match.group(1)
    try:
        return metadata.version("tabbench-local")
    except metadata.PackageNotFoundError:
        return "source"


VERSION = _version()
CHANNEL = "internal"
LICENSE = "LicenseRef-TabBench-Internal"


@lru_cache(maxsize=1)
def release_info():
    parent = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("data/model_library.json", "data/catalog_weights.json",
                 "_foundation_weights.py", "kumo.py", "_catalog_assets.py", "catalog_adapters.py",
                 "_model_plan.py", "_runtime.py", "_shared_deps.py", "platform_support.py", "model_access.py"):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((parent / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return dict(package="tabbench-local", version=VERSION, channel=CHANNEL, license=LICENSE,
                catalog_sha256=digest.hexdigest())


def diagnostics():
    """Local diagnostics only. Never initialize or download a model."""
    from ._runtime import cache_root
    root = cache_root()
    parent = next((p for p in (root, *root.parents) if p.is_dir()), None)
    packages = {}
    for name in ("flask","numpy","pandas","scikit-learn","scipy","openpyxl","psutil"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    result = dict(release_info(), python=platform.python_version(), interpreter=sys.executable,
                  system=platform.system(), architecture=platform.machine(), cache=str(root),
                  cache_exists=root.is_dir(), writable_parent=bool(parent and os.access(parent,os.W_OK)),
                  free_bytes=shutil.disk_usage(parent).free if parent else None, dependencies=packages,
                  rscript=shutil.which("Rscript"), nvidia_smi=bool(shutil.which("nvidia-smi")))
    result["ok"] = all(packages.values()) and (3,10) <= sys.version_info[:2] < (3,14)
    return result
