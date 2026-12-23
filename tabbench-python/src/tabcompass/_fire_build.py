"""Private build tools for FirePFN's Triton kernels. Never install system packages."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

TRIPLET = "x86_64-linux-gnu"
KIT = ".tabbench-triton"
PROBE = """#include <Python.h>
#include <stdint.h>
#include <stdio.h>
int probe(void) {return Py_IsInitialized();}
"""


def _env(kit, original):
    env = dict(original)
    local = kit / "bin"
    usr = kit / "usr"
    libs = usr / "lib" / TRIPLET
    inc = usr / "include"

    def prepend(key, *paths):
        parts = [str(p) for p in paths if p.is_dir()]
        if env.get(key):
            parts.append(env[key])
        if parts:
            env[key] = os.pathsep.join(parts)

    if (local / "cc").is_file():
        env["CC"] = str(local / "cc")
        prepend("PATH", local, usr / "bin")
        prepend("CPATH", inc, inc / TRIPLET, inc / f"python{sys.version_info.major}.{sys.version_info.minor}")
        prepend("LD_LIBRARY_PATH", libs)
        prepend("LIBRARY_PATH", local, libs)
    prepend("LIBRARY_PATH", Path("/usr/lib/wsl/lib"))
    return env


def activate():
    # Only the dedicated worker calls this, before FirePFN imports Triton.
    os.environ.update(_env(Path(sys.prefix) / KIT, os.environ))


def _works(kit, tmp):
    env = _env(kit, os.environ)
    compiler = env.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        return False
    headers = {sysconfig.get_path(k) for k in ("include", "platinclude")}
    args = [compiler, "-shared", "-fPIC", *("-I" + p for p in sorted(headers)),
            "-x", "c", "-", "-o", str(tmp / "test.so")]
    try:
        return subprocess.run(args, input=PROBE, env=env, text=True, capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _unpack(kit, tmp):
    def run(*cmd):
        proc = subprocess.run(cmd, cwd=tmp, env={**os.environ, "LC_ALL": "C"}, timeout=900,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace")
        if proc.returncode:
            raise RuntimeError(proc.stdout[-900:])
        return proc.stdout

    deps = run("/usr/bin/apt-cache", "depends", "gcc")
    version = re.search(r"Depends: gcc-(\d+)\s", deps)
    if not version:
        raise RuntimeError("No default GCC version in the local APT index.")
    v = version[1]
    arch = TRIPLET.replace("_", "-")
    suffix = "-" + arch if f"gcc-{arch}" in deps else ""
    packages = [f"gcc-{v}{suffix}", f"cpp-{v}{suffix}", f"libgcc-{v}-dev", "libc6-dev",
                "linux-libc-dev", "libmpc3", "libisl23", "libcrypt-dev"]
    if not Path(sysconfig.get_path("include"), "Python.h").is_file():
        packages.append(f"libpython{sys.version_info.major}.{sys.version_info.minor}-dev")
    if not all(shutil.which(name) for name in ("as", "ld")):
        packages += ["binutils", "binutils-common", f"binutils-{arch}",
                     "libbinutils", "libctf0", "libctf-nobfd0", "libsframe1"]
    # Only download and unpack archives from the system package lists.
    # No sudo, system updates, maintainer scripts or dpkg installation.
    run("/usr/bin/apt-get", "-qq", "-o", "Acquire::Retries=2", "-o",
        "APT::Get::AllowUnauthenticated=false", "download", *packages)
    for deb in sorted(tmp.glob("*.deb")):
        run("/usr/bin/dpkg-deb", "-x", str(deb), str(kit))
    local = kit / "bin"
    local.mkdir(exist_ok=True)
    for name, soname in (("libc.so", "libc.so.6"), ("libgcc_s.so", "libgcc_s.so.1")):
        lib = Path("/lib") / TRIPLET / soname
        if lib.is_file():
            (local / name).symlink_to(lib)
    wrapper = local / "cc"
    wrapper.write_text('#!/bin/sh\nd=$(dirname "$0")\n'
                       f'exec "$d/../usr/bin/{TRIPLET}-gcc-{v}" '
                       f'-B"$d/../usr/lib/{TRIPLET}/" -L"$d" "$@"\n', encoding="ascii")
    wrapper.chmod(0o700)
    (local / "gcc").symlink_to("cc")


def ensure(prefix):
    """Run under the model setup lock. Reuse a working compiler, including offline."""
    kit = prefix / KIT
    with tempfile.TemporaryDirectory(prefix="triton-build-", dir=prefix) as folder:
        tmp = Path(folder)
        if _works(kit, tmp):
            return
        try:
            if sysconfig.get_config_var("MULTIARCH") != TRIPLET or not Path("/usr/bin/apt-get").is_file():
                raise RuntimeError("Automatic setup requires x86-64 Debian/Ubuntu with APT.")
            staged = tmp / "kit"
            _unpack(staged, tmp)
            if not _works(staged, tmp):
                raise RuntimeError("Private C compiler could not build a Python extension.")
            if kit.is_symlink():
                raise RuntimeError("Unexpected compiler directory link.")
            if kit.exists():
                kit.rename(tmp / "old")
            try:
                staged.rename(kit)
            except OSError:
                if (tmp / "old").exists():
                    (tmp / "old").rename(kit)
                raise
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            from ._tables import _text
            raise RuntimeError(_text(
                "无法自动准备 FirePFN 的本地编译工具。请检查系统软件源、C 编译器和 Python 开发头文件。",
                "Could not prepare FirePFN build tools. Check the system repositories, C compiler and Python headers."
            ) + " " + str(exc)) from exc
