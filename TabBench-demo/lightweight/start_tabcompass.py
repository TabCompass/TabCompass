"""Launch the local workbench from the unpacked TabCompass starter kit."""

from contextlib import contextmanager
import hashlib
import json
import re
import errno
import shutil
import time
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
STORAGE = None


def init_storage():
    """Use the same storage policy before the first virtual environment exists."""
    global STORAGE
    wheel, _ = checked_file(f"tabcompass-{VERSION}-py3-none-any.whl")
    sys.path.insert(0, str(wheel))
    try:
        from tabcompass._storage_home import configure_owned_process, storage_home
        from tabcompass import _managed  # load while the checked wheel is on sys.path
        configure_owned_process()
        STORAGE = storage_home()
    finally:
        sys.path.pop(0)


def cache():
    from tabcompass._managed import location
    return location()


def checked_file(name):
    path = ROOT / name
    if not path.is_file() or not (ROOT / "SHA256.txt").is_file():
        raise ValueError("Extract the entire ZIP before starting TabCompass.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = (ROOT / "SHA256.txt").read_text(encoding="utf-8").splitlines()
    if f"{digest}  {name}" not in lines:
        raise ValueError(f"Checksum mismatch for {name}. Extract the original ZIP again.")
    return path, digest


@contextmanager
def engine():
    from tabcompass import _managed
    if (sys.implementation.name != "cpython" or not (3, 10) <= sys.version_info[:2] <= (3, 13)
            or sys.maxsize < 2**32 or sysconfig.get_config_var("Py_GIL_DISABLED")):
        raise ValueError("Use standard 64-bit CPython 3.10 to 3.13. Python 3.12 is recommended.")
    wheel, _ = checked_file(f"tabcompass-{VERSION}-py3-none-any.whl")
    # Reuse the interpreter to create a venv, not the caller's site-packages.
    # The manager verifies the private engine and handles upgrades under lock.
    with _managed.engine(wheel, VERSION) as exe:
        yield exe


def sessions():
    from tabcompass._storage_home import model_cache
    override = os.getenv("TABBENCH_LAUNCH_HOME")
    return (Path(override).expanduser().resolve() if override else model_cache()) / "sessions"


def locked(path):
    """Probe an OS lock, never trust just a saved port or a PID."""
    try:
        with path.open("r+b") as f:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                return True
    except FileNotFoundError:
        pass
    return False


def read_session(marker):
    try:
        info = json.loads(marker.read_text("utf8"))
        if (isinstance(info, dict) and type(info.get("pid")) is int and info["pid"] > 1
                and type(info.get("port")) is int and 0 < info["port"] < 65536
                and isinstance(info.get("nonce"), str) and re.fullmatch("[a-f0-9]{32}", info["nonce"])):
            return info
    except (OSError, ValueError):
        pass


def close_workbenches():
    """Run under setup_lock before changing any shared Python or R files."""
    pending = []
    for edition in ("Python", "R"):
        lock = sessions() / (edition + ".lock")
        marker = lock.with_suffix(".json")
        if not locked(lock):
            continue
        info = read_session(marker)
        if not info or info.get("safe_restart") is not True:
            raise ValueError(f"Cannot check active tasks in the older {edition} workbench. "
                             "Finish your work and select Exit there before upgrading.")
        pending.append((edition, lock, marker, info))
    for edition, lock, marker, info in pending:
        signal = marker.with_name(edition + "-" + info["nonce"] + ".stop")
        busy = signal.with_suffix(".busy")
        busy.unlink(missing_ok=True)
        print(f"Checking for active work in TabCompass {edition}...", flush=True)
        signal.touch()
        try:
            end = time.monotonic() + 35
            while locked(lock):
                if busy.exists():
                    raise ValueError(f"TabCompass {edition} is busy. No tasks were cancelled. "
                                     "Wait for training, downloads and file writes to finish, then retry.")
                if time.monotonic() > end:
                    raise ValueError("The old workbench did not confirm a safe exit. Retry after it closes.")
                time.sleep(.15)
        finally:
            signal.unlink(missing_ok=True)
            busy.unlink(missing_ok=True)
        if edition == "R":
            time.sleep(1.25)  # Give Shiny time to observe its engine's exit.


def ensure_not_in_use():
    for edition in ("Python", "R"):
        if locked(sessions() / (edition + ".lock")):
            raise ValueError("The workbench is open. Close it before a setup-only update.")


# Bootstrap is deliberately outside the installable packages: both launchers
# must work before Python or R dependencies have been installed.
_MAMBA = {
    "win-64": "f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a",
    "osx-64": "7145a006d7885546b4e3fdfb5115eafa8a8a19b7e11f3d1fdb7ae3ac25bae2dc",
    "osx-arm64": "ac64879196cd2dac613001da3ca6692d50a2ae1610abea22de054de24dae6476",
    "linux-64": "443d1d661dae658b6759b11202ab3f914678e4a0fff571d27c0d574182d1b520",
    "linux-aarch64": "5a4b89f59e08f077d2110b791b803ee0984478e2768fe3274d9300ee6bff603d",
}
_INSTALL_R = object()


def _r_platform(system, machine):
    machine = machine.lower()
    if machine in ("x86_64", "amd64"):
        return {"win32": "win-64", "darwin": "osx-64", "linux": "linux-64"}.get(system)
    if machine in ("arm64", "aarch64"):
        return {"darwin": "osx-arm64", "linux": "linux-aarch64"}.get(system)


def _private_prefix():
    return cache() / "interpreters/r-4.5/env"


def _private_r():
    base = _private_prefix()
    if os.name == "nt":
        for rel in ("Scripts/Rscript.exe", "Lib/R/bin/x64/Rscript.exe", "Lib/R/bin/Rscript.exe", "Rscript.exe"):
            yield base / rel
    else:
        yield base / "bin/Rscript"


def _linux_r_tmpdir(env):
    """R chooses tempdir() at startup. processx needs FIFOs there to supervise the engine."""
    import tempfile

    # A writable model directory (e.g. /mnt/d in WSL) can still reject mkfifo.
    # Probe the filesystem itself so native and network mounts work when capable.
    paths = (env.get("TMPDIR"), env.get("TMP"), env.get("TEMP"),
             "/tmp", "/var/tmp", env.get("XDG_RUNTIME_DIR"))
    for directory in dict.fromkeys(paths):
        if not directory or not os.path.isabs(directory) or any(c.isspace() for c in directory):
            continue
        try:
            with tempfile.TemporaryDirectory(prefix=".tabcompass-r-", dir=directory) as probe:
                os.mkfifo(os.path.join(probe, "pipe"), 0o600)
            return directory
        except OSError:
            continue
    raise ValueError("R needs a writable Linux temporary directory with named pipe support. "
                     "Check /tmp or /var/tmp. R 需要支持命名管道的可写临时目录，请检查 /tmp 或 /var/tmp。")


def _r_environment(exe):
    # Keep the caller's R, Python and renv settings out of the child only.
    env = {k: v for k, v in os.environ.items() if k not in
           ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "R_HOME", "R_LIBS", "R_LIBS_USER",
            "R_LIBS_SITE", "R_PROFILE", "R_PROFILE_USER", "R_ENVIRON", "R_ENVIRON_USER",
            "TABBENCH_SETUP_ONLY", "TABBENCH_R_PREPARED", "TABBENCH_PRIVATE_R",
            "R_DEFAULT_PACKAGES") and not k.startswith("RENV_")}
    env.update(R_LIBS_USER="NULL", R_LIBS_SITE="NULL", PYTHONNOUSERSITE="1")
    if sys.platform == "linux":
        tmp = _linux_r_tmpdir(env)
        env.update(TMPDIR=tmp, TMP=tmp, TEMP=tmp)
    if exe.is_relative_to(_private_prefix()):
        base = _private_prefix()
        bins = ("Scripts", "Lib/R/bin/x64", "Library/bin", "Library/usr/bin", "bin", ".")
        env["PATH"] = os.pathsep.join([*(str(base / b) for b in bins), env.get("PATH", "")])
        env.update(TABBENCH_PRIVATE_R="1", CONDA_PREFIX=str(base))
    return env


def _download_mamba(path, target):
    import urllib.request
    asset = "micromamba-" + target + (".exe" if target == "win-64" else "")
    url = "https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/" + asset
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=90) as response, path.open("xb") as f:
        while chunk := response.read(512 * 1024):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != _MAMBA[target]:
        raise ValueError("R installer checksum mismatch. No installer was run.")
    path.chmod(0o700)


def _install_r(probe):
    '''Use a private prefix and disposable resolver, never the user's Conda setup.'''
    import platform
    import tempfile
    target = _r_platform(sys.platform, platform.machine())
    if not target or (sys.platform == "linux" and platform.libc_ver()[0] != "glibc"):
        raise ValueError("Install R 4.1+ for this platform and select its Rscript.")
    from tabcompass._managed import setup_lock
    with setup_lock():
        for path in _private_r():
            existing = probe(path)
            if existing:
                return existing
        prefix = _private_prefix()
        if prefix.parent.exists():
            raise ValueError(f"Private R at {prefix} needs attention. Select an existing Rscript or set TABBENCH_RSCRIPT.")
        prefix.parent.mkdir(parents=True, mode=0o700)
        try:
            with tempfile.TemporaryDirectory(dir=prefix.parent, prefix="installer-") as d:
                helper = Path(d) / ("micromamba.exe" if os.name == "nt" else "micromamba")
                print("Downloading and verifying the R installer… / 正在下载并校验 R 安装工具", flush=True)
                _download_mamba(helper, target)
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(("CONDA_", "MAMBA_", "R_", "PYTHON", "XDG_"))}
                # Even environment registration and caches stay in this disposable home.
                env.update(HOME=d, USERPROFILE=d, APPDATA=d, LOCALAPPDATA=d,
                           TMP=d, TEMP=d, TMPDIR=d, XDG_CACHE_HOME=d, XDG_CONFIG_HOME=d)
                print("Installing R and Shiny for TabCompass… / 正在为 TabCompass 安装 R 和 Shiny", flush=True)
                subprocess.run([str(helper), "create", "--no-rc", "--no-env", "--no-shortcuts",
                                "--always-copy", "-r", str(Path(d) / "root"), "-p", str(prefix),
                                "--yes", "--override-channels", "-c", "https://conda.anaconda.org/conda-forge",
                                "r-base=4.5", "r-shiny>=1.8", "r-jsonlite", "r-processx"],
                               cwd=d, env=env, check=True, timeout=3600)
            for path in _private_r():
                found = probe(path)
                if found:
                    return found
            raise ValueError("Could not verify the private R installation. Select a local Rscript instead.")
        except BaseException:
            # Only this call's brand-new container can be removed on a failed install.
            folder = prefix.parent
            if folder.resolve() == folder.parent.resolve() / "r-4.5":
                shutil.rmtree(folder, ignore_errors=True)
            raise


def _registered_r():
    """R's installer can register per-user or machine-wide versioned homes."""
    import winreg
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            for product in ("R", "R64", "R32"):
                key = "SOFTWARE\\R-core\\" + product
                try:
                    with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as parent:
                        versions = [winreg.EnumKey(parent, i) for i in range(winreg.QueryInfoKey(parent)[0])]
                except OSError:
                    continue
                versions.sort(key=lambda v: tuple(map(int, re.findall(r"\d+", v))), reverse=True)
                for name in [key, *(key + "\\" + v for v in versions)]:
                    try:
                        with winreg.OpenKey(hive, name, 0, winreg.KEY_READ | view) as item:
                            home = winreg.QueryValueEx(item, "InstallPath")[0]
                            if isinstance(home, str) and home.strip():
                                yield os.path.expandvars(home)
                    except OSError:
                        continue


def _r_paths(value):
    if not value or not str(value).strip():
        return
    path = Path(str(value).strip().strip('"').strip("'")).expanduser()
    exe = "Rscript.exe" if os.name == "nt" else "Rscript"
    if not path.is_absolute():
        return
    if path.name.lower() == exe.lower():
        yield path
        return
    for folder in (path / "bin", path / "bin/x64", path / "bin/i386", path):
        yield folder / exe


def _r_locations(preference):
    yield os.getenv("TABBENCH_RSCRIPT")
    yield os.getenv("R_HOME")
    try:
        yield preference.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        pass
    yield from _private_r()
    yield shutil.which("Rscript.exe" if os.name == "nt" else "Rscript")
    if os.getenv("CONDA_PREFIX"):
        for rel in ("Scripts", "Lib/R", "bin"):
            yield Path(os.environ["CONDA_PREFIX"]) / rel
    if os.name == "nt":
        yield from _registered_r()
        for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if os.getenv(name):
                base = Path(os.environ[name])
                if name == "LOCALAPPDATA":
                    base /= "Programs"
                yield from sorted((base / "R").glob("R-*"), reverse=True)
        if os.getenv("LOCALAPPDATA"):
            yield Path(os.environ["LOCALAPPDATA"]) / "TabBench/runtime/R"
    elif sys.platform == "darwin":
        yield "/Library/Frameworks/R.framework/Resources"
        yield "/opt/homebrew/bin"
        yield "/opt/homebrew/opt/r/bin"
        yield from sorted(Path("/Library/Frameworks/R.framework/Versions").glob("*/Resources"), reverse=True)
        yield "/usr/local/bin"
    else:
        yield "/usr/bin"
        yield from sorted(Path("/opt/R").glob("*/bin"), reverse=True)
        yield "/usr/local/bin"


def _choose_r():
    if os.environ.get("TABBENCH_INSTALL_MISSING") != "0":
        try:
            choice = input("R 4.1+ not found. [S] Select Rscript / 选择本机 R, "
                           "[D] Download private R + Shiny (conda-forge, several hundred MB) / 下载专用 R, "
                           "[Enter] Cancel / 取消: ").strip()
        except EOFError:
            return ""
        if choice.lower() == "d":
            return _INSTALL_R
        if choice.lower() != "s":
            return choice
    if os.name == "nt":
        try:
            from tkinter import filedialog, TclError
        except ImportError:
            pass
        else:
            try:
                selected = filedialog.askopenfilename(
                    title="TabCompass  ·  Select Rscript.exe (R 4.1+) / 选择 Rscript.exe",
                    filetypes=[("Rscript.exe", "Rscript.exe")])
                if selected:
                    return selected
            except (RuntimeError, TclError):
                pass  # Some minimal Python distributions lack a working Tk runtime.
    try:
        return input("R 4.1+ · Paste the R folder or Rscript path (Enter to cancel) / 请输入 R 安装目录或 Rscript 路径: ")
    except EOFError:
        return ""


def rscript(interactive=False):
    preference = cache() / "rscript-path.txt"
    tried = set()

    def probe(location):
        for path in _r_paths(location):
            if path in tried or not path.is_file():
                continue
            tried.add(path)
            try:
                if subprocess.call(
                        [str(path), "--vanilla", "-e", 'quit(status=as.integer(getRversion() < "4.1"))'],
                        env=_r_environment(path), timeout=12, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL) == 0:
                    return path
            except (OSError, subprocess.TimeoutExpired):
                continue

    for location in _r_locations(preference):
        found = probe(location)
        if found:
            return found
    auto = os.getenv("TABBENCH_INSTALL_MISSING") == "1"
    if interactive or auto:
        selected = _INSTALL_R if auto else _choose_r()
        if selected is _INSTALL_R:
            return _install_r(probe)
        found = probe(selected)
        if found:
            try:
                preference.parent.mkdir(parents=True, exist_ok=True)
                preference.write_text(str(found), encoding="utf-8")
            except OSError:
                print("R found. Could not save the selection for next time.", file=sys.stderr)
            return found
    raise ValueError("No usable R 4.1+ found. Select bin/Rscript.exe on Windows or bin/Rscript on macOS/Linux. "
                     "For unattended setup, set TABBENCH_RSCRIPT to its full path. "
                     "未找到可运行的 R 4.1 或更高版本。请选择 R 安装目录中的 Rscript，或设置 TABBENCH_RSCRIPT。")


def main():
    try:
        args = sys.argv[1:]
        init_storage()
        if args == ["--init-storage"]:
            return 0
        print("TabCompass launcher directory:", cache(), file=sys.stderr, flush=True)
        use_r = args[:1] == ["--r"]
        print(f"Opening TabCompass {VERSION} ({'R' if use_r else 'Python'})...", file=sys.stderr, flush=True)
        r = None
        if use_r:
            checked_file(f"tabcompass_{VERSION}.tar.gz")
            script, _ = checked_file("Start R.R")
            r = rscript(interactive=(args == ["--r"] and os.getenv("TABBENCH_SETUP_ONLY") != "1"
                                     and sys.stdin is not None and sys.stdin.isatty()))
            print("Rscript:", r, flush=True)
        from tabcompass._managed import setup_lock
        setup_only = os.getenv("TABBENCH_SETUP_ONLY") == "1" or args in (["--setup"], ["--r", "--setup"])
        launching = use_r or not args or args[0] == "run" or args[0].startswith("--")
        managed = launching and not setup_only and "--isolated" not in args and all(
            item not in args for item in ("--help", "-h", "--version", "--set-home"))
        with setup_lock():
            if managed:
                close_workbenches()
            if setup_only:
                ensure_not_in_use()
            with engine() as exe:
                if r:
                    command = [str(r), "--vanilla", str(script)]
                    env = _r_environment(r)
                    env.update(TABBENCH_WORKBENCH_PYTHON=str(exe), TABBENCH_R_MANAGED="1", PYTHONNOUSERSITE="1")
                    subprocess.run(command, env=dict(env, TABBENCH_SETUP_ONLY="1"), check=True, cwd=ROOT)
            if setup_only:
                print(str(exe), flush=True)
                return 0
            if managed:
                print("Keep this window open. To restart, run this launcher again.", file=sys.stderr, flush=True)
            if r:
                child = subprocess.Popen([*command, *args[1:]], cwd=ROOT, env=dict(env, TABBENCH_R_PREPARED="1"))
            else:
                from tabcompass._managed import clean_env
                child = subprocess.Popen([str(exe), "-I", "-m", "tabcompass", *args], env=clean_env())
            if managed:
                edition = "R" if r else "Python"
                marker = sessions() / (edition + ".json")
                # A quick second double-click must not race the first launch.
                while child.poll() is None:
                    if locked(marker.with_suffix(".lock")) and read_session(marker):
                        break
                    time.sleep(.15)
        return child.wait()
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"TabCompass could not start. {exc}\nSee START-HERE.html for installation steps.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
