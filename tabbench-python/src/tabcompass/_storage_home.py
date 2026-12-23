"""TabCompass-owned files only. No installation, probing or writes at import time."""
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def default_cache():
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "tabbenchR" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library/Caches/tabbenchR"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tabbenchR"


def preference_file():
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "TabBench/storage-home.txt"
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "tabbench/storage-home.txt"


def _absolute(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or any(c in str(path) for c in "\r\n"):
        raise ValueError("Choose an absolute, private TabCompass directory, not a drive root.")
    path = path.resolve()
    if path == Path(path.anchor):
        raise ValueError("Choose a private subdirectory of the drive.")
    return path


def _read(config):
    try:
        return tuple(_absolute(line) for line in config.read_text("utf-8-sig").splitlines() if line)
    except FileNotFoundError:
        return ()


def set_home(value):
    """Persist only paths, never move an environment or rewrite its receipts."""
    config = preference_file()
    dest = _absolute(value)
    previous = _read(config)
    if dest in (default_cache().resolve(), config.parent.resolve()) or dest.is_relative_to(default_cache().resolve()):
        raise ValueError("Choose a directory outside the existing cache and settings.")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=dest):
        pass
    config.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=config.parent, delete=False) as f:
            temp = Path(f.name)
            for path in dict.fromkeys((dest, *previous)):
                f.write(str(path) + "\n")
        os.replace(temp, config)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    _configured.cache_clear()
    return dest


# Windows PowerShell 5.1 is used only on first setup. Filter physical buses as
# external USB disks can also identify as fixed disks. Create a private NTFS
# directory with its ACL at creation time, not an executable in a shared folder.
_WINDOWS_HOME = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$drives = Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' |
    Where-Object { $_.DeviceID -ne $env:SystemDrive -and $_.FileSystem -eq 'NTFS' -and $_.FreeSpace -ge 20GB } |
    Sort-Object -Property @{Expression={ $_.DeviceID -eq 'D:' }; Descending=$true}, @{Expression='FreeSpace'; Descending=$true}
foreach ($drive in $drives) {
    try {
        $disk = Get-Partition -DriveLetter $drive.DeviceID[0] | Get-Disk
        if ($disk.BusType -notin @('NVMe','SATA','ATA','SAS','RAID','SCM') -or $disk.IsReadOnly) {continue}
        $user = [Security.Principal.WindowsIdentity]::GetCurrent().User
        $security = [Security.AccessControl.DirectorySecurity]::new()
        $security.SetAccessRuleProtection($true,$false)
        foreach ($sid in @($user,[Security.Principal.SecurityIdentifier]::new('S-1-5-18'),[Security.Principal.SecurityIdentifier]::new('S-1-5-32-544'))) {
            $security.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid,'FullControl','ContainerInherit,ObjectInherit','None','Allow'))
        }
        $dest = $drive.DeviceID + '\TabCompass-' + [guid]::NewGuid().ToString('N').Substring(0,12)
        if (Test-Path -LiteralPath $dest) {continue}
        [void][IO.Directory]::CreateDirectory($dest,$security)
        [Console]::WriteLine($dest)
        break
    } catch { continue }
}
"""


def _windows_home():
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([str(exe), "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_HOME],
                            capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    value = result.stdout.decode("ascii", "ignore").strip()
    if result.returncode == 0 and value and Path(value).is_dir():
        return _absolute(value)


@lru_cache(maxsize=4)
def _configured(config):
    # Keep one choice for the process lifetime, including during background jobs.
    entries = _read(config)
    if entries or os.name != "nt":
        return entries
    try:
        import msvcrt
        config.parent.mkdir(parents=True, exist_ok=True)
        with (config.parent / "storage-home.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            entries = _read(config)
            if not entries:
                candidate = _windows_home()
                if candidate:
                    entries = (set_home(candidate),)
    except (OSError, subprocess.SubprocessError):
        # C-only, locked-down and read-only hosts retain the user cache.
        return _read(config)
    return entries


def homes():
    if os.environ.get("TABBENCH_HOME"):
        return (_absolute(os.environ["TABBENCH_HOME"]),)
    # A model cache override deliberately isolates tests and private installs.
    if os.environ.get("TABBENCHR_CACHE_DIR"):
        return ()
    return _configured(preference_file())


def storage_home():
    paths = homes()
    return paths[0] if paths else None


def model_cache(override=None):
    override = override or os.getenv("TABBENCHR_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    base = storage_home()
    return base / "models" if base else default_cache()


def read_roots(primary):
    """Only the first root accepts new files. An explicit model cache is isolated."""
    primary = Path(primary)
    if os.getenv("TABBENCHR_CACHE_DIR") or primary.name != "models":
        return (primary,)
    paths = homes()
    if not paths or primary != paths[0] / "models" or os.environ.get("TABBENCH_HOME"):
        return (primary,)
    previous = [p / "models" for p in paths[1:]] + [default_cache()]
    return tuple(dict.fromkeys([primary, *(p for p in previous if p.is_dir())]))


def existing_file(path):
    for root in read_roots(path.parent.parent):
        candidate = root / path.parent.name / path.name
        if candidate.is_file():
            return candidate
    return path


def download_env(source):
    """Private subprocess settings. Never redirect other applications or HF credentials."""
    env = dict(source)
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    env.setdefault("UV_HTTP_TIMEOUT", "120")
    base = storage_home()
    if not base:
        return env
    tmp = base / "tmp"
    tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
    env.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    for key, folder in (("PIP_CACHE_DIR","pip"), ("UV_CACHE_DIR","uv"), ("TORCH_HOME","torch"),
                        ("HF_HUB_CACHE","huggingface/hub"), ("HF_XET_CACHE","huggingface/xet")):
        env.setdefault(key, str(base / "cache" / folder))
    return env


def configure_owned_process():
    # Only CLI/R bridge/launcher entry points call this, never a notebook import.
    if storage_home():
        env = download_env(os.environ)
        os.environ.update({k: v for k, v in env.items() if os.environ.get(k) != v})
        tempfile.tempdir = env["TEMP"]
