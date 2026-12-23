"""Inventory and removal of resources managed by TabBench.

All paths originate in the package registry. Never delete paths supplied
by an HTTP client, a model receipt, a system Python or a user upload.
"""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from . import _runtime, _shared_deps as shared, platform_support as platform
from ._catalog_assets import MICROSOFT
from ._foundation_weights import CHECKPOINTS, DPT_CHECKPOINT
from ._model_lock import ModelBusy, model_access
from ._storage_home import read_roots
from .catalog_adapters import GROUPS
from .kumo import FILES

DEVICES = ("cpu", "cuda")
TASKS = ("classification", "regression")


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 1024)


def _exists(root, path):
    # No .resolve() on an untrusted child: a symlink could point outside.
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return False
        if _linked(info) or (stat.S_ISDIR(info.st_mode) and os.path.ismount(current)):
            raise ValueError("Linked directories or mount points cannot be managed here: " + current.name)
    return True


def _measure(path, *, fingerprint=False):
    """Bounded memory traversal; never follow links, including NTFS junctions."""
    digest = hashlib.sha256()
    size = 0
    files = 0
    def visit(p, info):
        nonlocal size, files
        if _linked(info):
            # Standard POSIX virtual environments contain interpreter symlinks.
            # rmtree unlinks those entries without visiting their destinations.
            if os.name != "nt" and (p == path / "lib64" or
                                     (p.parent == path / "bin" and p.name.startswith("python"))):
                return
            raise ValueError("Refusing to remove linked content in " + path.name)
        if fingerprint:
            # A directory's cached NTFS timestamp can lag a closed file by
            # one scan. Hash the tree structure and actual file metadata.
            metadata = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) if stat.S_ISREG(info.st_mode) else ()
            digest.update(repr((str(p.relative_to(path)), metadata)).encode("utf-8"))
        if stat.S_ISDIR(info.st_mode):
            if os.name != "nt" and p != path and p.is_mount():
                raise ValueError("Refusing to cross a mounted directory.")
            with os.scandir(p) as entries:
                items = sorted(entries, key=lambda f: f.name) if fingerprint else entries
                for child in items:
                    visit(Path(child.path), child.stat(follow_symlinks=False))
        elif stat.S_ISREG(info.st_mode):
            files += 1
            if info.st_nlink <= 1:
                size += info.st_size
        else:
            raise ValueError("Unexpected item in the model cache.")
    visit(path, path.lstat())
    return size, files, digest.hexdigest()


def _managed_env(root, prefix):
    if not _exists(root, prefix) or not _exists(root, prefix / "pyvenv.cfg"):
        return False
    if not (prefix / "pyvenv.cfg").is_file():
        return False
    if not _exists(root, prefix / ("Scripts" if os.name == "nt" else "bin")):
        return False
    if not _exists(root, shared.site(prefix)):
        return False
    for protected in (sys.prefix, sys.base_prefix, Path.home(), Path.cwd(), Path(__file__).parent):
        if Path(protected).resolve().is_relative_to(prefix.resolve()):
            raise ValueError("The running environment or working directory cannot be removed.")
    return True


class _Inventory:
    def __init__(self, root):
        self.root = root
        self.own = defaultdict(set)
        self.users = defaultdict(set)
        self.layers = defaultdict(set)
        self.external_users = defaultdict(set)
        self.locks = defaultdict(set)
        self.kind = {}
        self.measurements = {}
        self._collect()

    def add(self, key, path, kind="model"):
        if _exists(self.root, path):
            self.kind[key] = kind
            self.own[key].add(path)

    def environment(self, prefix, owners, fallback, lock):
        if not _managed_env(self.root, prefix):
            return
        if not owners:
            owners = {fallback}
            self.kind[fallback] = "runtime"
        for key in owners:
            self.kind.setdefault(key, "model")
            self.locks[key].add(lock)
        self.users[prefix].update(owners)
        file = shared.site(prefix) / shared.FILE
        if _exists(self.root, file):
            for layer in shared.layer_dirs(prefix, self.root):
                if _exists(self.root, layer) and shared.ready(layer):
                    self.layers[layer].add(prefix)

    def _collect(self):
        root = self.root
        for key, directory, specs in (
            ("tabicl", "weights", CHECKPOINTS.values()),
            ("tabdpt", "weights", (DPT_CHECKPOINT,)),
            ("kumo", "kumo-small", FILES.values()),
        ):
            for name, *_ in specs:
                self.add(key, root / directory / name)
            self.locks[key].add(root)
        for device in DEVICES:
            prefix = _runtime._python(root, device).parent.parent
            key = "runtime-" + device
            self.environment(prefix, set(), key, root)
            original = _runtime._python(root, device, recovery=False).parent.parent
            if prefix != original:
                self.environment(original, set(), key + "-previous", root)
            if key in self.kind:
                for name in ("ready-2.2.1" if device == "cpu" else "ready-tabicl-2.2.1-cuda",
                             f"ready-tabdpt-1.3.2-{device}"):
                    self.add(key, root / name, "runtime")

            # Count each private backend, including repair environments, before
            # identifying unreferenced shared layers. A Kumo receipt can borrow
            # the Small backend even if its own weights live in another cache.
            for family in _runtime.BACKENDS:
                for repair in (False, True):
                    exe = _runtime._python(root, device, model=family, recovery=repair)
                    prefix = exe.parent.parent
                    self.environment(prefix, {family}, family, root)
                    if family == "kumo" and prefix in self.users:
                        for base in read_roots(_runtime.cache_root()):
                            for key in GROUPS["kumo"]:
                                for task in TASKS:
                                    receipt = base / "catalog-v1/verified" / key / f"{task}-{device}.json"
                                    try:
                                        if json.loads(receipt.read_text("utf-8")).get("borrowed") == str(exe):
                                            self.external_users[prefix].add(key)
                                    except (OSError, ValueError, AttributeError):
                                        pass

        for key in platform.OPTIONAL_CPU_MODELS:
            prefix = platform._private_python(key, root).parent.parent
            self.environment(prefix, {key}, key, prefix.parent / (key + "-setup"))

        catalog = root / "catalog-v1"
        for group, members in GROUPS.items():
            for key in members:
                self.add(key, catalog / "weights" / key)
            for device in DEVICES:
                stem = group + "-" + device
                prefix = catalog / "envs" / stem
                lock = prefix.parent / (stem + "-setup")
                owners = set()
                for key in members:
                    self.locks[key].add(lock)
                    for task in TASKS:
                        receipt = catalog / "verified" / key / f"{task}-{device}.json"
                        if _exists(root, receipt):
                            self.add(key, receipt)
                            owners.add(key)
                    for name in MICROSOFT.get(key, ()):
                        checkpoint = shared.site(prefix) / "ticl" / "models_diff" / name
                        if _exists(root, checkpoint):
                            self.add(key, checkpoint)
                            owners.add(key)
                # A failed setup can leave an environment without receipts.
                # Count the runtime once and expose it separately for cleanup.
                self.environment(prefix, owners, "runtime-" + stem, lock)
                # New receipts can reuse a previous root's runtime read-only.
                # Only compare paths derived from the registry, never follow a receipt.
                primary = _runtime.cache_root()
                if root != primary and prefix in self.users:
                    exe = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                    for base in read_roots(primary):
                        if base == root:
                            continue
                        for key in members:
                            for task in TASKS:
                                source = base / "catalog-v1/verified" / key / f"{task}-{device}.json"
                                try:
                                    if json.loads(source.read_text("utf-8")).get("borrowed") == str(exe):
                                        self.external_users[prefix].add(key)
                                except (OSError, ValueError, AttributeError):
                                    pass

        base = shared.pool(root)
        if _exists(root, base):
            for layer in base.iterdir():
                if (shared.valid_id(layer.name) and _exists(root, layer) and
                        shared.ready(layer) and layer not in self.layers):
                    self.add("unused-" + layer.name, layer, "unused")

    def _targets(self, key):
        if key not in self.kind:
            raise ValueError("No removable TabBench files for this entry.")
        paths = set(self.own[key])
        kept = set()
        peers = set()
        for prefix, users in self.users.items():
            if key not in users:
                continue
            if users == {key} and not self.external_users[prefix]:
                paths.add(prefix)
            else:
                kept.add(prefix)
                peers.update(users - {key})
                peers.update(self.external_users[prefix])
        for layer, folders in self.layers.items():
            if not any(key in self.users[p] for p in folders):
                continue
            if folders <= paths:
                paths.add(layer)
            else:
                kept.add(layer)
                for prefix in folders:
                    peers.update(self.users[prefix] - {key})
        # Some legacy Microsoft checkpoints reside inside their environment.
        paths = {p for p in paths if not any(parent in paths for parent in p.parents)}
        return paths, kept, peers

    def plan(self, key, *, fingerprint=False):
        paths, kept, peers = self._targets(key)
        size = count = 0
        items = []
        for path in sorted(paths):
            if fingerprint or path not in self.measurements:
                self.measurements[path] = _measure(path, fingerprint=fingerprint)
            length, n, checksum = self.measurements[path]
            size += length
            count += n
            items.append((path.relative_to(self.root).as_posix(), checksum))
        retained = []
        if key in ("tabicl", "tabdpt", "kumo", "kumo_medium", "kumo_large"):
            retained = ["runtime-" + d for d in DEVICES if "runtime-" + d in self.kind]
        result = dict(id=key, kind=self.kind[key], bytes=size, files=count,
                      shared=sorted(peers), retained=len(kept), runtimes=retained)
        if fingerprint:
            state = [str(self.root), result, items]
            result["token"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
            result["paths"] = [p for p, _ in items]
        return result, sorted(paths)

    def report(self):
        rows = [self.plan(key)[0] for key in sorted(self.kind)]
        paths = set(self.users) | set(self.layers)
        for group in self.own.values():
            paths.update(group)
        total = 0
        for path in paths:
            if any(parent in paths for parent in path.parents):
                continue
            if path not in self.measurements:
                self.measurements[path] = _measure(path)
            total += self.measurements[path][0]
        shared_files = {path for path, users in self.users.items() if len(users) > 1 or self.external_users[path]}
        shared_files.update(layer for layer, folders in self.layers.items()
                            if len(folders) > 1 or any(p in shared_files for p in folders))
        return dict(cache=str(self.root), bytes=total, models=rows,
                    shared_bytes=sum(self.measurements[p][0] for p in shared_files))


def removable_models():
    """Index removable entries without walking environments or hashing weights."""
    root = _runtime.cache_root()
    entries = []
    for folder in read_roots(root):
        if not folder.is_dir():
            continue
        with model_access(folder):
            inventory = _Inventory(folder)
            entries.extend(_tag(folder, root) + key for key, kind in inventory.kind.items()
                           if kind == "model" and inventory._targets(key)[0])
    return entries


def model_storage():
    """Report managed local files only. Sizes are estimates, not free-space guarantees."""
    root = _runtime.cache_root()
    report = dict(cache=str(root), bytes=0, shared_bytes=0, models=[], locations=[])
    for folder in read_roots(root):
        tag = _tag(folder, root)
        if not folder.is_dir():
            continue
        with model_access(folder):
            data = _Inventory(folder).report()
        for k in ("bytes", "shared_bytes"):
            report[k] += data[k]
        report["locations"].append(dict(cache=str(folder), bytes=data["bytes"], previous=bool(tag)))
        for row in data["models"]:
            row.update(id=tag + row["id"], cache=str(folder), previous=bool(tag))
            report["models"].append(row)
    return report


def _tag(folder, primary):
    # IDs refer only to locations found by the server. A stale UI cannot
    # select a different directory when a drive disappears.
    return "" if folder == primary else "old-" + hashlib.sha256(str(folder).encode()).hexdigest()[:12] + ":"


def _location(key):
    primary = _runtime.cache_root()
    if ":" not in key:
        return primary, key
    prefix, name = key.split(":", 1)
    for folder in read_roots(primary)[1:]:
        if _tag(folder, primary) == prefix + ":":
            return folder, name
    raise ValueError("Unknown storage location. Refresh the local list.")


def removal_plan(key):
    root, entry = _location(key)
    if not root.is_dir():
        raise ValueError("No models have been installed here.")
    with model_access(root):
        plan = _Inventory(root).plan(entry, fingerprint=True)[0]
        return dict(plan, id=key, cache=str(root))


def _check_active(paths):
    # Protect older clients that do not know about the shared/exclusive lock.
    import psutil
    folders = [os.path.normcase(str(path)) for path in paths]
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        info = proc.info
        if info["pid"] == os.getpid():
            continue
        cmd = info.get("cmdline") or []
        candidates = [info.get("exe"), *cmd[:2]]
        for item in candidates:
            if item and os.path.isabs(item):
                item = os.path.normcase(os.path.abspath(item))
                if any(item == folder or item.startswith(folder + os.sep) for folder in folders):
                    raise ModelBusy("Close the active model process before removing its files.")


def remove_model(key, token):
    """Require a fresh plan. Detach whole items first and roll back rename failures."""
    if not isinstance(token, str) or not token:
        raise ValueError("Preview the files and confirm removal first.")
    requested = key
    root, key = _location(requested)
    with model_access(root, exclusive=True), ExitStack() as locks:
        inventory = _Inventory(root)
        for path in sorted(inventory.locks[key]):
            if path.is_dir():
                locks.enter_context(_runtime.setup_lock(path))
        result, paths = inventory.plan(key, fingerprint=True)
        if result["token"] != token:
            raise ValueError("Local files changed. Review a fresh removal estimate.")
        _check_active(paths)
        stage = Path(tempfile.mkdtemp(prefix=".removing-", dir=root))
        moved = []
        try:
            for pos, path in enumerate(paths):
                if not _exists(root, path):
                    raise ValueError("Model files changed during removal.")
                dst = stage / str(pos)
                path.rename(dst)
                moved.append((path, dst))
        except BaseException:
            for original, saved in reversed(moved):
                saved.rename(original)
            stage.rmdir()
            raise
        try:
            shutil.rmtree(stage)
        except OSError as exc:
            raise RuntimeError(f"Some files are still in use. Check {stage}.") from exc
        finally:
            _runtime._probe.cache_clear()
            platform._probe.cache_clear()
        return dict(result, id=requested, cache=str(root))
