"""Look up only known publisher files. Never search arbitrary user directories."""
from functools import lru_cache
import os
from pathlib import Path

from ._catalog_assets import valid
from ._storage_home import model_cache, read_roots


def _hubs(roots):
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            yield Path(os.environ[name]).expanduser()
    if os.environ.get("HF_HOME"):
        yield Path(os.environ["HF_HOME"]).expanduser() / "hub"
    for root in roots:
        if root.name == "models":
            yield root.parent / "cache/huggingface/hub"
    if not os.getenv("TABBENCHR_CACHE_DIR") and not os.getenv("TABBENCH_HOME"):
        yield Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface/hub"
        yield Path.home() / ".cache/huggingface/hub"


def _snapshots(hub, repo, revision, filename, digest):
    base = hub / ("models--" + repo.replace("/", "--"))
    yield base / "snapshots" / revision / filename
    yield base / "blobs" / digest
    # An identical, pinned object can also be cached under another revision.
    snapshots = base / "snapshots"
    try:
        if snapshots.is_dir():
            for other in snapshots.iterdir():
                if other.name != revision:
                    yield other / filename
    except OSError:
        return


@lru_cache(maxsize=512)
def _verified(path, size, digest, identity):
    # Cache previews by file identity. Setup still verifies the bytes before use.
    # Some filesystems reuse a timestamp when a failed download is replaced
    # immediately. Never cache a failed integrity check.
    if not valid(path, dict(size=size, digest=digest)):
        raise ValueError("Cached file did not match the pinned digest")
    return True


def _match(paths, spec):
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        try:
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
            if stat.st_size != spec["size"]:
                continue
            if stat.st_size < 65536:
                if valid(path, spec):
                    return path
            elif _verified(path, stat.st_size, spec["digest"], identity):
                return path
        except (OSError, ValueError):
            continue


def cached_files(model, task):
    """Return verified files keyed by full manifest names, never by basename."""
    from .catalog_adapters import _weights, _weight_store
    roots = read_roots(model_cache())
    manifest = _weights().get(model, {}).get(task, {})
    builtin = model in {"tabicl", "tabdpt", "kumo"}
    if builtin:
        from .foundation import official_file
        from ._foundation_weights import packaged_weight
        file = official_file(model, task)
        repo, revision_path = file["url"].split("/resolve/", 1)
        revision, filename = revision_path.split("/", 1)
        manifest = dict(repo=repo.split("huggingface.co/")[-1], revision=revision, files=[file])

    def candidates(spec):
        name = spec["name"]
        if builtin:
            yield packaged_weight(model, name)
        for root in roots:
            if builtin:
                yield root / ("kumo-small" if model == "kumo" else "weights") / name
            else:
                store = _weight_store(root / "catalog-v1", model, task)
                if "repo" not in manifest:
                    yield store / name
                else:
                    if model == "tabstar_v1_1":
                        yield from _snapshots(store.parent / "classification/hub", manifest["repo"],
                                              manifest["revision"], name, spec["digest"])
                    yield from _snapshots(store / "hub", manifest["repo"], manifest["revision"],
                                          name, spec["digest"])
        if "repo" in manifest:
            for hub in dict.fromkeys(_hubs(roots)):
                yield from _snapshots(hub, manifest["repo"], manifest["revision"],
                                      filename if builtin else name, spec["digest"])

    return {spec["name"]: path for spec in manifest.get("files", [])
            if (path := _match(candidates(spec), spec)) is not None}
