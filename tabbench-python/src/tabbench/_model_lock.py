"""Protect models from removal while R, Python or a web job is using them."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import inspect
import os
from pathlib import Path
import secrets
import threading


class ModelBusy(RuntimeError):
    pass


@contextmanager
def model_access(cache, *, exclusive=False):
    """Process-wide readers and a single writer, released by the OS on exit.

    On Windows a reader owns one byte. A writer must lock the entire range.
    This also handles simultaneous threads and nested public API calls.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".model-access.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                for attempt in range(16):
                    handle.seek(0 if exclusive else secrets.randbelow(65536))
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 65536 if exclusive else 1)
                        break
                    except OSError:
                        if exclusive or attempt == 15:
                            raise
            else:
                import fcntl
                mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        except OSError as err:
            raise ModelBusy("Models are in use. Wait for installations, runs and removals to finish.") from err
        yield


_local = threading.local()


def using_models(function):
    """Lock for the entire public operation, including gaps between folds."""
    signature = inspect.signature(function)
    explicit = "cache_dir" in signature.parameters
    @wraps(function)
    def guarded(*args, **kwargs):
        from ._runtime import cache_root
        override = signature.bind(*args, **kwargs).arguments.get("cache_dir") if explicit else None
        root = cache_root(override)
        previous = getattr(_local, "root", None)
        if previous == root:
            return function(*args, **kwargs)
        # Pure built-in runs with no cache should also work in read-only homes.
        from ._storage_home import read_roots
        installing = function.__name__ == "_install" or function.__name__.startswith("prepare")
        with ExitStack() as stack:
            for folder in read_roots(root):
                if folder.exists() or (installing and folder == root):
                    stack.enter_context(model_access(folder))
            _local.root = root
            try:
                return function(*args, **kwargs)
            finally:
                _local.root = previous
    return guarded
