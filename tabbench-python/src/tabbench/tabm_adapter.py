"""Prepare the published TabM library in the selected local tensor runtime."""

from ._model_lock import using_models
from ._runtime import BACKENDS, cache_root, prepare_isolated_runtime, resolve_runtime, setup_lock


def status(device="auto"):
    try:
        _, actual = resolve_runtime(device, model="tabm")
    except RuntimeError:
        return dict(ready=False, device=device)
    return dict(ready=True, device=actual)


def prepare(device="auto"):
    current = status(device)
    if current["ready"]:
        return current
    return _install(device)


@using_models
def _install(device):
    exe, actual = prepare_isolated_runtime(device, model="tabm")
    with setup_lock(cache_root(None)):
        from ._runtime import install_backend
        install_backend(exe, "tabm==" + BACKENDS["tabm"][1])
        from ._process import run_probe
        run_probe(exe, "from tabm import TabM", check=True)
    return status(actual)
