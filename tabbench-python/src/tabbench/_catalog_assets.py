"""Materialize catalog assets in a user cache, outside the distribution."""
import base64
import hashlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

if __package__:
    from ._setup_progress import hub_download
else:
    from _setup_progress import hub_download


AZURE = "https://amuellermothernet.blob.core.windows.net/models/"
MICROSOFT = {
    "mothernet": ["mn_Dclass_average_03_25_2024_17_14_32_epoch_3970.cpkt"],
    "tabflex": [
        "ssm_tabpfn_b4_maxnumclasses100_modellinear_attention_numfeatures1000_n1024_validdatanew_warm_08_23_2024_19_25_40_epoch_3140.cpkt",
        "ssm_tabpfn_b4_largedatasetTrue_modellinear_attention_nsamples50000_08_01_2024_22_05_50_epoch_110.cpkt",
        "ssm_tabpfn_modellinear_attention_08_28_2024_19_00_44_epoch_3110.cpkt",
    ],
}
FOREST_FILES = {
    "embedding.py": "ba444584108a164f0e8d1fa63cd93f85ddec48056cfafefe6729ff99064037e0",
    "foundation_transformer.py": "e932c17122ad11d5a7d8cccda9cf65867cbf25671a8f350a41ac2eab53498855",
}
SAINT_FILES = {
    "model.py": "c13c8c2c031984f676ccf45bbc78d1f3ffe40c5a0d563acd8cc19f485127de8b",
    "pretrainmodel.py": "9901442fff7371c5fe551ba3e551c0aaa411309ce06decd535bb2d6ef5c5d3c0",
}


def open_release(url, timeout):
    for attempt in range(3):
        try:
            return urlopen(url, timeout=timeout)
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500):
                raise
            time.sleep(1 + attempt)


def digest(path, algorithm, prefix=b""):
    h = hashlib.new(algorithm, prefix)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    if len(spec["digest"]) == 64:
        return digest(path, "sha256") == spec["digest"]
    header = ("blob %d" % spec["size"]).encode() + bytes(1)
    return digest(path, "sha1", header) == spec["digest"]


def local_file(local, name, single):
    if local is None:
        return None
    if local.is_file():
        if single:
            return local
        local = local.parent
    for path in (local / name, local / Path(name).name):
        if path.is_file():
            return path
    raise ValueError("Missing official file: " + name)


def copy_checked(dest, source, check):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with source, path.open("wb") as out:
            shutil.copyfileobj(source, out, 2**20)
        if not check(path):
            raise ValueError("File differs from the official release: " + dest.name)
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)


def microsoft(model, local):
    root = Path(importlib.util.find_spec("ticl").origin).parent / "models_diff"
    paths, restricted_load = [], False
    for name in MICROSOFT[model]:
        dest, url = root / name, AZURE + name
        source = local_file(local, name, len(MICROSOFT[model]) == 1)
        if source is None:
            raise ValueError("Select all publisher-approved files before importing.")
        try:
            with urlopen(Request(url, method="HEAD"), timeout=30) as response:
                size = int(response.headers["Content-Length"])
                md5 = response.headers.get("Content-MD5")
        except (URLError, TimeoutError) as exc:
            if source is None:
                raise ValueError("Could not reach the publisher. Download and select the official checkpoint: " + url) from exc
            size, md5 = None, None
        if source and not md5:
            # Do not fetch a second copy when the user selected a checkpoint.
            import torch
            def safe_checkpoint(p):
                if size is not None and p.stat().st_size != size:
                    return False
                state = torch.load(p, map_location="cpu", weights_only=True)
                return isinstance(state, (dict, tuple, list)) and bool(state)
            copy_checked(dest, source.open("rb"), safe_checkpoint)
            restricted_load = True
            paths.append(dest)
            continue
        if md5:
            expected = base64.b64decode(md5).hex()
            def check(p):
                return p.stat().st_size == size and digest(p, "md5") == expected
            copy_checked(dest, source.open("rb"), check)
        paths.append(dest)
    return paths, restricted_load


def prepare_encoder(hub, repo, revision):
    """Only fetch the named encoder files, never the imported model itself."""
    if (repo, revision) not in {
        ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),  # Apache-2.0
        ("intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52"),  # MIT
    }:
        raise ValueError("Text encoder revision not approved for automatic download.")
    directory = hub / ("models--" + repo.replace("/", "--"))
    assets = []
    for name in ("config.json", "model.safetensors", "tokenizer_config.json",
                 "tokenizer.json", "special_tokens_map.json", "vocab.txt"):
        path = hub_download(repo_id=repo, filename=name, revision=revision, cache_dir=str(hub))
        assets.append(Path(path))
    refs = directory / "refs"
    refs.mkdir(exist_ok=True, parents=True)
    (refs / "main").write_text(revision, encoding="ascii")
    return assets


def prepare_assets(job):
    if __package__:
        from .model_access import ENCODERS, approved_checkpoint
    else:
        from model_access import ENCODERS, approved_checkpoint
    model, manifest = job["model"], job["manifest"]
    store = Path(job["store"])
    local = Path(job["local"]) if job.get("local") else None
    paths, assets = [], {}
    if manifest and "repo" in manifest:
        # The two TabSTAR heads use the same external text encoder and tokenizer.
        hub = (store.parent / "classification" if model == "tabstar_v1_1" else store) / "hub"
        repo = hub / ("models--" + manifest["repo"].replace("/", "--"))
        root = repo / "snapshots" / manifest["revision"]
        for spec in manifest["files"]:
            name = spec["name"]
            dest = root / name
            source = local_file(local, name, len(manifest["files"]) == 1)
            if source is None and name in job.get("cached", {}):
                source = Path(job["cached"][name])
            previous = store / "hub" / dest.relative_to(hub)
            if source is None and previous != dest and valid(previous, spec):
                source = previous
            if source and not valid(source, spec):
                raise ValueError("File differs from the official release: " + name)
            if not valid(dest, spec):
                if source is None:
                    if not approved_checkpoint(model, manifest["repo"], manifest["revision"]):
                        raise ValueError("Confirm publisher permission and import the approved files.")
                    from huggingface_hub.errors import GatedRepoError
                    try:
                        hub_download(manifest["repo"], name, revision=manifest["revision"], local_dir=root)
                    except GatedRepoError as exc:
                        raise ValueError("Request access at https://huggingface.co/" + manifest["repo"] +
                                         " and select the downloaded files or folder.") from exc
                    if not valid(dest, spec):
                        raise ValueError("Downloaded file differs from the pinned official release: " + name)
                else:
                    copy_checked(dest, source.open("rb"), lambda p: valid(p, spec))
            paths.append(dest)
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs/main").write_text(manifest["revision"], encoding="ascii")
        assets.update(root=str(root), hub=str(hub), repo=manifest["repo"], file=str(paths[0]))
        if model in ENCODERS:
            paths.extend(prepare_encoder(hub, *ENCODERS[model]))
    if model == "tabforestpfn":
        spec = manifest["files"][0]
        dest = store / spec["name"]
        manual = local_file(local, spec["name"], single=True)
        if manual is None and spec["name"] in job.get("cached", {}):
            manual = Path(job["cached"][spec["name"]])
        if manual and not valid(manual, spec):
            raise ValueError("File mismatch. Only the locally authorized release matching the displayed SHA-256 is accepted.")
        if not valid(dest, spec):
            if manual is None:
                raise ValueError("Select the official file after confirming the checkpoint terms.")
            copy_checked(dest, manual.open("rb"), lambda p: valid(p, spec))
        paths.append(dest)
        assets["file"] = str(dest)
    mitra_regression = model == "mitra_v2" and job["task"] == "regression"
    if model in ("saint", "tabforestpfn") or mitra_regression:
        if model == "saint":
            base = "https://raw.githubusercontent.com/somepago/saint/e288e84c77a54cfd2ffb55a53678fb7cbbb16630/models/"
            folder, specs = "saint_upstream", SAINT_FILES
        elif mitra_regression:
            folder, specs = "mitra_upstream", {"patches.py": "863d41d1a8f5b93a57b219303b0ca54ef3ff698be15bb7f85dccb47fcbeeedfb"}
        else:
            base = "https://raw.githubusercontent.com/FelixdenBreejen/TabForestPFN/53114795d3c96f87348a7ccbb675665e9d3e5243/tabularbench/models/foundation/"
            folder, specs = "tabularbench/models/foundation", FOREST_FILES
        for name, expected in specs.items():
            path = store / "implementation" / folder / name
            if not path.is_file() or digest(path, "sha256") != expected:
                if mitra_regression:
                    helper = hub_download("autogluon/mitra-finetune", "src/mitra_finetune/" + name,
                                             revision="b4701e8148dc33b00ed15d7086ff59816957cde4")
                    source = Path(helper).open("rb")
                else:
                    source = open_release(base + name, timeout=60)
                copy_checked(path, source, lambda p: digest(p, "sha256") == expected)
            paths.append(path)
        assets["implementation"] = str(store / "implementation")
    if model in MICROSOFT:
        paths, assets["restricted_load"] = microsoft(model, local)
        assets["file"] = str(paths[0])
    return {"assets": assets, "checked": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]}
