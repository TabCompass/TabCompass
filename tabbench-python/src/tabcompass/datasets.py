"""Local examples and downloadable resources in the TabCompass libraries."""
from importlib.resources import files
import json

import pandas as pd


def tab_datasets(include_external=False):
    """List bundled and cached datasets, or the full catalog. Never uses the network."""
    from ._dataset_cache import approved, cached
    with files("tabcompass").joinpath("data/catalog.csv").open("rb") as stream:
        catalog = pd.read_csv(stream)
    releases = [approved(row) for row in catalog.itertuples()]
    catalog["can_download"] = [bool(rec) for rec in releases]
    catalog["download_bytes"] = [rec[2] if rec else 0 for rec in releases]
    catalog["doi"] = [rec[4] if rec else "" for rec in releases]
    catalog["cached"] = [cached(key, rec) for key, rec in zip(catalog.id, releases)]
    catalog["available"] = catalog.access.eq("bundled") | catalog.cached
    catalog["download"] = [rec[1] if rec else (row.download if row.access=="bundled" else "")
                           for row, rec in zip(catalog.itertuples(), releases)]
    return catalog if include_external else catalog[catalog.available].reset_index(drop=True)


def model_library():
    """Return the curated model directory with sources and matching workbench IDs."""
    return json.loads(files("tabcompass").joinpath("data/model_library.json").read_text(encoding="utf-8"))


def _entry(dataset_id):
    found = tab_datasets(include_external=True)
    if not isinstance(dataset_id, str) or dataset_id not in found.id.values:
        raise ValueError("Unknown dataset ID.")
    return next(row for row in found.itertuples() if row.id == dataset_id)


def download_dataset(dataset_id):
    """Cache an approved publisher file by ID. Return True when ready, including cache hits."""
    from ._dataset_cache import manage
    return manage(_entry(dataset_id))


def remove_dataset(dataset_id):
    """Delete only an intact copy managed by TabCompass. Never touch uploaded files."""
    from ._dataset_cache import manage
    manage(_entry(dataset_id), remove=True)


def tab_dataset(dataset_id, *, sample_rows=None, sample_seed=42):
    """Read a local bundled or explicitly downloaded dataset. Never triggers a download."""
    row = _entry(dataset_id)
    if row.access == "bundled":
        with files("tabcompass").joinpath(f"data/{dataset_id}.csv").open("rb") as stream:
            if sample_rows is not None:
                from ._tables import read_stream
                return read_stream(stream, "data.csv", sample_rows=sample_rows, sample_seed=sample_seed)[0]
            return pd.read_csv(stream)
    from ._dataset_cache import load
    return load(row, sample_rows, sample_seed)
