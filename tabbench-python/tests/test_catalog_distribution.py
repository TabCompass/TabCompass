import os
import unittest
from importlib.resources import files
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from tabcompass import model_library, tab_dataset, tab_datasets
from tabcompass.benchmark import MODEL_IDS
from tabcompass import _foundation_weights as weights, kumo


class CatalogDistributionTest(unittest.TestCase):
    def test_installed_resources_match_distribution_inventory(self):
        # A developer may already have downloaded additional catalog entries.
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=cache.name, TABBENCH_HOME="")
        env.start()
        self.addCleanup(env.stop)
        catalog = tab_datasets(include_external=True)
        self.assertTrue(catalog.id.is_unique)
        self.assertEqual(catalog.upstream_id.nunique(), 72)
        data = files("tabcompass").joinpath("data")
        bundled = set(catalog.loc[catalog.access.eq("bundled"), "id"])
        payloads = {p.name[:-4] for p in data.iterdir() if p.name.endswith(".csv") and p.name != "catalog.csv"}
        # A private checkout may still have the researcher's local CSV.
        if Path(str(data)).parent.parent.name == "src":
            payloads.discard("tree_cover")
        self.assertEqual(bundled, payloads)
        self.assertEqual(len(bundled), 10)
        self.assertEqual(catalog.access.eq("external").sum(), 63)
        self.assertEqual(set(tab_datasets().id), bundled)
        self.assertTrue(catalog.license_url.str.startswith("https://", na=False).all())
        for key in ("tree_cover","kyphosis","openml_40945","uci_360"):
            with self.assertRaisesRegex(ValueError, "Unknown dataset"):
                tab_dataset(key)
        with self.assertRaisesRegex(ValueError, "https://"):
            tab_dataset("uci_1")

    def test_model_directory_maps_only_existing_adapters(self):
        entries = model_library()
        self.assertEqual(len({m["id"] for m in entries}), 42)
        self.assertTrue(all(m["workbench_id"] in MODEL_IDS for m in entries))
        self.assertEqual(len({m["workbench_id"] for m in entries}), 42)
        self.assertTrue(all(m["source"].startswith("https://") for m in entries))
        self.assertFalse(any("license_tier" in m or "local_weights" in m for m in entries))
        self.assertEqual({m["category"] for m in entries}, {"foundation", "neural", "traditional"})

    def test_catalog_setup_requires_offline_verification(self):
        from tabcompass.catalog_adapters import catalog_status, prepare_catalog_model
        from tabcompass._catalog_assets import valid
        import hashlib
        with TemporaryDirectory() as folder, patch.dict("os.environ", {"TABBENCHR_CACHE_DIR": folder}):
            card = catalog_status("tabpfn_v2", "classification", "cpu")
            self.assertFalse(card["ready"])
            self.assertEqual(len(card["files"]), 1)
            self.assertNotIn("url", card["files"][0])
            self.assertIn("/tree/", card["publisher_page"])
            with self.assertRaises(FileNotFoundError):
                prepare_catalog_model("tabpfn_v2", "classification", "cpu", Path(folder) / "missing.ckpt")
            with self.assertRaisesRegex(ValueError, "Unsupported task"):
                prepare_catalog_model("lasso", "classification")
            path = Path(folder) / "model"
            path.write_bytes(b"abc")
            spec = dict(size=3, digest=hashlib.sha256(b"abc").hexdigest())
            self.assertTrue(valid(path, spec))
            path.write_bytes(b"abd")
            self.assertFalse(valid(path, spec))

    def test_light_release_is_offline_and_accepts_only_verified_local_files(self):
        from tabcompass import foundation
        with TemporaryDirectory() as folder, patch("urllib.request.urlopen", side_effect=AssertionError("Network access")):
            cache = Path(folder)
            # A developer may keep optional files in a source checkout.
            # Simulate the installed lightweight tree even in that case.
            no_weights = cache / "packaged"
            with patch.object(weights, "packaged_weight", side_effect=lambda m, n: no_weights / m / n):
                for task in ("classification", "regression"):
                    for model in ("tabicl", "tabdpt", "kumo"):
                        spec = foundation.official_file(model, task)
                        self.assertGreater(spec["size"], 0)
                        self.assertTrue(spec["url"].endswith("/" + spec["name"]))
                        self.assertRegex(spec["digest"], r"^[0-9a-f]{64}$")
                        state = foundation.foundation_status(task, cache, model=model, device="cpu")
                        self.assertFalse(state["ready"])
                        self.assertFalse(state["weights_ready"])
                        self.assertEqual(state["files"], [spec])
                self.assertEqual(list(cache.iterdir()), [])
                bad = cache / "wrong.safetensors"
                bad.write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError, "official release"):
                    foundation.prepare_from_file("tabdpt", "regression", "cpu", bad, cache)
                self.assertFalse((cache / "weights" / "tabdpt1_3.safetensors").exists())

    def test_private_developer_checkpoints_if_present(self):
        with TemporaryDirectory() as folder, patch("urllib.request.urlopen", side_effect=AssertionError("Network access")):
            cache = Path(folder)
            checked = set()
            for task in ("classification", "regression"):
                for model in ("tabicl", "tabdpt", "kumo"):
                    name, size, sha = kumo.FILES[task] if model == "kumo" else weights.checkpoint(model, task)[:3]
                    path = weights.packaged_weight(model, name)
                    if not path.is_file() or path in checked:
                        continue
                    found = kumo._weight(cache, task) if model == "kumo" else weights.download_weight(model, task, cache)
                    self.assertEqual(found, path)
                    self.assertEqual(path.stat().st_size, size)
                    self.assertEqual(weights.file_hash(path), sha)
                    checked.add(path)
            self.assertEqual(list(cache.iterdir()), [])
