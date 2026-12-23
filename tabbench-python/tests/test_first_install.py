import inspect
import json
import os
import re
import tempfile
import unittest
from importlib.resources import files
from unittest.mock import patch

from tabcompass import model_library, run_benchmark
from tabcompass.catalog_adapters import OPTIONAL, PACKAGES, catalog_status, prepare_catalog_model


class FirstInstallTest(unittest.TestCase):
    def test_evaluation_defaults_match_the_workbench(self):
        app = files("tabcompass").joinpath("assets/app.js").read_text(encoding="utf-8")
        selected = json.loads(re.search(r"const defaultModels = (\[.*?\]);", app)[1])
        self.assertEqual(selected, ["linear", "tree", "knn"])
        self.assertEqual(tuple(selected), inspect.signature(run_benchmark).parameters["models"].default)

    def test_optional_checkpoints_have_task_specific_pinned_links(self):
        records = {m["workbench_id"]: m for m in model_library() if m["category"] == "foundation"}
        self.assertEqual(len(records), 19)
        self.assertFalse(any(row["weights_bundled"] for row in records.values()))
        with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, TABBENCHR_CACHE_DIR=cache):
            for model in ("firepfn", "kumo_medium", "kumo_large", "tabsil_1_5", "causilo_1_5",
                          "lightpfn_2", "tabpfn_3_5_fast"):
                self.assertIn(OPTIONAL[model], PACKAGES)
                self.assertFalse(records[model]["weights_bundled"])
                for task in records[model]["tasks"]:
                    status = catalog_status(model, task, "cpu")
                    self.assertFalse(status["ready"])
                    self.assertTrue(status["files"])
                    for resource in status["files"]:
                        self.assertGreater(resource["size"], 0)
                        if model in ("causilo_1_5", "tabpfn_3_5_fast"):
                            self.assertNotIn("url", resource)
                            self.assertIn("/tree/", status["publisher_page"])
                            continue
                        self.assertRegex(resource["url"], r"^https://huggingface.co/.+/resolve/[0-9a-f]{40}/")
            with patch("tabcompass.catalog_adapters._invoke") as install:
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    prepare_catalog_model("firepfn", "classification", "cpu")
                with self.assertRaisesRegex(ValueError, "Unsupported task"):
                    prepare_catalog_model("firepfn", "regression", "cpu")
                install.assert_not_called()
