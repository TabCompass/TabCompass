"""Checks for the compact column comparison and wide-table paths."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass.data_checks import compare_data, inspect_data


class DataChecksTest(unittest.TestCase):
    def test_matching_columns_include_text_copies_and_missing_values(self):
        frame = pd.DataFrame({
            "id": pd.Series([1, 2, 3], dtype="Int64"),
            "copy": ["1", " 2 ", "3"],
            "float": [1., 2., 3.],
            "x": [0., -0., np.nan],
            "string_x": ["0.0", "-0.0", "  "],
            "missing": pd.Series([None] * 3, dtype="Float64"),
            "empty": ["", " ", None],
        })
        rows = inspect_data(frame)["columns"]
        self.assertEqual([c["name"] for c in rows], frame.columns.tolist())
        self.assertTrue(rows[0]["possible_id"])
        self.assertEqual(rows[0]["same_as"], ["id", "copy"])
        self.assertEqual(rows[2]["same_as"], ["float"])
        self.assertEqual(rows[3]["same_as"], ["x", "string_x"])
        self.assertEqual(rows[3]["unique"], 2)
        self.assertEqual(rows[5]["same_as"], ["missing", "empty"])
        self.assertEqual((rows[5]["missing"], rows[5]["largest"]), (3, 0))

    def test_matching_probe_does_not_confirm_matching_columns(self):
        frame = pd.DataFrame({"x": np.arange(100), "y": np.arange(100), "z": np.arange(100)})
        frame.loc[[1, 2], "y"] = [2, 1]
        checks = inspect_data(frame)["columns"]
        self.assertEqual(checks[0]["same_as"], ["x", "z"])
        self.assertEqual(checks[1]["same_as"], ["y"])
        self.assertEqual(checks[2]["same_as"], ["x", "z"])

    def test_distinct_numeric_columns_do_not_need_full_column_hashes(self):
        frame = pd.DataFrame({f"v{i}": np.arange(10_000) + i for i in range(25)})
        with patch("tabcompass.data_checks.pd.util.hash_pandas_object",
                   side_effect=AssertionError("Unexpected full-column hash")):
            checks = inspect_data(frame)
        self.assertEqual(checks["duplicates"], 0)
        self.assertEqual(checks["columns"][0]["unique"], len(frame))

    def test_wide_table_duplicate_checks_use_all_columns(self):
        frame = pd.DataFrame({f"v{i}": np.arange(100) for i in range(12)})
        frame.iloc[1, :] = 0
        frame.iloc[2, :8] = 0
        self.assertEqual(inspect_data(frame)["duplicates"], 1)
        frame.iloc[:, :8] = 0
        self.assertEqual(inspect_data(frame)["duplicates"], 1)

    def test_train_test_normalization_preserves_values_and_overlap(self):
        train = pd.DataFrame({"x": [1., 3., np.inf], "region": ["a", "b", "c"]})
        test = pd.DataFrame({"x": ["1", "100", "invalid"], "region": ["a", "d", "c"]})
        result = compare_data(train, test, ["x", "region"])
        self.assertEqual(result["overlap"], 2)
        self.assertEqual([c["column"] for c in result["changes"]], ["x", "region"])
        self.assertEqual(result["changes"][0]["value"], 48.5)
        self.assertTrue(np.isinf(train.loc[2, "x"]))
        self.assertEqual(test.loc[2, "x"], "invalid")


if __name__ == "__main__":
    unittest.main()
