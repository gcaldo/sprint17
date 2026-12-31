"""Seam 1: preprocessed DataFrame after notebook section 2."""

import unittest

import pandas as pd

from notebook_loader import execute_notebook


CONVERTED_NUMERIC_COLUMNS = (
    "start_year",
    "runtime_minutes",
    "average_rating",
    "votes",
    "rating",
    "pos",
)


class PreprocessedFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = execute_notebook()["namespace"]["imdb_reviews"]

    def test_preprocessed_frame_converts_required_columns_to_numeric(self):
        for column in CONVERTED_NUMERIC_COLUMNS:
            self.assertTrue(
                pd.api.types.is_numeric_dtype(self.frame[column]),
                msg="%s is not numeric" % column,
            )

    def test_preprocessed_frame_keeps_missing_metadata_rows_without_imputing(self):
        missing = self.frame[
            self.frame["average_rating"].isna() & self.frame["votes"].isna()
        ]
        self.assertEqual(len(missing), 2)
        self.assertEqual(sorted(missing["idx"].tolist()), [3231, 3232])
        self.assertTrue(missing["average_rating"].isna().all())
        self.assertTrue(missing["votes"].isna().all())

    def test_preprocessed_frame_handles_runtime_sentinels_without_dropping_rows(self):
        self.assertEqual(len(self.frame), 47331)
        self.assertEqual(int(self.frame["runtime_minutes"].isna().sum()), 488)

    def test_preprocessed_frame_removes_only_identical_full_rows(self):
        self.assertEqual(len(self.frame), 47331)
        self.assertEqual(int(self.frame.duplicated().sum()), 0)

    def test_preprocessed_frame_does_not_alter_official_ds_part_split(self):
        split_counts = self.frame["ds_part"].value_counts().to_dict()
        self.assertEqual(set(split_counts), {"train", "test"})
        self.assertEqual(split_counts["train"], 23796)
        self.assertEqual(split_counts["test"], 23535)
