"""Seam 1: preprocessed DataFrame after notebook section 3 (EDA)."""

import unittest

from notebook_loader import execute_notebook


class EdaFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = execute_notebook()["namespace"]["imdb_reviews"]

    def test_eda_frame_keeps_every_preprocessed_review_row(self):
        self.assertEqual(len(self.frame), 47331)

    def test_eda_frame_keeps_official_ds_part_split(self):
        split_counts = self.frame["ds_part"].value_counts().to_dict()
        self.assertEqual(set(split_counts), {"train", "test"})
        self.assertEqual(split_counts["train"], 23796)
        self.assertEqual(split_counts["test"], 23535)

    def test_eda_frame_keeps_missing_metadata_rows(self):
        missing = self.frame[
            self.frame["average_rating"].isna() & self.frame["votes"].isna()
        ]
        self.assertEqual(len(missing), 2)
        self.assertEqual(sorted(missing["idx"].tolist()), [3231, 3232])
        self.assertTrue(missing["average_rating"].isna().all())
        self.assertTrue(missing["votes"].isna().all())
