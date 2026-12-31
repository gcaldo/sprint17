"""Seam 1: load_imdb_data(path) -> DataFrame."""

import unittest

import pandas as pd

from notebook_loader import load_imdb_data_from_notebook


class LoadImdbDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = staticmethod(load_imdb_data_from_notebook())
        cls.reviews = cls.loader()

    def test_load_imdb_data_returns_required_modeling_columns(self):
        self.assertIsInstance(self.reviews, pd.DataFrame)
        for column in ("review", "pos", "ds_part"):
            self.assertIn(column, self.reviews.columns)

    def test_load_imdb_data_keeps_every_official_review_row(self):
        self.assertEqual(len(self.reviews), 47331)

    def test_load_imdb_data_preserves_official_train_test_split(self):
        split_counts = self.reviews["ds_part"].value_counts().to_dict()
        self.assertEqual(set(split_counts), {"train", "test"})
        self.assertEqual(split_counts["train"], 23796)
        self.assertEqual(split_counts["test"], 23535)

    def test_load_imdb_data_keeps_every_column_present_in_the_file(self):
        expected_columns = [
            "tconst",
            "title_type",
            "primary_title",
            "original_title",
            "start_year",
            "end_year",
            "runtime_minutes",
            "is_adult",
            "genres",
            "average_rating",
            "votes",
            "review",
            "rating",
            "sp",
            "pos",
            "ds_part",
            "idx",
        ]
        self.assertEqual(list(self.reviews.columns), expected_columns)

    def test_load_imdb_data_default_path_reads_the_official_tsv(self):
        default_reviews = self.loader()
        explicit_reviews = self.loader("datasets/imdb_reviews.tsv")

        self.assertEqual(len(default_reviews), 47331)
        self.assertEqual(
            default_reviews["idx"].tolist(),
            explicit_reviews["idx"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
