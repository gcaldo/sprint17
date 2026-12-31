"""Seam 2: executed sprint17_sentiment.ipynb preprocessing section."""

import unittest

from notebook_loader import cell_source, execute_notebook


def code_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )


class NotebookPreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_reports_identical_full_row_count(self):
        self.assertIn("Identical full-row duplicates removed: 0", self.outputs)
        self.assertIn("drop_duplicates", self.source)

    def test_executed_notebook_reports_missing_metadata_rows(self):
        lowered = self.outputs.lower()
        self.assertIn("missing", lowered)
        self.assertIn("average_rating", lowered)
        self.assertIn("votes", lowered)
        self.assertIn("Rows with missing average_rating and votes: 2", self.outputs)

    def test_executed_notebook_shows_box_plots_for_average_rating_and_rating(self):
        source = self.source.lower()
        self.assertIn("boxplot", source)
        self.assertTrue("matplotlib" in source or "seaborn" in source)
        self.assertIn("average_rating", source)
        self.assertIn("rating", source)
        pyplot = self.namespace.get("plt") or self.namespace.get("pyplot")
        self.assertIsNotNone(pyplot)
        self.assertGreaterEqual(len(pyplot.get_fignums()), 1)

    def test_executed_notebook_reports_percentile_and_iqr_outliers(self):
        self.assertIn("start_year", self.outputs)
        self.assertIn("1st and 99th percentile", self.outputs)
        self.assertIn("start_year outliers: 867", self.outputs)
        self.assertIn("votes outliers: 931", self.outputs)
        self.assertIn("review length outliers: 941", self.outputs)
        self.assertIn("IQR", self.outputs)
        self.assertIn("runtime_minutes outliers: 5337", self.outputs)
        lowered = self.outputs.lower()
        self.assertIn("extreme", lowered)

    def test_executed_notebook_does_not_remove_or_modify_outlier_rows(self):
        frame = self.namespace["imdb_reviews"]
        self.assertEqual(len(frame), 47331)
        missing = frame[frame["average_rating"].isna() & frame["votes"].isna()]
        self.assertEqual(len(missing), 2)
