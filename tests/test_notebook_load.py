"""Seam 2: executed sprint17_sentiment.ipynb load section."""

import sys
import unittest

from notebook_loader import (
    NOTEBOOK_PATH,
    cell_source,
    execute_notebook,
)


def markdown_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    )


def code_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )


class NotebookLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)

    def test_notebook_exists_at_repository_root(self):
        self.assertTrue(NOTEBOOK_PATH.is_file())

    def test_executed_notebook_states_goal_and_dataset_source(self):
        text = self.markdown.lower()
        self.assertIn("film junky union", text)
        self.assertIn("automatic detection of negative movie reviews", text)
        self.assertIn("large movie review dataset", text)
        self.assertIn("maas", text)
        self.assertIn("acl 2011", text)
        self.assertIn("datasets/imdb_reviews.tsv", self.markdown)

    def test_executed_notebook_loads_official_tsv_and_inspects_the_frame(self):
        self.assertIn("datasets/imdb_reviews.tsv", self.source)
        self.assertIn("load_imdb_data", self.source)
        self.assertIn("(47331, 17)", self.outputs)
        self.assertIn("RangeIndex: 47331 entries", self.outputs)
        self.assertIn("review", self.outputs)
        self.assertIn("pos", self.outputs)
        self.assertIn("ds_part", self.outputs)

    def test_executed_notebook_reports_descriptive_statistics_for_numerical_columns(
        self,
    ):
        self.assertIn("describe(", self.source)
        self.assertIn("count", self.outputs)
        self.assertIn("mean", self.outputs)
        self.assertIn("std", self.outputs)

    def test_executed_notebook_keeps_official_ds_part_values(self):
        compact_outputs = self.outputs.replace(",", "")
        self.assertNotIn("train_test_split", self.source)
        self.assertIn("train", self.outputs)
        self.assertIn("test", self.outputs)
        self.assertIn("23796", compact_outputs)
        self.assertIn("23535", compact_outputs)

    def test_notebook_runs_under_python_39(self):
        version = (
            self.notebook.get("metadata", {})
            .get("language_info", {})
            .get("version", "")
        )
        self.assertTrue(sys.version.startswith("3.9"))
        self.assertTrue(version.startswith("3.9"))


if __name__ == "__main__":
    unittest.main()
