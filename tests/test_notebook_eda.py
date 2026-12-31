"""Seam 2: executed sprint17_sentiment.ipynb EDA section."""

import unittest

from notebook_loader import cell_source, execute_notebook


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


def eda_markdown(notebook):
    texts = []
    in_eda = False
    for cell in notebook["cells"]:
        source = cell_source(cell)
        if cell.get("cell_type") == "markdown" and source.startswith(
            "## 3. Exploratory data analysis"
        ):
            in_eda = True
        elif (
            in_eda
            and cell.get("cell_type") == "markdown"
            and source.startswith("## ")
        ):
            break
        if in_eda and cell.get("cell_type") == "markdown":
            texts.append(source)
    return "\n".join(texts)


class NotebookEdaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.eda_markdown = eda_markdown(cls.notebook)
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_has_eda_section(self):
        self.assertIn("## 3. Exploratory data analysis", self.markdown)

    def test_executed_notebook_shows_class_balance_overall_and_by_split(self):
        compact = self.outputs.replace(",", "")
        self.assertIn("23715", compact)
        self.assertIn("23616", compact)
        self.assertIn("11912", compact)
        self.assertIn("11884", compact)
        self.assertIn("11803", compact)
        self.assertIn("11732", compact)
        lowered = self.eda_markdown.lower()
        self.assertIn("class", lowered)
        self.assertIn("balanced", lowered)
        self.assertIn("leakage", lowered)
        self.assertIn("bias", lowered)

    def test_executed_notebook_shows_polarity_counts_by_start_year(self):
        self.assertIn("start_year", self.source)
        compact = self.outputs.replace(",", "")
        self.assertIn("1894", compact)
        self.assertIn("2010", compact)
        lowered = self.eda_markdown.lower()
        self.assertIn("start_year", lowered)
        self.assertIn("year", lowered)
        self.assertIn("leakage", lowered)
        self.assertIn("bias", lowered)

    def test_executed_notebook_examines_title_overlap_and_polarity(self):
        self.assertIn("tconst", self.source)
        compact = self.outputs.replace(",", "")
        self.assertIn("3283", compact)
        self.assertIn("3366", compact)
        self.assertIn("tt0406816", self.outputs)
        lowered = (self.outputs + "\n" + self.eda_markdown).lower()
        self.assertIn("overlap", lowered)
        self.assertIn("uniform", lowered)
        self.assertIn("leakage", lowered)
        self.assertIn("bias", lowered)

    def test_executed_notebook_shows_review_length_distributions(self):
        source = self.source.lower()
        self.assertTrue("str.len" in source or "review_length" in source)
        compact = self.outputs.replace(",", "")
        self.assertIn("13594", compact)
        self.assertIn("6308", compact)
        self.assertIn("8698", compact)
        self.assertIn("12710", compact)
        lowered = self.eda_markdown.lower()
        self.assertIn("length", lowered)
        self.assertIn("character", lowered)
        self.assertIn("leakage", lowered)
        self.assertIn("bias", lowered)

    def test_executed_notebook_shows_average_rating_versus_polarity(self):
        self.assertIn("average_rating", self.source)
        self.assertIn("pos", self.source)
        compact = self.outputs.replace(",", "")
        self.assertTrue("6.72" in compact or "6.7187" in compact)
        self.assertTrue("5.28" in compact or "5.2809" in compact)
        lowered = self.eda_markdown.lower()
        self.assertIn("average_rating", lowered)
        self.assertIn("polarity", lowered)
        self.assertIn("leakage", lowered)
        self.assertIn("bias", lowered)

    def test_executed_notebook_eda_plots_use_matplotlib_or_seaborn(self):
        source = self.source.lower()
        self.assertTrue("matplotlib" in source or "seaborn" in source)
        pyplot = self.namespace.get("plt") or self.namespace.get("pyplot")
        self.assertIsNotNone(pyplot)
        self.assertGreaterEqual(len(pyplot.get_fignums()), 6)

    def test_executed_notebook_does_not_resplit_or_start_later_tickets(self):
        self.assertNotIn("train_test_split", self.source)
        self.assertNotIn("clean_text", self.source)
        self.assertNotIn("GridSearchCV", self.source)
        self.assertNotIn("explore_data", self.source)
        frame = self.namespace["imdb_reviews"]
        self.assertEqual(set(frame["ds_part"].unique()), {"train", "test"})
