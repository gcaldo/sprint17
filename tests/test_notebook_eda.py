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


def eda_conclusion(notebook, heading_prefix):
    texts = []
    in_check = False
    for cell in notebook["cells"]:
        source = cell_source(cell)
        if cell.get("cell_type") == "markdown" and source.startswith(heading_prefix):
            in_check = True
            continue
        if in_check and cell.get("cell_type") == "markdown" and source.startswith("### "):
            break
        if in_check and cell.get("cell_type") == "markdown":
            texts.append(source)
    return "\n".join(texts)


class NotebookEdaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.eda_outputs = cls.result["eda_outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.eda_markdown = eda_markdown(cls.notebook)
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_has_eda_section(self):
        self.assertIn("## 3. Exploratory data analysis", self.markdown)

    def test_executed_notebook_shows_class_balance_overall_and_by_split(self):
        compact = self.eda_outputs.replace(",", "")
        self.assertIn("23715", compact)
        self.assertIn("23616", compact)
        self.assertIn("11912", compact)
        self.assertIn("11884", compact)
        self.assertIn("11803", compact)
        self.assertIn("11732", compact)
        conclusion = eda_conclusion(self.notebook, "### 3.1").lower()
        self.assertIn("balanced", conclusion)
        self.assertIn("leakage", conclusion)
        self.assertIn("bias", conclusion)

    def test_executed_notebook_shows_polarity_counts_by_start_year(self):
        compact = self.eda_outputs.replace(",", "")
        self.assertIn("1982", compact)
        self.assertIn("180", compact)
        self.assertIn("83", compact)
        self.assertIn("199", compact)
        conclusion = eda_conclusion(self.notebook, "### 3.2").lower()
        self.assertIn("1982", conclusion)
        self.assertIn("polarity", conclusion)
        self.assertIn("leakage", conclusion)
        self.assertIn("bias", conclusion)

    def test_executed_notebook_examines_title_overlap_and_polarity(self):
        compact = self.eda_outputs.replace(",", "")
        self.assertIn("tt0000010", self.eda_outputs)
        self.assertIn("tt0096870", self.eda_outputs)
        self.assertIn("3283", compact)
        self.assertIn("3366", compact)
        self.assertIn("tt0406816", self.eda_outputs)
        self.assertIn("2438", compact)
        self.assertIn("2627", compact)
        conclusion = eda_conclusion(self.notebook, "### 3.3").lower()
        self.assertIn("overlap", conclusion)
        self.assertIn("uniform", conclusion)
        self.assertIn("train", conclusion)
        self.assertIn("test", conclusion)
        self.assertIn("leakage", conclusion)
        self.assertIn("bias", conclusion)

    def test_executed_notebook_shows_review_length_distributions(self):
        compact = self.eda_outputs.replace(",", "")
        self.assertIn("13594", compact)
        self.assertIn("6308", compact)
        self.assertIn("8698", compact)
        self.assertIn("12710", compact)
        conclusion = eda_conclusion(self.notebook, "### 3.4").lower()
        self.assertIn("character", conclusion)
        self.assertIn("leakage", conclusion)
        self.assertIn("bias", conclusion)

    def test_executed_notebook_shows_average_rating_versus_polarity(self):
        compact = self.eda_outputs.replace(",", "")
        self.assertTrue("6.72" in compact or "6.7187" in compact)
        self.assertTrue("5.28" in compact or "5.2809" in compact)
        conclusion = eda_conclusion(self.notebook, "### 3.5").lower()
        self.assertIn("average_rating", conclusion)
        self.assertIn("polarity", conclusion)
        self.assertIn("leakage", conclusion)
        self.assertIn("bias", conclusion)

    def test_executed_notebook_eda_plots_use_matplotlib_or_seaborn(self):
        self.assertGreaterEqual(self.result["eda_figure_count"], 5)

    def test_executed_notebook_does_not_resplit_or_start_later_tickets(self):
        self.assertNotIn("train_test_split", self.source)
        self.assertNotIn("clean_text", self.source)
        self.assertNotIn("GridSearchCV", self.source)
        frame = self.namespace["imdb_reviews"]
        self.assertEqual(set(frame["ds_part"].unique()), {"train", "test"})
        self.assertEqual(len(frame), 47331)
