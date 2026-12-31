"""Seam 2: executed sprint17_sentiment.ipynb sections 7 and 8."""

import unittest

from notebook_loader import cell_source, execute_notebook


MODEL_KEYS = ("logistic_regression", "lightgbm", "multinomial_nb")
MODEL_NAMES = (
    "Logistic Regression",
    "LightGBM",
    "Multinomial Naive Bayes",
)
INTENDED_LABELS = (
    "clearly positive",
    "clearly negative",
    "mixed",
)


def markdown_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    )


def section_markdown(notebook, start_heading, end_heading=None):
    chunks = []
    in_section = False
    for cell in notebook["cells"]:
        source = cell_source(cell)
        if cell.get("cell_type") == "markdown" and source.startswith(start_heading):
            in_section = True
        elif (
            in_section
            and end_heading
            and cell.get("cell_type") == "markdown"
            and source.startswith(end_heading)
        ):
            break
        if in_section and cell.get("cell_type") == "markdown":
            chunks.append(source)
    return "\n".join(chunks)


class NotebookCustomReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.namespace = cls.result["namespace"]
        cls.section_markdown = section_markdown(
            cls.notebook,
            "## 7. Custom reviews",
            "## 9.",
        )

    def test_executed_notebook_has_custom_review_sections(self):
        self.assertIn("## 7. Custom reviews", self.markdown)
        self.assertIn("## 8. Evaluation of custom reviews", self.markdown)

    def test_executed_notebook_writes_six_labeled_custom_reviews(self):
        reviews = self.namespace["custom_reviews"]
        labels = self.namespace["custom_review_labels"]
        self.assertEqual(len(reviews), 6)
        self.assertEqual(len(labels), 6)
        self.assertEqual(labels.count("clearly positive"), 2)
        self.assertEqual(labels.count("clearly negative"), 2)
        self.assertEqual(labels.count("mixed"), 2)
        for review in reviews:
            self.assertTrue(str(review).strip())
        for label in labels:
            self.assertIn(label, INTENDED_LABELS)

    def test_executed_notebook_classifies_all_six_reviews_with_each_model(self):
        predictions = self.namespace["custom_review_predictions"]
        self.assertEqual(len(predictions), 6)
        for key in MODEL_KEYS:
            self.assertIn(key, predictions.columns)
            self.assertEqual(len(predictions[key]), 6)
            self.assertTrue(set(predictions[key]).issubset({0, 1}))
        for model_name in MODEL_NAMES:
            self.assertIn(model_name, self.outputs)

    def test_executed_notebook_uses_the_same_clean_text_and_vectorization_path(self):
        reviews = list(self.namespace["custom_reviews"])
        predictions = self.namespace["custom_review_predictions"]
        clean_text = self.namespace["clean_text"]
        vectorizer = self.namespace["tfidf_vectorizer"]
        models = self.namespace["models"]
        cleaned = [clean_text(review) for review in reviews]
        features = vectorizer.transform(cleaned)
        for key in MODEL_KEYS:
            expected = models[key].predict(features)
            self.assertEqual(list(predictions[key]), list(expected))
        self.assertIn("clean_text", self.outputs)
        self.assertIn("TF-IDF", self.outputs)

    def test_executed_notebook_does_not_train_on_custom_reviews(self):
        self.assertEqual(self.namespace["X_train"].shape[0], 23796)
        self.assertEqual(len(self.namespace["y_train"]), 23796)
        self.assertEqual(len(self.namespace["custom_reviews"]), 6)
        self.assertIn("Custom reviews are not used for training.", self.outputs)

    def test_executed_notebook_compares_custom_predictions_with_test_set_results(self):
        for model_name in MODEL_NAMES:
            self.assertIn(
                "%s official test-set negative-class F1:" % model_name,
                self.outputs,
            )
            self.assertIn(
                "%s custom-review predictions:" % model_name,
                self.outputs,
            )

    def test_executed_notebook_reports_and_explains_differences(self):
        lowered = self.section_markdown.lower()
        self.assertIn("difference", lowered)
        self.assertGreater(len(self.section_markdown.strip()), 200)
        for model_name in MODEL_NAMES:
            self.assertIn(model_name, self.section_markdown)
