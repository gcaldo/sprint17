"""Seam 2: executed sprint17_sentiment.ipynb section 6."""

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


class NotebookEvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_has_model_evaluation_section(self):
        self.assertIn("## 6. Model evaluation", self.markdown)

    def test_executed_notebook_evaluates_the_official_test_split_only(self):
        self.assertEqual(len(self.namespace["y_test"]), 23535)
        self.assertEqual(self.namespace["X_test"].shape[0], 23535)
        self.assertIn("Official test reviews evaluated: 23535", self.outputs)
        self.assertNotIn("Official train reviews evaluated:", self.outputs)

    def test_executed_notebook_reports_metrics_for_each_model(self):
        for model_name in (
            "Logistic Regression",
            "LightGBM",
            "Multinomial Naive Bayes",
        ):
            self.assertIn("%s accuracy:" % model_name, self.outputs)
            self.assertIn("%s negative-class precision:" % model_name, self.outputs)
            self.assertIn("%s negative-class recall:" % model_name, self.outputs)
            self.assertIn("%s negative-class F1:" % model_name, self.outputs)
            self.assertIn("%s confusion matrix:" % model_name, self.outputs)

    def test_executed_notebook_reports_precision_and_recall_for_both_classes(self):
        for model_name in (
            "Logistic Regression",
            "LightGBM",
            "Multinomial Naive Bayes",
        ):
            self.assertIn("%s positive-class precision:" % model_name, self.outputs)
            self.assertIn("%s positive-class recall:" % model_name, self.outputs)

    def test_executed_notebook_states_negative_class_f1_against_the_pass_mark(self):
        lowered = self.outputs.lower()
        self.assertIn("0.85", self.outputs)
        self.assertIn("negative-class f1", lowered)
        for model_name in (
            "Logistic Regression",
            "LightGBM",
            "Multinomial Naive Bayes",
        ):
            self.assertIn(
                "%s negative-class F1 is at least 0.85:" % model_name,
                self.outputs,
            )

    def test_executed_notebook_predictions_come_from_the_trained_models(self):
        models = self.namespace["models"]
        results = self.namespace["evaluation_results"]
        self.assertEqual(
            set(models),
            {"logistic_regression", "lightgbm", "multinomial_nb"},
        )
        self.assertEqual(set(results), set(models))
        for key in models:
            predictions = models[key].predict(self.namespace["X_test"])
            self.assertEqual(len(predictions), 23535)
            matrix = results[key]["confusion_matrix"]
            self.assertEqual(int(matrix.sum()), 23535)
