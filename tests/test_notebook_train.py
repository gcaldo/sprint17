"""Seam 2: executed sprint17_sentiment.ipynb section 5."""

import unittest
from pathlib import Path

import joblib

from notebook_loader import cell_source, execute_notebook


REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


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


class NotebookTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_has_model_training_section(self):
        self.assertIn("## 5. Model training", self.markdown)

    def test_executed_notebook_uses_official_ds_part_partitions(self):
        frame = self.namespace["imdb_reviews"]
        train = frame[frame["ds_part"] == "train"]
        test = frame[frame["ds_part"] == "test"]
        self.assertEqual(len(train), 23796)
        self.assertEqual(len(test), 23535)
        self.assertEqual(self.namespace["X_train"].shape[0], 23796)
        self.assertEqual(self.namespace["X_test"].shape[0], 23535)
        self.assertEqual(len(self.namespace["y_train"]), 23796)
        self.assertEqual(len(self.namespace["y_test"]), 23535)

    def test_executed_notebook_fits_tfidf_on_cleaned_train_text_only(self):
        vectorizer = self.namespace["tfidf_vectorizer"]
        self.assertTrue(hasattr(vectorizer, "vocabulary_"))
        self.assertEqual(
            self.namespace["X_train"].shape[1],
            len(vectorizer.vocabulary_),
        )
        self.assertEqual(
            self.namespace["X_test"].shape[1],
            self.namespace["X_train"].shape[1],
        )
        self.assertIn("movie", vectorizer.vocabulary_)
        self.assertNotIn("average_rating", vectorizer.vocabulary_)
        self.assertNotIn("start_year", vectorizer.vocabulary_)
        self.assertNotIn("tconst", vectorizer.vocabulary_)

    def test_executed_notebook_reports_best_parameters_for_both_grid_searches(self):
        self.assertIn("Logistic Regression best parameters:", self.outputs)
        self.assertIn("LightGBM best parameters:", self.outputs)
        logistic = self.namespace["models"]["logistic_regression"]
        lightgbm = self.namespace["models"]["lightgbm"]
        self.assertIn(str(logistic.best_params_["C"]), self.outputs)
        self.assertIn(str(lightgbm.best_params_["n_estimators"]), self.outputs)

    def test_executed_notebook_does_not_train_bert_or_deep_learning(self):
        self.assertNotIn("BERT", self.source)
        self.assertNotIn("BertModel", self.source)
        lowered = self.source.lower()
        self.assertNotIn("tensorflow", lowered)
        self.assertNotIn("torch", lowered)
        self.assertNotIn("keras", lowered)

    def test_executed_notebook_saves_three_loadable_joblib_models(self):
        saved = sorted(MODELS_DIR.glob("*.joblib"))
        self.assertEqual(len(saved), 3)
        features = self.namespace["X_test"]
        for path in saved:
            artifact = joblib.load(path)
            predictions = artifact.predict(features)
            self.assertEqual(len(predictions), 23535)
