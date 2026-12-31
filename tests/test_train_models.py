"""Seam 1: build_vectorizer, train_models, and save_models from the executed notebook."""

import tempfile
import unittest
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from notebook_loader import training_functions_from_notebook


TRAIN_TEXTS = [
    "movie great loved",
    "film wonderful acting",
    "story beautiful touching",
    "excellent cinema experience",
    "bad plot slow",
    "awful boring waste",
    "terrible acting dull",
    "horrible movie mess",
    "great fun adventure",
    "poor script disaster",
    "loved characters warm",
    "hated ending dull",
]
TRAIN_LABELS = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0]

LR_C = {0.1, 1, 10}
LR_PENALTY = {"l2"}
LR_SOLVER = {"lbfgs"}
LGBM_N_ESTIMATORS = {100, 200}
LGBM_LEARNING_RATE = {0.05, 0.1}
LGBM_NUM_LEAVES = {31, 63}


def fitted_estimator(model):
    if hasattr(model, "best_estimator_"):
        return model.best_estimator_
    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.values())
        return steps[-1]
    return model


class TrainModelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            build_vectorizer,
            train_models,
            save_models,
        ) = training_functions_from_notebook()
        cls.build_vectorizer = staticmethod(build_vectorizer)
        cls.train_models = staticmethod(train_models)
        cls.save_models = staticmethod(save_models)

    def test_build_vectorizer_returns_tfidf_vectorizer(self):
        vectorizer = self.build_vectorizer()
        self.assertIsInstance(vectorizer, TfidfVectorizer)

    def test_vectorizer_fits_cleaned_review_text_only(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        self.assertEqual(features.shape[0], 12)
        self.assertGreater(features.shape[1], 0)
        self.assertTrue(hasattr(vectorizer, "vocabulary_"))
        self.assertIn("movie", vectorizer.vocabulary_)
        self.assertNotIn("average_rating", vectorizer.vocabulary_)

    def test_train_models_returns_three_fitted_models(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        self.assertEqual(
            set(models),
            {
                "logistic_regression",
                "lightgbm",
                "multinomial_nb",
            },
        )
        for model in models.values():
            self.assertTrue(hasattr(fitted_estimator(model), "classes_"))

    def test_logistic_regression_best_parameters_come_from_the_spec_grid(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        search = models["logistic_regression"]
        self.assertEqual(search.cv, 3)
        self.assertIn(search.best_params_["C"], LR_C)
        self.assertIn(search.best_params_["penalty"], LR_PENALTY)
        self.assertIn(search.best_params_["solver"], LR_SOLVER)
        self.assertEqual(set(search.param_grid["C"]), LR_C)
        self.assertEqual(set(search.param_grid["penalty"]), LR_PENALTY)
        self.assertEqual(set(search.param_grid["solver"]), LR_SOLVER)

    def test_lightgbm_best_parameters_come_from_the_spec_grid(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        search = models["lightgbm"]
        self.assertEqual(search.cv, 3)
        self.assertIn(search.best_params_["n_estimators"], LGBM_N_ESTIMATORS)
        self.assertIn(search.best_params_["learning_rate"], LGBM_LEARNING_RATE)
        self.assertIn(search.best_params_["num_leaves"], LGBM_NUM_LEAVES)
        self.assertEqual(
            set(search.param_grid["n_estimators"]),
            LGBM_N_ESTIMATORS,
        )
        self.assertEqual(
            set(search.param_grid["learning_rate"]),
            LGBM_LEARNING_RATE,
        )
        self.assertEqual(set(search.param_grid["num_leaves"]), LGBM_NUM_LEAVES)

    def test_multinomial_nb_uses_default_parameters(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        model = fitted_estimator(models["multinomial_nb"])
        self.assertIsInstance(model, MultinomialNB)
        defaults = MultinomialNB()
        self.assertEqual(model.alpha, defaults.alpha)
        self.assertEqual(model.fit_prior, defaults.fit_prior)
        self.assertEqual(model.class_prior, defaults.class_prior)
        self.assertFalse(hasattr(models["multinomial_nb"], "best_params_"))

    def test_random_state_is_42_on_steps_with_randomness(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        logistic = fitted_estimator(models["logistic_regression"])
        lightgbm = fitted_estimator(models["lightgbm"])
        self.assertIsInstance(logistic, LogisticRegression)
        self.assertIsInstance(lightgbm, LGBMClassifier)
        self.assertEqual(logistic.random_state, 42)
        self.assertEqual(lightgbm.random_state, 42)

    def test_save_models_writes_joblib_artifacts_that_load_back(self):
        vectorizer = self.build_vectorizer()
        features = vectorizer.fit_transform(TRAIN_TEXTS)
        models = self.train_models(features, TRAIN_LABELS)
        with tempfile.TemporaryDirectory() as tmp:
            self.save_models(models, path=tmp)
            saved = sorted(Path(tmp).glob("*.joblib"))
            self.assertEqual(len(saved), 3)
            loaded = [joblib.load(path) for path in saved]
            for artifact in loaded:
                predictions = artifact.predict(features)
                self.assertEqual(len(predictions), 12)
