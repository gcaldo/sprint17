"""Seam 1: classify_custom_reviews(models, reviews) from the executed notebook."""

import unittest

import pandas as pd

from notebook_loader import classify_custom_reviews_from_notebook, execute_notebook


MODEL_KEYS = ("logistic_regression", "lightgbm", "multinomial_nb")

# Independent raw reviews. Cleaning must drop HTML, punctuation, and stopwords
# before the train-fitted vectorizer sees the text.
RAW_REVIEWS = [
    "This movie is <br /> GREAT!!!",
    "A terrible, boring film.",
]


class ClassifyCustomReviewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.namespace = cls.result["namespace"]
        cls.classify_custom_reviews = staticmethod(
            classify_custom_reviews_from_notebook()
        )
        cls.models = cls.namespace["models"]

    def test_classify_custom_reviews_returns_one_row_per_review(self):
        result = self.classify_custom_reviews(self.models, RAW_REVIEWS)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 2)

    def test_classify_custom_reviews_classifies_every_review_with_each_model(self):
        result = self.classify_custom_reviews(self.models, RAW_REVIEWS)
        for key in MODEL_KEYS:
            self.assertIn(key, result.columns)
            self.assertEqual(len(result[key]), 2)
            self.assertTrue(set(result[key]).issubset({0, 1}))

    def test_classify_custom_reviews_uses_clean_text_and_the_fitted_vectorizer(self):
        result = self.classify_custom_reviews(self.models, RAW_REVIEWS)
        clean_text = self.namespace["clean_text"]
        vectorizer = self.namespace["tfidf_vectorizer"]
        cleaned = [clean_text(review) for review in RAW_REVIEWS]
        self.assertEqual(cleaned, ["movie great", "terrible boring film"])
        features = vectorizer.transform(cleaned)
        for key in MODEL_KEYS:
            expected = self.models[key].predict(features)
            self.assertEqual(list(result[key]), list(expected))

    def test_classify_custom_reviews_does_not_refit_the_training_vectorizer(self):
        vectorizer = self.namespace["tfidf_vectorizer"]
        vocabulary_before = dict(vectorizer.vocabulary_)
        train_rows_before = self.namespace["X_train"].shape[0]
        self.classify_custom_reviews(self.models, RAW_REVIEWS)
        self.assertEqual(dict(vectorizer.vocabulary_), vocabulary_before)
        self.assertEqual(self.namespace["X_train"].shape[0], train_rows_before)
        self.assertEqual(train_rows_before, 23796)
