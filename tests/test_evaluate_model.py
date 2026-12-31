"""Seam 1: evaluate_model(model, X_test, y_test) from the executed notebook."""

import unittest

import numpy as np

from notebook_loader import evaluate_model_from_notebook


class FixedPredictor:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        return self.predictions


# Independent worked example for the negative class (pos = 0):
# y_true = [0, 0, 0, 1, 1]
# y_pred = [0, 0, 1, 1, 0]
# accuracy = 3/5
# negative precision = 2/3, negative recall = 2/3, negative F1 = 2/3
# positive precision = 1/2, positive recall = 1/2
# confusion matrix with labels [0, 1] = [[2, 1], [1, 1]]
Y_TRUE = np.array([0, 0, 0, 1, 1])
Y_PRED = np.array([0, 0, 1, 1, 0])
X_TEST = np.zeros((5, 2))


class EvaluateModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluate_model = staticmethod(evaluate_model_from_notebook())

    def test_evaluate_model_returns_accuracy_precision_recall_f1_and_confusion_matrix(self):
        result = self.evaluate_model(FixedPredictor(Y_PRED), X_TEST, Y_TRUE)
        self.assertEqual(
            set(result),
            {
                "accuracy",
                "precision",
                "recall",
                "f1",
                "confusion_matrix",
            },
        )

    def test_evaluate_model_computes_f1_for_the_negative_class(self):
        result = self.evaluate_model(FixedPredictor(Y_PRED), X_TEST, Y_TRUE)
        self.assertAlmostEqual(result["f1"], 2.0 / 3.0)

    def test_evaluate_model_reports_negative_class_precision_and_recall(self):
        result = self.evaluate_model(FixedPredictor(Y_PRED), X_TEST, Y_TRUE)
        self.assertAlmostEqual(result["precision"][0], 2.0 / 3.0)
        self.assertAlmostEqual(result["recall"][0], 2.0 / 3.0)
        self.assertAlmostEqual(result["precision"][1], 0.5)
        self.assertAlmostEqual(result["recall"][1], 0.5)

    def test_evaluate_model_returns_the_worked_accuracy_and_confusion_matrix(self):
        result = self.evaluate_model(FixedPredictor(Y_PRED), X_TEST, Y_TRUE)
        self.assertAlmostEqual(result["accuracy"], 0.6)
        np.testing.assert_array_equal(
            result["confusion_matrix"],
            np.array([[2, 1], [1, 1]]),
        )
