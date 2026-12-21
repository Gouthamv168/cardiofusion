"""Tests for cardiofusion.metrics (no PyTorch required)."""

import unittest

from cardiofusion.metrics import classification_metrics, confusion_matrix


class TestConfusionMatrix(unittest.TestCase):
    def test_counts(self) -> None:
        matrix = confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], num_classes=3)
        self.assertEqual(matrix, [[1, 1, 0], [0, 2, 0], [0, 0, 1]])

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [0], num_classes=2)

    def test_out_of_range_label_raises(self) -> None:
        with self.assertRaises(ValueError):
            confusion_matrix([0, 5], [0, 1], num_classes=2)


class TestClassificationMetrics(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        metrics = classification_metrics([0, 1, 2, 1], [0, 1, 2, 1], num_classes=3)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_macro"], 1.0)
        self.assertEqual(metrics["precision_macro"], 1.0)
        self.assertEqual(metrics["recall_macro"], 1.0)

    def test_known_values(self) -> None:
        # Class 0: TP=1 FP=0 FN=1 -> P=1.0, R=0.5, F1=2/3
        # Class 1: TP=2 FP=1 FN=0 -> P=2/3, R=1.0, F1=0.8
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision_macro"], (1.0 + 2 / 3) / 2)
        self.assertAlmostEqual(metrics["recall_macro"], 0.75)
        self.assertAlmostEqual(metrics["f1_macro"], (2 / 3 + 0.8) / 2)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            classification_metrics([], [], num_classes=2)


if __name__ == "__main__":
    unittest.main()
