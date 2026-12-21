"""Classification metrics with no third-party dependencies.

Implemented in plain Python so the metric logic can be unit-tested
without PyTorch or scikit-learn installed.
"""

from __future__ import annotations

from collections.abc import Sequence


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> list[list[int]]:
    """Return a ``num_classes`` x ``num_classes`` confusion matrix.

    Rows are true labels, columns are predicted labels.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        if not (0 <= true_label < num_classes and 0 <= pred_label < num_classes):
            raise ValueError("labels must be in [0, num_classes)")
        matrix[true_label][pred_label] += 1
    return matrix


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> dict[str, float | list[dict[str, float]]]:
    """Accuracy plus macro-averaged precision, recall and F1.

    Macro averaging treats every class equally, which matters for
    imbalanced ECG datasets where a majority class can otherwise hide
    poor performance on rare arrhythmias.
    """
    if len(y_true) == 0:
        raise ValueError("cannot compute metrics for an empty sample set")

    matrix = confusion_matrix(y_true, y_pred, num_classes)
    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(num_classes))

    per_class: list[dict[str, float]] = []
    for cls in range(num_classes):
        tp = matrix[cls][cls]
        fp = sum(matrix[row][cls] for row in range(num_classes)) - tp
        fn = sum(matrix[cls]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class.append(
            {"precision": precision, "recall": recall, "f1": f1, "support": float(sum(matrix[cls]))}
        )

    def macro(key: str) -> float:
        return sum(item[key] for item in per_class) / num_classes

    return {
        "accuracy": correct / total,
        "precision_macro": macro("precision"),
        "recall_macro": macro("recall"),
        "f1_macro": macro("f1"),
        "per_class": per_class,
    }


def format_metrics(metrics: dict[str, float | list[dict[str, float]]]) -> str:
    """One-line human-readable summary of :func:`classification_metrics`."""
    return (
        f"accuracy={metrics['accuracy']:.4f} "
        f"precision_macro={metrics['precision_macro']:.4f} "
        f"recall_macro={metrics['recall_macro']:.4f} "
        f"f1_macro={metrics['f1_macro']:.4f}"
    )
