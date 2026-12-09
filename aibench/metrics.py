"""Task-performance metrics (macro-averaged over the 6 activity classes)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def macro_ovr_auc(y_true: np.ndarray, score: np.ndarray, classes: np.ndarray) -> float:
    """One-vs-rest ROC-AUC averaged over classes.

    Computed class by class from ranking scores, so it also works for SVM
    decision values (which are not probabilities).
    """
    aucs = []
    for j, c in enumerate(classes):
        pos = (y_true == c).astype(int)
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, score[:, j]))
    return float(np.mean(aucs))


def compute(y_true, y_pred, score, classes) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": macro_ovr_auc(np.asarray(y_true), np.asarray(score), np.asarray(classes)),
    }
