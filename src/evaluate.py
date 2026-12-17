"""Métriques adaptées à une classification ordinale déséquilibrée."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, mean_absolute_error, precision_score,
                             recall_score, roc_auc_score)

LABELS = [0, 1, 2, 3, 4]


def compute_metrics(y_true, y_pred, proba=None) -> dict:
    common = dict(labels=LABELS, average="macro", zero_division=0)
    result = {
        "f1_macro": f1_score(y_true, y_pred, **common),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, **common),
        "recall_macro": recall_score(y_true, y_pred, **common),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mae_ordinal": mean_absolute_error(y_true, y_pred),
        "kappa_quadratique": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
    if proba is not None:
        p = proba / proba.sum(axis=1, keepdims=True)
        result["roc_auc_ovr"] = roc_auc_score(y_true, p, multi_class="ovr",
                                              average="macro", labels=LABELS)
    return {k: float(v) for k, v in result.items()}
