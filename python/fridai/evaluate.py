"""Metrics and chart-ready data for a fitted model, with a naive baseline to compare against."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.pipeline import Pipeline

from .preprocess import output_feature_owners

MAX_SCATTER_POINTS = 1000
MAX_MATRIX_CLASSES = 25


def evaluate_classification(
    y_train: pd.Series, y_test: pd.Series, y_pred: np.ndarray, classes: list
) -> dict:
    majority = y_train.value_counts().idxmax()
    baseline_pred = np.full(len(y_test), majority, dtype=object)
    labels = list(classes)
    precision, recall, f1, support = metrics.precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    result = {
        "metrics": {
            "accuracy": metrics.accuracy_score(y_test, y_pred),
            "balanced_accuracy": metrics.balanced_accuracy_score(y_test, y_pred),
            "precision_macro": float(np.mean(precision)),
            "recall_macro": float(np.mean(recall)),
            "f1_macro": float(np.mean(f1)),
        },
        "baseline": {
            "strategy": "Always predict the most frequent class",
            "value": str(majority),
            "accuracy": metrics.accuracy_score(y_test.astype(object), baseline_pred),
        },
        "per_class": [
            {
                "label": str(label),
                "precision": p,
                "recall": r,
                "f1": f,
                "support": int(s),
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        ],
    }
    if len(labels) <= MAX_MATRIX_CLASSES:
        result["confusion_matrix"] = {
            "labels": [str(label) for label in labels],
            "matrix": metrics.confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        }
    return result


def evaluate_regression(y_train: pd.Series, y_test: pd.Series, y_pred: np.ndarray) -> dict:
    baseline_pred = np.full(len(y_test), float(y_train.mean()))
    actual = y_test.to_numpy(dtype=float)
    idx = np.arange(len(actual))
    if len(idx) > MAX_SCATTER_POINTS:
        idx = np.random.default_rng(0).choice(idx, MAX_SCATTER_POINTS, replace=False)
    return {
        "metrics": {
            "r2": metrics.r2_score(actual, y_pred),
            "mae": metrics.mean_absolute_error(actual, y_pred),
            "rmse": float(np.sqrt(metrics.mean_squared_error(actual, y_pred))),
        },
        "baseline": {
            "strategy": "Always predict the training mean",
            "value": float(y_train.mean()),
            "mae": metrics.mean_absolute_error(actual, baseline_pred),
            "rmse": float(np.sqrt(metrics.mean_squared_error(actual, baseline_pred))),
        },
        "scatter": {
            "actual": actual[idx].tolist(),
            "predicted": np.asarray(y_pred, dtype=float)[idx].tolist(),
            "sampled": bool(len(actual) > MAX_SCATTER_POINTS),
        },
    }


def feature_importance(pipeline: Pipeline) -> list[dict]:
    """Model importances summed back onto the original columns (one-hot columns merged)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return []
    owners = output_feature_owners(pipeline.named_steps["prep"])
    totals: dict[str, float] = {}
    for owner, value in zip(owners, model.feature_importances_):
        totals[owner] = totals.get(owner, 0.0) + float(value)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    return [{"feature": name, "importance": value} for name, value in ranked]
