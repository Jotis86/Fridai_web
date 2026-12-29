"""Metrics and chart-ready data for a fitted model, with a naive baseline to compare against."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.inspection import permutation_importance

MAX_SCATTER_POINTS = 1000
MAX_MATRIX_CLASSES = 25
MAX_PERMUTATION_ROWS = 2000
PERMUTATION_REPEATS = 5


def evaluate_classification(
    y_train: pd.Series, y_test: pd.Series, y_pred: np.ndarray, classes: list
) -> dict:
    majority = y_train.value_counts().idxmax()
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
            "accuracy": float((y_test == majority).mean()),
        },
        "per_class": [
            {
                "label": str(label),
                "precision": p,
                "recall": r,
                "f1": f,
                "support": int(s),
                "predicted": int((np.asarray(y_pred) == label).sum()),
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
            # The constant with the smallest absolute error, fairer than the mean on skewed targets.
            "median_mae": metrics.mean_absolute_error(actual, np.full(len(actual), float(y_train.median()))),
        },
        "scatter": {
            "actual": actual[idx].tolist(),
            "predicted": np.asarray(y_pred, dtype=float)[idx].tolist(),
            "sampled": bool(len(actual) > MAX_SCATTER_POINTS),
        },
    }


def feature_importance(pipeline, X_test: pd.DataFrame, y_test: pd.Series, problem_type: str) -> dict:
    """Permutation importance on the original columns: how much the test score drops when a
    column's values are shuffled. Works the same for every model, and one-hot encoded
    columns are naturally scored as one feature because the raw column is shuffled."""
    if len(X_test) > MAX_PERMUTATION_ROWS:
        X_test = X_test.sample(MAX_PERMUTATION_ROWS, random_state=0)
        y_test = y_test.loc[X_test.index]
    scoring = "accuracy" if problem_type == "classification" else "r2"
    result = permutation_importance(
        pipeline, X_test, y_test, scoring=scoring, n_repeats=PERMUTATION_REPEATS, random_state=0
    )
    ranked = sorted(
        zip(X_test.columns, result.importances_mean, result.importances_std),
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "metric": scoring,
        "items": [{"feature": str(name), "importance": float(mean), "std": float(std)} for name, mean, std in ranked],
    }
