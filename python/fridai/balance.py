"""Class imbalance: diagnosis and SMOTE oversampling (imbalanced-learn)."""

from __future__ import annotations

import pandas as pd

from .data import DataError

MODERATE_RATIO = 3
SEVERE_RATIO = 10
SMOTE_MAX_NEIGHBORS = 5


def class_balance(y: pd.Series) -> dict:
    """Class counts and how imbalanced they are (same thresholds as the original FridAI)."""
    counts = y.dropna().value_counts()
    ratio = float(counts.max() / counts.min()) if len(counts) > 1 else 1.0
    level = "severe" if ratio > SEVERE_RATIO else "moderate" if ratio > MODERATE_RATIO else "balanced"
    return {
        "classes": [{"label": str(k), "count": int(v)} for k, v in counts.items()],
        "ratio": ratio,
        "level": level,
        "recommend_smote": level != "balanced",
    }


def smote_available() -> bool:
    try:
        import imblearn  # noqa: F401
    except ImportError:
        return False
    return True


def make_smote(y_train: pd.Series, cv_folds: int = 0):
    """A SMOTE sampler whose neighbourhood fits the smallest class it will ever see:
    the training split, or the smaller training part of each cross-validation fold."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:
        raise DataError("Class balancing (SMOTE) isn't available right now. Reload the page and try again.") from exc
    smallest = int(y_train.value_counts().min())
    if cv_folds:
        smallest = smallest * (cv_folds - 1) // cv_folds
    if smallest < 2:
        raise DataError(
            "SMOTE needs at least 2 examples of every class in the training data. "
            "Turn class balancing off or remove the rarest classes."
        )
    return SMOTE(random_state=42, k_neighbors=min(SMOTE_MAX_NEIGHBORS, smallest - 1))


def make_pipeline(steps: list[tuple], smote: bool):
    """imbalanced-learn's Pipeline resamples only while fitting (and inside each CV fold)."""
    if smote:
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline(steps)
    from sklearn.pipeline import Pipeline

    return Pipeline(steps)
