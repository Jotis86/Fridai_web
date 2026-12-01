"""Training: validate the request, split, fit a pipeline and evaluate it."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import evaluate
from .data import DataError, column_kind
from .jsonsafe import to_py
from .preprocess import build_preprocessor, split_feature_kinds

RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
MAX_CLASSES = 50

CLASSIFICATION = "classification"
REGRESSION = "regression"


def suggest_problem_type(s: pd.Series) -> str:
    """Same rule as the original FridAI: text targets or < 10 distinct values are classes."""
    if column_kind(s) != "numeric" or s.nunique(dropna=True) < 10:
        return CLASSIFICATION
    return REGRESSION


@dataclass
class TrainedModel:
    pipeline: Pipeline
    problem_type: str
    target: str
    features: list[str]
    numeric: list[str]
    categorical: list[str]
    classes: list = field(default_factory=list)


def _prepare_target(y: pd.Series, problem_type: str) -> pd.Series:
    if problem_type == REGRESSION:
        if column_kind(y) != "numeric":
            raise DataError(
                f"'{y.name}' is not numeric, so it can't be a regression target. "
                "Choose classification instead."
            )
        return y.astype(float)
    # Classification: show 1.0/2.0 style labels as 1/2.
    if ptypes.is_float_dtype(y) and np.all(np.mod(y.to_numpy(), 1) == 0):
        return y.astype(int)
    return y


def train(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float = DEFAULT_TEST_SIZE,
) -> tuple[TrainedModel, dict]:
    started = time.perf_counter()
    if target not in df.columns:
        raise DataError(f"Unknown target column '{target}'.")
    features = [f for f in features if f != target]
    unknown = [f for f in features if f not in df.columns]
    if unknown:
        raise DataError(f"Unknown feature columns: {', '.join(unknown)}.")
    if not features:
        raise DataError("Select at least one feature column.")
    if problem_type not in (CLASSIFICATION, REGRESSION):
        raise DataError(f"Unknown problem type '{problem_type}'.")
    if not 0.05 <= test_size <= 0.5:
        raise DataError("The test set must be between 5% and 50% of the data.")

    notes: list[str] = []
    data = df[features + [target]]
    dropped = int(data[target].isna().sum())
    if dropped:
        data = data[data[target].notna()]
        notes.append(f"Dropped {dropped} rows with no value in the target column.")

    X = data[features]
    y = _prepare_target(data[target], problem_type)
    numeric, categorical = split_feature_kinds(data, features)
    skipped = [f for f in features if f not in numeric and f not in categorical]
    if skipped:
        notes.append(f"Ignored date columns: {', '.join(skipped)}.")
    if not numeric and not categorical:
        raise DataError("None of the selected features can be used for training.")

    stratify = None
    if problem_type == CLASSIFICATION:
        counts = y.value_counts()
        if len(counts) < 2:
            raise DataError("The target has only one class; there is nothing to predict.")
        if len(counts) > MAX_CLASSES:
            raise DataError(
                f"The target has {len(counts)} distinct values. That's too many classes; "
                "if it's a number, try regression."
            )
        if counts.min() >= 2:
            stratify = y
        else:
            notes.append("Some classes have a single example, so the split isn't stratified.")

    if len(y) < 10:
        raise DataError("Fewer than 10 usable rows remain after removing missing targets.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )

    if problem_type == CLASSIFICATION:
        model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    pipeline = Pipeline([("prep", build_preprocessor(numeric, categorical)), ("model", model)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    if problem_type == CLASSIFICATION:
        classes = list(pipeline.classes_)
        evaluation = evaluate.evaluate_classification(y_train, y_test, y_pred, classes)
    else:
        classes = []
        evaluation = evaluate.evaluate_regression(y_train, y_test, y_pred)

    trained = TrainedModel(
        pipeline=pipeline,
        problem_type=problem_type,
        target=target,
        features=numeric + categorical,
        numeric=numeric,
        categorical=categorical,
        classes=classes,
    )
    result = {
        "problem_type": problem_type,
        "model": "Random Forest",
        "target": target,
        "features": trained.features,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_size": test_size,
        "classes": [str(c) for c in classes],
        "feature_importance": evaluate.feature_importance(pipeline),
        "notes": notes,
        "seconds": time.perf_counter() - started,
        **evaluation,
    }
    return trained, to_py(result)
