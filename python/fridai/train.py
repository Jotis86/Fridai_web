"""Training: validate the request, split, fit a pipeline, cross-validate and evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split

from . import balance, evaluate, models
from .data import DataError, column_kind
from .jsonsafe import to_py
from .preprocess import PreprocessOptions, build_preprocessor, handle_outliers, split_feature_kinds

RANDOM_STATE = models.RANDOM_STATE
DEFAULT_TEST_SIZE = 0.2
MAX_CLASSES = 50
MIN_FOLDS, MAX_FOLDS = 3, 10
SLOW_ROWS = 5000

CLASSIFICATION = "classification"
REGRESSION = "regression"


def suggest_problem_type(s: pd.Series) -> str:
    """Same rule as the original FridAI: text targets or < 10 distinct values are classes."""
    if column_kind(s) != "numeric" or s.nunique(dropna=True) < 10:
        return CLASSIFICATION
    return REGRESSION


@dataclass
class TrainedModel:
    pipeline: object
    problem_type: str
    target: str
    features: list[str]
    numeric: list[str]
    categorical: list[str]
    classes: list = field(default_factory=list)
    model_label: str = ""


def prepare_target(y: pd.Series, problem_type: str) -> pd.Series:
    """Expects y without missing values."""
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


def _cross_validate(pipeline, X, y, problem_type: str, folds: int) -> dict:
    if problem_type == CLASSIFICATION:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
        primary = "accuracy"
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"r2": "r2", "mae": "neg_mean_absolute_error"}
        primary = "r2"
    raw = cross_validate(pipeline, X, y, cv=splitter, scoring=scoring)
    out = {"folds": folds, "primary": primary, "metrics": {}}
    for name in scoring:
        scores = raw[f"test_{name}"]
        if name == "mae":
            scores = -scores
        out["metrics"][name] = {"scores": scores.tolist(), "mean": float(scores.mean()), "std": float(scores.std())}
    return out


def train(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float = DEFAULT_TEST_SIZE,
    model: str = models.DEFAULT_MODEL,
    params: dict | None = None,
    preprocessing: dict | None = None,
    smote: bool = False,
    cv_folds: int = 0,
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
    if cv_folds and not MIN_FOLDS <= cv_folds <= MAX_FOLDS:
        raise DataError(f"Cross-validation needs between {MIN_FOLDS} and {MAX_FOLDS} folds.")
    if smote and problem_type != CLASSIFICATION:
        raise DataError("Class balancing (SMOTE) only applies to classification.")
    estimator, spec, used_params = models.build_model(problem_type, model, params)
    # Unless the user chose otherwise, scale for the models that need it (SVM, logistic regression).
    options = PreprocessOptions.from_dict({"scaling": spec["scaling"], **(preprocessing or {})})

    notes: list[str] = []
    data = df[features + [target]]
    dropped = int(data[target].isna().sum())
    if dropped:
        data = data[data[target].notna()]
        notes.append(f"Dropped {dropped} rows with no value in the target column.")

    X = data[features]
    y = prepare_target(data[target], problem_type)
    numeric, categorical = split_feature_kinds(data, features)
    skipped = [f for f in features if f not in numeric and f not in categorical]
    if skipped:
        notes.append(f"Ignored date columns: {', '.join(skipped)}.")
    if not numeric and not categorical:
        raise DataError("None of the selected features can be used for training.")
    X = X[numeric + categorical]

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
    X_train, y_train, outlier_report = handle_outliers(X_train, y_train, numeric, options.outliers)
    if outlier_report["rows_removed"]:
        notes.append(f"Removed {outlier_report['rows_removed']} training rows with outliers.")

    if problem_type == CLASSIFICATION and cv_folds:
        smallest = int(y_train.value_counts().min())
        if smallest < cv_folds:
            if smallest >= MIN_FOLDS:
                notes.append(f"Used {smallest} folds instead of {cv_folds}: the rarest class only has {smallest} training rows.")
                cv_folds = smallest
            else:
                notes.append("Skipped cross-validation: the rarest class has too few training rows.")
                cv_folds = 0

    steps = [("prep", build_preprocessor(numeric, categorical, options))]
    smote_report = None
    if smote:
        steps.append(("smote", balance.make_smote(y_train, cv_folds)))
        before = y_train.value_counts()
        smote_report = {
            "before": [{"label": str(k), "count": int(v)} for k, v in before.items()],
            # SMOTE's default strategy grows every class to the size of the largest one.
            "after": [{"label": str(k), "count": int(before.max())} for k in before.index],
        }
    steps.append(("model", estimator))
    pipeline = balance.make_pipeline(steps, smote)

    cv_report = _cross_validate(pipeline, X_train, y_train, problem_type, cv_folds) if cv_folds else None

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
        model_label=spec["label"],
    )
    result = {
        "problem_type": problem_type,
        "model": spec["label"],
        "model_key": spec["key"],
        "params": used_params,
        "preprocessing": options.to_dict(),
        "outliers": outlier_report,
        "smote": smote_report,
        "cv": cv_report,
        "target": target,
        "features": trained.features,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_size": test_size,
        "classes": [str(c) for c in classes],
        "feature_importance": evaluate.feature_importance(pipeline, X_test, y_test, problem_type),
        "notes": notes,
        "seconds": time.perf_counter() - started,
        **evaluation,
    }
    return trained, to_py(result)
