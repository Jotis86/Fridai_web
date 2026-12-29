"""Training: validate the request, split, fit a pipeline, cross-validate and evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split

from . import balance, evaluate, models, quality
from .data import DataError, column_kind
from .jsonsafe import to_py
from .preprocess import PreprocessOptions, build_preprocessor, handle_outliers, split_feature_kinds

RANDOM_STATE = models.RANDOM_STATE
DEFAULT_TEST_SIZE = 0.2
MAX_CLASSES = 50
MIN_FOLDS, MAX_FOLDS = 3, 10
# Training rows above which SLOW_MODELS get a warning and are left out of the leaderboard.
# Measured in Pyodide 314.0.8 (Chromium, Apple M4 Pro), SVM with 5-fold CV + final fit. Time
# grows almost with the square of the rows, and a typical laptop may be ~3x slower.
# Classification:
#   3,000 rows: 3.2 s on the churn sample, 4.4 s with SMOTE, 6.3 s on noisy data with 20 columns
#   3,000 rows, very imbalanced: 2.0 s, but 8.2 s with SMOTE, which nearly doubles the rows
#   5,000 rows: 8.1 s on the churn sample, 11.3 s with SMOTE
# Regression is cheaper (there are no probabilities to calibrate). The 5,000 limit was only
# measured on one synthetic dataset with 20 columns (4.6 s) and one with 10 (4.0 s).
SLOW_ROWS = {"classification": 3000, "regression": 5000}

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


def cross_validate_pipeline(pipeline, X, y, problem_type: str, folds: int) -> dict:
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


@dataclass
class Split:
    """Validated data, split once: what every model of a comparison shares."""

    problem_type: str
    target: str
    test_size: float
    numeric: list[str]
    categorical: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    stratified: bool
    smote: bool
    cv_folds: int  # may be lower than requested (0 = skipped) when a class is very rare
    outliers: dict
    notes: list[str]


def resolve_options(spec: dict, preprocessing: dict | None) -> PreprocessOptions:
    """Unless the user chose otherwise, scale for the models that need it (SVM, logistic regression)."""
    return PreprocessOptions.from_dict({"scaling": spec["scaling"], **(preprocessing or {})})


def prepare_split(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float = DEFAULT_TEST_SIZE,
    preprocessing: dict | None = None,
    smote: bool = False,
    cv_folds: int = 0,
) -> Split:
    """Validate the request, split the rows and handle outliers in the training part."""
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
    options = PreprocessOptions.from_dict(preprocessing)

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
    elif cv_folds and len(y_train) < 2 * cv_folds:
        # R² needs at least two rows in every fold.
        most = len(y_train) // 2
        if most >= MIN_FOLDS:
            notes.append(f"Used {most} folds instead of {cv_folds}: there are only {len(y_train)} training rows.")
            cv_folds = most
        else:
            notes.append("Skipped cross-validation: there are too few training rows.")
            cv_folds = 0

    return Split(
        problem_type=problem_type,
        target=target,
        test_size=test_size,
        numeric=numeric,
        categorical=categorical,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        stratified=stratify is not None,
        smote=smote,
        cv_folds=cv_folds,
        outliers=outlier_report,
        notes=notes,
    )


def fitted_rows(split: Split) -> int:
    """Rows the model learns from: SMOTE grows every class to the size of the largest one."""
    if not split.smote:
        return len(split.X_train)
    counts = split.y_train.value_counts()
    return int(counts.max()) * len(counts)


def build_pipeline(split: Split, estimator, options: PreprocessOptions):
    """Preprocessing (+ SMOTE) + model, not fitted yet."""
    steps = [("prep", build_preprocessor(split.numeric, split.categorical, options))]
    if split.smote:
        steps.append(("smote", balance.make_smote(split.y_train, split.cv_folds)))
    steps.append(("model", estimator))
    return balance.make_pipeline(steps, split.smote)


def _smote_report(y_train: pd.Series) -> dict:
    before = y_train.value_counts()
    return {
        "before": [{"label": str(k), "count": int(v)} for k, v in before.items()],
        # SMOTE's default strategy grows every class to the size of the largest one.
        "after": [{"label": str(k), "count": int(before.max())} for k in before.index],
    }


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
    split = prepare_split(df, target, features, problem_type, test_size, preprocessing, smote, cv_folds)
    estimator, spec, used_params = models.build_model(problem_type, model, params)
    options = resolve_options(spec, preprocessing)
    pipeline = build_pipeline(split, estimator, options)
    X_train, X_test, y_train, y_test = split.X_train, split.X_test, split.y_train, split.y_test

    cv_report = (
        cross_validate_pipeline(pipeline, X_train, y_train, problem_type, split.cv_folds) if split.cv_folds else None
    )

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
        features=split.numeric + split.categorical,
        numeric=split.numeric,
        categorical=split.categorical,
        classes=classes,
        model_label=spec["label"],
    )
    result = {
        "problem_type": problem_type,
        "model": spec["label"],
        "model_key": spec["key"],
        "params": used_params,
        "preprocessing": options.to_dict(),
        "outliers": split.outliers,
        "smote": _smote_report(y_train) if smote else None,
        "cv": cv_report,
        "target": target,
        "features": trained.features,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_size": test_size,
        "stratified": split.stratified,
        "classes": [str(c) for c in classes],
        "feature_importance": evaluate.feature_importance(pipeline, X_test, y_test, problem_type),
        "notes": split.notes,
        "seconds": time.perf_counter() - started,
        **evaluation,
    }
    result = to_py(result)
    result["better_than_guessing"] = quality.better_than_guessing(result)
    result["warnings"] = quality.after_training(result)
    return trained, result
