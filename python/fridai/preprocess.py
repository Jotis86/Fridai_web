"""Preprocessing as a scikit-learn pipeline, so it is fitted on the training split only
and applied identically at prediction time (no leakage, no hand-rolled encoders).

Only stock scikit-learn classes are used, so a pickled model can be loaded anywhere
without the fridai package.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from .data import DataError, column_kind

SCALERS = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
NUMERIC_IMPUTE = ("median", "mean")
ENCODINGS = ("onehot", "ordinal")
OUTLIERS = ("keep", "cap", "remove")
IQR_FACTOR = 1.5


@dataclass(frozen=True)
class PreprocessOptions:
    numeric_impute: str = "median"
    scaling: str = "none"
    encoding: str = "onehot"
    outliers: str = "keep"

    @classmethod
    def from_dict(cls, raw: dict | None) -> "PreprocessOptions":
        opts = cls(**{k: v for k, v in (raw or {}).items() if k in cls.__dataclass_fields__})
        checks = [
            ("numeric_impute", NUMERIC_IMPUTE),
            ("scaling", tuple(SCALERS)),
            ("encoding", ENCODINGS),
            ("outliers", OUTLIERS),
        ]
        for field, allowed in checks:
            if getattr(opts, field) not in allowed:
                raise DataError(f"Unknown {field.replace('_', ' ')} option '{getattr(opts, field)}'.")
        return opts

    def to_dict(self) -> dict:
        return asdict(self)


def split_feature_kinds(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric = [f for f in features if column_kind(df[f]) == "numeric"]
    categorical = [f for f in features if column_kind(df[f]) == "categorical"]
    return numeric, categorical


def build_preprocessor(
    numeric: list[str], categorical: list[str], options: PreprocessOptions | None = None
) -> ColumnTransformer:
    """Numeric: impute (+ optional scaling). Categorical: impute + one-hot or ordinal codes."""
    options = options or PreprocessOptions()
    transformers = []
    if numeric:
        steps = [("impute", SimpleImputer(strategy=options.numeric_impute, keep_empty_features=True))]
        scaler = SCALERS[options.scaling]
        if scaler is not None:
            steps.append(("scale", scaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        if options.encoding == "onehot":
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        else:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("encode", encoder),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def handle_outliers(
    X: pd.DataFrame, y: pd.Series, numeric: list[str], mode: str
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Detect values outside Q1 - 1.5·IQR … Q3 + 1.5·IQR, then keep, cap or drop them.

    Applied to the training split only: the test set and new predictions are left as they
    are, so the evaluation reflects real data.
    """
    report = {"mode": mode, "columns": [], "rows_removed": 0, "values_capped": 0}
    if not numeric:
        return X, y, report
    original = X
    X = X.copy()
    drop = pd.Series(False, index=X.index)
    for col in numeric:
        s = X[col]
        if s.nunique(dropna=True) <= 5:
            continue  # few distinct values: likely a code or count, not a measurement
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0:
            continue
        lo, hi = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
        mask = (s < lo) | (s > hi)
        count = int(mask.sum())
        if not count:
            continue
        report["columns"].append({"column": col, "outliers": count, "lower": float(lo), "upper": float(hi)})
        if mode == "cap":
            X[col] = s.clip(lo, hi)
            report["values_capped"] += count
        else:
            drop |= mask
    if mode == "keep":
        return original, y, report  # detected and reported, nothing changed
    if mode == "remove" and drop.any():
        if (~drop).sum() < max(10, 0.5 * len(X)):
            raise DataError(
                "Removing outliers would discard more than half of the training rows. "
                "Try capping them instead."
            )
        report["rows_removed"] = int(drop.sum())
        X, y = X[~drop], y[~drop]
    return X, y, report
