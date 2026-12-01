"""Preprocessing as a scikit-learn pipeline, so it is fitted on the training split only
and applied identically at prediction time (no leakage, no hand-rolled encoders)."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import column_kind


def split_feature_kinds(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric = [f for f in features if column_kind(df[f]) == "numeric"]
    categorical = [f for f in features if column_kind(df[f]) == "categorical"]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Impute numeric columns with the median; impute + one-hot encode categorical ones."""
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))]),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def output_feature_owners(preprocessor: ColumnTransformer) -> list[str]:
    """For each column the fitted preprocessor outputs, the original column it came from."""
    owners: list[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            owners.extend(columns)
        elif name == "cat":
            onehot = transformer.named_steps["onehot"]
            for col, cats in zip(columns, onehot.categories_):
                owners.extend([col] * len(cats))
    return owners
