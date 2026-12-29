"""Loading a CSV and profiling its data quality."""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .jsonsafe import to_py

PREVIEW_ROWS = 50
HIGH_MISSING = 0.4
HIGH_CARDINALITY = 50
DELIMITERS = (",", ";", "\t", "|")
_ID_NAME = re.compile(r"(^|[^a-z0-9])id$|^id[ _-]|^index$|^unnamed: ?0$", re.IGNORECASE)
# Names without a separator are only IDs if the rest is something that has IDs: "movieid", "userid".
_THINGS_WITH_ID = (
    "user|customer|client|cust|account|session|employee|staff|patient|student|teacher|passenger|person|member|contact|"
    "order|product|prod|item|sku|transaction|trans|invoice|payment|purchase|receipt|contract|policy|claim|loan|case|ticket|"
    "movie|film|show|episode|song|track|artist|album|video|photo|image|media|book|post|message|comment|email|file|document|"
    "doc|record|row|entry|device|sensor|machine|station|store|shop|branch|vendor|seller|buyer|supplier|merchant|company|"
    "team|group|class|course|school|department|dept|room|building|property|house|listing|booking|reservation|visit|trip|"
    "ride|driver|car|vehicle|flight|job|task|project|event|game|match|player|page|site|node|model|channel|campaign|"
    "category|region|country|city|location|parent|hospital|sample|subject|test|unique|p|u|uu|gu|rf"
)
_GLUED_ID = re.compile(rf"(?<![a-z])({_THINGS_WITH_ID})id$", re.IGNORECASE)
# Everyday words, so not even worth a note.
_WORDS_IN_ID = set(
    "acid aid amid android arid asteroid avid avoid bid braid candid centroid covid cuboid droid druid ellipsoid eyelid "
    "fluid forbid geoid grid hominid humid hybrid invalid kid laid lid lipid liquid madrid maid mid morbid opioid orchid "
    "outbid overbid overpaid paid placid plaid prepaid pyramid rabid raid rapid rebid repaid rigid said sigmoid skid solid "
    "splendid squid steroid thyroid timid trapezoid turbid typhoid underbid underpaid unpaid valid vivid void".split()
)


def _named_like_id(name: str) -> bool:
    if _ID_NAME.search(name) or re.search(r"[a-z]I[dD]$", name):  # user_id, Order ID, customerId
        return True
    return bool(_GLUED_ID.search(name))


def maybe_id(name: str, s: pd.Series) -> bool:
    """Whether the name could be an ID or not ("amountpaid", "highbid") and every value is different."""
    word = re.search(r"([a-z]+|[A-Z]+|[A-Z][a-z]+)$", name)
    if not word or not word.group().lower().endswith("id") or word.group().lower() in _WORDS_IN_ID:
        return False
    values = s.dropna()
    return len(values) > 0 and values.nunique() == len(values) and "id_like" not in column_warnings(name, s)


class DataError(ValueError):
    """A problem with the user's data that should be shown to them as-is."""


def detect_delimiter(text: str) -> str:
    """The most frequent of , ; tab | in the header line (comma if none appear).

    pandas' own sniffer can pick a letter as the delimiter on single-column files."""
    header = text.lstrip("﻿").splitlines()[0] if text.strip() else ""
    counts = {d: header.count(d) for d in DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def read_csv(text: str) -> pd.DataFrame:
    """Parse CSV text, detecting the delimiter (comma, semicolon, tab or pipe)."""
    if not text or not text.strip():
        raise DataError("The file is empty.")
    try:
        df = pd.read_csv(io.StringIO(text.lstrip("﻿")), sep=detect_delimiter(text))
    except Exception as exc:  # pandas raises many different parser errors
        raise DataError(f"Could not read the CSV: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise DataError("The dataset needs at least two columns (features and a target).")
    if df.shape[0] < 10:
        raise DataError("The dataset needs at least 10 rows to train a model.")
    return clean_frame(df)


def header_values(df: pd.DataFrame) -> list[str]:
    """Column names that look like values, because the file probably has no header row.

    Only numbers can be told apart, so a row of plain words goes unnoticed. Years and evenly
    spaced whole numbers (0, 1, 2...) are normal column names.
    """
    numbers = {}
    for name in df.columns:
        try:
            numbers[name] = float(name)
        except ValueError:
            continue
    values = list(numbers.values())
    if not values or not np.isfinite(values).all():
        return []
    if all(v.is_integer() for v in values):
        steps = set(np.diff(values))
        if all(1900 <= v <= 2100 for v in values) or (len(steps) == 1 and steps.pop() > 0):
            return []
    return list(numbers)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes so the rest of the pipeline sees only numeric or text columns."""
    df = df.copy()
    for col in df.columns:
        s = df[col]
        if ptypes.is_bool_dtype(s):
            df[col] = s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype("object")
        elif not ptypes.is_numeric_dtype(s) and not ptypes.is_datetime64_any_dtype(s):
            # Text columns: make them plain object with real NaN for missing values,
            # which every scikit-learn transformer handles.
            df[col] = s.astype("object").where(s.notna(), np.nan)
    return df


IQR_FACTOR = 1.5
MIN_UNIQUE_FOR_OUTLIERS = 6


def iqr_bounds(s: pd.Series) -> tuple[float, float] | None:
    """Tukey's rule: values outside Q1 - 1.5·IQR … Q3 + 1.5·IQR are outliers.

    Returns None for columns where the rule doesn't make sense: 5 or fewer distinct
    values (codes, counts, flags) or no spread at all."""
    if s.nunique(dropna=True) < MIN_UNIQUE_FOR_OUTLIERS:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return None
    return float(q1 - IQR_FACTOR * iqr), float(q3 + IQR_FACTOR * iqr)


def column_kind(s: pd.Series) -> str:
    if ptypes.is_datetime64_any_dtype(s):
        return "datetime"
    if ptypes.is_numeric_dtype(s) and not ptypes.is_bool_dtype(s):
        return "numeric"
    return "categorical"


def _is_id_like(name: str, s: pd.Series, kind: str) -> bool:
    non_null = s.dropna()
    if len(non_null) == 0:
        return False
    all_unique = non_null.nunique() == len(non_null)
    if not all_unique:
        return False
    if _named_like_id(name):
        return True
    if kind == "numeric" and ptypes.is_integer_dtype(non_null):
        diffs = np.diff(non_null.to_numpy())
        return len(diffs) > 0 and bool(np.all(diffs == 1))
    return kind == "categorical" and len(non_null) > 20


def column_warnings(name: str, s: pd.Series) -> list[str]:
    kind = column_kind(s)
    n = len(s)
    warnings: list[str] = []
    nunique = s.nunique(dropna=True)
    if nunique <= 1:
        warnings.append("constant")
    if n and s.isna().mean() > HIGH_MISSING:
        warnings.append("high_missing")
    if _is_id_like(name, s, kind):
        warnings.append("id_like")
    elif kind == "categorical" and nunique > HIGH_CARDINALITY:
        warnings.append("high_cardinality")
    if kind == "datetime":
        warnings.append("datetime")
    return warnings


def usable_as_feature(name: str, s: pd.Series) -> bool:
    """Whether a column should be selected as a feature by default."""
    blocking = {"constant", "id_like", "high_cardinality", "datetime"}
    return not blocking.intersection(column_warnings(name, s))


def profile_column(name: str, s: pd.Series) -> dict:
    kind = column_kind(s)
    n = len(s)
    missing = int(s.isna().sum())
    info: dict = {
        "name": name,
        "kind": kind,
        "dtype": str(s.dtype),
        "missing": missing,
        "missing_pct": (missing / n * 100) if n else 0.0,
        "unique": int(s.nunique(dropna=True)),
        "warnings": column_warnings(name, s),
        "default_feature": usable_as_feature(name, s),
    }
    if kind == "numeric":
        desc = s.describe()
        info["stats"] = {
            "mean": desc.get("mean"),
            "std": desc.get("std"),
            "min": desc.get("min"),
            "median": s.median(),
            "max": desc.get("max"),
        }
    else:
        top = s.value_counts(dropna=True).head(5)
        info["top_values"] = [{"value": str(k), "count": int(v)} for k, v in top.items()]
    return info


def profile(df: pd.DataFrame, name: str = "dataset") -> dict:
    """Summary of a dataset: size, quality and a per-column breakdown."""
    n_rows, n_cols = df.shape
    preview = df.head(PREVIEW_ROWS)
    return to_py(
        {
            "name": name,
            "rows": n_rows,
            "columns": n_cols,
            "missing_cells": int(df.isna().sum().sum()),
            "missing_pct": float(df.isna().sum().sum() / (n_rows * n_cols) * 100) if n_rows else 0.0,
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_mb": float(df.memory_usage(deep=True).sum() / 1024 / 1024),
            "column_info": [profile_column(c, df[c]) for c in df.columns],
            "preview": {
                "columns": list(df.columns),
                "rows": preview.to_numpy(dtype=object).tolist(),
            },
        }
    )
