"""Single-row prediction and the schema the UI uses to build its input form."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .data import DataError
from .jsonsafe import to_py
from .train import CLASSIFICATION, TrainedModel

MAX_OPTIONS = 200
WHAT_IF_POINTS = 40
WHAT_IF_MAX_CATEGORIES = 20
WHAT_IF_MAX_CLASSES = 3


def _round_sig(x: float, digits: int = 4) -> float:
    """Round to significant digits without scientific notation (64.1999999 -> 64.2)."""
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, max(0, digits - 1 - math.floor(math.log10(abs(x)))))


def input_schema(df: pd.DataFrame, trained: TrainedModel) -> list[dict]:
    """One entry per feature: numeric range/default or the categorical options."""
    fields = []
    for name in trained.features:
        s = df[name]
        if name in trained.numeric:
            non_null = s.dropna()
            is_int = bool(ptypes.is_integer_dtype(s)) or bool(
                len(non_null) and np.all(np.mod(non_null.to_numpy(dtype=float), 1) == 0)
            )
            median = float(non_null.median()) if len(non_null) else 0.0
            fields.append(
                {
                    "name": name,
                    "kind": "numeric",
                    "integer": is_int,
                    "min": non_null.min() if len(non_null) else None,
                    "max": non_null.max() if len(non_null) else None,
                    "default": round(median) if is_int else _round_sig(median),
                }
            )
        else:
            counts = s.value_counts(dropna=True)
            fields.append(
                {
                    "name": name,
                    "kind": "categorical",
                    "options": [str(v) for v in counts.index[:MAX_OPTIONS]],
                    "default": str(counts.index[0]) if len(counts) else None,
                }
            )
    return to_py(fields)


def _row_frame(trained: TrainedModel, values: dict) -> pd.DataFrame:
    row: dict = {}
    for name in trained.features:
        raw = values.get(name)
        if name in trained.numeric:
            if raw is None or raw == "":
                row[name] = np.nan
            else:
                try:
                    row[name] = float(raw)
                except (TypeError, ValueError) as exc:
                    raise DataError(f"'{name}' must be a number.") from exc
        else:
            row[name] = np.nan if raw is None or raw == "" else str(raw)
    frame = pd.DataFrame([row], columns=trained.features)
    for name in trained.categorical:
        frame[name] = frame[name].astype("object")
    return frame


def predict_one(trained: TrainedModel, values: dict) -> dict:
    frame = _row_frame(trained, values)
    prediction = trained.pipeline.predict(frame)[0]
    result: dict = {"prediction": prediction}
    if trained.problem_type == CLASSIFICATION:
        result["prediction"] = str(prediction)
        proba = trained.pipeline.predict_proba(frame)[0]
        result["probabilities"] = sorted(
            ({"label": str(c), "probability": float(p)} for c, p in zip(trained.classes, proba)),
            key=lambda item: item["probability"],
            reverse=True,
        )
    return to_py(result)


def what_if(df: pd.DataFrame, trained: TrainedModel, values: dict, feature: str) -> dict:
    """Sweep one feature across its observed range, holding the others at `values`.

    Numeric features use evenly spaced points between the 1st and 99th percentile
    (every integer when there are few); categorical features use each category.
    """
    if feature not in trained.features:
        raise DataError(f"'{feature}' is not one of the model's columns.")
    base = _row_frame(trained, values)
    s = df[feature].dropna()
    if len(s) == 0:
        raise DataError(f"'{feature}' has no values to vary.")

    if feature in trained.numeric:
        kind = "numeric"
        lo, hi = np.percentile(s.to_numpy(dtype=float), [1, 99])
        if lo == hi:
            lo, hi = float(s.min()), float(s.max())
        integer = bool(np.all(np.mod(s.to_numpy(dtype=float), 1) == 0))
        if integer and hi - lo + 1 <= WHAT_IF_POINTS:
            grid = np.arange(int(lo), int(hi) + 1, dtype=float)
        else:
            grid = np.linspace(lo, hi, WHAT_IF_POINTS)
            if integer:
                grid = np.unique(np.round(grid))
        grid_values: list = grid.tolist()
    else:
        kind = "categorical"
        grid_values = [str(v) for v in s.value_counts().index[:WHAT_IF_MAX_CATEGORIES]]

    frame = pd.concat([base] * len(grid_values), ignore_index=True)
    frame[feature] = pd.Series(grid_values, dtype=float if kind == "numeric" else "object")
    current = base.iloc[0][feature]
    result: dict = {
        "feature": feature,
        "kind": kind,
        "values": grid_values,
        "current": None if pd.isna(current) else (float(current) if kind == "numeric" else str(current)),
    }
    if trained.problem_type == CLASSIFICATION:
        proba = trained.pipeline.predict_proba(frame)
        base_proba = trained.pipeline.predict_proba(base)[0]
        classes = [str(c) for c in trained.classes]
        # Two classes mirror each other, so one curve says it all. Otherwise show the
        # most likely classes for the current case.
        order = np.argsort(base_proba)[::-1]
        keep = order[:1] if len(classes) == 2 else order[:WHAT_IF_MAX_CLASSES]
        result["series"] = [{"label": classes[i], "values": proba[:, i].tolist()} for i in keep]
        result["predicted"] = [str(p) for p in trained.pipeline.predict(frame)]
    else:
        result["series"] = [{"label": trained.target, "values": trained.pipeline.predict(frame).astype(float).tolist()}]
    return to_py(result)
