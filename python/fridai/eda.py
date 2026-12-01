"""Exploratory analysis: per-column distributions, correlations, scatter data and outliers.

Every function returns chart-ready numbers (bins, quartiles, matrices, sampled points),
never images, so the UI can draw interactive charts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DataError, column_kind, column_warnings, iqr_bounds
from .jsonsafe import to_py

MAX_BINS = 30
TOP_CATEGORIES = 15
MAX_BOX_OUTLIERS = 300
MAX_SCATTER_POINTS = 2000
MAX_CORR_COLUMNS = 30
TOP_PAIRS = 10
# Colouring a scatter by category: only the first few hues stay distinguishable
# when every pair of colours can sit side by side, so the rest fold into "Other".
MAX_COLOR_GROUPS = 3


def _require(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise DataError(f"Unknown column '{col}'.")
    return df[col]


def _histogram(values: np.ndarray) -> dict:
    n_unique = len(np.unique(values))
    is_int = np.all(np.mod(values, 1) == 0)
    if is_int and n_unique <= MAX_BINS:
        # Discrete values (counts, ratings): one bar per value reads better than ranges.
        uniq, counts = np.unique(values, return_counts=True)
        return {"discrete": True, "values": uniq.tolist(), "counts": counts.tolist()}
    bins = int(min(MAX_BINS, max(5, np.ceil(np.sqrt(len(values))))))
    counts, edges = np.histogram(values, bins=bins)
    return {"discrete": False, "edges": edges.tolist(), "counts": counts.tolist()}


def describe_numeric(s: pd.Series) -> dict:
    values = s.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        raise DataError(f"'{s.name}' has no values to describe.")
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    bounds = iqr_bounds(s)
    if bounds:
        lo, hi = bounds
        inside = values[(values >= lo) & (values <= hi)]
        outliers = values[(values < lo) | (values > hi)]
    else:
        inside, outliers = values, np.array([])
    shown = outliers
    if len(shown) > MAX_BOX_OUTLIERS:
        shown = np.random.default_rng(0).choice(shown, MAX_BOX_OUTLIERS, replace=False)
    skew = float(s.skew()) if len(values) > 2 else 0.0
    return to_py(
        {
            "name": s.name,
            "kind": "numeric",
            "count": len(values),
            "missing": int(s.isna().sum()),
            "stats": {
                "mean": values.mean(),
                "median": median,
                "std": values.std(ddof=1) if len(values) > 1 else 0.0,
                "min": values.min(),
                "max": values.max(),
                "range": values.max() - values.min(),
                "skew": skew,
                "zeros": int((values == 0).sum()),
            },
            "shape": _describe_shape(skew),
            "histogram": _histogram(values),
            "box": {
                "q1": q1,
                "median": median,
                "q3": q3,
                # Whiskers end at the most extreme values still inside the IQR fences.
                "low": inside.min() if len(inside) else values.min(),
                "high": inside.max() if len(inside) else values.max(),
                "outliers": shown.tolist(),
            },
            "outliers": {
                "applies": bounds is not None,
                "count": len(outliers),
                "pct": len(outliers) / len(values) * 100,
                "lower": bounds[0] if bounds else None,
                "upper": bounds[1] if bounds else None,
            },
        }
    )


def _describe_shape(skew: float) -> str:
    if abs(skew) < 0.5:
        return "roughly symmetric"
    side = "right" if skew > 0 else "left"
    strength = "strongly" if abs(skew) >= 1 else "moderately"
    return f"{strength} skewed to the {side}"


def describe_categorical(s: pd.Series) -> dict:
    counts = s.value_counts(dropna=True)
    top = counts.head(TOP_CATEGORIES)
    other = int(counts.iloc[TOP_CATEGORIES:].sum())
    total = int(counts.sum())
    return to_py(
        {
            "name": s.name,
            "kind": "categorical",
            "count": total,
            "missing": int(s.isna().sum()),
            "unique": int(len(counts)),
            "categories": [{"value": str(k), "count": int(v), "pct": v / total * 100 if total else 0} for k, v in top.items()],
            "other": {"categories": max(0, len(counts) - TOP_CATEGORIES), "count": other},
        }
    )


def describe_column(df: pd.DataFrame, col: str) -> dict:
    s = _require(df, col)
    kind = column_kind(s)
    if kind == "numeric":
        return describe_numeric(s)
    if kind == "datetime":
        raise DataError(f"'{col}' is a date column; date charts aren't supported yet.")
    return describe_categorical(s)


def _strength(r: float) -> str:
    a = abs(r)
    if a >= 0.7:
        return "strong"
    if a >= 0.4:
        return "moderate"
    if a >= 0.1:
        return "weak"
    return "none"


def correlations(df: pd.DataFrame, method: str = "pearson") -> dict:
    if method not in ("pearson", "spearman"):
        raise DataError(f"Unknown correlation method '{method}'.")
    numeric = [
        c
        for c in df.columns
        if column_kind(df[c]) == "numeric"
        and df[c].nunique(dropna=True) > 1
        and "id_like" not in column_warnings(c, df[c])  # an ID's correlations are noise
    ]
    if len(numeric) < 2:
        raise DataError("Correlations need at least two numeric columns that vary.")
    truncated = len(numeric) > MAX_CORR_COLUMNS
    numeric = numeric[:MAX_CORR_COLUMNS]
    matrix = df[numeric].corr(method=method)
    pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            r = matrix.loc[a, b]
            if pd.notna(r):
                pairs.append({"a": a, "b": b, "r": float(r), "strength": _strength(float(r))})
    pairs.sort(key=lambda p: abs(p["r"]), reverse=True)
    return to_py(
        {
            "method": method,
            "columns": numeric,
            "matrix": matrix.round(4).to_numpy().tolist(),
            "top_pairs": pairs[:TOP_PAIRS],
            "truncated": truncated,
        }
    )


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None) -> dict:
    sx, sy = _require(df, x), _require(df, y)
    for s in (sx, sy):
        if column_kind(s) != "numeric":
            raise DataError(f"'{s.name}' is not numeric; scatter plots need numbers on both axes.")
    if x == y:
        raise DataError("Choose two different columns.")
    cols = [x, y] + ([color] if color else [])
    data = df[cols].dropna(subset=[x, y])
    if len(data) < 3:
        raise DataError("Not enough rows with both values to draw a scatter plot.")

    xs, ys = data[x].to_numpy(dtype=float), data[y].to_numpy(dtype=float)
    r = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 0 and ys.std() > 0 else 0.0
    slope, intercept = (np.polyfit(xs, ys, 1) if xs.std() > 0 else (0.0, float(ys.mean())))

    sampled = len(data) > MAX_SCATTER_POINTS
    if sampled:
        data = data.sample(MAX_SCATTER_POINTS, random_state=0)

    groups = []
    if color:
        sc = _require(df, color)
        if column_kind(sc) != "categorical":
            raise DataError(f"'{color}' isn't a category column, so it can't colour the points.")
        labels = data[color].astype(object).where(data[color].notna(), "(missing)").astype(str)
        top = labels.value_counts().index[:MAX_COLOR_GROUPS].tolist()
        labels = labels.where(labels.isin(top), "Other")
        for label in top + (["Other"] if (labels == "Other").any() else []):
            part = data[labels == label]
            groups.append({"label": label, "points": part[[x, y]].to_numpy(dtype=float).tolist()})
    else:
        groups.append({"label": "All rows", "points": data[[x, y]].to_numpy(dtype=float).tolist()})

    return to_py(
        {
            "x": x,
            "y": y,
            "color": color,
            "n": int(len(xs)),
            "sampled": sampled,
            "r": r,
            "strength": _strength(r),
            "trend": {"slope": float(slope), "intercept": float(intercept)},
            "groups": groups,
        }
    )


def outliers_overview(df: pd.DataFrame) -> dict:
    rows, skipped = [], []
    for col in df.columns:
        s = df[col]
        if column_kind(s) != "numeric":
            continue
        bounds = iqr_bounds(s)
        if bounds is None:
            skipped.append(col)
            continue
        lo, hi = bounds
        values = s.dropna()
        mask = (values < lo) | (values > hi)
        rows.append(
            {
                "column": col,
                "count": int(mask.sum()),
                "pct": float(mask.mean() * 100) if len(values) else 0.0,
                "lower": lo,
                "upper": hi,
                "below": int((values < lo).sum()),
                "above": int((values > hi).sum()),
            }
        )
    rows.sort(key=lambda r: r["count"], reverse=True)
    return to_py({"columns": rows, "skipped": skipped})
