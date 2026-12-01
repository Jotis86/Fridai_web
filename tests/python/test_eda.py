"""Block 2: exploratory analysis."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import data, eda, session
from fridai.data import DataError


@pytest.fixture
def df(mixed_df):
    out = data.clean_frame(mixed_df)
    out.loc[[3, 7], "weight"] = [500.0, -400.0]  # two clear outliers
    return out


def test_numeric_column_detail(df):
    d = eda.describe_column(df, "weight")
    assert d["kind"] == "numeric" and d["count"] == 200 and d["missing"] == 0
    assert d["stats"]["min"] == -400 and d["stats"]["max"] == 500
    box = d["box"]
    assert box["low"] <= box["q1"] <= box["median"] <= box["q3"] <= box["high"]
    assert box["high"] < 500 and 500 in box["outliers"] and -400 in box["outliers"]
    assert d["outliers"]["applies"] and d["outliers"]["count"] >= 2
    assert sum(d["histogram"]["counts"]) == 200
    assert len(d["histogram"]["edges"]) == len(d["histogram"]["counts"]) + 1
    json.dumps(d)


def test_numeric_column_with_missing_values(df):
    d = eda.describe_column(df, "size")
    assert d["missing"] == 12 and d["count"] == 188


def test_discrete_numeric_uses_one_bar_per_value():
    s = pd.Series([1, 2, 2, 3, 3, 3, 4, 5, 5, 6] * 5, name="rating")
    h = eda.describe_numeric(s)["histogram"]
    assert h["discrete"] and h["values"] == [1, 2, 3, 4, 5, 6] and sum(h["counts"]) == 50


def test_skew_description():
    right = pd.Series(np.random.default_rng(0).exponential(1, 500), name="x")
    assert "right" in eda.describe_numeric(right)["shape"]
    sym = pd.Series(np.random.default_rng(0).normal(0, 1, 500), name="x")
    assert eda.describe_numeric(sym)["shape"] == "roughly symmetric"


def test_categorical_column_detail(df):
    d = eda.describe_column(df, "color")
    assert d["kind"] == "categorical" and d["unique"] == 3 and d["missing"] == 9
    assert sum(c["count"] for c in d["categories"]) == d["count"] == 191
    assert d["other"] == {"categories": 0, "count": 0}


def test_categorical_folds_long_tail_into_other():
    s = pd.Series([f"c{i % 40}" for i in range(400)], name="code", dtype=object)
    d = eda.describe_categorical(s)
    assert len(d["categories"]) == eda.TOP_CATEGORIES
    assert d["other"]["categories"] == 25 and d["other"]["count"] == 250


def test_unknown_or_date_column(df):
    with pytest.raises(DataError, match="Unknown column"):
        eda.describe_column(df, "nope")
    dated = df.assign(when=pd.date_range("2024-01-01", periods=len(df)))
    with pytest.raises(DataError, match="date column"):
        eda.describe_column(dated, "when")


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlations(df, method):
    c = eda.correlations(df, method)
    # numeric columns that vary; the ID and constant columns are excluded
    assert c["columns"] == ["size", "weight", "price"]
    m = np.array(c["matrix"])
    assert m.shape == (3, 3) and np.allclose(np.diag(m), 1)
    assert np.allclose(m, m.T)
    top = c["top_pairs"][0]
    assert {top["a"], top["b"]} == {"size", "price"} and top["strength"] in {"strong", "moderate"}
    assert all(abs(a["r"]) >= abs(b["r"]) for a, b in zip(c["top_pairs"], c["top_pairs"][1:]))


def test_correlations_need_two_numeric_columns():
    with pytest.raises(DataError, match="at least two numeric"):
        eda.correlations(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}))


def test_scatter_with_trend_and_groups(df):
    s = eda.scatter(df, "size", "price", color="color")
    assert s["n"] == 188 and 0.5 < s["r"] <= 1 and s["trend"]["slope"] > 0
    labels = [g["label"] for g in s["groups"]]
    assert len(labels) <= eda.MAX_COLOR_GROUPS + 1  # top groups + "Other"
    assert sum(len(g["points"]) for g in s["groups"]) == 188
    json.dumps(s)


def test_scatter_folds_extra_categories_into_other():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300), "g": [f"g{i % 6}" for i in range(300)]})
    df["g"] = df["g"].astype(object)
    s = eda.scatter(df, "x", "y", color="g")
    assert [g["label"] for g in s["groups"]][-1] == "Other" and len(s["groups"]) == 4


def test_scatter_samples_large_data():
    rng = np.random.default_rng(0)
    big = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(size=5000)})
    s = eda.scatter(big, "x", "y")
    assert s["sampled"] and len(s["groups"][0]["points"]) == eda.MAX_SCATTER_POINTS and s["n"] == 5000


@pytest.mark.parametrize(
    "x, y, color, message",
    [("color", "price", None, "not numeric"), ("size", "size", None, "two different"), ("size", "price", "weight", "category column")],
)
def test_scatter_errors(df, x, y, color, message):
    with pytest.raises(DataError, match=message):
        eda.scatter(df, x, y, color)


def test_outliers_overview(df):
    o = eda.outliers_overview(df)
    by_col = {r["column"]: r for r in o["columns"]}
    assert by_col["weight"]["count"] >= 2 and by_col["weight"]["above"] >= 1 and by_col["weight"]["below"] >= 1
    assert "constant" in o["skipped"]  # too few distinct values for the IQR rule
    assert [r["count"] for r in o["columns"]] == sorted((r["count"] for r in o["columns"]), reverse=True)


def test_explore_matches_training_outlier_rule(df):
    """The Explore view and the training option must flag the same values."""
    from fridai.preprocess import handle_outliers

    _, _, report = handle_outliers(df[["weight"]], df["label"], ["weight"], "keep")
    assert report["columns"][0]["outliers"] == eda.outliers_overview(df)["columns"][0]["count"]


def test_session_explore_endpoints():
    assert json.loads(session.load_sample("churn"))["ok"]
    for raw in [
        session.explore_column("monthly_charges"),
        session.explore_column("contract"),
        session.correlations("pearson"),
        session.scatter("tenure_months", "monthly_charges", "contract"),
        session.scatter("tenure_months", "monthly_charges", ""),
        session.outliers_overview(),
    ]:
        out = json.loads(raw)
        assert out["ok"], out
