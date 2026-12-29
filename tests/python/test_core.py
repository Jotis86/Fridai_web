import json

import numpy as np
import pandas as pd
import pytest

from fridai import data, models, predict, samples, session, train
from fridai.data import DataError


def csv_text(df: pd.DataFrame, sep: str = ",") -> str:
    return df.to_csv(index=False, sep=sep)


# --- data -------------------------------------------------------------------


@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_read_csv_sniffs_delimiter(mixed_df, sep):
    df = data.read_csv(csv_text(mixed_df, sep))
    assert list(df.columns) == list(mixed_df.columns)
    assert len(df) == len(mixed_df)


@pytest.mark.parametrize(
    "text, message",
    [("", "empty"), ("a\n1\n2\n", "two columns"), ("a,b\n1,2\n", "10 rows")],
)
def test_read_csv_rejects_bad_input(text, message):
    with pytest.raises(DataError, match=message):
        data.read_csv(text)


def test_profile_flags_quality_issues(mixed_df):
    prof = data.profile(data.clean_frame(mixed_df), "test")
    cols = {c["name"]: c for c in prof["column_info"]}
    assert prof["rows"] == 200 and prof["columns"] == 7
    assert "id_like" in cols["id"]["warnings"] and not cols["id"]["default_feature"]
    assert "constant" in cols["constant"]["warnings"]
    assert cols["size"]["kind"] == "numeric" and cols["size"]["missing"] == 12
    assert cols["color"]["kind"] == "categorical" and cols["color"]["default_feature"]
    assert prof["missing_cells"] == 12 + 9
    json.dumps(prof)  # must be JSON-serialisable (no NaN, no numpy types)
    assert len(prof["preview"]["rows"]) == data.PREVIEW_ROWS


def test_suggest_problem_type(mixed_df):
    assert train.suggest_problem_type(mixed_df["label"]) == "classification"
    assert train.suggest_problem_type(mixed_df["price"]) == "regression"
    assert train.suggest_problem_type(pd.Series([1, 2, 3] * 10)) == "classification"


# --- training ---------------------------------------------------------------


def test_train_classification_beats_baseline(mixed_df):
    df = data.clean_frame(mixed_df)
    trained, result = train.train(df, "label", ["color", "size", "weight"], "classification")
    assert result["n_train"] + result["n_test"] == 200
    assert result["metrics"]["accuracy"] > result["baseline"]["accuracy"]
    assert result["confusion_matrix"]["labels"] == ["no", "yes"]
    assert sum(map(sum, result["confusion_matrix"]["matrix"])) == result["n_test"]
    importance = {i["feature"]: i["importance"] for i in result["feature_importance"]["items"]}
    assert set(importance) == {"color", "size", "weight"}  # scored on the original columns
    assert importance["size"] > importance["weight"]  # size drives the label, weight is noise
    json.dumps(result)


@pytest.mark.parametrize("model", [spec["key"] for spec in models.MODELS["classification"]])
@pytest.mark.parametrize(
    "labels, shown",
    [
        ((0, 1), ["0", "1"]),
        ((1, 2), ["1", "2"]),
        ((1.0, 2.0), ["1", "2"]),
        ((-1, 1), ["-1", "1"]),
        ((0, 1, 2), ["0", "1", "2"]),
        ((10, 20, 30, 40), ["10", "20", "30", "40"]),
        ((False, True), ["False", "True"]),
        (("a", "b"), ["a", "b"]),
    ],
    ids=str,
)
def test_every_classifier_accepts_any_kind_of_label(model, labels, shown):
    # Each class sits around its own value of x (0, 10, 20...), so it's easy to learn.
    n = 200
    rng = np.random.default_rng(0)
    which = rng.integers(0, len(labels), n)
    df = pd.DataFrame({"x": which * 10 + rng.normal(size=n), "z": rng.normal(size=n), "y": np.array(labels)[which]})
    assert json.loads(session.load_csv(df.to_csv(index=False), "labels.csv"))["ok"]
    config = {"target": "y", "features": ["x", "z"], "problem_type": "classification", "model": model, "cv_folds": 3}
    out = json.loads(session.train(json.dumps(config)))
    assert out["ok"], out
    result = out["data"]
    assert result["classes"] == result["confusion_matrix"]["labels"] == shown
    assert result["baseline"]["value"] in shown
    majority = next(c for c in result["per_class"] if c["label"] == result["baseline"]["value"])
    assert result["baseline"]["accuracy"] == pytest.approx(majority["support"] / result["n_test"])
    assert result["metrics"]["accuracy"] > 0.9 > result["baseline"]["accuracy"]
    for i, label in enumerate(shown):
        prediction = json.loads(session.predict(json.dumps({"x": i * 10, "z": 0})))["data"]
        assert str(prediction["prediction"]) == label
        assert {p["label"] for p in prediction["probabilities"]} == set(shown)


def test_train_regression(mixed_df):
    df = data.clean_frame(mixed_df)
    _, result = train.train(df, "price", ["size", "weight", "color"], "regression")
    assert result["metrics"]["r2"] > 0.7
    assert result["metrics"]["mae"] < result["baseline"]["mae"]
    assert len(result["scatter"]["actual"]) == result["n_test"]
    json.dumps(result)


def test_train_drops_missing_targets(mixed_df):
    df = data.clean_frame(mixed_df)
    df.loc[:9, "label"] = np.nan
    _, result = train.train(df, "label", ["size", "weight"], "classification")
    assert result["n_train"] + result["n_test"] == 190
    assert any("Dropped 10 rows" in note for note in result["notes"])


def test_train_ignores_target_in_features(mixed_df):
    df = data.clean_frame(mixed_df)
    _, result = train.train(df, "label", ["label", "size"], "classification")
    assert result["features"] == ["size"]


@pytest.mark.parametrize(
    "target, features, problem, message",
    [
        ("label", [], "classification", "at least one feature"),
        ("label", ["size"], "regression", "not numeric"),
        ("constant", ["size"], "classification", "only one class"),
        ("nope", ["size"], "classification", "Unknown target"),
    ],
)
def test_train_validation_errors(mixed_df, target, features, problem, message):
    with pytest.raises(DataError, match=message):
        train.train(data.clean_frame(mixed_df), target, features, problem)


# --- prediction -------------------------------------------------------------


def test_predict_handles_unseen_and_missing_values(mixed_df):
    df = data.clean_frame(mixed_df)
    trained, _ = train.train(df, "label", ["color", "size", "weight"], "classification")
    schema = predict.input_schema(df, trained)
    assert {f["name"] for f in schema} == {"color", "size", "weight"}
    out = predict.predict_one(trained, {"color": "purple", "size": "", "weight": 50})
    assert out["prediction"] in {"yes", "no"}
    assert sum(p["probability"] for p in out["probabilities"]) == pytest.approx(1.0)
    weight = next(f for f in schema if f["name"] == "weight")
    assert len(str(weight["default"]).split(".")[-1]) <= 3  # rounded, not 49.81234567...
    with pytest.raises(DataError, match="must be a number"):
        predict.predict_one(trained, {"color": "red", "size": "abc", "weight": 50})


# --- samples & session (the worker's entry points) --------------------------


@pytest.mark.parametrize("key", list(samples.SAMPLES))
def test_samples_train_end_to_end(key):
    prof = json.loads(session.load_sample(key))
    assert prof["ok"], prof
    meta = samples.SAMPLES[key]
    features = [
        c["name"]
        for c in prof["data"]["column_info"]
        if c["default_feature"] and c["name"] != meta["target"]
    ]
    assert "customer_id" not in features
    assert prof["data"]["suggested_problem_types"][meta["target"]] == meta["task"]
    res = json.loads(
        session.train(
            json.dumps({"target": meta["target"], "features": features, "problem_type": meta["task"]})
        )
    )
    assert res["ok"], res
    values = {f["name"]: f["default"] for f in res["data"]["input_schema"]}
    pred = json.loads(session.predict(json.dumps(values)))
    assert pred["ok"], pred


def test_session_reports_errors_as_messages():
    out = json.loads(session.load_csv("a,b\n1,2\n", "tiny.csv"))
    assert out == {"ok": False, "error": "The dataset needs at least 10 rows to train a model."}


# --- what-if ----------------------------------------------------------------


def test_what_if_numeric_classification(mixed_df):
    df = data.clean_frame(mixed_df)
    trained, _ = train.train(df, "label", ["color", "size", "weight"], "classification")
    out = predict.what_if(df, trained, {"color": "green", "size": 8, "weight": 50}, "size")
    assert out["kind"] == "numeric" and out["current"] == 8
    assert len(out["values"]) == predict.WHAT_IF_POINTS and out["values"] == sorted(out["values"])
    assert len(out["series"]) == 1  # binary: one curve is enough
    probs = out["series"][0]["values"]
    assert len(probs) == len(out["values"]) and all(0 <= p <= 1 for p in probs)
    # label is "yes" when size > 12, so the curve must change across the range
    assert set(out["predicted"]) == {"yes", "no"}
    json.dumps(out)


def test_what_if_categorical_and_regression(mixed_df):
    df = data.clean_frame(mixed_df)
    trained, _ = train.train(df, "price", ["color", "size", "weight"], "regression")
    out = predict.what_if(df, trained, {"color": "red", "size": 10, "weight": 50}, "color")
    assert out["kind"] == "categorical" and set(out["values"]) == {"red", "green", "blue"}
    assert out["series"][0]["label"] == "price" and len(out["series"][0]["values"]) == 3
    sweep = predict.what_if(df, trained, {"color": "red", "size": 10, "weight": 50}, "size")["series"][0]["values"]
    assert sweep[-1] > sweep[0]  # price grows with size


def test_what_if_multiclass_keeps_top_classes():
    from fridai import samples

    df = samples.load_sample("iris")
    trained, _ = train.train(df, "species", ["sepal_length", "sepal_width", "petal_length", "petal_width"], "classification")
    values = {"sepal_length": 5.8, "sepal_width": 3, "petal_length": 4.35, "petal_width": 1.3}
    out = predict.what_if(df, trained, values, "petal_length")
    assert len(out["series"]) == 3
    assert all(abs(sum(v) - 1) < 1e-6 for v in zip(*(s["values"] for s in out["series"])))


def test_what_if_integer_feature_uses_each_value(mixed_df):
    df = data.clean_frame(mixed_df).assign(rating=np.arange(200) % 5 + 1)
    trained, _ = train.train(df, "label", ["size", "rating"], "classification")
    out = predict.what_if(df, trained, {"size": 10, "rating": 3}, "rating")
    assert out["values"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_what_if_unknown_feature(mixed_df):
    df = data.clean_frame(mixed_df)
    trained, _ = train.train(df, "label", ["size"], "classification")
    with pytest.raises(DataError, match="not one of the model's columns"):
        predict.what_if(df, trained, {"size": 10}, "weight")
