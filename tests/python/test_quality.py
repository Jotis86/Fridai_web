"""Data-quality warnings: each one fires on a clear case and stays quiet on honest data."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import data, models, quality, samples, session, train

N = 300


def codes(warnings):
    return [w["code"] for w in warnings]


@pytest.fixture
def frame():
    """Honest data: x drives both targets, with plenty of noise."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=N)
    return pd.DataFrame(
        {
            "x": x,
            "z": rng.normal(size=N),
            "group": rng.choice(["a", "b", "c"], N).astype(object),
            "label": np.where(x + rng.normal(size=N) > 0, "yes", "no").astype(object),
            "amount": 10 * x + rng.normal(0, 5, N),
        }
    )


def before(df, target="label", features=("x", "z", "group"), problem="classification", test_size=0.2, smote=False):
    out = quality.before_training(df, target, list(features), problem, test_size, smote)
    json.dumps(out, allow_nan=False)
    for w in out:
        assert set(w) == {"severity", "code", "message", "columns"} and w["severity"] in {"high", "medium"}
    return out


# --- no false positives -------------------------------------------------------


def test_honest_data_is_quiet(frame):
    assert before(frame) == []
    assert before(frame, "amount", problem="regression") == []


@pytest.mark.parametrize("key", list(samples.SAMPLES))
def test_samples_are_quiet_before_and_after(key):
    df, meta = samples.load_sample(key), samples.SAMPLES[key]
    features = [c for c in df if c != meta["target"] and data.usable_as_feature(c, df[c])]
    assert before(df, meta["target"], features, meta["task"]) == []
    for spec in models.MODELS[meta["task"]]:
        _, result = train.train(df, meta["target"], features, meta["task"], model=spec["key"], cv_folds=5)
        assert result["warnings"] == [], spec["key"]


def test_unique_measurements_are_not_ids(frame):
    frame["salary"] = np.random.default_rng(1).permutation(np.arange(N) * 7 + 1000)  # unique integers
    assert before(frame, features=["x", "salary"]) == []


# --- leakage ------------------------------------------------------------------


@pytest.mark.parametrize(
    "leak",
    [
        lambda d: d["label"].map({"yes": 1, "no": 0}),  # recoded target
        lambda d: d["label"].map({"yes": "closed", "no": "open"}),
        lambda d: d["z"].where(d["label"] == "yes"),  # only filled in for one class
        lambda d: np.where(d["label"] == "yes", 0, np.where(d["z"] > 0, 5, -5)),  # not monotonic
    ],
)
def test_leakage_in_classification(frame, leak):
    frame["leak"] = leak(frame)
    out = before(data.clean_frame(frame), features=["x", "z", "leak"])
    assert codes(out) == ["possible_leakage"] and out[0]["columns"] == ["leak"] and out[0]["severity"] == "high"


def test_leakage_in_regression(frame):
    frame["cents"] = frame["amount"] * 100 + 3
    frame["curve"] = np.exp(frame["amount"] / 5)  # monotonic, not linear
    out = before(frame, "amount", ["x", "cents", "curve"], "regression")
    assert [w["columns"] for w in out] == [["cents"], ["curve"]]
    frame["amount"] = frame["group"].map({"a": 1.0, "b": 5.0, "c": 20.0}) + frame["z"] * 0.01
    out = before(frame, "amount", ["x", "group"], "regression")
    assert codes(out) == ["possible_leakage"] and out[0]["columns"] == ["group"]


def test_strong_but_honest_predictor_is_not_leakage(frame):
    rng = np.random.default_rng(2)
    flip = rng.random(N) < 0.04
    frame["strong"] = np.where(flip, frame["label"] != "yes", frame["label"] == "yes").astype(int)  # 96% right
    assert before(frame, features=["x", "strong"]) == []


def test_no_leakage_verdict_on_tiny_data(frame):
    small = frame.head(40).assign(leak=lambda d: (d["label"] == "yes").astype(int))
    assert "possible_leakage" not in codes(before(small, features=["leak"]))


# --- IDs, imbalance, few rows -------------------------------------------------


def test_id_columns(frame):
    frame["row"] = np.arange(N)
    frame["email"] = [f"user{i // 2 if i < 10 else i}@x.com" for i in range(N)]  # a few repeats
    out = before(data.clean_frame(frame), features=["x", "row", "email"])
    assert codes(out) == ["id_feature"] and out[0]["columns"] == ["row", "email"]


def test_imbalance_only_without_smote(frame):
    frame["label"] = np.where(np.arange(N) % 12 == 0, "rare", "common")
    out = before(frame)
    assert codes(out) == ["class_imbalance"]
    assert "F1 (macro)" in out[0]["message"] and "92%" in out[0]["message"]
    assert before(frame, smote=True) == []


def test_few_rows(frame):
    small = frame.head(24)
    out = before(small, features=["x", "z", "group"])
    assert set(codes(out)) == {"few_rows_per_feature", "few_test_rows_per_class"}
    assert codes(before(small, "amount", ["x"], "regression")) == []


def test_invalid_setups_return_nothing(frame):
    frame["constant"] = 1
    assert before(frame, features=[]) == []
    assert before(frame, "nope") == []
    assert before(frame, "constant") == []
    assert before(frame, "label", problem="regression") == []


# --- after training -----------------------------------------------------------


def test_dominant_feature_after_training(frame):
    frame["leak"] = (frame["label"] == "yes").astype(int)
    _, result = train.train(frame, "label", ["x", "z", "leak"], "classification")
    assert codes(result["warnings"]) == ["dominant_feature"] and result["warnings"][0]["columns"] == ["leak"]


@pytest.mark.parametrize("target, problem", [("coin", "classification"), ("noise", "regression")])
def test_no_better_than_baseline(frame, target, problem):
    rng = np.random.default_rng(5)
    frame["coin"], frame["noise"] = rng.choice(["h", "t"], N, p=[0.8, 0.2]), rng.normal(size=N)
    # Linear models: on noise they fall back to the majority class or the mean.
    model = "logistic_regression" if problem == "classification" else "linear_regression"
    _, result = train.train(frame, target, ["x", "z"], problem, model=model)
    assert "not_better_than_baseline" in codes(result["warnings"])


def fake_result(**changes):
    result = {
        "problem_type": "classification",
        "target": "y",
        "classes": ["a", "b"],
        "metrics": {"accuracy": 0.8, "balanced_accuracy": 0.8, "f1_macro": 0.8},
        "baseline": {"accuracy": 0.5, "value": "a"},
        "per_class": [{"support": 50}, {"support": 50}],
        "feature_importance": {"items": []},
        "preprocessing": {"outliers": "keep"},
        "cv": {"primary": "accuracy", "metrics": {"accuracy": {"mean": 0.82, "std": 0.02}}},
    }
    return {**result, **changes}


def test_test_score_well_below_cv():
    def cv(mean, std):
        return {"primary": "accuracy", "metrics": {"accuracy": {"mean": mean, "std": std}}}

    assert quality.after_training(fake_result()) == []
    assert codes(quality.after_training(fake_result(cv=cv(0.95, 0.02)))) == ["test_below_cv"]
    assert quality.after_training(fake_result(cv=cv(0.95, 0.06))) == []  # within 3 std
    assert quality.after_training(fake_result(cv=cv(0.88, 0.01))) == []  # less than 10 points
    assert quality.after_training(fake_result(cv=None)) == []
    capped = quality.after_training(fake_result(cv=cv(0.95, 0.02), preprocessing={"outliers": "remove"}))
    assert "Outliers were only treated" in capped[0]["message"]


def test_misleading_accuracy_and_useful_imbalanced_models():
    rare = {"baseline": {"accuracy": 0.95, "value": "a"}, "per_class": [{"support": 95}, {"support": 5}], "cv": None}
    lazy = fake_result(metrics={"accuracy": 0.95, "balanced_accuracy": 0.5, "f1_macro": 0.49}, **rare)
    assert codes(quality.after_training(lazy)) == ["not_better_than_baseline", "accuracy_misleading"]
    # Loses on accuracy but finds the rare class: useful, so not "no better than baseline".
    useful = fake_result(metrics={"accuracy": 0.9, "balanced_accuracy": 0.85, "f1_macro": 0.7}, **rare)
    assert codes(quality.after_training(useful)) == ["accuracy_misleading"]


def test_columns_are_scored_once_per_dataset(frame, monkeypatch):
    calls = []
    score = quality.single_feature_score
    monkeypatch.setattr(quality, "single_feature_score", lambda x, y, p: calls.append(x.name) or score(x, y, p))
    cache = {}
    for features in (["x"], ["x", "z"], ["z"]):
        quality.before_training(frame, "label", features, "classification", 0.2, cache=cache)
    assert calls == ["x", "z"]
    quality.before_training(frame, "amount", ["x"], "regression", 0.2, cache=cache)  # another target
    assert calls == ["x", "z", "x"]


def test_session_quality_check():
    session.load_sample("iris")
    session.quality_check(json.dumps({"target": "species", "features": ["petal_width"], "problem_type": "classification"}))
    assert session._state["leak_scores"]
    assert json.loads(session.load_sample("churn"))["ok"]
    config = {"target": "churn", "features": ["customer_id", "contract"], "problem_type": "classification", "test_size": 0.2}
    out = json.loads(session.quality_check(json.dumps(config)))
    assert out["ok"] and codes(out["data"]["warnings"]) == ["id_feature"]
    assert {key[0] for key in session._state["leak_scores"]} == {"churn"}  # iris scores were dropped
