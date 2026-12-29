"""Leaderboard: same split and folds for every model, fair ranking, ties and skipped models."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import data, leaderboard, models, session, train
from fridai.data import DataError

FEATURES = ["color", "size", "weight"]


@pytest.fixture
def df(mixed_df):
    return data.clean_frame(mixed_df)


def row(key, mean, std=0.02, seconds=1.0):
    return {"key": key, "cv": {"accuracy": {"mean": mean, "std": std}}, "fit_seconds": seconds}


@pytest.mark.parametrize(
    "problem, target, metrics", [("classification", "label", ("accuracy", "f1_macro")), ("regression", "price", ("r2", "mae"))]
)
def test_compares_every_model_with_the_baseline(df, problem, target, metrics):
    out = leaderboard.compare(df, target, FEATURES, problem)
    json.dumps(out, allow_nan=False)
    assert {r["key"] for r in out["rows"]} == {s["key"] for s in models.MODELS[problem]}
    assert (out["primary"], out["secondary"]) == metrics and out["folds"] == 5
    means = [r["cv"][metrics[0]]["mean"] for r in out["rows"]]
    assert means == sorted(means, reverse=True)
    assert out["baseline"]["cv"][metrics[0]]["mean"] < means[0]
    for r in [*out["rows"], out["baseline"]]:
        assert set(r["cv"]) == set(r["test"]) == set(metrics) and r["fit_seconds"] > 0


@pytest.mark.parametrize("smote", [False, True])
def test_rows_match_training_that_model_alone(df, smote):
    out = leaderboard.compare(df, "label", FEATURES, "classification", smote=smote, preprocessing={"outliers": "cap"})
    for r in out["rows"]:
        _, alone = train.train(
            df, "label", FEATURES, "classification", model=r["key"], smote=smote, cv_folds=out["folds"],
            preprocessing={"outliers": "cap", "scaling": r["scaling"]},
        )
        assert r["test"]["accuracy"] == pytest.approx(alone["metrics"]["accuracy"])
        assert r["cv"]["accuracy"]["mean"] == pytest.approx(alone["cv"]["metrics"]["accuracy"]["mean"])
        assert r["cv"]["f1_macro"]["std"] == pytest.approx(alone["cv"]["metrics"]["f1_macro"]["std"])


def test_scaling_is_recommended_per_model_unless_chosen(df):
    auto = leaderboard.compare(df, "price", FEATURES, "regression")
    assert {r["key"]: r["scaling"] for r in auto["rows"]} == {
        s["key"]: s["scaling"] for s in models.MODELS["regression"]
    }
    forced = leaderboard.compare(df, "price", FEATURES, "regression", preprocessing={"scaling": "robust"})
    assert {r["scaling"] for r in forced["rows"]} == {"robust"}


def test_imbalanced_classes_are_ranked_by_f1_macro():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=400), "y": np.where(x > 1.2, "rare", "common")})
    for smote in (False, True):
        out = leaderboard.compare(df, "y", ["x", "z"], "classification", smote=smote)
        assert (out["primary"], out["secondary"]) == ("f1_macro", "accuracy")
        assert out["baseline"]["test"]["accuracy"] > 0.8  # still "always common", even with SMOTE


def test_slow_models_are_skipped_on_big_data(df, monkeypatch):
    monkeypatch.setattr(train, "SLOW_ROWS", 159)  # 160 training rows
    out = leaderboard.compare(df, "label", FEATURES, "classification")
    assert "svm" not in {r["key"] for r in out["rows"]}
    assert [s["key"] for s in out["skipped"]] == ["svm"] and "too slow" in out["skipped"][0]["reason"]
    monkeypatch.setattr(train, "SLOW_ROWS", 160)
    assert leaderboard.compare(df, "label", FEATURES, "classification")["skipped"] == []


def test_noise_has_no_winner():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "y": rng.normal(size=200)})
    out = leaderboard.compare(df, "y", ["a", "b"], "regression")
    assert out["verdict"] == "no_signal" and out["winner"] is None and out["suggested"] is None


def test_pick_best():
    base = row("baseline", 0.5, 0.0)
    clear = leaderboard.pick_best([row("svm", 0.9), row("logistic_regression", 0.8)], base, "accuracy")
    assert (clear["verdict"], clear["winner"], clear["tied"]) == ("winner", "svm", [])
    simple = leaderboard.pick_best(
        [row("svm", 0.9), row("random_forest", 0.89), row("logistic_regression", 0.885), row("gradient_boosting", 0.8)],
        base, "accuracy",
    )
    assert simple["verdict"] == "tie" and simple["winner"] is None
    assert simple["tied"] == ["svm", "random_forest", "logistic_regression"]
    assert (simple["suggested"], simple["suggested_reason"]) == ("logistic_regression", "simplest")
    fast = leaderboard.pick_best([row("svm", 0.9, seconds=3), row("random_forest", 0.89, seconds=1)], base, "accuracy")
    assert (fast["suggested"], fast["suggested_reason"]) == ("random_forest", "fastest")


def test_needs_enough_rows_per_class_for_cv(df):
    df.loc[:, "label"] = "no"
    df.loc[:1, "label"] = "yes"
    with pytest.raises(DataError, match="can't be compared fairly"):
        leaderboard.compare(df, "label", ["size"], "classification")


def test_session_runs_one_model_per_call():
    assert "Start a comparison" in json.loads(session.leaderboard_step("svm"))["error"]
    assert json.loads(session.load_sample("iris"))["ok"]
    config = {"target": "species", "features": ["petal_length", "sepal_width"], "problem_type": "classification"}
    pending = json.loads(session.leaderboard_start(json.dumps(config)))["data"]["pending"]
    assert pending[0] == "baseline" and len(pending) == 5
    assert "hasn't finished" in json.loads(session.leaderboard_result())["error"]
    for key in pending:
        assert json.loads(session.leaderboard_step(key))["ok"]
    out = json.loads(session.leaderboard_result())
    assert out["ok"] and len(out["data"]["rows"]) == 4
