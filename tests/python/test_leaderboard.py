"""Leaderboard: same split and folds for every model, fair ranking, ties and skipped models."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import balance, data, leaderboard, models, samples, session, train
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
    monkeypatch.setitem(train.SLOW_ROWS, "classification", 159)  # 160 training rows
    out = leaderboard.compare(df, "label", FEATURES, "classification")
    assert "svm" not in {r["key"] for r in out["rows"]}
    assert [s["key"] for s in out["skipped"]] == ["svm"] and "too slow" in out["skipped"][0]["reason"]
    monkeypatch.setitem(train.SLOW_ROWS, "classification", 160)
    assert leaderboard.compare(df, "label", FEATURES, "classification")["skipped"] == []


def test_svm_limits_depend_on_the_task(df):
    assert train.SLOW_ROWS == {"classification": 3000, "regression": 5000}
    big = pd.concat([df] * 25, ignore_index=True)  # 4,000 training rows
    assert leaderboard.Comparison(big, "label", FEATURES, "classification").skipped == ["svm"]
    assert leaderboard.Comparison(big, "price", FEATURES, "regression").skipped == []


@pytest.mark.parametrize(
    "problem, key, rows, columns, classes, measured",  # seconds in Pyodide, see estimate_seconds
    [
        ("regression", "random_forest", 3000, 20, 1, 13.47),
        ("regression", "random_forest", 1000, 5, 1, 1.39),
        ("regression", "gradient_boosting", 3000, 20, 1, 4.92),
        ("regression", "svm", 5000, 20, 1, 4.63),
        ("classification", "random_forest", 3000, 20, 2, 3.55),
        ("classification", "gradient_boosting", 1000, 100, 2, 7.50),
        ("classification", "gradient_boosting", 1000, 20, 4, 6.73),
        ("classification", "svm", 3000, 20, 2, 6.25),
    ],
)
def test_time_estimate_matches_the_measurements(problem, key, rows, columns, classes, measured):
    assert leaderboard.estimate_seconds(problem, key, rows, columns, classes, 5) == pytest.approx(measured, rel=0.25)


@pytest.mark.parametrize(
    "key, rows, classes, measured",  # seconds in Pyodide for 5 fits; rows include the ones SMOTE adds
    [
        ("svm", 4800, 2, 14.8),
        ("svm", 2880, 3, 5.9),
        ("svm", 20907, 9, 225.3),
        ("random_forest", 7209, 9, 5.0),
        ("random_forest", 20907, 9, 16.2),
        ("gradient_boosting", 7209, 9, 32.9),
        ("gradient_boosting", 20907, 9, 103.7),
    ],
)
def test_time_estimate_with_smote_matches_the_measurements(key, rows, classes, measured):
    assert leaderboard.estimate_seconds("classification", key, rows, 5, classes, 5, smote=True) == pytest.approx(measured, rel=0.25)


def test_rows_added_by_smote_count_for_the_svm_limit():
    y = ["big"] * 2900 + [f"c{i}" for i in range(8) for _ in range(87)]
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(len(y), 2)), columns=["a", "b"]).assign(y=y)
    plain = leaderboard.Comparison(df, "y", ["a", "b"], "classification")
    smote = leaderboard.Comparison(df, "y", ["a", "b"], "classification", smote=True)
    assert len(plain.split.X_train) == len(smote.split.X_train) == 2876
    assert (plain.skipped, smote.skipped) == ([], ["svm"])
    assert smote.estimate()["slowest"] == "Gradient Boosting"
    # What is really fitted has that many rows.
    x, resampled = smote_step(smote.split)
    assert len(resampled) == train.fitted_rows(smote.split)
    smote.pending, smote.rows = [leaderboard.BASELINE, "logistic_regression"], {}
    for key in smote.pending:
        smote.run(key)
    assert smote.result()["skipped"][0]["reason"].endswith("3,000 training rows, counting the ones SMOTE adds.")


def smote_step(split):
    return balance.make_smote(split.y_train, split.cv_folds).fit_resample(split.X_train, split.y_train)


def test_estimate_accounts_for_the_setup(df):
    def low(**options):
        return leaderboard.Comparison(df, "label", FEATURES, "classification", **options).estimate()["low"]

    assert low(cv_folds=10) == pytest.approx(2 * low())
    assert low(smote=True) > low()  # extra rows
    assert low(preprocessing={"encoding": "ordinal"}) < low()  # fewer columns
    out = leaderboard.Comparison(df, "price", FEATURES, "regression").estimate()
    assert out["high"] == 3 * out["low"] and out["slowest"] == "Random Forest"


def test_noise_has_no_winner():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "y": rng.normal(size=200)})
    out = leaderboard.compare(df, "y", ["a", "b"], "regression")
    assert out["verdict"] == "no_signal" and out["winner"] is None and out["suggested"] is None


def test_regression_sample_against_the_mean():
    df = samples.load_sample("diabetes")
    out = leaderboard.compare(df, "progression", [c for c in df if c != "progression"], "regression")
    base = out["baseline"]
    # Predicting the training mean scores R² ≈ 0, usually just below it on unseen rows.
    assert base["label"] == "Always the average" and base["scaling"] is None
    assert -0.1 < base["cv"]["r2"]["mean"] <= 0 and base["test"]["r2"] <= 0
    _, alone = train.train(df, "progression", ["bmi"], "regression")
    assert base["test"]["mae"] == pytest.approx(alone["baseline"]["mae"])
    best, second = (r["cv"]["r2"] for r in out["rows"][:2])
    assert best["mean"] - second["mean"] > best["std"]
    assert (out["verdict"], out["winner"]) == ("winner", "linear_regression")


def test_regression_tie_suggests_the_linear_model_even_if_not_first():
    # A line plus a small step and noise: every model gets close to the same R².
    seed, rows = 1, []

    def uniform():
        nonlocal seed
        seed = seed * 16807 % 2147483647
        return seed / 2147483647

    for _ in range(300):
        a, b, noise = uniform(), uniform(), uniform()
        rows.append((a, b, a + (0.5 if a > 0.5 else 0) + noise - 0.5))
    out = leaderboard.compare(pd.DataFrame(rows, columns=["a", "b", "y"]), "y", ["a", "b"], "regression")
    best = out["rows"][0]
    within = [r["key"] for r in out["rows"] if r["cv"]["r2"]["mean"] >= best["cv"]["r2"]["mean"] - best["cv"]["r2"]["std"]]
    assert out["verdict"] == "tie" and out["winner"] is None and out["tied"] == within and len(within) > 1
    assert best["key"] != "linear_regression"
    assert (out["suggested"], out["suggested_reason"]) == ("linear_regression", "simplest")


def test_negative_r2_is_kept_ranked_and_never_wins():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=150), "b": rng.normal(size=150), "y": rng.normal(size=150)})
    out = leaderboard.compare(df, "y", ["a", "b"], "regression")
    means = [r["cv"]["r2"]["mean"] for r in out["rows"]]
    assert means[-1] < -0.05 and means == sorted(means, reverse=True)  # worse than the mean, not clipped to 0
    assert out["verdict"] == "no_signal" and out["winner"] is None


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


@pytest.mark.parametrize("folds", [5, 10])
@pytest.mark.parametrize("rows", [1, 3, 10, 12, 24])
def test_tiny_regression_is_compared_or_explains_why_not(rows, folds):
    rng = np.random.default_rng(0)
    x = rng.normal(size=rows)
    tiny = pd.DataFrame({"x": x, "z": rng.normal(size=rows), "y": x + rng.normal(0, 0.3, rows)})
    if rows < 10:
        with pytest.raises(DataError, match="Fewer than 10 usable rows"):
            leaderboard.compare(tiny, "y", ["x", "z"], "regression", cv_folds=folds)
        return
    out = leaderboard.compare(tiny, "y", ["x", "z"], "regression", cv_folds=folds)
    json.dumps(out, allow_nan=False)
    assert len(out["rows"]) == 4 and all(r["cv"]["r2"]["mean"] is not None for r in out["rows"])
    # Every fold keeps at least two rows, or R² can't be computed.
    assert out["folds"] == min(folds, out["n_train"] // 2)
    assert any("folds instead of" in n for n in out["notes"]) == (out["folds"] < folds)
    with pytest.raises(DataError, match="there are too few training rows"):
        leaderboard.compare(tiny.head(10), "y", ["x", "z"], "regression", test_size=0.5)
