"""Data-quality warnings: each one fires on a clear case and stays quiet on honest data."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import balance, data, evaluate, models, quality, samples, session, train
from fridai.data import DataError

N = 600  # 120 test rows: enough not to be a small test set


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
    # Iris and diabetes have 30 and 89 test rows: the only warning is about that.
    expected = [] if key == "churn" else ["small_test_set"]
    assert codes(before(df, meta["target"], features, meta["task"])) == expected
    for spec in models.MODELS[meta["task"]]:
        _, result = train.train(df, meta["target"], features, meta["task"], model=spec["key"], cv_folds=5)
        assert codes(result["warnings"]) == expected, spec["key"]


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
    out = before(small, features=["leak"])
    assert "possible_leakage" not in codes(out)
    skipped = next(w for w in out if w["code"] == "leakage_not_checked")
    assert skipped["columns"] == ["leak"] and "at least 50 rows and there are 40" in skipped["message"]


def test_says_when_leakage_could_not_be_checked(frame):
    frame["label"] = np.where(np.arange(N) < 6, "rare", "common")
    out = {w["code"]: w for w in before(frame, features=["x"], smote=True)}
    assert "the rarest has 6" in out["leakage_not_checked"]["message"]
    frame["label"] = np.where(frame["x"] > 0, "yes", "no")
    frame["city"] = [f"c{i % 200}" for i in range(N)]  # 3 rows each
    out = before(data.clean_frame(frame), features=["z", "city"])
    assert codes(out) == ["leakage_not_checked"] and out[0]["columns"] == ["city"]


def test_rare_classes_survive_sampling_on_big_data():
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame({"z": rng.normal(size=n), "label": np.where(np.arange(n) % 1000 == 0, "rare", "common")})
    df["leak"] = (df["label"] == "rare") * 1
    assert codes(before(df, features=["z", "leak"], smote=True)) == ["possible_leakage", "few_test_rows_per_class"]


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
    assert set(codes(out)) == {
        "few_rows_per_feature", "few_test_rows_per_class", "small_test_set", "leakage_not_checked"
    }
    assert "few_rows_per_feature" not in codes(before(small, "amount", ["x"], "regression"))


def test_small_test_set_always_warns(frame):
    assert "small_test_set" not in codes(before(frame.head(500)))  # 100 test rows
    out = before(frame.head(400))
    assert codes(out) == ["small_test_set"] and "80 rows" in out[0]["message"] and "11 points" in out[0]["message"]
    assert codes(before(frame.head(400), "amount", problem="regression")) == ["small_test_set"]
    for target, problem in (("label", "classification"), ("amount", "regression")):
        _, small = train.train(frame.head(400), target, ["x", "z"], problem)
        _, enough = train.train(frame.head(500), target, ["x", "z"], problem)
        assert "small_test_set" in codes(small["warnings"]) and "small_test_set" not in codes(enough["warnings"])


def test_invalid_setups_are_an_error_not_a_clean_bill(frame):
    frame["constant"] = 1
    for args in ({"features": []}, {"target": "nope"}, {"target": "constant"}, {"problem": "regression"}):
        with pytest.raises(DataError):
            before(frame, **args)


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


def per_class(*rows):
    return [{"support": s, "recall": r, "predicted": p} for s, r, p in rows]


def fake_result(**changes):
    result = {
        "problem_type": "classification",
        "target": "y",
        "n_test": 100,
        "classes": ["a", "b"],
        "metrics": {"accuracy": 0.8, "balanced_accuracy": 0.8, "f1_macro": 0.8},
        "baseline": {"accuracy": 0.5, "value": "a"},
        "per_class": per_class((50, 0.8, 50), (50, 0.8, 50)),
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
    rare = {"baseline": {"accuracy": 0.95, "value": "a"}, "cv": None}
    lazy = fake_result(
        metrics={"accuracy": 0.95, "balanced_accuracy": 0.5, "f1_macro": 0.49}, per_class=per_class((95, 1, 100), (5, 0, 0)), **rare
    )
    assert codes(quality.after_training(lazy)) == ["not_better_than_baseline", "accuracy_misleading"]
    # Loses on accuracy but finds the rare class: useful, so not "no better than baseline".
    useful = fake_result(
        metrics={"accuracy": 0.9, "balanced_accuracy": 0.85, "f1_macro": 0.7}, per_class=per_class((95, 0.9, 87), (5, 0.8, 13)), **rare
    )
    assert codes(quality.after_training(useful)) == ["accuracy_misleading"]


def test_small_test_set_is_only_informative_in_the_examples(frame):
    def severities(target, features, problem):
        config = json.dumps({"target": target, "features": features, "problem_type": problem})
        before_, after = json.loads(session.quality_check(config))["data"], json.loads(session.train(config))["data"]
        return [{w["code"]: w["severity"] for w in r["warnings"]} for r in (before_, after)]

    assert json.loads(session.load_sample("diabetes"))["ok"]
    assert severities("progression", ["bmi", "s5", "bp"], "regression") == [{"small_test_set": "info"}] * 2
    assert json.loads(session.load_csv(frame.head(400).to_csv(index=False), "mine.csv"))["ok"]
    assert severities("label", ["x", "z"], "classification") == [{"small_test_set": "medium"}] * 2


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


def rare_class_data(signal: bool) -> pd.DataFrame:
    """7% of rare rows; with `signal` they are more common, but never certain, when x is high."""
    rng = np.random.default_rng(4)
    n = 2000
    x = rng.uniform(size=n)
    rare = rng.random(n) < (np.where(x > 0.8, 0.35, 0.0) if signal else 0.07)
    return pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": np.where(rare, "rare", "common")})


def test_model_that_loses_on_accuracy_but_finds_the_rare_class_is_better_than_guessing():
    _, result = train.train(rare_class_data(True), "y", ["x", "z"], "classification", model="logistic_regression", smote=True)
    assert result["metrics"]["accuracy"] < result["baseline"]["accuracy"]
    recall = {c["label"]: c["recall"] for c in result["per_class"]}
    assert recall["rare"] > 0.8
    assert "not_better_than_baseline" not in codes(result["warnings"])


@pytest.mark.parametrize("smote", [False, True])
def test_useless_model_is_not_better_than_guessing(smote):
    _, result = train.train(rare_class_data(False), "y", ["x", "z"], "classification", model="logistic_regression", smote=smote)
    assert result["metrics"]["balanced_accuracy"] < 0.6
    assert "not_better_than_baseline" in codes(result["warnings"])


def test_imbalance_limits():
    assert (balance.MODERATE_RATIO, quality.IMBALANCE_WARNING_RATIO) == (3, 10)


def test_session_quality_check():
    session.load_sample("iris")
    session.quality_check(json.dumps({"target": "species", "features": ["petal_width"], "problem_type": "classification"}))
    assert session._state["leak_scores"]
    assert json.loads(session.load_sample("churn"))["ok"]
    config = {"target": "churn", "features": ["customer_id", "contract"], "problem_type": "classification", "test_size": 0.2}
    out = json.loads(session.quality_check(json.dumps(config)))
    assert out["ok"] and codes(out["data"]["warnings"]) == ["id_feature"]
    assert {key[0] for key in session._state["leak_scores"]} == {"churn"}  # iris scores were dropped


def tiny_regression(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": x + rng.normal(0, 0.3, n)})


@pytest.mark.parametrize("model", ["random_forest", "linear_regression"])
@pytest.mark.parametrize("folds", [0, 5, 10])
@pytest.mark.parametrize("test_size", [0.1, 0.2])
@pytest.mark.parametrize("rows", [1, 3, 10, 12, 24])
def test_tiny_regression_trains_or_explains_why_not(rows, test_size, folds, model):
    df, options = tiny_regression(rows), {"model": model, "cv_folds": folds, "test_size": test_size}
    if rows < 10:
        with pytest.raises(DataError, match="Fewer than 10 usable rows"):
            train.train(df, "y", ["x", "z"], "regression", **options)
        return
    _, result = train.train(df, "y", ["x", "z"], "regression", **options)
    json.dumps(result, allow_nan=False)
    assert result["n_test"] == -int(-rows * test_size // 1)
    assert "small_test_set" in codes(result["warnings"])
    assert (result["metrics"]["r2"] is None) == (result["n_test"] < 2)


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest"])
@pytest.mark.parametrize("rare", [["rare"] * 2, ["r1"] * 2 + ["r2"] * 2, ["r1", "r2", "r3"]])
def test_classes_missing_from_the_test_set_are_no_merit(rare, model):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "z": rng.normal(size=300), "y": ["common"] * (300 - len(rare)) + rare})
    _, result = train.train(df, "y", ["x", "z"], "classification", model=model)
    support = {c["label"]: c["support"] for c in result["per_class"]}
    assert 0 in support.values()  # some class can't be judged at all
    assert all(c["recall"] == 0 for c in result["per_class"] if c["label"] != "common")
    assert "not_better_than_baseline" in codes(result["warnings"])


# 200 datasets of pure noise per size. The old rule was the accuracy gain alone.
@pytest.mark.parametrize("rows", [100, 500, 1000])
@pytest.mark.parametrize("model", ["logistic_regression", "random_forest"])
def test_noise_with_smote_is_not_better_than_guessing_more_often_than_with_the_old_rule(rows, model):
    runs, old, new = 200, 0, 0
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        y = np.where(rng.permutation(rows) < rows // 10, "rare", "common")
        df = pd.DataFrame({"x": rng.normal(size=rows), "z": rng.normal(size=rows), "y": y})
        split = train.prepare_split(df, "y", ["x", "z"], "classification", 0.2, None, True, 0)
        estimator, spec, _ = models.build_model("classification", model, {"n_estimators": 20} if model == "random_forest" else None)
        pipeline = train.build_pipeline(split, estimator, train.resolve_options(spec, None)).fit(split.X_train, split.y_train)
        scores = evaluate.evaluate_classification(split.y_train, split.y_test, pipeline.predict(split.X_test), list(pipeline.classes_))
        result = fake_result(**scores, n_test=len(split.y_test), cv=None)
        old += scores["metrics"]["accuracy"] - scores["baseline"]["accuracy"] > quality.MIN_ACCURACY_LIFT
        new += "not_better_than_baseline" not in codes(quality.after_training(result))
    assert new / runs <= old / runs + 0.015, f"new rule {new / runs:.1%}, old rule {old / runs:.1%}"


def test_nearly_empty_columns_are_not_leakage_in_regression(frame):
    for seed in range(100):
        rng = np.random.default_rng(seed)
        df = frame.assign(mostly_empty=np.nan)
        df.loc[: 1 + seed % 5, "mostly_empty"] = rng.normal(size=2 + seed % 5)
        assert codes(before(df, "amount", ("x", "mostly_empty"), "regression")) == ["leakage_not_checked"]
    # With enough values, a copy of the answer is still caught.
    df["mostly_empty"] = df["amount"].where(df.index < quality.LEAK_MIN_ROWS)
    assert codes(before(df, "amount", ("x", "mostly_empty"), "regression")) == ["possible_leakage"]


@pytest.mark.parametrize(
    "counts, says",
    [
        ({"a": 950, "b": 50}, "“a” is 95% of the rows, so always answering"),
        ({"a": 485, "b": 485, "c": 30}, "“c” is only 3% of the rows"),
        ({**{f"c{i}": 221 for i in range(9)}, "rare": 11}, "“rare” is less than 1% of the rows"),
    ],
)
def test_imbalance_message_is_true_with_many_classes(counts, says):
    y = np.repeat(list(counts), list(counts.values())).astype(object)
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=len(y)), "y": y})
    [message] = [w["message"] for w in before(df, "y", ["x"]) if w["code"] == "class_imbalance"]
    assert message.startswith(says)
    assert ("always answering" in message) == (max(counts.values()) / len(y) > 0.75)


def test_misleading_accuracy_does_not_claim_a_majority_class():
    result = fake_result(
        metrics={"accuracy": 0.92, "balanced_accuracy": 0.65, "f1_macro": 0.64},
        baseline={"accuracy": 0.485, "value": "a"},
        per_class=per_class((97, 0.95, 100), (97, 0.95, 98), (6, 0, 2)),
        cv=None,
    )
    [warning] = quality.after_training(result)
    assert warning["code"] == "accuracy_misleading"
    assert "most rows" not in warning["message"] and "rare classes" in warning["message"]


def heavy_tails(seed: int, signal: bool, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    if signal:
        y = 2 * x + rng.normal(0, 0.5, n)
        y[rng.choice(n, 6, replace=False)] += rng.choice([-60, 60], 6)
    else:
        y = rng.lognormal(0, 1.5, n)
    return pd.DataFrame({"x": x, "y": y})


def test_extreme_values_do_not_hide_a_useful_regression():
    low_r2 = 0
    for seed in range(20):
        _, result = train.train(heavy_tails(seed, True), "y", ["x"], "regression", model="svm")
        assert result["metrics"]["mae"] < 0.7 * result["baseline"]["mae"]
        assert "not_better_than_baseline" not in codes(result["warnings"])
        low_r2 += result["metrics"]["r2"] <= quality.MIN_R2
    assert low_r2 >= 5  # the case this is about


def test_skewed_noise_is_not_better_than_guessing():
    beats_mean = 0
    for seed in range(20):
        _, result = train.train(heavy_tails(seed, False), "y", ["x"], "regression", model="svm")
        assert "not_better_than_baseline" in codes(result["warnings"])
        beats_mean += result["metrics"]["mae"] < 0.9 * result["baseline"]["mae"]
    assert beats_mean >= 10  # looks better than the average only because it answers the median


@pytest.mark.parametrize("name", ["amount_paid", "paid", "Humid", "grid", "PAID", "covid", "bid", "amountPaid", "total paid", "unpaid", "is-valid", "void", "acid"])
def test_words_ending_in_id_are_not_ids(name):
    values = pd.Series(np.random.default_rng(0).permutation(300) * 1.37)
    assert not quality.is_id_like(name, values)
    assert data.usable_as_feature(name, values)


@pytest.mark.parametrize("name", [
    "id", "ID", "user_id", "USER_ID", "id_client", "customerId", "CustomerID", "userid", "PassengerId", "Order ID", "customer-id",
    "movieid", "deviceid", "storeid", "memberid", "bookingid", "caseid", "vendorid", "jobid", "photoid", "emailid", "MOVIEID", "PID",
])
def test_names_of_ids_are_ids(name):
    assert quality.is_id_like(name, pd.Series(np.random.default_rng(0).permutation(300) * 7))


@pytest.mark.parametrize("header, flagged", [
    ("5.1,3.5,setosa", ["5.1", "3.5"]),
    ("Ana,0,0", ["0", "0.1"]),  # pandas renames the repeated 0
    ("Ana,42,yes", ["42"]),
    ("a,b,c", []),
    ("0,1,2", []),
    ("country,2019,2020", []),
    ("country,2019,x", []),
])
def test_missing_header_row_is_reported(header, flagged):
    rows = [f"{i % 7},{i % 5 + 0.5},{'yes' if i % 3 else 'no'}" for i in range(200)]
    df = data.read_csv("\n".join([header, *rows]))
    target, *features = reversed(df.columns)
    found = [w for w in before(df, target, features) if w["code"] == "no_header"]
    assert [c for w in found for c in w["columns"]] == flagged
    assert all("first row" in w["message"] and "notebook" in w["message"] for w in found)
