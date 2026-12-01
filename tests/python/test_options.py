"""Block 1: model choice, preprocessing options, outliers, SMOTE and cross-validation."""

import json

import numpy as np
import pandas as pd
import pytest

from fridai import balance, data, models, session, train
from fridai.data import DataError
from fridai.preprocess import PreprocessOptions, build_preprocessor, handle_outliers


@pytest.fixture
def df(mixed_df):
    return data.clean_frame(mixed_df)


FEATURES = ["color", "size", "weight"]


# --- models -----------------------------------------------------------------


@pytest.mark.parametrize(
    "problem, target, key",
    [(p, "label" if p == "classification" else "price", spec["key"]) for p in models.MODELS for spec in models.MODELS[p]],
)
def test_every_model_trains_and_predicts(df, problem, target, key):
    trained, result = train.train(df, target, FEATURES, problem, model=key)
    assert result["model_key"] == key
    assert result["model"] == models.get_spec(problem, key)["label"]
    json.dumps(result)
    if problem == "classification":
        assert result["metrics"]["accuracy"] > result["baseline"]["accuracy"]
        assert hasattr(trained.pipeline, "predict_proba")  # SVC needs probability=True
    else:
        assert result["metrics"]["r2"] > 0.5


def test_params_are_clamped_and_none_means_no_limit():
    spec = models.get_spec("classification", "random_forest")
    cleaned = models.clean_params(spec, {"n_estimators": 9999, "max_depth": 30, "min_samples_leaf": "x"})
    assert cleaned == {"n_estimators": 500, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1}
    svm = models.get_spec("classification", "svm")
    assert models.clean_params(svm, {"kernel": "evil"})["kernel"] == "rbf"


def test_params_reach_the_estimator(df):
    trained, result = train.train(
        df, "label", FEATURES, "classification", model="gradient_boosting", params={"n_estimators": 20, "max_depth": 2}
    )
    est = trained.pipeline.named_steps["model"]
    assert (est.n_estimators, est.max_depth) == (20, 2)
    assert result["params"]["n_estimators"] == 20


def test_scaling_defaults_to_the_model_recommendation(df):
    _, svm = train.train(df, "price", FEATURES, "regression", model="svm")
    _, forest = train.train(df, "price", FEATURES, "regression", model="random_forest")
    _, forced = train.train(df, "price", FEATURES, "regression", model="svm", preprocessing={"scaling": "none"})
    assert (svm["preprocessing"]["scaling"], forest["preprocessing"]["scaling"]) == ("standard", "none")
    assert forced["preprocessing"]["scaling"] == "none"


def test_unknown_model_is_rejected(df):
    with pytest.raises(DataError, match="Unknown model"):
        train.train(df, "price", FEATURES, "regression", model="logistic_regression")


# --- preprocessing ----------------------------------------------------------


@pytest.mark.parametrize("scaling", ["none", "standard", "minmax", "robust"])
@pytest.mark.parametrize("encoding", ["onehot", "ordinal"])
def test_preprocessing_options(df, scaling, encoding):
    opts = PreprocessOptions.from_dict({"scaling": scaling, "encoding": encoding, "numeric_impute": "mean"})
    out = build_preprocessor(["size", "weight"], ["color"], opts).fit_transform(df[["size", "weight", "color"]])
    assert not np.isnan(out).any()
    assert out.shape[1] == (2 + 3 if encoding == "onehot" else 3)
    if scaling == "standard":
        assert np.allclose(out[:, :2].mean(axis=0), 0, atol=1e-9)
    if scaling == "minmax":
        assert out[:, :2].min() == pytest.approx(0) and out[:, :2].max() == pytest.approx(1)


def test_ordinal_encoding_handles_unseen_categories(df):
    trained, _ = train.train(df, "label", FEATURES, "classification", preprocessing={"encoding": "ordinal"})
    from fridai import predict

    assert predict.predict_one(trained, {"color": "purple", "size": 10, "weight": 50})["prediction"] in {"yes", "no"}


def test_invalid_preprocessing_option(df):
    with pytest.raises(DataError, match="Unknown scaling option"):
        train.train(df, "label", FEATURES, "classification", preprocessing={"scaling": "magic"})


def test_outliers_cap_and_remove():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(0, 1, 100), "code": rng.integers(0, 3, 100)})
    X.loc[:2, "a"] = [50, -50, 80]
    y = pd.Series(range(100))

    Xk, _, report = handle_outliers(X, y, ["a", "code"], "keep")
    assert Xk is X and [c["column"] for c in report["columns"]] == ["a"]  # reported, not changed

    Xc, yc, report = handle_outliers(X, y, ["a", "code"], "cap")
    assert len(Xc) == 100 and report["values_capped"] >= 3
    assert Xc["a"].max() < 10 and X["a"].max() == 80  # original untouched
    assert [c["column"] for c in report["columns"]] == ["a"]  # low-cardinality column skipped

    Xr, yr, report = handle_outliers(X, y, ["a"], "remove")
    assert len(Xr) == len(yr) == 100 - report["rows_removed"] and report["rows_removed"] >= 3


def test_outliers_only_touch_the_training_split(df):
    _, result = train.train(df, "price", FEATURES, "regression", preprocessing={"outliers": "remove"})
    assert result["n_test"] == 40  # test set keeps all its rows
    assert result["outliers"]["mode"] == "remove"


# --- class balance / SMOTE --------------------------------------------------


def imbalanced(n=300, minority=0.08, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = np.where(rng.random(n) < minority, "rare", "common")
    x[y == "rare"] += 2
    return pd.DataFrame({"x": x, "z": rng.normal(0, 1, n), "cat": rng.choice(["a", "b"], n).astype(object), "y": y})


def test_class_balance_levels():
    assert balance.class_balance(pd.Series(["a"] * 50 + ["b"] * 50))["level"] == "balanced"
    assert balance.class_balance(pd.Series(["a"] * 80 + ["b"] * 20))["level"] == "moderate"
    info = balance.class_balance(pd.Series(["a"] * 95 + ["b"] * 5))
    assert info["level"] == "severe" and info["recommend_smote"] and info["ratio"] == 19


def test_smote_balances_training_data_only():
    df = imbalanced()
    trained, result = train.train(df, "y", ["x", "z", "cat"], "classification", smote=True)
    before = {c["label"]: c["count"] for c in result["smote"]["before"]}
    after = {c["label"]: c["count"] for c in result["smote"]["after"]}
    assert before["rare"] < before["common"] and after["rare"] == after["common"] == before["common"]
    assert sum(result["confusion_matrix"]["matrix"][0]) + sum(result["confusion_matrix"]["matrix"][1]) == result["n_test"]
    # resampling happens inside fit only: predictions still go through prep → model
    assert list(trained.pipeline.named_steps) == ["prep", "smote", "model"]
    assert len(trained.pipeline.predict(df[["x", "z", "cat"]])) == len(df)


def test_smote_with_cross_validation():
    _, result = train.train(imbalanced(), "y", ["x", "z", "cat"], "classification", smote=True, cv_folds=5)
    assert len(result["cv"]["metrics"]["accuracy"]["scores"]) == 5


def test_smote_needs_two_examples_per_class():
    df = imbalanced(n=60, minority=0.0)
    df.loc[:1, "y"] = "rare"  # 2 rare rows: the stratified split leaves 1 for training
    with pytest.raises(DataError, match="SMOTE needs at least 2"):
        train.train(df, "y", ["x", "z"], "classification", smote=True, test_size=0.5)


def test_smote_rejected_for_regression(df):
    with pytest.raises(DataError, match="only applies to classification"):
        train.train(df, "price", FEATURES, "regression", smote=True)


# --- cross-validation -------------------------------------------------------


def test_cross_validation_classification(df):
    _, result = train.train(df, "label", FEATURES, "classification", cv_folds=4)
    cv = result["cv"]
    assert cv["folds"] == 4 and cv["primary"] == "accuracy"
    acc = cv["metrics"]["accuracy"]
    assert len(acc["scores"]) == 4 and acc["mean"] == pytest.approx(np.mean(acc["scores"]))
    assert "f1_macro" in cv["metrics"]


def test_cross_validation_regression_reports_positive_mae(df):
    _, result = train.train(df, "price", FEATURES, "regression", cv_folds=3)
    assert result["cv"]["primary"] == "r2"
    assert all(s > 0 for s in result["cv"]["metrics"]["mae"]["scores"])


def test_cross_validation_folds_shrink_for_rare_classes():
    df = imbalanced(n=200, minority=0.0)
    df.loc[:4, "y"] = "rare"  # 5 rare rows -> 4 in training
    _, result = train.train(df, "y", ["x", "z"], "classification", cv_folds=10)
    assert result["cv"]["folds"] == 4
    assert any("Used 4 folds" in n for n in result["notes"])


def test_cv_folds_out_of_range(df):
    with pytest.raises(DataError, match="between 3 and 10 folds"):
        train.train(df, "label", FEATURES, "classification", cv_folds=20)


# --- session ----------------------------------------------------------------


def test_capabilities_and_target_info():
    caps = json.loads(session.capabilities())["data"]
    assert caps["smote"] is True
    assert {m["key"] for m in caps["models"]["regression"]} == {"linear_regression", "random_forest", "svm", "gradient_boosting"}
    assert json.loads(session.load_sample("churn"))["ok"]
    info = json.loads(session.target_info("churn", "classification"))["data"]
    assert {c["label"] for c in info["balance"]["classes"]} == {"Yes", "No"}
    assert json.loads(session.target_info("tenure_months", "regression"))["data"] == {"balance": None}


def test_session_train_with_all_options():
    assert json.loads(session.load_sample("churn"))["ok"]
    config = {
        "target": "churn",
        "features": ["tenure_months", "contract", "monthly_charges", "support_calls", "payment_method"],
        "problem_type": "classification",
        "model": "logistic_regression",
        "params": {"C": 0.5},
        "preprocessing": {"scaling": "standard", "encoding": "onehot", "outliers": "cap", "numeric_impute": "mean"},
        "smote": True,
        "cv_folds": 5,
    }
    out = json.loads(session.train(json.dumps(config)))
    assert out["ok"], out
    res = out["data"]
    assert res["model"] == "Logistic Regression" and res["params"]["C"] == 0.5
    assert res["preprocessing"]["scaling"] == "standard" and res["cv"]["folds"] == 5
    assert res["metrics"]["accuracy"] > res["baseline"]["accuracy"]
