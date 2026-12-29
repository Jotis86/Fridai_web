"""Notebook export: valid JSON whose code runs without fridai and gives the same numbers."""

import ast
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from fridai import models, samples, session

TOLERANCE = 1e-9


def ok(raw):
    out = json.loads(raw)
    assert out["ok"], out
    return out["data"]


def export(config):
    """Train through the session, like the app does, and export."""
    result = ok(session.train(json.dumps(config)))
    exported = ok(session.export_notebook())
    notebook = json.loads(exported["content"])
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    return result, exported, notebook, code


def run(code, folder, monkeypatch):
    monkeypatch.chdir(folder)
    namespace = {"__name__": "notebook"}
    for cell in code:
        exec(compile(cell, "<cell>", "exec"), namespace)
    return namespace


def assert_reproduces(result, ns):
    assert ns["metrics"] == pytest.approx(result["metrics"], abs=TOLERANCE)
    for name, value in ns["baseline"].items():
        assert value == pytest.approx(result["baseline"][name], abs=TOLERANCE)
    assert (len(ns["X_train"]), len(ns["X_test"])) == (result["n_train"], result["n_test"])
    if result["cv"]:
        for name, metric in result["cv"]["metrics"].items():
            assert ns["cv_scores"][name].tolist() == pytest.approx(metric["scores"], abs=TOLERANCE)
    else:
        assert "cv_scores" not in ns
    expected = {i["feature"]: i["importance"] for i in result["feature_importance"]["items"]}
    assert ns["importance"]["importance"].to_dict() == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize(
    "problem, key", [(p, spec["key"]) for p in models.MODELS for spec in models.MODELS[p]]
)
def test_every_model_is_reproduced(problem, key, tmp_path, monkeypatch):
    sample = "churn" if problem == "classification" else "diabetes"
    profile = ok(session.load_sample(sample))
    target = samples.SAMPLES[sample]["target"]
    config = {
        "target": target,
        "features": [c["name"] for c in profile["column_info"] if c["default_feature"] and c["name"] != target],
        "problem_type": problem,
        "model": key,
        "cv_folds": 3,
    }
    result, exported, _, code = export(config)
    assert exported["data_file"] is None  # example data travels inside the notebook
    assert_reproduces(result, run(code, tmp_path, monkeypatch))


def tricky_frame():
    """Odd names, booleans, missing values, outliers, blank targets and a rare class."""
    rng = np.random.default_rng(0)
    n = 400
    size = rng.normal(10, 3, n)
    size[:5] = [90, -80, 120, 75, -60]
    df = pd.DataFrame(
        {
            "it's \"size\" \\ {x}": size,
            "ciudad ñ": rng.choice(["Málaga", "None", "O'Brien", "a;b"], n),
            "active": rng.random(n) > 0.5,
            "count": rng.integers(0, 40, n),
            "level": np.where(size + rng.normal(0, 2, n) > 13, 2.0, 1.0),
        }
    )
    df.loc[::17, "ciudad ñ"] = None
    df.loc[::19, "it's \"size\" \\ {x}"] = np.nan
    df.loc[::50, "level"] = np.nan  # read as 1.0 / 2.0, shown as 1 / 2
    return df


@pytest.mark.parametrize(
    "options",
    [
        {"model": "random_forest", "params": {"n_estimators": 20, "max_depth": 4}, "test_size": 0.3},
        {"model": "logistic_regression", "params": {"C": 0.35}, "smote": True, "cv_folds": 4,
         "preprocessing": {"scaling": "robust", "outliers": "cap", "numeric_impute": "mean"}},
        {"model": "gradient_boosting", "smote": True,
         "preprocessing": {"scaling": "minmax", "outliers": "remove", "encoding": "ordinal"}},
        {"model": "svm", "params": {"kernel": "poly", "C": 3.0}, "preprocessing": {"outliers": "remove"}, "cv_folds": 3},
        {"target": "count", "problem_type": "regression", "model": "svm", "params": {"epsilon": 0.5}, "cv_folds": 3,
         "preprocessing": {"outliers": "cap"}},
    ],
)
def test_options_on_a_user_file(options, tmp_path, monkeypatch):
    df = tricky_frame()
    text = df.to_csv(index=False, sep=";")
    (tmp_path / "mis datos.csv").write_text("\ufeff" + text, encoding="utf-8")
    ok(session.load_csv(text, "mis datos.csv"))
    target = options.get("target", "level")
    config = {"target": target, "features": [c for c in df if c != target], "problem_type": "classification", **options}
    result, exported, _, code = export(config)
    assert exported["data_file"] == "mis datos.csv"
    assert_reproduces(result, run(code, tmp_path, monkeypatch))
    # The file is only referenced: its rows are not in the notebook.
    assert "Brien" not in exported["content"] and "but not its rows" in exported["content"]
    assert ("imblearn" in "\n".join(code)) == bool(options.get("smote"))


def test_big_test_sets_and_single_member_classes(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 6000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = np.where(df["a"] + rng.normal(size=n) > 0, "yes", "no")
    df.loc[0, "y"] = "only one"  # the split can't be stratified
    text = df.to_csv(index=False)
    (tmp_path / "big.csv").write_text(text)
    ok(session.load_csv(text, "big.csv"))
    config = {"target": "y", "features": ["a", "b"], "problem_type": "classification", "model": "logistic_regression", "test_size": 0.4}
    result, _, _, code = export(config)
    assert not result["stratified"] and result["n_test"] > 2000  # importance uses a sample
    assert_reproduces(result, run(code, tmp_path, monkeypatch))


def test_notebook_format_and_standalone_run(tmp_path):
    ok(session.load_sample("iris"))
    config = {"target": "species", "features": ["petal_length", "sepal_width"], "problem_type": "classification", "smote": True, "cv_folds": 3}
    result, exported, notebook, code = export(config)
    assert exported["file_name"] == "iris-flowers-random-forest.ipynb"
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    ids = [c["id"] for c in notebook["cells"]]
    assert len(set(ids)) == len(ids)
    for cell in notebook["cells"]:
        required = {"cell_type", "id", "metadata", "source"}
        assert set(cell) == (required | {"execution_count", "outputs"} if cell["cell_type"] == "code" else required)
    source = "\n".join(code)
    imported = {
        (node.module if isinstance(node, ast.ImportFrom) else node.names[0].name).split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    assert imported == {"platform", "importlib", "io", "numpy", "pandas", "sklearn", "imblearn"}
    # A fresh, isolated interpreter that can't see the fridai package.
    script = tmp_path / "notebook.py"
    script.write_text(source + "\nimport json, sys\nassert 'fridai' not in sys.modules\nprint(json.dumps(metrics))", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == pytest.approx(result["metrics"], abs=TOLERANCE)


@pytest.mark.parametrize("smote", [False, True])
def test_starts_with_the_versions_that_produced_the_results(smote, monkeypatch, capsys):
    import platform
    from importlib.metadata import version

    ok(session.load_sample("iris"))
    config = {"target": "species", "features": ["petal_length"], "problem_type": "classification", "smote": smote}
    _, _, notebook, code = export(config)
    assert notebook["cells"][0]["cell_type"] == "code" and "".join(notebook["cells"][0]["source"]) == code[0]
    assert "Other versions can give different numbers" in code[0]

    def printed():
        exec(code[0], {})
        return capsys.readouterr().out

    out = printed()
    assert f"python: results generated with {platform.python_version()}" in out
    for package in ("pandas", "scikit-learn", "imbalanced-learn"):
        assert f"{package}: results generated with {version(package)}, running {version(package)}" in out
    assert "WARNING" not in out
    monkeypatch.setattr("importlib.metadata.version", lambda name: "9.9" if name == "imbalanced-learn" else version(name))
    assert ("WARNING: different version of imbalanced-learn." in printed()) == smote  # only matters if used
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.0")
    assert "WARNING: different version of pandas, scikit-learn" in printed()


def test_export_needs_a_model():
    ok(session.load_sample("iris"))
    assert json.loads(session.export_notebook()) == {"ok": False, "error": "Train a model first."}


def test_a_file_without_header_is_not_said_to_be_left_out():
    rows = "\n".join(f"Ana{i},{i * 7 % 40},{i % 2}" for i in range(60))
    ok(session.load_csv(rows, "raw.csv"))
    _, exported, _, _ = export({"target": "0", "features": ["Ana0", "0.1"], "problem_type": "classification"})
    assert "Ana0" in exported["content"]  # the first row of data is there, as column names
    assert "none of its rows" not in exported["content"]
    assert "its first row was read as the column names, so those values do appear here" in exported["content"]
