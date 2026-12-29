"""Stateful entry point used by the Web Worker.

Holds the loaded dataset and the trained model between calls. Every function
returns a JSON string shaped {"ok": true, "data": ...} or {"ok": false, "error": "..."},
so errors in the user's data reach the UI as readable messages instead of tracebacks.
"""

from __future__ import annotations

import json
import traceback
from functools import wraps

import pandas as pd

from . import balance, eda, models, quality, samples
from . import data as data_mod
from . import leaderboard as leaderboard_mod
from . import notebook as notebook_mod
from . import predict as predict_mod
from . import train as train_mod
from .data import DataError

_state: dict = {"df": None, "source": None, "trained": None, "result": None, "comparison": None, "leak_scores": {}}


def _respond(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        try:
            return json.dumps({"ok": True, "data": fn(*args, **kwargs)})
        except DataError as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        except Exception as exc:  # unexpected: keep the detail for debugging
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Unexpected error: {exc}",
                    "detail": traceback.format_exc(),
                }
            )

    return wrapper


def _set_dataset(df: pd.DataFrame, name: str, **source) -> dict:
    """`source` tells the notebook export how to get the data again."""
    _state.update(df=df, source={"name": name, **source}, trained=None, result=None, comparison=None, leak_scores={})
    prof = data_mod.profile(df, name)
    prof["suggested_problem_types"] = {
        c: train_mod.suggest_problem_type(df[c]) for c in df.columns
    }
    return prof


def _require_df() -> pd.DataFrame:
    if _state["df"] is None:
        raise DataError("Load a dataset first.")
    return _state["df"]


@_respond
def capabilities() -> dict:
    """Everything the UI needs to build its controls, fetched once at start-up."""
    return {
        "samples": samples.list_samples(),
        "models": models.catalog(),
        "slow_models": sorted(models.SLOW_MODELS),
        "slow_rows": train_mod.SLOW_ROWS,
        "smote": balance.smote_available(),
        "cv_folds": {"min": train_mod.MIN_FOLDS, "max": train_mod.MAX_FOLDS},
    }


@_respond
def target_info(target: str, problem_type: str) -> dict:
    """Class balance of a classification target (empty for regression)."""
    df = _require_df()
    if target not in df.columns:
        raise DataError(f"Unknown target column '{target}'.")
    if problem_type != train_mod.CLASSIFICATION:
        return {"balance": None}
    return {"balance": balance.class_balance(df[target])}


def _for_this_dataset(warnings: list[dict]) -> list[dict]:
    is_example = bool(_state["source"].get("embed"))
    return quality.for_example_data(warnings) if is_example else warnings


@_respond
def quality_check(config_json: str) -> dict:
    """Warnings about the chosen setup, before training."""
    config = json.loads(config_json)
    warnings = quality.before_training(
        _require_df(),
        target=config["target"],
        features=config["features"],
        problem_type=config["problem_type"],
        test_size=float(config.get("test_size", train_mod.DEFAULT_TEST_SIZE)),
        smote=bool(config.get("smote", False)),
        cache=_state["leak_scores"],
    )
    return {"warnings": _for_this_dataset(warnings)}


@_respond
def explore_column(column: str) -> dict:
    return eda.describe_column(_require_df(), column)


@_respond
def correlations(method: str) -> dict:
    return eda.correlations(_require_df(), method)


@_respond
def scatter(x: str, y: str, color: str | None = None) -> dict:
    return eda.scatter(_require_df(), x, y, color or None)


@_respond
def outliers_overview() -> dict:
    return eda.outliers_overview(_require_df())


@_respond
def load_csv(text: str, name: str) -> dict:
    return _set_dataset(data_mod.read_csv(text), name, sep=data_mod.detect_delimiter(text))


@_respond
def load_sample(key: str) -> dict:
    meta = samples.SAMPLES.get(key)
    if meta is None:
        raise DataError(f"Unknown sample dataset '{key}'.")
    prof = _set_dataset(samples.load_sample(key), meta["title"], embed=True)
    prof["sample_target"] = meta["target"]
    return prof


@_respond
def train(config_json: str) -> dict:
    df = _require_df()
    config = json.loads(config_json)
    trained, result = train_mod.train(
        df,
        target=config["target"],
        features=config["features"],
        problem_type=config["problem_type"],
        test_size=float(config.get("test_size", train_mod.DEFAULT_TEST_SIZE)),
        model=config.get("model", models.DEFAULT_MODEL),
        params=config.get("params"),
        preprocessing=config.get("preprocessing"),
        smote=bool(config.get("smote", False)),
        cv_folds=int(config.get("cv_folds", 0) or 0),
    )
    result["warnings"] = _for_this_dataset(result["warnings"])
    _state.update(trained=trained, result=result)
    result["input_schema"] = predict_mod.input_schema(df, trained)
    return result


def _require_comparison() -> leaderboard_mod.Comparison:
    if _state["comparison"] is None:
        raise DataError("Start a comparison first.")
    return _state["comparison"]


# The comparison is split into one call per model so that the UI can show real progress
# and stop between models: a synchronous Python call can't be interrupted from outside.


def _comparison(config: dict) -> leaderboard_mod.Comparison:
    return leaderboard_mod.Comparison(
        _require_df(),
        target=config["target"],
        features=config["features"],
        problem_type=config["problem_type"],
        test_size=float(config.get("test_size", train_mod.DEFAULT_TEST_SIZE)),
        preprocessing=config.get("preprocessing"),
        smote=bool(config.get("smote", False)),
        cv_folds=int(config.get("cv_folds", 0) or 0),
    )


@_respond
def leaderboard_estimate(config_json: str) -> dict:
    return _comparison(json.loads(config_json)).estimate()


@_respond
def leaderboard_start(config_json: str) -> dict:
    _state["comparison"] = comparison = _comparison(json.loads(config_json))
    return {"pending": comparison.pending}


@_respond
def leaderboard_step(key: str) -> dict:
    return _require_comparison().run(key)


@_respond
def leaderboard_result() -> dict:
    result = _require_comparison().result()
    _state["comparison"] = None  # frees the split
    return result


@_respond
def what_if(values_json: str, feature: str) -> dict:
    if _state["trained"] is None:
        raise DataError("Train a model first.")
    return predict_mod.what_if(_require_df(), _state["trained"], json.loads(values_json), feature)


@_respond
def predict(values_json: str) -> dict:
    if _state["trained"] is None:
        raise DataError("Train a model first.")
    return predict_mod.predict_one(_state["trained"], json.loads(values_json))


@_respond
def export_notebook() -> dict:
    """The trained model as a notebook, built from what was trained rather than what's on screen."""
    trained, result, source = _state["trained"], _state["result"], _state["source"]
    if trained is None:
        raise DataError("Train a model first.")
    return {
        "file_name": notebook_mod.file_name(source["name"], result["model_key"]),
        "content": json.dumps(notebook_mod.build_notebook(_require_df(), trained, result, source), indent=1),
        "data_file": None if source.get("embed") else source["name"],
    }
