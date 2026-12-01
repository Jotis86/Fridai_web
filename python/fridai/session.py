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

from . import data as data_mod
from . import predict as predict_mod
from . import samples
from . import train as train_mod
from .data import DataError

_state: dict = {"df": None, "name": None, "trained": None}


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


def _set_dataset(df: pd.DataFrame, name: str) -> dict:
    _state.update(df=df, name=name, trained=None)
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
def list_samples() -> list[dict]:
    return samples.list_samples()


@_respond
def load_csv(text: str, name: str) -> dict:
    return _set_dataset(data_mod.read_csv(text), name)


@_respond
def load_sample(key: str) -> dict:
    meta = samples.SAMPLES.get(key)
    if meta is None:
        raise DataError(f"Unknown sample dataset '{key}'.")
    prof = _set_dataset(samples.load_sample(key), meta["title"])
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
    )
    _state["trained"] = trained
    result["input_schema"] = predict_mod.input_schema(df, trained)
    return result


@_respond
def predict(values_json: str) -> dict:
    if _state["trained"] is None:
        raise DataError("Train a model first.")
    return predict_mod.predict_one(_state["trained"], json.loads(values_json))
