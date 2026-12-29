"""Leaderboard: train every model of a task on the same split and folds, and compare them.

Models are ranked by their cross-validation mean, never by the test score: picking the best
of several test scores would reward whichever model got lucky on that particular split.
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

from . import balance, evaluate, models
from . import train as train_mod
from .data import DataError
from .jsonsafe import to_py
from .train import CLASSIFICATION

BASELINE = "baseline"
DEFAULT_FOLDS = 5
# Easiest to explain and fastest to predict: preferred when models tie.
SIMPLE_MODELS = {"logistic_regression", "linear_regression"}
METRICS = {"classification": ("accuracy", "f1_macro"), "regression": ("r2", "mae")}


class Comparison:
    """One comparison, run a model at a time so the caller can report progress or stop.

    Call `run(key)` for every key in `pending`, then `result()`; or use `compare()`.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        features: list[str],
        problem_type: str,
        test_size: float = train_mod.DEFAULT_TEST_SIZE,
        preprocessing: dict | None = None,
        smote: bool = False,
        cv_folds: int = DEFAULT_FOLDS,
    ):
        """`preprocessing` without a "scaling" key gives each model its recommended scaling."""
        self.preprocessing = {k: v for k, v in (preprocessing or {}).items() if v is not None}
        self.split = train_mod.prepare_split(
            df, target, features, problem_type, test_size, self.preprocessing, smote, cv_folds or DEFAULT_FOLDS
        )
        if not self.split.cv_folds:
            raise DataError(
                "Models can't be compared fairly: the rarest class has too few training rows for cross-validation."
            )
        self.primary, self.secondary = METRICS[problem_type]
        if problem_type == CLASSIFICATION:
            counts = pd.concat([self.split.y_train, self.split.y_test]).value_counts()
            if counts.max() / counts.min() > balance.MODERATE_RATIO:
                # Accuracy flatters models that ignore the rare classes.
                self.primary, self.secondary = self.secondary, self.primary
        too_slow = len(self.split.X_train) > train_mod.SLOW_ROWS
        self.skipped = [
            s["key"] for s in models.MODELS[problem_type] if too_slow and s["key"] in models.SLOW_MODELS
        ]
        self.pending = [BASELINE] + [
            s["key"] for s in models.MODELS[problem_type] if s["key"] not in self.skipped
        ]
        self.rows: dict[str, dict] = {}

    def run(self, key: str) -> dict:
        """Cross-validate, fit and test one model; returns its row."""
        if key not in self.pending:
            raise DataError(f"'{key}' is not part of this comparison.")
        split = self.split
        if key == BASELINE:
            dummy = (
                DummyClassifier(strategy="most_frequent")
                if split.problem_type == CLASSIFICATION
                else DummyRegressor(strategy="mean")
            )
            label = "Always the most frequent class" if split.problem_type == CLASSIFICATION else "Always the average"
            scaling = None
            # No SMOTE here: with balanced classes there would be no most frequent one.
            pipeline = balance.make_pipeline([("model", dummy)], False)
        else:
            estimator, spec, _ = models.build_model(split.problem_type, key)
            options = train_mod.resolve_options(spec, self.preprocessing)
            label, scaling = spec["label"], options.scaling
            pipeline = train_mod.build_pipeline(split, estimator, options)

        cv = train_mod.cross_validate_pipeline(
            pipeline, split.X_train, split.y_train, split.problem_type, split.cv_folds
        )
        started = time.perf_counter()
        pipeline.fit(split.X_train, split.y_train)
        fit_seconds = time.perf_counter() - started
        y_pred = pipeline.predict(split.X_test)
        if split.problem_type == CLASSIFICATION:
            scores = evaluate.evaluate_classification(split.y_train, split.y_test, y_pred, list(pipeline.classes_))
        else:
            scores = evaluate.evaluate_regression(split.y_train, split.y_test, y_pred)
        names = (self.primary, self.secondary)
        row = {
            "key": key,
            "label": label,
            "scaling": scaling,
            "cv": {m: {"mean": cv["metrics"][m]["mean"], "std": cv["metrics"][m]["std"]} for m in names},
            "test": {m: scores["metrics"][m] for m in names},
            "fit_seconds": fit_seconds,
        }
        self.rows[key] = to_py(row)
        return self.rows[key]

    def result(self) -> dict:
        missing = [k for k in self.pending if k not in self.rows]
        if missing:
            raise DataError("The comparison hasn't finished.")
        baseline = self.rows[BASELINE]
        rows = sorted(
            (r for k, r in self.rows.items() if k != BASELINE),
            key=lambda r: r["cv"][self.primary]["mean"],
            reverse=True,
        )
        return to_py(
            {
                "problem_type": self.split.problem_type,
                "primary": self.primary,
                "secondary": self.secondary,
                "folds": self.split.cv_folds,
                "n_train": len(self.split.X_train),
                "n_test": len(self.split.X_test),
                "rows": rows,
                "baseline": baseline,
                "skipped": [
                    {
                        "key": key,
                        "label": models.get_spec(self.split.problem_type, key)["label"],
                        "reason": f"Skipped: too slow in the browser with more than {train_mod.SLOW_ROWS:,} training rows.",
                    }
                    for key in self.skipped
                ],
                "notes": self.split.notes,
                **pick_best(rows, baseline, self.primary),
            }
        )


def pick_best(rows: list[dict], baseline: dict, primary: str) -> dict:
    """Decide between a clear winner, a technical tie and "nothing beats guessing".

    `rows` are sorted best first and `primary` is a higher-is-better metric. A model ties
    with the best one when its CV mean is within one standard deviation (the best model's,
    across folds). Among tied models we suggest a linear one if there is one, otherwise the
    fastest to train. The same margin is required over the baseline.
    """
    best = rows[0]["cv"][primary]
    if best["mean"] - baseline["cv"][primary]["mean"] <= best["std"]:
        return {"verdict": "no_signal", "winner": None, "tied": [], "suggested": None, "suggested_reason": None}
    tied = [r for r in rows if best["mean"] - r["cv"][primary]["mean"] <= best["std"]]
    if len(tied) == 1:
        key = tied[0]["key"]
        return {"verdict": "winner", "winner": key, "tied": [], "suggested": key, "suggested_reason": "best"}
    simple = [r for r in tied if r["key"] in SIMPLE_MODELS]
    choice = simple[0] if simple else min(tied, key=lambda r: r["fit_seconds"])
    return {
        "verdict": "tie",
        "winner": None,
        "tied": [r["key"] for r in tied],
        "suggested": choice["key"],
        "suggested_reason": "simplest" if simple else "fastest",
    }


def compare(df: pd.DataFrame, target: str, features: list[str], problem_type: str, **options) -> dict:
    """Run the whole comparison in one call."""
    comparison = Comparison(df, target, features, problem_type, **options)
    for key in comparison.pending:
        comparison.run(key)
    return comparison.result()
