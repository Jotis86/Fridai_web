"""Plain-language warnings about common mistakes, before and after training.

Every check returns {severity, code, message, columns}. The thresholds are deliberately
conservative: a warning people learn to ignore is worse than none, so borderline cases
stay silent and each limit below says why it is where it is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from . import balance
from .data import column_kind, column_warnings
from .jsonsafe import to_py

HIGH, MEDIUM = "high", "medium"

# One column that predicts the target this well on its own is nearly always a copy of it or
# something recorded after the outcome. Strong but honest predictors stay below: petal width
# reaches about 0.95 balanced accuracy on iris.
LEAK_SCORE = 0.99
# With fewer rows (or rows per class) a perfect score can be luck, so leakage isn't checked.
LEAK_MIN_ROWS = 50
LEAK_MIN_CLASS_ROWS = 10
# Categories need this many rows on average, or each one trivially "explains" its own rows.
LEAK_MIN_ROWS_PER_CATEGORY = 5
# A sample is enough to spot a near-perfect predictor and keeps the check quick.
LEAK_MAX_ROWS = 5000

# "Almost every value is different" for text columns. Numbers are only IDs if they are
# consecutive or named like one: prices and measurements are legitimately unique.
ID_UNIQUE_SHARE = 0.95
ID_MIN_ROWS = 20

# Common rule of thumb: at least 10 training rows per feature.
MIN_ROWS_PER_FEATURE = 10
# Below 5 test rows, a single mistake moves that class's recall by more than 20 points.
MIN_TEST_ROWS_PER_CLASS = 5

# After training: one column holding 90% of the importance is only suspicious if the model is
# also almost perfect; plenty of honest datasets have one dominant column.
DOMINANT_SHARE = 0.9
DOMINANT_MIN_FEATURES = 3
NEAR_PERFECT = 0.98
# The test score must fall below the CV mean by both 3 standard deviations and 0.10.
CV_GAP_STDS = 3
CV_GAP_MIN = 0.10
# Minimum gain over the naive baseline.
MIN_ACCURACY_LIFT = 0.02
MIN_R2 = 0.1
# With imbalanced classes a useful model can lose to "always the majority" on accuracy, so it
# also has to fail on balanced accuracy (guessing scores 1 / number of classes).
MIN_BALANCED_LIFT = 0.10
# Accuracy is called misleading only if it really looks this much better than F1 macro.
ACCURACY_F1_GAP = 0.10


def _warning(severity: str, code: str, message: str, columns: list[str]) -> dict:
    return {"severity": severity, "code": code, "message": message, "columns": columns}


def _names(columns: list, limit: int = 3) -> str:
    shown = ", ".join(f"“{c}”" for c in columns[:limit])
    return shown + (f" and {len(columns) - limit} more" if len(columns) > limit else "")


def is_id_like(name: str, s: pd.Series) -> bool:
    if "id_like" in column_warnings(name, s):
        return True
    values = s.dropna()
    return (
        column_kind(s) == "categorical"
        and len(values) > ID_MIN_ROWS
        and values.nunique() / len(values) >= ID_UNIQUE_SHARE
    )


def single_feature_score(x: pd.Series, y: pd.Series, problem_type: str) -> float:
    """How well one column alone predicts the target, from 0 to 1.

    Regression: |Pearson| or |Spearman| for numbers, the correlation ratio for categories.
    Classification: cross-validated balanced accuracy of a small tree, which also catches
    non-monotonic rules and columns that are only filled in for one class.
    """
    numeric = column_kind(x) == "numeric"
    if not numeric and x.nunique() * LEAK_MIN_ROWS_PER_CATEGORY > len(x):
        return 0.0
    if problem_type == "regression":
        if numeric:
            if x.nunique() < 2:
                return 0.0
            scores = [abs(x.corr(y, method=m)) for m in ("pearson", "spearman")]
            return float(np.nanmax([0.0, *scores]))
        means = y.groupby(x.astype(str)).transform("mean")
        total = float(((y - y.mean()) ** 2).sum())
        return float(np.sqrt(((means - y.mean()) ** 2).sum() / total)) if total else 0.0
    column = x.astype(float) if numeric else pd.Series(pd.factorize(x)[0], index=x.index).astype(float)
    tree = DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced", random_state=0)
    folds = StratifiedKFold(3, shuffle=True, random_state=0)
    return float(cross_val_score(tree, column.to_frame(), y.astype(str), cv=folds, scoring="balanced_accuracy").mean())


def _leaks(data: pd.DataFrame, target: str, features: list[str], problem_type: str, cache: dict) -> list[str]:
    if len(data) > LEAK_MAX_ROWS:
        data = data.sample(LEAK_MAX_ROWS, random_state=0)
    y = data[target]
    if len(y) < LEAK_MIN_ROWS:
        return []
    if problem_type == "classification" and y.value_counts().min() < LEAK_MIN_CLASS_ROWS:
        return []
    for f in features:
        if (target, problem_type, f) not in cache:
            cache[target, problem_type, f] = single_feature_score(data[f], y, problem_type)
    return [f for f in features if cache[target, problem_type, f] >= LEAK_SCORE]


def before_training(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float,
    smote: bool = False,
    cache: dict | None = None,
) -> list[dict]:
    """Problems visible in the data and the chosen setup. Invalid setups are left to train().

    Pass the same `cache` dict in every call for one dataset to score each column only once.
    """
    features = [f for f in features if f != target and f in df.columns and column_kind(df[f]) != "datetime"]
    if target not in df.columns or not features:
        return []
    data = df[df[target].notna()]
    y = data[target]
    if y.nunique() < 2 or (problem_type == "regression" and column_kind(y) != "numeric"):
        return []
    out = []

    ids = [f for f in features if is_id_like(f, data[f])]
    leaks = _leaks(data, target, [f for f in features if f not in ids], problem_type, {} if cache is None else cache)
    for f in leaks:
        out.append(
            _warning(
                HIGH,
                "possible_leakage",
                f"“{f}” predicts “{target}” almost perfectly on its own. It may be a copy of the answer or something "
                "you only know afterwards. If you won't have it when making real predictions, unselect it.",
                [f],
            )
        )
    if ids:
        out.append(
            _warning(
                HIGH,
                "id_feature",
                f"{_names(ids)} {'looks like an ID' if len(ids) == 1 else 'look like IDs'}: almost every row has a "
                "different value. The model can memorise it, but it won't help with new rows. Better to unselect it.",
                ids,
            )
        )

    if problem_type == "classification":
        counts = y.value_counts()
        if counts.max() / counts.min() > balance.SEVERE_RATIO and not smote:
            out.append(
                _warning(
                    MEDIUM,
                    "class_imbalance",
                    f"“{counts.index[0]}” is {counts.max() / len(y):.0%} of the rows, so always answering that would "
                    "already look accurate. Don't trust accuracy here: look at F1 (macro), which counts every class "
                    "equally, and consider turning on class balancing (SMOTE).",
                    [target],
                )
            )
        rare = [str(k) for k, n in counts.items() if round(n * test_size) < MIN_TEST_ROWS_PER_CLASS]
        if rare:
            out.append(
                _warning(
                    MEDIUM,
                    "few_test_rows_per_class",
                    f"The test set will have fewer than {MIN_TEST_ROWS_PER_CLASS} rows of {_names(rare)}, so the scores "
                    "for that can change a lot by chance. Use a bigger test set, or cross-validation.",
                    [target],
                )
            )

    n_train = round(len(y) * (1 - test_size))
    if n_train < MIN_ROWS_PER_FEATURE * len(features):
        out.append(
            _warning(
                MEDIUM,
                "few_rows_per_feature",
                f"There are {n_train} training rows for {len(features)} columns. With fewer than "
                f"{MIN_ROWS_PER_FEATURE} rows per column the model can find patterns that are just chance. "
                "Keep only the columns you think matter, or add rows.",
                [],
            )
        )
    return to_py(out)


def after_training(result: dict) -> list[dict]:
    """Problems visible in a result from train.train()."""
    out = []
    classification = result["problem_type"] == "classification"
    metrics, baseline, target = result["metrics"], result["baseline"], result["target"]

    items = result["feature_importance"]["items"]
    total = sum(max(i["importance"], 0) for i in items)
    quality = metrics["balanced_accuracy"] if classification else metrics["r2"]
    if len(items) >= DOMINANT_MIN_FEATURES and total > 0 and quality is not None and quality >= NEAR_PERFECT:
        top = items[0]
        if top["importance"] / total >= DOMINANT_SHARE:
            out.append(
                _warning(
                    HIGH,
                    "dominant_feature",
                    f"The model is almost perfect and relies almost only on “{top['feature']}”. That often means the "
                    f"column gives “{target}” away. Check that you would really know it before the outcome.",
                    [top["feature"]],
                )
            )

    if classification:
        weak = (
            metrics["accuracy"] - baseline["accuracy"] <= MIN_ACCURACY_LIFT
            and metrics["balanced_accuracy"] - 1 / len(result["classes"]) <= MIN_BALANCED_LIFT
        )
        guess = f"always answering “{baseline['value']}”"
    else:
        weak = metrics["r2"] is None or metrics["r2"] <= MIN_R2
        guess = "always answering the average"
    if weak:
        out.append(
            _warning(
                HIGH,
                "not_better_than_baseline",
                f"The model does little or no better than {guess}. The selected columns may not carry enough "
                "information: try adding others, or check that the target is what you expect.",
                [],
            )
        )

    cv = result["cv"]
    if cv:
        scores, test = cv["metrics"][cv["primary"]], metrics[cv["primary"]]
        if test is not None and scores["mean"] - test > max(CV_GAP_STDS * scores["std"], CV_GAP_MIN):
            show = (lambda v: f"{v:.0%}") if classification else (lambda v: f"{v:.2f}")
            message = (
                f"The test score ({show(test)}) is well below cross-validation ({show(scores['mean'])}). The model may be "
                "overfitting, or the test rows may be different from the rest. Expect results closer to the lower number."
            )
            if result["preprocessing"]["outliers"] != "keep":
                message += " Outliers were only treated in the training rows, which can also cause this gap."
            out.append(_warning(MEDIUM, "test_below_cv", message, []))

    if classification:
        support = [c["support"] for c in result["per_class"] if c["support"]]
        imbalanced = max(support) / min(support) > balance.SEVERE_RATIO
        if imbalanced and metrics["accuracy"] - metrics["f1_macro"] > ACCURACY_F1_GAP:
            out.append(
                _warning(
                    MEDIUM,
                    "accuracy_misleading",
                    f"Accuracy ({metrics['accuracy']:.0%}) looks better than the model is, because most rows belong to one "
                    f"class. F1 (macro) counts every class equally and is {metrics['f1_macro']:.0%}.",
                    [target],
                )
            )
    return to_py(out)
