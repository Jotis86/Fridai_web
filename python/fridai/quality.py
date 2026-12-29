"""Plain-language warnings about common mistakes, before and after training.

Every check returns {severity, code, message, columns}. The thresholds are deliberately
conservative: a warning people learn to ignore is worse than none, so borderline cases
stay silent and each limit below says why it is where it is. For the same reason, no warnings
means "nothing detected", never "the data is fine", and a check that can't run says so.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from . import balance
from .data import DataError, column_kind, column_warnings, header_values
from .jsonsafe import to_py

HIGH, MEDIUM, INFO = "high", "medium", "info"

# One column that predicts the target this well on its own is nearly always a copy of it or
# something recorded after the outcome. Strong but honest predictors stay below: petal width
# reaches about 0.95 balanced accuracy on iris.
LEAK_SCORE = 0.99
# With fewer rows (or rows per class) a perfect score can be luck, so the check doesn't run.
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
# Two limits for imbalance, because being wrong costs differently in each place:
# - Above 3:1 (balance.MODERATE_RATIO) the leaderboard silently ranks by F1 macro. Guessing the
#   majority already scores 75% accuracy there, and switching metric costs the user nothing.
# - Above 10:1 (balance.SEVERE_RATIO) we interrupt with a warning. Guessing scores over 90%, so
#   accuracy is clearly misleading. Between both limits models usually still learn every class,
#   the Train step already shows an "imbalanced" badge, and a warning would mostly be noise.
IMBALANCE_WARNING_RATIO = balance.SEVERE_RATIO
# "Always answering X would look accurate" is only true if X is well over half of the rows.
MAJORITY_SHARE = 0.75
# With fewer test rows than this, every score comes with a warning: the 95% margin of an
# accuracy measured on 100 rows is up to +/-10 points.
SMALL_TEST_ROWS = 100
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
# A few extreme values can sink R² while typical errors are clearly smaller, so a lower MAE also
# counts. Compared with the median too: some models drift to it on skewed noise, which beats the
# mean by over 10% without having learnt anything.
MIN_MAE_GAIN = 0.10
# With imbalanced classes a useful model can lose to "always the majority" on accuracy, so finding
# each class more often than chance also counts. The gain has to be this many standard errors: with
# 200 datasets of pure noise per case (100-1,000 rows, 5-10% rare, SMOTE, all four models) at most
# 1 in 200 more passes than with accuracy alone, while a fixed margin of 0.10 let 3-36% through.
MIN_RECALL_ERRORS = 3
MIN_RECALL_LIFT = 0.05
# Accuracy is called misleading only if it really looks this much better than F1 macro.
ACCURACY_F1_GAP = 0.10


def _warning(severity: str, code: str, message: str, columns: list[str]) -> dict:
    return {"severity": severity, "code": code, "message": message, "columns": columns}


def _names(columns: list, limit: int = 3) -> str:
    shown = ", ".join(f"“{c}”" for c in columns[:limit])
    return shown + (f" and {len(columns) - limit} more" if len(columns) > limit else "")


def _small_test_warning(n_test: int, problem_type: str, trained: bool) -> dict:
    reason = (
        f"with so few, accuracy can be off by up to {98 / n_test**0.5:.0f} points just by chance"
        if problem_type == "classification"
        else "a few unusual rows can change them a lot"
    )
    verb, be = ("has", "are") if trained else ("will have", "will be")
    return _warning(
        MEDIUM,
        "small_test_set",
        f"The test set {verb} only {n_test} {'row' if n_test == 1 else 'rows'}, so its scores {be} unreliable: {reason}. "
        "Cross-validation gives a steadier estimate.",
        [],
    )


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


def _leaks(
    data: pd.DataFrame, target: str, features: list[str], problem_type: str, cache: dict
) -> tuple[list[str], list[dict]]:
    """Columns that look like leaks, and a warning for each reason why some couldn't be checked."""

    def not_checked(columns: list[str], reason: str) -> dict:
        return _warning(
            MEDIUM,
            "leakage_not_checked",
            f"We couldn't check if {_names(columns)} {'gives' if len(columns) == 1 else 'give'} “{target}” away: {reason}. "
            "Make sure yourself that you would have that information before the outcome.",
            columns,
        )

    if not features:
        return [], []
    if len(data) < LEAK_MIN_ROWS:
        return [], [not_checked(features, f"it needs at least {LEAK_MIN_ROWS} rows and there are {len(data)}")]
    if problem_type == "classification":
        smallest = int(data[target].value_counts().min())
        if smallest < LEAK_MIN_CLASS_ROWS:
            reason = f"it needs at least {LEAK_MIN_CLASS_ROWS} rows of every class and the rarest has {smallest}"
            return [], [not_checked(features, reason)]
    if len(data) > LEAK_MAX_ROWS:
        data = data.sample(frac=1, random_state=0)
        if problem_type == "classification":  # keep enough rows of the rare classes
            per_class = max(LEAK_MIN_CLASS_ROWS, LEAK_MAX_ROWS // data[target].nunique())
            data = data.groupby(target, sort=False).head(per_class)
        else:
            data = data.head(LEAK_MAX_ROWS)
    y = data[target]
    leaks, sparse, empty = [], [], []
    for f in features:
        # Correlations only use the rows with a value: two of them always line up perfectly.
        if problem_type == "regression" and column_kind(data[f]) == "numeric" and data[f].notna().sum() < LEAK_MIN_ROWS:
            empty.append(f)
            continue
        if column_kind(data[f]) != "numeric" and data[f].nunique() * LEAK_MIN_ROWS_PER_CATEGORY > len(data):
            sparse.append(f)
            continue
        if (target, problem_type, f) not in cache:
            cache[target, problem_type, f] = single_feature_score(data[f], y, problem_type)
        if cache[target, problem_type, f] >= LEAK_SCORE:
            leaks.append(f)
    unchecked = []
    if sparse:
        unchecked.append(not_checked(sparse, "too many different values for the number of rows"))
    if empty:
        unchecked.append(not_checked(empty, f"it needs at least {LEAK_MIN_ROWS} rows with a value"))
    return leaks, unchecked


def before_training(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float,
    smote: bool = False,
    cache: dict | None = None,
) -> list[dict]:
    """Problems visible in the data and the chosen setup. Raises DataError if it can't be checked.

    Pass the same `cache` dict in every call for one dataset to score each column only once.
    """
    features = [f for f in features if f != target and f in df.columns and column_kind(df[f]) != "datetime"]
    if target not in df.columns or not features:
        raise DataError("Choose a target and at least one feature to check the setup.")
    data = df[df[target].notna()]
    y = data[target]
    if y.nunique() < 2 or (problem_type == "regression" and column_kind(y) != "numeric"):
        raise DataError("This target can't be used for this type of problem.")
    out = []

    values = header_values(df)
    if values:
        out.append(
            _warning(
                MEDIUM,
                "no_header",
                f"Some column names look like data: {_names(values)}. If your file has no header row, its first row was "
                "used as the names: it won't be used for training, and it will appear in the notebook if you export it. "
                "Add a row with the column names and load the file again.",
                values,
            )
        )

    ids = [f for f in features if is_id_like(f, data[f])]
    leaks, unchecked = _leaks(data, target, [f for f in features if f not in ids], problem_type, {} if cache is None else cache)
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
    out += unchecked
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
        if counts.max() / counts.min() > IMBALANCE_WARNING_RATIO and not smote:
            top, rarest = counts.max() / len(y), counts.min() / len(y)
            why = (
                f"“{counts.index[0]}” is {top:.0%} of the rows, so always answering that would already look accurate."
                if top > MAJORITY_SHARE
                else f"“{counts.index[-1]}” is {'less than 1%' if rarest < 0.01 else f'only {rarest:.0%}'} of the rows, so a model that "
                "never finds it would lose almost no accuracy."
            )
            out.append(
                _warning(
                    MEDIUM,
                    "class_imbalance",
                    f"{why} Don't trust accuracy here: look at F1 (macro), which counts every class equally, and "
                    "consider turning on class balancing (SMOTE).",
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

    n_test = math.ceil(len(y) * test_size)  # rounds up, like train_test_split
    if n_test < SMALL_TEST_ROWS:
        out.append(_small_test_warning(n_test, problem_type, trained=False))
    n_train = len(y) - n_test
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


def for_example_data(warnings: list[dict]) -> list[dict]:
    """The example datasets are small on purpose, so there it's a fact to know, not a mistake."""
    return [
        {**w, "severity": INFO, "message": w["message"] + " That's normal in an example this small."}
        if w["code"] == "small_test_set"
        else w
        for w in warnings
    ]


def _finds_classes_better_than_chance(per_class: list[dict]) -> bool:
    """Whether recall, averaged over classes, beats a model that predicts as often but at random.

    Such a model would find each class as often as it predicts it. Classes with very few test
    rows are left out: there, one lucky hit looks like a big gain.
    """
    n_test = sum(c["support"] for c in per_class)
    enough = [c for c in per_class if c["support"] >= MIN_TEST_ROWS_PER_CLASS]
    if len(enough) < 2:
        return False
    shares = [c["predicted"] / n_test for c in enough]
    lift = sum(c["recall"] - p for c, p in zip(enough, shares)) / len(enough)
    error = math.sqrt(sum(p * (1 - p) / c["support"] for c, p in zip(enough, shares))) / len(enough)
    return lift > max(MIN_RECALL_LIFT, MIN_RECALL_ERRORS * error)


def after_training(result: dict) -> list[dict]:
    """Problems visible in a result from train.train()."""
    out = []
    classification = result["problem_type"] == "classification"
    metrics, baseline, target = result["metrics"], result["baseline"], result["target"]

    if result["n_test"] < SMALL_TEST_ROWS:
        out.append(_small_test_warning(result["n_test"], result["problem_type"], trained=True))

    items = result["feature_importance"]["items"]
    # A score that can't be computed is None: R² needs at least two rows, in the test set and in each fold.
    total = sum(max(i["importance"] or 0, 0) for i in items)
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
        weak = metrics["accuracy"] - baseline["accuracy"] <= MIN_ACCURACY_LIFT and not (
            _finds_classes_better_than_chance(result["per_class"])
        )
        guess = f"always answering “{baseline['value']}”"
    else:
        best_guess = min(baseline["mae"], baseline["median_mae"])
        weak = (metrics["r2"] is None or metrics["r2"] <= MIN_R2) and metrics["mae"] >= (1 - MIN_MAE_GAIN) * best_guess
        guess = "always answering the average or the median"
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
        if None not in (test, scores["mean"]) and scores["mean"] - test > max(CV_GAP_STDS * scores["std"], CV_GAP_MIN):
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
        imbalanced = max(support) / min(support) > IMBALANCE_WARNING_RATIO
        if imbalanced and metrics["accuracy"] - metrics["f1_macro"] > ACCURACY_F1_GAP:
            out.append(
                _warning(
                    MEDIUM,
                    "accuracy_misleading",
                    f"Accuracy ({metrics['accuracy']:.0%}) looks better than the model is, because it barely notices "
                    f"mistakes in the rare classes. F1 (macro) counts every class equally and is {metrics['f1_macro']:.0%}.",
                    [target],
                )
            )
    return to_py(out)
