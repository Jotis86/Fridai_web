"""Model catalogue: which algorithms exist, their tunable parameters and a plain-language guide.

The UI builds its controls from `catalog()`, and `build_model()` turns the user's
choices back into a scikit-learn estimator, clamping every value to its allowed range.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR

from .data import DataError

RANDOM_STATE = 42


def _int(name, label, lo, hi, default, step=1, help="", none_label=None):
    spec = {"name": name, "label": label, "type": "int", "min": lo, "max": hi, "step": step, "default": default, "help": help}
    if none_label:
        # The slider's top value means "no limit" (None in scikit-learn).
        spec["none_label"] = none_label
    return spec


def _float(name, label, lo, hi, default, help="", log=False):
    return {"name": name, "label": label, "type": "float", "min": lo, "max": hi, "default": default, "help": help, "log": log}


def _choice(name, label, options, default, help=""):
    return {"name": name, "label": label, "type": "choice", "options": options, "default": default, "help": help}


_TREES = _int("n_estimators", "Number of trees", 10, 500, 100, 10, "More trees are steadier but slower.")
_DEPTH = _int("max_depth", "Maximum depth", 1, 30, 30, 1, "Shallower trees generalise better; deeper ones capture more detail.", none_label="No limit")
_SPLIT = _int("min_samples_split", "Min. rows to split", 2, 20, 2, 1, "Higher values make the trees more conservative.")
_LEAF = _int("min_samples_leaf", "Min. rows per leaf", 1, 20, 1, 1, "Higher values smooth predictions and reduce overfitting.")
_C = _float("C", "Regularisation (C)", 0.01, 100.0, 1.0, "Lower values give a simpler model; higher values fit the training data more closely.", log=True)
_KERNEL = _choice("kernel", "Kernel", ["rbf", "linear", "poly"], "rbf", "rbf handles curved boundaries; linear is faster and simpler.")
_GB_TREES = _int("n_estimators", "Boosting rounds", 10, 500, 100, 10, "More rounds learn more, but can overfit.")
_LR = _float("learning_rate", "Learning rate", 0.01, 1.0, 0.1, "Smaller steps need more rounds but usually generalise better.", log=True)
_GB_DEPTH = _int("max_depth", "Tree depth", 1, 10, 3, 1, "Boosting works best with shallow trees.")

MODELS: dict[str, list[dict]] = {
    "classification": [
        {
            "key": "random_forest",
            "label": "Random Forest",
            "params": [_TREES, _DEPTH, _SPLIT, _LEAF],
            "scaling": "none",
            "good_for": ["Strong default with little tuning", "Non-linear relationships", "Robust to outliers"],
            "watch_out": "Large forests can be slow on big datasets.",
        },
        {
            "key": "logistic_regression",
            "label": "Logistic Regression",
            "params": [_C, _int("max_iter", "Max. iterations", 100, 2000, 1000, 100, "Raise it if the model doesn't converge.")],
            "scaling": "standard",
            "good_for": ["Simple and interpretable", "Fast baseline", "Linearly separable data"],
            "watch_out": "Misses curved relationships unless you engineer features.",
        },
        {
            "key": "svm",
            "label": "Support Vector Machine",
            "params": [_C, _KERNEL],
            "scaling": "standard",
            "good_for": ["Clear margins between classes", "Many features, few rows"],
            "watch_out": "Slow beyond a few thousand rows. Needs scaling.",
        },
        {
            "key": "gradient_boosting",
            "label": "Gradient Boosting",
            "params": [_GB_TREES, _LR, _GB_DEPTH],
            "scaling": "none",
            "good_for": ["Often the most accurate", "Mixed data types", "Feature interactions"],
            "watch_out": "Trains one tree after another, so it's slower than Random Forest.",
        },
    ],
    "regression": [
        {
            "key": "linear_regression",
            "label": "Linear Regression",
            "params": [],
            "scaling": "none",
            "good_for": ["Simple and interpretable", "Fast baseline", "Linear relationships"],
            "watch_out": "Misses curved relationships and is sensitive to outliers.",
        },
        {
            "key": "random_forest",
            "label": "Random Forest",
            "params": [_TREES, _DEPTH, _SPLIT, _LEAF],
            "scaling": "none",
            "good_for": ["Strong default with little tuning", "Non-linear relationships", "Robust to outliers"],
            "watch_out": "Can't predict values outside the range seen in training.",
        },
        {
            "key": "svm",
            "label": "Support Vector Regression",
            "params": [
                _C,
                _KERNEL,
                _float("epsilon", "Epsilon", 0.01, 10.0, 0.1, "Errors smaller than this are ignored.", log=True),
            ],
            "scaling": "standard",
            "good_for": ["Robust to outliers", "Many features, few rows"],
            "watch_out": "Slow beyond a few thousand rows. Needs scaling.",
        },
        {
            "key": "gradient_boosting",
            "label": "Gradient Boosting",
            "params": [_GB_TREES, _LR, _GB_DEPTH],
            "scaling": "none",
            "good_for": ["Often the most accurate", "Mixed data types", "Feature interactions"],
            "watch_out": "Trains one tree after another, so it's slower than Random Forest.",
        },
    ],
}

_ESTIMATORS = {
    ("classification", "random_forest"): lambda p: RandomForestClassifier(random_state=RANDOM_STATE, **p),
    ("classification", "logistic_regression"): lambda p: LogisticRegression(random_state=RANDOM_STATE, **p),
    ("classification", "svm"): lambda p: SVC(probability=True, random_state=RANDOM_STATE, **p),
    ("classification", "gradient_boosting"): lambda p: GradientBoostingClassifier(random_state=RANDOM_STATE, **p),
    ("regression", "linear_regression"): lambda p: LinearRegression(**p),
    ("regression", "random_forest"): lambda p: RandomForestRegressor(random_state=RANDOM_STATE, **p),
    ("regression", "svm"): lambda p: SVR(**p),
    ("regression", "gradient_boosting"): lambda p: GradientBoostingRegressor(random_state=RANDOM_STATE, **p),
}

DEFAULT_MODEL = "random_forest"
SLOW_MODELS = {"svm"}


def catalog() -> dict[str, list[dict]]:
    return MODELS


def get_spec(problem_type: str, key: str) -> dict:
    for spec in MODELS.get(problem_type, []):
        if spec["key"] == key:
            return spec
    raise DataError(f"Unknown model '{key}' for {problem_type}.")


def clean_params(spec: dict, params: dict[str, Any] | None) -> dict[str, Any]:
    """Validate user parameters against the spec: clamp numbers, reject unknown choices."""
    params = params or {}
    out: dict[str, Any] = {}
    for p in spec["params"]:
        value = params.get(p["name"], p["default"])
        if p["type"] == "choice":
            out[p["name"]] = value if value in p["options"] else p["default"]
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float(p["default"])
        number = min(max(number, p["min"]), p["max"])
        if p["type"] == "int":
            number = int(round(number))
            if p.get("none_label") and number >= p["max"]:
                out[p["name"]] = None
                continue
        out[p["name"]] = number
    return out


def build_model(problem_type: str, key: str, params: dict[str, Any] | None = None):
    spec = get_spec(problem_type, key)
    cleaned = clean_params(spec, params)
    return _ESTIMATORS[(problem_type, key)](cleaned), spec, cleaned
