"""Export a trained model as a Jupyter notebook that reproduces it without FridAI.

The notebook is plain JSON (nbformat 4.5), so the nbformat package isn't needed. Its code only
uses pandas and scikit-learn, plus imbalanced-learn when SMOTE was on. Every name that comes
from the user's file goes into the code through repr(), so odd column names can't break it.
"""

from __future__ import annotations

import platform
import re

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from . import data as data_mod
from . import evaluate
from .train import CLASSIFICATION, RANDOM_STATE, TrainedModel


def _cell(kind: str, index: int, text: str) -> dict:
    cell = {"cell_type": kind, "id": f"cell-{index}", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def _inline(text: str) -> str:
    """User text as Markdown inline code."""
    return "`" + re.sub(r"[`\s]+", " ", str(text)).strip() + "`"


def _call(estimator, always: dict | None = None) -> str:
    """Source code that rebuilds a scikit-learn object: its non-default parameters, plus `always`."""
    cls = type(estimator)
    defaults = cls().get_params(deep=False)
    params = {
        k: v for k, v in estimator.get_params(deep=False).items() if k in (always or {}) or repr(v) != repr(defaults[k])
    }
    return f"{cls.__name__}({', '.join(f'{k}={v!r}' for k, v in params.items())})"


def _import(*objects) -> list[str]:
    """Import lines from the public modules (sklearn.svm, not sklearn.svm._classes)."""
    modules: dict[str, set[str]] = {}
    for obj in objects:
        cls = type(obj)
        module = ".".join(part for part in cls.__module__.split(".") if not part.startswith("_"))
        if module.startswith("imblearn.over_sampling"):
            module = "imblearn.over_sampling"
        modules.setdefault(module, set()).add(cls.__name__)
    return [f"from {m} import {', '.join(sorted(names))}" for m, names in sorted(modules.items())]


def _load_code(df: pd.DataFrame, source: dict) -> str:
    if source.get("embed"):
        # Exact round trip: full float precision, and "None" stays a category.
        csv = df.to_csv(index=False, lineterminator="\n")
        read = (
            f"CSV_TEXT = {_multiline(csv)}\n\n"
            'df = pd.read_csv(io.StringIO(CSV_TEXT), keep_default_na=False, na_values=[""], float_precision="round_trip")'
        )
    else:
        read = (
            f"CSV_PATH = {source['name']!r}  # change this if the file is somewhere else\n\n"
            f"df = pd.read_csv(CSV_PATH, sep={source['sep']!r}, encoding=\"utf-8-sig\", encoding_errors=\"replace\")"
        )
    return f"""{read}
df.columns = [str(c).strip() for c in df.columns]

# Text columns as plain objects with NaN for missing values; True/False as text categories.
for col in df.columns:
    if is_bool_dtype(df[col]):
        df[col] = df[col].map(str).astype("object")
    elif not is_numeric_dtype(df[col]):
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)

print(df.shape)
df.head()"""


def _multiline(text: str) -> str:
    """A readable triple-quoted literal when it is safe, repr() otherwise."""
    if "\\" in text or '"""' in text or text.endswith('"') or not text.isprintable() and re.search(r"[^\n\x20-\x7e]", text):
        return repr(text)
    return f'"""\\\n{text}"""'


_OUTLIERS = {
    "cap": """
def cap_outliers(X):
    \"\"\"Clip values outside Q1 - {k} IQR ... Q3 + {k} IQR.\"\"\"
    X = X.copy()
    for col, (low, high) in outlier_limits(X).items():
        if ((X[col] < low) | (X[col] > high)).any():
            X[col] = X[col].clip(low, high)
    return X


X_train = cap_outliers(X_train)""",
    "remove": """
def outlier_rows(X):
    \"\"\"Rows with any value outside Q1 - {k} IQR ... Q3 + {k} IQR.\"\"\"
    outlier = pd.Series(False, index=X.index)
    for col, (low, high) in outlier_limits(X).items():
        outlier |= (X[col] < low) | (X[col] > high)
    return outlier


keep = ~outlier_rows(X_train)
X_train, y_train = X_train[keep], y_train[keep]""",
}


def _split_code(result: dict, y: pd.Series) -> str:
    classification = result["problem_type"] == CLASSIFICATION
    lines = ["data = df[df[TARGET].notna()]", "X = data[NUMERIC + CATEGORICAL]"]
    if not classification:
        lines.append("y = data[TARGET].astype(float)")
    elif ptypes.is_float_dtype(y) and np.all(np.mod(y.dropna().to_numpy(), 1) == 0):
        lines.append("y = data[TARGET].astype(int)")
    else:
        lines.append("y = data[TARGET]")
    stratify = "y" if result["stratified"] else "None"
    lines += [
        "",
        "X_train, X_test, y_train, y_test = train_test_split(",
        f"    X, y, test_size={result['test_size']!r}, random_state=RANDOM_STATE, stratify={stratify}",
        ")",
    ]
    mode = result["preprocessing"]["outliers"]
    if mode in _OUTLIERS:
        lines += [
            "",
            "",
            "# Outliers are treated in the training rows only; the test rows stay as they are.",
            "def outlier_limits(X):",
            "    limits = {}",
            "    for col in NUMERIC:",
            "        q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)",
            f"        if X[col].nunique() >= {data_mod.MIN_UNIQUE_FOR_OUTLIERS} and q3 > q1:",
            f"            limits[col] = (q1 - {data_mod.IQR_FACTOR} * (q3 - q1), q3 + {data_mod.IQR_FACTOR} * (q3 - q1))",
            "    return limits",
            "",
            _OUTLIERS[mode].replace("{k}", str(data_mod.IQR_FACTOR)),
        ]
    return "\n".join([*lines, "", 'print(len(X_train), "training rows,", len(X_test), "test rows")'])


def _pipeline_code(trained: TrainedModel, result: dict) -> tuple[str, list]:
    steps = trained.pipeline.named_steps
    used, transformers = [], []
    for name, pipe, _ in steps["prep"].transformers:
        parts = []
        for step, transformer in pipe.steps:
            used.append(transformer)
            parts.append(f'("{step}", {_call(transformer)})')
        columns = "NUMERIC" if name == "num" else "CATEGORICAL"
        transformers.append(f'    ("{name}", Pipeline([{", ".join(parts)}]), {columns}),')
    lines = ["preprocess = ColumnTransformer([", *transformers, "])", ""]
    lines += [f"model = {_call(steps['model'], always=result['params'])}", ""]
    used.append(steps["model"])
    if "smote" in steps:
        used.append(steps["smote"])
        lines += [
            "# imbalanced-learn's pipeline applies SMOTE only while fitting, never to the rows being predicted.",
            "pipeline = ImbPipeline([",
            '    ("prep", preprocess),',
            f'    ("smote", {_call(steps["smote"])}),',
            '    ("model", model),',
            "])",
        ]
    else:
        lines.append('pipeline = Pipeline([("prep", preprocess), ("model", model)])')
    return "\n".join([*lines, "pipeline"]), used


_CV = """
cv = cross_validate(
    pipeline,
    X_train,
    y_train,
    cv={splitter}(n_splits={folds}, shuffle=True, random_state=RANDOM_STATE),
    scoring={scoring},
)
cv_scores = pd.DataFrame({{{columns}}})
cv_scores.agg(["mean", lambda s: s.std(ddof=0)]).set_axis(["mean", "std"])"""

_CLASSIFICATION_METRICS = """
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, labels=pipeline.classes_, zero_division=0
)
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
    "precision_macro": precision.mean(),
    "recall_macro": recall.mean(),
    "f1_macro": f1.mean(),
}
# Baseline: always predict the most frequent class.
baseline = {"accuracy": (y_test == y_train.value_counts().idxmax()).mean()}"""

_REGRESSION_METRICS = """
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

metrics = {
    "r2": r2_score(y_test, y_pred),
    "mae": mean_absolute_error(y_test, y_pred),
    "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
}
# Baseline: always predict the training mean.
mean = np.full(len(y_test), y_train.mean())
baseline = {"mae": mean_absolute_error(y_test, mean), "rmse": mean_squared_error(y_test, mean) ** 0.5}"""


def _comparison_code(result: dict) -> str:
    lines = [f"    {name!r}: {value!r}," for name, value in result["metrics"].items()]
    return "\n".join(
        [
            "",
            "",
            "# What FridAI showed, to check that this notebook reproduces it.",
            "fridai = {",
            *lines,
            "}",
            'pd.DataFrame({"this notebook": metrics, "FridAI": fridai, "baseline": baseline}).reindex(list(metrics))',
        ]
    )


def _importance_code(result: dict) -> str:
    lines = ["X_eval, y_eval = X_test, y_test"]
    if result["n_test"] > evaluate.MAX_PERMUTATION_ROWS:
        lines = [
            f"X_eval = X_test.sample({evaluate.MAX_PERMUTATION_ROWS}, random_state=0)",
            "y_eval = y_test.loc[X_eval.index]",
        ]
    scoring = result["feature_importance"]["metric"]
    return "\n".join(
        [
            *lines,
            "permutation = permutation_importance(",
            f"    pipeline, X_eval, y_eval, scoring={scoring!r}, n_repeats={evaluate.PERMUTATION_REPEATS}, random_state=0",
            ")",
            "importance = pd.DataFrame(",
            '    {"importance": permutation.importances_mean, "std": permutation.importances_std}, index=X_eval.columns',
            ').sort_values("importance", ascending=False)',
            "importance",
        ]
    )


def _versions() -> dict[str, str | None]:
    """What is running now, i.e. what produced the results. None: not available."""
    import sklearn

    try:
        import imblearn
    except ImportError:
        imblearn = None
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__ if imblearn else None,
    }


_VERSIONS = """
# Versions that produced the results in FridAI. Other versions can give different numbers.
import platform
from importlib.metadata import PackageNotFoundError, version

GENERATED_WITH = {generated!r}
NOT_USED = {not_used!r}  # this model doesn't need it


def installed(name):
    try:
        return platform.python_version() if name == "python" else version(name)
    except PackageNotFoundError:
        return "not installed"


different = []
for name, expected in GENERATED_WITH.items():
    current = installed(name)
    print(f"{{name}}: results generated with {{expected or 'none'}}, running {{current}}")
    # Python patch releases (3.14.0, 3.14.2...) don't change the results.
    parts = 2 if name == "python" else None
    if name not in NOT_USED and current.split(".")[:parts] != str(expected).split(".")[:parts]:
        different.append(name)
if different:
    print("\\nWARNING: different version of " + ", ".join(different) + ". The numbers below may not match FridAI's.")
else:
    print("\\nNo relevant differences: the numbers should match FridAI's.")"""


def build_notebook(df: pd.DataFrame, trained: TrainedModel, result: dict, source: dict) -> dict:
    """The notebook as a dict ready for json.dumps.

    `source` says where the data comes from: {"name", "sep"} for a user's file, which is only
    referenced by name, or {"name", "embed": True} to include the rows (example datasets).
    """
    classification = trained.problem_type == CLASSIFICATION
    smote, cv = result["smote"] is not None, result["cv"]
    pipeline_code, used = _pipeline_code(trained, result)
    versions = _versions()
    not_used = [] if smote else ["imbalanced-learn"]
    packages = " ".join(f"{k}=={v}" for k, v in versions.items() if k != "python" and k not in not_used)

    selection = ["train_test_split"]
    if cv:
        selection += ["StratifiedKFold" if classification else "KFold", "cross_validate"]
    metric_names = (
        "accuracy_score, balanced_accuracy_score, precision_recall_fscore_support"
        if classification
        else "mean_absolute_error, mean_squared_error, r2_score"
    )
    imports = [
        *(["import io", ""] if source.get("embed") else []),
        "import numpy as np",
        "import pandas as pd",
        *(["from imblearn.pipeline import Pipeline as ImbPipeline"] if smote else []),
        "from pandas.api.types import is_bool_dtype, is_numeric_dtype",
        "from sklearn.compose import ColumnTransformer",
        "from sklearn.inspection import permutation_importance",
        f"from sklearn.metrics import {metric_names}",
        f"from sklearn.model_selection import {', '.join(sorted(selection))}",
        "from sklearn.pipeline import Pipeline",
        *_import(*used),
        "",
        f"RANDOM_STATE = {RANDOM_STATE}",
        f"TARGET = {trained.target!r}",
        f"NUMERIC = {trained.numeric!r}",
        f"CATEGORICAL = {trained.categorical!r}",
    ]
    data_note = (
        "The example data is included in this notebook."
        if source.get("embed")
        else f"This notebook has the names of your file and its columns, but not its rows: "
        f"put {_inline(source['name'])} in the same folder before running it. If the file has no header row, its first "
        "row was read as the column names, so those values do appear here."
    )
    cells = [
        ("code", _VERSIONS.format(generated=versions, not_used=not_used)),
        (
            "markdown",
            f"# Predicting {_inline(trained.target)} with {trained.model_label}\n\n"
            f"Exported from FridAI. It repeats the same steps with the same settings. {data_note}\n\n"
            "Install the same versions to get the same numbers (others may differ slightly):\n\n"
            f"```\npip install {packages}\n```",
        ),
        ("code", "\n".join(imports)),
        ("markdown", "## Load the data"),
        ("code", _load_code(df, source)),
        ("markdown", "## Split into training and test rows"),
        ("code", _split_code(result, df[trained.target])),
        ("markdown", "## Preprocessing and model\n\nEverything here is learned from the training rows only."),
        ("code", pipeline_code),
    ]
    if cv:
        scoring = (
            {"accuracy": "accuracy", "f1_macro": "f1_macro"}
            if classification
            else {"r2": "r2", "mae": "neg_mean_absolute_error"}
        )
        columns = ", ".join(f'"{m}": {"-" if m == "mae" else ""}cv["test_{m}"]' for m in scoring)
        code = _CV.format(
            splitter="StratifiedKFold" if classification else "KFold", folds=cv["folds"], scoring=scoring, columns=columns
        )
        cells += [("markdown", "## Cross-validation"), ("code", code)]
    cells += [
        ("markdown", "## Test results"),
        ("code", (_CLASSIFICATION_METRICS if classification else _REGRESSION_METRICS) + _comparison_code(result)),
        (
            "markdown",
            "## What drives the predictions\n\nPermutation importance: how much the test score drops when a column's values are shuffled.",
        ),
        ("code", _importance_code(result)),
    ]
    return {
        "cells": [_cell(kind, i, text) for i, (kind, text) in enumerate(cells)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def file_name(source_name: str, model_key: str) -> str:
    stem = re.sub(r"\.[A-Za-z]{1,4}$", "", source_name)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").lower() or "model"
    return f"{slug}-{model_key.replace('_', '-')}.ipynb"
