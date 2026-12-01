"""Built-in example datasets, available offline (no network needed in the browser)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import datasets

from .data import clean_frame

SAMPLES = {
    "iris": {
        "title": "Iris flowers",
        "description": "150 flowers, 4 measurements. Predict the species (3 classes).",
        "target": "species",
        "task": "classification",
    },
    "churn": {
        "title": "Customer churn (synthetic)",
        "description": "1,000 generated customers with text columns and missing values. "
        "Predict whether they leave.",
        "target": "churn",
        "task": "classification",
    },
    "diabetes": {
        "title": "Diabetes progression",
        "description": "442 patients, 10 standardised measurements. "
        "Predict disease progression after one year.",
        "target": "progression",
        "task": "regression",
    },
}


def _iris() -> pd.DataFrame:
    bunch = datasets.load_iris(as_frame=True)
    df = bunch.frame.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
    df["species"] = bunch.target_names[bunch.target]
    return df.drop(columns="target")


def _diabetes() -> pd.DataFrame:
    df = datasets.load_diabetes(as_frame=True).frame
    return df.rename(columns={"target": "progression"})


def _churn(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Synthetic data with a known structure: short tenure, monthly contracts,
    high charges and many support calls raise the chance of churn."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.4, 0.15])
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n
    )
    tenure = rng.integers(1, 73, n)
    base = np.select([internet == "Fiber", internet == "DSL"], [80.0, 55.0], 25.0)
    monthly = np.round(base + rng.normal(0, 12, n), 2).clip(18, 120)
    support_calls = rng.poisson(1.5, n)
    senior = rng.random(n) < 0.16
    logit = (
        -0.6
        + 2.2 * (contract == "Month-to-month")
        - 1.8 * (contract == "Two year")
        - 0.07 * tenure
        + 0.035 * (monthly - 60)
        + 0.8 * support_calls
        + 0.9 * (payment == "Electronic check")
        + 0.5 * senior
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame(
        {
            "customer_id": [f"C{10000 + i}" for i in range(n)],
            "tenure_months": tenure,
            "contract": contract,
            "internet_service": internet,
            "payment_method": payment,
            "monthly_charges": monthly,
            "support_calls": support_calls,
            "senior": np.where(senior, "Yes", "No"),
            "churn": np.where(churn, "Yes", "No"),
        }
    )
    # Knock out some values so the missing-value handling has something to do.
    for col, frac in [("monthly_charges", 0.04), ("internet_service", 0.03), ("payment_method", 0.05)]:
        mask = rng.random(n) < frac
        df.loc[mask, col] = np.nan
    return df


_LOADERS = {"iris": _iris, "churn": _churn, "diabetes": _diabetes}


def load_sample(key: str) -> pd.DataFrame:
    if key not in _LOADERS:
        raise KeyError(key)
    return clean_frame(_LOADERS[key]())


def list_samples() -> list[dict]:
    return [{"key": key, **meta} for key, meta in SAMPLES.items()]
