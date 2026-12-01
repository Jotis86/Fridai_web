import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """Numeric + text columns, missing values, an ID column and a constant column."""
    rng = np.random.default_rng(0)
    n = 200
    color = rng.choice(["red", "green", "blue"], n).astype(object)
    size = rng.normal(10, 3, n)
    weight = rng.normal(50, 10, n)
    label = np.where((color == "red") | (size > 12), "yes", "no")
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "color": color,
            "size": size,
            "weight": weight,
            "constant": 1,
            "label": label,
            "price": size * 3 + weight * 0.5 + rng.normal(0, 1, n),
        }
    )
    df.loc[::17, "size"] = np.nan
    df.loc[::23, "color"] = np.nan
    return df
