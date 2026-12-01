"""Convert numpy / pandas values into plain JSON-safe Python values."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def to_py(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and containers to JSON-safe values.

    NaN / NaT / inf become None so the result can go through json.dumps.
    """
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_py(v) for v in value.tolist()]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)
