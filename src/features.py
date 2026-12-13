from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_COLUMNS,
    ARFF_RELATION,
    DATETIME_COLUMN,
    DATETIME_FORMAT,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_FEATURES,
    WEATHER_FEATURES,
)


def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Datetime into ordered numeric time and weather feature columns."""
    out = df.copy()
    if pd.api.types.is_datetime64_any_dtype(out[DATETIME_COLUMN]):
        dt_series = out[DATETIME_COLUMN]
    else:
        dt_series = pd.to_datetime(out[DATETIME_COLUMN], format=DATETIME_FORMAT)

    out["Month"] = dt_series.dt.month.astype(int)
    out["Day"] = dt_series.dt.day.astype(int)
    out["DayOfWeek"] = dt_series.dt.day_of_week.astype(int)
    out["Hour"] = dt_series.dt.hour.astype(int)
    out["Minute"] = dt_series.dt.minute.astype(int)
    out = out.drop(columns=[DATETIME_COLUMN])

    ordered = ALL_COLUMNS if TARGET_COLUMN in out.columns else FEATURE_COLUMNS
    return out[ordered]


def build_inference_frame(dt: datetime, weather: dict[str, float]) -> pd.DataFrame:
    """Build a single-row feature frame with missing target for Weka inference."""
    row: dict[str, object] = {DATETIME_COLUMN: pd.Timestamp(dt)}
    for col in WEATHER_FEATURES:
        row[col] = float(weather[col])
    row[TARGET_COLUMN] = np.nan
    return extract_time_features(pd.DataFrame([row]))


def _format_arff_value(value: object, is_int: bool) -> str:
    if pd.isna(value):
        return "?"
    if is_int:
        return str(int(value))
    formatted = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return "0" if formatted in ("", "-0") else formatted


def write_arff(
    df: pd.DataFrame,
    filepath: Path | str,
    relation_name: str = ARFF_RELATION,
) -> Path:
    """Write a DataFrame to an ARFF file with numeric attribute declarations."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ALL_COLUMNS if set(ALL_COLUMNS).issubset(df.columns) else list(df.columns)
    time_set = set(TIME_FEATURES)
    is_int_col = [col in time_set for col in cols]

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"@relation {relation_name}\n\n")
        for col in cols:
            handle.write(f"@attribute {col} numeric\n")
        handle.write("\n@data\n")
        for row in df[cols].itertuples(index=False, name=None):
            values = [
                _format_arff_value(val, is_int)
                for val, is_int in zip(row, is_int_col)
            ]
            handle.write(",".join(values) + "\n")

    return path
