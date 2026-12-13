import json
import shutil
import sys
import zipfile
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_COLUMNS,
    ARFF_RELATION,
    DATA_PROCESSED_DIR,
    DATA_RAW_PATH,
    DATA_SUMMARY_PATH,
    DATA_ZIP_PATH,
    DATETIME_COLUMN,
    FEATURE_COLUMNS,
    HIGH_LOAD_QUANTILE,
    METADATA_PATH,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_ARFF_PATH,
    TEST_CSV_PATH,
    TEST_SIZE,
    TRAIN_ARFF_PATH,
    TRAIN_CSV_PATH,
    WEATHER_FEATURES,
    ZONE_COLUMNS,
)
from src.features import extract_time_features, write_arff


def _ensure_raw_dataset() -> None:
    if DATA_RAW_PATH.exists():
        return
    if not DATA_ZIP_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {DATA_RAW_PATH} or {DATA_ZIP_PATH}")
    DATA_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA_ZIP_PATH) as archive:
        csv_members = [name for name in archive.namelist() if name.endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError(f"No CSV file found inside {DATA_ZIP_PATH}")
        with archive.open(csv_members[0]) as src_file, DATA_RAW_PATH.open("wb") as dst_file:
            shutil.copyfileobj(src_file, dst_file)


def preprocess() -> dict[str, object]:
    """Clean raw dataset, engineer features, split train/test, and export ARFF and metadata."""
    _ensure_raw_dataset()
    df = pd.read_csv(DATA_RAW_PATH)
    raw_rows = len(df)

    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = raw_rows - len(df)

    numeric_cols = WEATHER_FEATURES + ZONE_COLUMNS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    rows_before_dropna = len(df)
    df = df.dropna(subset=[DATETIME_COLUMN, *numeric_cols]).reset_index(drop=True)
    missing_rows_removed = rows_before_dropna - len(df)

    df[TARGET_COLUMN] = df[ZONE_COLUMNS].sum(axis=1)
    df = df.drop(columns=ZONE_COLUMNS)
    df = extract_time_features(df)
    clean_rows = len(df)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_CSV_PATH, index=False)
    test_df.to_csv(TEST_CSV_PATH, index=False)
    write_arff(train_df, TRAIN_ARFF_PATH, ARFF_RELATION)
    write_arff(test_df, TEST_ARFF_PATH, ARFF_RELATION)

    threshold = round(float(train_df[TARGET_COLUMN].quantile(HIGH_LOAD_QUANTILE)), 2)
    target_series = train_df[TARGET_COLUMN]

    metadata = {
        "high_load_quantile": HIGH_LOAD_QUANTILE,
        "high_load_threshold": threshold,
        "target_stats": {
            "min": round(float(target_series.min()), 2),
            "median": round(float(target_series.median()), 2),
            "p75": threshold,
            "max": round(float(target_series.max()), 2),
            "mean": round(float(target_series.mean()), 2),
        },
        "weather_stats": {
            col: {
                "min": round(float(train_df[col].min()), 3),
                "max": round(float(train_df[col].max()), 3),
                "median": round(float(train_df[col].median()), 3),
            }
            for col in WEATHER_FEATURES
        },
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "duplicates_removed": duplicates_removed,
        "missing_rows_removed": missing_rows_removed,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "final_columns": ALL_COLUMNS,
        "high_load_threshold": threshold,
    }
    DATA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = preprocess()
    print(json.dumps(result, indent=2, ensure_ascii=False))
