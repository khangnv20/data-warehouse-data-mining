import gzip
import json
import shutil
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import (
    BEST_MODEL_INFO_PATH,
    BEST_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    OUTPUTS_DIR,
    PROJECT_ROOT,
)
from src.train_linear import train_linear
from src.train_m5p import train_m5p
from src.train_rf import train_rf


def train_and_compare() -> dict[str, object]:
    """Train all three models, compare test metrics, and save the lowest-RMSE model."""
    trainers = [
        ("Linear Regression", train_linear),
        ("M5P", train_m5p),
        ("Random Forest", train_rf),
    ]

    results = []
    for name, trainer in trainers:
        print(f"Training {name}...")
        res = trainer()
        print(
            f"  -> Correlation={res['Correlation']:.4f}, R2={res['R2']:.4f}, "
            f"MAE={res['MAE']:.2f}, RMSE={res['RMSE']:.2f}"
        )
        results.append(res)

    columns = ["Model", "Classifier", "Correlation", "R2", "MAE", "RMSE"]
    comparison_df = pd.DataFrame(results)[columns].sort_values("RMSE", ascending=True).reset_index(drop=True)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_row = comparison_df.iloc[0]
    best_result = next(r for r in results if r["Model"] == best_row["Model"])
    source_path = Path(str(best_result["model_path"]))
    shutil.copy2(source_path, BEST_MODEL_PATH)
    with source_path.open("rb") as src_file, gzip.open(
        BEST_MODEL_PATH.with_suffix(".model.gz"), "wb", compresslevel=9
    ) as gz_file:
        shutil.copyfileobj(src_file, gz_file)

    best_info = {
        "model_name": str(best_row["Model"]),
        "classifier_class": str(best_row["Classifier"]),
        "source_model_path": str(source_path.relative_to(PROJECT_ROOT)),
        "best_model_path": str(BEST_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "selection_criterion": "Lowest RMSE on test set",
        "metrics": {
            "Correlation": float(best_row["Correlation"]),
            "R2": float(best_row["R2"]),
            "MAE": float(best_row["MAE"]),
            "RMSE": float(best_row["RMSE"]),
        },
    }
    BEST_MODEL_INFO_PATH.write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    return best_info


if __name__ == "__main__":
    info = train_and_compare()
    print("\nBest model selected:")
    print(json.dumps(info, indent=2))
