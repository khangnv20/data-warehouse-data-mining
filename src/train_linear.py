import json
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.weka_utils import run_weka_training


def train_linear() -> dict[str, object]:
    """Train and evaluate Weka LinearRegression on the processed train/test ARFF files."""
    return run_weka_training(
        model_name="Linear Regression",
        classifier_class="weka.classifiers.functions.LinearRegression",
        model_path=MODELS_DIR / "linear_regression.model",
        eval_path=OUTPUTS_DIR / "linear_regression_eval.txt",
    )


if __name__ == "__main__":
    print(json.dumps(train_linear(), indent=2))
