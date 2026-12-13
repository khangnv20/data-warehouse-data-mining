import json
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_SEED
from src.weka_utils import run_weka_training


def train_rf() -> dict[str, object]:
    """Train and evaluate Weka RandomForest on the processed train/test ARFF files."""
    return run_weka_training(
        model_name="Random Forest",
        classifier_class="weka.classifiers.trees.RandomForest",
        model_path=MODELS_DIR / "random_forest.model",
        eval_path=OUTPUTS_DIR / "random_forest_eval.txt",
        extra_args=["-I", "100", "-S", str(RANDOM_SEED), "-num-slots", "0"],
    )


if __name__ == "__main__":
    print(json.dumps(train_rf(), indent=2))
