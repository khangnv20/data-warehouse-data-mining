import json
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.weka_utils import run_weka_training


def train_m5p() -> dict[str, object]:
    """Train and evaluate Weka M5P model tree on the processed train/test ARFF files."""
    return run_weka_training(
        model_name="M5P",
        classifier_class="weka.classifiers.trees.M5P",
        model_path=MODELS_DIR / "m5p.model",
        eval_path=OUTPUTS_DIR / "m5p_eval.txt",
        extra_args=["-M", "4.0"],
    )


if __name__ == "__main__":
    print(json.dumps(train_m5p(), indent=2))
