import re
import subprocess
from pathlib import Path

from src.config import JAVA_HEAP, TEST_ARFF_PATH, TRAIN_ARFF_PATH, WEKA_JAR_PATH

_TEST_HEADER = "=== Error on test data ==="


def build_weka_cmd(
    classifier_class: str,
    args: list[str],
    heap: str = JAVA_HEAP,
) -> list[str]:
    """Build a Java CLI command for invoking a Weka classifier via weka.Run."""
    return [
        "java",
        heap,
        "--add-opens=java.base/java.lang=ALL-UNNAMED",
        "-cp",
        str(WEKA_JAR_PATH),
        "weka.Run",
        classifier_class,
        *args,
    ]


def _extract_metric(section: str, label: str, suffix: str = "") -> float:
    pattern = rf"{re.escape(label)}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?){suffix}"
    match = re.search(pattern, section)
    if not match:
        raise ValueError(f"Metric '{label}' not found in Weka test output")
    return float(match.group(1))


def parse_test_metrics(eval_text: str) -> dict[str, float]:
    """Parse Correlation, R2, MAE, and RMSE strictly from Weka's test evaluation block."""
    if _TEST_HEADER not in eval_text:
        raise ValueError("Missing '=== Error on test data ===' section in Weka output")
    test_section = eval_text.split(_TEST_HEADER, 1)[1]

    correlation = _extract_metric(test_section, "Correlation coefficient")
    mae = _extract_metric(test_section, "Mean absolute error")
    rmse = _extract_metric(test_section, "Root mean squared error")
    rrse = _extract_metric(test_section, "Root relative squared error", r"\s*%")
    r2 = 1.0 - (rrse / 100.0) ** 2

    return {
        "Correlation": round(correlation, 4),
        "R2": round(r2, 4),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
    }


def run_weka_training(
    model_name: str,
    classifier_class: str,
    model_path: Path,
    eval_path: Path,
    extra_args: list[str] | None = None,
) -> dict[str, object]:
    """Train and evaluate a Weka classifier on the shared train/test ARFF split."""
    if not WEKA_JAR_PATH.exists():
        raise FileNotFoundError(f"Weka JAR not found at {WEKA_JAR_PATH}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-t",
        str(TRAIN_ARFF_PATH),
        "-T",
        str(TEST_ARFF_PATH),
        "-d",
        str(model_path),
        *(extra_args or []),
    ]
    cmd = build_weka_cmd(classifier_class, args)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Weka training failed for {model_name} (code {result.returncode}): {result.stderr}"
        )

    eval_path.write_text(result.stdout, encoding="utf-8")
    metrics = parse_test_metrics(result.stdout)
    return {
        "Model": model_name,
        "Classifier": classifier_class,
        "model_path": str(model_path),
        "eval_path": str(eval_path),
        **metrics,
    }
