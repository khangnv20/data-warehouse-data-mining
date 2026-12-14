import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARFF_RELATION,
    BEST_MODEL_INFO_PATH,
    BEST_MODEL_PATH,
    HIGH_LOAD_LABEL,
    METADATA_PATH,
    NORMAL_LOAD_LABEL,
)
from src.features import build_inference_frame, write_arff
from src.weka_utils import build_weka_cmd

TEST_SCENARIOS = [
    {
        "name": "03:00 sáng mát mẻ",
        "dt": datetime(2017, 4, 1, 3, 0),
        "weather": {
            "Temperature": 16.50,
            "Humidity": 81.10,
            "WindSpeed": 0.072,
            "GeneralDiffuseFlows": 0.037,
            "DiffuseFlows": 0.100,
        },
    },
    {
        "name": "12:00 trưa nắng nóng",
        "dt": datetime(2017, 7, 1, 12, 0),
        "weather": {
            "Temperature": 29.58,
            "Humidity": 39.59,
            "WindSpeed": 4.922,
            "GeneralDiffuseFlows": 840.0,
            "DiffuseFlows": 121.1,
        },
    },
    {
        "name": "20:00 tối giờ cao điểm",
        "dt": datetime(2017, 7, 4, 20, 0),
        "weather": {
            "Temperature": 25.15,
            "Humidity": 78.50,
            "WindSpeed": 4.925,
            "GeneralDiffuseFlows": 28.59,
            "DiffuseFlows": 24.50,
        },
    },
    {
        "name": "Cuối tuần (Chủ nhật 09:00)",
        "dt": datetime(2017, 5, 7, 9, 0),
        "weather": {
            "Temperature": 20.51,
            "Humidity": 56.22,
            "WindSpeed": 0.079,
            "GeneralDiffuseFlows": 493.7,
            "DiffuseFlows": 482.8,
        },
    },
]


def load_metadata() -> dict[str, object]:
    """Load threshold and training feature statistics from metadata JSON."""
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_best_model_info() -> dict[str, object]:
    """Load metadata for the selected best model."""
    return json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))


def _parse_weka_csv_prediction(stdout: str) -> float:
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("1,"):
            parts = line.split(",")
            if len(parts) >= 3:
                return float(parts[2].strip())
    raise RuntimeError(f"Failed to parse Weka prediction from output:\n{stdout}")


def _ensure_best_model() -> None:
    if BEST_MODEL_PATH.exists():
        return
    gz_path = BEST_MODEL_PATH.with_suffix(".model.gz")
    if not gz_path.exists():
        raise FileNotFoundError(f"Best model not found at {BEST_MODEL_PATH} or {gz_path}")
    import gzip
    import shutil

    with gzip.open(gz_path, "rb") as src_file, BEST_MODEL_PATH.open("wb") as dst_file:
        shutil.copyfileobj(src_file, dst_file)


def predict_power(dt: datetime, weather: dict[str, float]) -> dict[str, object]:
    """Predict total power consumption and high-load status using the best Weka model."""
    _ensure_best_model()
    metadata = load_metadata()
    best_info = load_best_model_info()
    frame = build_inference_frame(dt, weather)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_arff = Path(tmp_dir) / "input.arff"
        write_arff(frame, tmp_arff, ARFF_RELATION)
        cmd = build_weka_cmd(
            str(best_info["classifier_class"]),
            [
                "-l",
                str(BEST_MODEL_PATH),
                "-T",
                str(tmp_arff),
                "-classifications",
                "weka.classifiers.evaluation.output.prediction.CSV",
            ],
            heap="-Xmx2g",
        )
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Weka inference failed (code {result.returncode}): {result.stderr}"
            )

    predicted_power = _parse_weka_csv_prediction(result.stdout)
    threshold = float(metadata["high_load_threshold"])
    is_high_load = predicted_power >= threshold
    delta = predicted_power - threshold

    return {
        "predicted_power": round(predicted_power, 2),
        "threshold": round(threshold, 2),
        "delta": round(delta, 2),
        "delta_pct": round(delta / threshold * 100.0, 1),
        "is_high_load": is_high_load,
        "label": HIGH_LOAD_LABEL if is_high_load else NORMAL_LOAD_LABEL,
        "model_name": str(best_info["model_name"]),
        "timestamp": dt.strftime("%d/%m/%Y %H:%M"),
    }


if __name__ == "__main__":
    import time

    for scenario in TEST_SCENARIOS:
        start = time.perf_counter()
        output = predict_power(scenario["dt"], scenario["weather"])
        elapsed = time.perf_counter() - start
        print(f"[{scenario['name']}] ({elapsed:.2f}s)")
        print(json.dumps(output, indent=2, ensure_ascii=False))
