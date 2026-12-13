from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ZIP_PATH = PROJECT_ROOT / "powerconsumption.csv.zip"
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "powerconsumption.csv"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CSV_PATH = DATA_PROCESSED_DIR / "train.csv"
TEST_CSV_PATH = DATA_PROCESSED_DIR / "test.csv"
TRAIN_ARFF_PATH = DATA_PROCESSED_DIR / "train.arff"
TEST_ARFF_PATH = DATA_PROCESSED_DIR / "test.arff"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
WEKA_JAR_PATH = PROJECT_ROOT / "libs" / "weka.jar"

METADATA_PATH = OUTPUTS_DIR / "metadata.json"
DATA_SUMMARY_PATH = OUTPUTS_DIR / "data_summary.json"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.model"
BEST_MODEL_INFO_PATH = OUTPUTS_DIR / "best_model_info.json"

DATETIME_COLUMN = "Datetime"
DATETIME_FORMAT = "%m/%d/%Y %H:%M"
ZONE_COLUMNS = [
    "PowerConsumption_Zone1",
    "PowerConsumption_Zone2",
    "PowerConsumption_Zone3",
]
WEATHER_FEATURES = [
    "Temperature",
    "Humidity",
    "WindSpeed",
    "GeneralDiffuseFlows",
    "DiffuseFlows",
]
TIME_FEATURES = ["Month", "Day", "DayOfWeek", "Hour", "Minute"]
FEATURE_COLUMNS = WEATHER_FEATURES + TIME_FEATURES
TARGET_COLUMN = "Total_Power_Consumption"
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

TEST_SIZE = 0.2
RANDOM_SEED = 42
HIGH_LOAD_QUANTILE = 0.75

HIGH_LOAD_LABEL = "Thời điểm tiêu thụ điện cao"
NORMAL_LOAD_LABEL = "Mức tiêu thụ bình thường"

ARFF_RELATION = "tetouan_power_consumption"
JAVA_HEAP = "-Xmx4g"
