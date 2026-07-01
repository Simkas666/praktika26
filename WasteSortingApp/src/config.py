from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
HISTORY_DIR = RESULTS_DIR / "history"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORT_ASSETS_DIR = PROJECT_ROOT / "report_assets"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
    "organic",
    "battery",
    "e_waste",
]

CLASS_NAMES_RU = {
    "cardboard": "картон",
    "glass": "стекло",
    "metal": "металл",
    "paper": "бумага",
    "plastic": "пластик",
    "trash": "смешанные отходы",
    "organic": "органические отходы",
    "battery": "батарейки",
    "e_waste": "электронные отходы",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_INPUT_SIZE = 224


def ensure_project_dirs() -> None:
    for directory in [
        MODELS_DIR,
        DATA_DIR / "examples",
        DATA_DIR / "test_images",
        HISTORY_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        PLOTS_DIR,
        REPORT_ASSETS_DIR,
        SCREENSHOTS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

