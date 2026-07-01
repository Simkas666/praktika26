from pathlib import Path

import pandas as pd

from src.config import METRICS_DIR


METRIC_COLUMNS = [
    "model_name",
    "architecture",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "avg_inference_ms",
    "fps",
    "model_size_mb",
    "comment",
]


def _normalize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map = {
        "model": "model_name",
        "inference_ms": "avg_inference_ms",
        "f1_score": "f1",
    }
    df = df.rename(columns={key: value for key, value in rename_map.items() if key in df.columns})

    if "model_name" in df.columns and "architecture" not in df.columns:
        df["architecture"] = df["model_name"]
    if "avg_inference_ms" in df.columns and "fps" not in df.columns:
        df["fps"] = df["avg_inference_ms"].apply(lambda value: 1000 / value if pd.notna(value) and value else None)
    if "comment" not in df.columns:
        df["comment"] = ""

    for column in METRIC_COLUMNS:
        if column not in df.columns:
            df[column] = None
    return df[METRIC_COLUMNS]


def load_metrics(metrics_dir: Path = METRICS_DIR) -> pd.DataFrame:
    candidates = [
        metrics_dir / "metrics.csv",
        metrics_dir / "metrics.xlsx",
        metrics_dir / "metrics.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix == ".csv":
                return _normalize_metrics(pd.read_csv(path))
            if path.suffix == ".xlsx":
                return _normalize_metrics(pd.read_excel(path))
            if path.suffix == ".json":
                return _normalize_metrics(pd.read_json(path))
        except Exception:
            continue
    return pd.DataFrame(columns=METRIC_COLUMNS)

