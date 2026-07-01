from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import METRICS_DIR, PLOTS_DIR, ensure_project_dirs
from src.metrics_loader import METRIC_COLUMNS, load_metrics


TEMPLATE_PATH = METRICS_DIR / "metrics_template.csv"


def create_metrics_template(path: Path = TEMPLATE_PATH) -> Path:
    ensure_project_dirs()
    if not path.exists():
        pd.DataFrame(columns=METRIC_COLUMNS).to_csv(path, index=False)
    return path


def _save_bar_plot(df: pd.DataFrame, metric: str, title: str, file_name: str) -> Path | None:
    if df.empty or metric not in df.columns or df[metric].isna().all():
        return None

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = df[["model_name", metric]].dropna().sort_values(metric, ascending=False)
    if plot_df.empty:
        return None

    plt.figure(figsize=(9, 5))
    bars = plt.bar(plot_df["model_name"], plot_df[metric], color="#2F80ED")
    plt.title(title)
    plt.xlabel("Модель")
    plt.ylabel(metric)
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)
    for bar in bars:
        value = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3g}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    path = PLOTS_DIR / file_name
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def generate_plots() -> list[Path]:
    ensure_project_dirs()
    df = load_metrics()
    if df.empty:
        create_metrics_template()
        return []

    specs = [
        ("accuracy", "Сравнение моделей по accuracy", "model_comparison_accuracy.png"),
        ("f1", "Сравнение моделей по F1-score", "model_comparison_f1.png"),
        ("precision", "Сравнение моделей по precision", "model_comparison_precision.png"),
        ("recall", "Сравнение моделей по recall", "model_comparison_recall.png"),
        ("avg_inference_ms", "Сравнение моделей по времени инференса", "model_comparison_speed.png"),
        ("model_size_mb", "Сравнение моделей по размеру файла", "model_comparison_size.png"),
    ]
    return [path for metric, title, file_name in specs if (path := _save_bar_plot(df, metric, title, file_name))]


if __name__ == "__main__":
    paths = generate_plots()
    if paths:
        print("Графики сохранены:")
        for path in paths:
            print(path)
    else:
        print(f"Файлы метрик не найдены. Создан шаблон: {create_metrics_template()}")

