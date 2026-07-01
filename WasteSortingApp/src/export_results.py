import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import HISTORY_DIR, ensure_project_dirs


HISTORY_JSON = HISTORY_DIR / "history.json"
HISTORY_XLSX = HISTORY_DIR / "history.xlsx"


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_JSON.exists():
        return []
    try:
        return json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(history: list[dict[str, Any]]) -> None:
    ensure_project_dirs()
    HISTORY_JSON.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_excel(HISTORY_XLSX, index=False)


def append_history(record: dict[str, Any]) -> dict[str, Any]:
    history = load_history()
    record = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **record}
    history.append(record)
    save_history(history)
    return record


def clear_history() -> None:
    ensure_project_dirs()
    for path in [HISTORY_JSON, HISTORY_XLSX]:
        if path.exists():
            path.unlink()


def export_history_to_excel(output_path: str | Path = HISTORY_XLSX) -> Path:
    history = load_history()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_excel(path, index=False)
    return path


if __name__ == "__main__":
    path = export_history_to_excel()
    print(f"История экспортирована: {path}")

