import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CLASS_NAMES_RU, HISTORY_DIR, PLOTS_DIR, ensure_project_dirs
from src.export_results import append_history, clear_history, export_history_to_excel, load_history
from src.metrics_loader import load_metrics
from src.model_loader import ModelInfo, discover_models, load_model
from src.plot_results import generate_plots
from src.predict import run_prediction, save_prediction_result
from src.sorting_rules import get_sorting_info


st.set_page_config(
    page_title="Система распознавания и сортировки мусора",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; }
    .result-box {
        border: 1px solid #dfe6e9;
        border-radius: 8px;
        padding: 1rem;
        background: #f8fbff;
    }
    .danger-box {
        border-left: 5px solid #e74c3c;
        padding: .75rem 1rem;
        background: #fff5f5;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_load_model(model_path: str, model_name: str, architecture: str, model_type: str, input_size: int, class_names: tuple[str, ...], size_mb: float):
    model_info = ModelInfo(
        name=model_name,
        path=Path(model_path),
        directory=Path(model_path).parent,
        architecture=architecture,
        model_type=model_type,
        input_size=input_size,
        class_names=list(class_names),
        size_mb=size_mb,
    )
    device = "cuda" if _cuda_available() else "cpu"
    return load_model(model_info, device=device)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cuda_text() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA доступна: {torch.cuda.get_device_name(0)}"
        return "CUDA недоступна, используется CPU"
    except Exception:
        return "PyTorch не найден, статус CUDA недоступен"


def _format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _top3_dataframe(top3: list[dict]) -> pd.DataFrame:
    rows = []
    for item in top3:
        class_name = item.get("class_name", "")
        rows.append(
            {
                "Класс": class_name,
                "Русское название": CLASS_NAMES_RU.get(class_name, class_name),
                "Вероятность": _format_percent(float(item.get("confidence", 0.0))),
                "Количество": item.get("count", ""),
            }
        )
    return pd.DataFrame(rows)


def sidebar_controls(models: list[ModelInfo]):
    st.sidebar.title("Панель управления")
    st.sidebar.info(_cuda_text())

    selected_model = None
    if models:
        selected_name = st.sidebar.selectbox("Модель", [model.name for model in models])
        selected_model = next(model for model in models if model.name == selected_name)
        st.sidebar.caption(f"Архитектура: {selected_model.architecture}")
        st.sidebar.caption(f"Размер: {selected_model.size_mb:.1f} МБ")
    else:
        st.sidebar.warning("Модели не найдены. Добавьте .pt, .pth или .onnx в папку models.")

    threshold = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

    if st.sidebar.button("Очистить историю", use_container_width=True):
        clear_history()
        st.sidebar.success("История очищена")

    if st.sidebar.button("Экспорт истории в Excel", use_container_width=True):
        path = export_history_to_excel()
        st.sidebar.success(f"Файл сохранён: {path}")

    return selected_model, threshold


def tab_prediction(selected_model: ModelInfo | None, threshold: float):
    st.header("♻️ Распознавание отходов")
    uploaded_file = st.file_uploader("Загрузите изображение мусора", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is None:
        st.info("Загрузите изображение, выберите модель и нажмите «Распознать».")
        return

    image = Image.open(uploaded_file).convert("RGB")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Исходное изображение", use_container_width=True)

    if selected_model is None:
        st.warning("Нет доступных моделей для распознавания.")
        return

    if st.button("Распознать", type="primary", use_container_width=True):
        try:
            with st.spinner("Модель анализирует изображение..."):
                loaded = cached_load_model(
                    str(selected_model.path),
                    selected_model.name,
                    selected_model.architecture,
                    selected_model.model_type,
                    selected_model.input_size,
                    tuple(selected_model.class_names),
                    selected_model.size_mb,
                )
                result = run_prediction(loaded, image, confidence_threshold=threshold)
        except Exception as exc:
            st.error(f"Модель не загрузилась или не выполнила предсказание: {exc}")
            return

        predicted_class = result["predicted_class"]
        sorting = get_sorting_info(predicted_class)
        predicted_ru = sorting["ru_name"]
        output_image = result.get("annotated_image") or image
        saved_image_path = save_prediction_result(output_image, uploaded_file.name)

        with right:
            st.image(output_image, caption="Результат", use_container_width=True)

        st.subheader("Результат")
        c1, c2, c3 = st.columns(3)
        c1.metric("Класс", predicted_class)
        c2.metric("Русское название", predicted_ru)
        c3.metric("Вероятность", _format_percent(result["confidence"]))

        st.markdown(
            f"""
            <div class="result-box">
            <b>Итоговое решение:</b><br>
            Объект относится к классу: <b>{predicted_ru}</b>.
            Рекомендуемый контейнер: <b>{sorting["container"]}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.write(f"**Рекомендация:** {sorting['recommendation']}")
        st.write(f"**Контейнер / тип утилизации:** {sorting['container']}")
        if sorting["warning"]:
            st.markdown(f"<div class='danger-box'>⚠️ {sorting['warning']}</div>", unsafe_allow_html=True)

        st.write("**Top-3 вероятных класса:**")
        st.dataframe(_top3_dataframe(result["top3"]), use_container_width=True, hide_index=True)

        if result.get("class_stats"):
            st.write("**Статистика найденных объектов:**")
            st.json(result["class_stats"])

        record = append_history(
            {
                "image_name": uploaded_file.name,
                "model_name": selected_model.name,
                "predicted_class": predicted_class,
                "predicted_class_ru": predicted_ru,
                "confidence": round(float(result["confidence"]), 6),
                "top3": json.dumps(result["top3"], ensure_ascii=False),
                "sorting_container": sorting["container"],
                "recommendation": sorting["recommendation"],
                "inference_time_ms": round(float(result["inference_time_ms"]), 3),
                "saved_image_path": saved_image_path,
            }
        )
        st.success(f"Запуск сохранён в историю: {record['timestamp']}")


def tab_metrics():
    st.header("📊 Сравнение моделей")
    metrics = load_metrics()
    if metrics.empty:
        st.warning("Файлы метрик не найдены. Можно добавить metrics.csv в results/metrics.")
        return

    visible = metrics.copy()
    for column in ["accuracy", "precision", "recall", "f1"]:
        visible[column] = visible[column].apply(lambda value: f"{value:.4f}" if pd.notna(value) else "")
    for column in ["avg_inference_ms", "fps", "model_size_mb"]:
        visible[column] = visible[column].apply(lambda value: f"{value:.2f}" if pd.notna(value) else "")
    st.dataframe(visible, use_container_width=True, hide_index=True)

    best = metrics.sort_values(["accuracy", "f1"], ascending=False).iloc[0]
    fastest = metrics.sort_values("avg_inference_ms", ascending=True).iloc[0]
    st.info(
        f"Лучшее качество показала модель {best['model_name']} "
        f"(accuracy={best['accuracy']:.3f}, F1={best['f1']:.3f}). "
        f"Самая быстрая модель: {fastest['model_name']} "
        f"({fastest['avg_inference_ms']:.2f} мс на изображение)."
    )

    if st.button("Построить графики сравнения", use_container_width=True):
        paths = generate_plots()
        if paths:
            st.success("Графики построены")
        else:
            st.warning("Не удалось построить графики: проверьте файл метрик.")

    plot_files = sorted(PLOTS_DIR.glob("*.png"))
    if plot_files:
        columns = st.columns(2)
        for index, path in enumerate(plot_files):
            with columns[index % 2]:
                st.image(str(path), caption=path.name, use_container_width=True)


def tab_history():
    st.header("История запусков")
    history = load_history()
    if not history:
        st.info("История пока пустая.")
        return
    st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    st.caption(f"Файлы истории: {HISTORY_DIR / 'history.json'} и {HISTORY_DIR / 'history.xlsx'}")


def tab_about(models: list[ModelInfo]):
    st.header("О проекте")
    st.write(
        "Проект демонстрирует систему распознавания и сортировки мусора на основе пяти обученных нейронных сетей. "
        "Пользователь загружает изображение, выбирает модель и получает класс отхода, вероятность, top-3 классов "
        "и практическую рекомендацию по сортировке."
    )
    st.write("**Сравниваемые модели:**")
    if models:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Модель": model.name,
                        "Архитектура": model.architecture,
                        "Тип": model.model_type,
                        "Размер, МБ": round(model.size_mb, 2),
                    }
                    for model in models
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    st.write(
        "Сравнение нескольких архитектур нужно, потому что модели отличаются точностью, скоростью и размером. "
        "Для практической системы важно подобрать баланс: высокая точность полезна для качества сортировки, "
        "а малая задержка и небольшой размер важны для локального запуска."
    )
    st.write(
        "Метрики качества: accuracy, precision, recall и F1-score. Дополнительно учитываются среднее время инференса, "
        "FPS и размер файла модели. Результаты сохраняются в папках results/history, results/predictions, "
        "results/metrics и results/plots."
    )


def main():
    ensure_project_dirs()
    st.title("Система распознавания и сортировки мусора")
    st.caption("Локальное демонстрационное приложение для защиты практики")

    models = discover_models()
    selected_model, threshold = sidebar_controls(models)

    tabs = st.tabs(["Распознавание", "Сравнение моделей", "История запусков", "О проекте"])
    with tabs[0]:
        tab_prediction(selected_model, threshold)
    with tabs[1]:
        tab_metrics()
    with tabs[2]:
        tab_history()
    with tabs[3]:
        tab_about(models)


if __name__ == "__main__":
    main()

