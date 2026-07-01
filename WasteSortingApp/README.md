# Система распознавания и сортировки мусора

Локальное Streamlit-приложение для демонстрации работы пяти обученных нейронных сетей. Приложение позволяет загрузить изображение отхода, выбрать модель, получить предсказанный класс, вероятность, top-3 классов, рекомендацию по сортировке и сохранить историю запусков.

## Структура

```text
WasteSortingApp/
├── models/
├── data/
├── results/
├── report_assets/
├── screenshots/
├── src/
├── requirements.txt
└── README.md
```

В папке `models` лежат 5 моделей:

1. `model_1` - ResNet50
2. `model_2` - DenseNet121
3. `model_3` - EfficientNet-B0
4. `model_4` - MobileNetV3 Large
5. `model_5` - ConvNeXt Tiny

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Проверка CUDA

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Запуск приложения

```powershell
$env:PYTHONPATH = "C:\trash\WasteSortingApp"     
 streamlit run .\WasteSortingApp\src\app.py
```

## Генерация графиков

```powershell
python -m src.plot_results
```

Графики сохраняются в `results/plots`.

## Экспорт истории

```powershell
python -m src.export_results
```

История сохраняется в:

- `results/history/history.json`
- `results/history/history.xlsx`

## Метрики

Приложение читает метрики из `results/metrics/metrics.csv`, `metrics.xlsx` или `metrics.json`. Если метрик нет, можно создать шаблон командой:

```powershell
python -m src.plot_results
```

Шаблон появится в `results/metrics/metrics_template.csv`.

## Если модель не загружается

Для PyTorch-весов формата `state_dict` рядом с файлом модели должен лежать `config.json`, например:

```json
{
  "display_name": "ResNet50",
  "architecture": "resnet50",
  "model_type": "classifier",
  "num_classes": 6,
  "input_size": 224,
  "class_names": ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
}
```

Если используется YOLO, укажите `"model_type": "yolo"` и положите `.pt`-файл в одну из папок `models/model_*`.

