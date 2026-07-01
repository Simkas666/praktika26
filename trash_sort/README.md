# Классификация мусора (TrashNet)

Проект для вуза: классификация отходов по 5 типам (бумага, пластик, стекло, металл, картон). Сравнение 5 архитектур и Gradio-прототип.

## Пошаговый запуск

### Шаг 1 — Подготовка
```bash
python setup_trashnet.py
```

Скачает датасет, разобьёт на train/val/test, установит все библиотеки.

### Шаг 2 — Обучение

```
python train.py
```

Обучит по очереди ResNet18, ResNet50, EfficientNet-B0, MobileNetV2, DenseNet121.
Модели сохранятся в `output/models/`.

### Шаг 3 — Сравнение

```
python evaluate.py
```

Выведет таблицу сравнения, матрицы ошибок, анализ путаницы похожих материалов.

### Шаг 4 — Прототип

```
python app.py
```

## Структура

```
trash_sort/
├── config.py
├── utils.py
├── train.py
├── evaluate.py
├── app.py
├── setup_trashnet.py
├── requirements.txt
├── data/          (появится после setup)
└── output/        (появится после train)
```