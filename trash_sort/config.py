"""
Конфигурация проекта классификации мусора.
"""

import os

# --- Пути ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

# --- Классы ---
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]
NUM_CLASSES = len(CLASSES)

# --- Параметры обучения ---
BATCH_SIZE = 32          # уменьшил для слабых GPU
NUM_EPOCHS = 50          # для скорости
LEARNING_RATE = 0.001
IMAGE_SIZE = 224
RANDOM_SEED = 42

# --- Архитектуры для сравнения ---
ARCHITECTURES = [
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v2",
    "densenet121",
]

# --- Скорость инференса ---
SPEED_WARMUP = 10
SPEED_REPEAT = 100

# --- Цвета контейнеров ---
BIN_RECOMMENDATIONS = {
    "cardboard": "Синий контейнер (бумага/картон)",
    "glass": "Зелёный контейнер (стекло)",
    "metal": "Жёлтый контейнер (металл/пластик)",
    "paper": "Синий контейнер (бумага/картон)",
    "plastic": "Жёлтый контейнер (металл/пластик)",
}

# Создать папки
for d in [OUTPUT_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)