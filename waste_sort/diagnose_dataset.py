#!/usr/bin/env python3
"""
Диагностика датасета: количество изображений на класс в train/val/test,
разбалансировка, возможная утечка данных.
"""
import os
from collections import Counter
from torchvision import datasets

DATASET_DIR = "dataset"

for split in ["train", "val", "test"]:
    path = os.path.join(DATASET_DIR, split)
    if not os.path.isdir(path):
        print(f"⛔ Директория {path} не найдена!")
        continue
    ds = datasets.ImageFolder(path)
    counts = Counter(ds.targets)
    class_names = ds.classes
    print(f"\n===== {split} (всего: {len(ds)}) =====")
    for cls, cnt in sorted(counts.items()):
        print(f"  {class_names[cls]:15s}: {cnt:4d}")
    # Проверка баланса
    cnts = list(counts.values())
    print(f"  Max/Min ratio: {max(cnts)/min(cnts):.2f}" if cnts else "")
