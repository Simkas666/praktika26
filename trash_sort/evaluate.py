#!/usr/bin/env python3
"""
Сравнение 5 моделей по метрикам + матрицы ошибок + анализ путаницы.
"""

import os, json
import torch
import pandas as pd
import numpy as np

from config import *
from utils import *

def main():
device = torch.device("cuda" if [torch.cuda.is](https://torch.cuda.is)_available() else "cpu")
print(f"Устройство: {device}")

# Данные

train_ld, val_ld, test_ld, classes = get_dataloaders()
loader = test_ld if test_ld else val_ld
num_classes = len(classes)
print(f"Классы: {classes}")

results = []

for arch in ARCHITECTURES:
path = os.path.join(MODELS_DIR, f"{arch}_best.pth")
if not os.path.exists(path):
print(f"  {arch} — модель не найдена, пропуск.")
continue

print(f"\nОценка: {arch}")
model = create_model(arch, num_classes).to(device)
model.load_state_dict(torch.load(path, map_location=device))

loss, acc, preds, labels, probs = evaluate(model, loader, device)
speed = measure_speed(model, device)
pcm = per_class_metrics(labels, preds, classes)

cm = confusion_matrix(labels, preds, labels=range(num_classes))
plot_cm(cm, classes, f"Confusion Matrix - {arch}",
os.path.join(RESULTS_DIR, f"{arch}_cm.png"))

df_metrics = pd.DataFrame(pcm).T
df_[metrics.to](https://metrics.to)_csv(os.path.join(RESULTS_DIR, f"{arch}_per_class.csv"))

results.append({
"Architecture": arch,
"Test Accuracy": acc,
"Test Loss": loss,
"Speed (ms)": round(speed, 2),
"Avg Precision": df_metrics["precision"].mean(),
"Avg Recall": df_metrics["recall"].mean(),
"Avg F1": df_metrics["f1-score"].mean(),
})

# Сводная таблица

df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False)
[df.to](https://df.to)_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)
print("\n" + "=" * 60)
print("СВОДНАЯ ТАБЛИЦА:")
print([df.to](https://df.to)_string(index=False))

# Лучшая модель

best_row = df.iloc[0]
print(f"\nЛучшая модель: {best_row['Architecture']} "
f"(Accuracy: {best_row['Test Accuracy']:.4f}, "
f"Speed: {best_row['Speed (ms)']:.2f} ms)")

# Анализ путаницы

best_arch = best_row["Architecture"]
best_path = os.path.join(MODELS_DIR, f"{best_arch}_best.pth")
model = create_model(best_arch, num_classes).to(device)
model.load_state_dict(torch.load(best_path, map_location=device))
_, _, preds, labels, _ = evaluate(model, loader, device)
cm = confusion_matrix(labels, preds, labels=range(num_classes))

print("\nТоп ошибок классификации:")
mistakes = []
for i in range(num_classes):
for j in range(num_classes):
if i != j and cm[i, j] > 0:
mistakes.append((classes[i], classes[j], cm[i, j]))
mistakes.sort(key=lambda x: -x[2])
for true_c, pred_c, cnt in mistakes[:8]:
print(f"  {true_c} → {pred_c}: {cnt} раз(а)")

# Специфичные пары

print("\nПутаница похожих материалов:")
pairs = [("paper", "cardboard"), ("plastic", "glass"), ("metal", "plastic")]
for a, b in pairs:
if a in classes and b in classes:
ia, ib = classes.index(a), classes.index(b)
total = cm[ia, ib] + cm[ib, ia]
if total > 0:
print(f"  {a} ↔ {b}: {total} ошибочных предсказаний")

if **name** == "**main**":
main()