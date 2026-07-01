# train_convnext.py
# Отдельный скрипт для обучения ConvNeXt-Tiny
# С правильными гиперпараметрами для маленьких датасетов

import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import timm
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# =====================
# НАСТРОЙКИ
# =====================
DATASET_DIR = "dataset"
MODEL_NAME = "convnext_tiny"
BATCH_SIZE = 16          # ConvNeXt тяжёлый, уменьшаем batch
EPOCHS = 30              # 30 эпох с cosine scheduler обычно достаточно
LR = 3e-4                # Оптимально для AdamW fine-tuning
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1    # Защита от переобучения и излишней уверенности
PATIENCE = 7             # Early stopping: если 7 эпох нет улучшения — стоп
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("results/confusion", exist_ok=True)

# =====================
# АУГМЕНТАЦИИ + НОРМАЛИЗАЦИЯ (КРИТИЧНО!)
# =====================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.2),  # Cutout-подобная аугментация
])

test_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# =====================
# ДАННЫЕ
# =====================
train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
val_ds   = datasets.ImageFolder(os.path.join(DATASET_DIR, "val"),   transform=test_tf)
test_ds  = datasets.ImageFolder(os.path.join(DATASET_DIR, "test"),  transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

CLASSES = train_ds.classes
NUM_CLASSES = len(CLASSES)
print(f"Classes ({NUM_CLASSES}): {CLASSES}")
print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

# =====================
# МОДЕЛЬ
# =====================
model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES,
    drop_path_rate=0.1,  # Stochastic depth — регуляризация ConvNeXt
).to(DEVICE)

# Loss с label smoothing (помогает на маленьких датасетах)
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

# AdamW — правильный оптимизатор для ConvNeXt
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

# Cosine scheduler с warmup-подобным поведением
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# =====================
# ЦИКЛ ОБУЧЕНИЯ
# =====================
best_acc = 0.0
best_path = f"models/{MODEL_NAME}_best.pth"
no_improve = 0
history = {"train_loss": [], "val_acc": [], "lr": []}

print(f"\n{'='*60}")
print(f"START TRAINING {MODEL_NAME}")
print(f"{'='*60}\n")

train_start = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # --- Validation ---
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    val_acc = accuracy_score(y_true, y_pred)
    current_lr = optimizer.param_groups[0]["lr"]

    history["train_loss"].append(train_loss)
    history["val_acc"].append(val_acc)
    history["lr"].append(current_lr)

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
          f"Loss: {train_loss:.4f} | "
          f"TrainAcc: {train_acc:.4f} | "
          f"ValAcc: {val_acc:.4f} | "
          f"LR: {current_lr:.2e}")

    # Early stopping + сохранение лучшей модели
    if val_acc > best_acc:
        best_acc = val_acc
        no_improve = 0
        torch.save(model.state_dict(), best_path)
        print(f"  ✓ Saved best model (acc={best_acc:.4f})")
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\n⚠ Early stopping at epoch {epoch+1}. Best val_acc: {best_acc:.4f}")
            break

    scheduler.step()

training_time = time.time() - train_start

# =====================
# ГРАФИКИ ОБУЧЕНИЯ
# =====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history["train_loss"], label="Train Loss")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Train Loss"); ax1.legend()

ax2.plot(history["val_acc"], label="Val Accuracy", color="green")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Validation Accuracy"); ax2.legend()

plt.tight_layout()
plt.savefig(f"results/{MODEL_NAME}_training.png", dpi=150)
plt.close()

# =====================
# ТЕСТ
# =====================
print(f"\n{'='*60}")
print(f"TESTING on best model (acc={best_acc:.4f})")
print(f"{'='*60}\n")

model.load_state_dict(torch.load(best_path, map_location=DEVICE))
model.eval()

y_true, y_pred = [], []
inference_times = []

with torch.no_grad():
    for images, labels in test_loader:
        start = time.perf_counter()
        outputs = model(images.to(DEVICE))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inference_times.append((time.perf_counter() - start) / len(images))

        preds = torch.argmax(outputs, dim=1)
        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall    = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1        = f1_score(y_true, y_pred, average="weighted", zero_division=0)

print(f"Test Accuracy:  {accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall:    {recall:.4f}")
print(f"Test F1:        {f1:.4f}")
print(f"Avg inference:  {np.mean(inference_times)*1000:.2f} ms/img")
print(f"Training time:  {training_time:.1f} sec")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
plt.title(f"{MODEL_NAME} — Confusion Matrix")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"results/confusion/{MODEL_NAME}.png", dpi=150)
plt.close()

# Сохраняем отчёт
report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
with open(f"results/{MODEL_NAME}_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

result = {
    "model": MODEL_NAME,
    "best_val_acc": best_acc,
    "test_accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "inference_ms": float(np.mean(inference_times) * 1000),
    "training_time_sec": training_time,
    "epochs_trained": len(history["val_acc"])
}

with open(f"results/{MODEL_NAME}_result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)

print("\n✅ DONE. Results saved to results/")