# train_all_improved.py
# Улучшенный скрипт обучения всех моделей
# С правильными гиперпараметрами, нормализацией и аугментациями

import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import pandas as pd
import timm
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# =====================
# SETTINGS
# =====================

DATASET_DIR = "dataset"
BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 0

MODELS = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "mobilenetv3_large_100",
    "convnext_tiny"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("results/confusion", exist_ok=True)
os.makedirs("results/error_analysis", exist_ok=True)

# =====================
# DATA
# =====================

# Статистика ImageNet (КРИТИЧНО для всех предобученных моделей!)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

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
    transforms.RandomErasing(p=0.2)
])

test_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

train_ds = datasets.ImageFolder(
    os.path.join(DATASET_DIR, "train"),
    transform=train_tf
)

val_ds = datasets.ImageFolder(
    os.path.join(DATASET_DIR, "val"),
    transform=test_tf
)

test_ds = datasets.ImageFolder(
    os.path.join(DATASET_DIR, "test"),
    transform=test_tf
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

CLASSES = train_ds.classes
NUM_CLASSES = len(CLASSES)

summary = []

for MODEL_NAME in MODELS:

    print(f"\n{'='*60}")
    print(f"TRAINING {MODEL_NAME}")
    print(f"{'='*60}\n")

       # Создание модели
    # drop_path_rate поддерживают только современные архитектуры
    model_kwargs = {}
    if "convnext" in MODEL_NAME or "efficientnet" in MODEL_NAME or "mobilenetv3" in MODEL_NAME:
        model_kwargs["drop_path_rate"] = 0.1

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
        **model_kwargs
    ).to(DEVICE)

    # Loss с label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    
    # AdamW для всех моделей (лучше работает с weight decay)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR, 
        weight_decay=WEIGHT_DECAY
    )
    
    # Cosine scheduler для плавного снижения LR
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=EPOCHS
    )

    best_acc = 0.0
    best_path = f"models/{MODEL_NAME}.pth"

    train_start = time.time()

    # =====================
    # TRAINING
    # =====================

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # validation

        model.eval()

        y_true = []
        y_pred = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)

                outputs = model(images)

                preds = torch.argmax(outputs, dim=1)

                y_true.extend(labels.numpy())
                y_pred.extend(preds.cpu().numpy())

        acc = accuracy_score(y_true, y_pred)

        print(
            f"[{MODEL_NAME}] "
            f"Epoch {epoch+1}/{EPOCHS} "
            f"Loss={running_loss:.3f} "
            f"ValAcc={acc:.4f}"
        )

        if acc > best_acc:

            best_acc = acc

            torch.save(
                model.state_dict(),
                best_path
            )

        # Шаг планировщика
        scheduler.step()

    training_time = time.time() - train_start

    # =====================
    # TEST
    # =====================

    model.load_state_dict(torch.load(best_path))

    model.eval()

    y_true = []
    y_pred = []

    inference_times = []

    with torch.no_grad():

        for images, labels in test_loader:

            start = time.perf_counter()

            outputs = model(images.to(DEVICE))

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            inference_times.append(
                (end - start) / len(images)
            )

            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(MODEL_NAME)

    plt.savefig(
        f"results/confusion/{MODEL_NAME}.png",
        bbox_inches="tight"
    )

    plt.close()

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    with open(
        f"results/error_analysis/{MODEL_NAME}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    model_size_mb = (
        os.path.getsize(best_path)
        / 1024
        / 1024
    )

    avg_inference_ms = (
        np.mean(inference_times) * 1000
    )

    row = {
        "model": MODEL_NAME,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "model_size_mb": model_size_mb,
        "inference_ms": avg_inference_ms,
        "training_time_sec": training_time
    }

    summary.append(row)

    with open(
        f"results/{MODEL_NAME}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            row,
            f,
            indent=4,
            ensure_ascii=False
        )

df = pd.DataFrame(summary)

df.sort_values(
    "accuracy",
    ascending=False
).to_csv(
    "results/comparison.csv",
    index=False
)

print("\nDONE")
print(df.sort_values("accuracy", ascending=False))