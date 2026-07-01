"""
Вспомогательные функции: загрузка данных, создание моделей, метрики.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from config import *


def get_transforms():
    """Аугментации для train и eval."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def get_dataloaders():
    """Создать DataLoader-ы."""
    train_tf, eval_tf = get_transforms()

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    test_ds = None
    if os.path.exists(TEST_DIR):
        test_ds = datasets.ImageFolder(TEST_DIR, transform=eval_tf)

    print(f"Классы в датасете: {train_ds.classes}")

    train_ld = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=0)
    test_ld = None
    if test_ds:
        test_ld = DataLoader(test_ds, BATCH_SIZE, shuffle=False, num_workers=0)

    return train_ld, val_ld, test_ld, train_ds.classes


def create_model(arch_name, num_classes):
    """Создать модель с предобученными весами."""
    if arch_name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch_name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch_name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch_name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch_name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Неизвестная архитектура: {arch_name}")
    return m


def train_one_epoch(model, loader, crit, opt, device):
    """Одна эпоха обучения."""
    model.train()
    total_loss = 0.0
    for x, y in tqdm(loader, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Метрики на валидации/тесте."""
    model.eval()
    crit = nn.CrossEntropyLoss()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0

    for x, y in tqdm(loader, desc="Eval", leave=False):
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += crit(out, y).item() * x.size(0)
        probs = torch.softmax(out, dim=1)
        preds = out.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return loss, acc, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def per_class_metrics(labels, preds, class_names):
    """Precision, Recall, F1 для каждого класса."""
    p, r, f1, s = precision_recall_fscore_support(
        labels, preds, labels=range(len(class_names)), zero_division=0
    )
    return {
        name: {"precision": p[i], "recall": r[i], "f1-score": f1[i], "support": s[i]}
        for i, name in enumerate(class_names)
    }


def plot_cm(cm, class_names, title, path):
    """Матрица ошибок."""
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"), plt.ylabel("True"), plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def measure_speed(model, device):
    """Время инференса (мс)."""
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)
    with torch.no_grad():
        for _ in range(SPEED_WARMUP):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(SPEED_REPEAT):
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
    return (time.time() - t0) / SPEED_REPEAT * 1000


def save_history_plot(hist, arch, folder):
    """График loss."""
    plt.figure(figsize=(7, 5))
    epochs = range(1, len(hist["train_loss"]) + 1)
    plt.plot(epochs, hist["train_loss"], "b-", label="Train Loss")
    plt.plot(epochs, hist["val_loss"], "r-", label="Val Loss")
    plt.xlabel("Epoch"), plt.ylabel("Loss"), plt.title(f"{arch} - History")
    plt.legend(), plt.grid(True)
    plt.savefig(os.path.join(folder, f"{arch}_history.png"))
    plt.close()