#!/usr/bin/env python3
"""
Обучение 5 архитектур на TrashNet (5 классов).
"""

import os, json, random
import torch
import numpy as np

from config import *
from utils import *

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def train_arch(arch_name, train_ld, val_ld, device, num_classes):
    print(f"\n{'='*50}\n  ОБУЧЕНИЕ: {arch_name}\n{'='*50}")
    model = create_model(arch_name, num_classes).to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        train_loss = train_one_epoch(model, train_ld, crit, opt, device)
        val_loss, val_acc, _, _, _ = evaluate(model, val_ld, device)
        sched.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, f"{arch_name}_best.pth"))
            print(f"  -> Лучшая модель (Acc: {val_acc:.4f})")

    torch.save(model.state_dict(), os.path.join(MODELS_DIR, f"{arch_name}_last.pth"))
    with open(os.path.join(MODELS_DIR, f"{arch_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    save_history_plot(history, arch_name, RESULTS_DIR)
    return model

def main():
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    train_ld, val_ld, test_ld, classes = get_dataloaders()
    num_classes = len(classes)

    for arch in ARCHITECTURES:
        train_arch(arch, train_ld, val_ld, device, num_classes)

    print("\nВсе архитектуры обучены!")

if __name__ == "__main__":
    main()