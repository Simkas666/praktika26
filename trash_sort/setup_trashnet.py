#!/usr/bin/env python3
"""
Шаг 1. Скачать TrashNet, разбить на train/val/test, установить зависимости.
"""

import os
import sys
import shutil
import subprocess
import zipfile
import random
from urllib.request import urlretrieve

URL = "https://github.com/garythung/trashnet/archive/refs/heads/master.zip"
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
TARGET = ["cardboard", "glass", "metal", "paper", "plastic"]
SEED = 42


def step1_download():
    zip_path = os.path.join(BASE, "trashnet.zip")
    print("[1/4] Скачиваю TrashNet (~170 MB)...")
    urlretrieve(URL, zip_path)
    print("[2/4] Распаковываю...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(BASE)
    os.remove(zip_path)
    print("Готово.")


def step2_split():
    print("[3/4] Разбиваю на train/val/test...")

    # Найти папки классов
    class_dirs = {}
    for cls in TARGET:
        for root, dirs, files in os.walk(os.path.join(BASE, "trashnet-master")):
            if os.path.basename(root) == cls:
                class_dirs[cls] = root
                break

    # Создать папки
    for split in ["train", "val", "test"]:
        for cls in TARGET:
            os.makedirs(os.path.join(DATA, split, cls), exist_ok=True)

    random.seed(SEED)

    for cls in TARGET:
        if cls not in class_dirs:
            print(f"  {cls} — не найден, пропуск")
            continue
        imgs = [f for f in os.listdir(class_dirs[cls])
                if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * 0.7)
        n_val = int(n * 0.15)

        print(f"  {cls}: {n} изображений -> "
              f"train:{n_train} val:{n_val} test:{n - n_train - n_val}")

        for split, lst in [("train", imgs[:n_train]),
                           ("val",   imgs[n_train:n_train+n_val]),
                           ("test",  imgs[n_train+n_val:])]:
            for img in lst:
                shutil.copy2(os.path.join(class_dirs[cls], img),
                             os.path.join(DATA, split, cls, img))

    # Удалить исходники
    shutil.rmtree(os.path.join(BASE, "trashnet-master"))
    print("Датасет готов.")


def step3_install():
    print("[4/4] Устанавливаю библиотеки...")
    req = os.path.join(BASE, "requirements.txt")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req])
    print("Библиотеки установлены.")


if __name__ == "__main__":
    print("=" * 50)
    print("НАСТРОЙКА ПРОЕКТА")
    print("=" * 50)
    step1_download()
    step2_split()
    step3_install()
    print("\nВсё готово! Запускайте обучение: python train.py")