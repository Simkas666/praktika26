import os, shutil, random

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
TARGET = ["cardboard", "glass", "metal", "paper", "plastic"]
SEED = 42

# Найти папки классов в распакованном архиве
class_dirs = {}
for cls in TARGET:
    for root, dirs, files in os.walk(os.path.join(BASE, "trashnet-master")):
        if os.path.basename(root) == cls:
            class_dirs[cls] = root
            break

# Создать папки train/val/test
for split in ["train", "val", "test"]:
    for cls in TARGET:
        os.makedirs(os.path.join(DATA, split, cls), exist_ok=True)

random.seed(SEED)

for cls in TARGET:
    if cls not in class_dirs:
        print(f"  {cls} — не найден")
        continue

    imgs = [f for f in os.listdir(class_dirs[cls])
            if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    print(f"{cls}: {n} -> train:{n_train} val:{n_val} test:{n - n_train - n_val}")

    for split, lst in [("train", imgs[:n_train]),
                       ("val",   imgs[n_train:n_train+n_val]),
                       ("test",  imgs[n_train+n_val:])]:
        for img in lst:
            shutil.copy2(os.path.join(class_dirs[cls], img),
                         os.path.join(DATA, split, cls, img))

print("\nГотово! Теперь запускайте: python train.py")