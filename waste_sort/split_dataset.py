import os
import shutil
import random

random.seed(42)

source_dir = "dataset"

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

for cls in os.listdir(source_dir):

    class_path = os.path.join(source_dir, cls)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)

    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():

        split_class_dir = os.path.join(
            source_dir,
            split_name,
            cls
        )

        os.makedirs(split_class_dir, exist_ok=True)

        for img in split_images:

            src = os.path.join(class_path, img)
            dst = os.path.join(split_class_dir, img)

            shutil.copy2(src, dst)

print("Готово")