import random
from pathlib import Path
import shutil

def split_dataset(images_dir, out_dir, train=0.7, val=0.2, test=0.1):
    images = list(Path(images_dir).glob("*.jpg"))
    random.shuffle(images)
    n = len(images)
    n_train = int(train * n)
    n_val = int(val * n)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train+n_val],
        "test": images[n_train+n_val:]
    }

    for split, files in splits.items():
        img_out = Path(out_dir) / "images" / split
        lbl_out = Path(out_dir) / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy(img, img_out / img.name)
            label = Path(images_dir.replace("images", "labels")) / (img.stem + ".txt")
            if label.exists():
                shutil.copy(label, lbl_out / label.name)
