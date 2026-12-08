import os
import shutil
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

base_search = "plantvillage dataset"
dataset_root = None

# Prefer "color" folder if color/grayscale/segmented folders exist
for root, dirs, files in os.walk(base_search):
    if os.path.basename(root).lower() == "color" and len(dirs) >= 30:
        dataset_root = root
        break

if dataset_root is None:
    for root, dirs, files in os.walk(base_search):
        if len(dirs) >= 30:
            dataset_root = root
            break

assert dataset_root is not None, f"Could not find class folders inside '{base_search}'"
print(f"1. Raw dataset located at: {dataset_root}")

OUT_DIR = "dataset_ready"
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

train_dir = os.path.join(OUT_DIR, "train")
val_dir = os.path.join(OUT_DIR, "val")
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

valid_exts = (".jpg", ".jpeg", ".png")
class_counts = {}
removed_corrupt = 0
removed_small = 0
total_train = 0
total_val = 0

random.seed(42)

print("\n2. Cleaning images (checking corruption, size >= 50x50) & splitting 80/20...")
for cls_name in sorted(os.listdir(dataset_root)):
    src_cls = os.path.join(dataset_root, cls_name)
    if not os.path.isdir(src_cls):
        continue

    valid_files = []
    for fname in os.listdir(src_cls):
        if not fname.lower().endswith(valid_exts):
            continue
        fpath = os.path.join(src_cls, fname)
        try:
            with Image.open(fpath) as im:
                im.verify()
            with Image.open(fpath) as im:
                w, h = im.size
                if w < 50 or h < 50:
                    removed_small += 1
                    continue
            valid_files.append(fpath)
        except Exception:
            removed_corrupt += 1

    if not valid_files:
        continue

    random.shuffle(valid_files)
    split_idx = int(0.8 * len(valid_files))
    train_files = valid_files[:split_idx]
    val_files = valid_files[split_idx:]

    os.makedirs(os.path.join(train_dir, cls_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls_name), exist_ok=True)

    for f in train_files:
        shutil.copy2(f, os.path.join(train_dir, cls_name, os.path.basename(f)))
    for f in val_files:
        shutil.copy2(f, os.path.join(val_dir, cls_name, os.path.basename(f)))

    class_counts[cls_name] = len(valid_files)
    total_train += len(train_files)
    total_val += len(val_files)

print("\n--- DATA CLEANING & ARRANGEMENT SUMMARY ---")
print(f"Total Classes       : {len(class_counts)}")
print(f"Valid Clean Images  : {total_train + total_val}")
print(f"Training Set (80%)  : {total_train} images -> {train_dir}")
print(f"Validation Set (20%): {total_val} images -> {val_dir}")
print(f"Removed Corrupt     : {removed_corrupt}")
print(f"Removed Too Small   : {removed_small}")

# Generate Class Distribution Graph for Viva
plt.figure(figsize=(15, 7))
plt.bar(range(len(class_counts)), list(class_counts.values()), color="#2e7d32")
plt.xticks(range(len(class_counts)), [c.replace("___", " - ") for c in class_counts.keys()], rotation=90, fontsize=7)
plt.ylabel("Clean Image Count")
plt.title(f"Cleaned Dataset Distribution ({total_train + total_val} Images across {len(class_counts)} Classes)")
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACTS_DIR, "class_distribution.png"), dpi=200)
plt.close()
print(f"\nViva Graph Saved: {ARTIFACTS_DIR}\\class_distribution.png")
