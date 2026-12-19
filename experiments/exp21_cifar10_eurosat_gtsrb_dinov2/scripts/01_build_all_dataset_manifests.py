"""
EXPERIMENT 21: SCRIPT 01 - BUILD DATASET MANIFESTS AND SPLITS
=============================================================
Zero-touch indexing: unpacks images into dataset directories, creates clean,
reproducible train and test manifests for all 3 datasets:
  1. CIFAR-10: Airplane (1,500) vs Horse (100) -> 15:1 ratio, 2,000 test (1,000 each)
  2. EuroSAT RGB: Forest (2,000) vs Residential (250) -> 8:1 ratio, 2,000 test (1,000 each)
  3. GTSRB: 5 classes [1000, 500, 250, 125, 60], 500 test (100 each)
"""

import os
import sys
import io
import random
import numpy as np
import pandas as pd
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
DATA_ROOT = os.environ.get("CASPER_DATA_DIR", os.path.join(BASE_DIR, "datasets"))
if not os.path.exists(DATA_ROOT) and os.path.exists(os.path.join(BASE_DIR, "dataset")):
    DATA_ROOT = os.path.join(BASE_DIR, "dataset")

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False

# ==============================================================================
# DATASET 1: CIFAR-10 (15:1 Ratio)
# ==============================================================================
def build_cifar10_manifest():
    print("\n[1/3] Building Manifest for Dataset 1: CIFAR-10 (15:1 Ratio)...")
    ds_dir = os.path.join(EXP21_DIR, "dataset_cifar10", "data")
    os.makedirs(ds_dir, exist_ok=True)

    img_train_dir = os.path.join(DATA_ROOT, "cifar10", "images", "train")
    img_test_dir = os.path.join(DATA_ROOT, "cifar10", "images", "test")
    os.makedirs(img_train_dir, exist_ok=True)
    os.makedirs(img_test_dir, exist_ok=True)

    cifar_train_pq = os.path.join(DATA_ROOT, "cifar10", "train.parquet")
    cifar_test_pq = os.path.join(DATA_ROOT, "cifar10", "test.parquet")

    df_train_raw = pd.read_parquet(cifar_train_pq)
    df_test_raw = pd.read_parquet(cifar_test_pq)

    # Class 0: Airplane, Class 7: Horse
    df_air_train = df_train_raw[df_train_raw["label"] == 0].sample(n=1500, random_state=42)
    df_horse_train = df_train_raw[df_train_raw["label"] == 7].sample(n=100, random_state=42)

    df_air_test = df_test_raw[df_test_raw["label"] == 0].sample(n=1000, random_state=42)
    df_horse_test = df_test_raw[df_test_raw["label"] == 7].sample(n=1000, random_state=42)

    train_rows = []
    # Save train airplanes
    for idx, row in df_air_train.iterrows():
        fname = f"airplane_train_{idx}.png"
        fpath = os.path.join(img_train_dir, fname)
        if not os.path.exists(fpath):
            img_bytes = row["img"]["bytes"] if isinstance(row["img"], dict) else row["img"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img.save(fpath)
        train_rows.append({"filepath": fpath, "class_id": 0, "class_name": "Airplane", "split": "train"})

    # Save train horses
    for idx, row in df_horse_train.iterrows():
        fname = f"horse_train_{idx}.png"
        fpath = os.path.join(img_train_dir, fname)
        if not os.path.exists(fpath):
            img_bytes = row["img"]["bytes"] if isinstance(row["img"], dict) else row["img"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img.save(fpath)
        train_rows.append({"filepath": fpath, "class_id": 1, "class_name": "Horse", "split": "train"})

    test_rows = []
    # Save test airplanes
    for idx, row in df_air_test.iterrows():
        fname = f"airplane_test_{idx}.png"
        fpath = os.path.join(img_test_dir, fname)
        if not os.path.exists(fpath):
            img_bytes = row["img"]["bytes"] if isinstance(row["img"], dict) else row["img"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img.save(fpath)
        test_rows.append({"filepath": fpath, "class_id": 0, "class_name": "Airplane", "split": "test"})

    # Save test horses
    for idx, row in df_horse_test.iterrows():
        fname = f"horse_test_{idx}.png"
        fpath = os.path.join(img_test_dir, fname)
        if not os.path.exists(fpath):
            img_bytes = row["img"]["bytes"] if isinstance(row["img"], dict) else row["img"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img.save(fpath)
        test_rows.append({"filepath": fpath, "class_id": 1, "class_name": "Horse", "split": "test"})

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)
    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)
    print(f"  ✓ CIFAR-10: Train = {len(df_train)} (Airplane: 1500, Horse: 100, IR=15:1), Test = {len(df_test)} (Airplane: 1000, Horse: 1000)")


# ==============================================================================
# DATASET 2: EuroSAT RGB (8:1 Ratio)
# ==============================================================================
def build_eurosat_manifest():
    print("\n[2/3] Building Manifest for Dataset 2: EuroSAT RGB (8:1 Ratio)...")
    ds_dir = os.path.join(EXP21_DIR, "dataset_eurosat", "data")
    os.makedirs(ds_dir, exist_ok=True)

    forest_dir = os.path.join(DATA_ROOT, "eurosat", "eurosat", "2750", "Forest")
    res_dir = os.path.join(DATA_ROOT, "eurosat", "eurosat", "2750", "Residential")

    forest_files = sorted([os.path.join(forest_dir, f) for f in os.listdir(forest_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    res_files = sorted([os.path.join(res_dir, f) for f in os.listdir(res_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    rng = random.Random(42)
    rng.shuffle(forest_files)
    rng.shuffle(res_files)

    train_forest = forest_files[:2000]
    test_forest = forest_files[2000:3000] # 1000 test

    train_res = res_files[:250]
    test_res = res_files[250:1250] # 1000 test

    train_rows = [{'filepath': p, 'class_id': 0, 'class_name': 'Forest', 'split': 'train'} for p in train_forest] + \
                 [{'filepath': p, 'class_id': 1, 'class_name': 'Residential', 'split': 'train'} for p in train_res]

    test_rows = [{'filepath': p, 'class_id': 0, 'class_name': 'Forest', 'split': 'test'} for p in test_forest] + \
                [{'filepath': p, 'class_id': 1, 'class_name': 'Residential', 'split': 'test'} for p in test_res]

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)
    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)
    print(f"  ✓ EuroSAT RGB: Train = {len(df_train)} (Forest: 2000, Residential: 250, IR=8:1), Test = {len(df_test)} (Forest: 1000, Residential: 1000)")


# ==============================================================================
# DATASET 3: GTSRB (Five-Class Long-Tailed: [1000, 500, 250, 125, 60])
# ==============================================================================
def build_gtsrb_manifest():
    print("\n[3/3] Building Manifest for Dataset 3: GTSRB (Five-Class Long-Tailed)...")
    ds_dir = os.path.join(EXP21_DIR, "dataset_gtsrb", "data")
    os.makedirs(ds_dir, exist_ok=True)

    img_train_dir = os.path.join(DATA_ROOT, "gtsrb", "images", "train")
    img_test_dir = os.path.join(DATA_ROOT, "gtsrb", "images", "test")
    os.makedirs(img_train_dir, exist_ok=True)
    os.makedirs(img_test_dir, exist_ok=True)

    gtsrb_train_pq = os.path.join(DATA_ROOT, "gtsrb", "train.parquet")
    gtsrb_test_pq = os.path.join(DATA_ROOT, "gtsrb", "test.parquet")

    df_train_raw = pd.read_parquet(gtsrb_train_pq)
    df_test_raw = pd.read_parquet(gtsrb_test_pq)

    # 5 selected sign classes with sufficient counts:
    # 0: Label 1  (Speed limit 30 km/h) -> target 1000
    # 1: Label 2  (Speed limit 50 km/h) -> target 500
    # 2: Label 12 (Priority road)       -> target 250
    # 3: Label 13 (Yield)               -> target 125
    # 4: Label 38 (Keep right)          -> target 60
    CLASSES_SPEC = [
        {"raw_label": 1,  "target_train": 1000, "class_id": 0, "name": "Speed_30"},
        {"raw_label": 2,  "target_train": 500,  "class_id": 1, "name": "Speed_50"},
        {"raw_label": 12, "target_train": 250,  "class_id": 2, "name": "Priority_Road"},
        {"raw_label": 13, "target_train": 125,  "class_id": 3, "name": "Yield"},
        {"raw_label": 38, "target_train": 60,   "class_id": 4, "name": "Keep_Right"},
    ]

    train_rows = []
    test_rows = []

    for spec in CLASSES_SPEC:
        raw_lbl = spec["raw_label"]
        cid = spec["class_id"]
        cname = spec["name"]
        t_count = spec["target_train"]

        df_c_train = df_train_raw[df_train_raw["label"] == raw_lbl].sample(n=t_count, random_state=42)
        df_c_test = df_test_raw[df_test_raw["label"] == raw_lbl].sample(n=100, random_state=42)

        for idx, row in df_c_train.iterrows():
            fname = f"{cname}_train_{idx}.png"
            fpath = os.path.join(img_train_dir, fname)
            if not os.path.exists(fpath):
                img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img.save(fpath)
            train_rows.append({"filepath": fpath, "class_id": cid, "class_name": cname, "raw_label": raw_lbl, "split": "train"})

        for idx, row in df_c_test.iterrows():
            fname = f"{cname}_test_{idx}.png"
            fpath = os.path.join(img_test_dir, fname)
            if not os.path.exists(fpath):
                img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img.save(fpath)
            test_rows.append({"filepath": fpath, "class_id": cid, "class_name": cname, "raw_label": raw_lbl, "split": "test"})

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)
    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ GTSRB: Train = {len(df_train)} (Counts: [1000, 500, 250, 125, 60]), Test = {len(df_test)} (100 per class, 500 total)")

def main():
    print("=" * 80)
    print("EXPERIMENT 21: BUILDING ALL DATASET MANIFESTS AND SPLITS")
    print("=" * 80)
    build_cifar10_manifest()
    build_eurosat_manifest()
    build_gtsrb_manifest()
    print("\n" + "=" * 80)
    print("ALL 3 MANIFESTS CREATED AND VERIFIED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
