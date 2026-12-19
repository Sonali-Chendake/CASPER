"""
EXPERIMENT 20: SCRIPT 01 - BUILD DATASET MANIFESTS AND SPLITS
=============================================================
Zero-touch indexing: scans raw datasets, validates image files, and creates
clean, reproducible train and test manifests for all 3 datasets.
"""

import os
import sys
import random
import numpy as np
import pandas as pd
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")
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

def build_cats_dogs_manifest():
    print("\n[1/3] Indexing Dataset 1: Kaggle Cats & Dogs...")
    ds_dir = os.path.join(EXP20_DIR, "dataset_kaggle_cats_dogs", "data")
    raw_dog_dir = os.path.join(DATA_ROOT, "kagglecatsanddogs_5340", "PetImages", "Dog")
    raw_cat_dir = os.path.join(DATA_ROOT, "kagglecatsanddogs_5340", "PetImages", "Cat")

    rng = random.Random(42)

    # Validate and collect Dog images
    dog_files = [os.path.join(raw_dog_dir, f) for f in os.listdir(raw_dog_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    cat_files = [os.path.join(raw_cat_dir, f) for f in os.listdir(raw_cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    valid_dogs = []
    for fp in dog_files:
        if is_valid_image(fp):
            valid_dogs.append(fp)
        if len(valid_dogs) >= 5500: # We need 4000 train + 1000 test
            break

    valid_cats = []
    for fp in cat_files:
        if is_valid_image(fp):
            valid_cats.append(fp)
        if len(valid_cats) >= 2000: # We need 400 train + 1000 test
            break

    rng.shuffle(valid_dogs)
    rng.shuffle(valid_cats)

    train_dogs = valid_dogs[:4000]
    test_dogs = valid_dogs[4000:5000]

    train_cats = valid_cats[:400]
    test_cats = valid_cats[400:1400]

    train_rows = []
    for p in train_dogs:
        train_rows.append({"filepath": p, "class_id": 0, "class_name": "Dog", "split": "train"})
    for p in train_cats:
        train_rows.append({"filepath": p, "class_id": 1, "class_name": "Cat", "split": "train"})

    test_rows = []
    for p in test_dogs:
        test_rows.append({"filepath": p, "class_id": 0, "class_name": "Dog", "split": "test"})
    for p in test_cats:
        test_rows.append({"filepath": p, "class_id": 1, "class_name": "Cat", "split": "test"})

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)

    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ Saved Cats & Dogs: Train = {len(df_train)} (Dog: 4000, Cat: 400, IR=10:1), Test = {len(df_test)} (Dog: 1000, Cat: 1000)")

def build_caltech_manifest():
    print("\n[2/3] Indexing Dataset 2: Caltech-101 (Option A Super-Categories)...")
    ds_dir = os.path.join(EXP20_DIR, "dataset_caltech101", "data")
    raw_cat_base = os.path.join(DATA_ROOT, "caltech-101", "101_ObjectCategories")

    rng = random.Random(42)

    def get_valid_files(subdir, limit):
        p = os.path.join(raw_cat_base, subdir)
        files = [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        rng.shuffle(files)
        valid = []
        for fp in files:
            if is_valid_image(fp):
                valid.append(fp)
            if len(valid) >= limit:
                break
        return valid

    # Class 0: Vehicles (airplanes 600+40, Motorbikes 600+40) -> 1200 train, 80 test
    airplanes = get_valid_files("airplanes", 640)
    motorbikes = get_valid_files("Motorbikes", 640)
    train_c0 = airplanes[:600] + motorbikes[:600]
    test_c0 = airplanes[600:640] + motorbikes[600:640]

    # Class 1: Living Beings (Faces 250+40, Leopards 150+40) -> 400 train, 80 test
    faces = get_valid_files("Faces", 290)
    leopards = get_valid_files("Leopards", 190)
    train_c1 = faces[:250] + leopards[:150]
    test_c1 = faces[250:290] + leopards[150:190]

    # Class 2: Precision Objects (watch 120+80) -> 120 train, 80 test
    watch = get_valid_files("watch", 200)
    train_c2 = watch[:120]
    test_c2 = watch[120:200]

    train_rows = []
    for p in train_c0:
        train_rows.append({"filepath": p, "class_id": 0, "class_name": "Vehicles", "split": "train"})
    for p in train_c1:
        train_rows.append({"filepath": p, "class_id": 1, "class_name": "Biology", "split": "train"})
    for p in train_c2:
        train_rows.append({"filepath": p, "class_id": 2, "class_name": "Precision_Objects", "split": "train"})

    test_rows = []
    for p in test_c0:
        test_rows.append({"filepath": p, "class_id": 0, "class_name": "Vehicles", "split": "test"})
    for p in test_c1:
        test_rows.append({"filepath": p, "class_id": 1, "class_name": "Biology", "split": "test"})
    for p in test_c2:
        test_rows.append({"filepath": p, "class_id": 2, "class_name": "Precision_Objects", "split": "test"})

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)

    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ Saved Caltech-101: Train = {len(df_train)} (C0: 1200, C1: 400, C2: 120, IR=10:1), Test = {len(df_test)} (80/class)")

def build_flowers_manifest():
    print("\n[3/3] Indexing Dataset 3: Oxford Flowers 17 (Single Species Scaled)...")
    ds_dir = os.path.join(EXP20_DIR, "dataset_oxford_flowers17", "data")
    raw_ibc = os.path.join(DATA_ROOT, "oxford_flowers17", "images_by_class")

    species_config = [
        {"id": 0, "name": "sunflower", "dir": "10_sunflower", "n_train": 60, "n_test": 15},
        {"id": 1, "name": "daisy",     "dir": "11_daisy",     "n_train": 30, "n_test": 15},
        {"id": 2, "name": "iris",      "dir": "06_iris",      "n_train": 15, "n_test": 15},
        {"id": 3, "name": "tigerlily", "dir": "07_tigerlily", "n_train": 10, "n_test": 15},
        {"id": 4, "name": "tulip",     "dir": "08_tulip",     "n_train": 6,  "n_test": 15},
    ]

    rng = random.Random(42)
    train_rows = []
    test_rows = []

    for item in species_config:
        p = os.path.join(raw_ibc, item["dir"])
        files = [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        rng.shuffle(files)
        valid = []
        for fp in files:
            if is_valid_image(fp):
                valid.append(fp)

        n_tr = item["n_train"]
        n_te = item["n_test"]
        tr_files = valid[:n_tr]
        te_files = valid[n_tr:n_tr + n_te]

        for fp in tr_files:
            train_rows.append({"filepath": fp, "class_id": item["id"], "class_name": item["name"], "split": "train"})
        for fp in te_files:
            test_rows.append({"filepath": fp, "class_id": item["id"], "class_name": item["name"], "split": "test"})

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)

    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ Saved Flowers 17: Train = {len(df_train)} ([60, 30, 15, 10, 6], IR=10:1), Test = {len(df_test)} (15/class)")

if __name__ == "__main__":
    print("=" * 80)
    print("BUILDING DATASET MANIFESTS FOR EXPERIMENT 20")
    print("=" * 80)
    build_cats_dogs_manifest()
    build_caltech_manifest()
    build_flowers_manifest()
    print("\n[COMPLETED] All manifests built cleanly without touching raw datasets!")
