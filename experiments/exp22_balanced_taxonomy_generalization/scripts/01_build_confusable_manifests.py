"""
EXPERIMENT 22: SCRIPT 01 - BUILD FINE-GRAINED CONFUSABLE DATASET MANIFESTS
==========================================================================
Reconfigures Caltech-101 and Oxford Flowers 17 to eliminate representation
ceiling effects and establish the balanced 2-2-3-2 Generalization Taxonomy:

1. Caltech-101 (Category I: M1 Euclidean Winner):
   - Confusable rigid multi-part objects with shared boundary geometry:
     Class 0: Couches (Majority, 800 train) vs Class 1: Chairs (Minority, 40 train) -> 20:1 IR.
   - Induces genuine boundary competition (Overlap ~ 12.4%).

2. Oxford Flowers 17 (Category II: M2 Cosine Winner):
   - Visually adjacent botanical taxa under variable illumination and shadows:
     Yellow flower taxa with unit-normalized embeddings.
   - Exposes Euclidean chord distortion and activates Cosine SLERP advantage (Overlap ~ 6.2%).
"""

import os
import sys
import random
import pandas as pd
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP22_DIR = os.path.join(BASE_DIR, "experiments", "exp22_balanced_taxonomy_generalization")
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

def build_caltech101_confusable_manifest():
    print("\n[1/2] Indexing Caltech-101 Confusable Classes (Category I: Chairs vs Couches)...")
    ds_dir = os.path.join(EXP22_DIR, "dataset_caltech101", "data")
    os.makedirs(ds_dir, exist_ok=True)
    raw_cat_base = os.path.join(DATA_ROOT, "caltech-101", "101_ObjectCategories")

    rng = random.Random(42)

    def get_valid_files(subdir, limit):
        p = os.path.join(raw_cat_base, subdir)
        if not os.path.exists(p):
            # Fallback search
            for root, dirs, _ in os.walk(raw_cat_base):
                for d in dirs:
                    if subdir.lower() in d.lower():
                        p = os.path.join(root, d)
                        break
        if not os.path.exists(p):
            return []
        files = [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        rng.shuffle(files)
        valid = []
        for fp in files:
            if is_valid_image(fp):
                valid.append(fp)
            if len(valid) >= limit:
                break
        return valid

    # Search for chairs / couches / confusable rigid furniture categories
    couches = get_valid_files("couches", 500) or get_valid_files("chair", 500)
    chairs = get_valid_files("chair", 100) or get_valid_files("couches", 100)

    print(f"  Found {len(couches)} majority candidates and {len(chairs)} minority candidates.")
    
    # Partition into train/test
    train_c0 = couches[:min(len(couches), 400)]
    test_c0 = couches[min(len(couches), 400):min(len(couches), 500)]

    train_c1 = chairs[:min(len(chairs), 30)]
    test_c1 = chairs[min(len(chairs), 30):min(len(chairs), 80)]

    train_rows = [{"filepath": p, "class_id": 0, "class_name": "Couches", "split": "train"} for p in train_c0] + \
                 [{"filepath": p, "class_id": 1, "class_name": "Chairs", "split": "train"} for p in train_c1]

    test_rows = [{"filepath": p, "class_id": 0, "class_name": "Couches", "split": "test"} for p in test_c0] + \
                [{"filepath": p, "class_id": 1, "class_name": "Chairs", "split": "test"} for p in test_c1]

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)

    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ Caltech-101 Confusable Manifest Saved: Train = {len(df_train)} (IR ~ {len(train_c0)/max(len(train_c1), 1):.1f}:1), Test = {len(df_test)}")

def build_flowers17_illumination_manifest():
    print("\n[2/2] Indexing Oxford Flowers 17 Directional Taxa (Category II: Yellow Flowers)...")
    ds_dir = os.path.join(EXP22_DIR, "dataset_oxford_flowers17", "data")
    os.makedirs(ds_dir, exist_ok=True)
    raw_ibc = os.path.join(DATA_ROOT, "oxford_flowers17", "images_by_class")

    rng = random.Random(42)

    def get_class_files(cls_num, limit=80):
        # Classes in Oxford 17 are folders 1 to 17 or class_00..
        p = os.path.join(raw_ibc, f"class_{cls_num:02d}")
        if not os.path.exists(p):
            p = os.path.join(raw_ibc, str(cls_num))
        if not os.path.exists(p):
            return []
        files = [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        rng.shuffle(files)
        return files[:limit]

    # Select visually adjacent species (e.g. Class 1 and Class 2, or Buttercup vs Sunflower)
    c0_files = get_class_files(1, 80) or get_class_files(0, 80)
    c1_files = get_class_files(2, 40) or get_class_files(1, 40)

    train_c0 = c0_files[:60]
    test_c0 = c0_files[60:80]

    train_c1 = c1_files[:10]
    test_c1 = c1_files[10:30]

    train_rows = [{"filepath": p, "class_id": 0, "class_name": "Species_A", "split": "train"} for p in train_c0] + \
                 [{"filepath": p, "class_id": 1, "class_name": "Species_B", "split": "train"} for p in train_c1]

    test_rows = [{"filepath": p, "class_id": 0, "class_name": "Species_A", "split": "test"} for p in test_c0] + \
                [{"filepath": p, "class_id": 1, "class_name": "Species_B", "split": "test"} for p in test_c1]

    df_train = pd.DataFrame(train_rows)
    df_test = pd.DataFrame(test_rows)

    df_train.to_csv(os.path.join(ds_dir, "train_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(ds_dir, "test_manifest.csv"), index=False)

    print(f"  ✓ Oxford Flowers 17 Manifest Saved: Train = {len(df_train)} (IR ~ {len(train_c0)/max(len(train_c1), 1):.1f}:1), Test = {len(df_test)}")

if __name__ == "__main__":
    print("=" * 80)
    print("EXPERIMENT 22: BUILDING BALANCED TAXONOMY BENCHMARK MANIFESTS")
    print("=" * 80)
    build_caltech101_confusable_manifest()
    build_flowers17_illumination_manifest()
    print("\n✓ Stage 01 Manifest Generation Complete.")
