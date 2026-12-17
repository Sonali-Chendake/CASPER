"""
EXPERIMENT 20: SCRIPT 02 - EXTRACT LATENT EMBEDDINGS (DINOv2 ViT-S/14)
====================================================================
Extracts 384-dimensional self-supervised representation vectors for all
3 datasets (train and untouched test splits) using Meta DINOv2.
Embeddings are saved to each dataset's embeddings/ directory.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")

# Optimized CPU multi-threading
torch.set_num_threads(8)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ManifestImageDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["filepath"].tolist()
        self.labels = df["class_id"].tolist()
        self.class_names = df["class_name"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color=0)
        tensor = self.transform(img)
        return tensor, self.labels[idx], path, self.class_names[idx]

def extract_for_dataset(ds_key, ds_folder_name, batch_size=64):
    print("=" * 80)
    print(f"EXTRACTING EMBEDDINGS FOR: {ds_folder_name.upper()} (Device: {device})")
    print("=" * 80)

    ds_root = os.path.join(EXP20_DIR, ds_folder_name)
    data_dir = os.path.join(ds_root, "data")
    emb_dir = os.path.join(ds_root, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

    train_csv = os.path.join(data_dir, "train_manifest.csv")
    test_csv = os.path.join(data_dir, "test_manifest.csv")

    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)

    print(f"Loaded manifests: Train = {len(df_train)}, Test = {len(df_test)}")

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Loading DINOv2 (dinov2_vits14)...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.to(device)
    model.eval()

    def run_split(df, split_name):
        dataset = ManifestImageDataset(df, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        all_embs = []
        all_labels = []
        all_paths = []
        all_names = []

        t0 = time.time()
        print(f"Extracting {split_name} split ({len(dataset)} images)...")
        with torch.no_grad():
            for i, (imgs, lbls, paths, names) in enumerate(loader):
                imgs = imgs.to(device)
                feats = model(imgs).cpu().numpy().astype(np.float32)
                all_embs.append(feats)
                all_labels.extend(lbls.numpy())
                all_paths.extend(paths)
                all_names.extend(names)

                if (i + 1) % 10 == 0 or (i + 1) == len(loader):
                    processed = min((i + 1) * batch_size, len(dataset))
                    elapsed = time.time() - t0
                    rate = processed / max(elapsed, 0.001)
                    print(f"  [{split_name}] Processed {processed}/{len(dataset)} images ({rate:.1f} img/s, {elapsed:.1f}s)")

        embs_arr = np.concatenate(all_embs, axis=0)
        labels_arr = np.array(all_labels, dtype=np.int64)
        paths_arr = np.array(all_paths, dtype=object)
        names_arr = np.array(all_names, dtype=object)

        out_path = os.path.join(emb_dir, f"{split_name}_embeddings.npz")
        np.savez_compressed(
            out_path,
            embeddings=embs_arr,
            labels=labels_arr,
            paths=paths_arr,
            class_names=names_arr
        )
        print(f"  ✓ Saved {split_name} embeddings: shape={embs_arr.shape} to {out_path}")

    run_split(df_train, "train")
    run_split(df_test, "test")

if __name__ == "__main__":
    # Order: Flowers first (fastest, ~10s), then Caltech (~90s), then Cats & Dogs (~300s)
    extract_for_dataset("flowers", "dataset_oxford_flowers17", batch_size=64)
    extract_for_dataset("caltech", "dataset_caltech101", batch_size=64)
    extract_for_dataset("catsdogs", "dataset_kaggle_cats_dogs", batch_size=64)
    print("\n[SUCCESS] Feature extraction completed for all 3 datasets!")
