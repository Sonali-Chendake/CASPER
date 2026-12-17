"""
EXPERIMENT 21: SCRIPT 10 - IMAGE-LEVEL RESNET-18 LINEAR PROBE BENCHMARK
=======================================================================
Trains deep Convolutional Neural Networks (ResNet-18 Linear Probe) directly on
the visual representations of real images and decoded synthetic .png images
across all 3 datasets.
Evaluates on the 100% UNTOUCHED, BALANCED test image sets.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, TensorDataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SUMMARY_DIR = os.path.join(EXP21_DIR, "unified_summary")
os.makedirs(SUMMARY_DIR, exist_ok=True)

torch.set_num_threads(8)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_CONFIGS = [
    {
        "folder": "dataset_cifar10",
        "name": "CIFAR-10",
        "majority_class": 0,
        "classes": [0, 1],
        "terminal_minority": 1
    },
    {
        "folder": "dataset_eurosat",
        "name": "EuroSAT RGB",
        "majority_class": 0,
        "classes": [0, 1],
        "terminal_minority": 1
    },
    {
        "folder": "dataset_gtsrb",
        "name": "GTSRB",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4],
        "terminal_minority": 4
    }
]

METHOD_CONDITIONS = [
    ("baseline",          "Baseline (Imbalanced Real Only)"),
    ("method1_euclidean", "Method 1 (Euclidean SMOTE)"),
    ("method2_cosine",    "Method 2 (Cosine SMOTE)"),
    ("method3_ortho",     "Method 3 (Orthogonal Deviation)"),
    ("method4_blended",   "Method 4 (Blended Synthesis)"),
    ("deepsmote",         "DeepSMOTE (Original 1:1)"),
    ("rae",               "Faithful RAE (Original)")
]

class ImagePathDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), 0)
        return self.transform(img), self.labels[idx]

def extract_resnet18_features(paths, labels, backbone, transform, batch_size=128):
    if len(paths) == 0:
        return np.zeros((0, 512), dtype=np.float32), np.zeros(0, dtype=np.int64)

    ds = ImagePathDataset(paths, labels, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    feats_list = []
    labels_list = []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device)
            out = backbone(bx).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)
            feats_list.append(out)
            labels_list.extend(by.numpy())

    return np.vstack(feats_list), np.array(labels_list, dtype=np.int64)

def compute_metrics(y_true, y_pred, num_classes, terminal_minority_idx):
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    recalls = []
    for c in range(num_classes):
        mask = (y_true == c)
        if np.sum(mask) > 0:
            rec = np.sum((y_true == c) & (y_pred == c)) / np.sum(mask)
            recalls.append(rec)
        else:
            recalls.append(0.0)

    acsa = np.mean(recalls) * 100.0

    if num_classes == 2:
        gmean = np.sqrt(max(0.0, recalls[0] * recalls[1])) * 100.0
    else:
        prod = 1.0
        for r in recalls:
            prod *= max(1e-6, r)
        gmean = (prod ** (1.0 / num_classes)) * 100.0

    min_rec = recalls[terminal_minority_idx] * 100.0

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "gmean": gmean,
        "acsa": acsa,
        "minority_recall": min_rec
    }

def train_linear_probe(X_train, y_train, X_test, y_test, num_classes, terminal_minority_idx, epochs=15, batch_size=128):
    t_train = torch.tensor(X_train, dtype=torch.float32)
    l_train = torch.tensor(y_train, dtype=torch.long)
    t_test = torch.tensor(X_test, dtype=torch.float32)

    ds = TensorDataset(t_train, l_train)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    head = nn.Linear(512, num_classes).to(device)
    optimizer = optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    head.train()
    for ep in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = head(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    train_time = time.time() - t0

    head.eval()
    with torch.no_grad():
        test_out = head(t_test.to(device))
        preds = torch.argmax(test_out, dim=1).cpu().numpy()

    metrics = compute_metrics(y_test, preds, num_classes, terminal_minority_idx)
    metrics["train_time_seconds"] = round(train_time, 2)
    return metrics

def run_image_benchmark_for_dataset(cfg):
    print("=" * 80)
    print(f"IMAGE-LEVEL RESNET-18 BENCHMARK: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP21_DIR, cfg["folder"])
    data_dir = os.path.join(ds_root, "data")
    results_dir = os.path.join(ds_root, "results")
    cache_dir = os.path.join(ds_root, "resnet18_cache")
    os.makedirs(cache_dir, exist_ok=True)

    train_real_df = pd.read_csv(os.path.join(data_dir, "train_manifest.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test_manifest.csv"))

    syn_manifest_p = os.path.join(data_dir, "synthetic_decoded_images_manifest.csv")
    syn_df = pd.read_csv(syn_manifest_p) if os.path.exists(syn_manifest_p) else pd.DataFrame()

    num_classes = len(cfg["classes"])
    term_idx = cfg["terminal_minority"]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Loading Pretrained ResNet-18 Backbone...")
    weights = models.ResNet18_Weights.DEFAULT
    resnet18 = models.resnet18(weights=weights)
    backbone = nn.Sequential(*list(resnet18.children())[:-1]).to(device)
    backbone.eval()

    # Pre-extract real test features
    test_cache = os.path.join(cache_dir, "test_real_resnet18.npz")
    if os.path.exists(test_cache):
        d_test = np.load(test_cache, allow_pickle=True)
        X_test, y_test = d_test["feats"], d_test["labels"]
    else:
        print("Extracting test image features with ResNet-18...")
        X_test, y_test = extract_resnet18_features(test_df["filepath"].tolist(), test_df["class_id"].tolist(), backbone, transform)
        np.savez_compressed(test_cache, feats=X_test, labels=y_test)

    # Pre-extract real train features
    train_cache = os.path.join(cache_dir, "train_real_resnet18.npz")
    if os.path.exists(train_cache):
        d_tr = np.load(train_cache, allow_pickle=True)
        X_tr_real, y_tr_real = d_tr["feats"], d_tr["labels"]
    else:
        print("Extracting train real image features with ResNet-18...")
        X_tr_real, y_tr_real = extract_resnet18_features(train_real_df["filepath"].tolist(), train_real_df["class_id"].tolist(), backbone, transform)
        np.savez_compressed(train_cache, feats=X_tr_real, labels=y_tr_real)

    # Pre-extract synthetic features per method
    syn_feats_by_method = {}
    if not syn_df.empty:
        for m_key, _ in METHOD_CONDITIONS[1:]:
            s_cache = os.path.join(cache_dir, f"syn_{m_key}_resnet18.npz")
            if os.path.exists(s_cache):
                d_s = np.load(s_cache, allow_pickle=True)
                syn_feats_by_method[m_key] = (d_s["feats"], d_s["labels"])
            else:
                sub_syn = syn_df[syn_df["method_key"] == m_key]
                if len(sub_syn) > 0:
                    print(f"Extracting ResNet-18 features for {m_key} ({len(sub_syn)} decoded images)...")
                    s_feats, s_lbls = extract_resnet18_features(sub_syn["filepath"].tolist(), sub_syn["class_id"].tolist(), backbone, transform)
                    np.savez_compressed(s_cache, feats=s_feats, labels=s_lbls)
                    syn_feats_by_method[m_key] = (s_feats, s_lbls)
                else:
                    syn_feats_by_method[m_key] = (np.zeros((0, 512), dtype=np.float32), np.zeros(0, dtype=np.int64))

    results_records = []

    for m_key, m_name in METHOD_CONDITIONS:
        if m_key == "baseline":
            X_tr = X_tr_real
            y_tr = y_tr_real
            syn_injected = 0
        else:
            if m_key not in syn_feats_by_method:
                continue
            s_feats, s_lbls = syn_feats_by_method[m_key]
            syn_injected = len(s_feats)
            if syn_injected > 0:
                X_tr = np.vstack([X_tr_real, s_feats])
                y_tr = np.concatenate([y_tr_real, s_lbls])
            else:
                X_tr = X_tr_real
                y_tr = y_tr_real

        metrics = train_linear_probe(X_tr, y_tr, X_test, y_test, num_classes, term_idx, epochs=15)
        metrics["dataset"] = cfg["name"]
        metrics["method_key"] = m_key
        metrics["method_name"] = m_name
        metrics["total_images_trained"] = len(X_tr)
        metrics["synthetic_decoded_images"] = syn_injected

        results_records.append(metrics)
        print(f"  {m_name:<30} | Injected: {syn_injected:<4} | Macro-F1: {metrics['macro_f1']:.4f} | ACSA: {metrics['acsa']:.2f}% | MinRec: {metrics['minority_recall']:.2f}% | Time: {metrics['train_time_seconds']:.2f}s")

    df_out = pd.DataFrame(results_records)
    out_csv = os.path.join(results_dir, "image_level_resnet18_results.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"  ✓ Saved image-level results to {out_csv}")
    return results_records

def main():
    print("=" * 80)
    print("EXPERIMENT 21: RAW IMAGE-LEVEL RESNET-18 BENCHMARK")
    print("=" * 80)

    all_res = []
    for cfg in DATASET_CONFIGS:
        records = run_image_benchmark_for_dataset(cfg)
        all_res.extend(records)

    df_master = pd.DataFrame(all_res)
    master_csv = os.path.join(SUMMARY_DIR, "master_image_level_resnet18_benchmark.csv")
    df_master.to_csv(master_csv, index=False)
    print("\n" + "=" * 80)
    print(f"✓ Master Image-Level ResNet-18 Benchmark saved to: {master_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
