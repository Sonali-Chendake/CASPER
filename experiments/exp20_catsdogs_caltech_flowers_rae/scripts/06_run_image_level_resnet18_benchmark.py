"""
EXPERIMENT 20: SCRIPT 06 - IMAGE-LEVEL RESNET-18 BENCHMARK
==========================================================
Trains deep Convolutional Neural Networks (ResNet-18 Linear Probe) DIRECTLY ON RAW IMAGES
(real image files + decoded synthetic .png images) across all 3 datasets.
Evaluates on the 100% UNTOUCHED, BALANCED test image sets.

Conditions evaluated per dataset:
  1. Baseline (Imbalanced Real Images Only)
  2. Method 1 (Euclidean SMOTE Decoded Images)
  3. Method 2 (Cosine SMOTE Decoded Images)
  4. Method 3 (Orthogonal Deviation Decoded Images)
  5. Method 4 (Blended Synthesis Decoded Images)
  6. Original DeepSMOTE (Decoded Images)
  7. Original Faithful RAE (Decoded Images)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, TensorDataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")

DATASET_CONFIGS = [
    {
        "folder": "dataset_oxford_flowers17",
        "name": "Oxford Flowers 17",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4],
        "terminal_minority": 4,
        "epochs": 15,
        "batch_size": 16
    },
    {
        "folder": "dataset_caltech101",
        "name": "Caltech-101",
        "majority_class": 0,
        "classes": [0, 1, 2],
        "terminal_minority": 2,
        "epochs": 15,
        "batch_size": 64
    },
    {
        "folder": "dataset_kaggle_cats_dogs",
        "name": "Kaggle Cats & Dogs",
        "majority_class": 0,
        "classes": [0, 1],
        "terminal_minority": 1,
        "epochs": 15,
        "batch_size": 64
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

# Torch device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(8)

class RawDiskImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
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
        return tensor, self.labels[idx]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ResNetFeatureExtractor(nn.Module):
    """Pretrained ResNet-18 backbone (conv1 through avgpool). Maps 3x224x224 to 512-D embedding."""
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        base.fc = nn.Identity()
        self.base = base

    def forward(self, x):
        return self.base(x)

class LinearProbe(nn.Module):
    """Linear classifier trained on top of extracted ResNet-18 image features."""
    def __init__(self, in_features=512, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc(x)

@torch.no_grad()
def extract_resnet_features(extractor, paths, labels, transform, batch_size=64):
    """Extracts 512-D ResNet-18 features from disk images."""
    ds = RawDiskImageDataset(paths, labels, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats_list = []
    lbls_list = []
    t0 = time.time()
    for b_idx, (imgs, lbls) in enumerate(loader):
        imgs = imgs.to(device)
        feats = extractor(imgs).cpu()
        feats_list.append(feats)
        lbls_list.append(lbls)
        if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(loader):
            done_imgs = min(len(paths), (b_idx + 1) * batch_size)
            rate = done_imgs / max(0.1, time.time() - t0)
            print(f"    Processed {done_imgs}/{len(paths)} images ({rate:.1f} img/s)...", flush=True)
    return torch.cat(feats_list, dim=0), torch.cat(lbls_list, dim=0)

def compute_metrics(y_true, y_pred, num_classes, terminal_minority_idx):
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    per_class_recalls = []
    for c in range(num_classes):
        denom = np.sum(cm[c, :])
        rec_c = (cm[c, c] / denom) if denom > 0 else 0.0
        per_class_recalls.append(rec_c)

    acsa = np.mean(per_class_recalls) * 100.0
    gmean = float(np.prod(per_class_recalls) ** (1.0 / num_classes)) * 100.0
    terminal_rec = per_class_recalls[terminal_minority_idx] * 100.0

    return acc, macro_f1, gmean, acsa, terminal_rec, per_class_recalls

def plot_dataset_downstream_bar(df_res, cfg_name, save_path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    methods = df_res["Method"].tolist()
    acsa = df_res["ACSA (%)"].tolist()
    gmean = df_res["G-Mean (%)"].tolist()

    x = np.arange(len(methods))
    width = 0.35

    ax.bar(x - width/2, acsa, width, label="ACSA (%)", color="#1f77b4", alpha=0.85)
    ax.bar(x + width/2, gmean, width, label="G-Mean (%)", color="#2ca02c", alpha=0.85)

    ax.set_title(f"Image-Level ResNet-18 Benchmark: {cfg_name}\n(Trained on Decoded Images, Tested on Untouched Test Images)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    short_labels = [m.replace("Baseline (Imbalanced Real Only)", "Baseline")
                     .replace("Method 1 (Euclidean SMOTE)", "M1: Euc")
                     .replace("Method 2 (Cosine SMOTE)", "M2: Cos")
                     .replace("Method 3 (Orthogonal Deviation)", "M3: Ortho")
                     .replace("Method 4 (Blended Synthesis)", "M4: Blend")
                     .replace("DeepSMOTE (Original 1:1)", "DeepSMOTE")
                     .replace("Faithful RAE (Original)", "RAE") for m in methods]
    ax.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    min_val = min(min(acsa), min(gmean))
    ax.set_ylim(max(0.0, min_val - 5.0), 102)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved image-level downstream bar chart: {save_path}", flush=True)

def run_image_level_benchmark_for_dataset(cfg):
    print("=" * 80, flush=True)
    print(f"RAW IMAGE-LEVEL RESNET-18 BENCHMARK: {cfg['name'].upper()} (Device: {device})", flush=True)
    print("=" * 80, flush=True)

    ds_root = os.path.join(EXP20_DIR, cfg["folder"])
    data_dir = os.path.join(ds_root, "data")
    res_dir = os.path.join(ds_root, "results")
    plots_dir = os.path.join(ds_root, "plots")
    down_plot_dir = os.path.join(plots_dir, "downstream_benchmarks")

    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(down_plot_dir, exist_ok=True)

    res_csv = os.path.join(res_dir, "exp20_image_level_resnet18_benchmark_summary.csv")
    rec_csv = os.path.join(res_dir, "exp20_image_level_per_class_recalls.csv")
    bar_path = os.path.join(down_plot_dir, "exp20_image_level_resnet18_performance.png")

    # Force fresh evaluation on the newly generated zero-ghosting images
    print(f"  Performing fresh image-level evaluation for {cfg['name']}...", flush=True)

    # Load real train & test manifests
    df_train_real = pd.read_csv(os.path.join(data_dir, "train_manifest.csv"))
    df_test_real = pd.read_csv(os.path.join(data_dir, "test_manifest.csv"))

    real_train_paths = df_train_real["filepath"].tolist()
    real_train_labels = df_train_real["class_id"].tolist()

    test_paths = df_test_real["filepath"].tolist()
    test_labels = df_test_real["class_id"].tolist()

    num_classes = len(cfg["classes"])
    term_min = cfg["terminal_minority"]

    # Initialize Feature Extractor
    print("Initializing Pretrained ResNet-18 Backbone...", flush=True)
    extractor = ResNetFeatureExtractor().to(device)
    extractor.eval()

    # Pre-extract Test Features (Extracted ONCE from disk images)
    print(f"\nExtracting test set features ({len(test_paths)} images)...", flush=True)
    test_feats, test_labels_t = extract_resnet_features(extractor, test_paths, test_labels, eval_transform, batch_size=64)

    # Pre-extract Real Training Set Features (Extracted ONCE from disk images)
    print(f"\nExtracting real training set features ({len(real_train_paths)} images)...", flush=True)
    real_train_feats, real_train_labels_t = extract_resnet_features(extractor, real_train_paths, real_train_labels, eval_transform, batch_size=64)

    # Pre-extract Synthetic Features for each condition (Extracted ONCE per method)
    synth_feature_cache = {}
    for cond_key, cond_name in METHOD_CONDITIONS:
        if cond_key == "baseline":
            continue
        syn_manifest_path = os.path.join(data_dir, f"{cond_key}_synthetic_manifest.csv")
        if os.path.exists(syn_manifest_path):
            df_syn = pd.read_csv(syn_manifest_path)
            syn_p = df_syn["filepath"].tolist()
            syn_l = df_syn["class_id"].tolist()
            print(f"\nExtracting synthetic features for {cond_name} ({len(syn_p)} images)...", flush=True)
            s_feats, s_lbls = extract_resnet_features(extractor, syn_p, syn_l, eval_transform, batch_size=64)
            synth_feature_cache[cond_key] = (s_feats, s_lbls)
        else:
            print(f"  [Warning] Missing {syn_manifest_path}", flush=True)

    results_table = []
    per_class_table = []

    print("\n" + "=" * 80, flush=True)
    print(f"TRAINING RESNET-18 LINEAR CLASSIFIERS ON EXTRACTED IMAGE FEATURES: {cfg['name']}", flush=True)
    print("=" * 80, flush=True)

    for cond_key, cond_name in METHOD_CONDITIONS:
        if cond_key == "baseline":
            train_feats = real_train_feats
            train_labels = real_train_labels_t
            syn_count = 0
        else:
            if cond_key in synth_feature_cache:
                s_feats, s_lbls = synth_feature_cache[cond_key]
                train_feats = torch.cat([real_train_feats, s_feats], dim=0)
                train_labels = torch.cat([real_train_labels_t, s_lbls], dim=0)
                syn_count = len(s_feats)
            else:
                train_feats = real_train_feats
                train_labels = real_train_labels_t
                syn_count = 0

        train_ds = TensorDataset(train_feats, train_labels)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)

        # Train linear probe head with seed 42
        torch.manual_seed(42)
        head_model = LinearProbe(512, num_classes).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(head_model.parameters(), lr=5e-3, weight_decay=1e-4)

        t0 = time.time()
        for epoch in range(cfg["epochs"]):
            head_model.train()
            for b_feats, b_lbls in train_loader:
                b_feats, b_lbls = b_feats.to(device), b_lbls.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = head_model(b_feats)
                loss = criterion(out, b_lbls)
                loss.backward()
                optimizer.step()

        train_time = time.time() - t0

        # Evaluate on untouched test features
        head_model.eval()
        with torch.no_grad():
            test_out = head_model(test_feats.to(device))
            all_preds = torch.argmax(test_out, dim=1).cpu().numpy()
            all_targets = test_labels_t.numpy()

        acc, macro_f1, gmean, acsa, term_rec, recalls = compute_metrics(all_targets, all_preds, num_classes, term_min)

        results_table.append({
            "Dataset": cfg["name"],
            "Method": cond_name,
            "Total Images Trained": len(train_feats),
            "Synthetic Decoded Images": syn_count,
            "Accuracy (%)": round(acc, 2),
            "Macro-F1": round(macro_f1, 4),
            "G-Mean (%)": round(gmean, 2),
            "ACSA (%)": round(acsa, 2),
            f"Minority (Class {term_min}) Recall (%)": round(term_rec, 2),
            "Training Time (s)": round(train_time, 2)
        })

        rec_entry = {"Dataset": cfg["name"], "Method": cond_name}
        for c in range(num_classes):
            rec_entry[f"Class_{c}_Recall(%)"] = round(recalls[c] * 100.0, 2)
        per_class_table.append(rec_entry)

        print(f"  {cond_name:32s} | Acc: {acc:5.2f}% | F1: {macro_f1:.4f} | G-Mean: {gmean:5.2f}% | ACSA: {acsa:5.2f}% | MinRecall: {term_rec:5.2f}% ({train_time:.2f}s)", flush=True)

    df_res = pd.DataFrame(results_table)
    df_rec = pd.DataFrame(per_class_table)

    df_res.to_csv(res_csv, index=False)
    df_rec.to_csv(rec_csv, index=False)

    print(f"\n[DONE] Saved image-level ResNet-18 results to: {res_csv}", flush=True)
    plot_dataset_downstream_bar(df_res, cfg["name"], bar_path)

    return df_res

if __name__ == "__main__":
    all_dfs = []
    for cfg in DATASET_CONFIGS:
        df = run_image_level_benchmark_for_dataset(cfg)
        all_dfs.append(df)

    master_df = pd.concat(all_dfs, ignore_index=True)
    master_csv = os.path.join(EXP20_DIR, "unified_summary", "master_image_level_resnet18_benchmark.csv")
    master_df.to_csv(master_csv, index=False)
    print(f"\n[MASTER] Consolidated image-level benchmark saved to: {master_csv}", flush=True)
