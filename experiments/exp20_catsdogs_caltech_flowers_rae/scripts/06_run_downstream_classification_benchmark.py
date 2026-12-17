"""
EXPERIMENT 20: SCRIPT 06 - DOWNSTREAM CLASSIFICATION BENCHMARK
==============================================================
Trains deep neural classifiers across all rebalanced training sets
and evaluates on the 100% UNTOUCHED, BALANCED test sets for each dataset.

Conditions evaluated per dataset:
  1. Baseline (Imbalanced Real Only)
  2. Method 1 (Euclidean SMOTE)
  3. Method 2 (Cosine SMOTE)
  4. Method 3 (Orthogonal Deviation)
  5. Method 4 (Blended Synthesis)
  6. Original DeepSMOTE (1:1 Parity)
  7. Original Faithful RAE

Calculates:
  - Overall Test Accuracy (%)
  - Macro F1-Score
  - Geometric Mean (G-Mean)
  - Average Class-Specific Accuracy (ACSA)
  - Minority Class Recall (%)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")

DATASET_CONFIGS = [
    {
        "folder": "dataset_kaggle_cats_dogs",
        "name": "Kaggle Cats & Dogs",
        "majority_class": 0,
        "classes": [0, 1],
        "terminal_minority": 1
    },
    {
        "folder": "dataset_caltech101",
        "name": "Caltech-101",
        "majority_class": 0,
        "classes": [0, 1, 2],
        "terminal_minority": 2
    },
    {
        "folder": "dataset_oxford_flowers17",
        "name": "Oxford Flowers 17",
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

class DeepClassifierHead(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=256, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.net(x)

def compute_metrics(y_true, y_pred, num_classes, terminal_minority_idx):
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    
    # Per-class recalls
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

def evaluate_downstream_for_dataset(cfg):
    print("=" * 80)
    print(f"DOWNSTREAM CLASSIFICATION BENCHMARK: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP20_DIR, cfg["folder"])
    emb_dir = os.path.join(ds_root, "embeddings")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    res_dir = os.path.join(ds_root, "results")
    models_dir = os.path.join(ds_root, "models")

    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Load real training and testing embeddings
    train_data = np.load(os.path.join(emb_dir, "train_embeddings.npz"), allow_pickle=True)
    test_data = np.load(os.path.join(emb_dir, "test_embeddings.npz"), allow_pickle=True)

    X_train_real = train_data["embeddings"]
    y_train_real = train_data["labels"]
    X_test = test_data["embeddings"]
    y_test = test_data["labels"]

    num_classes = len(cfg["classes"])
    term_min = cfg["terminal_minority"]

    print(f"Dataset: {cfg['name']} | Num Classes: {num_classes} | Untouched Test Samples: {len(y_test)}")

    results_table = []
    per_class_table = []

    for cond_key, cond_name in METHOD_CONDITIONS:
        torch.manual_seed(42)
        np.random.seed(42)

        if cond_key == "baseline":
            X_curr_train = X_train_real
            y_curr_train = y_train_real
            syn_count = 0
        else:
            syn_path = os.path.join(gen_dir, f"{cond_key}_synthetic_embeddings.npz")
            if not os.path.exists(syn_path):
                print(f"  [Warning] Missing {syn_path}, skipping...")
                continue
            syn_data = np.load(syn_path, allow_pickle=True)
            X_syn = syn_data["embeddings"]
            y_syn = syn_data["labels"]
            syn_count = len(X_syn)

            X_curr_train = np.concatenate([X_train_real, X_syn], axis=0)
            y_curr_train = np.concatenate([y_train_real, y_syn], axis=0)

        # PyTorch Training Setup
        train_ds = TensorDataset(torch.from_numpy(X_curr_train).float(), torch.from_numpy(y_curr_train).long())
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

        model = DeepClassifierHead(in_dim=X_train_real.shape[1], hidden_dim=256, num_classes=num_classes)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        # Train for 20 epochs
        model.train()
        for epoch in range(20):
            for bx, by in train_loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        # Evaluate on untouched test set
        model.eval()
        with torch.no_grad():
            test_x = torch.from_numpy(X_test).float()
            logits = model(test_x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

        acc, macro_f1, gmean, acsa, term_rec, recalls = compute_metrics(y_test, preds, num_classes, term_min)

        results_table.append({
            "Dataset": cfg["name"],
            "Method": cond_name,
            "Total Training Samples": len(y_curr_train),
            "Synthetic Injected": syn_count,
            "Accuracy (%)": round(acc, 2),
            "Macro-F1": round(macro_f1, 4),
            "G-Mean (%)": round(gmean, 2),
            "ACSA (%)": round(acsa, 2),
            f"Minority (Class {term_min}) Recall (%)": round(term_rec, 2)
        })

        rec_entry = {"Dataset": cfg["name"], "Method": cond_name}
        for c in range(num_classes):
            rec_entry[f"Class_{c}_Recall(%)"] = round(recalls[c] * 100.0, 2)
        per_class_table.append(rec_entry)

        print(f"  {cond_name:32s} | Acc: {acc:5.2f}% | F1: {macro_f1:.4f} | G-Mean: {gmean:5.2f}% | ACSA: {acsa:5.2f}% | MinRecall: {term_rec:5.2f}%")

    df_res = pd.DataFrame(results_table)
    df_rec = pd.DataFrame(per_class_table)

    res_csv = os.path.join(res_dir, "exp20_downstream_benchmark_summary.csv")
    rec_csv = os.path.join(res_dir, "exp20_per_class_recalls.csv")

    df_res.to_csv(res_csv, index=False)
    df_rec.to_csv(rec_csv, index=False)

    print(f"\n[DONE] Saved downstream evaluation summary to: {res_csv}")
    return df_res

if __name__ == "__main__":
    all_dfs = []
    for cfg in DATASET_CONFIGS:
        df = evaluate_downstream_for_dataset(cfg)
        all_dfs.append(df)

    master_df = pd.concat(all_dfs, ignore_index=True)
    master_csv = os.path.join(EXP20_DIR, "unified_summary", "master_downstream_benchmark_all_datasets.csv")
    master_df.to_csv(master_csv, index=False)
    print(f"\n[MASTER] Consolidated downstream benchmark saved to: {master_csv}")
