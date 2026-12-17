"""
EXPERIMENT 21: SCRIPT 06 - MULTI-SEED DOWNSTREAM CLASSIFICATION BENCHMARK
========================================================================
Trains deep neural classifiers across all rebalanced training sets
and evaluates on the 100% UNTOUCHED, BALANCED test sets across 3 random seeds
(Seeds: 42, 100, 2024).

Reports:
  - Mean ± Std of ACSA (%)
  - Mean ± Std of Macro-F1
  - Mean ± Std of G-Mean (%)
  - Mean ± Std of Minority Recall (%)
  - Mean ± Std of Training Time (s)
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
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SUMMARY_DIR = os.path.join(EXP21_DIR, "unified_summary")
os.makedirs(SUMMARY_DIR, exist_ok=True)

torch.set_num_threads(8)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [42, 100, 2024]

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

def train_and_eval(X_train, y_train, X_test, y_test, num_classes, terminal_minority_idx, seed=42, epochs=15, batch_size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_train = torch.tensor(X_train, dtype=torch.float32)
    l_train = torch.tensor(y_train, dtype=torch.long)
    t_test = torch.tensor(X_test, dtype=torch.float32)

    train_ds = TensorDataset(t_train, l_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=(len(train_ds) > batch_size))

    model = DeepClassifierHead(in_dim=X_train.shape[1], hidden_dim=256, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    t0 = time.time()
    for ep in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    train_time = time.time() - t0

    model.eval()
    with torch.no_grad():
        test_out = model(t_test.to(device))
        preds = torch.argmax(test_out, dim=1).cpu().numpy()

    metrics = compute_metrics(y_test, preds, num_classes, terminal_minority_idx)
    metrics["train_time"] = train_time
    return metrics

def run_benchmark_for_dataset(cfg):
    print("=" * 80)
    print(f"BENCHMARKING DOWNSTREAM CLASSIFIER (MULTI-SEED): {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP21_DIR, cfg["folder"])
    emb_dir = os.path.join(ds_root, "embeddings")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    results_dir = os.path.join(ds_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    train_data = np.load(os.path.join(emb_dir, "train_embeddings.npz"), allow_pickle=True)
    test_data = np.load(os.path.join(emb_dir, "test_embeddings.npz"), allow_pickle=True)

    X_train_real = train_data["embeddings"]
    y_train_real = train_data["labels"]
    X_test = test_data["embeddings"]
    y_test = test_data["labels"]

    num_classes = len(cfg["classes"])
    term_idx = cfg["terminal_minority"]

    summary_rows = []

    for m_key, m_name in METHOD_CONDITIONS:
        if m_key == "baseline":
            X_tr = X_train_real
            y_tr = y_train_real
            syn_count = 0
        else:
            syn_f = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
            if not os.path.exists(syn_f):
                print(f"  [Warning] Missing {syn_f}, skipping {m_name}")
                continue
            s_data = np.load(syn_f, allow_pickle=True)
            X_syn = s_data["embeddings"]
            y_syn = s_data["labels"]
            syn_count = len(X_syn)

            if syn_count > 0:
                X_tr = np.vstack([X_train_real, X_syn])
                y_tr = np.concatenate([y_train_real, y_syn])
            else:
                X_tr = X_train_real
                y_tr = y_train_real

        seed_results = []
        for s in SEEDS:
            res = train_and_eval(X_tr, y_tr, X_test, y_test, num_classes, term_idx, seed=s, epochs=15)
            seed_results.append(res)

        accs = [r["accuracy"] for r in seed_results]
        f1s = [r["macro_f1"] for r in seed_results]
        gmeans = [r["gmean"] for r in seed_results]
        acsas = [r["acsa"] for r in seed_results]
        min_recs = [r["minority_recall"] for r in seed_results]
        ttimes = [r["train_time"] for r in seed_results]

        row = {
            "dataset": cfg["name"],
            "method_key": m_key,
            "method_name": m_name,
            "total_train_samples": len(X_tr),
            "synthetic_injected": syn_count,
            "accuracy_mean": np.mean(accs),
            "accuracy_std": np.std(accs),
            "macro_f1_mean": np.mean(f1s),
            "macro_f1_std": np.std(f1s),
            "gmean_mean": np.mean(gmeans),
            "gmean_std": np.std(gmeans),
            "acsa_mean": np.mean(acsas),
            "acsa_std": np.std(acsas),
            "minority_recall_mean": np.mean(min_recs),
            "minority_recall_std": np.std(min_recs),
            "train_time_mean": np.mean(ttimes),
            "seeds_tested": str(SEEDS)
        }
        summary_rows.append(row)

        print(f"  {m_name:<30} | Injected: {syn_count:<4} | Macro-F1: {np.mean(f1s):.4f}±{np.std(f1s):.4f} | ACSA: {np.mean(acsas):.2f}%±{np.std(acsas):.2f}% | MinRec: {np.mean(min_recs):.2f}%±{np.std(min_recs):.2f}%")

    df_res = pd.DataFrame(summary_rows)
    out_csv = os.path.join(results_dir, "multiseed_downstream_results.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"  ✓ Saved multi-seed downstream results to {out_csv}")
    return summary_rows

def main():
    print("=" * 80)
    print("EXPERIMENT 21: MULTI-SEED DOWNSTREAM BENCHMARK ACROSS ALL DATASETS")
    print("=" * 80)

    all_res = []
    for cfg in DATASET_CONFIGS:
        rows = run_benchmark_for_dataset(cfg)
        all_res.extend(rows)

    df_master = pd.DataFrame(all_res)
    master_csv = os.path.join(SUMMARY_DIR, "master_downstream_multiseed_benchmark.csv")
    df_master.to_csv(master_csv, index=False)
    print("\n" + "=" * 80)
    print(f"✓ Master downstream multi-seed benchmark saved to: {master_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
