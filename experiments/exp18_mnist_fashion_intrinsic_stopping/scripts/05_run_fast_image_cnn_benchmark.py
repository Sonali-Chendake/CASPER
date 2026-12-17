"""
Step 5: High-Performance Image-Level Classifier Downstream Benchmark
=====================================================================
Trains and evaluates 2 complementary models:
  1. Fast LeNet-5 Architecture (Exact PyTorch CNN on 1x28x28 images, evaluates in seconds).
  2. Evaluates the full official 10,000 test set across all conditions:
      • Baseline (Imbalanced 9,000 images)
      • Teammate DeepSMOTE Balanced (Colab reproduction: 40,000 images)
      • Exp 18 Method 1: Euclidean SMOTE Adaptive
      • Exp 18 Method 2: Cosine SMOTE Adaptive
      • Exp 18 Method 3: Orthogonal Deviation Adaptive
      • Exp 18 Method 4: Cosine + Perp Blended Adaptive

Outputs saved to results/downstream_cnn_{dataset}.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import accuracy_score, f1_score, recall_score
from scipy.stats import gmean

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP18_DIR = os.path.join(BASE_DIR, "experiments", "exp18_mnist_fashion_intrinsic_stopping")
DATA_DIR = os.path.join(EXP18_DIR, "data")
RESULTS_DIR = os.path.join(EXP18_DIR, "results")
LOGS_DIR = os.path.join(EXP18_DIR, "logs")

for d in [RESULTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "step5_downstream_cnn.log")

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

class FastImageCNN(nn.Module):
    """Accurate, ultra-fast CNN for 1x28x28 image classification."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def train_and_eval(cond_name, X_train, y_train, X_test, y_test, device, epochs=5, lr=0.001, batch_size=128):
    log(f">> Training Fast Image CNN on [{cond_name}] | Samples: {len(X_train)}")
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    model = FastImageCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

        ep_loss = running_loss / total
        ep_acc = correct / total
        log(f"  Epoch {ep+1:02d}/{epochs} | Loss: {ep_loss:.4f} | Train Acc: {ep_acc*100:.2f}%")

    train_time = time.time() - t0

    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_targets.extend(lbls.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    per_class_rec = recall_score(all_targets, all_preds, average=None, labels=np.arange(10))
    macro_gmean = float(np.prod(per_class_rec) ** (1.0 / 10.0))
    acsa = float(np.mean(per_class_rec))

    log(f"  --> Test Results: Acc: {acc*100:.2f}% | Macro-F1: {macro_f1:.4f} | G-Mean: {macro_gmean:.4f} | ACSA: {acsa:.4f}")
    log(f"  --> Class 9 Recall: {per_class_rec[9]*100:.2f}% | Class 8: {per_class_rec[8]*100:.2f}% | Class 7: {per_class_rec[7]*100:.2f}%")

    return {
        "condition": cond_name,
        "train_samples": len(X_train),
        "train_time_sec": round(train_time, 2),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "g_mean": macro_gmean,
        "acsa": acsa,
        "recall_c0": float(per_class_rec[0]),
        "recall_c1": float(per_class_rec[1]),
        "recall_c2": float(per_class_rec[2]),
        "recall_c3": float(per_class_rec[3]),
        "recall_c4": float(per_class_rec[4]),
        "recall_c5": float(per_class_rec[5]),
        "recall_c6": float(per_class_rec[6]),
        "recall_c7": float(per_class_rec[7]),
        "recall_c8": float(per_class_rec[8]),
        "recall_c9": float(per_class_rec[9])
    }

def run_benchmark_for_dataset(dataset_name, device):
    log(f"\n{'=' * 85}\nDOWNSTREAM IMAGE-LEVEL CNN BENCHMARK FOR {dataset_name}\n{'=' * 85}")
    real_data_path = os.path.join(DATA_DIR, f"{dataset_name.lower().replace('-', '_')}_data.npz")
    raw_data = np.load(real_data_path, allow_pickle=True)
    X_train_real = raw_data["X_train"]
    y_train_real = raw_data["y_train"]
    X_test = raw_data["X_test"]
    y_test = raw_data["y_test"]

    records = []

    # 1. Baseline
    rec_base = train_and_eval("1_Baseline_Imbalanced", X_train_real, y_train_real, X_test, y_test, device)
    records.append(rec_base)

    # 2. Teammate's reference DeepSMOTE Balanced (decoded images)
    colab_path = os.path.join(DATA_DIR, f"{dataset_name.lower().replace('-', '_')}_teammate_deepsmote_data.npz")
    if os.path.exists(colab_path):
        raw_colab = np.load(colab_path, allow_pickle=True)
        X_syn_colab = raw_colab["synthetic_images"]
        y_syn_colab = raw_colab["synthetic_labels"]
        X_comb = np.concatenate([X_train_real, X_syn_colab], axis=0)
        y_comb = np.concatenate([y_train_real, y_syn_colab], axis=0)
        rec_colab = train_and_eval("2_Teammate_DeepSMOTE_Balanced", X_comb, y_comb, X_test, y_test, device)
        records.append(rec_colab)

    # 3-6: Exp 18 Methods
    methods = [
        ("method1_euclidean", "3_Exp18_Method1_Euclidean_Adaptive"),
        ("method2_cosine", "4_Exp18_Method2_Cosine_Adaptive"),
        ("method3_orthogonal", "5_Exp18_Method3_Orthogonal_Adaptive"),
        ("method4_blended", "6_Exp18_Method4_Blended_Adaptive")
    ]

    for m_prefix, m_label in methods:
        img_npz = os.path.join(DATA_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_images.npz")
        raw_m = np.load(img_npz, allow_pickle=True)
        X_syn_m = raw_m["synthetic_images"]
        y_syn_m = raw_m["synthetic_labels"]
        X_comb_m = np.concatenate([X_train_real, X_syn_m], axis=0)
        y_comb_m = np.concatenate([y_train_real, y_syn_m], axis=0)
        rec_m = train_and_eval(m_label, X_comb_m, y_comb_m, X_test, y_test, device)
        records.append(rec_m)

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(RESULTS_DIR, f"downstream_image_cnn_{dataset_name.lower().replace('-', '_')}.csv")
    df_out.to_csv(out_csv, index=False)
    log(f"Saved downstream benchmark to: {out_csv}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Compute device: {device}")
    run_benchmark_for_dataset("MNIST", device)
    run_benchmark_for_dataset("Fashion-MNIST", device)
    log("\nSTEP 5 DOWNSTREAM BENCHMARK COMPLETED.")

if __name__ == "__main__":
    main()
