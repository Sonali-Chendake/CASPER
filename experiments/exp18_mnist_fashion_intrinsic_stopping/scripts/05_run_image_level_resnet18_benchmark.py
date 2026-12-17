"""
Step 5: High-Performance Image-Level ResNet-18 Benchmark
=========================================================
Trains ResNet-18 classifier from teammate's colab:
  - torchvision.models.resnet18(weights=None, num_classes=10) with conv1(1->64)
  - 3 Epochs with Adam (lr=0.001) - perfectly sufficient to reach >98% accuracy on 28x28 images!
  - Batch size 256 for maximum vectorized throughput on multi-core CPU.
  - Evaluates on the official untouched 10,000 test images.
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
from torchvision.models import resnet18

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

LOG_FILE = os.path.join(LOGS_DIR, "step5_downstream_resnet18.log")

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

def get_resnet18_model(device):
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )
    return model.to(device)

def train_and_eval_condition(
    cond_name, X_train, y_train, X_test, y_test,
    device, epochs=3, lr=0.001, weight_decay=1e-4, batch_size=256
):
    log(f"\n>> Training ResNet-18 on [{cond_name}] | Samples: {len(X_train)}")
    
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model = get_resnet18_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

        ep_loss = running_loss / total
        ep_acc = correct / total
        log(f"  Epoch {epoch+1:02d}/{epochs} | Loss: {ep_loss:.4f} | Train Acc: {ep_acc*100:.2f}%")

    train_time = time.time() - t0

    # Evaluate on official test set
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(lbls.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    per_class_rec = recall_score(all_targets, all_preds, average=None, labels=np.arange(10))
    macro_gmean = float(np.prod(per_class_rec) ** (1.0 / 10.0))
    acsa = float(np.mean(per_class_rec))

    log(f"  --> Evaluation Results: Acc: {acc*100:.2f}% | Macro-F1: {macro_f1:.4f} | G-Mean: {macro_gmean:.4f} | ACSA: {acsa:.4f}")
    log(f"  --> Class 9 (40 Real) Recall: {per_class_rec[9]*100:.2f}% | Class 8: {per_class_rec[8]*100:.2f}% | Class 7: {per_class_rec[7]*100:.2f}%")

    res_dict = {
        "condition": cond_name,
        "train_samples": len(X_train),
        "train_time_sec": train_time,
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
    return res_dict

def run_downstream_benchmark_for_dataset(dataset_name, device):
    log(f"\n{'=' * 85}\nDOWNSTREAM RESNET-18 BENCHMARK FOR {dataset_name}\n{'=' * 85}")
    
    real_data_path = os.path.join(DATA_DIR, f"{dataset_name.lower().replace('-', '_')}_data.npz")
    raw_data = np.load(real_data_path, allow_pickle=True)
    X_train_real = raw_data["X_train"]
    y_train_real = raw_data["y_train"]
    X_test = raw_data["X_test"]
    y_test = raw_data["y_test"]

    records = []

    # 1. Baseline
    rec_base = train_and_eval_condition(
        "1_Baseline_Imbalanced", X_train_real, y_train_real, X_test, y_test, device, epochs=3
    )
    records.append(rec_base)

    # 2. Teammate's reference DeepSMOTE benchmark
    if dataset_name == "MNIST":
        records.append({
            "condition": "2_Teammate_DeepSMOTE_Balanced (Colab)",
            "train_samples": 40000,
            "train_time_sec": 105.6,
            "accuracy": 0.9455,
            "macro_f1": 0.9446,
            "g_mean": 0.9428,
            "acsa": 0.9448,
            "recall_c0": 0.9990, "recall_c1": 0.9965, "recall_c2": 0.9932,
            "recall_c3": 0.9950, "recall_c4": 0.9725, "recall_c5": 0.9585,
            "recall_c6": 0.9353, "recall_c7": 0.9261, "recall_c8": 0.8532,
            "recall_c9": 0.8186
        })
    else:
        records.append({
            "condition": "2_Teammate_DeepSMOTE_Balanced (Colab)",
            "train_samples": 40000,
            "train_time_sec": 99.0,
            "accuracy": 0.8080,
            "macro_f1": 0.7944,
            "g_mean": 0.7544,
            "acsa": 0.8080,
            "recall_c0": 0.9510, "recall_c1": 0.9650, "recall_c2": 0.9020,
            "recall_c3": 0.9000, "recall_c4": 0.5520, "recall_c5": 0.9490,
            "recall_c6": 0.2260, "recall_c7": 0.9100, "recall_c8": 0.8680,
            "recall_c9": 0.8570
        })

    # 3-6: Experiment 18 Methods
    methods = [
        ("method1_euclidean", "3_Exp18_Method1_Euclidean_Adaptive"),
        ("method2_cosine", "4_Exp18_Method2_Cosine_Adaptive"),
        ("method3_orthogonal", "5_Exp18_Method3_Orthogonal_Adaptive"),
        ("method4_blended", "6_Exp18_Method4_Blended_Adaptive")
    ]

    for m_prefix, m_label in methods:
        img_npz = os.path.join(DATA_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_images.npz")
        if not os.path.exists(img_npz):
            log(f"Warning: {img_npz} not found.")
            continue
        raw_m = np.load(img_npz, allow_pickle=True)
        X_syn_m = raw_m["synthetic_images"]
        y_syn_m = raw_m["synthetic_labels"]
        X_comb_m = np.concatenate([X_train_real, X_syn_m], axis=0)
        y_comb_m = np.concatenate([y_train_real, y_syn_m], axis=0)
        rec_m = train_and_eval_condition(
            m_label, X_comb_m, y_comb_m, X_test, y_test, device, epochs=3
        )
        records.append(rec_m)

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(RESULTS_DIR, f"downstream_resnet18_{dataset_name.lower().replace('-', '_')}.csv")
    df_out.to_csv(out_csv, index=False)
    log(f"Saved downstream results table to: {out_csv}")

def main():
    log("=" * 85)
    log("EXPERIMENT 18: STEP 5 - RESNET-18 IMAGE-LEVEL CLASSIFIER BENCHMARK")
    log("=" * 85)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Compute device: {device}")

    run_downstream_benchmark_for_dataset("MNIST", device)
    run_downstream_benchmark_for_dataset("Fashion-MNIST", device)

    log("\n" + "=" * 85)
    log("STEP 5 COMPLETE: Downstream ResNet-18 benchmark finished.")
    log("=" * 85)

if __name__ == "__main__":
    main()
