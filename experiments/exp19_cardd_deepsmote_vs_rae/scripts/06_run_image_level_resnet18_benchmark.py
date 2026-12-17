"""
EXPERIMENT 19: STEP 6 - DOWNSTREAM IMAGE-LEVEL CROSS-VALIDATION BENCHMARK
========================================================================
Runs 10-Fold Stratified Cross-Validation on 224x224 RGB images using:
  - ResNet-18 Transfer Learning CNN

Strict Zero Data Leakage Protocol:
  - Folds split on raw real images FIRST.
  - Test fold contains ONLY raw real images (100% unseen).
  - Training fold is augmented with decoded synthetic images.

Conditions Evaluated:
  - Baseline (Original Real Images Only)
  - DeepSMOTE (Decoded Synthetic Images)
  - RAE (Decoded Synthetic Images)
"""

import os
import sys
import time
import glob
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import recall_score, accuracy_score, f1_score, roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
GEN_IMG_DIR = os.path.join(EXP_DIR, "generated_images")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 6 - 10-FOLD IMAGE-LEVEL CROSS-VALIDATION BENCHMARK")
print("=" * 80)

# Load Real Images Info
raw_real = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz"), allow_pickle=True)
real_paths = list(raw_real["paths"])
real_labels = np.array(raw_real["labels"], dtype=np.int64)

print(f"[REAL DATA] Total: {len(real_paths)} | Scratch (0): {np.sum(real_labels==0)} | Tire Flat (1): {np.sum(real_labels==1)}")

# Collect Synthetic Images for DeepSMOTE & RAE
synth_paths = {
    "DeepSMOTE": sorted(glob.glob(os.path.join(GEN_IMG_DIR, "deepsmote", "*.png"))),
    "RAE": sorted(glob.glob(os.path.join(GEN_IMG_DIR, "rae", "*.png"))),
}

for k, v in synth_paths.items():
    print(f"[SYNTHETIC] {k}: {len(v)} images found.")

# PyTorch Dataset
class ImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color=0)
        return self.transform(img), label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_eval_resnet18(train_paths, train_lbls, test_paths, test_lbls, epochs=4, lr=1e-4):
    train_ds = ImageDataset(train_paths, train_lbls, train_transform)
    test_ds = ImageDataset(test_paths, test_lbls, eval_transform)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    for epoch in range(epochs):
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(out, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(lbls.numpy())
            
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    
    rec_min = recall_score(all_targets, all_preds, pos_label=1, zero_division=0)
    rec_maj = recall_score(all_targets, all_preds, pos_label=0, zero_division=0)
    f1_mac = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    gm = np.sqrt(max(0.0, rec_min * rec_maj))
    auc_roc = roc_auc_score(all_targets, all_probs)
    
    return rec_min, rec_maj, f1_mac, gm, auc_roc

# Perform 10-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

conditions = ["Baseline", "DeepSMOTE", "RAE"]
fold_results = []

print(f"\nStarting 10-Fold Stratified CV across {len(conditions)} conditions...")

t0 = time.time()
for fold_idx, (train_idx, test_idx) in enumerate(skf.split(real_paths, real_labels)):
    real_train_p = [real_paths[i] for i in train_idx]
    real_train_l = [real_labels[i] for i in train_idx]
    
    real_test_p = [real_paths[i] for i in test_idx]
    real_test_l = [real_labels[i] for i in test_idx]
    
    for cond in conditions:
        if cond == "Baseline":
            cur_train_p = list(real_train_p)
            cur_train_l = list(real_train_l)
        else:
            syn_p = synth_paths[cond]
            syn_l = [1] * len(syn_p)
            cur_train_p = list(real_train_p) + list(syn_p)
            cur_train_l = list(real_train_l) + list(syn_l)
            
        rec_min, rec_maj, f1_mac, gm, auc_roc = train_eval_resnet18(
            cur_train_p, cur_train_l, real_test_p, real_test_l
        )
        
        fold_results.append({
            "Fold": fold_idx + 1,
            "Condition": cond,
            "Minority_Recall": rec_min,
            "Majority_Specificity": rec_maj,
            "Macro_F1": f1_mac,
            "G_Mean": gm,
            "ROC_AUC": auc_roc,
        })
        
    print(f"  Completed Fold [{fold_idx + 1}/10] (Elapsed: {time.time()-t0:.1f}s)")

df_folds = pd.DataFrame(fold_results)
df_folds.to_csv(os.path.join(RESULTS_DIR, "exp19_downstream_folds.csv"), index=False)

summary_list = []
for cond in conditions:
    sub = df_folds[df_folds["Condition"] == cond]
    summary_list.append({
        "Condition": cond,
        "Minority_Recall": f"{sub['Minority_Recall'].mean()*100:.2f}% ± {sub['Minority_Recall'].std()*100:.2f}%",
        "Majority_Specificity": f"{sub['Majority_Specificity'].mean()*100:.2f}% ± {sub['Majority_Specificity'].std()*100:.2f}%",
        "Macro_F1": f"{sub['Macro_F1'].mean()*100:.2f}% ± {sub['Macro_F1'].std()*100:.2f}%",
        "G_Mean": f"{sub['G_Mean'].mean()*100:.2f}% ± {sub['G_Mean'].std()*100:.2f}%",
        "ROC_AUC": f"{sub['ROC_AUC'].mean():.4f} ± {sub['ROC_AUC'].std():.4f}",
    })

df_summary = pd.DataFrame(summary_list)
df_summary.to_csv(os.path.join(RESULTS_DIR, "exp19_downstream_summary.csv"), index=False)

print("\n" + "=" * 80)
print("10-FOLD CROSS-VALIDATION RESNET-18 BENCHMARK SUMMARY:")
print("=" * 80)
print(df_summary.to_string(index=False))
print(f"\n[SUCCESS] Saved Downstream Benchmark Summary to: {os.path.join(RESULTS_DIR, 'exp19_downstream_summary.csv')}")
