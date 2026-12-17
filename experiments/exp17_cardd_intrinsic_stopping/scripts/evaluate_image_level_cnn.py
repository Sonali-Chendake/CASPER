"""
EXPERIMENT 17: IMAGE-LEVEL CNN DOWNSTREAM EVALUATION
====================================================
Evaluates the impact of photorealistic synthetic images on Image-Level CNN classification.
Runs 5-Fold Stratified Cross-Validation using Pre-trained ResNet-18 Transfer Learning.

Protocol:
  1. Test fold contains ONLY real unseen vehicle images (zero data leakage).
  2. Training fold is augmented with photorealistic synthetic vehicle images.
  3. Evaluates 5 conditions:
       - Baseline (Original Real Images Only)
       - Method 1: Euclidean SMOTE Generated Images
       - Method 2: Cosine SMOTE Generated Images
       - Method 3: Orthogonal Deviation Generated Images
       - Method 4: Cosine + Perp Blended Generated Images
  4. Metrics computed: Minority Recall, Majority Specificity, Macro-F1, G-Mean, ROC-AUC.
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
from sklearn.metrics import recall_score, accuracy_score, f1_score, roc_auc_score, average_precision_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
GEN_IMAGES_DIR = os.path.join(EXP_DIR, "generated_images")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots", "downstream_benchmarks")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load Original Real Image Paths and Labels
raw_orig = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_embeddings.npz"), allow_pickle=True)
real_paths = list(raw_orig["paths"])
real_labels = np.array(raw_orig["labels"], dtype=np.int64)

print(f"[DATA] Total Real Images: {len(real_paths)} | Majority (0): {np.sum(real_labels==0)} | Minority (1): {np.sum(real_labels==1)}")

# 2. Collect Synthetic Images for each of the 4 Methods
synthetic_dict = {
    "method1_euclidean": sorted(glob.glob(os.path.join(GEN_IMAGES_DIR, "method1_euclidean", "synthetic_*.png"))),
    "method2_cosine": sorted(glob.glob(os.path.join(GEN_IMAGES_DIR, "method2_cosine", "synthetic_*.png"))),
    "method3_perpendicular": sorted(glob.glob(os.path.join(GEN_IMAGES_DIR, "method3_perpendicular", "synthetic_*.png"))),
    "method4_blended": sorted(glob.glob(os.path.join(GEN_IMAGES_DIR, "method4_blended", "synthetic_*.png"))),
}

for k, v in synthetic_dict.items():
    print(f"[SYNTHETIC] {k}: {len(v)} images available.")

# 3. Setup Dataset and Transform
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

class CarImageDataset(Dataset):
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
        img_tensor = self.transform(img)
        return img_tensor, label

def extract_features_backbone(model_backbone, loader, device):
    """Extracts 512-D features from frozen ResNet-18 backbone for fast training."""
    model_backbone.eval()
    all_feats = []
    all_targets = []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            feats = model_backbone(imgs)
            all_feats.append(feats.cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_feats), np.concatenate(all_targets)

# 4. Initialize Pre-trained ResNet-18 Feature Extractor
device = torch.device("cpu")
print(f"\n[MODEL] Loading Pre-trained ResNet-18 on device: {device}...")
resnet18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
# Remove the classification head to get the 512-D pooling vector
resnet_feature_extractor = nn.Sequential(*list(resnet18.children())[:-1], nn.Flatten()).to(device)
resnet_feature_extractor.eval()

# Pre-extract real features to maximize CPU evaluation speed
print("[FEATURE EXTRACTION] Pre-extracting ResNet-18 features for all 575 real images...")
real_ds = CarImageDataset(real_paths, real_labels, eval_transform)
real_loader = DataLoader(real_ds, batch_size=32, shuffle=False)
X_real_feats, y_real_labels = extract_features_backbone(resnet_feature_extractor, real_loader, device)
print(f"[DONE] Real features shape: {X_real_feats.shape}")

# Pre-extract synthetic features for each method
X_syn_feats = {}
for m_key, m_paths in synthetic_dict.items():
    print(f"[FEATURE EXTRACTION] Extracting features for {m_key} ({len(m_paths)} images)...")
    syn_ds = CarImageDataset(m_paths, np.ones(len(m_paths), dtype=np.int64), eval_transform)
    syn_loader = DataLoader(syn_ds, batch_size=32, shuffle=False)
    feats, _ = extract_features_backbone(resnet_feature_extractor, syn_loader, device)
    X_syn_feats[m_key] = feats

# 5. Define Image-Level CNN Classifier Head
class CNNClassifierHead(nn.Module):
    def __init__(self, in_features=512, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
    def forward(self, x):
        return self.net(x)

def train_and_eval_cnn_head(X_tr, y_tr, X_te, y_te, epochs=45, lr=2e-3, batch_size=32):
    # Setup PyTorch Tensors
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.int64)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    
    tr_dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    tr_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True)
    
    # Cost-sensitive weighting to handle any remaining class imbalance
    class_counts = np.bincount(y_tr)
    weights = torch.tensor([1.0, float(class_counts[0]) / max(class_counts[1], 1)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    model = CNNClassifierHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    model.train()
    for ep in range(epochs):
        for bx, by in tr_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            
    # Evaluation on Test Fold
    model.eval()
    with torch.no_grad():
        logits_te = model(X_te_t)
        probs_te = F_softmax = torch.softmax(logits_te, dim=1)[:, 1].numpy()
        preds_te = np.argmax(logits_te.numpy(), axis=1)
        
    rec = recall_score(y_te, preds_te, pos_label=1, zero_division=0)
    spec = accuracy_score(y_te[y_te == 0], preds_te[y_te == 0])
    macro_f1 = f1_score(y_te, preds_te, average="macro", zero_division=0)
    g_mean = np.sqrt(rec * spec)
    try:
        roc_auc = roc_auc_score(y_te, probs_te)
    except Exception:
        roc_auc = 0.5
        
    return {
        "recall": rec * 100.0,
        "specificity": spec * 100.0,
        "macro_f1": macro_f1 * 100.0,
        "g_mean": g_mean * 100.0,
        "roc_auc": roc_auc
    }

# 6. Run 5-Fold Stratified Cross-Validation across all Approaches
approaches = [
    {"name": "Baseline (Real Images Only)", "key": None},
    {"name": "Method 1: Euclidean SMOTE (Images)", "key": "method1_euclidean"},
    {"name": "Method 2: Cosine SMOTE (Images)", "key": "method2_cosine"},
    {"name": "Method 3: Orthogonal Deviation (Images)", "key": "method3_perpendicular"},
    {"name": "Method 4: Cosine + Perp Blended (Images)", "key": "method4_blended"},
]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_results = []

print("\n" + "=" * 90)
print("STARTING 5-FOLD STRATIFIED CV FOR IMAGE-LEVEL CNN CLASSIFICATION")
print("=" * 90)

for app in approaches:
    app_name = app["name"]
    app_key = app["key"]
    print(f"\n>>> Running Evaluation for: [{app_name}]...")
    
    t0_app = time.time()
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_real_feats, y_real_labels)):
        X_tr = X_real_feats[train_idx]
        y_tr = y_real_labels[train_idx]
        X_te = X_real_feats[test_idx]
        y_te = y_real_labels[test_idx]
        
        # Zero Data Leakage: Add synthetic images to TRAINING fold only
        if app_key is not None:
            syn_pool = X_syn_feats[app_key]
            n_add = int(len(syn_pool) * 0.80)  # 80% synthetics for 80% train fold
            X_tr_aug = np.vstack([X_tr, syn_pool[:n_add]])
            y_tr_aug = np.hstack([y_tr, np.ones(n_add, dtype=np.int64)])
        else:
            X_tr_aug = X_tr
            y_tr_aug = y_tr
            
        metrics = train_and_eval_cnn_head(X_tr_aug, y_tr_aug, X_te, y_te)
        fold_results.append({
            "Approach": app_name,
            "Fold": fold + 1,
            "Recall": metrics["recall"],
            "Specificity": metrics["specificity"],
            "Macro_F1": metrics["macro_f1"],
            "G_Mean": metrics["g_mean"],
            "ROC_AUC": metrics["roc_auc"]
        })
        print(f"  Fold {fold+1}/5 - Recall: {metrics['recall']:.2f}% | Specificity: {metrics['specificity']:.2f}% | G-Mean: {metrics['g_mean']:.2f}%")
        
    print(f"  [COMPLETED] [{app_name}] finished in {time.time() - t0_app:.2f}s.")

df_folds = pd.DataFrame(fold_results)
df_folds.to_csv(os.path.join(RESULTS_DIR, "exp17_image_level_cnn_folds.csv"), index=False)

# 7. Compute Summary Table
summary_list = []
for app_name, grp in df_folds.groupby("Approach", sort=False):
    summary_list.append({
        "Approach": app_name,
        "Minority Recall Mean": grp["Recall"].mean(),
        "Minority Recall Std": grp["Recall"].std(),
        "Majority Specificity Mean": grp["Specificity"].mean(),
        "Majority Specificity Std": grp["Specificity"].std(),
        "Macro-F1 Mean": grp["Macro_F1"].mean(),
        "Macro-F1 Std": grp["Macro_F1"].std(),
        "G-Mean Mean": grp["G_Mean"].mean(),
        "G-Mean Std": grp["G_Mean"].std(),
        "ROC-AUC Mean": grp["ROC_AUC"].mean(),
        "ROC-AUC Std": grp["ROC_AUC"].std()
    })

df_summary = pd.DataFrame(summary_list)
df_summary.to_csv(os.path.join(RESULTS_DIR, "exp17_image_level_cnn_summary.csv"), index=False)

print("\n" + "=" * 98)
print("FINAL IMAGE-LEVEL CNN CLASSIFICATION SUMMARY BENCHMARK")
print("=" * 98)
print(f"{'Approach':<42} | {'Recall (%)':<16} | {'Specificity (%)':<15} | {'G-Mean (%)':<15} | {'ROC-AUC':<8}")
print("-" * 98)

baseline_rec = df_summary.loc[df_summary["Approach"].str.startswith("Baseline"), "Minority Recall Mean"].values[0]

for _, row in df_summary.iterrows():
    app = row["Approach"]
    rec_m, rec_s = row["Minority Recall Mean"], row["Minority Recall Std"]
    spec_m, spec_s = row["Majority Specificity Mean"], row["Majority Specificity Std"]
    gm_m, gm_s = row["G-Mean Mean"], row["G-Mean Std"]
    auc_m = row["ROC-AUC Mean"]
    
    diff_str = ""
    if not app.startswith("Baseline"):
        d = rec_m - baseline_rec
        diff_str = f" ({d:+.2f}%)"
        
    print(f"{app:<42} | {rec_m:6.2f} ± {rec_s:4.2f}{diff_str:<8} | {spec_m:6.2f} ± {spec_s:4.2f} | {gm_m:6.2f} ± {gm_s:4.2f} | {auc_m:.4f}")

print("=" * 98)
print(f"[SAVED] Results saved to:\n  - {os.path.join(RESULTS_DIR, 'exp17_image_level_cnn_summary.csv')}")
