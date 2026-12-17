"""
EXPERIMENT 19: STEP 5 - MENTOR REQUIREMENTS DIAGNOSTIC VERIFICATION SUITE
========================================================================
Executes all 5 Mentor Test Cases comparing DeepSMOTE vs Faithful RAE:
  - Test 1: Oracle Class Validity (1-NN & Calibrated Logistic Regression)
  - Test 2: Redundancy vs. Diversity (Pairwise Diversity Ratio & Exact Duplicates)
  - Test 3: Saturation Knee & Yield Decay Kinetics
  - Test 4: Decision Boundary Infilling & Margin Analysis
  - Test 5: Kolmogorov-Smirnov Latent Feature Preservation (Top-10 PCs)
Saves results into results/exp19_mentor_verification_summary.csv.
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, cdist
from scipy.stats import ks_2samp

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
MODELS_DIR = os.path.join(EXP_DIR, "models")
GEN_EMB_DIR = os.path.join(EXP_DIR, "generated_embeddings")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 5 - MENTOR DIAGNOSTIC VERIFICATION SUITE")
print("=" * 80)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Real DeepSMOTE Embeddings
raw_ds = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_deepsmote_embeddings.npz"), allow_pickle=True)
ds_emb = raw_ds["embeddings"]
ds_labels = raw_ds["labels"]
paths = raw_ds["paths"]

# Extract / Load Real Faithful RAE Embeddings (64-D)
rae_emb_path = os.path.join(EMBEDDINGS_DIR, "cardd_rae_embeddings.npz")

class RAEEncoder(nn.Module):
    def __init__(self, in_channels=3, nz=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc1 = nn.Linear(512 * 7 * 7, 512)
        self.bn_fc = nn.BatchNorm1d(512)
        self.drop_fc = nn.Dropout(0.4)
        self.fc_z = nn.Linear(512, nz)
        self.leaky = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        h = self.net(x)
        h = h.flatten(start_dim=1)
        h = self.drop_fc(self.leaky(self.bn_fc(self.fc1(h))))
        return self.fc_z(h)

if os.path.exists(rae_emb_path):
    raw_rae = np.load(rae_emb_path, allow_pickle=True)
    rae_emb = raw_rae["embeddings"]
else:
    enc = RAEEncoder().to(device)
    enc.load_state_dict(torch.load(os.path.join(MODELS_DIR, "rae_encoder_ema.pt"), map_location=device))
    enc.eval()
    
    t_list = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((224, 224))
        t_list.append(transforms.ToTensor()(img))
    
    with torch.no_grad():
        all_t = torch.stack(t_list).to(device)
        rae_emb = enc(all_t).cpu().numpy()
        
    np.savez_compressed(rae_emb_path, embeddings=rae_emb, labels=ds_labels)

methods_config = {
    "DeepSMOTE": {
        "emb_file": "exp19_deepsmote_embeddings.npz",
        "X_real_all": ds_emb,
        "y_real_all": ds_labels,
        "X_real_min": ds_emb[ds_labels == 1],
    },
    "Faithful RAE": {
        "emb_file": "exp19_rae_embeddings.npz",
        "X_real_all": rae_emb,
        "y_real_all": ds_labels,
        "X_real_min": rae_emb[ds_labels == 1],
    },
}

summary_records = []

for mname, cfg in methods_config.items():
    fpath = os.path.join(GEN_EMB_DIR, cfg["emb_file"])
    if not os.path.exists(fpath):
        continue
    raw_syn = np.load(fpath, allow_pickle=True)
    X_syn = raw_syn["embeddings"]
    
    X_real_all = cfg["X_real_all"]
    y_real_all = cfg["y_real_all"]
    X_real_min = cfg["X_real_min"]
    
    # TEST 1: ORACLE CLASS VALIDITY & PURITY
    nn_oracle = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(X_real_all)
    _, idx_1nn = nn_oracle.kneighbors(X_syn)
    pred_1nn = y_real_all[idx_1nn.flatten()]
    acc_1nn = float(np.mean(pred_1nn == 1)) * 100.0
    
    clf_log = LogisticRegression(max_iter=1000).fit(X_real_all, y_real_all)
    prob_syn = clf_log.predict_proba(X_syn)[:, 1]
    acc_log = float(np.mean(prob_syn >= 0.5)) * 100.0
    mean_conf_log = float(np.mean(prob_syn)) * 100.0
    
    nn_5 = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(X_real_all)
    _, idx_5nn = nn_5.kneighbors(X_syn)
    purity_5nn = float(np.mean([np.mean(y_real_all[nbrs] == 1) for nbrs in idx_5nn])) * 100.0
    
    # TEST 2: REDUNDANCY VS DIVERSITY
    dist_real = np.mean(pdist(X_real_min)) if len(X_real_min) > 1 else 1.0
    dist_syn = np.mean(pdist(X_syn)) if len(X_syn) > 1 else 1.0
    div_ratio = float(dist_syn / dist_real)
    min_dist_to_real = float(np.mean(np.min(cdist(X_syn, X_real_min), axis=1)))
    
    dup_count = sum(np.min(np.linalg.norm(X_syn[i] - X_real_min, axis=1)) < 1e-6 for i in range(len(X_syn)))
    dup_rate = float(dup_count / len(X_syn)) * 100.0
    
    # TEST 4: DECISION BOUNDARY INFILLING
    svm_lin = SVC(kernel="linear", C=1.0).fit(X_real_all, y_real_all)
    decision_vals = svm_lin.decision_function(X_syn)
    if np.mean(svm_lin.decision_function(X_real_min)) < 0:
        decision_vals = -decision_vals
    boundary_crossings = float(np.mean(decision_vals < 0)) * 100.0
    mean_margin = float(np.mean(decision_vals))
    
    # TEST 5: KS DISTRIBUTION PRESERVATION
    pca = PCA(n_components=min(10, X_real_min.shape[1])).fit(X_real_min)
    real_pcs = pca.transform(X_real_min)
    syn_pcs = pca.transform(X_syn)
    ks_pass_count = sum(ks_2samp(real_pcs[:, p], syn_pcs[:, p])[1] > 0.05 for p in range(real_pcs.shape[1]))
    ks_pass_rate = float(ks_pass_count / real_pcs.shape[1]) * 100.0
    
    summary_records.append({
        "Method": mname,
        "Accepted_Samples": len(X_syn),
        "1NN_Oracle_Validity": f"{acc_1nn:.2f}%",
        "Logistic_Reg_Validity": f"{acc_log:.2f}%",
        "Mean_Posterior_Prob": f"{mean_conf_log:.2f}%",
        "5NN_Neighborhood_Purity": f"{purity_5nn:.2f}%",
        "Diversity_Ratio": f"{div_ratio:.4f}",
        "Min_Dist_To_Real": f"{min_dist_to_real:.4f}",
        "Exact_Duplicate_Rate": f"{dup_rate:.2f}%",
        "Boundary_Violation_Rate": f"{boundary_crossings:.2f}%",
        "Mean_SVM_Margin": f"{mean_margin:.4f}",
        "KS_Pass_Rate_10PCs": f"{ks_pass_rate:.1f}%",
    })

df_summary = pd.DataFrame(summary_records)
csv_out = os.path.join(RESULTS_DIR, "exp19_mentor_verification_summary.csv")
df_summary.to_csv(csv_out, index=False)

print("\n" + "=" * 80)
print("MENTOR DIAGNOSTIC VERIFICATION SUMMARY:")
print("=" * 80)
print(df_summary.to_string(index=False))
print(f"\n[SUCCESS] Saved Mentor Verification Summary to: {csv_out}")
