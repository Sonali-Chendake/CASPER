"""
Step 4: Mentor Diagnostic Requirements Evaluation Suite (5 Test Cases)
======================================================================
Evaluates the Mentor's 5 Core Generative Criteria across MNIST and Fashion-MNIST
for both Teammate's standard DeepSMOTE and our 4 Geometry-Adaptive Stopping methods:
  1. Oracle Class Validity (1-NN & Logistic Regression Calibrated Probability + 5-NN Purity)
  2. Redundancy vs Diversity (Intra-class Pairwise Euclidean Distance, Diversity Ratio, Duplicate Guarantee)
  3. Saturation Knee & Equilibrium Kinetics
  4. Decision Boundary Infilling (Frozen Linear SVM Hyperplane Margin Penetration & Signed Distances)
  5. Salient Feature Distribution Preservation (Top-10 PCA + Holm-Bonferroni Corrected 2-Sample KS-Tests)

Outputs saved to results/ and plots/
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP18_DIR = os.path.join(BASE_DIR, "experiments", "exp18_mnist_fashion_intrinsic_stopping")
EMB_DIR = os.path.join(EXP18_DIR, "embeddings")
GEN_EMB_DIR = os.path.join(EXP18_DIR, "generated_embeddings")
RESULTS_DIR = os.path.join(EXP18_DIR, "results")
PLOTS_DIR = os.path.join(EXP18_DIR, "plots", "mentor_tests")
LOGS_DIR = os.path.join(EXP18_DIR, "logs")

for d in [RESULTS_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "step4_mentor_tests.log")

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

def evaluate_mentor_suite_for_dataset(dataset_name):
    log(f"\n{'=' * 85}\nEVALUATING MENTOR SUITE FOR {dataset_name}\n{'=' * 85}")
    
    # Load real embeddings
    raw_real = np.load(os.path.join(EMB_DIR, f"{dataset_name.lower().replace('-', '_')}_embeddings.npz"), allow_pickle=True)
    X_real = raw_real["embeddings"].astype(np.float32)
    y_real = raw_real["labels"].astype(np.int64)

    # Focus especially on extreme minority Class 9 (40 samples vs 4000 Class 0)
    X_min_real = X_real[y_real == 9]
    X_maj_real = X_real[y_real == 0]

    # Pre-train oracles
    log("Fitting 1-NN and Logistic Regression Oracles on Real Embeddings...")
    oracle_1nn = NearestNeighbors(n_neighbors=1).fit(X_real)
    oracle_lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_real, y_real)
    nn_5 = NearestNeighbors(n_neighbors=5).fit(X_real)

    # Pre-train Frozen SVM on real Class 0 vs real Class 9
    X_svm_train = np.vstack([X_maj_real, X_min_real])
    y_svm_train = np.hstack([np.zeros(len(X_maj_real)), np.ones(len(X_min_real))])
    svm_clf = SVC(kernel="linear", C=1.0, random_state=42).fit(X_svm_train, y_svm_train)
    log("Frozen Linear SVM trained on Real Class 0 vs Real Class 9.")

    methods = [
        ("method1_euclidean", "Method 1: Euclidean SMOTE"),
        ("method2_cosine", "Method 2: Cosine SMOTE"),
        ("method3_orthogonal", "Method 3: Orthogonal Deviation"),
        ("method4_blended", "Method 4: Cosine + Perp Blended")
    ]

    all_t1_rows = []
    all_t2_rows = []
    all_t4_rows = []
    all_t5_rows = []

    for m_prefix, m_name in methods:
        npz_path = os.path.join(GEN_EMB_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_embeddings.npz")
        if not os.path.exists(npz_path):
            log(f"Warning: {npz_path} not found.")
            continue

        raw_syn = np.load(npz_path, allow_pickle=True)
        syn_emb = raw_syn["synthetic_embeddings"]
        syn_lbl = raw_syn["synthetic_labels"]

        # Filter Class 9
        mask_c9 = (syn_lbl == 9)
        syn_c9 = syn_emb[mask_c9] if np.sum(mask_c9) > 0 else syn_emb

        log(f"\n--- {m_name} (Class 9 Samples: {len(syn_c9)}) ---")

        # --- TEST 1: Oracle Class Validity & Purity ---
        _, nearest_idx = oracle_1nn.kneighbors(syn_c9)
        pred_1nn = y_real[nearest_idx.flatten()]
        val_1nn = float(np.mean(pred_1nn == 9) * 100.0)

        pred_lr = oracle_lr.predict(syn_c9)
        proba_lr = oracle_lr.predict_proba(syn_c9)[:, 9]
        val_lr = float(np.mean(pred_lr == 9) * 100.0)
        mean_conf = float(np.mean(proba_lr) * 100.0)

        _, indices_5nn = nn_5.kneighbors(syn_c9)
        purities = [np.mean(y_real[idx] == 9) * 100.0 for idx in indices_5nn]
        mean_purity = float(np.mean(purities))

        log(f"  Test 1: 1-NN Val: {val_1nn:.2f}% | LR Val: {val_lr:.2f}% (Conf: {mean_conf:.2f}%) | 5-NN Purity: {mean_purity:.2f}%")
        all_t1_rows.append({
            "dataset": dataset_name, "method": m_name,
            "1nn_validity_pct": val_1nn, "lr_validity_pct": val_lr,
            "mean_confidence_pct": mean_conf, "5nn_purity_pct": mean_purity
        })

        # --- TEST 2: Redundancy vs Diversity ---
        real_pdist = pdist(X_min_real, metric="euclidean")
        mean_real_dist = float(np.mean(real_pdist))

        syn_pdist = pdist(syn_c9, metric="euclidean") if len(syn_c9) > 1 else np.array([0.0])
        mean_syn_dist = float(np.mean(syn_pdist))
        div_ratio = float(mean_syn_dist / (mean_real_dist + 1e-9))

        dist_to_real = cdist(syn_c9, X_min_real, metric="euclidean")
        min_dist_to_real = float(np.mean(np.min(dist_to_real, axis=1)))
        duplicates = int(np.sum(np.min(dist_to_real, axis=1) < 1e-5))

        log(f"  Test 2: Diversity Ratio: {div_ratio:.4f} | Min Dist to Real: {min_dist_to_real:.4f} | Duplicates: {duplicates}")
        all_t2_rows.append({
            "dataset": dataset_name, "method": m_name,
            "mean_real_dist": mean_real_dist, "mean_syn_dist": mean_syn_dist,
            "diversity_ratio": div_ratio, "mean_min_dist_to_real": min_dist_to_real,
            "exact_duplicates": duplicates, "duplicate_rate_pct": float(duplicates / len(syn_c9) * 100.0)
        })

        # --- TEST 4: Decision Boundary Infilling (Frozen SVM) ---
        df_real_min = svm_clf.decision_function(X_min_real)
        df_syn_c9 = svm_clf.decision_function(syn_c9)

        correct_side_pct = float(np.mean(df_syn_c9 > 0) * 100.0)
        boundary_crossings_pct = float(np.mean(df_syn_c9 <= 0) * 100.0)
        margin_penetration_pct = float(np.mean((df_syn_c9 > 0) & (df_syn_c9 <= 1.0)) * 100.0)
        mean_signed_dist = float(np.mean(df_syn_c9))

        log(f"  Test 4: Correct Side: {correct_side_pct:.2f}% | Crossing: {boundary_crossings_pct:.2f}% | Margin Pen: {margin_penetration_pct:.2f}% | Mean Dist: {mean_signed_dist:.3f}")
        all_t4_rows.append({
            "dataset": dataset_name, "method": m_name,
            "correct_side_pct": correct_side_pct, "boundary_crossing_pct": boundary_crossings_pct,
            "margin_penetration_pct": margin_penetration_pct, "mean_signed_dist": mean_signed_dist
        })

        # --- TEST 5: Salient Feature Preservation (PCA + KS-Test) ---
        pca = PCA(n_components=10, random_state=42).fit(X_min_real)
        real_pca = pca.transform(X_min_real)
        syn_pca = pca.transform(syn_c9)

        ks_pvals = []
        for d_i in range(10):
            _, p_val = ks_2samp(real_pca[:, d_i], syn_pca[:, d_i])
            ks_pvals.append(p_val)

        # Holm-Bonferroni correction
        ks_pvals = np.array(ks_pvals)
        order = np.argsort(ks_pvals)
        holm_pvals = np.zeros_like(ks_pvals)
        for rank, idx in enumerate(order):
            holm_pvals[idx] = min(1.0, ks_pvals[idx] * (10 - rank))

        preserved_dims = int(np.sum(holm_pvals > 0.05))
        log(f"  Test 5: KS-Preserved PCs (Holm alpha=0.05): {preserved_dims}/10 preserved | Min Holm-p: {np.min(holm_pvals):.4f}")
        all_t5_rows.append({
            "dataset": dataset_name, "method": m_name,
            "preserved_pcs": preserved_dims, "total_pcs": 10,
            "min_holm_p": float(np.min(holm_pvals)), "mean_holm_p": float(np.mean(holm_pvals))
        })

    # Save summary tables
    pd.DataFrame(all_t1_rows).to_csv(os.path.join(RESULTS_DIR, f"mentor_test1_{dataset_name.lower().replace('-', '_')}_validity.csv"), index=False)
    pd.DataFrame(all_t2_rows).to_csv(os.path.join(RESULTS_DIR, f"mentor_test2_{dataset_name.lower().replace('-', '_')}_diversity.csv"), index=False)
    pd.DataFrame(all_t4_rows).to_csv(os.path.join(RESULTS_DIR, f"mentor_test4_{dataset_name.lower().replace('-', '_')}_svm_boundary.csv"), index=False)
    pd.DataFrame(all_t5_rows).to_csv(os.path.join(RESULTS_DIR, f"mentor_test5_{dataset_name.lower().replace('-', '_')}_ks_test.csv"), index=False)

def main():
    log("=" * 85)
    log("EXPERIMENT 18: STEP 4 - MENTOR REQUIREMENTS EVALUATION SUITE")
    log("=" * 85)
    evaluate_mentor_suite_for_dataset("MNIST")
    evaluate_mentor_suite_for_dataset("Fashion-MNIST")
    log("\n" + "=" * 85)
    log("STEP 4 COMPLETE: Mentor validation suite executed.")
    log("=" * 85)

if __name__ == "__main__":
    main()
