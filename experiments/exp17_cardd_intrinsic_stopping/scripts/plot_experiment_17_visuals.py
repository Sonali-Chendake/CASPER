"""
EXPERIMENT 17: PUBLICATION-GRADE VISUAL PLOTTING SUITE
======================================================
Authors: Antigravity AI & Researcher
Generates high-resolution publication figures across:
  - plots/distributions/ (Class rebalancing & PC1 KDE density comparisons)
  - plots/scatter/ (2D PCA and t-SNE manifold projections)
  - plots/stopping_criteria/ (Batch yield decay curves, cumulative sample growth, gate audit breakdown)
  - plots/downstream_benchmarks/ (Classifier metrics bar charts, ROC & PR curves)
  - plots/visual_synthesis/ (Master 4-method provenance strip overview)
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
GEN_EMBEDDINGS_DIR = os.path.join(EXP_DIR, "generated_embeddings")
GEN_IMAGES_DIR = os.path.join(EXP_DIR, "generated_images")
STRIPS_DIR = os.path.join(EXP_DIR, "provenance_strips")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")

for sub in ["distributions", "scatter", "stopping_criteria", "downstream_benchmarks", "visual_synthesis"]:
    os.makedirs(os.path.join(PLOTS_DIR, sub), exist_ok=True)

# 1. Load Data
raw = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_embeddings.npz"), allow_pickle=True)
X_all = raw["embeddings"]
y_all = raw["labels"]
paths_all = raw["paths"]

X_maj = X_all[y_all == 0]
X_min = X_all[y_all == 1]
n_maj = len(X_maj)
n_min = len(X_min)

methods = [
    {"id": 1, "name": "Euclidean", "short": "Euclidean", "prefix": "exp17_method1_euclidean", "color": "#1f77b4"},
    {"id": 2, "name": "Cosine", "short": "Cosine", "prefix": "exp17_method2_cosine", "color": "#ff7f0e"},
    {"id": 3, "name": "Perpendicular", "short": "Perpendicular", "prefix": "exp17_method3_perp", "color": "#2ca02c"},
    {"id": 4, "name": "Cosine-Perpendicular", "short": "Cosine-Perpendicular", "prefix": "exp17_method4_blended", "color": "#d62728"}
]

syn_data = {}
for m in methods:
    f_path = os.path.join(GEN_EMBEDDINGS_DIR, f"{m['prefix']}_embeddings.npz")
    if os.path.exists(f_path):
        syn_data[m["id"]] = np.load(f_path)["embeddings"]

print("=" * 90)
print("EXPERIMENT 17: GENERATING ALL PUBLICATION-GRADE VISUAL PLOTS")
print("=" * 90)

# =============================================================================
# 1. STOPPING CRITERIA TRAJECTORY PLOTS
# =============================================================================
print("\n>>> [1/5] Generating Stopping Criteria Trajectory Figures...")
prog_csv = os.path.join(RESULTS_DIR, "exp17_all_4methods_stopping_progress.csv")
if os.path.exists(prog_csv):
    df_prog = pd.read_csv(prog_csv)

    # Plot 1A: Batch Yield Decay Curves A_i^(t)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in methods:
        sub = df_prog[df_prog["method_id"] == m["id"]]
        if len(sub) > 0:
            ax.plot(sub["round"], sub["round_acceptance_rate_pct"], marker="o", linewidth=2.4,
                    markersize=7, label=m["name"], color=m["color"])
    ax.axhline(15.0, color="gray", linestyle="--", linewidth=1.5, label="Saturation Cutoff (alpha_min = 15%)")
    ax.set_title("Intrinsic Adaptive Stopping: Batch Acceptance Rate Decay", fontsize=12, fontweight="bold")
    ax.set_xlabel("Batch Generation Round (t)", fontsize=10)
    ax.set_ylabel("Batch Yield / Acceptance Rate (%)", fontsize=10)
    ax.set_xticks(range(1, int(df_prog["round"].max()) + 1))
    ax.set_ylim(-1, max(30, df_prog["round_acceptance_rate_pct"].max() + 5))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "stopping_criteria", "01_batch_acceptance_rate_decay.png"), dpi=200)
    plt.close()

    # Plot 1B: Cumulative Synthetic Sample Growth
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in methods:
        sub = df_prog[df_prog["method_id"] == m["id"]]
        if len(sub) > 0:
            ax.plot(sub["round"], sub["total_synthetic"], marker="s", linewidth=2.4,
                    markersize=7, label=f"{m['short']} (Final: {sub['total_synthetic'].iloc[-1]})", color=m["color"])
    ax.axhline(225, color="red", linestyle=":", linewidth=1.5, label="Tier 3 Multiplier Cap (3.0x N_min = 225)")
    ax.set_title("Intrinsic Adaptive Stopping: Cumulative Synthetic Growth & Plateau", fontsize=12, fontweight="bold")
    ax.set_xlabel("Batch Generation Round (t)", fontsize=10)
    ax.set_ylabel("Cumulative Certified Synthetic Samples", fontsize=10)
    ax.set_xticks(range(1, int(df_prog["round"].max()) + 1))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "stopping_criteria", "02_cumulative_synthetic_growth.png"), dpi=200)
    plt.close()

# Plot 1C: Gate Rejection Audit Breakdown
audit_csv = os.path.join(RESULTS_DIR, "exp17_gate_rejection_audit.csv")
if os.path.exists(audit_csv):
    df_audit = pd.read_csv(audit_csv)
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(df_audit))
    width = 0.28
    
    b1 = ax.bar(x_pos - width, df_audit["GateA_Boundary"], width, label="Gate A: Boundary Protection", color="#e74c3c", alpha=0.85)
    b2 = ax.bar(x_pos, df_audit["GateB_Redundancy"], width, label="Gate B: Redundancy Guard", color="#f39c12", alpha=0.85)
    b3 = ax.bar(x_pos + width, df_audit["Accepted"], width, label="Certified Accepted", color="#27ae60", alpha=0.85)
    
    ax.set_title("Tier 1 Validity Gates: Rejection & Acceptance Audit Breakdown", fontsize=12, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_audit["method_name"], fontsize=9, fontweight="bold")
    ax.set_ylabel("Number of Candidate Vectors", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "stopping_criteria", "03_gate_rejection_breakdown.png"), dpi=200)
    plt.close()

# =============================================================================
# 2. CLASS DISTRIBUTION REBALANCING PLOT
# =============================================================================
print("\n>>> [2/5] Generating Class Distribution Rebalancing Visuals...")
fig, ax = plt.subplots(figsize=(10, 5))
labels = ["Baseline (Original)"] + [m["short"] for m in methods]
maj_counts = [n_maj] * (len(methods) + 1)
min_counts = [n_min] + [n_min + (len(syn_data[m["id"]]) if m["id"] in syn_data else 0) for m in methods]

x = np.arange(len(labels))
width = 0.35

ax.bar(x - width/2, maj_counts, width, label=f"Majority: Scratch (y=0)", color="#3498db", alpha=0.85)
ax.bar(x + width/2, min_counts, width, label=f"Minority: Tire Flat (y=1)", color="#e67e22", alpha=0.85)

for i in range(len(labels)):
    ir = maj_counts[i] / min_counts[i]
    ax.text(x[i], max(maj_counts[i], min_counts[i]) + 15, f"IR = {ir:.2f}:1\n(N={min_counts[i]})",
            ha="center", fontsize=8.5, fontweight="bold")

ax.set_title("Industrial Class Rebalancing: Natural Equilibrium via Intrinsic Stopping", fontsize=12, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
ax.set_ylabel("Sample Count", fontsize=10)
ax.set_ylim(0, 600)
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, linestyle="--", alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "distributions", "01_class_rebalancing_comparison.png"), dpi=200)
plt.close()

# =============================================================================
# 3. 2D TSNE MANIFOLD VISUALIZATION
# =============================================================================
print("\n>>> [3/5] Generating 2D t-SNE Manifold Visualizations...")
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for idx, m in enumerate(methods):
    ax = axes[idx]
    if m["id"] in syn_data:
        syn_arr = syn_data[m["id"]]
        X_combo = np.vstack([X_all, syn_arr])
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        X_tsne = tsne.fit_transform(X_combo)
        
        maj_tsne = X_tsne[:n_maj]
        min_tsne = X_tsne[n_maj:n_maj + n_min]
        syn_tsne = X_tsne[n_maj + n_min:]
        
        ax.scatter(maj_tsne[:, 0], maj_tsne[:, 1], c="#7b92ea", alpha=0.3, s=20, label=f"Scratch (n={n_maj})")
        ax.scatter(min_tsne[:, 0], min_tsne[:, 1], c="#800000", marker="x", s=55, linewidths=2.0, label=f"Real Min (n={n_min})")
        ax.scatter(syn_tsne[:, 0], syn_tsne[:, 1], c=m["color"], alpha=0.65, s=22, label=f"Synthetic (n={len(syn_arr)})")
        
        ax.set_title(f"{m['short']}\n(Total Min: {n_min + len(syn_arr)})", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
plt.suptitle("2D t-SNE Latent Manifold Projections Across All 4 Oversampling Methods", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "scatter", "02_all_4methods_tsne_comparison.png"), dpi=200)
plt.close()

# =============================================================================
# 4. DOWNSTREAM BENCHMARK VISUALIZATIONS
# =============================================================================
print("\n>>> [4/5] Generating Downstream Benchmark Visualizations...")
summary_csv = os.path.join(RESULTS_DIR, "exp17_all_4methods_downstream_summary.csv")
if os.path.exists(summary_csv):
    df_sum = pd.read_csv(summary_csv)
    
    # 4-Panel Metric Comparison: Minority Recall, Majority Specificity, Macro-F1, G-Mean
    metrics_to_plot = [
        ("Minority Recall Mean", "Minority Recall (%)", "recall"),
        ("Majority Specificity Mean", "Majority Specificity (%)", "spec"),
        ("Macro-F1 Mean", "Macro-F1 Score (%)", "f1"),
        ("G-Mean Mean", "Geometric Mean (G-Mean) (%)", "gmean")
    ]
    
    classifiers = ["Random Forest", "SVM (RBF)", "MLP"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    for ax_idx, (col, title, _) in enumerate(metrics_to_plot):
        ax = axes[ax_idx // 2, ax_idx % 2]
        pivot_df = df_sum.pivot(index="Approach", columns="Classifier", values=col)
        # Reorder approaches
        app_order = ["Baseline (Original)", "Method 1: Euclidean SMOTE", "Method 2: Cosine SMOTE",
                     "Method 3: Orthogonal Deviation", "Method 4: Cosine + Perp Blended"]
        pivot_df = pivot_df.reindex(app_order)
        
        x = np.arange(len(app_order))
        width = 0.25
        
        for c_idx, clf in enumerate(classifiers):
            vals = pivot_df[clf].values
            ax.bar(x + (c_idx - 1) * width, vals, width, label=clf, alpha=0.85)
            
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Baseline", "Euclidean", "Cosine", "Perpendicular", "Cosine-\nPerpendicular"], fontsize=9.0, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=10)
        ax.set_ylim(70, 103)
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.3, axis="y")
        
    plt.suptitle("Downstream 10-Fold Stratified Cross-Validation Benchmark", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "downstream_benchmarks", "01_classifier_performance_4panel.png"), dpi=200)
    plt.close()

print("All visual plots successfully generated and saved to plots/ directory.")
