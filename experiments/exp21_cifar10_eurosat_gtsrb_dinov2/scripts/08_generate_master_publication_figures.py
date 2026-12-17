"""
EXPERIMENT 21: SCRIPT 08 - GENERATE MASTER PUBLICATION FIGURES
==============================================================
Generates publication-quality figures:
  1. exp21_cross_dataset_performance_matrix.png (Multi-panel comparative benchmark)
  2. Per-dataset 2D PCA latent distributions of real vs synthetic samples
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SUMMARY_DIR = os.path.join(EXP21_DIR, "unified_summary")

DATASETS = [
    ("cifar10", "dataset_cifar10", "CIFAR-10 (15:1)"),
    ("eurosat", "dataset_eurosat", "EuroSAT (8:1)"),
    ("gtsrb",   "dataset_gtsrb",   "GTSRB (5-Class)")
]

METHOD_ORDER = [
    ("baseline",          "Baseline"),
    ("method1_euclidean", "M1 (Euclidean)"),
    ("method2_cosine",    "M2 (Cosine)"),
    ("method3_ortho",     "M3 (Ortho)"),
    ("method4_blended",   "M4 (Blended)"),
    ("deepsmote",         "DeepSMOTE"),
    ("rae",               "Faithful RAE")
]

COLORS = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

def generate_cross_dataset_performance_figure():
    csv_path = os.path.join(SUMMARY_DIR, "master_downstream_multiseed_benchmark.csv")
    if not os.path.exists(csv_path):
        print(f"[Warning] {csv_path} not found. Skipping cross-dataset plot.")
        return

    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. Macro-F1 Benchmark (Top Left)
    ax1 = axes[0, 0]
    ds_names = [d[2] for d in DATASETS]
    x = np.arange(len(ds_names))
    width = 0.11

    for idx, (m_key, m_lbl) in enumerate(METHOD_ORDER):
        m_data = []
        m_err = []
        for ds_key, ds_folder, ds_title in DATASETS:
            row = df[(df["dataset"] == ds_title.split()[0]) & (df["method_key"] == m_key)]
            if len(row) > 0:
                m_data.append(row["macro_f1_mean"].values[0])
                m_err.append(row["macro_f1_std"].values[0])
            else:
                m_data.append(0.0)
                m_err.append(0.0)
        ax1.bar(x + idx * width - 3 * width, m_data, width, yerr=m_err, label=m_lbl, color=COLORS[idx], capsize=3, alpha=0.9)

    ax1.set_title("(A) Downstream Macro-F1 (Mean ± Std Across 3 Seeds)", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_names, fontweight="bold")
    ax1.set_ylabel("Macro-F1", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax1.legend(loc="lower right", fontsize=9, ncol=2)

    # 2. ACSA Benchmark (Top Right)
    ax2 = axes[0, 1]
    for idx, (m_key, m_lbl) in enumerate(METHOD_ORDER):
        m_data = []
        m_err = []
        for ds_key, ds_folder, ds_title in DATASETS:
            row = df[(df["dataset"] == ds_title.split()[0]) & (df["method_key"] == m_key)]
            if len(row) > 0:
                m_data.append(row["acsa_mean"].values[0])
                m_err.append(row["acsa_std"].values[0])
            else:
                m_data.append(0.0)
                m_err.append(0.0)
        ax2.bar(x + idx * width - 3 * width, m_data, width, yerr=m_err, label=m_lbl, color=COLORS[idx], capsize=3, alpha=0.9)

    ax2.set_title("(B) Average Class-Specific Accuracy (ACSA %)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_names, fontweight="bold")
    ax2.set_ylabel("ACSA (%)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4, axis="y")

    # 3. Minority Recall Benchmark (Bottom Left)
    ax3 = axes[1, 0]
    for idx, (m_key, m_lbl) in enumerate(METHOD_ORDER):
        m_data = []
        m_err = []
        for ds_key, ds_folder, ds_title in DATASETS:
            row = df[(df["dataset"] == ds_title.split()[0]) & (df["method_key"] == m_key)]
            if len(row) > 0:
                m_data.append(row["minority_recall_mean"].values[0])
                m_err.append(row["minority_recall_std"].values[0])
            else:
                m_data.append(0.0)
                m_err.append(0.0)
        ax3.bar(x + idx * width - 3 * width, m_data, width, yerr=m_err, label=m_lbl, color=COLORS[idx], capsize=3, alpha=0.9)

    ax3.set_title("(C) Minority Recall (%) (Terminal Minority for GTSRB)", fontsize=12, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(ds_names, fontweight="bold")
    ax3.set_ylabel("Minority Recall (%)", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.4, axis="y")

    # 4. Data Efficiency: Synthetic Samples Injected (Bottom Right)
    ax4 = axes[1, 1]
    for idx, (m_key, m_lbl) in enumerate(METHOD_ORDER[1:]): # skip baseline
        m_data = []
        for ds_key, ds_folder, ds_title in DATASETS:
            row = df[(df["dataset"] == ds_title.split()[0]) & (df["method_key"] == m_key)]
            if len(row) > 0:
                m_data.append(row["synthetic_injected"].values[0])
            else:
                m_data.append(0)
        ax4.bar(x + idx * width - 2.5 * width, m_data, width, label=m_lbl, color=COLORS[idx+1], alpha=0.9)

    ax4.set_title("(D) Synthetic Sample Injection Count (Sample Efficiency)", fontsize=12, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(ds_names, fontweight="bold")
    ax4.set_ylabel("Synthetic Samples Generated", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax4.legend(loc="upper left", fontsize=9, ncol=2)

    plt.suptitle("Experiment 21: Cross-Dataset Empirical Benchmark Across Geometric Regimes", fontsize=15, fontweight="bold", y=0.98)
    out_fig = os.path.join(SUMMARY_DIR, "exp21_cross_dataset_performance_matrix.png")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved cross-dataset performance figure: {out_fig}")

def generate_pca_manifold_plots_for_dataset(ds_key, ds_folder, ds_title):
    ds_root = os.path.join(EXP21_DIR, ds_folder)
    emb_f = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    plots_dir = os.path.join(ds_root, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if not os.path.exists(emb_f):
        return

    real_data = np.load(emb_f, allow_pickle=True)
    X_real = real_data["embeddings"]
    y_real = real_data["labels"]

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_real)
    X_real_2d = pca.transform(X_real)

    fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=200)
    axes = axes.flatten()

    syn_methods = [
        ("method1_euclidean", "Method 1 (Euclidean SMOTE)"),
        ("method2_cosine",    "Method 2 (Cosine SMOTE)"),
        ("method3_ortho",     "Method 3 (Orthogonal Deviation)"),
        ("method4_blended",   "Method 4 (Blended Synthesis)"),
        ("deepsmote",         "DeepSMOTE (Original 1:1)"),
        ("rae",               "Faithful RAE (Original)")
    ]

    for i, (m_key, m_name) in enumerate(syn_methods):
        ax = axes[i]
        # Plot majority in grey
        maj_mask = (y_real == 0)
        ax.scatter(X_real_2d[maj_mask, 0], X_real_2d[maj_mask, 1], c="#b0bec5", s=12, alpha=0.35, label="Majority (Real)")

        # Plot minority in blue
        min_mask = (y_real > 0)
        ax.scatter(X_real_2d[min_mask, 0], X_real_2d[min_mask, 1], c="#1565c0", s=25, alpha=0.85, label="Minority (Real)")

        # Plot synthetic samples
        syn_path = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
        if os.path.exists(syn_path):
            syn_d = np.load(syn_path, allow_pickle=True)
            X_syn = syn_d["embeddings"]
            if len(X_syn) > 0:
                X_syn_2d = pca.transform(X_syn)
                ax.scatter(X_syn_2d[:, 0], X_syn_2d[:, 1], c="#d32f2f", s=18, marker="^", alpha=0.75, label=f"Synthetic (N={len(X_syn)})")

        ax.set_title(f"{m_name}", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)

    plt.suptitle(f"{ds_title}: 2D PCA Latent Manifold Structure & Synthetic Distributions", fontsize=14, fontweight="bold")
    out_plot = os.path.join(plots_dir, f"exp21_manifold_pca_{ds_key}.png")
    plt.savefig(out_plot, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved PCA manifold plot: {out_plot}")

def main():
    print("=" * 80)
    print("EXPERIMENT 21: GENERATING MASTER PUBLICATION FIGURES")
    print("=" * 80)

    for ds_key, ds_folder, ds_title in DATASETS:
        generate_pca_manifold_plots_for_dataset(ds_key, ds_folder, ds_title)

    generate_cross_dataset_performance_figure()
    print("=" * 80)

if __name__ == "__main__":
    main()
