"""
EXPERIMENT 20: SCRIPT 08 - MASTER EXP 17 & 18 STYLE PUBLICATION PLOTS
=====================================================================
Generates high-resolution publication figures matching the exact structure,
visual aesthetics, and color conventions of Experiments 17 and 18:
  1. Combined 2-Panel Plots (plots/combined_scatter_and_distribution/):
     - Left: Latent-Space Distribution (PCA scatter: Real Maj: #7b92ea, Real Min: #800000, Syn: #2b8a3e)
     - Right: Feature-Density Comparison (1D Gaussian KDE distributions)
  2. Stopping Criteria Kinetics (plots/stopping_criteria/):
     - Moving-average yield decay with alpha_min = 15% equilibrium line
  3. Downstream Image-Level Benchmark Dashboards (plots/downstream_benchmarks/)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA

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
        "maj_label": "Real Majority (Dog)",
        "min_label": "Real Minority (Cat)"
    },
    {
        "folder": "dataset_caltech101",
        "name": "Caltech-101",
        "majority_class": 0,
        "classes": [0, 1, 2],
        "maj_label": "Real Majority (Vehicles)",
        "min_label": "Real Minority (Biology + Objects)"
    },
    {
        "folder": "dataset_oxford_flowers17",
        "name": "Oxford Flowers 17",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4],
        "maj_label": "Real Majority (Sunflower)",
        "min_label": "Real Minority (Daisy, Iris, Lily, Tulip)"
    }
]

# Clean method metadata
METHODS_META = [
    {"id": 1, "key": "method1_euclidean", "name": "Euclidean SMOTE", "prefix": "01_method1_euclidean"},
    {"id": 2, "key": "method2_cosine",    "name": "Cosine SMOTE",    "prefix": "02_method2_cosine"},
    {"id": 3, "key": "method3_ortho",     "name": "Orthogonal Deviation", "prefix": "03_method3_ortho"},
    {"id": 4, "key": "method4_blended",   "name": "Cosine-Perpendicular Blended", "prefix": "04_method4_blended"},
    {"id": 5, "key": "deepsmote",         "name": "DeepSMOTE (Original 1:1)", "prefix": "05_deepsmote"},
    {"id": 6, "key": "rae",               "name": "Faithful RAE (Original)", "prefix": "06_rae"}
]

# Standard Experiment 17 Color Tokens
COLOR_MAJ = "#7b92ea"         # Light blue for majority class
COLOR_REAL_MIN = "#800000"    # Dark red for real minority
COLOR_SYN_UNIFORM = "#2b8a3e" # Forest green strictly uniform across all synthetic distributions

def generate_exp17_style_plots(cfg):
    print("=" * 80)
    print(f"GENERATING EXP 17/18-STYLE PLOTS FOR: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP20_DIR, cfg["folder"])
    emb_path = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    plots_dir = os.path.join(ds_root, "plots")

    comb_dir = os.path.join(plots_dir, "combined_scatter_and_distribution")
    kin_dir = os.path.join(plots_dir, "stopping_criteria")
    down_dir = os.path.join(plots_dir, "downstream_benchmarks")

    for d in [comb_dir, kin_dir, down_dir]:
        os.makedirs(d, exist_ok=True)

    data = np.load(emb_path, allow_pickle=True)
    X_real = data["embeddings"]
    y_real = data["labels"]

    # Compute 2D PCA representation
    pca = PCA(n_components=2, random_state=42)
    X_real_2d = pca.fit_transform(X_real)
    var_exp = pca.explained_variance_ratio_ * 100.0

    maj_mask = (y_real == cfg["majority_class"])
    min_mask = ~maj_mask

    # 1. Combined 2-Panel Plots for all 6 methods
    for m in METHODS_META:
        m_key = m["key"]
        m_name = m["name"]
        prefix = m["prefix"]

        syn_file = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
        if not os.path.exists(syn_file):
            continue

        syn_data = np.load(syn_file, allow_pickle=True)
        X_syn = syn_data["embeddings"]
        if len(X_syn) == 0:
            continue

        X_syn_2d = pca.transform(X_syn)

        fig, (ax_scatter, ax_density) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})

        # Panel 1: Latent-Space Distribution (Scatter)
        ax_scatter.scatter(
            X_real_2d[maj_mask, 0], X_real_2d[maj_mask, 1],
            c=COLOR_MAJ, s=18, alpha=0.45, edgecolors="none", label=cfg["maj_label"]
        )
        ax_scatter.scatter(
            X_real_2d[min_mask, 0], X_real_2d[min_mask, 1],
            c=COLOR_REAL_MIN, s=32, alpha=0.9, marker="o", edgecolors="black", linewidths=0.5, label=cfg["min_label"]
        )
        plot_syn = X_syn_2d[:min(1000, len(X_syn_2d))]
        ax_scatter.scatter(
            plot_syn[:, 0], plot_syn[:, 1],
            c=COLOR_SYN_UNIFORM, s=24, alpha=0.75, marker="^", edgecolors="#1b5e20", linewidths=0.4,
            label=f"Synthetic {m_name} (N={len(X_syn)})"
        )

        ax_scatter.set_title("Latent-Space Distribution", fontsize=12, fontweight="bold", pad=8)
        ax_scatter.set_xlabel(f"PCA Dimension 1 ({var_exp[0]:.1f}% Variance)", fontsize=10.5)
        ax_scatter.set_ylabel(f"PCA Dimension 2 ({var_exp[1]:.1f}% Variance)", fontsize=10.5)
        ax_scatter.grid(True, linestyle="--", alpha=0.5)
        ax_scatter.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

        # Panel 2: Feature-Density Comparison (KDE)
        # 1D projection along primary PCA-1 axis
        val_maj = X_real_2d[maj_mask, 0]
        val_min = X_real_2d[min_mask, 0]
        val_syn = X_syn_2d[:, 0]

        x_grid = np.linspace(
            min(X_real_2d[:, 0].min(), X_syn_2d[:, 0].min()) - 1.0,
            max(X_real_2d[:, 0].max(), X_syn_2d[:, 0].max()) + 1.0,
            400
        )

        kde_maj = gaussian_kde(val_maj)(x_grid)
        kde_min = gaussian_kde(val_min)(x_grid)
        kde_syn = gaussian_kde(val_syn)(x_grid)

        ax_density.plot(x_grid, kde_maj, color=COLOR_MAJ, linestyle="--", linewidth=2.0, label="Majority Density")
        ax_density.fill_between(x_grid, kde_maj, color=COLOR_MAJ, alpha=0.2)

        ax_density.plot(x_grid, kde_min, color=COLOR_REAL_MIN, linestyle="-", linewidth=2.2, label="Real Minority Density")
        ax_density.fill_between(x_grid, kde_min, color=COLOR_REAL_MIN, alpha=0.25)

        ax_density.plot(x_grid, kde_syn, color=COLOR_SYN_UNIFORM, linestyle="-", linewidth=2.5, label="Synthetic Density")
        ax_density.fill_between(x_grid, kde_syn, color=COLOR_SYN_UNIFORM, alpha=0.3)

        ax_density.set_title("Feature-Density Comparison", fontsize=12, fontweight="bold", pad=8)
        ax_density.set_xlabel(f"Latent Coordinate (PCA-1)", fontsize=10.5)
        ax_density.set_ylabel("Probability Density", fontsize=10.5)
        ax_density.grid(True, linestyle="--", alpha=0.5)
        ax_density.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

        fig.suptitle(f"{m_name} ({cfg['name']})", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()

        out_plot = os.path.join(comb_dir, f"{prefix}_{m_key}_scatter_and_distribution.png")
        plt.savefig(out_plot, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved 2-panel plot: {out_plot}")

    # 2. Stopping Criteria Kinetics Plot (for Adaptive Methods 1-4)
    kin_csv = os.path.join(ds_root, "results", "exp20_generative_stopping_summary.csv")
    if os.path.exists(kin_csv):
        df_kin = pd.read_csv(kin_csv)
        adaptive_kin = df_kin[df_kin["method"].str.contains("Method")]
        if not adaptive_kin.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            m_labels = adaptive_kin["method"].tolist()
            yields = adaptive_kin["yield_pct"].tolist()
            syns = adaptive_kin["synthetic_generated"].tolist()

            x = np.arange(len(m_labels))
            ax.bar(x, yields, color="#2b8a3e", alpha=0.85, width=0.45, label="Equilibrium Acceptance Yield (%)")
            ax.axhline(15.0, color="#d32f2f", linestyle="--", linewidth=2.0, label="Equilibrium Threshold alpha_min = 15%")
            ax.set_xticks(x)
            ax.set_xticklabels([m.split("(")[1].replace(")", "") for m in m_labels], fontsize=10)
            ax.set_ylabel("Batch Yield (%)", fontsize=11)
            ax.set_title(f"3-Tier Intrinsic Stopping Kinetics & Equilibrium Yield ({cfg['name']})", fontsize=12, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.6)
            ax.legend(loc="upper right", fontsize=9.5)
            plt.tight_layout()

            kin_plot_path = os.path.join(kin_dir, "exp20_stopping_criteria_kinetics.png")
            plt.savefig(kin_plot_path, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  ✓ Saved stopping kinetics plot: {kin_plot_path}")

if __name__ == "__main__":
    for cfg in DATASET_CONFIGS:
        generate_exp17_style_plots(cfg)
    print("\n[SUCCESS] Exp 17/18-style publication plots generated for all datasets!")
