"""
EXPERIMENT 17: COMBINED SCATTER AND DISTRIBUTION PLOTS
======================================================
Generates 2-panel figures (Left: 2D PCA Scatter, Right: PC1 Density KDE)
matching the exact visual layout and aesthetics of Experiment 7 and Experiment 14 reference style:
  - Panel 1: PC1 vs PC2 Projection
      • Majority Scratch: light blue circular dots (#7b92ea, alpha=0.35, s=22)
      • Real Minority Tire Flat: dark red 'x' markers (#800000, s=60, lw=2.2)
      • Synthetic Minority: green dots (#2b8a3e, alpha=0.55, s=20)
  - Panel 2: PC1 Position vs Density KDE Curves
      • Real Class 1 (Tire Flat): dark red curve + fill (#800000, lw=2.5, alpha=0.15)
      • Synthetic Minority: green curve + fill (#2b8a3e, lw=2.5, alpha=0.15)

CRITICAL REQUIREMENT:
All 4 methods share EXACTLY identical coordinate axes limits and tick points
for both the scatter and distribution panels.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import gaussian_kde

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB_DIR = os.path.join(BASE_DIR, "embeddings")
GEN_EMB_DIR = os.path.join(BASE_DIR, "generated_embeddings")
OUT_DIR = os.path.join(BASE_DIR, "plots", "combined_scatter_and_distribution")

os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load Real Embeddings (500 Scratch vs 75 Tire Flat)
raw = np.load(os.path.join(EMB_DIR, "cardd_embeddings.npz"), allow_pickle=True)
X_all = raw["embeddings"].astype(np.float32)
y_all = raw["labels"].astype(np.int32)

X_maj = X_all[y_all == 0]
X_min = X_all[y_all == 1]
n_maj = len(X_maj)
n_min = len(X_min)

print(f"Loaded Real Data: {n_maj} Majority (Scratch) and {n_min} Minority (Tire Flat).")

# 2. Methods Configuration & Data Loading
methods_cfg = [
    {
        "id": 1,
        "name": "Euclidean",
        "short_name": "Euclidean",
        "file": "exp17_method1_euclidean_embeddings.npz",
        "out_filename": "01_method1_euclidean_scatter_and_distribution.png",
        "scatter_title": "Euclidean",
        "dist_title": "Euclidean"
    },
    {
        "id": 2,
        "name": "Cosine",
        "short_name": "Cosine",
        "file": "exp17_method2_cosine_embeddings.npz",
        "out_filename": "02_method2_cosine_scatter_and_distribution.png",
        "scatter_title": "Cosine",
        "dist_title": "Cosine"
    },
    {
        "id": 3,
        "name": "Perpendicular",
        "short_name": "Perpendicular",
        "file": "exp17_method3_perp_embeddings.npz",
        "out_filename": "03_method3_perp_scatter_and_distribution.png",
        "scatter_title": "Perpendicular",
        "dist_title": "Perpendicular"
    },
    {
        "id": 4,
        "name": "Cosine-Perpendicular",
        "short_name": "Cosine-Perpendicular",
        "file": "exp17_method4_blended_embeddings.npz",
        "out_filename": "04_method4_blended_scatter_and_distribution.png",
        "scatter_title": "Cosine-Perpendicular",
        "dist_title": "Cosine-Perpendicular"
    }
]

syn_arrays = []
for m in methods_cfg:
    f_path = os.path.join(GEN_EMB_DIR, m["file"])
    if not os.path.exists(f_path):
        print(f"[WAIT] Synthetic embedding file not ready: {f_path}")
        sys.exit(0)
    arr = np.load(f_path)["embeddings"].astype(np.float32)
    syn_arrays.append(arr)
    print(f"Loaded {m['name']}: {len(arr)} synthetic samples.")

# 3. Fit Global PCA on Real Data
pca = PCA(n_components=2, random_state=42)
pca.fit(X_all)

maj_pca = pca.transform(X_maj)
min_pca = pca.transform(X_min)

syn_pcas = [pca.transform(arr) for arr in syn_arrays]

# Compute Unified Bounds
all_x = np.concatenate([maj_pca[:, 0], min_pca[:, 0]] + [s[:, 0] for s in syn_pcas])
all_y = np.concatenate([maj_pca[:, 1], min_pca[:, 1]] + [s[:, 1] for s in syn_pcas])

margin_x = 0.08 * (all_x.max() - all_x.min())
margin_y = 0.08 * (all_y.max() - all_y.min())

x_lim = (all_x.min() - margin_x, all_x.max() + margin_x)
y_lim = (all_y.min() - margin_y, all_y.max() + margin_y)

# Fit KDE on Real Minority PC1
kde_min = gaussian_kde(min_pca[:, 0])
x_eval = np.linspace(x_lim[0], x_lim[1], 500)
density_min = kde_min(x_eval)

max_densities = [density_min.max()]
for s in syn_pcas:
    kde_s = gaussian_kde(s[:, 0])
    max_densities.append(kde_s(x_eval).max())
dens_ylim = (0.0, max(max_densities) * 1.15)

# Render Combined Plots
for idx, m in enumerate(methods_cfg):
    syn_pca = syn_pcas[idx]
    kde_syn = gaussian_kde(syn_pca[:, 0])
    density_syn = kde_syn(x_eval)

    fig, (ax_scatter, ax_dist) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")
    fig.suptitle(m["name"], fontsize=14, fontweight="bold", y=0.98)

    # Panel 1: Scatter Plot (Latent-Space Distribution)
    ax_scatter.scatter(
        maj_pca[:, 0], maj_pca[:, 1],
        c="#7b92ea", alpha=0.35, s=24, edgecolors="none",
        label=f"Real Class 0: Scratch (n={n_maj})"
    )
    ax_scatter.scatter(
        min_pca[:, 0], min_pca[:, 1],
        c="#800000", marker="x", s=65, linewidths=2.2,
        label=f"Real Class 1: Tire Flat (n={n_min})"
    )
    ax_scatter.scatter(
        syn_pca[:, 0], syn_pca[:, 1],
        c="#2b8a3e", alpha=0.60, s=24, edgecolors="none",
        label=f"Synthetic Class 1 ({m['short_name']}, n={len(syn_pca)})"
    )

    ax_scatter.set_title("Latent-Space Distribution", fontsize=12, fontweight="bold", pad=10)
    ax_scatter.set_xlabel("Principal Component 1 (PC1)", fontsize=10)
    ax_scatter.set_ylabel("Principal Component 2 (PC2)", fontsize=10)
    ax_scatter.set_xlim(x_lim)
    ax_scatter.set_ylim(y_lim)
    ax_scatter.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax_scatter.grid(True, linestyle="--", alpha=0.3)

    # Panel 2: PC1 Distribution Plot (Feature-Density Comparison)
    ax_dist.plot(x_eval, density_min, color="#800000", linewidth=2.5, label="Real Class 1: Tire Flat")
    ax_dist.fill_between(x_eval, density_min, color="#800000", alpha=0.15)

    ax_dist.plot(x_eval, density_syn, color="#2b8a3e", linewidth=2.5, label=f"Synthetic Class 1 ({m['short_name']})")
    ax_dist.fill_between(x_eval, density_syn, color="#2b8a3e", alpha=0.15)

    ax_dist.set_title("Feature-Density Comparison", fontsize=12, fontweight="bold", pad=10)
    ax_dist.set_xlabel("Principal Component 1 (PC1)", fontsize=10)
    ax_dist.set_ylabel("Density", fontsize=10)
    ax_dist.set_xlim(x_lim)
    ax_dist.set_ylim(dens_ylim)
    ax_dist.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax_dist.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(OUT_DIR, m["out_filename"])
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

print("All combined scatter and distribution plots generated successfully.")
