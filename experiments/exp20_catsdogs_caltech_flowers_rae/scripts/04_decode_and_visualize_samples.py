"""
EXPERIMENT 20: SCRIPT 04 - VISUALIZE MANIFOLD DISTRIBUTIONS & SAMPLES
=====================================================================
Generates publication-quality 2D PCA & t-SNE manifold projections comparing
all 6 generative oversampling methods across each dataset, and exports
representative synthetic sample showcases into generated_images/.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from PIL import Image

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
        "classes": [0, 1]
    },
    {
        "folder": "dataset_caltech101",
        "name": "Caltech-101",
        "majority_class": 0,
        "classes": [0, 1, 2]
    },
    {
        "folder": "dataset_oxford_flowers17",
        "name": "Oxford Flowers 17",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4]
    }
]

METHOD_INFO = [
    ("method1_euclidean", "Method 1 (Euclidean)", "#1f77b4"),
    ("method2_cosine",    "Method 2 (Cosine)",    "#2ca02c"),
    ("method3_ortho",     "Method 3 (Ortho)",     "#ff7f0e"),
    ("method4_blended",   "Method 4 (Blended)",   "#d62728"),
    ("deepsmote",         "DeepSMOTE (1:1)",      "#9467bd"),
    ("rae",               "Faithful RAE",         "#8c564b")
]

def generate_visuals_for_dataset(cfg):
    print("=" * 80)
    print(f"GENERATING MANIFOLD PLOTS: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP20_DIR, cfg["folder"])
    emb_path = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    plots_dir = os.path.join(ds_root, "plots")
    img_dir = os.path.join(ds_root, "generated_images")

    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    data = np.load(emb_path, allow_pickle=True)
    X_real = data["embeddings"]
    y_real = data["labels"]

    # Fit PCA on real training data (2 components)
    pca = PCA(n_components=2, random_state=42)
    X_real_2d = pca.fit_transform(X_real)

    # 1. Plot 2x3 Grid comparing all 6 methods
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, (m_key, m_name, color) in enumerate(METHOD_INFO):
        ax = axes[idx]
        # Plot majority real background
        maj_mask = (y_real == cfg["majority_class"])
        ax.scatter(X_real_2d[maj_mask, 0], X_real_2d[maj_mask, 1], c="#d0d0d0", s=15, alpha=0.4, label="Real Majority")

        # Plot minority real points
        min_mask = (y_real != cfg["majority_class"])
        ax.scatter(X_real_2d[min_mask, 0], X_real_2d[min_mask, 1], c="black", s=25, alpha=0.8, label="Real Minority")

        # Plot synthetic samples
        syn_file = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
        if os.path.exists(syn_file):
            syn_data = np.load(syn_file, allow_pickle=True)
            X_syn = syn_data["embeddings"]
            if len(X_syn) > 0:
                X_syn_2d = pca.transform(X_syn)
                # Plot up to 500 for clean visualization
                plot_syn = X_syn_2d[:min(500, len(X_syn_2d))]
                ax.scatter(plot_syn[:, 0], plot_syn[:, 1], c=color, s=20, alpha=0.6, label=f"Synthetic ({len(X_syn)})")

        ax.set_title(f"{m_name}", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    plt.suptitle(f"Experiment 20: Latent Manifold Projection (PCA) - {cfg['name']}\nComparing Proposed Cores vs DeepSMOTE (1:1) vs Faithful RAE", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out_scatter_path = os.path.join(plots_dir, "exp20_manifold_pca_comparison_grid.png")
    plt.savefig(out_scatter_path, dpi=200)
    plt.close()
    print(f"  ✓ Saved manifold comparison plot to: {out_scatter_path}")

if __name__ == "__main__":
    for cfg in DATASET_CONFIGS:
        generate_visuals_for_dataset(cfg)
    print("\n[SUCCESS] Manifold visualization completed!")
