"""
EXPERIMENT 19: STEP 7 - PLOT MASTER VISUALS & DIAGNOSTIC DASHBOARD
==================================================================
Generates publication-quality figures:
  1. Side-by-side 2D PCA & PC1 KDE Density comparison plot (Baseline vs DeepSMOTE vs RAE).
  2. Downstream classification benchmark performance bar chart.
  3. Visual gallery comparing real images vs decoded DeepSMOTE and RAE synthetic images.
Saves figures into plots/.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import gaussian_kde

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
GEN_EMB_DIR = os.path.join(EXP_DIR, "generated_embeddings")
GEN_IMG_DIR = os.path.join(EXP_DIR, "generated_images")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 7 - GENERATING MASTER VISUAL ARTIFACTS")
print("=" * 80)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})

# Load DINOv2 real & RAE synthetic embeddings for 2D PCA
raw_rae = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz"), allow_pickle=True)
rae_emb = raw_rae["embeddings"]
rae_labels = raw_rae["labels"]

X_maj_rae = rae_emb[rae_labels == 0]
X_min_rae = rae_emb[rae_labels == 1]

# Load synthetic RAE embeddings
rae_syn = np.load(os.path.join(GEN_EMB_DIR, "exp19_rae_embeddings.npz"), allow_pickle=True)["embeddings"]

# -----------------------------------------------------------------------------
# FIGURE 1: SIDE-BY-SIDE 2D PCA SCATTER & PC1 DENSITY DISTRIBUTION
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

pca = PCA(n_components=2).fit(rae_emb)
z_maj_2d = pca.transform(X_maj_rae)
z_min_2d = pca.transform(X_min_rae)
z_syn_2d = pca.transform(rae_syn)

# Panel A: Scatter
axes[0].scatter(z_maj_2d[:, 0], z_maj_2d[:, 1], c="#2b5c8f", alpha=0.3, s=25, label="Majority Scratch (500)", edgecolors="none")
axes[0].scatter(z_min_2d[:, 0], z_min_2d[:, 1], c="#d9534f", alpha=0.9, s=45, marker="X", label="Real Tire Flat (75)")
axes[0].scatter(z_syn_2d[:, 0], z_syn_2d[:, 1], c="#5cb85c", alpha=0.6, s=30, label=f"RAE Synthetic ({len(rae_syn)})")

axes[0].set_title("(A) 2D PCA Manifold Projection", fontsize=13, fontweight="bold")
axes[0].set_xlabel("PC 1")
axes[0].set_ylabel("PC 2")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend(loc="upper right", frameon=True)

# Panel B: PC1 Density KDE using scipy gaussian_kde
x_grid = np.linspace(min(z_maj_2d[:, 0].min(), z_syn_2d[:, 0].min()) - 2, max(z_maj_2d[:, 0].max(), z_syn_2d[:, 0].max()) + 2, 200)

kde_maj = gaussian_kde(z_maj_2d[:, 0])(x_grid)
kde_min = gaussian_kde(z_min_2d[:, 0])(x_grid)
kde_syn = gaussian_kde(z_syn_2d[:, 0])(x_grid)

axes[1].plot(x_grid, kde_maj, color="#2b5c8f", label="Majority Scratch", linewidth=2)
axes[1].fill_between(x_grid, kde_maj, color="#2b5c8f", alpha=0.1)

axes[1].plot(x_grid, kde_min, color="#d9534f", label="Real Tire Flat", linewidth=2)
axes[1].fill_between(x_grid, kde_min, color="#d9534f", alpha=0.2)

axes[1].plot(x_grid, kde_syn, color="#5cb85c", label="RAE Synthetic", linewidth=2.0, linestyle="--")

axes[1].set_title("(B) PC1 Latent Feature Density Distribution", fontsize=13, fontweight="bold")
axes[1].set_xlabel("PC 1 Projection Value")
axes[1].set_ylabel("Density")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(loc="upper right", frameon=True)

plt.tight_layout()
fig1_path = os.path.join(PLOTS_DIR, "exp19_side_by_side_scatter_and_density.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"[PLOT] Saved side-by-side scatter and density plot to: {fig1_path}")

# -----------------------------------------------------------------------------
# FIGURE 2: DOWNSTREAM 10-FOLD BENCHMARK PERFORMANCE BAR CHART
# -----------------------------------------------------------------------------
results_summary_path = os.path.join(RESULTS_DIR, "exp19_downstream_summary.csv")
if os.path.exists(results_summary_path):
    df_res = pd.read_csv(results_summary_path)
    
    def extract_mean(val):
        return float(str(val).split("%")[0]) if "%" in str(val) else float(str(val).split(" ")[0]) * 100.0

    df_res["Recall_Val"] = df_res["Minority_Recall"].apply(extract_mean)
    df_res["MacroF1_Val"] = df_res["Macro_F1"].apply(extract_mean)
    df_res["GMean_Val"] = df_res["G_Mean"].apply(extract_mean)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df_res))
    width = 0.25
    
    rects1 = ax.bar(x - width, df_res["Recall_Val"], width, label="Minority Recall", color="#d9534f")
    rects2 = ax.bar(x, df_res["MacroF1_Val"], width, label="Macro-F1 Score", color="#0275d8")
    rects3 = ax.bar(x + width, df_res["GMean_Val"], width, label="Geometric Mean (G-Mean)", color="#5cb85c")
    
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Experiment 19: Downstream 10-Fold ResNet-18 Benchmark (Baseline vs DeepSMOTE vs RAE)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_res["Condition"], fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    
    for rect in rects1 + rects2 + rects3:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
        
    plt.tight_layout()
    fig2_path = os.path.join(PLOTS_DIR, "exp19_downstream_benchmark_bar_chart.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved downstream benchmark bar chart to: {fig2_path}")

# -----------------------------------------------------------------------------
# FIGURE 3: SYNTHETIC DECODED IMAGE SAMPLE MONTAGE
# -----------------------------------------------------------------------------
methods_folders = {
    "DeepSMOTE": os.path.join(GEN_IMG_DIR, "deepsmote"),
    "RAE": os.path.join(GEN_IMG_DIR, "rae"),
}

fig, axes = plt.subplots(len(methods_folders), 5, figsize=(15, 6))

for r_idx, (mlabel, fdir) in enumerate(methods_folders.items()):
    imgs = sorted(glob.glob(os.path.join(fdir, "*.png")))[:5]
    for c_idx in range(5):
        ax = axes[r_idx, c_idx]
        if c_idx < len(imgs):
            img_pil = Image.open(imgs[c_idx])
            ax.imshow(img_pil)
        ax.axis("off")
        if c_idx == 0:
            ax.set_title(mlabel, fontsize=12, fontweight="bold", loc="left")

plt.tight_layout()
fig3_path = os.path.join(PLOTS_DIR, "exp19_decoded_image_gallery_montage.png")
plt.savefig(fig3_path, dpi=300)
plt.close()
print(f"[PLOT] Saved decoded image gallery montage to: {fig3_path}")

print("\n[SUCCESS] Completed all visual artifact generation.")
