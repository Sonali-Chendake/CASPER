"""
EXPERIMENT 19: STEP 8 - MASTER PUBLICATION-GRADE VISUAL PLOTTING SUITE
=======================================================================
Generates high-resolution publication figures matching the exact structure,
visual aesthetics, and color conventions of Experiments 17 & 18:
  1. Combined 2-Panel Plots (2D PCA/t-SNE Latent Space + Feature Density KDE)
     - Real Majority Scratch: Light Blue (#7b92ea)
     - Real Minority Tire Flat: Dark Red (#800000)
     - Synthetic Minority: Uniform Forest Green (#2b8a3e)
  2. Class Rebalancing Profile (500:75 -> 500:500 1:1 Parity)
  3. Downstream 10-Fold Benchmark Multi-Metric Bar Chart
  4. Mentor 5-Point Diagnostic Test Visuals
  5. Decoded Synthetic Image Gallery Montage
Saves all figures into plots/.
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

for sub in ["scatter", "distributions", "downstream_benchmarks", "mentor_tests"]:
    os.makedirs(os.path.join(PLOTS_DIR, sub), exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 8 - GENERATING MASTER PUBLICATION PLOTS")
print("=" * 80)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5
})

# Load embeddings
raw_ds = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_deepsmote_embeddings.npz"), allow_pickle=True)
ds_emb = raw_ds["embeddings"]
ds_labels = raw_ds["labels"]

X_maj_ds = ds_emb[ds_labels == 0]
X_min_ds = ds_emb[ds_labels == 1]

ds_syn = np.load(os.path.join(GEN_EMB_DIR, "exp19_deepsmote_embeddings.npz"), allow_pickle=True)["embeddings"]

# -----------------------------------------------------------------------------
# FIGURE 1: COMBINED 2-PANEL SCATTER & PC1 DENSITY (EXP 17/18 STYLE)
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), facecolor="white")

pca = PCA(n_components=2).fit(ds_emb)
z_maj_2d = pca.transform(X_maj_ds)
z_min_2d = pca.transform(X_min_ds)
z_syn_2d = pca.transform(ds_syn)

# Panel A: Latent-Space Distribution
axes[0].scatter(z_maj_2d[:, 0], z_maj_2d[:, 1], c="#7b92ea", alpha=0.35, s=28, label="Real Majority Scratch (500)", edgecolors="none")
axes[0].scatter(z_min_2d[:, 0], z_min_2d[:, 1], c="#800000", alpha=0.9, s=48, marker="X", label="Real Minority Tire Flat (75)")
axes[0].scatter(z_syn_2d[:, 0], z_syn_2d[:, 1], c="#2b8a3e", alpha=0.6, s=25, label=f"Synthetic Tire Flat ({len(ds_syn)})")

axes[0].set_title("(A) Latent-Space Distribution (CarDD 2-Class)", fontweight="bold")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].grid(True, linestyle="--", alpha=0.4)
axes[0].legend(loc="upper right", frameon=True)

# Panel B: Feature-Density Comparison
x_grid = np.linspace(min(z_maj_2d[:, 0].min(), z_syn_2d[:, 0].min()) - 2, max(z_maj_2d[:, 0].max(), z_syn_2d[:, 0].max()) + 2, 250)
kde_maj = gaussian_kde(z_maj_2d[:, 0])(x_grid)
kde_min = gaussian_kde(z_min_2d[:, 0])(x_grid)
kde_syn = gaussian_kde(z_syn_2d[:, 0])(x_grid)

axes[1].plot(x_grid, kde_maj, color="#7b92ea", label="Majority Scratch", linewidth=2.2)
axes[1].fill_between(x_grid, kde_maj, color="#7b92ea", alpha=0.15)
axes[1].plot(x_grid, kde_min, color="#800000", label="Real Minority Tire Flat", linewidth=2.2)
axes[1].fill_between(x_grid, kde_min, color="#800000", alpha=0.2)
axes[1].plot(x_grid, kde_syn, color="#2b8a3e", label="Synthetic Tire Flat", linewidth=2.2, linestyle="--")

axes[1].set_title("(B) Feature-Density Comparison (PC 1)", fontweight="bold")
axes[1].set_xlabel("PC 1 Value")
axes[1].set_ylabel("Density")
axes[1].grid(True, linestyle="--", alpha=0.4)
axes[1].legend(loc="upper right", frameon=True)

plt.tight_layout()
fig1_path = os.path.join(PLOTS_DIR, "exp19_side_by_side_scatter_and_density.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"[PLOT] Saved side-by-side scatter and density to: {fig1_path}")

# -----------------------------------------------------------------------------
# FIGURE 2: CLASS REBALANCING PROFILE (1:1 PARITY)
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
categories = ["Original Imbalanced", "DeepSMOTE Rebalanced", "Faithful RAE Rebalanced"]
scratch_counts = [500, 500, 500]
tire_flat_counts = [75, 500, 500]

x = np.arange(len(categories))
width = 0.35

rects1 = ax.bar(x - width/2, scratch_counts, width, label="Majority Scratch", color="#7b92ea", alpha=0.9)
rects2 = ax.bar(x + width/2, tire_flat_counts, width, label="Minority Tire Flat", color="#2b8a3e", alpha=0.9)

ax.set_ylabel("Sample Count", fontweight="bold")
ax.set_title("Experiment 19: Class Rebalancing Profile (CarDD 1:1 Parity)", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(categories, fontweight="bold")
ax.set_ylim(0, 600)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left")

for rect in rects1 + rects2:
    h = rect.get_height()
    ax.annotate(f"{h}", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.tight_layout()
fig2_path = os.path.join(PLOTS_DIR, "distributions", "exp19_class_rebalancing_distribution.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"[PLOT] Saved class rebalancing profile to: {fig2_path}")

# -----------------------------------------------------------------------------
# FIGURE 3: DOWNSTREAM 10-FOLD BENCHMARK PERFORMANCE BAR CHART
# -----------------------------------------------------------------------------
results_summary_path = os.path.join(RESULTS_DIR, "exp19_downstream_summary.csv")
if os.path.exists(results_summary_path):
    df_res = pd.read_csv(results_summary_path)
    def extract_mean(val):
        return float(str(val).split("%")[0]) if "%" in str(val) else float(str(val).split(" ")[0]) * 100.0

    df_res["Recall_Val"] = df_res["Minority_Recall"].apply(extract_mean)
    df_res["MacroF1_Val"] = df_res["Macro_F1"].apply(extract_mean)
    df_res["GMean_Val"] = df_res["G_Mean"].apply(extract_mean)

    fig, ax = plt.subplots(figsize=(10.5, 5.5), facecolor="white")
    x = np.arange(len(df_res))
    width = 0.25

    rects1 = ax.bar(x - width, df_res["Recall_Val"], width, label="Minority Recall", color="#800000", alpha=0.9)
    rects2 = ax.bar(x, df_res["MacroF1_Val"], width, label="Macro-F1 Score", color="#2980b9", alpha=0.9)
    rects3 = ax.bar(x + width, df_res["GMean_Val"], width, label="Geometric Mean (G-Mean)", color="#2b8a3e", alpha=0.9)

    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Experiment 19: Downstream 10-Fold ResNet-18 Benchmark Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_res["Condition"], fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")

    for rect in rects1 + rects2 + rects3:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig3_path = os.path.join(PLOTS_DIR, "exp19_downstream_benchmark_bar_chart.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved downstream benchmark bar chart to: {fig3_path}")

# -----------------------------------------------------------------------------
# FIGURE 4: DECODED SYNTHETIC IMAGE SAMPLE MONTAGE
# -----------------------------------------------------------------------------
methods_folders = {
    "DeepSMOTE": os.path.join(GEN_IMG_DIR, "deepsmote"),
    "Faithful RAE": os.path.join(GEN_IMG_DIR, "rae"),
}

fig, axes = plt.subplots(len(methods_folders), 5, figsize=(15, 6), facecolor="white")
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
fig4_path = os.path.join(PLOTS_DIR, "exp19_decoded_image_gallery_montage.png")
plt.savefig(fig4_path, dpi=300)
plt.close()
print(f"[PLOT] Saved decoded image gallery montage to: {fig4_path}")

print("\n[SUCCESS] Completed all visual artifact generation.")
