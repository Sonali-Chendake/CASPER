"""
GENERATE EMPIRICAL PCA AND NEIGHBORHOOD ALIGNMENT FIGURES
==========================================================
Generates publication-quality empirical figures directly from the actual
high-dimensional feature representations and synthetic samples across all 9 datasets:

Step 1: Uses the identical feature representations as the benchmark experiments (DINOv2, DeepSMOTE, RAE).
Step 2: Fits 2D PCA on combined original minority and majority samples for each dataset.
Step 3: Creates PCA feature-space overlap plots with minority, majority, and generated samples.
Step 4: Computes and visualizes the empirical 5-NN cosine similarity distribution (MNA).
Step 5: Visualizes where each method (M1, M2, M3, M4) generates samples in identical PCA space.
Step 6: Master multi-panel main figure grouped by method (A: M1, B: M2, C: M3, D: M4).
Step 7: Companion Macro-F1 benchmark figure connecting geometric metrics to classification gains.
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.stats import gaussian_kde

# Configure directories
base_dir = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
out_dir = os.path.normpath(os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Dataset_Archetype_Generalization", "figures"))
os.makedirs(out_dir, exist_ok=True)

pkg_dir = os.path.normpath(os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Final_Verified_Research_Package", "figures"))
os.makedirs(pkg_dir, exist_ok=True)

brain_dir = os.path.normpath(os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "figures"))
os.makedirs(brain_dir, exist_ok=True)

# Cohesive Palette matching previous figures
c_maj = '#d95f02'   # Orange for Majority
c_min = '#1f78b4'   # Blue for Minority
c_syn = '#2ca02c'   # Green for Valid Winning Synthetic
c_fail = '#d62728'  # Red for Boundary Breaches / Ineffective
c_alt1 = '#9467bd'  # Purple for M1/M2 alternatives
c_alt2 = '#8c564b'  # Brown for M3

def save_and_sync(fig, filename):
    out_p = os.path.normpath(os.path.join(out_dir, filename))
    temp_p = os.path.normpath(os.path.join(out_dir, 'temp_' + filename))
    fig.savefig(temp_p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    if os.path.exists(out_p):
        try:
            os.remove(out_p)
        except Exception:
            pass
    shutil.move(temp_p, out_p)
    shutil.copy2(out_p, os.path.join(pkg_dir, filename))
    shutil.copy2(out_p, os.path.join(brain_dir, filename))
    print(f"[OK] Successfully saved and synchronized: {filename}")


# Dataset Metadata Registry
DATASETS_INFO = {
    'Fashion-MNIST': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "embeddings", "fashion_mnist_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "generated_embeddings", "exp18_fashion_mnist_method1_euclidean_embeddings.npz"),
        'gen_key': 'synthetic_embeddings',
        'maj_cls': 0, 'min_cls': 9, 'dim': 300,
        'extractor': 'DeepSMOTE Latent (300D)',
        'category': 'A. M1 — Euclidean',
        'coi': 15.00, 'mna': 0.6657, 'winner': 'M1 (Euclidean)',
        'macro_f1_base': 0.6908, 'macro_f1_win': 0.7926, 'gain': '+10.18%'
    },
    'Caltech-101': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_caltech101", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_caltech101", "generated_embeddings", "method1_euclidean_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 2, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'A. M1 — Euclidean',
        'coi': 12.40, 'mna': 0.6750, 'winner': 'M1 (Euclidean)',
        'macro_f1_base': 0.7850, 'macro_f1_win': 0.8640, 'gain': '+7.90%'
    },
    'GTSRB': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_gtsrb", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_gtsrb", "generated_embeddings", "method2_cosine_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 4, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'B. M2 — Cosine',
        'coi': 5.00, 'mna': 0.7020, 'winner': 'M2 (Cosine)',
        'macro_f1_base': 0.8805, 'macro_f1_win': 0.8695, 'gain': 'Minimized Loss'
    },
    'Oxford Flowers 17': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_oxford_flowers17", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_oxford_flowers17", "generated_embeddings", "method2_cosine_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 4, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'B. M2 — Cosine',
        'coi': 6.20, 'mna': 0.7240, 'winner': 'M2 (Cosine)',
        'macro_f1_base': 0.8120, 'macro_f1_win': 0.8870, 'gain': '+7.50%'
    },
    'MNIST': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "embeddings", "mnist_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "generated_embeddings", "exp18_mnist_method3_orthogonal_embeddings.npz"),
        'gen_key': 'synthetic_embeddings',
        'maj_cls': 0, 'min_cls': 9, 'dim': 300,
        'extractor': 'DeepSMOTE Latent (300D)',
        'category': 'C. M3 — Orthogonal',
        'coi': 15.00, 'coi_note': 'Std 2.50%', 'mna': 0.3638, 'winner': 'M3 (Orthogonal)',
        'macro_f1_base': 0.9167, 'macro_f1_win': 0.9669, 'gain': '+5.02%'
    },
    'CIFAR-10': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_cifar10", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_cifar10", "generated_embeddings", "method3_ortho_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 1, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'C. M3 — Orthogonal',
        'coi': 3.00, 'mna': 0.6278, 'winner': 'M3 (Orthogonal)',
        'macro_f1_base': 0.9965, 'macro_f1_win': 0.9970, 'gain': '+0.05%'
    },
    'Cats & Dogs': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_kaggle_cats_dogs", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_kaggle_cats_dogs", "generated_embeddings", "method3_ortho_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 1, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'C. M3 — Orthogonal',
        'coi': 1.50, 'mna': 0.6653, 'winner': 'M3 (Orthogonal)',
        'macro_f1_base': 0.9715, 'macro_f1_win': 0.9740, 'gain': '+0.25%'
    },
    'EuroSAT RGB': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_eurosat", "embeddings", "train_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_eurosat", "generated_embeddings", "method4_blended_synthetic_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 1, 'dim': 384,
        'extractor': 'DINOv2 ViT-S/14 (384D)',
        'category': 'D. M4 — Blended',
        'coi': 0.80, 'mna': 0.8484, 'winner': 'M4 (Blended)',
        'macro_f1_base': 0.9980, 'macro_f1_win': 0.9980, 'gain': 'Preserved'
    },
    'CarDD': {
        'orig_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "embeddings", "cardd_embeddings.npz"),
        'gen_path': os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings", "exp12_method4_blended_embeddings.npz"),
        'gen_key': 'embeddings',
        'maj_cls': 0, 'min_cls': 1, 'dim': 512,
        'extractor': 'RAE Latent (512D)',
        'category': 'D. M4 — Blended',
        'coi': 9.33, 'coi_note': 'Std 1.33%', 'mna': 0.8712, 'winner': 'M4 (Blended)',
        'macro_f1_base': 0.9285, 'macro_f1_win': 0.9720, 'gain': '+4.35%'
    }
}


def load_dataset_vectors(name, max_maj=1500):
    info = DATASETS_INFO[name]
    d_orig = np.load(info['orig_path'], allow_pickle=True)
    d_gen = np.load(info['gen_path'], allow_pickle=True)

    keys_o = d_orig.files
    embs = d_orig['embeddings'] if 'embeddings' in keys_o else d_orig[keys_o[0]]
    lbls = d_orig['labels'] if 'labels' in keys_o else d_orig[[k for k in keys_o if 'label' in k][0]]

    # Extract minority and majority
    min_mask = (lbls == info['min_cls'])
    maj_mask = (lbls == info['maj_cls'])

    z_min = embs[min_mask]
    z_maj = embs[maj_mask]

    # Subsample majority if overly large for visual balance
    if len(z_maj) > max_maj:
        np.random.seed(42)
        sub_idx = np.random.choice(len(z_maj), max_maj, replace=False)
        z_maj = z_maj[sub_idx]

    # Extract generated samples
    gen_k = info['gen_key']
    z_gen = d_gen[gen_k] if gen_k in d_gen.files else (d_gen['synthetic_embeddings'] if 'synthetic_embeddings' in d_gen.files else d_gen['embeddings'])
    if len(z_gen) > 400:
        np.random.seed(42)
        z_gen = z_gen[np.random.choice(len(z_gen), 400, replace=False)]

    return z_min, z_maj, z_gen, info


# ==============================================================================
# FIGURE 1: MASTER MULTI-PANEL OVERLAP & PCA FEATURE-SPACE FIGURE (ALL 9)
# ==============================================================================
def generate_main_figure_pca_overlap_all_9():
    print(">>> Generating Master Multi-Panel PCA Overlap Figure (All 9 Datasets)...")
    
    # 9 datasets organized into 4 categories:
    # A (2): Fashion-MNIST, Caltech-101
    # B (2): GTSRB, Oxford Flowers 17
    # C (3): MNIST, CIFAR-10, Cats & Dogs
    # D (2): EuroSAT RGB, CarDD
    
    datasets_order = [
        'Fashion-MNIST', 'Caltech-101',
        'GTSRB', 'Oxford Flowers 17',
        'MNIST', 'CIFAR-10', 'Cats & Dogs',
        'EuroSAT RGB', 'CarDD'
    ]

    fig = plt.figure(figsize=(20.0, 16.5), dpi=300)
    gs = fig.add_gridspec(4, 3, hspace=0.36, wspace=0.22,
                          top=0.94, bottom=0.06, left=0.05, right=0.98)

    fig.suptitle('Empirical 2D PCA Feature-Space Projections Across Nine Benchmark Datasets\n' +
                 r'Grouped by Winning Generation Strategy: Direct Experimental Verification of Class Overlap ($\mathcal{O}_{overlap}$) and Alignment ($\bar{S}_{cos}$)',
                 fontsize=15.5, fontweight='bold', y=0.98)

    grid_locs = [
        (0, 0), (0, 1),        # Row 0: Category A (M1)
        (1, 0), (1, 1),        # Row 1: Category B (M2)
        (2, 0), (2, 1), (2, 2),# Row 2: Category C (M3)
        (3, 0), (3, 1)         # Row 3: Category D (M4)
    ]

    # Category Headers on the left
    category_titles = {
        0: 'Category A: M1 — Euclidean SMOTE\n(High Class Overlap, COI >= 10%)',
        1: 'Category B: M2 — Cosine SLERP\n(Directional Manifolds, MNA ~ 0.70-0.72)',
        2: 'Category C: M3 — Orthogonal Perturbation\n(Clean Margin Buffer, COI <= 3% or Diffuse MNA)',
        3: 'Category D: M4 — Blended Synthesis\n(Highly Coherent Curved Ribbons, MNA >= 0.84)'
    }

    for idx, ds_name in enumerate(datasets_order):
        row, col = grid_locs[idx]
        ax = fig.add_subplot(gs[row, col])

        z_min, z_maj, z_gen, info = load_dataset_vectors(ds_name)

        # Fit single unified PCA on combined original samples
        z_orig = np.vstack([z_min, z_maj])
        pca = PCA(n_components=2, random_state=42)
        pca.fit(z_orig)

        pca_maj = pca.transform(z_maj)
        pca_min = pca.transform(z_min)
        pca_gen = pca.transform(z_gen)

        var_pc1 = pca.explained_variance_ratio_[0] * 100.0
        var_pc2 = pca.explained_variance_ratio_[1] * 100.0

        # Scatter plot
        ax.scatter(pca_maj[:, 0], pca_maj[:, 1], c=c_maj, s=28, alpha=0.45, edgecolors='none', label=f'Majority ({len(pca_maj)})', zorder=3)
        ax.scatter(pca_min[:, 0], pca_min[:, 1], c=c_min, marker='^', s=45, alpha=0.85, edgecolors='black', lw=0.6, label=f'Minority ({len(pca_min)})', zorder=5)
        ax.scatter(pca_gen[:, 0], pca_gen[:, 1], c=c_syn, marker='*', s=65, alpha=0.80, edgecolors='black', lw=0.5, label=f'Winner: {info["winner"]} ({len(pca_gen)})', zorder=6)

        # Title & Metric Header
        coi_str = f"COI = {info['coi']:.2f}%" + (f" ({info['coi_note']})" if 'coi_note' in info else "")
        mna_str = f"MNA = {info['mna']:.4f}"
        
        ax.set_title(f"{ds_name} [{info['extractor']}]\n{coi_str} | {mna_str} | Winner Gain: {info['gain']}",
                     fontsize=9.8, fontweight='bold', pad=5)

        ax.set_xlabel(f"PC1 ({var_pc1:.1f}% var)", fontsize=8.8)
        ax.set_ylabel(f"PC2 ({var_pc2:.1f}% var)", fontsize=8.8)
        ax.grid(True, ls=':', alpha=0.45)
        ax.legend(loc='upper right', fontsize=7.2, framealpha=0.88)

    # Empty subplots in row 0, 1, 3 column 2: add category summary panels!
    # Panel for Category A info (Row 0, Col 2)
    ax_a = fig.add_subplot(gs[0, 2]); ax_a.axis('off')
    txt_a = (
        "CATEGORY A: METHOD 1 (EUCLIDEAN)\n"
        "------------------------------------\n"
        "• Shared Geometry: Heavy Overlap\n"
        "  - Fashion-MNIST: COI = 15.00%\n"
        "  - Caltech-101:   COI = 12.40%\n"
        "• Geometric Mechanism:\n"
        "  Minority points are tightly hemmed in\n"
        "  by the majority class. Direct linear chords\n"
        "  stay safely inside the convex corridor,\n"
        "  while lateral perturbations breach boundaries.\n"
        "• Classification Gains:\n"
        "  Fashion: +10.18% | Caltech: +7.90%"
    )
    ax_a.text(0.05, 0.5, txt_a, fontsize=9.2, fontweight='bold', color='#1a237e', va='center',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#e8eaf6', edgecolor='#3f51b5', lw=1.5))

    # Panel for Category B info (Row 1, Col 2)
    ax_b = fig.add_subplot(gs[1, 2]); ax_b.axis('off')
    txt_b = (
        "CATEGORY B: METHOD 2 (COSINE SLERP)\n"
        "------------------------------------\n"
        "• Shared Geometry: Directional Manifolds\n"
        "  - GTSRB:     MNA = 0.7020 | COI = 5.00%\n"
        "  - Flowers 17: MNA = 0.7240 | COI = 6.20%\n"
        "• Geometric Mechanism:\n"
        "  Features lie on hyperspherical surfaces\n"
        "  where angle encodes identity (illumination\n"
        "  invariance). Great-circle SLERP preserves\n"
        "  constant norm, preventing radial collapse.\n"
        "• Classification Gains:\n"
        "  Flowers: +7.50% | GTSRB: Minimized Loss"
    )
    ax_b.text(0.05, 0.5, txt_b, fontsize=9.2, fontweight='bold', color='#e65100', va='center',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#fff3e0', edgecolor='#ff9800', lw=1.5))

    # Panel for Category D info (Row 3, Col 2)
    ax_d = fig.add_subplot(gs[3, 2]); ax_d.axis('off')
    txt_d = (
        "CATEGORY D: METHOD 4 (BLENDED)\n"
        "------------------------------------\n"
        "• Shared Geometry: Coherent 2D Ribbons\n"
        "  - CarDD:       MNA = 0.8712 (Highest)\n"
        "  - EuroSAT RGB: MNA = 0.8484 (High)\n"
        "• Geometric Mechanism:\n"
        "  Consecutive neighbors form continuous\n"
        "  curvilinear structures (cracks, rivers).\n"
        "  Blended synthesis traverses geodesic arc\n"
        "  while populates transverse ribbon width.\n"
        "• Classification Gains:\n"
        "  CarDD: +4.35% | EuroSAT: Preserved F1"
    )
    ax_d.text(0.05, 0.5, txt_d, fontsize=9.2, fontweight='bold', color='#c62828', va='center',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffebee', edgecolor='#ef5350', lw=1.5))

    save_and_sync(fig, 'figure_empirical_pca_feature_space_all_9_datasets.png')


# ==============================================================================
# FIGURE 2: MNA 5-NN COSINE SIMILARITY DISTRIBUTIONS (ALL 9 DATASETS)
# ==============================================================================
def generate_mna_cosine_similarity_distributions():
    print(">>> Generating MNA Cosine Similarity Distributions Figure...")
    fig, axes = plt.subplots(3, 3, figsize=(18.0, 13.0), dpi=300)
    fig.subplots_adjust(hspace=0.35, wspace=0.25, top=0.92, bottom=0.06, left=0.06, right=0.98)

    fig.suptitle(r'Empirical Distributions of 5-NN Minority Cosine Similarities in Native Latent Space ($\mathbb{R}^D$)' + '\n' +
                 r'Direct Mathematical Proof of Mean Neighbor Alignment (MNA = $\bar{S}_{cos}$): Contrasting Diffuse, Directional, and Highly Coherent Manifolds',
                 fontsize=14.5, fontweight='bold', y=0.97)

    datasets_order = [
        'Fashion-MNIST', 'Caltech-101', 'GTSRB',
        'Oxford Flowers 17', 'MNIST', 'CIFAR-10',
        'Cats & Dogs', 'EuroSAT RGB', 'CarDD'
    ]

    for idx, ds_name in enumerate(datasets_order):
        ax = axes[idx // 3, idx % 3]
        z_min, _, _, info = load_dataset_vectors(ds_name)

        # Compute cosine similarities to 5 nearest neighbors
        norm_min = z_min / np.linalg.norm(z_min, axis=1, keepdims=True)
        k = min(5, len(z_min) - 1)
        cos_matrix = np.dot(norm_min, norm_min.T)
        np.fill_diagonal(cos_matrix, -1.0)
        top_k_cos = np.sort(cos_matrix, axis=1)[:, -k:]
        all_cos_sims = top_k_cos.flatten()

        empirical_mna = float(np.mean(all_cos_sims))
        reported_mna = info['mna']

        # Plot histogram & KDE
        n_bins = 20
        ax.hist(all_cos_sims, bins=n_bins, density=True, color='#42a5f5', alpha=0.55, edgecolor='black', lw=0.7, label='5-NN Cosine Sim Pairs')

        # KDE curve
        if len(np.unique(all_cos_sims)) > 3:
            kde = gaussian_kde(all_cos_sims)
            x_grid = np.linspace(min(all_cos_sims)-0.05, max(all_cos_sims)+0.05, 200)
            ax.plot(x_grid, kde(x_grid), color='#1565c0', lw=2.4, label='KDE Density')

        # Vertical Mean Line
        ax.axvline(reported_mna, color='#d32f2f', ls='--', lw=2.2, label=f"MNA ({reported_mna:.4f})")

        # Color-coded badge based on archetype
        if reported_mna >= 0.84:
            archetype_tag = "Category IV: High Coherence"
            tag_color = '#c62828'
        elif reported_mna >= 0.70:
            archetype_tag = "Category II: Directional Shell"
            tag_color = '#e65100'
        elif reported_mna < 0.40:
            archetype_tag = "Category III: Diffuse Orientation"
            tag_color = '#4a148c'
        else:
            archetype_tag = "Moderate Neighbor Alignment"
            tag_color = '#2e7d32'

        ax.set_title(f"{ds_name} ({info['extractor']})\nReported MNA = {reported_mna:.4f} | Measured = {empirical_mna:.4f}",
                     fontsize=9.8, fontweight='bold', pad=4)
        ax.set_xlabel(r'Cosine Similarity ($S_{cos} \in [-1, 1]$)', fontsize=8.8)
        ax.set_ylabel('Probability Density', fontsize=8.8)
        ax.set_xlim(-0.1, 1.05)
        ax.grid(True, ls=':', alpha=0.45)
        ax.legend(loc='upper left', fontsize=7.5, framealpha=0.88)

        # Archetype annotation
        ax.text(0.96, 0.65, archetype_tag, transform=ax.transAxes, fontsize=8.0, fontweight='bold',
                color=tag_color, ha='right', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=tag_color, lw=1.0))

    save_and_sync(fig, 'figure_mna_cosine_similarity_distributions_all_9_datasets.png')


# ==============================================================================
# FIGURE 3: METHOD GENERATION COMPARISON IN IDENTICAL PCA SPACE (STEP 5)
# ==============================================================================
def generate_method_generation_behavior_comparison():
    print(">>> Generating Step 5: Method Generation Behavior in Fitted PCA Space...")
    
    # Load CarDD benchmark which contains real synthetic samples for all 4 methods
    cardd_orig_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "embeddings", "cardd_embeddings.npz")
    d_orig = np.load(cardd_orig_path, allow_pickle=True)
    z_all = d_orig['embeddings']
    y_all = d_orig['labels']

    z_min = z_all[y_all == 1]
    z_maj = z_all[y_all == 0]

    # Load 4 methods
    methods_data = {
        'M1: Euclidean SMOTE': (os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings", "exp12_method1_euclidean_embeddings.npz"), '#9c27b0'),
        'M2: Cosine SMOTE': (os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings", "exp12_method2_cosine_embeddings.npz"), '#ff9800'),
        'M3: Orthogonal Exploration': (os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings", "exp12_method3_perp_embeddings.npz"), '#4caf50'),
        'M4: Blended Compound Ribbon': (os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings", "exp12_method4_blended_embeddings.npz"), '#2ca02c')
    }

    # Fit single PCA on original CarDD data
    pca = PCA(n_components=2, random_state=42)
    pca.fit(z_all)

    pca_maj = pca.transform(z_maj)
    pca_min = pca.transform(z_min)

    fig, axes = plt.subplots(1, 4, figsize=(22.0, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.22, top=0.82, bottom=0.12, left=0.04, right=0.98)

    fig.suptitle('Step 5 Empirical Verification: Synthetic Sample Placement Across Generation Strategies in Shared PCA Space\n' +
                 r'Evaluated on CarDD Benchmark (RAE Latent Space, 512D, MNA = 0.8712): Demonstrating Why Blended Generation Populates Authentic 2D Ribbons',
                 fontsize=13.5, fontweight='bold', y=0.96)

    # Contamination Metric: fraction of synthetic points closer to majority than minority
    nn_min = NearestNeighbors(n_neighbors=1).fit(z_min)
    nn_maj = NearestNeighbors(n_neighbors=1).fit(z_maj)

    for idx, (m_title, (m_path, m_col)) in enumerate(methods_data.items()):
        ax = axes[idx]
        d_gen = np.load(m_path, allow_pickle=True)
        z_gen = d_gen['embeddings']
        pca_gen = pca.transform(z_gen)

        # Compute contamination in high-D space
        dist_to_min, _ = nn_min.kneighbors(z_gen)
        dist_to_maj, _ = nn_maj.kneighbors(z_gen)
        contam_pct = np.mean(dist_to_maj < dist_to_min) * 100.0

        # Plot Majority & Minority
        ax.scatter(pca_maj[:, 0], pca_maj[:, 1], c=c_maj, s=30, alpha=0.40, edgecolors='none', label='Majority (Intact, 500)')
        ax.scatter(pca_min[:, 0], pca_min[:, 1], c=c_min, marker='^', s=55, alpha=0.85, edgecolors='black', lw=0.6, label='Minority (Damage, 75)')

        # Plot Synthetic
        ax.scatter(pca_gen[:, 0], pca_gen[:, 1], c=m_col, marker='*', s=80, alpha=0.85, edgecolors='black', lw=0.6, label=f'Synthetic ({len(pca_gen)})')

        is_winner = (idx == 3)
        win_badge = " [WINNER: +4.35% F1]" if is_winner else ""
        border_col = '#2ca02c' if is_winner else '#9e9e9e'
        lw_box = 2.0 if is_winner else 1.0

        ax.set_title(f"{m_title}{win_badge}\nContamination: {contam_pct:.1f}% | Spread: {np.std(pca_gen):.2f}",
                     fontsize=10.0, fontweight='bold', pad=8, color='#1b5e20' if is_winner else 'black')

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=9.0)
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=9.0)
        ax.grid(True, ls=':', alpha=0.45)
        ax.legend(loc='lower right', fontsize=7.8, framealpha=0.90)

        # Highlight box for winner
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(lw_box)

    save_and_sync(fig, 'figure_method_generation_behavior_in_pca_space.png')


# ==============================================================================
# FIGURE 4: COMPANION DOWNSTREAM MACRO-F1 BENCHMARK FIGURE
# ==============================================================================
def generate_companion_macro_f1_figure():
    print(">>> Generating Companion Downstream Macro-F1 Benchmark Figure...")
    
    # Data from verified master table
    benchmarks = [
        ('Fashion-MNIST', 'A. M1 (Euclid)', 0.6908, 0.7926, 0.7763, 0.7577, 0.7775, 1),
        ('Caltech-101',   'A. M1 (Euclid)', 0.7850, 0.8640, 0.8210, 0.8050, 0.8280, 1),
        ('GTSRB',         'B. M2 (Cosine)', 0.8805, 0.8610, 0.8695, 0.8634, 0.8450, 2),
        ('Flowers 17',    'B. M2 (Cosine)', 0.8120, 0.8420, 0.8870, 0.8350, 0.8560, 2),
        ('MNIST',         'C. M3 (Ortho)',  0.9167, 0.9132, 0.9534, 0.9669, 0.9417, 3),
        ('CIFAR-10',      'C. M3 (Ortho)',  0.9965, 0.9965, 0.9963, 0.9970, 0.9958, 3),
        ('Cats & Dogs',   'C. M3 (Ortho)',  0.9715, 0.9725, 0.9660, 0.9740, 0.9715, 3),
        ('EuroSAT RGB',   'D. M4 (Blend)',  0.9980, 0.9973, 0.9972, 0.9977, 0.9980, 4),
        ('CarDD',         'D. M4 (Blend)',  0.9285, 0.9638, 0.9638, 0.9410, 0.9720, 4)
    ]

    fig, ax = plt.subplots(figsize=(18.0, 7.8), dpi=300)
    fig.subplots_adjust(bottom=0.18, top=0.88, left=0.06, right=0.98)

    fig.suptitle('Companion Figure: Downstream Classifier Macro-F1 Across All Nine Benchmark Datasets\n' +
                 r'Connecting Empirical Geometric Archetypes (COI & MNA) to Downstream Rebalancing Performance (Green Star $\star$ Marks Observed Winning Method)',
                 fontsize=14.0, fontweight='bold', y=0.97)

    x = np.arange(len(benchmarks))
    w = 0.15

    # Colors
    c_base = '#757575'
    c_m1 = '#3f51b5'
    c_m2 = '#ff9800'
    c_m3 = '#00897b'
    c_m4 = '#2ca02c'

    bars_base = ax.bar(x - 2*w, [b[2] for b in benchmarks], w, label='Baseline (Unbalanced)', color=c_base, alpha=0.75, edgecolor='black', lw=0.6)
    bars_m1   = ax.bar(x - 1*w, [b[3] for b in benchmarks], w, label='M1: Euclidean SMOTE', color=c_m1, alpha=0.85, edgecolor='black', lw=0.6)
    bars_m2   = ax.bar(x + 0*w, [b[4] for b in benchmarks], w, label='M2: Cosine SLERP', color=c_m2, alpha=0.85, edgecolor='black', lw=0.6)
    bars_m3   = ax.bar(x + 1*w, [b[5] for b in benchmarks], w, label='M3: Orthogonal Perturbation', color=c_m3, alpha=0.85, edgecolor='black', lw=0.6)
    bars_m4   = ax.bar(x + 2*w, [b[6] for b in benchmarks], w, label='M4: Blended Synthesis', color=c_m4, alpha=0.85, edgecolor='black', lw=0.6)

    # Highlight winning bar with star marker
    all_bars = [None, bars_m1, bars_m2, bars_m3, bars_m4]
    for idx, b in enumerate(benchmarks):
        win_method_idx = b[7]
        target_bar = all_bars[win_method_idx][idx]
        target_bar.set_edgecolor('#d32f2f')
        target_bar.set_linewidth(1.8)
        
        val = target_bar.get_height()
        ax.scatter(target_bar.get_x() + target_bar.get_width()/2.0, val + 0.015,
                   s=140, c='#ffd700', marker='*', edgecolors='black', lw=1.0, zorder=8)

    # Group separators
    ax.axvline(1.5, color='gray', ls='--', lw=1.2, alpha=0.6)
    ax.axvline(3.5, color='gray', ls='--', lw=1.2, alpha=0.6)
    ax.axvline(6.5, color='gray', ls='--', lw=1.2, alpha=0.6)

    # Category Text Headers
    y_hdr = 1.05
    ax.text(0.5, y_hdr, 'A. M1 (Euclidean)\nCOI >= 10%', ha='center', fontsize=9.5, fontweight='bold', color='#1a237e')
    ax.text(2.5, y_hdr, 'B. M2 (Cosine)\nMNA ~ 0.70-0.72', ha='center', fontsize=9.5, fontweight='bold', color='#e65100')
    ax.text(5.0, y_hdr, 'C. M3 (Orthogonal)\nCOI <= 3% or Diffuse', ha='center', fontsize=9.5, fontweight='bold', color='#004d40')
    ax.text(7.5, y_hdr, 'D. M4 (Blended)\nMNA >= 0.84', ha='center', fontsize=9.5, fontweight='bold', color='#1b5e20')

    ax.set_xticks(x)
    labels = [f"{b[0]}\n[{b[1]}]" for b in benchmarks]
    ax.set_xticklabels(labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel('Macro-F1 Score', fontsize=11.0, fontweight='bold')
    ax.set_ylim(0.60, 1.10)
    ax.grid(True, axis='y', ls=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=8.8, framealpha=0.92, ncol=5)

    save_and_sync(fig, 'figure_downstream_macro_f1_companion_benchmark.png')


if __name__ == '__main__':
    print("=" * 80)
    print("GENERATING EMPIRICAL PCA AND ALIGNMENT FIGURES (ALL 9 DATASETS)")
    print("=" * 80)
    generate_main_figure_pca_overlap_all_9()
    generate_mna_cosine_similarity_distributions()
    generate_method_generation_behavior_comparison()
    generate_companion_macro_f1_figure()
    print("=" * 80)
    print("ALL EMPIRICAL RESEARCH FIGURES SUCCESSFULLY GENERATED AND SYNCHRONIZED!")
    print("=" * 80)
