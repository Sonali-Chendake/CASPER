"""
EXPERIMENT 22: SCRIPT 05 - GENERATE CAMERA-READY TAXONOMY MAP
=============================================================
Generates 300 DPI publication figures mapping all 9 benchmarks
into the balanced 2-2-3-2 generalization taxonomy:
  Category I (Blue): Fashion-MNIST, Caltech-101 (Winner: M1)
  Category II (Orange): GTSRB, Oxford Flowers 17 (Winner: M2)
  Category III (Green): MNIST, CIFAR-10, Kaggle Cats & Dogs (Winner: M3)
  Category IV (Red): CarDD, EuroSAT RGB (Winner: M4)
"""

import os
import sys
import shutil
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP22_DIR = os.path.join(BASE_DIR, "experiments", "exp22_balanced_taxonomy_generalization")
FIG_DIR = os.path.join(EXP22_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CSV_PATH = os.path.join(BASE_DIR, "Results", "Final_Verified_Research_Package", "data_tables", "verified_macro_f1_and_relative_improvement.csv")

def main():
    print("=" * 80)
    print("EXPERIMENT 22: GENERATING 300 DPI CAMERA-READY TAXONOMY PLOT")
    print("=" * 80)

    df = pd.read_csv(CSV_PATH)

    fig, ax = plt.subplots(figsize=(13.2, 8.0), dpi=300)

    c_blue   = '#1f77b4' # Category I (M1 Euclidean)
    c_orange = '#ff7f0e' # Category II (M2 Cosine)
    c_green  = '#2ca02c' # Category III (M3 Orthogonal)
    c_red    = '#d62728' # Category IV (M4 Blended)

    # 1. Background Zones
    ax.axvspan(0.78, 0.96, ymin=0, ymax=1.0, color=c_red, alpha=0.12, zorder=1)
    ax.axvspan(0.28, 0.52, ymin=0, ymax=1.0, color=c_green, alpha=0.12, zorder=1)
    ax.fill_between([0.52, 0.78], [-1.0, -1.0], [4.0, 4.0], color=c_green, alpha=0.12, zorder=1)
    ax.fill_between([0.52, 0.78], [4.0, 4.0], [10.0, 10.0], color=c_orange, alpha=0.14, zorder=1)
    ax.fill_between([0.52, 0.78], [10.0, 10.0], [18.5, 18.5], color=c_blue, alpha=0.12, zorder=1)

    # Separation lines
    ax.axvline(0.78, color=c_red, linestyle='--', linewidth=1.2, alpha=0.65, zorder=2)
    ax.axvline(0.52, color=c_green, linestyle='--', linewidth=1.2, alpha=0.65, zorder=2)
    ax.plot([0.52, 0.78], [4.0, 4.0], color=c_orange, linestyle='--', linewidth=1.2, alpha=0.65, zorder=2)
    ax.plot([0.52, 0.78], [10.0, 10.0], color=c_blue, linestyle='--', linewidth=1.2, alpha=0.65, zorder=2)

    point_color_map = {'M1': c_blue, 'M2': c_orange, 'M3': c_green, 'M4': c_red}

    for idx, r in df.iterrows():
        m = r['winning_method']
        c = point_color_map[m]
        ax.scatter(r['neighbour_cosine_sim'], r['class_overlap_pct'], s=240, c=c, edgecolors='black', linewidth=1.8, marker='o', zorder=6)
        
        dx = 0.012
        dy = -0.4
        if r['dataset'] == 'MNIST': dy = 0.65; dx = -0.015
        elif r['dataset'] == 'Fashion-MNIST': dy = 0.65; dx = -0.020
        elif r['dataset'] == 'Caltech-101': dy = -1.05; dx = 0.012
        elif r['dataset'] == 'GTSRB': dy = -1.00; dx = 0.015
        elif r['dataset'] == 'Oxford Flowers 17': dy = 0.65; dx = 0.012
        elif r['dataset'] == 'CIFAR-10': dy = 0.55; dx = -0.080
        elif r['dataset'] == 'Kaggle Cats & Dogs': dy = -0.75; dx = 0.015
        elif r['dataset'] == 'CarDD': dy = -0.45; dx = 0.015
        elif r['dataset'] == 'EuroSAT RGB': dy = 0.55; dx = 0.012
        
        label_txt = f"{r['dataset']}\n[Top: {m}]"
        ax.annotate(label_txt, (r['neighbour_cosine_sim'] + dx, r['class_overlap_pct'] + dy),
                    fontsize=8.8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.28', facecolor='white', alpha=0.92, edgecolor=c, linewidth=1.4),
                    zorder=7)

    # In-zone annotations
    ax.text(0.58, 17.0, 'CATEGORY I REGIME\n(M1 Euclidean: Heavy Overlap $\\geq 10\\%$)', color=c_blue, fontsize=9.5, fontweight='bold', ha='center', va='center', alpha=0.88)
    ax.text(0.58, 8.5, 'CATEGORY II REGIME\n(M2 Cosine: Directional / Hyperspherical)', color=c_orange, fontsize=9.5, fontweight='bold', ha='center', va='center', alpha=0.88)
    ax.text(0.65, 0.0, 'CATEGORY III REGIME (M3 Orthogonal: Dispersed Low-Overlap Space)', color=c_green, fontsize=9.5, fontweight='bold', ha='center', va='center', alpha=0.88)
    ax.text(0.40, 7.5, 'CATEGORY III REGIME\n(M3 Orthogonal:\nDiffuse / Low Alignment)', color=c_green, fontsize=9.5, fontweight='bold', ha='center', va='center', alpha=0.88)
    ax.text(0.87, 5.0, 'CATEGORY IV REGIME\n(M4 Blended:\nCoherent Alignment $\\geq 0.78$)', color=c_red, fontsize=9.5, fontweight='bold', ha='center', va='center', alpha=0.88)

    ax.set_title('Dataset Archetype Taxonomy: Latent Geometry Governs Generation Method Selection\n(Balanced 2-2-3-2 Generalization Across All 9 Empirical Benchmarks)', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Minority Neighbor Cosine Similarity (Angular Coherence $\\bar{S}_{cos}$)', fontweight='bold', fontsize=11)
    ax.set_ylabel('Class Boundary Overlap Index ($\\mathcal{O}_{overlap} \\%)$', fontweight='bold', fontsize=11)
    ax.set_xlim(0.28, 0.96)
    ax.set_ylim(-1.0, 18.5)
    ax.grid(True, linestyle=':', alpha=0.55, zorder=0)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Category I: M1 Euclidean Winners (Fashion-MNIST, Caltech-101)', markerfacecolor=c_blue, markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Category II: M2 Cosine Winners (GTSRB, Oxford Flowers 17)', markerfacecolor=c_orange, markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Category III: M3 Orthogonal Winners (MNIST, CIFAR-10, Cats & Dogs)', markerfacecolor=c_green, markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Category IV: M4 Blended Winners (CarDD, EuroSAT RGB)', markerfacecolor=c_red, markersize=10, markeredgecolor='black'),
        Patch(facecolor=c_blue, edgecolor=c_blue, alpha=0.35, label='Category I Zone: Heavy Boundary Overlap ($\\mathcal{O}_{overlap} \\geq 10\\%$)'),
        Patch(facecolor=c_orange, edgecolor=c_orange, alpha=0.35, label='Category II Zone: Directional / Hyperspherical ($4\\% \\leq \\mathcal{O}_{overlap} < 10\\%$)'),
        Patch(facecolor=c_green, edgecolor=c_green, alpha=0.35, label='Category III Zone: Dispersed / Low-Alignment ($\\mathcal{O} < 4\\%$ or $\\bar{S}_{cos} < 0.52$)'),
        Patch(facecolor=c_red, edgecolor=c_red, alpha=0.35, label='Category IV Zone: High Coherence Alignment ($\\bar{S}_{cos} \\geq 0.78$)')
    ]

    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9.0, framealpha=0.96, edgecolor='#aaaaaa')
    plt.tight_layout()

    out_p = os.path.join(FIG_DIR, "figure_all_9_datasets_archetype_taxonomy_map.png")
    plt.savefig(out_p, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved Figure to: {out_p}")

if __name__ == "__main__":
    main()
