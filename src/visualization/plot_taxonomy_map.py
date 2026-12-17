import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
from matplotlib.lines import Line2D

csv_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Final_Verified_Research_Package", "data_tables", "standardized_consensus_macro_f1_and_relative_improvement.csv")
df = pd.read_csv(csv_path)

fig, ax = plt.subplots(figsize=(13.5, 8.2), dpi=300)

c_blue   = '#1f77b4' # Category I (M1 Euclidean)
c_orange = '#ff7f0e' # Category II (M2 Cosine)
c_green  = '#2ca02c' # Category III (M3 Orthogonal)
c_red    = '#d62728' # Category IV (M4 Blended)

# Background Zones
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
    x_val = r['neighbour_cosine_sim']
    y_val = r['consensus_overlap_pct']
    ax.scatter(x_val, y_val, s=250, c=c, edgecolors='black', linewidth=1.8, marker='o', zorder=6)
    
    dx = 0.012; dy = -0.4
    if r['dataset'] == 'MNIST': dy = 0.65; dx = 0.012
    elif r['dataset'] == 'Fashion-MNIST': dy = 0.65; dx = -0.020
    elif r['dataset'] == 'Caltech-101': dy = -1.05; dx = 0.012
    elif r['dataset'] == 'GTSRB': dy = -1.00; dx = 0.015
    elif r['dataset'] == 'Oxford Flowers 17': dy = 0.65; dx = 0.012
    elif r['dataset'] == 'CIFAR-10': dy = 0.55; dx = -0.080
    elif r['dataset'] == 'Kaggle Cats & Dogs': dy = -0.75; dx = 0.015
    elif r['dataset'] == 'CarDD': dy = -0.85; dx = 0.012
    elif r['dataset'] == 'EuroSAT RGB': dy = 0.55; dx = 0.012
    
    label_txt = f"{r['dataset']}\n[Top: {m} | {y_val:.2f}%]"
    ax.annotate(label_txt, (x_val + dx, y_val + dy),
                fontsize=8.8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='white', alpha=0.92, edgecolor=c, linewidth=1.4),
                zorder=7)

# In-zone annotations
ax.text(0.65, 16.5, r'CATEGORY I REGIME' + '\n' + r'(M1 Euclidean: Heavy Overlap $\geq 10\%$)', color=c_blue, fontsize=9.5, fontweight='bold', ha='center', va='center')
ax.text(0.65, 7.5, r'CATEGORY II REGIME' + '\n' + r'(M2 Cosine: Directional Manifold $4\% \leq \mathcal{O} < 10\%$)', color=c_orange, fontsize=9.5, fontweight='bold', ha='center', va='center')
ax.text(0.65, 0.0, r'CATEGORY III REGIME (M3 Orthogonal: Clean Margins $\mathcal{O} < 4\%$)', color=c_green, fontsize=9.5, fontweight='bold', ha='center', va='center')
ax.text(0.40, 7.5, r'CATEGORY III REGIME' + '\n' + r'(M3 Orthogonal: Diffuse $\bar{S}_{cos} < 0.52$)', color=c_green, fontsize=9.5, fontweight='bold', ha='center', va='center')
ax.text(0.87, 5.0, r'CATEGORY IV REGIME' + '\n' + r'(M4 Blended: Coherent $\bar{S}_{cos} \geq 0.78$)', color=c_red, fontsize=9.5, fontweight='bold', ha='center', va='center')

ax.set_title('Standardized Dataset Archetype Taxonomy Map: Latent Geometry Governs Optimal Oversampling\n' +
             '(Consensus Boundary Overlap Eliminates Boundary Artifacts Across All 9 Benchmarks)', fontsize=12, fontweight='bold', pad=15)
ax.set_xlabel(r'Minority Neighbor Cosine Similarity (Angular Coherence $\bar{S}_{cos}$)', fontweight='bold', fontsize=11)
ax.set_ylabel(r'Standardized Class Boundary Overlap Index ($\mathcal{O}_{overlap} \%$)', fontweight='bold', fontsize=11)
ax.set_xlim(0.28, 0.96)
ax.set_ylim(-1.0, 18.5)
ax.grid(True, linestyle=':', alpha=0.55, zorder=0)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label=r'Category I: M1 Euclidean (Overlap 12.4% - 15.0%)', markerfacecolor=c_blue, markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label=r'Category II: M2 Cosine (Overlap 5.0% - 6.2%)', markerfacecolor=c_orange, markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label=r'Category III: M3 Orthogonal (Overlap 1.5% - 3.0% or Diffuse)', markerfacecolor=c_green, markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label=r'Category IV: M4 Blended (Overlap 0.8% - 1.33%, MNA $\geq$ 0.84)', markerfacecolor=c_red, markersize=10, markeredgecolor='black'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=8.8, framealpha=0.94)

out_p = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Dataset_Archetype_Generalization", "figures", "figure_all_9_datasets_standardized_taxonomy_map.png")
temp_p = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Dataset_Archetype_Generalization", "figures", "temp_taxonomy.png")
plt.savefig(temp_p, dpi=300, bbox_inches='tight')
plt.close()

if os.path.exists(out_p):
    try: os.remove(out_p)
    except: pass
shutil.move(temp_p, out_p)
shutil.copy2(out_p, os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Final_Verified_Research_Package", "figures", "figure_all_9_datasets_standardized_taxonomy_map.png"))
shutil.copy2(out_p, os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "figures"))
print('Standardized plot generated and synchronized successfully!')
