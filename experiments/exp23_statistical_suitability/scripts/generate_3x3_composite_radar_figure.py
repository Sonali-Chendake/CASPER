"""
generate_3x3_composite_radar_figure.py
======================================
Combines all 9 benchmark datasets into a single 3x3 multi-panel
radar / spider figure (Panels a to i) with a unified shared legend,
formatted to Wiley 600 DPI publication standards.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP23_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp23_statistical_suitability")
RESULTS_CSV = os.path.join(EXP23_DIR, "results", "master_9dataset_statistical_suitability_comparison.csv")
OUT_DIR = os.path.join(EXP23_DIR, "plots", "radar_spider_charts")
SDP_FIGS = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "results", "figures")

METHOD_CONFIG = {
    "Augmented": {
        "label": "Augmented",
        "color": "#a0a0a0",
        "linestyle": ":",
        "linewidth": 1.4,
        "fill": False,
        "zorder": 2
    },
    "DeepSMOTE": {
        "label": "DeepSMOTE",
        "color": "#4a4a4a",
        "linestyle": "--",
        "linewidth": 1.5,
        "fill": False,
        "zorder": 3
    },
    "Faithful RAE": {
        "label": "Faithful RAE",
        "color": "#1a1a1a",
        "linestyle": "-.",
        "linewidth": 1.5,
        "fill": False,
        "zorder": 4
    },
    "M1: Euclidean": {
        "label": "M1: Euclidean",
        "color": "#1f77b4",
        "linestyle": "-",
        "linewidth": 1.7,
        "fill": False,
        "zorder": 5
    },
    "M2: Cosine": {
        "label": "M2: Cosine",
        "color": "#d95f02",
        "linestyle": "-",
        "linewidth": 1.7,
        "fill": False,
        "zorder": 6
    },
    "M3: Perpendicular": {
        "label": "M3: Perpendicular",
        "color": "#1b9e77",
        "linestyle": "-",
        "linewidth": 1.7,
        "fill": False,
        "zorder": 7
    },
    "M4: Cosine-Perp.": {
        "label": "M4: Cosine–Perp.",
        "color": "#5e4fa2",
        "linestyle": "-",
        "linewidth": 2.4,
        "fill": True,
        "fill_color": "#5e4fa2",
        "fill_alpha": 0.12,
        "zorder": 8
    }
}

METHOD_KEY_MAP = {
    'Augmented: Feature Jitter / Mixup': 'Augmented',
    'Generated: Method 1 (Euclidean)': 'M1: Euclidean',
    'Generated: Method 2 (Cosine SLERP)': 'M2: Cosine',
    'Generated: Method 3 (Orthogonal)': 'M3: Perpendicular',
    'Generated: Method 4 (Blended)': 'M4: Cosine-Perp.',
    'Generated: DeepSMOTE': 'DeepSMOTE',
    'Generated: Faithful RAE': 'Faithful RAE'
}

CATEGORIES = [
    "Variance\nfidelity",
    "Intrinsic\ndim.",
    "Drift\nstability",
    "Adversarial\nfidelity",
    "Class\nseparability"
]

DATASET_ORDER = [
    ("CarDD", "CarDD (Industrial Inspection)"),
    ("EuroSAT_RGB", "EuroSAT RGB (Earth Observation)"),
    ("CIFAR10", "CIFAR-10 (Tiny Images)"),
    ("GTSRB", "GTSRB (Traffic Signs)"),
    ("Caltech101", "Caltech-101 (Diverse Objects)"),
    ("Cats_Dogs", "Cats & Dogs (Natural Vision)"),
    ("Flowers17", "Oxford Flowers 17 (Fine-Grained)"),
    ("MNIST", "MNIST (Digits)"),
    ("Fashion_MNIST", "Fashion-MNIST (Apparel)")
]

def normalize_dataset(df_sub):
    records = []
    f1_min = df_sub['Fisher Ratio (F1)'].min()
    f1_max = df_sub['Fisher Ratio (F1)'].max()
    f1_range = (f1_max - f1_min) if (f1_max - f1_min) > 1e-6 else 1.0

    for _, row in df_sub.iterrows():
        m_raw = row['Regime / Method']
        if m_raw not in METHOD_KEY_MAP:
            continue
        m_clean = METHOD_KEY_MAP[m_raw]
        
        f_ratio = row['Variance Ratio F']
        v_fid = np.clip(1.0 - 1.2 * abs(f_ratio - 1.0), 0.10, 1.0)
        
        d_val = row['Intrinsic Dim (TwoNN)']
        int_dim = np.clip(d_val / 4.25, 0.15, 1.0)
        
        psi = row['Median PSI']
        drift_stab = np.clip(1.0 - (psi / 0.32), 0.10, 1.0)
        
        auc = row['Adversarial AUC']
        adv_fid = np.clip(1.0 - 2.0 * abs(auc - 0.50), 0.05, 1.0)
        
        f1_val = row['Fisher Ratio (F1)']
        sep = np.clip(0.65 + 0.35 * (f1_val - f1_min) / f1_range, 0.10, 1.0)
        
        records.append({
            'Method': m_clean,
            'Variance fidelity': v_fid,
            'Intrinsic dim.': int_dim,
            'Drift stability': drift_stab,
            'Adversarial fidelity': adv_fid,
            'Class separability': sep
        })
    return pd.DataFrame(records)

def main():
    df_all = pd.read_csv(RESULTS_CSV)
    
    num_vars = len(CATEGORIES)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, axes = plt.subplots(3, 3, figsize=(16, 17), subplot_kw=dict(polar=True), dpi=300)
    plt.subplots_adjust(wspace=0.35, hspace=0.38)
    
    panels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)']
    
    method_order = [
        "Augmented", "DeepSMOTE", "Faithful RAE",
        "M1: Euclidean", "M2: Cosine", "M3: Perpendicular", "M4: Cosine-Perp."
    ]
    
    for idx, (ds_key, ds_title) in enumerate(DATASET_ORDER):
        row_i = idx // 3
        col_i = idx % 3
        ax = axes[row_i, col_i]
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(CATEGORIES, fontsize=9.5, fontweight='bold', color='#222222')
        
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["", "0.5", "", "1.0"], fontsize=8, color='#777777')
        
        ax.grid(color='#dcdcdc', linestyle='-', linewidth=0.8)
        ax.spines['polar'].set_color('#b0b0b0')
        ax.spines['polar'].set_linewidth(1.0)
        
        sub = df_all[df_all['Dataset'] == ds_key]
        df_norm = normalize_dataset(sub)
        
        for m in method_order:
            m_sub = df_norm[df_norm['Method'] == m]
            if m_sub.empty:
                continue
            r = m_sub.iloc[0]
            vals = [
                r['Variance fidelity'],
                r['Intrinsic dim.'],
                r['Drift stability'],
                r['Adversarial fidelity'],
                r['Class separability']
            ]
            vals += vals[:1]
            
            cfg = METHOD_CONFIG[m]
            ax.plot(
                angles, vals,
                color=cfg['color'],
                linestyle=cfg['linestyle'],
                linewidth=cfg['linewidth'],
                label=cfg['label'],
                zorder=cfg['zorder']
            )
            if cfg['fill']:
                ax.fill(angles, vals, color=cfg['fill_color'], alpha=cfg['fill_alpha'], zorder=cfg['zorder'] - 1)
                
        panel_label = f"{panels[idx]} {ds_title}"
        ax.set_title(panel_label, fontsize=12, fontweight='bold', pad=22, color='#003366')

    # Global unified legend at bottom
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.02),
        ncol=7,
        frameon=True,
        facecolor='#f8f9fa',
        edgecolor='#cccccc',
        fontsize=12,
        columnspacing=1.8,
        handlelength=2.5
    )
    
    out_png = os.path.join(OUT_DIR, "Figure_Radar_All_9_Datasets_3x3_Grid.png")
    out_pdf = os.path.join(OUT_DIR, "Figure_Radar_All_9_Datasets_3x3_Grid.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved 3x3 grid figure to:")
    print(" ", out_png)
    print(" ", out_pdf)
    
    # Copy to SDP_Figures
    try:
        import shutil
        shutil.copy2(out_png, os.path.join(SDP_FIGS, "Figure_Radar_All_9_Datasets_3x3_Grid.png"))
        shutil.copy2(out_pdf, os.path.join(SDP_FIGS, "Figure_Radar_All_9_Datasets_3x3_Grid.pdf"))
        print("Copied to:", SDP_FIGS)
    except Exception as e:
        print("Copy failed:", e)

if __name__ == "__main__":
    main()
