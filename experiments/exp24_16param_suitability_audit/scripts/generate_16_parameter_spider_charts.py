#!/usr/bin/env python3
"""
GENERATE 16-PARAMETER SPIDER / RADAR CHARTS
- Master 3x3 Grid covering all 9 datasets in a single plot
- Master Cross-Dataset Composite 16-Parameter Radar Chart
- Individual 16-Parameter Radar Charts for each of the 9 benchmark datasets
- Clean, publication-grade styling, zero-overlap radial labels, unified scales [0.0, 1.0]
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp24_16param_suitability_audit")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
SPIDER_DIR = os.path.join(PLOTS_DIR, "spider_charts_16_parameters")
os.makedirs(SPIDER_DIR, exist_ok=True)

# 16 Parameter Names and Polar Angles
PARAM_LABELS_16 = [
    "P01: EPV (Mass)",
    "P02: Missing %",
    "P03: MCAR Test",
    "P04: Kurtosis",
    "P05: VIF Collinear",
    "P06: Cond. Number",
    "P07: Imbalance %",
    "P08: Signal AUC",
    "P09: Separability",
    "P10: Label Noise",
    "P11: Leakage Test",
    "P12: Null Control",
    "P13: Overfit Gap",
    "P14: Autocorr.",
    "P15: Drift (PSI)",
    "P16: Adv. Fidelity"
]

METHOD_CONFIGS = {
    "Original Minority": {
        "label": "Original (Real)",
        "color": "#1f77b4", "style": "--", "width": 1.6, "fill": False, "alpha": 0.05
    },
    "Augmented: Mixup + Jitter": {
        "label": "Augmented (Jitter/Mixup)",
        "color": "#ff7f0e", "style": ":", "width": 1.8, "fill": False, "alpha": 0.05
    },
    "Generated: Method 1 (Euclidean)": {
        "label": "M1: Euclidean (SMOTE)",
        "color": "#d62728", "style": "-", "width": 1.8, "fill": False, "alpha": 0.05
    },
    "Generated: Method 2 (Cosine SLERP)": {
        "label": "M2: Cosine SLERP (Ours)",
        "color": "#2ca02c", "style": "-", "width": 1.8, "fill": False, "alpha": 0.05
    },
    "Generated: Method 3 (Orthogonal)": {
        "label": "M3: Orthogonal (Ours)",
        "color": "#17becf", "style": "-", "width": 1.8, "fill": False, "alpha": 0.05
    },
    "Generated: Method 4 (Blended)": {
        "label": "M4: Cosine-Perp. (Proposed)",
        "color": "#542788", "style": "-", "width": 2.8, "fill": True, "fill_color": "#542788", "alpha": 0.16
    },
    "Generated: DeepSMOTE": {
        "label": "DeepSMOTE (Denchev)",
        "color": "#757575", "style": "--", "width": 1.8, "fill": False, "alpha": 0.05
    },
    "Generated: Faithful RAE": {
        "label": "Faithful RAE (SOTA)",
        "color": "#8c564b", "style": "-.", "width": 1.8, "fill": False, "alpha": 0.05
    }
}

def normalize_16_parameters(row: pd.Series) -> list:
    """
    Normalizes all 16 parameters to a rigorous [0.0, 1.0] scale where 1.0 is optimal.
    """
    scores = []
    
    # P01 EPV: target >= 20.0
    epv = float(row.get("P01_EPV", 1.0))
    scores.append(min(1.0, epv / 20.0))
    
    # P02 MISSING: 0.0% is optimal
    miss = float(row.get("P02_MISSING", 0.0))
    scores.append(max(0.0, 1.0 - miss / 20.0))
    
    # P03 MCAR: p > 0.05 is PASS (1.000)
    mcar = float(row.get("P03_MCAR", 1.0))
    scores.append(1.0 if mcar > 0.05 else max(0.0, mcar / 0.05))
    
    # P04 KURT: excess kurtosis <= 3.0 is optimal, penalize extreme values
    kurt = float(row.get("P04_KURT", 2.0))
    scores.append(1.0 / (1.0 + max(0.0, kurt - 3.0) / 10.0))
    
    # P05 VIF: <= 5.0 is optimal
    vif = float(row.get("P05_VIF", 2.0))
    scores.append(1.0 / (1.0 + max(0.0, vif - 1.0) / 10.0))
    
    # P06 COND_NUM: <= 10.0 is optimal, penalize > 30
    cond = float(row.get("P06_COND_NUM", 10.0))
    scores.append(1.0 / (1.0 + max(0.0, cond - 10.0) / 25.0))
    
    # P07 IMBALANCE: target >= 0.40 (balanced)
    imb = float(row.get("P07_IMBALANCE", 0.10))
    scores.append(min(1.0, imb / 0.45))
    
    # P08 SIGNAL: >= 0.70 is strong signal
    sig = float(row.get("P08_SIGNAL", 0.85))
    scores.append(min(1.0, max(0.0, (sig - 0.50) / 0.50)))
    
    # P09 SEPARABLE: R_sep <= 0.60 is separable (lower error ratio is better)
    sep = float(row.get("P09_SEPARABLE", 0.10))
    scores.append(max(0.0, 1.0 - sep))
    
    # P10 LABEL NOISE: < 5.0% is clean
    noise = float(row.get("P10_LABEL_NOISE", 1.0))
    scores.append(max(0.0, 1.0 - noise / 15.0))
    
    # P11 LEAKAGE: < 0.90 is clean
    leak = float(row.get("P11_LEAKAGE", 0.85))
    scores.append(1.0 if leak < 0.90 else max(0.0, 1.0 - (leak - 0.90) / 0.10))
    
    # P12 NULL TEST: |AUC - 0.50| <= 0.035 is chance level
    null_t = float(row.get("P12_NULL_TEST", 0.50))
    scores.append(max(0.0, 1.0 - abs(null_t - 0.50) / 0.10))
    
    # P13 OVERFIT GAP: <= 0.05 is generalizable
    gap = float(row.get("P13_OVERFIT_GAP", 0.02))
    scores.append(max(0.0, 1.0 - max(0.0, gap) / 0.15))
    
    # P14 AUTOCORR: < 0.20 is independent
    auto = float(row.get("P14_AUTOCORR", 0.02))
    scores.append(max(0.0, 1.0 - auto / 0.50))
    
    # P15 PSI: < 0.10 is stable, > 0.25 is severe drift
    psi = float(row.get("P15_PSI", 0.0))
    scores.append(max(0.0, 1.0 - min(1.0, psi / 1.0)))
    
    # P16 ADV AUC: AUC = 0.50 is authentic (score 1.0), AUC = 1.0 is easily detected (score 0.0)
    adv = float(row.get("P16_ADV_AUC", 0.50))
    adv_score = max(0.0, 1.0 - (max(0.50, adv) - 0.50) / 0.50)
    scores.append(adv_score)
    
    return [round(s, 3) for s in scores]

def plot_radar_axis(ax, df_dataset, show_legend=True, title=None, label_size=8.0):
    N = 16
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1] # complete the loop
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    # Draw radial axis labels with generous padding
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(PARAM_LABELS_16, fontsize=label_size, fontweight="bold", color="#222222")
    ax.tick_params(pad=12)
    
    # Radial grid levels: 0.25, 0.50, 0.75, 1.00
    ax.set_rlabel_position(22.5)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="#666666", fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.grid(color="#d0d0d0", linestyle="--", linewidth=0.75, alpha=0.8)
    
    # Plot each regime
    for _, row in df_dataset.iterrows():
        reg_name = row["Regime"]
        cfg = METHOD_CONFIGS.get(reg_name, {
            "label": reg_clean(reg_name), "color": "#888888", "style": "-", "width": 1.5, "fill": False, "alpha": 0.05
        })
        scores = normalize_16_parameters(row)
        vals = scores + scores[:1]
        
        ax.plot(angles, vals, color=cfg["color"], linestyle=cfg["style"], 
                linewidth=cfg["width"], label=cfg["label"], alpha=0.95)
        
        if cfg.get("fill", False):
            ax.fill(angles, vals, color=cfg.get("fill_color", cfg["color"]), alpha=cfg.get("alpha", 0.15))
            
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=24, color="#003366")
        
    if show_legend:
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8.5, framealpha=0.92)

def reg_clean(name):
    return (name.replace("Generated: ", "")
                .replace("Augmented: ", "")
                .replace("Original Minority", "Original (Real)"))

def generate_individual_dataset_16_radar_plots(df_master: pd.DataFrame):
    datasets = df_master["Dataset"].unique()
    saved_paths = {}
    
    for d_name in datasets:
        df_d = df_master[df_master["Dataset"] == d_name]
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, polar=True)
        plt.subplots_adjust(left=0.12, right=0.82, top=0.86, bottom=0.10)
        
        plot_radar_axis(ax, df_d, show_legend=True, 
                        title=f"16-Parameter Statistical Suitability Radar: {d_name.upper()}\n"
                              f"Complete Evaluation Across Original, Augmented, and Generative Regimes",
                        label_size=8.5)
                        
        out_p = os.path.join(SPIDER_DIR, f"radar_16_parameters_{d_name.lower()}.png")
        plt.savefig(out_p, dpi=200, bbox_inches="tight")
        plt.close()
        saved_paths[d_name] = out_p
        print(f"Saved: {out_p}")
        
    return saved_paths

def generate_master_3x3_grid_16_radar_plot(df_master: pd.DataFrame):
    """
    Creates the Master 3x3 Grid covering all 9 benchmark datasets in a single massive, pristine plot.
    """
    datasets = [
        "CarDD", "EuroSAT_RGB", "CIFAR10",
        "GTSRB", "Caltech101", "Cats_Dogs",
        "Flowers17", "MNIST", "Fashion_MNIST"
    ]
    
    fig, axes = plt.subplots(3, 3, figsize=(24, 25), subplot_kw=dict(polar=True))
    plt.subplots_adjust(left=0.06, right=0.94, top=0.93, bottom=0.06, hspace=0.36, wspace=0.32)
    
    for idx, d_name in enumerate(datasets):
        r = idx // 3
        c = idx % 3
        ax = axes[r, c]
        df_d = df_master[df_master["Dataset"] == d_name]
        
        plot_radar_axis(ax, df_d, show_legend=False, title=f"({chr(97+idx)}) {d_name.upper()}", label_size=6.8)
        
    # Shared Legend at bottom center
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), 
               ncol=4, fontsize=12, framealpha=0.95, edgecolor="#999999")
               
    plt.suptitle("Master 16-Parameter Statistical Suitability & Manifold Geometry Profile\n"
                 "Comprehensive Evaluation Across All 9 Vision Benchmark Datasets", 
                 fontsize=18, fontweight="bold", y=0.97, color="#002244")
                 
    out_master = os.path.join(SPIDER_DIR, "Figure_Radar_All_9_Datasets_16_Parameters_3x3_Grid.png")
    plt.savefig(out_master, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[SUCCESS] Master 3x3 16-Parameter Radar Grid Saved to: {out_master}")
    return out_master

def generate_cross_dataset_master_16_radar(df_master: pd.DataFrame):
    """
    Averages normalized 16-parameter scores across all 9 datasets to produce the Master Cross-Dataset Radar.
    """
    rows = []
    regimes = df_master["Regime"].unique()
    
    for reg in regimes:
        sub = df_master[df_master["Regime"] == reg]
        all_norm = [normalize_16_parameters(r) for _, r in sub.iterrows()]
        avg_scores = np.mean(all_norm, axis=0)
        row_dict = {"Regime": reg}
        for j, p_name in enumerate(PARAM_LABELS_16):
            row_dict[p_name] = avg_scores[j]
        rows.append((reg, avg_scores))
        
    N = 16
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    
    fig = plt.figure(figsize=(14, 11))
    ax = fig.add_subplot(111, polar=True)
    plt.subplots_adjust(left=0.10, right=0.78, top=0.88, bottom=0.10)
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(PARAM_LABELS_16, fontsize=9.5, fontweight="bold", color="#222222")
    ax.tick_params(pad=14)
    ax.set_rlabel_position(22.5)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8.5, color="#666666", fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.grid(color="#d0d0d0", linestyle="--", linewidth=0.8, alpha=0.8)
    
    for reg, scores in rows:
        cfg = METHOD_CONFIGS.get(reg, {
            "label": reg_clean(reg), "color": "#888888", "style": "-", "width": 1.5, "fill": False, "alpha": 0.05
        })
        vals = scores.tolist() + [scores[0]]
        ax.plot(angles, vals, color=cfg["color"], linestyle=cfg["style"], 
                linewidth=cfg["width"], label=cfg["label"], alpha=0.95)
        if cfg.get("fill", False):
            ax.fill(angles, vals, color=cfg.get("fill_color", cfg["color"]), alpha=cfg.get("alpha", 0.16))
            
    ax.set_title("Master Cross-Dataset 16-Parameter Statistical Suitability Radar Chart\n"
                 "Normalized Average Performance Across All 9 Vision Benchmark Datasets",
                 fontsize=14, fontweight="bold", pad=28, color="#003366")
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.15), fontsize=10, framealpha=0.95)
    
    out_cross = os.path.join(SPIDER_DIR, "Figure_Radar_Master_Cross_Dataset_16_Parameters.png")
    plt.savefig(out_cross, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Master Cross-Dataset 16-Parameter Radar Saved to: {out_cross}")
    return out_cross

def main():
    csv_p = os.path.join(RESULTS_DIR, "master_9dataset_regimes_16_parameter_scorecard.csv")
    if not os.path.exists(csv_p):
        print(f"Error: CSV missing at {csv_p}")
        return
    df_m = pd.read_csv(csv_p)
    print(f"Loaded scorecard with {len(df_m)} rows.")
    
    ind_plots = generate_individual_dataset_16_radar_plots(df_m)
    master_3x3 = generate_master_3x3_grid_16_radar_plot(df_m)
    cross_master = generate_cross_dataset_master_16_radar(df_m)
    print("\nAll 16-parameter spider/radar charts generated successfully!")

if __name__ == "__main__":
    main()
