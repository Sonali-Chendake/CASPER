#!/usr/bin/env python3
"""
GENERATE PUBLICATION-GRADE LOLLIPOP DIAGNOSTIC PLOTS & 2D QUADRANT TRADE-OFF PLOTS
Zero Text Overlap, Unified Standardized Scales, Professional Typography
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
os.makedirs(PLOTS_DIR, exist_ok=True)

# Style configuration
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

REGIME_COLORS = {
    "Original Minority": "#1f77b4",          # Deep Blue
    "Augmented: Mixup + Jitter": "#ff7f0e",  # Vibrant Orange
    "Generated: Method 1 (Euclidean)": "#d62728", # Crimson Red
    "Generated: Method 2 (Cosine SLERP)": "#2ca02c", # Forest Green
    "Generated: Method 3 (Orthogonal)": "#17becf", # Cyan
    "Generated: Method 4 (Blended)": "#008080", # Teal
    "Generated: DeepSMOTE": "#9467bd",       # Purple
    "Generated: Faithful RAE": "#8c564b"     # Saddle Brown
}

def clean_regime_name(name):
    return (name.replace("Generated: ", "")
                .replace("Augmented: ", "")
                .replace("Original Minority", "Original (Real)"))

def plot_dataset_lollipop_scorecard(df_d: pd.DataFrame, dataset_name: str):
    """
    Creates a 4-panel Cleveland Lollipop plot with benchmark tolerance bands.
    Unified scales across panels, zero text overlap, generous margins.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.38, wspace=0.32, left=0.22, right=0.94, top=0.91, bottom=0.08)
    
    regimes = df_d["Regime"].values
    clean_names = [clean_regime_name(r) for r in regimes]
    y_pos = np.arange(len(regimes))
    
    colors = [REGIME_COLORS.get(r, "#555555") for r in regimes]
    
    # -------------------------------------------------------------------------
    # Panel (a): Sample Sufficiency (EPV)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    epv_vals = df_d["P01_EPV"].values
    max_epv = max(25.0, np.max(epv_vals) * 1.15)
    
    # Shaded tolerance bands
    ax.axvspan(0, 5.0, color="#d62728", alpha=0.10, label="Deficit Zone (<5.0)")
    ax.axvspan(5.0, 20.0, color="#ff7f0e", alpha=0.10, label="Viable Band (5-20)")
    ax.axvspan(20.0, max_epv, color="#2ca02c", alpha=0.10, label="Safe Zone (>=20)")
    
    # Lollipop stems and markers
    for i, (y, val, c) in enumerate(zip(y_pos, epv_vals, colors)):
        ax.plot([0, val], [y, y], color=c, linewidth=2.0, alpha=0.9)
        ax.plot(val, y, marker='o', markersize=8.5, color=c, markeredgecolor='white', markeredgewidth=1.2)
        ax.text(val + max_epv * 0.02, y, f"{val:.2f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_names, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Events Per Variable (EPV = m_min / d)", fontsize=10, fontweight="bold")
    ax.set_title("(a) Sample Size Sufficiency & Dimension Ratio (P01)", fontsize=11, fontweight="bold")
    ax.set_xlim(-max_epv * 0.02, max_epv)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.35, axis="x")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    
    # -------------------------------------------------------------------------
    # Panel (b): Matrix Condition Number kappa(X)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    cond_vals = df_d["P06_COND_NUM"].values
    max_cond = max(35.0, np.max(cond_vals) * 1.15)
    
    ax.axvspan(0, 10.0, color="#2ca02c", alpha=0.10, label="Well-Conditioned (<=10)")
    ax.axvspan(10.0, 30.0, color="#ff7f0e", alpha=0.10, label="Moderate (10-30)")
    ax.axvspan(30.0, max_cond, color="#d62728", alpha=0.10, label="Ill-Conditioned (>30)")
    
    for i, (y, val, c) in enumerate(zip(y_pos, cond_vals, colors)):
        ax.plot([0, val], [y, y], color=c, linewidth=2.0, alpha=0.9)
        ax.plot(val, y, marker='o', markersize=8.5, color=c, markeredgecolor='white', markeredgewidth=1.2)
        ax.text(val + max_cond * 0.02, y, f"{val:.1f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Matrix Condition Number kappa(X) = sigma_max / sigma_min", fontsize=10, fontweight="bold")
    ax.set_title("(b) Matrix Conditioning & Numerical Invertibility (P06)", fontsize=11, fontweight="bold")
    ax.set_xlim(-max_cond * 0.02, max_cond)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.35, axis="x")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    
    # -------------------------------------------------------------------------
    # Panel (c): Population Stability Index (PSI vs Original Minority)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    psi_vals = df_d["P15_PSI"].values
    max_psi = max(0.90, np.max(psi_vals) * 1.15)
    
    ax.axvspan(0, 0.10, color="#2ca02c", alpha=0.10, label="Stable Quantiles (PSI < 0.10)")
    ax.axvspan(0.10, 0.25, color="#ff7f0e", alpha=0.10, label="Moderate Drift (0.10 - 0.25)")
    ax.axvspan(0.25, max_psi, color="#d62728", alpha=0.10, label="Severe Shift (PSI > 0.25)")
    
    for i, (y, val, c) in enumerate(zip(y_pos, psi_vals, colors)):
        ax.plot([0, val], [y, y], color=c, linewidth=2.0, alpha=0.9)
        ax.plot(val, y, marker='s', markersize=8.0, color=c, markeredgecolor='white', markeredgewidth=1.2)
        ax.text(val + max_psi * 0.02, y, f"{val:.3f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_names, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Population Stability Index (PSI vs Original Minority)", fontsize=10, fontweight="bold")
    ax.set_title("(c) Distributional Quantile Drift vs Ground Truth (P15)", fontsize=11, fontweight="bold")
    ax.set_xlim(-max_psi * 0.02, max_psi)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.35, axis="x")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    
    # -------------------------------------------------------------------------
    # Panel (d): Adversarial Validation AUC (Real vs Regime)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    adv_vals = df_d["P16_ADV_AUC"].values
    
    ax.axvspan(0.35, 0.55, color="#2ca02c", alpha=0.10, label="Authentic (AUC <= 0.55)")
    ax.axvspan(0.55, 0.70, color="#ff7f0e", alpha=0.10, label="Moderate Artifacts (0.55-0.70)")
    ax.axvspan(0.70, 1.05, color="#d62728", alpha=0.10, label="Easily Separated (AUC > 0.70)")
    
    for i, (y, val, c) in enumerate(zip(y_pos, adv_vals, colors)):
        ax.plot([0.35, val], [y, y], color=c, linewidth=2.0, alpha=0.9)
        ax.plot(val, y, marker='D', markersize=8.0, color=c, markeredgecolor='white', markeredgewidth=1.2)
        ax.text(val + 0.015, y, f"{val:.3f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Adversarial AUC (Random Forest: Real vs Regime)", fontsize=10, fontweight="bold")
    ax.set_title("(d) Manifold Indistinguishability & Authenticity (P16)", fontsize=11, fontweight="bold")
    ax.set_xlim(0.35, 1.05)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.35, axis="x")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    
    plt.suptitle(f"16-Parameter Diagnostic Profile: {dataset_name.upper()}\n"
                 f"Cleveland Lollipop Benchmark Comparison Across Original, Augmented, and Generative Regimes",
                 fontsize=13, fontweight="bold", y=0.97)
                 
    out_file = os.path.join(PLOTS_DIR, f"{dataset_name.lower()}_lollipop_diagnostic_scorecard.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")
    return out_file

def plot_master_2d_quadrant_tradeoff(df_master: pd.DataFrame):
    """
    Creates a master 2D Pareto Quadrant Scatter Plot:
    X-axis: Population Stability Index (PSI - lower is better)
    Y-axis: Adversarial Validation AUC (closer to 0.50 is better)
    Maps all regimes across all 9 benchmark datasets.
    """
    fig, ax = plt.subplots(figsize=(13, 9))
    plt.subplots_adjust(left=0.10, right=0.95, top=0.92, bottom=0.10)
    
    # Quadrant background zones
    ax.axhspan(0.35, 0.55, 0.0, 0.10/0.95, color="#2ca02c", alpha=0.15) # Gold Standard
    ax.axvline(0.10, color="#2ca02c", linestyle="--", linewidth=1.5, label="Stable Drift Threshold (PSI = 0.10)")
    ax.axvline(0.25, color="#d62728", linestyle=":", linewidth=1.5, label="Severe Drift Threshold (PSI = 0.25)")
    ax.axhline(0.55, color="#2ca02c", linestyle="--", linewidth=1.5, label="Authentic AUC Floor (AUC = 0.55)")
    ax.axhline(0.70, color="#d62728", linestyle=":", linewidth=1.5, label="Detectable Drift Threshold (AUC = 0.70)")
    
    # Quadrant Labels
    ax.text(0.04, 0.40, "QUADRANT I\n★ Gold Standard Zone ★\n(Low Drift & Indistinguishable)", 
            fontsize=10, fontweight="bold", color="#1b5e20", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9", edgecolor="#2ca02c", alpha=0.8))
            
    ax.text(0.60, 0.42, "QUADRANT II\nHigh Quantile Drift,\nLow Classifier Detectability", 
            fontsize=9.5, fontweight="bold", color="#e65100", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff3e0", edgecolor="#ff9800", alpha=0.8))
            
    ax.text(0.60, 0.88, "QUADRANT IV\n⚠ High-Risk Failure Zone ⚠\n(Severe Drift & Easily Detected)", 
            fontsize=10, fontweight="bold", color="#b71c1c", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffebee", edgecolor="#d62728", alpha=0.8))
            
    ax.text(0.05, 0.82, "QUADRANT III\nPreserved Quantiles,\nLocalized Artifacts", 
            fontsize=9.5, fontweight="bold", color="#37474f", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eceff1", edgecolor="#607d8b", alpha=0.8))
            
    # Scatter points grouped by regime type
    for reg, grp in df_master.groupby("Regime"):
        color = REGIME_COLORS.get(reg, "#555555")
        marker = 'o' if "Original" in reg else ('s' if "Augmented" in reg else ('^' if "Method 1" in reg else 'D'))
        c_label = clean_regime_name(reg)
        ax.scatter(grp["P15_PSI"], grp["P16_ADV_AUC"], color=color, label=c_label,
                   s=75, alpha=0.85, edgecolors='white', linewidth=1.0, marker=marker)
                   
    ax.set_xlabel("Distribution Drift: Population Stability Index (PSI vs Original Minority) → Lower is Better", fontsize=11, fontweight="bold")
    ax.set_ylabel("Manifold Indistinguishability: Adversarial AUC (Real vs Regime) → Near 0.50 is Better", fontsize=11, fontweight="bold")
    ax.set_title("Master 2D Pareto Quadrant Trade-Off Analysis: Distribution Stability vs. Manifold Authenticity\n"
                 "Evaluating All Regimes Across 9 Vision Benchmark Datasets", fontsize=12.5, fontweight="bold")
                 
    ax.set_xlim(-0.02, 0.95)
    ax.set_ylim(0.28, 0.98)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.92, bbox_to_anchor=(0.99, 0.99))
    
    out_file = os.path.join(PLOTS_DIR, "master_2d_pareto_quadrant_tradeoff.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")
    return out_file

def main():
    csv_path = os.path.join(RESULTS_DIR, "master_9dataset_regimes_16_parameter_scorecard.csv")
    if not os.path.exists(csv_path):
        print(f"Scorecard not found at: {csv_path}")
        return
    df_master = pd.read_csv(csv_path)
    
    datasets = df_master["Dataset"].unique()
    for d in datasets:
        df_d = df_master[df_master["Dataset"] == d]
        plot_dataset_lollipop_scorecard(df_d, d)
        
    plot_master_2d_quadrant_tradeoff(df_master)
    print("All lollipop and 2D quadrant plots generated successfully!")

if __name__ == "__main__":
    main()
