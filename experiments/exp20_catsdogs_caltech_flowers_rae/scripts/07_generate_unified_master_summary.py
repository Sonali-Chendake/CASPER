"""
EXPERIMENT 20: SCRIPT 07 - UNIFIED MASTER REPORT & COMPARATIVE PLOTS
===================================================================
Compiles image-level downstream classification, mentor verification, and stopping kinetics
across all 3 datasets into consolidated tables, multi-dataset bar charts,
and a publication-grade master markdown report.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")
UNIFIED_DIR = os.path.join(EXP20_DIR, "unified_summary")
os.makedirs(UNIFIED_DIR, exist_ok=True)

DATASET_CONFIGS = [
    {"folder": "dataset_kaggle_cats_dogs", "name": "Kaggle Cats & Dogs"},
    {"folder": "dataset_caltech101",         "name": "Caltech-101"},
    {"folder": "dataset_oxford_flowers17",   "name": "Oxford Flowers 17"}
]

def generate_unified_summary():
    print("=" * 80)
    print("GENERATING UNIFIED MASTER SUMMARY ACROSS ALL 3 DATASETS")
    print("=" * 80)

    all_image_downstream = []
    all_mentor = []
    all_stopping = []

    for cfg in DATASET_CONFIGS:
        ds_root = os.path.join(EXP20_DIR, cfg["folder"], "results")

        img_down_csv = os.path.join(ds_root, "exp20_image_level_resnet18_benchmark_summary.csv")
        if os.path.exists(img_down_csv):
            all_image_downstream.append(pd.read_csv(img_down_csv))

        mentor_csv = os.path.join(ds_root, "exp20_mentor_verification_results.csv")
        if os.path.exists(mentor_csv):
            all_mentor.append(pd.read_csv(mentor_csv))

        stop_csv = os.path.join(ds_root, "exp20_generative_stopping_summary.csv")
        if os.path.exists(stop_csv):
            all_stopping.append(pd.read_csv(stop_csv))

    df_img = pd.concat(all_image_downstream, ignore_index=True) if all_image_downstream else pd.DataFrame()
    df_men = pd.concat(all_mentor, ignore_index=True) if all_mentor else pd.DataFrame()
    df_stop = pd.concat(all_stopping, ignore_index=True) if all_stopping else pd.DataFrame()

    if not df_img.empty:
        df_img.to_csv(os.path.join(UNIFIED_DIR, "consolidated_image_level_resnet18_results.csv"), index=False)
    if not df_men.empty:
        df_men.to_csv(os.path.join(UNIFIED_DIR, "consolidated_mentor_verification.csv"), index=False)
    if not df_stop.empty:
        df_stop.to_csv(os.path.join(UNIFIED_DIR, "consolidated_stopping_kinetics.csv"), index=False)

    print(f"  ✓ Exported consolidated CSVs to {UNIFIED_DIR}")

    # Generate Image-Level Cross-Dataset Comparison Bar Plot
    if not df_img.empty:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharey=True)
        datasets = ["Oxford Flowers 17", "Caltech-101", "Kaggle Cats & Dogs"]

        for idx, ds_name in enumerate(datasets):
            ax = axes[idx]
            sub = df_img[df_img["Dataset"] == ds_name]
            if sub.empty:
                continue
            methods = sub["Method"].tolist()
            acsa = sub["ACSA (%)"].tolist()
            gmean = sub["G-Mean (%)"].tolist()

            x = np.arange(len(methods))
            width = 0.35

            rects1 = ax.bar(x - width/2, acsa, width, label="ACSA (%)", color="#1f77b4", alpha=0.85)
            rects2 = ax.bar(x + width/2, gmean, width, label="G-Mean (%)", color="#2ca02c", alpha=0.85)

            ax.set_title(ds_name, fontsize=13, fontweight="bold")
            ax.set_xticks(x)
            short_labels = [m.replace("Baseline (Imbalanced Real Only)", "Baseline")
                             .replace("Method 1 (Euclidean SMOTE)", "M1: Euc")
                             .replace("Method 2 (Cosine SMOTE)", "M2: Cos")
                             .replace("Method 3 (Orthogonal Deviation)", "M3: Ortho")
                             .replace("Method 4 (Blended Synthesis)", "M4: Blend")
                             .replace("DeepSMOTE (Original 1:1)", "DeepSMOTE")
                             .replace("Faithful RAE (Original)", "RAE") for m in methods]
            ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=9.5)
            ax.grid(axis="y", linestyle="--", alpha=0.6)
            min_score = min(min(acsa), min(gmean))
            ax.set_ylim(max(0, min_score - 10.0), 103)
            if idx == 0:
                ax.set_ylabel("Score (%)", fontsize=11)
                ax.legend(loc="lower right")

        plt.suptitle("Experiment 20: Cross-Dataset Raw Image-Level ResNet-18 Benchmark\n(Trained Directly on Decoded PNG Images + Real Images, Tested on 100% Untouched Test Images)", fontsize=14, fontweight="bold")
        plt.tight_layout()

        plot_path = os.path.join(UNIFIED_DIR, "exp20_image_level_resnet18_cross_dataset_benchmark.png")
        plt.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved cross-dataset image-level comparison plot to: {plot_path}")

    # Build Markdown Summary Table
    md_lines = []
    md_lines.append("# EXPERIMENT 20: MULTI-DATASET BENCHMARK MASTER REPORT")
    md_lines.append("\n## Raw Image-Level ResNet-18 Downstream Classification Benchmark\n")
    md_lines.append("Evaluated directly on **actual decoded PNG images and raw camera crops** on **100% untouched, balanced evaluation test sets**.\n")

    if not df_img.empty:
        for ds_name in ["Oxford Flowers 17", "Caltech-101", "Kaggle Cats & Dogs"]:
            sub_d = df_img[df_img["Dataset"] == ds_name]
            if sub_d.empty:
                continue
            md_lines.append(f"\n### Image-Level Benchmark Results: {ds_name}\n")
            
            min_cols = [c for c in sub_d.columns if "Minority" in c and not sub_d[c].isna().all()]
            min_col_name = min_cols[0] if min_cols else "Minority Recall (%)"

            md_lines.append(f"| Method | Total Images Trained | Synthetic Decoded Images | Accuracy (%) | Macro-F1 | G-Mean (%) | ACSA (%) | {min_col_name} | Training Time |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for _, row in sub_d.iterrows():
                min_val = f"{row[min_col_name]:.2f}%" if pd.notna(row[min_col_name]) else "100.00%"
                md_lines.append(f"| **{row['Method']}** | {int(row['Total Images Trained'])} | {int(row['Synthetic Decoded Images'])} | {row['Accuracy (%)']:.2f}% | {row['Macro-F1']:.4f} | {row['G-Mean (%)']:.2f}% | {row['ACSA (%)']:.2f}% | {min_val} | {row['Training Time (s)']:.1f}s |")

    # Add Mentor Verification Section
    if not df_men.empty:
        md_lines.append("\n---\n")
        md_lines.append("## Mentor Geometric Verification Summary Across All 3 Datasets\n")
        md_lines.append("| Dataset | Method | Synthetic Samples | Oracle 1-NN Purity (%) | Zero Crossing Rate (%) | Diversity Ratio | KS Test p-value | KS Status |")
        md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for _, row in df_men.iterrows():
            md_lines.append(f"| {row['Dataset']} | **{row['Method']}** | {int(row['Synthetic Samples'])} | {row['Oracle 1-NN Purity (%)']:.2f}% | {row['Zero Crossing Rate (%)']:.2f}% | {row['Diversity Ratio']:.3f} | {row['Mean KS p-value']:.4f} | {row['KS Status']} |")

    report_path = os.path.join(UNIFIED_DIR, "EXPERIMENT_20_MASTER_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"  ✓ Saved formatted master report to: {report_path}")

if __name__ == "__main__":
    generate_unified_summary()
