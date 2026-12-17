#!/usr/bin/env python3
"""
End-to-end CASPER reproduction coordinator.

Prints or runs the ordered experimental stages from dataset preparation through
statistical suitability analysis. Use --dry-run (default) to inspect commands
without executing heavy GPU/dataset pipelines.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_STAGES = [
    ("Stage 1: CarDD Benchmark (M1-M4 + Stopping + Diagnostics)", "experiments/exp17_cardd_intrinsic_stopping/run_all_exp17.py"),
    ("Stage 2: CarDD Baselines (DeepSMOTE vs Faithful RAE 1:1 Parity)", "experiments/exp19_cardd_deepsmote_vs_rae/run_experiment_19_pipeline.py"),
    ("Stage 3a: MNIST & Fashion-MNIST Prep & Conv-AE Extraction", "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/01_prepare_and_extract_embeddings.py"),
    ("Stage 3b: MNIST & Fashion-MNIST Intrinsic Stopping Generation", "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/02_run_intrinsic_stopping_generation.py"),
    ("Stage 3c: MNIST & Fashion-MNIST Image Decoding", "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/03_decode_and_build_datasets.py"),
    ("Stage 3d: MNIST & Fashion-MNIST Diagnostics", "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/04_evaluate_mentor_requirements.py"),
    ("Stage 3e: MNIST & Fashion-MNIST Downstream CNN Benchmark", "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/05_run_fast_image_cnn_benchmark.py"),
    ("Stage 4: Cats & Dogs, Caltech-101, Oxford Flowers 17 (DINOv2 + RAE)", "experiments/exp20_catsdogs_caltech_flowers_rae/run_experiment_20_pipeline.py"),
    ("Stage 5: CIFAR-10, EuroSAT RGB, GTSRB (DINOv2 + COI/MNA + Multi-Seed)", "experiments/exp21_cifar10_eurosat_gtsrb_dinov2/run_experiment_21_pipeline.py"),
    ("Stage 6: Balanced 2-2-3-2 Taxonomy Generalization", "experiments/exp22_balanced_taxonomy_generalization/run_experiment_22_pipeline.py"),
    ("Stage 7: 5-Dimension Cross-Dataset Statistical Suitability (Fig. 13)", "experiments/exp23_statistical_suitability/scripts/run_experiment_23_statistical_analysis.py"),
    ("Stage 8: 16-Parameter Training & Regime Suitability Audit", "experiments/exp24_16param_suitability_audit/scripts/run_experiment_24_suitability_audit.py"),
]


def main():
    parser = argparse.ArgumentParser(description="CASPER End-to-End Reproduction Script")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute all stages sequentially (requires all 9 datasets & embeddings).",
    )
    args = parser.parse_args()

    print("CASPER Reproduction Pipeline Order:")
    print("=" * 72)
    for idx, (label, rel_script) in enumerate(PIPELINE_STAGES, start=1):
        full_path = REPO_ROOT / rel_script
        status = "OK" if full_path.exists() else "MISSING"
        print(f"[{idx:02d}] {label}")
        print(f"     Script [{status}]: {rel_script}")

    if not args.execute:
        print("\nDry-run mode. Pass --execute once datasets are placed under datasets/ to run all stages.")
        return

    env = os.environ.copy()
    env["CASPER_ROOT"] = str(REPO_ROOT)
    for label, rel_script in PIPELINE_STAGES:
        print(f"\n>>> Running: {label}")
        subprocess.run([sys.executable, str(REPO_ROOT / rel_script)], check=True, env=env)


if __name__ == "__main__":
    main()
