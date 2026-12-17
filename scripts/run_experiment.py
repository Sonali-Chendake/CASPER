#!/usr/bin/env python3
"""
Unified experiment launcher for CASPER.

Usage:
  python scripts/run_experiment.py --list
  python scripts/run_experiment.py --exp exp17
  python scripts/run_experiment.py --demo
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

EXPERIMENTS = {
    "exp17": {
        "name": "CarDD Intrinsic Geometry Stopping & M1-M4 Benchmark",
        "paper_section": "Sections 2.2-2.4, 3.1, 3.5-3.6 (Tables 1, 2, 5, 7, 8)",
        "entry": "experiments/exp17_cardd_intrinsic_stopping/run_all_exp17.py",
    },
    "exp18": {
        "name": "MNIST & Fashion-MNIST DeepSMOTE Conv-AE + Intrinsic Stopping",
        "paper_section": "Sections 2.5.2, 3.1-3.2 (Table 5, Figs. 5, 7, 8)",
        "entry": "experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/01_prepare_and_extract_embeddings.py",
    },
    "exp19": {
        "name": "CarDD DeepSMOTE vs Faithful RAE 1:1 Parity Baseline",
        "paper_section": "Sections 2.5.2, 3.1, 3.6 (Tables 2, 5, 8)",
        "entry": "experiments/exp19_cardd_deepsmote_vs_rae/run_experiment_19_pipeline.py",
    },
    "exp20": {
        "name": "Cats & Dogs, Caltech-101, Oxford Flowers 17 (DINOv2 + Faithful RAE)",
        "paper_section": "Sections 2.5.1-2.5.2, 3.1 (Tables 4, 5)",
        "entry": "experiments/exp20_catsdogs_caltech_flowers_rae/run_experiment_20_pipeline.py",
    },
    "exp21": {
        "name": "CIFAR-10, EuroSAT RGB, GTSRB (DINOv2 + COI/MNA + Multi-Seed)",
        "paper_section": "Sections 2.4.4, 3.1, 3.3 (Tables 3, 5, 6)",
        "entry": "experiments/exp21_cifar10_eurosat_gtsrb_dinov2/run_experiment_21_pipeline.py",
    },
    "exp22": {
        "name": "Balanced 2-2-3-2 Taxonomy Generalization (Caltech-101 & Flowers 17)",
        "paper_section": "Section 3.3 (Table 6, Figs. 9-12, Eq. 28)",
        "entry": "experiments/exp22_balanced_taxonomy_generalization/run_experiment_22_pipeline.py",
    },
    "exp23": {
        "name": "5-Dimension Statistical Suitability & Radar Profile (9 Datasets)",
        "paper_section": "Section 3.4 (Fig. 13)",
        "entry": "experiments/exp23_statistical_suitability/scripts/run_experiment_23_statistical_analysis.py",
    },
    "exp24": {
        "name": "16-Parameter Training & Regime Suitability Audit",
        "paper_section": "Supplementary Statistical Audit",
        "entry": "experiments/exp24_16param_suitability_audit/scripts/run_experiment_24_suitability_audit.py",
    },
}


def run_synthetic_demo() -> None:
    """Run a fast, self-contained CASPER M1-M4 demonstration on synthetic embeddings."""
    from src.methods import (
        generate_m1_euclidean,
        generate_m2_cosine,
        generate_m3_perpendicular,
        generate_m4_cosine_perpendicular,
    )
    from src.evaluation.geometric_characteristics import (
        compute_coi_and_mna,
        select_strategy_policy,
    )
    from src.evaluation.candidate_diagnostics import evaluate_synthetic_diagnostics
    from src.evaluation.downstream_classifiers import evaluate_nonparametric_classifiers

    rng = np.random.RandomState(42)
    Z_maj = rng.normal(loc=0.0, scale=1.2, size=(120, 16)).astype(np.float32)
    Z_min = rng.normal(loc=2.5, scale=1.4, size=(24, 16)).astype(np.float32)
    X_tr = np.vstack([Z_maj, Z_min])
    y_tr = np.concatenate([np.zeros(len(Z_maj), dtype=int), np.ones(len(Z_min), dtype=int)])

    Z_maj_te = rng.normal(loc=0.0, scale=1.2, size=(50, 16)).astype(np.float32)
    Z_min_te = rng.normal(loc=2.5, scale=1.4, size=(50, 16)).astype(np.float32)
    X_te = np.vstack([Z_maj_te, Z_min_te])
    y_te = np.concatenate([np.zeros(len(Z_maj_te), dtype=int), np.ones(len(Z_min_te), dtype=int)])

    geom = compute_coi_and_mna(X_tr, y_tr, minority_class=1)
    rec_strategy = select_strategy_policy(geom["coi_pct"], geom["mna"])
    print(f"Synthetic Latent Geometry -> COI={geom['coi_pct']:.2f}%, MNA={geom['mna']:.4f} -> Policy pi(D)={rec_strategy}")

    generators = {
        "M1: Euclidean": generate_m1_euclidean,
        "M2: Cosine": generate_m2_cosine,
        "M3: Perpendicular": generate_m3_perpendicular,
        "M4: Cosine-Perpendicular": generate_m4_cosine_perpendicular,
    }
    for name, fn in generators.items():
        Z_syn, audit = fn(Z_min, Z_maj, n_maj_ref=len(Z_maj), seed=42)
        if len(Z_syn) < 2:
            print(f"{name:26s} | N_syn={audit['accepted']:3d} | Attempts={audit['attempts']:4d} | Trigger={audit['termination_trigger']}")
            continue
        diag = evaluate_synthetic_diagnostics(Z_maj, Z_min, Z_syn, n_pcs=5)
        X_aug = np.vstack([X_tr, Z_syn])
        y_aug = np.concatenate([y_tr, np.ones(len(Z_syn), dtype=int)])
        clf = evaluate_nonparametric_classifiers(X_aug, y_aug, X_te, y_te, seed=42)
        print(
            f"{name:26s} | N_syn={audit['accepted']:3d} | Attempts={audit['attempts']:4d} "
            f"| 1-NN={diag['one_nn_purity_pct']:5.1f}% | SVM_F1={clf['SVM_RBF']['Macro_F1']:5.2f}% "
            f"| Trigger={audit['termination_trigger']}"
        )


def main():
    parser = argparse.ArgumentParser(description="CASPER Experiment Runner")
    parser.add_argument("--list", action="store_true", help="List available experiments")
    parser.add_argument("--exp", choices=sorted(EXPERIMENTS.keys()), help="Experiment ID to execute")
    parser.add_argument("--demo", action="store_true", help="Run self-contained synthetic M1-M4 demo")
    args = parser.parse_args()

    if args.list or (not args.exp and not args.demo):
        print("Available CASPER Experiments:")
        for key, meta in EXPERIMENTS.items():
            print(f"  {key}: {meta['name']}")
            print(f"         Paper: {meta['paper_section']}")
            print(f"         Entry: {meta['entry']}")
        if not args.demo and not args.exp:
            return

    if args.demo:
        run_synthetic_demo()
        return

    entry_path = REPO_ROOT / EXPERIMENTS[args.exp]["entry"]
    if not entry_path.exists():
        raise FileNotFoundError(f"Entry script not found: {entry_path}")

    env = os.environ.copy()
    env["CASPER_ROOT"] = str(REPO_ROOT)
    subprocess.run([sys.executable, str(entry_path)], check=True, env=env)


if __name__ == "__main__":
    main()
