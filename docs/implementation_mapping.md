# Paper-to-Implementation Mapping

This document maps every section, table, and figure of **CASPER: Cosine-Adaptive Synthetic sampling with PERpendicular exploration** (`paper/source/paper_acm.tex`) to its corresponding experiment, script, inputs, and outputs.

## 1. Methodology & Architecture Mapping

| Paper Section | Component | Modular `src/` Implementation | Experiment Origin |
| :--- | :--- | :--- | :--- |
| Section 1 (Fig. 1) | Overview & 4-stage pipeline | — | [`paper/figures_source/render_architecture_diagram.py`](../paper/figures_source/render_architecture_diagram.py) |
| Section 1.1 | Related work taxonomy | — | [`paper/figures_source/generate_related_work_figure.py`](../paper/figures_source/generate_related_work_figure.py) |
| Section 2.2.1 (Eqs. 4–5) | M1: Euclidean Generation | [`src/methods/m1_euclidean/generator.py`](../src/methods/m1_euclidean/generator.py) | `exp17`–`exp22` |
| Section 2.2.2 (Eqs. 6–7) | M2: Cosine Generation | [`src/methods/m2_cosine/generator.py`](../src/methods/m2_cosine/generator.py) | `exp17`–`exp22` |
| Section 2.2.3 (Eqs. 8–10) | M3: Perpendicular Generation | [`src/methods/m3_perpendicular/generator.py`](../src/methods/m3_perpendicular/generator.py) | `exp17`–`exp22` |
| Section 2.2.4 (Eq. 11) | M4: Cosine–Perpendicular (Proposed) | [`src/methods/m4_cosine_perpendicular/generator.py`](../src/methods/m4_cosine_perpendicular/generator.py) | `exp17`–`exp22` |
| Section 2.3 (Eqs. 12–16) | Dual-stage validation (Gate A & Gate B) | [`src/methods/common_geometry.py`](../src/methods/common_geometry.py) | `exp17`, `exp18`, `exp20`, `exp21` |
| Section 2.4 (Eqs. 17–23) | 3-tier saturation-aware stopping | [`src/methods/common_geometry.py`](../src/methods/common_geometry.py) | `exp17`, `exp18`, `exp20`, `exp21` |
| Section 2.5.2 | Conv-AE & DINOv2 ViT-S/14 extractors | [`src/data_preprocessing/conv_ae.py`](../src/data_preprocessing/conv_ae.py), [`dinov2_extractor.py`](../src/data_preprocessing/dinov2_extractor.py) | `exp18`, `exp19`, `exp20`, `exp21` |
| Section 2.5.3–2.5.4 (Eqs. 24–26) | MLP probe, SVM-RBF, RF, ResNet-18 & metrics | [`src/evaluation/downstream_classifiers.py`](../src/evaluation/downstream_classifiers.py) | `exp17`–`exp21` |
| Section 3.3 (Eq. 28) | COI, MNA & empirical selection policy | [`src/evaluation/geometric_characteristics.py`](../src/evaluation/geometric_characteristics.py) | `exp21`, `exp22` |
| Section 3.4 (Eq. 29) | 5-dim statistical suitability & radar | [`src/statistical_analysis/`](../src/statistical_analysis/) | `exp23` |
| Section 3.5 | Post-generation sample diagnostics | [`src/evaluation/candidate_diagnostics.py`](../src/evaluation/candidate_diagnostics.py) | `exp17`, `exp20`, `exp21` |

---

## 2. Paper Tables -> Scripts & Verified CSV Files

| Paper Table | Description | Generating Script(s) | Stored Output CSV |
| :--- | :--- | :--- | :--- |
| **Table 1** | Dual-gate validation kinetics & boundary diagnostics (9 datasets) | `exp17/scripts/run_experiment_17_pipeline.py`, `exp18/scripts/02_*`, `exp20/scripts/03_*`, `exp21/scripts/04_*` | [`results/tables/exp17_cardd_gate_rejection_audit.csv`](../results/tables/exp17_cardd_gate_rejection_audit.csv) (CarDD detail) |
| **Table 2** | Post-generation diagnostic verification on CarDD (DeepSMOTE, RAE, M1–M4) | `exp17/scripts/evaluate_mentor_requirements_exp17.py`, `exp19/scripts/05_evaluate_mentor_requirements.py` | [`results/tables/mentor_test1_class_validity.csv`](../results/tables/mentor_test1_class_validity.csv), `mentor_test2_*`, `mentor_test4_*`, `mentor_test5_*` |
| **Table 3** | Generation-control stopping audit & volume reduction (9 datasets) | `exp17/scripts/run_experiment_17_pipeline.py`, `exp18/scripts/02_*`, `exp21/scripts/04_*` | [`results/tables/exp21_stopping_kinetics.csv`](../results/tables/exp21_stopping_kinetics.csv) |
| **Table 4** | Benchmark datasets & class-imbalance configurations | `datasets/scripts/*`, `exp20/scripts/01_*`, `exp21/scripts/01_*` | [`results/tables/master_9dataset_verified_experiment_sheet.csv`](../results/tables/master_9dataset_verified_experiment_sheet.csv) |
| **Table 5** | Downstream classification performance across 9 benchmarks (Baseline, DeepSMOTE, RAE, M1–M4) | `exp17` (CarDD), `exp18` (MNIST/F-MNIST), `exp19` (CarDD baselines), `exp20` (Cats&Dogs/Caltech/Flowers), `exp21` (CIFAR-10/EuroSAT/GTSRB), `exp22` (Caltech/Flowers taxonomy) | [`results/tables/table_05_downstream_classification_all_9_datasets.csv`](../results/tables/table_05_downstream_classification_all_9_datasets.csv) |
| **Table 6** | Latent geometric characteristics (COI & MNA) across 9 datasets | `exp21/scripts/03_measure_dataset_manifold_characteristics.py`, `exp22/scripts/03_measure_manifold_characteristics.py` | [`results/tables/table_06_latent_geometry_coi_mna_all_9_datasets.csv`](../results/tables/table_06_latent_geometry_coi_mna_all_9_datasets.csv) |
| **Table 7** | Granular CarDD diagnostic assessment under M4 | `exp17/scripts/evaluate_mentor_requirements_exp17.py` | [`results/tables/mentor_test1_class_validity.csv`](../results/tables/mentor_test1_class_validity.csv), `mentor_test2_*` |
| **Table 8** | Runtime & GPU memory efficiency on CarDD | `exp17/scripts/run_experiment_17_pipeline.py`, `exp19/scripts/07_run_complexity_benchmark.py` | [`results/tables/table_08_runtime_and_memory_cardd.csv`](../results/tables/table_08_runtime_and_memory_cardd.csv) |

---

## 3. Paper Figures -> Scripts & High-Resolution Assets

| Paper Figure | Description | Generating Script | Stored Asset in `results/figures/` |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | CASPER 4-stage teaser framework | Conceptual diagram (exported to PDF/PNG) | `fig01_casper_teaser_framework.{png,pdf}` |
| **Fig. 2** | SMOTE conceptual interpolation illustration | Figure generation utility | `fig02_smote_interpolation_diagram.png` |
| **Fig. 3** | Proposed pipeline architecture | [`paper/figures_source/render_architecture_diagram.py`](../paper/figures_source/render_architecture_diagram.py) | `fig03_proposed_pipeline_architecture.{png,pdf}` |
| **Fig. 4** | Geometric illustration of M1–M4 | Conceptual geometric diagram | `fig04_four_geometric_strategies.{png,pdf}` |
| **Fig. 5** | Decoded sample comparison (CarDD, MNIST, Fashion-MNIST) | [`src/visualization/plot_decoded_samples_table.py`](../src/visualization/plot_decoded_samples_table.py) | `fig05_decoded_sample_comparison.{png,pdf}` |
| **Fig. 6** | CarDD 6-method latent PCA & PC1 density | [`src/visualization/plot_latent_pca_comparisons.py`](../src/visualization/plot_latent_pca_comparisons.py) | `fig06_cardd_latent_pca_comparison.png` |
| **Fig. 7** | MNIST 6-method latent PCA & PC1 density | [`src/visualization/plot_latent_pca_comparisons.py`](../src/visualization/plot_latent_pca_comparisons.py) | `fig07_mnist_latent_pca_comparison.png` |
| **Fig. 8** | Fashion-MNIST 6-method latent PCA & PC1 density | [`src/visualization/plot_latent_pca_comparisons.py`](../src/visualization/plot_latent_pca_comparisons.py) | `fig08_fashion_mnist_latent_pca_comparison.png` |
| **Fig. 9** | Category I high-overlap geometry (Fashion-MNIST, Caltech-101) | [`src/visualization/plot_geometric_categories.py`](../src/visualization/plot_geometric_categories.py) | `fig09_category1_high_overlap.{png,pdf}` |
| **Fig. 10** | Category II intermediate-overlap geometry (GTSRB, Flowers 17) | [`src/visualization/plot_geometric_categories.py`](../src/visualization/plot_geometric_categories.py) | `fig10_category2_intermediate_overlap.{png,pdf}` |
| **Fig. 11** | Category III low-overlap geometry (MNIST, CIFAR-10, Cats & Dogs) | [`src/visualization/plot_geometric_categories.py`](../src/visualization/plot_geometric_categories.py) | `fig11_category3_low_overlap.{png,pdf}` |
| **Fig. 12** | Category IV low-overlap, high-alignment geometry (CarDD, EuroSAT) | [`src/visualization/plot_geometric_categories.py`](../src/visualization/plot_geometric_categories.py) | `fig12_category4_high_alignment.{png,pdf}` |
| **Fig. 13** | 5-dimension statistical suitability radar profile | [`src/visualization/plot_radar_suitability.py`](../src/visualization/plot_radar_suitability.py) | `fig13_statistical_suitability_radar.{png,pdf}` |
