# Experimental Results, Tables, and Figures

All numerical tables and high-resolution figures in this directory are copied directly from the verified experimental outputs of Experiments 17–24 without manual alteration or fabricated entries.

## Folder Contents

- [`tables/`](tables/) — Verified CSV result tables covering:
  - Downstream classification performance across all 9 benchmarks (`table_05_downstream_classification_all_9_datasets.csv`)
  - Latent geometric characteristics COI & MNA (`table_06_latent_geometry_coi_mna_all_9_datasets.csv`)
  - Dual-gate validation kinetics (`exp17_cardd_gate_rejection_audit.csv`) and CarDD diagnostic metrics (`mentor_test*.csv`)
  - Stopping volume reduction (`exp21_stopping_kinetics.csv`) and CarDD runtime/memory (`table_08_runtime_and_memory_cardd.csv`)
  - Master verification sheets & leave-one-dataset-out selector audits (`master_9dataset_verified_experiment_sheet.csv`, `rigorous_loo_selector_audit.csv`)
- [`figures/`](figures/) — Publication-ready PNG and PDF figures for Paper Figures 1–13 (`fig01_*` through `fig13_*`) plus key supplementary taxonomy and validation plots (`supp_*`).
- [`statistical_analysis/`](statistical_analysis/) — Per-dataset and cross-dataset CSV outputs from Experiment 23 (5-dimension statistical suitability) and Experiment 24 (16-parameter suitability audit).
