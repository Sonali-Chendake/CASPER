# Experiments Directory

This directory preserves the complete, end-to-end experimental suites (`exp17` through `exp24`) that produced the empirical results reported in the CASPER paper, together with the original Colab development notebooks.

> **Why Experiments Start at `exp17`:** Earlier exploratory iterations (`Experiments 1–16`) developed preliminary CarDD optical-flow and threshold heuristics. **Experiment 17** introduced the final downstream-decoupled, intrinsic-geometry 3-tier stopping framework used in the CASPER manuscript; **Experiments 17–24** represent the complete, canonical evaluation suite across all 9 benchmark datasets.

| Directory | Benchmark Datasets | Role in CASPER Paper |
| :--- | :--- | :--- |
| [`exp17_cardd_intrinsic_stopping/`](exp17_cardd_intrinsic_stopping/) | CarDD | M1–M4 evaluation, dual-gate audit (Table 1), CarDD diagnostics (Tables 2 & 7), runtime/memory (Table 8), downstream CV (Table 5). |
| [`exp18_mnist_fashion_intrinsic_stopping/`](exp18_mnist_fashion_intrinsic_stopping/) | MNIST, Fashion-MNIST | 10-class 100:1 Conv-AE latent generation, DeepSMOTE comparison, decoded CNN/ResNet-18 benchmarks (Table 5, Figs. 5, 7, 8). |
| [`exp19_cardd_deepsmote_vs_rae/`](exp19_cardd_deepsmote_vs_rae/) | CarDD | DeepSMOTE & Faithful RAE 1:1 parity baselines on CarDD (Tables 2, 5, 8). |
| [`exp20_catsdogs_caltech_flowers_rae/`](exp20_catsdogs_caltech_flowers_rae/) | Cats & Dogs, Caltech-101, Oxford Flowers 17 | DINOv2 ViT-S/14 extraction, Faithful RAE baseline, multi-dataset benchmark (Tables 4, 5). |
| [`exp21_cifar10_eurosat_gtsrb_dinov2/`](exp21_cifar10_eurosat_gtsrb_dinov2/) | CIFAR-10, EuroSAT RGB, GTSRB | DINOv2 extraction, COI/MNA profiling, stopping audit (Table 3), multi-seed downstream benchmark (Table 5). |
| [`exp22_balanced_taxonomy_generalization/`](exp22_balanced_taxonomy_generalization/) | Caltech-101, Oxford Flowers 17 (reconfigured) | Balanced 2-2-3-2 geometric taxonomy validation (Table 6, Figs. 9–12, Eq. 28). |
| [`exp23_statistical_suitability/`](exp23_statistical_suitability/) | All 9 datasets | 5-dimension statistical suitability analysis and cross-dataset radar chart (Section 3.4, Fig. 13). |
| [`exp24_16param_suitability_audit/`](exp24_16param_suitability_audit/) | All 9 datasets | Extended 16-parameter pre-training & regime suitability audit. |
| [`notebooks/`](notebooks/) | MNIST / CarDD (Colab) | Original exploratory Colab notebooks (`colab_notebook*.ipynb`). |
