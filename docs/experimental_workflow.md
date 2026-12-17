# Experimental Workflow

This document outlines the end-to-end execution order from dataset preparation through downstream evaluation, geometric taxonomy analysis, and statistical suitability auditing.

## Pipeline Overview

```text
[1. Datasets] --> [2. Feature Encoding (Conv-AE / DINOv2)] --> [3. Geometric Profiling (COI, MNA)]
                                                                         |
                                                                         v
[6. Statistical Audit (Exp 23/24)] <-- [5. Downstream Classifiers] <-- [4. Generation + Gate A/B + 3-Tier Stop]
```

## Step-by-Step Execution Order

### Stage 1: Dataset Download & Manifest Construction
- Download benchmark datasets per [`datasets/dataset_download_instructions.md`](../datasets/dataset_download_instructions.md).
- Build dataset train/test imbalance manifests:
  - `exp18`: `scripts/01_prepare_and_extract_embeddings.py` (MNIST & Fashion-MNIST 100:1 step imbalance)
  - `exp20`: `scripts/01_build_all_dataset_manifests.py` (Cats & Dogs, Caltech-101, Oxford Flowers 17)
  - `exp21`: `scripts/01_build_all_dataset_manifests.py` (CIFAR-10, EuroSAT RGB, GTSRB)
  - `exp22`: `scripts/01_build_confusable_manifests.py` (Caltech-101 & Flowers 17 taxonomy reconfiguration)

### Stage 2: Latent Representation Extraction
- **Conv-AE Benchmarks:**
  - `exp18/scripts/01_prepare_and_extract_embeddings.py` (MNIST & Fashion-MNIST, $d=300$)
  - `exp19/scripts/01_prepare_cardd_dataset_and_embeddings.py`, `02_train_custom_deepsmote_conv_ae.py`, `03_train_faithful_rae_cardd.py` (CarDD)
- **DINOv2 ViT-S/14 Benchmarks ($d=384$):**
  - `exp20/scripts/02_extract_all_latent_embeddings.py`
  - `exp21/scripts/02_extract_all_latent_embeddings.py`

### Stage 3: Latent Geometry Profiling (COI & MNA)
- `exp21/scripts/03_measure_dataset_manifold_characteristics.py`
- `exp22/scripts/03_measure_manifold_characteristics.py`

### Stage 4: Sample Generation, Validation & Adaptive Stopping
- **M1–M4 + Dual-Gate Validation + 3-Tier Stopping:**
  - `exp17/scripts/run_experiment_17_pipeline.py` (CarDD)
  - `exp18/scripts/02_run_intrinsic_stopping_generation.py` (MNIST & Fashion-MNIST)
  - `exp20/scripts/03_run_all_generative_oversampling.py` (Cats & Dogs, Caltech-101, Flowers 17)
  - `exp21/scripts/04_run_all_generative_oversampling.py` (CIFAR-10, EuroSAT RGB, GTSRB)
- **Parity Baselines (DeepSMOTE & Faithful RAE):**
  - `exp19/scripts/03_run_deepsmote_and_rae_generation.py` (CarDD)
  - `exp20/scripts/03_*` and `exp21/scripts/04_*` (DINOv2 datasets)

### Stage 5: Post-Generation Diagnostics & Downstream Evaluation
- **Candidate Diagnostics (1-NN, LogReg, 5-NN, Diversity, SVM margin, KS tests):**
  - `exp17/scripts/evaluate_mentor_requirements_exp17.py`
  - `exp18/scripts/04_evaluate_mentor_requirements.py`
  - `exp20/scripts/05_run_mentor_geometric_verification.py`
  - `exp21/scripts/05_run_mentor_geometric_verification.py`
- **Downstream Classifiers (MLP, SVM-RBF, Random Forest, ResNet-18):**
  - `exp17/scripts/evaluate_image_level_cnn.py`
  - `exp18/scripts/05_run_fast_image_cnn_benchmark.py` & `05_run_image_level_resnet18_benchmark.py`
  - `exp19/scripts/06_run_image_level_resnet18_benchmark.py`
  - `exp20/scripts/06_run_downstream_classification_benchmark.py` & `06_run_image_level_resnet18_benchmark.py`
  - `exp21/scripts/06_run_multiseed_downstream_benchmark.py` & `10_run_image_level_resnet18_benchmark.py`

### Stage 6: Cross-Dataset Statistical Suitability & Visualization
- `exp23/scripts/run_experiment_23_statistical_analysis.py` (5-dimension statistical suitability across 9 datasets)
- `exp23/scripts/generate_standalone_annotated_radar.py` (Figure 13 radar chart)
- `exp24/scripts/run_experiment_24_suitability_audit.py` (16-parameter pre-training audit)
- `src/visualization/plot_geometric_categories.py` (Figures 9–12)
- `src/visualization/plot_latent_pca_comparisons.py` (Figures 6–8)
- `src/visualization/plot_decoded_samples_table.py` (Figure 5)
