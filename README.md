# CASPER: Cosine-Adaptive Synthetic sampling with PERpendicular exploration



> **CASPER: Cosine-Adaptive Synthetic sampling with PERpendicular exploration**

> **New to this repository?** Start with the step-by-step **[How to Use & Reproduce Results Guide](HOW_TO_USE.md)** (covers dataset downloads, 2-minute quick test, and exact reproduction order).

![CASPER 4-Stage Framework](results/figures/fig01_casper_teaser_framework.png)

---

## Table of Contents

1. [Project Title](#1-project-title)
2. [Project Overview](#2-project-overview)
3. [Research Motivation](#3-research-motivation)
4. [Proposed Methodology](#4-proposed-methodology)
5. [Repository Structure](#5-repository-structure)
6. [Implementation Details](#6-implementation-details)
7. [Datasets](#7-datasets)
8. [Installation and Environment Setup](#8-installation-and-environment-setup)
9. [Execution Instructions](#9-execution-instructions)
10. [Experimental Configuration](#10-experimental-configuration)
11. [Results and Performance](#11-results-and-performance)
12. [Statistical Suitability Analysis](#12-statistical-suitability-analysis)
13. [Reproducing the Results](#13-reproducing-the-results)
14. [Expected Outputs](#14-expected-outputs)
15. [Troubleshooting](#15-troubleshooting)
16. [Limitations](#16-limitations)
17. [Future Work](#17-future-work)
18. [License](#18-license)

---

## 1. Project Title

**Geometry-Guided Synthetic Sample Generation for Imbalanced Learning**

---

## 2. Project Overview

**Class imbalance** occurs in supervised machine learning when one or more minority classes have far fewer training instances than majority classes (e.g., 100:1 in imbalanced MNIST/Fashion-MNIST or 6.67:1 in automotive defect inspection). Standard classifiers trained on imbalanced data tend to favor majority-class decision regions, causing poor recall and tail-class collapse on underrepresented classes.

**Synthetic oversampling** mitigates class imbalance by generating additional minority-class training instances from existing minority examples. For high-dimensional visual data, direct interpolation in raw pixel space often yields blurry, ghost-like artifacts or invalid off-manifold samples. Therefore, **CASPER** operates in a **learned latent representation space** $\mathcal{Z} \subset \mathbb{R}^d$ (extracted via Convolutional Autoencoders or frozen DINOv2 ViT-S/14 embeddings) and investigates four explicit geometric generation strategies (**M1–M4**), coupled with:

1. **Dual-stage candidate validation** (Gate A boundary clearance and Gate B cosine redundancy filtering).
2. **Multi-tiered saturation-aware stopping** (local seed acceptance-rate decay, local dispersion stabilization, and global safety caps) instead of brute-force 1:1 class parity.
3. **Geometry-to-strategy analysis** linking dataset-level **Class Overlap Index (COI)** and **Minority Neighborhood Alignment (MNA)** to optimal strategy selection.

---

## 3. Research Motivation

Conventional oversampling methods such as SMOTE, Borderline-SMOTE, ADASYN, DeepSMOTE, and Faithful RAE rely primarily on fixed 1D Euclidean interpolation or convex combinations and typically generate synthetic instances until reaching a rigid **1:1 numerical parity** quota with the majority class. This leads to three practical limitations:

1. **Geometry blindness:** A single generation operator (e.g., linear chord interpolation) behaves very differently across high-overlap vs. directional vs. isolated latent manifolds.
2. **Unconstrained boundary encroachment & redundancy:** Generating fixed quotas without per-candidate filtering can push candidates across class boundaries or repeatedly sample crowded 1D lines (>90% redundancy in MNIST).
3. **Lack of geometric stopping & distributional diagnostics:** Over-generating beyond local manifold capacity wastes computation and inflates redundancy without improving downstream generalization.

![CASPER Pipeline Architecture](results/figures/fig03_proposed_pipeline_architecture.png)

---

## 4. Proposed Methodology

Given minority seed $`z_i \in \mathcal{S}_c`$ and a randomly sampled intra-class neighbour $`z_j \in \mathcal{N}_k(z_i)`$ ($`k = \min(5, N_{\text{real}}^{(c)} - 1)`$, $`z_i \notin \mathcal{N}_k(z_i)`$), CASPER evaluates four geometric operators:

![Four Geometric Sample Generation Strategies](results/figures/fig04_four_geometric_strategies.png)

| Method | Role | Neighbour Selection | Synthesis Operator | Geometric Intuition |
| :--- | :--- | :--- | :--- | :--- |
| **M1: Euclidean** | Comparison baseline | Euclidean distance $`d(z_i, z_j) = \lVert z_i - z_j \rVert_2`$ | $`z_{\text{syn}} = z_i + \lambda(z_j - z_i)`$ | Stays strictly inside the local convex hull chord; safest under severe boundary overlap. |
| **M2: Cosine** | Comparison strategy | Cosine similarity $`s(z_i, z_j) = \frac{z_i^T z_j}{\lVert z_i \rVert_2 \lVert z_j \rVert_2}`$ | $`z_{\text{syn}} = z_i + \lambda(z_j - z_i)`$ *(or SLERP arc)* | Aligns samples by angular direction rather than magnitude; suited to illumination-varying directional manifolds. |
| **M3: Perpendicular** | Comparison strategy | Euclidean $k$-NN | $`z_{\text{syn}} = z_i + \lambda \lVert z_j - z_i \rVert_2 \frac{\Delta z}{\lVert \Delta z \rVert_2}`$ via Gram–Schmidt orthogonalization of $`v = z_j - z_i`$ | Explores orthogonal directions perpendicular to $z_i$, expanding support volume beyond repeated 1D chords. |
| **M4: Cosine–Perpendicular** | **Proposed combined strategy** | Cosine similarity $k$-NN | $`z_{\text{syn}} = z_i + \lambda(z_j - z_i) + \alpha \lVert z_j - z_i \rVert_2 \frac{\Delta z}{\lVert \Delta z \rVert_2}`$, $`\alpha \sim \mathcal{N}(0, 0.10^2)`$ clipped to `[-0.25, 0.25]` | Traverses angularly aligned minority paths while adding controlled transverse variation along continuous ribbon-like manifolds. |

Each generated candidate $`z_{\text{cand}}`$ is validated by:
- **Gate A (Boundary Clearance):** $`M(z_{\text{cand}}) \ge \beta \min(M(z_i), M(z_j))`$ with $`\beta = 0.92`$, where $`M(z)`$ is minimum distance to opposing-class training samples.
- **Gate B (Redundancy Filtering):** $`R(z_{\text{cand}}) < \tau_{\text{red}}`$, where $`\tau_{\text{red}} = Q_{0.95}`$ of pairwise intra-class real minority cosine similarities, preventing near-duplicates against $`\mathcal{S}_c \cup \mathcal{S}_{\text{syn}}^{(c)}`$.

Generation stops automatically via a **3-tier controller**:
- **Level 1 (Acceptance Decay):** Deactivate seed $`z_i`$ when its moving-average acceptance rate $`\bar{A}_i(t)`$ over $`W=3`$ batches ($`B=20`$ attempts/batch) drops below $`\alpha_{\min} = 0.15`$.
- **Level 2 (Dispersion Stabilization):** Deactivate seed $`z_i`$ when local pairwise dispersion change $`|D_i(t) - D_i(t-1)| < 10^{-4}`$.
- **Level 3 (Global Limits):** $`T_{\max}(c) = \max(2000, 15(N_{\text{maj}} - N_{\text{real}}^{(c)}))`$, $`N_{\text{syn}}^{(c)} \le \min(3N_{\text{real}}^{(c)}, N_{\text{maj}} - N_{\text{real}}^{(c)})`$, or all seeds deactivated.

For full mathematical derivations, see [`docs/methodology.md`](docs/methodology.md).

---

## 5. Repository Structure

- [`config/default_config.json`](config/default_config.json): Centralized hyperparameters preserving exact paper settings (seeds, $k=5$, $\beta=0.92$, $B=20$, $W=3$, $\alpha_{\min}=0.15$, $\varepsilon=10^{-4}$, classifier specs).
- [`src/`](src/): Clean, modular Python package implementing all research components:
  - [`src/methods/`](src/methods/): Core geometric generators (`m1_euclidean`, `m2_cosine`, `m3_perpendicular`, `m4_cosine_perpendicular`) and shared dual-gate/3-tier stopping engine ([`common_geometry.py`](src/methods/common_geometry.py)).
  - [`src/baselines/`](src/baselines/): DeepSMOTE 1:1 parity and Faithful RAE reference baselines.
  - [`src/data_preprocessing/`](src/data_preprocessing/): Grayscale/CarDD Conv-AE ([`conv_ae.py`](src/data_preprocessing/conv_ae.py)) and frozen DINOv2 ViT-S/14 ([`dinov2_extractor.py`](src/data_preprocessing/dinov2_extractor.py)) feature extractors.
  - [`src/evaluation/`](src/evaluation/): COI/MNA geometry profiling & strategy-selection policy ([`geometric_characteristics.py`](src/evaluation/geometric_characteristics.py)), synthetic diagnostics ([`candidate_diagnostics.py`](src/evaluation/candidate_diagnostics.py)), and downstream classifiers/metrics ([`downstream_classifiers.py`](src/evaluation/downstream_classifiers.py)).
  - [`src/statistical_analysis/`](src/statistical_analysis/): Core `ml_suitability.py` and `variance_suitability.py` libraries.
  - [`src/visualization/`](src/visualization/): Publication figure generation scripts (Figures 5–13 and taxonomy maps).
- [`experiments/`](experiments/): Preserved canonical experimental suites (`exp17`–`exp24`) and Colab notebooks (`notebooks/`), organized cleanly with portable paths.
- [`datasets/`](datasets/): Verified download/prep scripts, class-count metadata, and [`dataset_download_instructions.md`](datasets/dataset_download_instructions.md).
- [`results/`](results/): Canonical verified CSV result tables ([`results/tables/`](results/tables/)), statistical suitability outputs ([`results/statistical_analysis/`](results/statistical_analysis/)), and high-resolution figures ([`results/figures/`](results/figures/)).
- [`paper/`](paper/): LaTeX manuscript source ([`paper/source/paper_acm.tex`](paper/source/paper_acm.tex)), bibliography, and diagram scripts.
- [`docs/`](docs/): Detailed documentation covering methodology, paper-to-code mapping, workflow, datasets, reproducibility, and final audit.
- [`scripts/`](scripts/) & [`tests/`](tests/): CLI experiment launcher ([`run_experiment.py`](scripts/run_experiment.py)), reproduction coordinator ([`reproduce_results.py`](scripts/reproduce_results.py)), and unit tests ([`test_methods_and_gates.py`](tests/test_methods_and_gates.py)).

---

## 6. Implementation Details

- **Latent Extraction:** Grayscale $28\times 28$ datasets (MNIST, Fashion-MNIST) use a 3-layer Conv-AE ($d=300$); CarDD ($128\times 128\times 3$) uses a 4-layer Conv-AE ($d=128$), Faithful RAE ($d=64$), and ResNet-18 features ($d=512$); RGB benchmarks (CIFAR-10, EuroSAT RGB, GTSRB, Cats & Dogs, Caltech-101, Oxford Flowers 17) use frozen Meta DINOv2 ViT-S/14 `[CLS]` embeddings ($d=384$ at $224\times 224$).
- **Downstream Evaluators:**
  - Two-hidden-layer MLP linear probe (`256 -> 128 -> C`, Adam `lr=1e-3`, weight decay `1e-4`, 15 epochs, batch size 64) evaluated across seeds `{42, 100, 2024}`.
  - RBF-SVM (`C=1.0`, `gamma='scale'`) and Random Forest (`100` trees, Gini).
  - ImageNet-pretrained ResNet-18 fine-tuned for 20 epochs (`Adam`, `lr=1e-4`, batch size 32) on decoded images for generative-decoder benchmarks.
- **Metrics:** Average Class-Specific Accuracy (**ACSA**), Geometric Mean (**G-Mean**), and **Macro-F1** computed strictly on untouched test splits (or within 10-fold CV for CarDD).
- See [`docs/implementation_mapping.md`](docs/implementation_mapping.md) for the exact section-to-script table.

---

## 7. Datasets

CASPER evaluates **9 public vision benchmarks** (details in [`datasets/README.md`](datasets/README.md) and [`results/tables/master_9dataset_verified_experiment_sheet.csv`](results/tables/master_9dataset_verified_experiment_sheet.csv)):

| Dataset | Classes | Majority : Terminal Minority | Real Minority Total | IR |
| :--- | :---: | :--- | :---: | :---: |
| **CarDD** | 2 | Scratch (500) : Flat Tire (75) | 75 | 6.67:1 |
| **MNIST** | 10 | Digit 0 (4,000) : Digit 9 (40) | 5,000 | 100:1 |
| **Fashion-MNIST** | 10 | T-shirt (4,000) : Boot (40) | 5,000 | 100:1 |
| **CIFAR-10** | 2 | Airplane (1,500) : Horse (100) | 100 | 15:1 |
| **EuroSAT RGB** | 2 | Forest (2,000) : Residential (250) | 250 | 8:1 |
| **GTSRB** | 5 | Speed limit 30 (1,000) : Keep right (60) | 935 | 16.67:1 |
| **Cats & Dogs** | 2 | Dog (4,000) : Cat (400) | 400 | 10:1 |
| **Caltech-101** | 3 | Class 0 (1,200) : Class 2 (120) | 520 | 10:1 |
| **Oxford Flowers 17** | 5 | Sunflower (60) : Tulip (6) | 61 | 10:1 |

Full sources, preprocessing, licenses, and download scripts are in [`datasets/README.md`](datasets/README.md), [`datasets/dataset_download_instructions.md`](datasets/dataset_download_instructions.md), and [`docs/dataset_information.md`](docs/dataset_information.md).

---

## 8. Installation and Environment Setup

Verified on **Python 3.13.5** with the package versions recorded in [`requirements.txt`](requirements.txt) and [`environment.yml`](environment.yml).

```bash
# 1. Clone the repository
git clone https://github.com/Sonali-Chendake/CASPER.git
cd CASPER

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

*(For GPU acceleration with DINOv2, Conv-AE, or ResNet-18 training, install the CUDA-enabled PyTorch wheel matching your GPU driver from https://pytorch.org/get-started/locally/.)*

---

## 9. Execution Instructions

### Quick Verification (No External Datasets Required)

```bash
# Run unit tests for M1-M4, Gram-Schmidt orthogonality, Gate A/B, and COI/MNA policy
python -m unittest discover -s tests -v

# Run self-contained synthetic M1-M4 benchmark demonstration
python scripts/run_experiment.py --demo
```

### Running Individual Experiments

```bash
# List all 8 canonical experiments (exp17 - exp24) and their paper sections
python scripts/run_experiment.py --list

# Run a specific experiment (requires corresponding datasets/embeddings)
python scripts/run_experiment.py --exp exp17   # CarDD M1-M4 + Stopping + Diagnostics
python scripts/run_experiment.py --exp exp21   # CIFAR-10, EuroSAT, GTSRB (DINOv2)
python scripts/run_experiment.py --exp exp23   # 5-Dim Statistical Suitability Analysis
```

### Inspecting Full Pipeline Sequence

```bash
python scripts/reproduce_results.py            # Dry-run: prints ordered stages
# python scripts/reproduce_results.py --execute # Runs all stages sequentially
```

---

## 10. Experimental Configuration

All default hyperparameters are stored in [`config/default_config.json`](config/default_config.json):
- **Neighbourhood size:** $k = 5$ (or $\min(5, N_{\text{real}}^{(c)} - 1)$ for tail classes with $\le 5$ samples).
- **Perpendicular offset (M4):** $\alpha \sim \mathcal{N}(0, 0.10^2)$ clipped to $[-0.25, 0.25]$.
- **Gate A boundary clearance:** $\beta = 0.92$ (note: `0.88` in vectorized Exp 20/21 scripts).
- **Gate B redundancy threshold:** $\tau_{\text{red}} = Q_{0.95}$ of intra-class real minority cosine similarities.
- **Stopping controller:** batch size $`B = 20`$, sliding window $`W = 3`$, $`\alpha_{\min} = 0.15`$, dispersion tolerance $`\varepsilon = 10^{-4}`$, multiplier bound $`3 N_{\text{real}}^{(c)}`$, attempt ceiling $`\max(2000, 15(N_{\text{maj}} - N_{\text{real}}^{(c)}))`$.
- **Multi-seed evaluation:** `{42, 100, 2024}`.

---

## 11. Results and Performance

### Downstream Classification Across All 9 Benchmarks

All values below are taken directly from [`results/tables/table_05_downstream_classification_all_9_datasets.csv`](results/tables/table_05_downstream_classification_all_9_datasets.csv) (reporting Macro-F1 % and accepted synthetic count $N_s$):

| Dataset | Baseline F1 (%) | DeepSMOTE F1 ($N_s$) | Faithful RAE F1 ($N_s$) | M1: Euclidean F1 ($N_s$) | M2: Cosine F1 ($N_s$) | M3: Perpendicular F1 ($N_s$) | M4: Cosine–Perp. F1 ($N_s$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CarDD** *(ResNet-18)* | 92.39 | 94.43 (425) | **96.22** (425) | 93.31 (97) | 92.69 (97) | 91.05 (73) | 91.51 (109) |
| **MNIST** | 93.45 | 94.46 (31,000) | 89.65 (31,000) | 91.32 (2,910) | 95.34 (2,893) | **96.69** (2,750) | 94.17 (2,762) |
| **Fashion-MNIST** | 77.30 | **79.44** (31,000) | 77.96 (31,000) | 79.26 (3,073) | 77.63 (3,104) | 75.77 (2,757) | 77.75 (3,805) |
| **CIFAR-10** | 99.65 | 99.62 (1,400) | 99.52 (1,400) | 99.65 (359) | 99.63 (329) | **99.70** (360) | 99.58 (390) |
| **EuroSAT RGB** | **99.80** | 99.77 (1,750) | 99.78 (1,750) | 99.73 (239) | 99.72 (244) | 99.77 (240) | **99.80** (250) |
| **GTSRB** | **88.05** | 87.52 (3,065) | 84.73 (3,065) | 86.10 (1,327) | 86.95 (1,259) | 86.34 (1,416) | 84.50 (1,338) |
| **Cats & Dogs** | 97.15 | 96.60 (3,600) | 96.60 (3,600) | 97.25 (1,165) | 96.60 (1,049) | **97.40** (1,358) | 97.15 (1,146) |
| **Caltech-101** | 78.50 | 82.50 (1,880) | 82.00 (1,880) | **86.40** (605) | 82.10 (598) | 80.50 (678) | 82.80 (618) |
| **Oxford Flowers 17** | 81.20 | 85.10 (179) | 84.80 (179) | 84.20 (107) | **88.70** (114) | 83.50 (128) | 85.60 (113) |

> **CarDD Latent-Space Classifiers ([`exp17_cardd_downstream_summary.csv`](results/tables/exp17_cardd_downstream_summary.csv)):** On 512-D latent representations under 10-fold CV, **M4** achieves **97.20%** Macro-F1 with SVM-RBF and **97.51%** Macro-F1 with MLP (vs. Baseline **92.85%** SVM-RBF / **92.64%** MLP).

**Key Takeaways:**
- No single geometric operator dominates every visual domain; the dataset's latent **COI** and **MNA** ([`table_06_latent_geometry_coi_mna_all_9_datasets.csv`](results/tables/table_06_latent_geometry_coi_mna_all_9_datasets.csv)) determine which strategy excels (e.g., **+7.90%** Macro-F1 for M1 on Caltech-101, **+7.50%** for M2 on Oxford Flowers 17, **+3.24%** for M3 on MNIST).
- Saturation-aware stopping reduces synthetic sample volume by **36.31% to 91.13%** relative to 1:1 parity quotas (e.g., **2,750** vs. 31,000 samples on MNIST; **114** vs. 179 on Oxford Flowers 17; **109** vs. 425 on CarDD).
- On CarDD ([`table_08_runtime_and_memory_cardd.csv`](results/tables/table_08_runtime_and_memory_cardd.csv)), M1–M4 run in **0.49 s – 0.71 s** (`3.4x – 5.9x` faster than DeepSMOTE `2.41 s` and RAE `2.89 s`) using **202 – 208 MB** peak GPU memory (`15% – 35%` lower than baselines).

### Decoded Sample Quality & Latent-Space Geometry

![Decoded Synthetic Sample Comparison](results/figures/fig05_decoded_sample_comparison.png)

| Category I: High Overlap (M1) | Category II: Intermediate Overlap (M2) |
| :---: | :---: |
| ![Category I](results/figures/fig09_category1_high_overlap.png) | ![Category II](results/figures/fig10_category2_intermediate_overlap.png) |
| **Category III: Low Overlap (M3)** | **Category IV: High Alignment (M4)** |
| ![Category III](results/figures/fig11_category3_low_overlap.png) | ![Category IV](results/figures/fig12_category4_high_alignment.png) |

---

## 12. Statistical Suitability Analysis

Experiment 23 (`experiments/exp23_statistical_suitability/`) evaluates synthetic data quality across all 9 datasets using five normalized `[0, 1]` suitability dimensions (higher = better suitability; `0.75–1.00` denotes high suitability):

1. **Variance Fidelity ($`F = \bar{s}^2_{\text{syn}} / \bar{s}^2_{\text{orig}}`$):** Measures preservation of original minority feature variance (target $`F \in [0.80, 1.25]`$, ideal `1.00`).
2. **Intrinsic Dimensionality ($`d_{\text{int}}`$ via TwoNN):** Estimates manifold dimensionality explored by synthetic samples ($`d_{\text{int}} > 4.0`$ preferred; values near `1.0` indicate 1D collapse).
3. **Drift Stability (Population Stability Index, PSI):** Measures feature distribution shift relative to real minority data ($`\mathrm{PSI} < 0.10`$ negligible; $`> 0.25`$ significant drift).
4. **Adversarial Fidelity ($`\text{AUC}_{\text{adv}}`$):** Two-sample Random Forest distinguishability between real and synthetic minority samples ($`\text{AUC} \approx 0.50`$ ideal indistinguishability).
5. **Class Separability (Fisher Discriminant Ratio $`F_1`$):** Measures inter-class separation between majority and minority representations.

![Cross-Dataset Statistical Suitability Radar Profile](results/figures/fig13_statistical_suitability_radar.png)

Raw per-dataset measurements are recorded in [`results/statistical_analysis/master_9dataset_statistical_suitability_comparison.csv`](results/statistical_analysis/master_9dataset_statistical_suitability_comparison.csv), and normalized radar scores are plotted in [`src/visualization/plot_radar_suitability.py`](src/visualization/plot_radar_suitability.py):

- **M4 (Cosine–Perpendicular)** achieves the highest **Variance Fidelity (`0.743`)** and **Intrinsic Dimensionality (`0.781`, mean $`d_{\text{int}} = 4.31`$)** while maintaining near-chance adversarial distinguishability (**`0.653`**) and strong class separability (**`0.786`**).
- By contrast, **DeepSMOTE** collapses toward 1D interpolation edges (**`0.268`** intrinsic dimensionality), and **Faithful RAE** exhibits low adversarial fidelity (**`0.099`**) despite high separability (**`0.910`**).

---

## 13. Reproducing the Results

1. **Set up environment:** Follow [Section 8](#8-installation-and-environment-setup) (`pip install -r requirements.txt`).
2. **Download datasets:** Follow [`datasets/dataset_download_instructions.md`](datasets/dataset_download_instructions.md) to populate `datasets/` (or set `CASPER_DATA_DIR`).
3. **Verify core logic:** Run `python -m unittest discover -s tests -v`.
4. **Run per-dataset experiments in sequence:**
   - CarDD: `python scripts/run_experiment.py --exp exp17` and `--exp exp19`
   - MNIST & Fashion-MNIST: follow stages `01`–`05` under `experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/`
   - Cats & Dogs, Caltech-101, Oxford Flowers 17: `python scripts/run_experiment.py --exp exp20` and `--exp exp22`
   - CIFAR-10, EuroSAT RGB, GTSRB: `python scripts/run_experiment.py --exp exp21`
   - Statistical suitability & radar charts: `python scripts/run_experiment.py --exp exp23` and `--exp exp24`
5. See [`docs/experimental_workflow.md`](docs/experimental_workflow.md) and [`docs/reproducibility.md`](docs/reproducibility.md) for detailed stage dependencies and CPU/GPU notes.

---

## 14. Expected Outputs

Running the experimental pipelines populates:
- **Embeddings & Generated Latent Vectors:** `experiments/<exp>/embeddings/*.npz` and `generated_embeddings/*.npz` (gitignored).
- **Decoded Synthetic Images:** `experiments/<exp>/generated_images/*.png` (gitignored).
- **CSV Metrics & Audits:** Downstream metrics (`*_downstream_*.csv`), Gate A/B & stopping kinetics (`*_stopping_*.csv`, `*_gate_*.csv`), diagnostic audits (`mentor_test*.csv`), and suitability scorecards (`results/statistical_analysis/*.csv`).
- **Figures & Logs:** PCA scatter/density plots, category geometry plots, radar charts (`results/figures/`), and timestamped execution logs (`logs/*.log`).

---

## 15. Troubleshooting

- **`FileNotFoundError` for dataset or `.npz` embeddings:** Ensure datasets are downloaded under `datasets/` (or set `CASPER_DATA_DIR`) and run embedding extraction (`01`/`02`) before generation (`03`/`04`).
- **DINOv2 download errors:** `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")` requires internet access on first run to cache weights in `~/.cache/torch/hub/`.
- **Slow CPU execution on ResNet-18 or Conv-AE:** Latent-space generation (`M1–M4`) runs fast on CPU, but image-level ResNet-18 fine-tuning and Conv-AE pretraining are significantly faster on a CUDA GPU.
- **Windows console UTF-8 encoding errors:** Scripts include `sys.stdout.reconfigure(encoding="utf-8")`; if running on older shells, set `PYTHONIOENCODING=utf-8`.

---

## 16. Limitations

1. **Encoder dependency:** Performance relies on the quality of the learned latent space $`\mathcal{Z}`$; severe encoder dimensionality collapse or topological folding degrades geometric structure.
2. **Nearest-neighbour computational complexity:** Exact pairwise $k$-NN search scales quadratically ($`O(N_{\min}^{2} d)`$) and requires approximate nearest-neighbour indexing when scaling to millions of high-dimensional samples.
3. **Empirical validity of selection policy:** The COI/MNA routing thresholds ($`\mathrm{COI} \in \lbrace 4\%, 10\% \rbrace`$, $`\mathrm{MNA} = 0.80`$) in [`src/evaluation/geometric_characteristics.py`](src/evaluation/geometric_characteristics.py) are derived empirically across the nine evaluated benchmarks rather than proven as universal theoretical bounds.

---

## 17. Future Work

- Evaluating CASPER on larger and more diverse visual benchmarks to test generalization of the COI/MNA strategy-routing relationship.
- Moving from fixed empirical thresholds toward a learned strategy-routing policy.
- Investigating sensitivity of boundary clearance ($\beta$), redundancy ($\tau_{\text{red}}$), and dispersion ($\varepsilon$) thresholds under label noise.
- Adopting approximate nearest-neighbour (ANN) indexing to scale neighbourhood search to large datasets.


---

## 18. License

This project's source code and documentation are released under the **MIT License** — see [`LICENSE`](LICENSE). Third-party benchmark datasets and pretrained models remain subject to their respective upstream licenses (detailed in [`datasets/README.md`](datasets/README.md)).
