# How to Use This Repository & Reproduce All Results

Welcome to **CASPER** (*Cosine-Adaptive Synthetic sampling with PERpendicular exploration*).  
This guide explains—step by step, in plain language—how the repository is organized, how datasets are handled, how to test everything quickly in 2 minutes, and how to reproduce the experiments, tables, and figures from the paper.

---

## First: Are the Datasets Stored Inside This GitHub Repository?

**No — raw dataset image files are NOT stored inside this GitHub repository**, for two reasons:
1. The nine benchmark datasets contain **over 80,000 images** (multiple gigabytes), which exceeds GitHub's repository and file-size limits.
2. Each dataset is governed by its own third-party academic/open-source license.

**What IS included in this repository so you can get the datasets easily:**
- **4 automatic download scripts** inside [`datasets/scripts/`](datasets/scripts/) for **MNIST**, **Fashion-MNIST**, **Caltech-101**, and **Oxford Flowers 17** (they download directly from official mirrors into `datasets/`).
- **1 dataset checker & batch downloader** ([`datasets/scripts/download_all_datasets.py`](datasets/scripts/download_all_datasets.py)) that tells you which datasets are ready vs. missing and downloads the 4 scriptable ones automatically.
- **Step-by-step download instructions** ([`datasets/dataset_download_instructions.md`](datasets/dataset_download_instructions.md)) for the remaining 5 datasets (**CarDD**, **CIFAR-10**, **EuroSAT RGB**, **GTSRB**, and **Kaggle Cats & Dogs**).
- **All pre-computed verified result tables and figures** under [`results/`](results/), so you can inspect every table and figure from the paper immediately without even downloading the datasets first!

---

## Quick Map: Where Everything Lives

| If you want to... | Look here |
| :--- | :--- |
| Understand the math & 4 methods (`M1–M4`) | [`docs/methodology.md`](docs/methodology.md) and [`src/methods/`](src/methods/) |
| See which paper section maps to which script | [`docs/implementation_mapping.md`](docs/implementation_mapping.md) |
| Run a quick synthetic test (no datasets needed) | [`scripts/run_experiment.py`](scripts/run_experiment.py) (`--demo`) |
| Download or check datasets | [`datasets/scripts/download_all_datasets.py`](datasets/scripts/download_all_datasets.py) |
| Run a full experiment (`exp17`–`exp24`) | [`experiments/`](experiments/) |
| View verified paper tables (CSVs) | [`results/tables/`](results/tables/) & [`results/statistical_analysis/`](results/statistical_analysis/) |
| View high-resolution paper figures (Figs. 1–13) | [`results/figures/`](results/figures/) |

---

## Step 1: Clone & Install Dependencies (2 Minutes)

Make sure you have **Python 3.10+** (verified on **Python 3.13.5**) and **Git** installed.

```bash
# 1. Clone the repository
git clone https://github.com/Sonali-Chendake/CASPER.git
cd CASPER

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install required Python libraries
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional GPU support: If you have an NVIDIA GPU and want fast DINOv2 / ResNet-18 / Conv-AE training, install the CUDA PyTorch build from https://pytorch.org/get-started/locally/.)*

---

## Step 2: Run the 2-Minute Verification (No Datasets Needed)

Before downloading any large image datasets, verify that your Python setup and all four CASPER geometric operators (`M1`, `M2`, `M3`, `M4`), Gate A/B checks, and 3-tier stopping work cleanly:

```bash
# 1. Run unit tests (verifies k-NN, Gram-Schmidt orthogonality, Gate A/B, COI/MNA policy, metrics)
python -m unittest discover -s tests -v

# 2. Run the self-contained M1-M4 synthetic demonstration
python scripts/run_experiment.py --demo

# 3. Check all 12 reproduction pipeline script paths
python scripts/reproduce_results.py
```

If all 5 unit tests say `OK` and `--demo` prints results for `M1` through `M4`, your environment is ready!

---

## Step 3: Download the Datasets

Check what datasets are currently present on your computer:

```bash
python datasets/scripts/download_all_datasets.py
```

To automatically download the 4 script-supported datasets (**MNIST**, **Fashion-MNIST**, **Caltech-101**, **Oxford Flowers 17**) into `datasets/`:

```bash
python datasets/scripts/download_all_datasets.py --auto
```

For the remaining 5 datasets (**CarDD**, **CIFAR-10**, **EuroSAT RGB**, **GTSRB**, **Kaggle Cats & Dogs**), follow the links and directory structure in [`datasets/dataset_download_instructions.md`](datasets/dataset_download_instructions.md).

> **Tip if you already have the datasets elsewhere on disk:**  
> You don't need to copy them! Just set the environment variable `CASPER_DATA_DIR` before running scripts:
> - PowerShell: `$env:CASPER_DATA_DIR="E:\Sem07\SDP\dataset"`
> - Linux/macOS: `export CASPER_DATA_DIR=/path/to/your/datasets`

---

## Step 4: Reproduce the Experiments Step by Step

Each paper table and figure comes from a numbered experiment in [`experiments/`](experiments/). You can list them anytime with:

```bash
python scripts/run_experiment.py --list
```

### Order of Execution (Per Benchmark Group)

1. **CarDD Benchmark (Tables 1, 2, 5, 7, 8 & Fig. 6)**
   - Run M1–M4 intrinsic stopping, diagnostics, and downstream CV:
     ```bash
     python scripts/run_experiment.py --exp exp17
     ```
   - Run CarDD DeepSMOTE & Faithful RAE 1:1 parity baselines + runtime/memory benchmark:
     ```bash
     python scripts/run_experiment.py --exp exp19
     ```
   - *Note:* `exp17` expects pre-extracted CarDD embeddings (`cardd_embeddings.npz`); `exp19` step `01` prepares CarDD data and embeddings from `datasets/CarDD/`.

2. **MNIST & Fashion-MNIST (Table 5 & Figs. 5, 7, 8)**
   Run the 5 stages inside `experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/` in order:
   ```bash
   python experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/01_prepare_and_extract_embeddings.py
   python experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/02_run_intrinsic_stopping_generation.py
   python experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/03_decode_and_build_datasets.py
   python experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/04_evaluate_mentor_requirements.py
   python experiments/exp18_mnist_fashion_intrinsic_stopping/scripts/05_run_fast_image_cnn_benchmark.py
   ```
   *(Note: Step `01` expects the pretrained DeepSMOTE checkpoint `bst_enc.pth` under `downloads_deepsmote/` if using the exact pretrained encoder, or you can train the Conv-AE in `src/data_preprocessing/conv_ae.py`.)*

3. **Cats & Dogs, Caltech-101, Oxford Flowers 17 (Tables 4, 5)**
   ```bash
   python scripts/run_experiment.py --exp exp20
   ```
   *(Extracts DINOv2 ViT-S/14 embeddings, runs M1–M4 + DeepSMOTE + Faithful RAE, diagnostics, and downstream benchmarks.)*

4. **CIFAR-10, EuroSAT RGB, GTSRB + COI/MNA Geometry (Tables 3, 5, 6)**
   ```bash
   python scripts/run_experiment.py --exp exp21
   ```

5. **Balanced 2-2-3-2 Taxonomy Generalization (Table 6, Eq. 28, Figs. 9–12)**
   ```bash
   python scripts/run_experiment.py --exp exp22
   ```

6. **Cross-Dataset Statistical Suitability & Radar Chart (Section 3.4, Fig. 13)**
   ```bash
   python scripts/run_experiment.py --exp exp23
   python experiments/exp23_statistical_suitability/scripts/generate_standalone_annotated_radar.py
   ```

7. **Extended 16-Parameter Suitability Audit**
   ```bash
   python scripts/run_experiment.py --exp exp24
   ```

---

## Step 5: Where to Find Outputs After Running

- **Per-experiment CSVs, logs, and plots** are written inside each `experiments/<exp_name>/results/`, `logs/`, and `plots/` folder.
- **Paper-ready verified summary CSVs** are stored in [`results/tables/`](results/tables/) and [`results/statistical_analysis/`](results/statistical_analysis/).
- **High-resolution paper figures (Figures 1–13)** are stored in [`results/figures/`](results/figures/).

---

## Need More Detail?

- **Exact math & parameters:** [`docs/methodology.md`](docs/methodology.md) & [`config/default_config.json`](config/default_config.json)
- **Paper section ↔ script mapping:** [`docs/implementation_mapping.md`](docs/implementation_mapping.md)
- **Hardware, seeds & subtle code notes:** [`docs/reproducibility.md`](docs/reproducibility.md)
- **Verification & audit status:** [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)
