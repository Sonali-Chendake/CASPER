# Dataset Download and Preparation Instructions

All nine datasets used in CASPER are publicly available from their original academic/open-source repositories. Check each dataset's license before redistribution.

## 1. Scripted Downloads (Included in `datasets/scripts/`)

1. **MNIST** (LeCun et al., 1998):
   ```bash
   python datasets/scripts/download_mnist.py
   ```
   Downloads `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz` into `datasets/mnist/`.

2. **Fashion-MNIST** (Xiao et al., 2017 — MIT License):
   ```bash
   python datasets/scripts/download_fashion_mnist.py
   ```
   Downloads the official IDX archives from Zalando Fashion-MNIST mirrors into `datasets/fashion_mnist/`.

3. **Caltech-101** (Fei-Fei et al., 2004 — CC BY 4.0):
   ```bash
   python datasets/scripts/download_caltech101.py
   ```
   Downloads and extracts `101_ObjectCategories/` into `datasets/caltech-101/`.

4. **Oxford Flowers 17** (Nilsback & Zisserman, 2006):
   ```bash
   python datasets/scripts/download_flowers17.py
   ```
   Downloads `17flowers.tgz` and `datasplits.mat` from the Visual Geometry Group (University of Oxford: `https://www.robots.ox.ac.uk/~vgg/data/flowers/17/`) into `datasets/oxford_flowers17/`.

## 2. Official External Downloads

5. **CarDD** (Wang et al., IEEE TITS 2023):
   - Source: Official CarDD release / HuggingFace FiftyOne mirror (`CarDD_upstream_README.md` in `datasets/`).
   - Prepare 2-class subset: `Scratch` (500 images) and `Tire Flat` (75 images) under `datasets/CarDD/`.

6. **CIFAR-10** (Krizhevsky, 2009):
   - Source: `https://www.cs.toronto.edu/~kriz/cifar.html` (or `torchvision.datasets.CIFAR10`).
   - Binary subset used in CASPER: `airplane` (1,500 train / 1,000 test) vs. `horse` (100 train / 1,000 test) under `datasets/cifar10/`.

7. **EuroSAT RGB** (Helber et al., IEEE JSTARS 2019 — MIT License):
   - Source: `https://github.com/phelber/EuroSAT` (or `torchvision.datasets.EuroSAT`).
   - Binary subset used in CASPER: `Forest` (2,000 train / 1,000 test) vs. `Residential` (250 train / 1,000 test) under `datasets/eurosat/`.

8. **GTSRB** (Stallkamp et al., Neural Networks 2012):
   - Source: `https://benchmark.ini.rub.de/gtsrb_news.html` (or `torchvision.datasets.GTSRB`).
   - 5-class long-tail subset (`[1000, 500, 250, 125, 60]` train; 100/class balanced test) under `datasets/gtsrb/`.

9. **Kaggle Cats & Dogs** (Elson et al., ACM CCS 2007 — CDLA-Permissive-2.0):
   - Source: Microsoft Asirra / Kaggle Dogs vs. Cats (`kagglecatsanddogs_5340`).
   - Binary subset: `Dog` (4,000 train / 1,000 test) vs. `Cat` (400 train / 1,000 test) under `datasets/kagglecatsanddogs_5340/`.

## 3. Custom Data Directory

If your datasets live outside the repository root, export `CASPER_DATA_DIR`:

```bash
export CASPER_DATA_DIR=/path/to/your/datasets   # Linux/macOS
set CASPER_DATA_DIR=E:\Sem07\SDP\dataset        # Windows CMD
$env:CASPER_DATA_DIR="E:\Sem07\SDP\dataset"     # PowerShell
```
