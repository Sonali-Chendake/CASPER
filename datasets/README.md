# Benchmark Datasets

CASPER is evaluated across **nine public visual benchmark datasets** spanning grayscale digits/apparel, traffic signs, aerial land cover, fine-grained flora, natural objects, and industrial automotive defect inspection (Paper Section 2.5.1, Table 4).

> **Distribution Notice:** Raw image datasets are **not** redistributed in this Git repository due to storage size and third-party licensing terms. Small class-count metadata files and verified download/preparation scripts are provided in [`scripts/`](scripts/). See [`dataset_download_instructions.md`](dataset_download_instructions.md) for download steps and expected folder layout.

## Summary of Datasets and Imbalance Configurations (Paper Table 4)

| Dataset | Domain | Classes | Majority : Terminal Minority (Train) | Total Real Minority | Imbalance Ratio (IR) | Feature Extractor | Evaluation Partition |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **CarDD** | Automotive damage inspection | 2 | Scratch (500) : Flat Tire (75) [1 min.] | 75 | 6.67:1 | Conv-AE ($d=128$) / Faithful RAE ($d=64$) / ResNet-18 ($d=512$) | Stratified 10-fold CV |
| **MNIST** | Handwritten digits | 10 | Digit 0 (4,000) : Digit 9 (40) [9 min.] | 5,000 | 100:1 | Conv-AE ($d=300$) | Official 10,000 balanced test (1,000/class) |
| **Fashion-MNIST** | Apparel items | 10 | T-shirt (4,000) : Boot (40) [9 min.] | 5,000 | 100:1 | Conv-AE ($d=300$) | Official 10,000 balanced test (1,000/class) |
| **CIFAR-10** | Tiny natural images (binary subset) | 2 | Airplane (1,500) : Horse (100) [1 min.] | 100 | 15:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | 2,000 balanced test (1,000/class) |
| **EuroSAT RGB** | Satellite land cover (binary subset) | 2 | Forest (2,000) : Residential (250) [1 min.] | 250 | 8:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | 2,000 balanced test (1,000/class) |
| **GTSRB** | Traffic signs | 5 | Speed limit 30 (1,000) : Keep right (60) [4 min.] | 935 | 16.67:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | 500 balanced test (100/class) |
| **Cats & Dogs** | Natural binary vision | 2 | Dog (4,000) : Cat (400) [1 min.] | 400 | 10:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | Stratified 20% holdout (2,000 balanced test) |
| **Caltech-101** | Object recognition | 3 | Class 0 (1,200) : Class 2 (120) [2 min.] | 520 | 10:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | Stratified 20% holdout (240 balanced test, 80/class) |
| **Oxford Flowers 17** | Fine-grained floral species | 5 | Sunflower (60) : Tulip (6) [4 min.] | 61 | 10:1 | Frozen DINOv2 ViT-S/14 ($d=384$) | Stratified 20% holdout (75 balanced test, 15/class) |

*Note on Caltech-101 & Oxford Flowers 17:* Experiment 20 evaluated coarse super-category splits (Table 4 above), while Experiment 22 additionally evaluated confusable rigid objects (Chairs vs. Couches, 20:1 IR) and illumination-varying botanical subsets to validate Category I and Category II geometric behavior (see [`docs/dataset_information.md`](../docs/dataset_information.md)).

## Expected Directory Layout

Place downloaded datasets under `datasets/` (or set `CASPER_DATA_DIR=/path/to/datasets`):

```text
datasets/
├── mnist/                  # IDX ubyte files (via scripts/download_mnist.py)
├── fashion_mnist/          # IDX ubyte files (via scripts/download_fashion_mnist.py)
├── CarDD/                  # CarDD images & annotations
├── cifar10/                # CIFAR-10 image folders / binary batches
├── eurosat/                # EuroSAT RGB class folders
├── gtsrb/                  # GTSRB traffic sign folders
├── kagglecatsanddogs_5340/ # PetImages/{Cat,Dog}
├── caltech-101/            # 101_ObjectCategories/ (via scripts/download_caltech101.py)
└── oxford_flowers17/       # jpg/ + metadata/ (via scripts/download_flowers17.py)
```
