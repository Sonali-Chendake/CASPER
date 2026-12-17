# Dataset Information and Preprocessing Details

## 1. Benchmark Specifications

The CASPER paper evaluates nine public image datasets spanning binary and multi-class long-tail imbalance configurations (Paper Section 2.5.1, Table 4):

| # | Dataset | Classes | Majority Class ($N_{\text{maj}}$) | Terminal Minority ($N_{\text{min}}^{\text{tail}}$) | Total Real Minority | IR | Test Partition |
| :-: | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | **CarDD** | 2 | Scratch (500) | Flat Tire (75) | 75 | 6.67:1 | Stratified 10-fold CV (oversampling strictly within each train fold) |
| 2 | **MNIST** | 10 | Digit 0 (4,000) | Digit 9 (40) | 5,000 | 100:1 | Official 10,000 balanced test (1,000/class) |
| 3 | **Fashion-MNIST** | 10 | T-shirt (4,000) | Boot (40) | 5,000 | 100:1 | Official 10,000 balanced test (1,000/class) |
| 4 | **CIFAR-10** | 2 | Airplane (1,500) | Horse (100) | 100 | 15:1 | 2,000 balanced test (1,000/class) |
| 5 | **EuroSAT RGB** | 2 | Forest (2,000) | Residential (250) | 250 | 8:1 | 2,000 balanced test (1,000/class) |
| 6 | **GTSRB** | 5 | Speed limit 30 (1,000) | Keep right (60) | 935 | 16.67:1 | 500 balanced test (100/class) |
| 7 | **Cats & Dogs** | 2 | Dog (4,000) | Cat (400) | 400 | 10:1 | Stratified 20% holdout (2,000 balanced test) |
| 8 | **Caltech-101** | 3 | Class 0 (1,200) | Class 2 (120) | 520 | 10:1 | Stratified 20% holdout (240 balanced test, 80/class) |
| 9 | **Oxford Flowers 17** | 5 | Sunflower (60) | Tulip (6) | 61 | 10:1 | Stratified 20% holdout (75 balanced test, 15/class) |

### Multi-Class Step-Imbalance Profiles
- **MNIST & Fashion-MNIST (10 classes):** `[4000, 2000, 1000, 750, 500, 350, 200, 100, 60, 40]` (9,000 total training images).
- **GTSRB (5 classes):** `[1000, 500, 250, 125, 60]` (1,935 total training images).
- **Oxford Flowers 17 (5 classes):** `[60, 30, 15, 10, 6]` (121 total training images).
- **Caltech-101 (3 classes):** `[1200, 400, 120]` in Exp 20; additionally evaluated as confusable Chairs vs. Couches (20:1 IR) in Exp 22 to eliminate ceiling effects (`100%` accuracy in coarse super-categories).

---

## 2. Feature Extraction & Preprocessing Pathways (Paper Section 2.5.2)

1. **Convolutional Autoencoders (Conv-AE):**
   - **MNIST & Fashion-MNIST ($28 \times 28 \times 1$):** 3-layer encoder (filters: 32, 64, 128; kernel $3\times 3$, stride 2, padding 1, LeakyReLU $\alpha=0.2$, BatchNorm) mapping to $d=300$; symmetric transposed-conv decoder ending in Sigmoid (`src/data_preprocessing/conv_ae.py`, `exp18`).
   - **CarDD ($128 \times 128 \times 3$):** 4-layer Conv-AE ($d=128$) and Faithful RAE ($d=64$); also ResNet-18 512-D latent representations in `exp17`. Pre-trained on unaugmented training data with Adam (`lr=1e-3`, batch size 64, 50 epochs, MSE loss).
2. **Vision Foundation Embeddings (DINOv2):**
   - **RGB Benchmarks (CIFAR-10, EuroSAT RGB, GTSRB, Cats & Dogs, Caltech-101, Oxford Flowers 17):** Raw images bilinearly resized to $224 \times 224 \times 3$ and normalized with ImageNet mean/std; $d=384$-dimensional `[CLS]` token extracted from frozen `facebookresearch/dinov2` `dinov2_vits14` (`src/data_preprocessing/dinov2_extractor.py`).

## 3. Data Leakage Safeguards
- Synthetic sample generation, Gate A/B validation, and classifier training run **strictly on training partitions**.
- Test partitions remain untouched until final downstream inference.
- For CarDD 10-fold CV, oversampling and validation execute independently inside each training fold.
