# Reproducibility Guide

## 1. Environment & Verified Dependencies

All repository scripts were syntax-checked and unit-tested under **Python 3.13.5** with the following core packages (see [`requirements.txt`](../requirements.txt)):

- `numpy==2.2.6`, `pandas==2.3.1`, `scipy==1.16.1`
- `scikit-learn==1.7.1`, `imbalanced-learn==0.14.2`
- `matplotlib==3.10.3`, `pillow==11.3.0`, `opencv-python==4.12.0.88`, `tqdm==4.67.1`
- `torch` (`>=2.5.0`) and `torchvision` (`>=0.20.0`)

## 2. Random Seeds & Determinism

- Downstream multi-seed evaluations use the standardized seed set `{42, 100, 2024}` (Paper Section 2.5.3).
- Core generation and evaluation scripts initialize `RANDOM_SEED = 42` (`np.random.RandomState(42)` / `torch.manual_seed(42)`).
- Minor floating-point variations may occur across CPU vs. CUDA hardware backends or different PyTorch/cuDNN versions.

## 3. Hardware Requirements

- **CPU-only execution:** Supported for all latent-space generation (M1–M4), Gate A/B validation, COI/MNA profiling, SVM/RF/MLP probes, and statistical suitability scripts (`exp17` generation, `exp21` stages 3–7, `exp23`, `exp24`).
- **GPU recommended:** Feature extraction with DINOv2 ViT-S/14 (`exp20`, `exp21`), Conv-AE / Faithful RAE training (`exp18`, `exp19`, `exp20`), and image-level ResNet-18 fine-tuning (`20` epochs, batch size `32`). On CarDD, paper Table 8 reports generation runtimes of `0.49 s – 0.71 s` and peak GPU memory of `202 – 208 MB` for M1–M4.

## 4. Paper vs. Vectorized Script Parameter Notes

To preserve exact scientific traceability, we document two minor implementation variations present in the original experiment scripts:
1. **Interpolation $\lambda$ range:** Paper Eqs. (5), (7), (10), (11) state $\lambda \sim \mathcal{U}(0, 1)$, while the vectorized experiment scripts (`exp17`, `exp18`, `exp20`, `exp21`) sample $\lambda \sim \mathcal{U}(0.15, 0.85)$ to avoid near-identical endpoint copies. Both options are parameterized in `src/methods/`.
2. **Gate A boundary metric & $\beta$:** Paper Eq. (12)–(13) writes Euclidean opposing distance with $\beta = 0.92$; vectorized scripts in `exp17`/`exp18` use cosine margin $1 - \max\cos(\cdot)$ with $\beta = 0.92$, while `exp20`/`exp21` use $\beta = 0.88$. Each preserved experiment script retains its exact original parameters so reported CSVs remain traceable.
3. **Gate B redundancy scope:** Paper Eq. (14) defines $\mathcal{S}_c^* = \mathcal{S}_c \cup \mathcal{S}_{\text{syn}}^{(c)}$, whereas the vectorized experiment scripts (`exp17`, `exp18`, `exp20`, `exp21`) check Gate B against already-accepted synthetic vectors in the seed's local region (`S_syn_seeds[s_i]`). `src/methods/common_geometry.py` defaults to `redundancy_scope="seed"` to match the experiments and supports `redundancy_scope="global"` for Eq. (14).

## 5. Verification Status Summary

See [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md) for the complete list of checks performed in this repository:
- **Verified in this session:** All Python scripts compile (`compileall`), modular `src/` unit tests (`tests/test_methods_and_gates.py`) pass, synthetic CLI demo (`scripts/run_experiment.py --demo`) executes end-to-end, all referenced figures and CSV tables exist.
- **Pending manual/external execution:** Full re-runs of `exp17`–`exp24` require downloading the 9 benchmark datasets (`datasets/dataset_download_instructions.md`), pretrained weights, and GPU compute for ResNet-18 / RAE training.
