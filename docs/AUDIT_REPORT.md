# Repository Audit Report (Phase 11)

## 1. Successfully Verified Components

- **Repository Isolation & Cleanliness:** Built a standalone repository copy under `CASPER/` preserving the original `E:\Sem07\SDP` workspace untouched. Total size is ~39 MB across ~201 tracked files (no single file exceeds 4 MB; well below GitHub's 100 MB limit).
- **Syntax Compilation:** Executed `python -m compileall -q CASPER` across all Python source files in `src/`, `experiments/`, `datasets/scripts/`, `paper/figures_source/`, `scripts/`, and `tests/` with exit code 0.
- **Unit Tests (`tests/test_methods_and_gates.py`):** Verified $k$-NN self-exclusion and tail-class sizing, Gram–Schmidt orthogonalization including both zero-norm and collinear fallbacks, multiplier caps across M1–M4, COI/MNA strategy-selection policy routing, synthetic diagnostics, and ACSA/G-Mean/Macro-F1 calculations.
- **End-to-End Synthetic Demo (`scripts/run_experiment.py --demo`):** Verified M1–M4 generation, Gate A/B validation, 3-tier stopping, diagnostics, and SVM/RF classification on synthetic data.
- **Pipeline Dry-Run (`scripts/reproduce_results.py`):** Verified that all 12 pipeline stage entry scripts exist at their documented relative paths.
- **Link & Secret Audit:** Verified all relative Markdown links and image paths in `README.md` and `docs/*.md` resolve to existing files, and scanned text files for tokens/secrets (0 hits).

## 2. Tests Performed

| Check | Command | Outcome |
| :--- | :--- | :--- |
| Python bytecode compilation | `python -m compileall -q CASPER` | Passed |
| Modular unit tests | `python -m unittest discover -s tests -v` | Passed (5/5 tests) |
| Synthetic M1–M4 workflow demo | `python scripts/run_experiment.py --demo` | Passed |
| Reproduction stage path check | `python scripts/reproduce_results.py` | Passed (12/12 scripts present) |
| Markdown link & image audit | Python path check across all `.md` files | Passed (0 broken links) |
| File-size & secret scan | Python regex + size audit | Passed (max file 3.63 MB, 0 secrets) |

## 3. Experiments Pending Full Dataset Re-Execution

Full re-execution of `exp17`–`exp24` on the nine real vision benchmarks was **not** re-run during repository packaging because:
1. Raw benchmark image datasets (`CarDD`, `MNIST`, `Fashion-MNIST`, `CIFAR-10`, `EuroSAT RGB`, `GTSRB`, `Cats & Dogs`, `Caltech-101`, `Oxford Flowers 17`) and large pretrained checkpoints (`bst_enc.pth`, `bst_dec.pth`, `rae_decoder.pth`) are intentionally excluded from Git via `.gitignore`.
2. DINOv2 feature extraction (`exp20`, `exp21`), Conv-AE/RAE training (`exp18`–`exp20`), and image-level ResNet-18 fine-tuning (`20` epochs) require GPU compute and downloaded datasets.

## 4. Manual Actions Required for Full Reproduction

1. Download the 9 datasets following [`datasets/dataset_download_instructions.md`](../datasets/dataset_download_instructions.md) (or set `CASPER_DATA_DIR`).
2. Ensure internet access on first run so `torch.hub` downloads `facebookresearch/dinov2` (`dinov2_vits14`) and `torchvision` downloads ImageNet-pretrained `resnet18` weights.
3. Run experiments in the sequence documented in [`docs/experimental_workflow.md`](experimental_workflow.md).
