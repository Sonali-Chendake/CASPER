"""
EXPERIMENT 19: STEP 1 - PREPARE CARDD DATASET AND EMBEDDINGS
============================================================
Prepares the 575 CarDD 2-Class image dataset (500 Scratch vs 75 Tire Flat)
and extracts/loads the DINOv2 (384-D) latent embeddings.
"""

import os
import sys
import time
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
DATA_DIR = os.path.join(EXP_DIR, "data")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")

for d in [EMBEDDINGS_DIR, DATA_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Reference embedding file from Exp 15 / Exp 17
REF_EMB_PATH = os.path.join(
    os.path.dirname(EXP_DIR),
    "Experiment_15_DINOv2_RAE_Generative_Evaluation",
    "embeddings",
    "cardd_dinov2_embeddings.npz"
)

print("=" * 80)
print("EXPERIMENT 19: STEP 1 - PREPARE CARDD DATASET AND DINOv2 EMBEDDINGS")
print("=" * 80)

if os.path.exists(REF_EMB_PATH):
    print(f"Loading existing DINOv2 embeddings from: {REF_EMB_PATH}")
    raw = np.load(REF_EMB_PATH, allow_pickle=True)
    embeddings = raw["embeddings"]
    labels = raw["labels"]
    paths = raw["paths"]
else:
    raise FileNotFoundError(f"Reference embedding file not found at {REF_EMB_PATH}")

print(f"[DATASET INFO]")
print(f"  • Total Images : {len(paths)}")
print(f"  • Scratch (0)  : {np.sum(labels == 0)}")
print(f"  • Tire Flat (1): {np.sum(labels == 1)}")
print(f"  • Imbalance Ratio: {np.sum(labels == 0) / np.sum(labels == 1):.2f} : 1")
print(f"  • DINOv2 Shape : {embeddings.shape}")

out_emb_path = os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz")
np.savez_compressed(
    out_emb_path,
    embeddings=embeddings,
    labels=labels,
    paths=paths
)
print(f"[SUCCESS] Saved DINOv2 embeddings to: {out_emb_path}")
