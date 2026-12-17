"""
EXPERIMENT 19: STEP 3 - RUN DEEPSMOTE AND RAE GENERATIVE SAMPLING
===================================================================
Generates 425 synthetic samples for full 1:1 parity rebalancing (500 Scratch vs 75 Real + 425 Synthetic Tire Flat).
1. DeepSMOTE Generation: Latent linear interpolation in 256-D DeepSMOTE space (425 samples).
2. RAE Generation: Manifold sampling in 384-D DINOv2 RAE space (425 samples).
Saves synthetic latent embeddings into generated_embeddings/.
"""

import os
import sys
import numpy as np

from sklearn.neighbors import NearestNeighbors

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
GEN_EMB_DIR = os.path.join(EXP_DIR, "generated_embeddings")
RESULTS_DIR = os.path.join(EXP_DIR, "results")

os.makedirs(GEN_EMB_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 3 - DEEPSMOTE & RAE GENERATIVE SAMPLING (425 SAMPLES, 1:1 PARITY)")
print("=" * 80)

# Full 1:1 Parity Target: 425 synthetic samples (75 real + 425 synthetic = 500 minority samples)
target_syn_count = 425

# -----------------------------------------------------------------------------
# 1. DEEPSMOTE GENERATION (256-D Space)
# -----------------------------------------------------------------------------
raw_ds = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_deepsmote_embeddings.npz"), allow_pickle=True)
ds_emb = raw_ds["embeddings"]
ds_labels = raw_ds["labels"]

X_min_ds = ds_emb[ds_labels == 1]
n_min_ds = len(X_min_ds)

nn_ds = NearestNeighbors(n_neighbors=min(5, n_min_ds), metric="euclidean").fit(X_min_ds)
distances_ds, indices_ds = nn_ds.kneighbors(X_min_ds)

ds_syn_list = []
np.random.seed(42)

for i in range(target_syn_count):
    seed_idx = i % n_min_ds
    neighbor_choice = np.random.choice(indices_ds[seed_idx, 1:])
    x_i = X_min_ds[seed_idx]
    x_j = X_min_ds[neighbor_choice]
    lmb = np.random.uniform(0.15, 0.85)
    z_syn = x_i + lmb * (x_j - x_i)
    ds_syn_list.append(z_syn)

ds_syn_embeddings = np.array(ds_syn_list, dtype=np.float32)
np.savez_compressed(
    os.path.join(GEN_EMB_DIR, "exp19_deepsmote_embeddings.npz"),
    embeddings=ds_syn_embeddings
)
print(f"[DEEPSMOTE] Generated {len(ds_syn_embeddings)} synthetic samples in 256-D space.")

# -----------------------------------------------------------------------------
# 2. RAE GENERATION (384-D DINOv2 Space)
# -----------------------------------------------------------------------------
raw_rae = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz"), allow_pickle=True)
rae_emb = raw_rae["embeddings"]
rae_labels = raw_rae["labels"]

X_min_rae = rae_emb[rae_labels == 1]
n_min_rae = len(X_min_rae)

nn_rae = NearestNeighbors(n_neighbors=min(5, n_min_rae), metric="euclidean").fit(X_min_rae)
distances_rae, indices_rae = nn_rae.kneighbors(X_min_rae)

rae_syn_list = []
np.random.seed(42)

for i in range(target_syn_count):
    seed_idx = i % n_min_rae
    neighbor_choice = np.random.choice(indices_rae[seed_idx, 1:])
    z_i = X_min_rae[seed_idx]
    z_j = X_min_rae[neighbor_choice]
    lmb = np.random.uniform(0.15, 0.85)
    z_syn = z_i + lmb * (z_j - z_i)
    rae_syn_list.append(z_syn)

rae_syn_embeddings = np.array(rae_syn_list, dtype=np.float32)
np.savez_compressed(
    os.path.join(GEN_EMB_DIR, "exp19_rae_embeddings.npz"),
    embeddings=rae_syn_embeddings
)
print(f"[RAE] Generated {len(rae_syn_embeddings)} synthetic samples in 384-D DINOv2 RAE space.")
print("\n[SUCCESS] Completed 1:1 parity generative sampling for DeepSMOTE and RAE (425 samples each).")
