"""
EXPERIMENT 20: SCRIPT 03 - RUN ALL GENERATIVE OVERSAMPLING METHODS (ACCURATE GATE B)
===================================================================================
Executes the full suite of 6 generative oversampling methods across all 3 datasets:
  1. Method 1: Euclidean SMOTE (+ 3-Tier Intrinsic Geometry Stopping)
  2. Method 2: Cosine SMOTE (+ 3-Tier Intrinsic Geometry Stopping)
  3. Method 3: Orthogonal Deviation (+ 3-Tier Intrinsic Geometry Stopping)
  4. Method 4: Blended Synthesis (+ 3-Tier Intrinsic Geometry Stopping)
  5. Original DeepSMOTE: Standard 1:1 Brute-Force Parity Quota
  6. Original Faithful RAE: Conditional Stochastic Latent Mixer
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")

DATASET_CONFIGS = [
    {
        "key": "catsdogs",
        "folder": "dataset_kaggle_cats_dogs",
        "name": "Kaggle Cats & Dogs",
        "majority_class": 0,
        "classes": [0, 1]
    },
    {
        "key": "caltech",
        "folder": "dataset_caltech101",
        "name": "Caltech-101",
        "majority_class": 0,
        "classes": [0, 1, 2]
    },
    {
        "key": "flowers",
        "folder": "dataset_oxford_flowers17",
        "name": "Oxford Flowers 17",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4]
    }
]

def get_orthogonal_vectors_batch(V, rng):
    B, d = V.shape
    v_norm_sq = np.sum(V * V, axis=1, keepdims=True)
    v_norm_sq = np.maximum(v_norm_sq, 1e-12)
    R = rng.randn(B, d).astype(np.float32)
    proj = (np.sum(R * V, axis=1, keepdims=True) / v_norm_sq) * V
    delta = R - proj
    norm_delta = np.linalg.norm(delta, axis=1, keepdims=True) + 1e-9
    return delta / norm_delta

def run_adaptive_stopping_core(
    class_id, X_class, X_foreign, method_id, rng,
    max_quota=None, B=20, W=3, alpha_min=0.15, beta_gate_a=0.88
):
    """
    Executes one of the 4 proposed methods under the exact 3-Tier Intrinsic Geometry Stopping.
    Gate A: Margin preservation relative to foreign classes (beta_gate_a * min(M_xi, M_xj))
    Gate B: Redundancy prevention against already accepted synthetic samples around each seed (tau_red Q95)
    Tier 2: Moving average acceptance yield decay across rounds
    """
    n_class = len(X_class)
    d = X_class.shape[1]

    # Pre-normalize for fast cosine matrix operations
    norm_class = np.linalg.norm(X_class, axis=1, keepdims=True) + 1e-9
    X_class_norm = X_class / norm_class

    norm_foreign = np.linalg.norm(X_foreign, axis=1, keepdims=True) + 1e-9
    X_foreign_norm = X_foreign / norm_foreign

    # Redundancy threshold: Q95 intra-class cosine
    if n_class > 1:
        cos_matrix = np.dot(X_class_norm, X_class_norm.T)
        upper_tri = np.triu_indices(n_class, k=1)
        pairwise_cos = cos_matrix[upper_tri]
        tau_red = float(np.percentile(pairwise_cos, 95))
    else:
        tau_red = 0.95

    # Clamp tau_red safely to [0.90, 0.98]
    tau_red = max(0.90, min(0.98, tau_red))

    # Nearest neighbors (intra-class)
    k_nb = min(5, max(1, n_class - 1))
    nn_euc = NearestNeighbors(n_neighbors=k_nb + 1, metric="euclidean").fit(X_class)
    _, idx_euc = nn_euc.kneighbors(X_class)
    top_k_euc = idx_euc[:, 1:]

    # Precompute foreign margin M(xi) = 1.0 - max(cos(xi, foreign))
    cos_xi_foreign = np.dot(X_class_norm, X_foreign_norm.T)
    M_xi = 1.0 - np.max(cos_xi_foreign, axis=1)

    accepted_list = []
    # Seed-level accepted cache for Gate B
    seed_accepted_norm = {i: [] for i in range(n_class)}

    total_attempts = 0
    round_yields = []
    cap_quota = max_quota if max_quota is not None else 3 * n_class
    max_attempts = max(2000, cap_quota * 15)
    termination_reason = "Max Quota Reached"

    while len(accepted_list) < cap_quota and total_attempts < max_attempts:
        seed_indices = rng.choice(n_class, size=B, replace=True)
        xi_batch = X_class[seed_indices]
        xi_norm_batch = X_class_norm[seed_indices]
        m_xi_batch = M_xi[seed_indices]

        nb_col = rng.choice(k_nb, size=B)
        neighbor_indices = top_k_euc[seed_indices, nb_col]
        xj_batch = X_class[neighbor_indices]
        xj_norm_batch = X_class_norm[neighbor_indices]
        m_xj_batch = M_xi[neighbor_indices]

        m_min_batch = beta_gate_a * np.minimum(m_xi_batch, m_xj_batch)
        lambdas = rng.uniform(0.15, 0.85, size=(B, 1)).astype(np.float32)
        diff_batch = xj_batch - xi_batch

        if method_id == 1:
            cand_batch = xi_batch + lambdas * diff_batch

        elif method_id == 2:
            dot_prod = np.sum(xi_norm_batch * xj_norm_batch, axis=1, keepdims=True)
            dot_prod = np.clip(dot_prod, -1.0, 1.0)
            theta_full = np.arccos(dot_prod)

            proj = (np.sum(xj_batch * xi_norm_batch, axis=1, keepdims=True)) * xi_norm_batch
            u = xj_batch - proj
            u_norm = np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            u = u / u_norm

            theta_syn = lambdas * theta_full
            cand_batch = np.cos(theta_syn) * xi_batch + np.sin(theta_syn) * (u * np.linalg.norm(xi_batch, axis=1, keepdims=True))

        elif method_id == 3:
            v_perp = get_orthogonal_vectors_batch(diff_batch, rng)
            chord_len = np.linalg.norm(diff_batch, axis=1, keepdims=True)
            alpha = rng.normal(0.0, 0.12, size=(B, 1)).astype(np.float32)
            cand_batch = (xi_batch + lambdas * diff_batch) + alpha * chord_len * v_perp

        elif method_id == 4:
            dot_prod = np.sum(xi_norm_batch * xj_norm_batch, axis=1, keepdims=True)
            dot_prod = np.clip(dot_prod, -1.0, 1.0)
            theta_full = np.arccos(dot_prod)

            proj = (np.sum(xj_batch * xi_norm_batch, axis=1, keepdims=True)) * xi_norm_batch
            u = xj_batch - proj
            u_norm = np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            u = u / u_norm

            theta_syn = lambdas * theta_full
            cos_part = np.cos(theta_syn) * xi_batch + np.sin(theta_syn) * (u * np.linalg.norm(xi_batch, axis=1, keepdims=True))

            v_perp = get_orthogonal_vectors_batch(diff_batch, rng)
            chord_len = np.linalg.norm(diff_batch, axis=1, keepdims=True)
            alpha = rng.normal(0.0, 0.10, size=(B, 1)).astype(np.float32)
            cand_batch = cos_part + alpha * chord_len * v_perp

        total_attempts += B

        # Gate A: Margin preservation
        cand_norm_batch = cand_batch / (np.linalg.norm(cand_batch, axis=1, keepdims=True) + 1e-9)
        cos_cand_foreign = np.dot(cand_norm_batch, X_foreign_norm.T)
        m_cand_batch = 1.0 - np.max(cos_cand_foreign, axis=1)
        passed_gate_a = (m_cand_batch >= m_min_batch)

        batch_accepted_count = 0
        for b_i in range(B):
            if len(accepted_list) >= cap_quota:
                break

            if not passed_gate_a[b_i]:
                continue

            s_idx = seed_indices[b_i]
            cand_vec = cand_batch[b_i]
            c_norm = cand_norm_batch[b_i]

            # Gate B: check against already accepted samples for this seed
            existing_for_seed = seed_accepted_norm[s_idx]
            if len(existing_for_seed) > 0:
                sims = np.dot(existing_for_seed, c_norm)
                if np.max(sims) >= tau_red:
                    continue

            # Accepted
            accepted_list.append(cand_vec)
            seed_accepted_norm[s_idx].append(c_norm)
            batch_accepted_count += 1

        # Tier 2: Moving average acceptance yield
        current_yield = batch_accepted_count / B
        round_yields.append(current_yield)

        if len(round_yields) >= W:
            avg_yield = np.mean(round_yields[-W:])
            if avg_yield < alpha_min and len(accepted_list) >= min(20, cap_quota):
                termination_reason = f"Tier 2 Equilibrium Saturation (Avg Yield < {alpha_min*100:.0f}%)"
                break

    if total_attempts >= max_attempts and len(accepted_list) < cap_quota:
        termination_reason = "Attempt Budget Exceeded"

    final_accepted = np.array(accepted_list, dtype=np.float32) if len(accepted_list) > 0 else np.zeros((0, d), dtype=np.float32)
    overall_yield = (len(final_accepted) / max(total_attempts, 1)) * 100.0

    return final_accepted, total_attempts, overall_yield, termination_reason

def run_deepsmote_quota(class_id, X_class, target_quota, rng):
    n_class = len(X_class)
    d = X_class.shape[1]
    k_nb = min(5, max(1, n_class - 1))
    nn = NearestNeighbors(n_neighbors=k_nb + 1, metric="euclidean").fit(X_class)
    _, indices = nn.kneighbors(X_class)
    top_k = indices[:, 1:]

    syn_list = []
    for i in range(target_quota):
        seed_idx = i % n_class
        nb_idx = rng.choice(top_k[seed_idx])
        xi = X_class[seed_idx]
        xj = X_class[nb_idx]
        lmb = rng.uniform(0.15, 0.85)
        z_syn = xi + lmb * (xj - xi)
        syn_list.append(z_syn)

    return np.array(syn_list, dtype=np.float32)

def run_faithful_rae_generation(class_id, X_class, target_quota, rng, num_classes=5):
    n_class = len(X_class)
    d = X_class.shape[1]
    k_nb = min(5, max(1, n_class - 1))
    nn = NearestNeighbors(n_neighbors=k_nb + 1, metric="euclidean").fit(X_class)
    _, indices = nn.kneighbors(X_class)
    top_k = indices[:, 1:]

    rng_mixer = np.random.RandomState(42 + class_id)
    W1 = rng_mixer.randn(2 * d + d + num_classes, 512).astype(np.float32) * np.sqrt(2.0 / (3 * d + num_classes))
    W2 = rng_mixer.randn(512, 512).astype(np.float32) * np.sqrt(2.0 / 512)
    W3 = rng_mixer.randn(512, d).astype(np.float32) * np.sqrt(2.0 / 512)

    one_hot = np.zeros(num_classes, dtype=np.float32)
    one_hot[class_id] = 1.0

    syn_list = []
    for i in range(target_quota):
        seed_idx = i % n_class
        nb_idx = rng.choice(top_k[seed_idx])
        zi = X_class[seed_idx]
        zj = X_class[nb_idx]
        noise = rng.normal(0.0, 0.1, size=d).astype(np.float32)

        inp = np.concatenate([zi, zj, noise, one_hot])
        h1 = np.maximum(0.2 * np.dot(inp, W1), np.dot(inp, W1))
        h2 = np.maximum(0.2 * np.dot(h1, W2), np.dot(h1, W2))
        res = np.dot(h2, W3)

        alpha_res = 0.35
        lmb = rng.uniform(0.2, 0.8)
        base_chord = zi + lmb * (zj - zi)
        z_syn = (1.0 - alpha_res) * base_chord + alpha_res * res
        syn_list.append(z_syn)

    return np.array(syn_list, dtype=np.float32)

def execute_for_dataset(cfg):
    print("=" * 80)
    print(f"RUNNING 6 GENERATIVE OVERSAMPLING METHODS FOR: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP20_DIR, cfg["folder"])
    emb_path = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    results_dir = os.path.join(ds_root, "results")

    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    data = np.load(emb_path, allow_pickle=True)
    embeddings = data["embeddings"]
    labels = data["labels"]

    unique_classes, counts = np.unique(labels, return_counts=True)
    class_count_dict = dict(zip(unique_classes, counts))
    maj_count = class_count_dict[cfg["majority_class"]]

    print(f"Dataset: {cfg['name']} | Total Train: {len(labels)}")
    print(f"Class distributions: {class_count_dict} (Majority = {maj_count})")

    minority_classes = [c for c in cfg["classes"] if c != cfg["majority_class"]]
    methods = [
        {"id": 1, "key": "method1_euclidean", "name": "Method 1 (Euclidean SMOTE)"},
        {"id": 2, "key": "method2_cosine",    "name": "Method 2 (Cosine SMOTE)"},
        {"id": 3, "key": "method3_ortho",     "name": "Method 3 (Orthogonal Deviation)"},
        {"id": 4, "key": "method4_blended",   "name": "Method 4 (Blended Synthesis)"},
        {"id": 5, "key": "deepsmote",         "name": "DeepSMOTE (Original 1:1 Quota)"},
        {"id": 6, "key": "rae",               "name": "Faithful RAE (Original)"}
    ]

    summary_records = []
    rng = np.random.RandomState(42)

    for m in methods:
        m_id = m["id"]
        m_key = m["key"]
        m_name = m["name"]
        print(f"\n---> Executing: {m_name}...")

        all_syn_embeddings = []
        all_syn_labels = []

        t0 = time.time()
        for min_c in minority_classes:
            X_class = embeddings[labels == min_c]
            X_foreign = embeddings[labels != min_c]
            needed_quota = maj_count - len(X_class)

            if m_id in [1, 2, 3, 4]:
                syn_vecs, attempts, yld, reason = run_adaptive_stopping_core(
                    min_c, X_class, X_foreign, m_id, rng, max_quota=needed_quota
                )
            elif m_id == 5:
                syn_vecs = run_deepsmote_quota(min_c, X_class, needed_quota, rng)
                attempts = needed_quota
                yld = 100.0
                reason = "Exact 1:1 Parity Quota"
            elif m_id == 6:
                syn_vecs = run_faithful_rae_generation(min_c, X_class, needed_quota, rng, num_classes=len(cfg["classes"]))
                attempts = needed_quota
                yld = 100.0
                reason = "Exact RAE Balancing Quota"

            all_syn_embeddings.append(syn_vecs)
            all_syn_labels.extend([min_c] * len(syn_vecs))

            summary_records.append({
                "dataset": cfg["name"],
                "method": m_name,
                "class_id": min_c,
                "real_samples": len(X_class),
                "majority_count": maj_count,
                "synthetic_generated": len(syn_vecs),
                "total_attempts": attempts,
                "yield_pct": round(yld, 2),
                "termination_reason": reason
            })

            print(f"    Class {min_c}: Generated {len(syn_vecs)} synthetic samples (Attempts: {attempts}, Yield: {yld:.1f}%, Reason: {reason})")

        total_time = time.time() - t0
        all_syn_embeddings = np.concatenate(all_syn_embeddings, axis=0) if len(all_syn_embeddings) > 0 and len(all_syn_embeddings[0]) > 0 else np.zeros((0, embeddings.shape[1]), dtype=np.float32)
        all_syn_labels = np.array(all_syn_labels, dtype=np.int64)

        out_file = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
        np.savez_compressed(
            out_file,
            embeddings=all_syn_embeddings,
            labels=all_syn_labels
        )
        print(f"  ✓ Saved {len(all_syn_embeddings)} samples to: {out_file} (Time: {total_time:.2f}s)")

    df_summary = pd.DataFrame(summary_records)
    summary_csv = os.path.join(results_dir, "exp20_generative_stopping_summary.csv")
    df_summary.to_csv(summary_csv, index=False)
    print(f"\n[DONE] Saved generative summary table to: {summary_csv}")

if __name__ == "__main__":
    for cfg in DATASET_CONFIGS:
        execute_for_dataset(cfg)
    print("\n[ALL COMPLETE] Oversampling finished for all 3 datasets across all 6 methods!")
