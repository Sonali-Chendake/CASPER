"""
EXPERIMENT 21: SCRIPT 04 - RUN ALL GENERATIVE OVERSAMPLING METHODS
==================================================================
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

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SUMMARY_DIR = os.path.join(EXP21_DIR, "unified_summary")
os.makedirs(SUMMARY_DIR, exist_ok=True)

DATASET_CONFIGS = [
    {
        "key": "cifar10",
        "folder": "dataset_cifar10",
        "name": "CIFAR-10",
        "majority_class": 0,
        "classes": [0, 1]
    },
    {
        "key": "eurosat",
        "folder": "dataset_eurosat",
        "name": "EuroSAT RGB",
        "majority_class": 0,
        "classes": [0, 1]
    },
    {
        "key": "gtsrb",
        "folder": "dataset_gtsrb",
        "name": "GTSRB",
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
    Executes one of the 4 proposed methods under 3-Tier Intrinsic Geometry Stopping.
    Gate A: Margin preservation relative to foreign classes (beta_gate_a * min(M_xi, M_xj))
    Gate B: Redundancy prevention against already accepted synthetic samples around each seed (tau_red Q95)
    Tier 2: Moving average acceptance yield decay across rounds
    """
    n_class = len(X_class)
    d = X_class.shape[1]

    norm_class = np.linalg.norm(X_class, axis=1, keepdims=True) + 1e-9
    X_class_norm = X_class / norm_class

    norm_foreign = np.linalg.norm(X_foreign, axis=1, keepdims=True) + 1e-9
    X_foreign_norm = X_foreign / norm_foreign

    if n_class > 1:
        cos_matrix = np.dot(X_class_norm, X_class_norm.T)
        upper_tri = np.triu_indices(n_class, k=1)
        pairwise_cos = cos_matrix[upper_tri]
        tau_red = float(np.percentile(pairwise_cos, 95))
    else:
        tau_red = 0.95

    tau_red = max(0.90, min(0.98, tau_red))

    k_nb = min(5, max(1, n_class - 1))
    nn_euc = NearestNeighbors(n_neighbors=k_nb + 1, metric="euclidean").fit(X_class)
    _, idx_euc = nn_euc.kneighbors(X_class)
    top_k_euc = idx_euc[:, 1:]

    cos_xi_foreign = np.dot(X_class_norm, X_foreign_norm.T)
    M_xi = 1.0 - np.max(cos_xi_foreign, axis=1)

    accepted_list = []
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

            # Gate B: redundancy check against seed's accepted samples
            existing_for_seed = seed_accepted_norm[s_idx]
            if len(existing_for_seed) > 0:
                sims = np.dot(existing_for_seed, c_norm)
                if np.max(sims) >= tau_red:
                    continue

            accepted_list.append(cand_vec)
            seed_accepted_norm[s_idx].append(c_norm)
            batch_accepted_count += 1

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
    b1 = np.zeros(512, dtype=np.float32)
    W2 = rng_mixer.randn(512, 512).astype(np.float32) * np.sqrt(2.0 / 512)
    b2 = np.zeros(512, dtype=np.float32)
    W3 = rng_mixer.randn(512, d).astype(np.float32) * np.sqrt(2.0 / 512) * 0.15
    b3 = np.zeros(d, dtype=np.float32)

    one_hot = np.zeros(num_classes, dtype=np.float32)
    one_hot[min(class_id, num_classes - 1)] = 1.0

    syn_list = []
    for i in range(target_quota):
        seed_idx = i % n_class
        nb_idx = rng.choice(top_k[seed_idx])
        xi = X_class[seed_idx]
        xj = X_class[nb_idx]
        delta_in = xj - xi
        z_stoch = rng.randn(d).astype(np.float32) * 0.05

        inp = np.concatenate([xi, delta_in, z_stoch, one_hot])
        h1 = np.maximum(0, np.dot(inp, W1) + b1)
        h2 = np.maximum(0, np.dot(h1, W2) + b2)
        perturbation = np.dot(h2, W3) + b3
        lmb = rng.uniform(0.2, 0.8)
        z_syn = xi + lmb * delta_in + perturbation
        syn_list.append(z_syn)

    return np.array(syn_list, dtype=np.float32)

def execute_generative_pipeline_for_dataset(cfg):
    print("=" * 80)
    print(f"RUNNING GENERATIVE OVERSAMPLING: {cfg['name'].upper()}")
    print("=" * 80)

    ds_root = os.path.join(EXP21_DIR, cfg["folder"])
    emb_path = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    gen_dir = os.path.join(ds_root, "generated_embeddings")
    results_dir = os.path.join(ds_root, "results")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    data = np.load(emb_path, allow_pickle=True)
    X_train = data["embeddings"]
    y_train = data["labels"]

    class_counts = {c: np.sum(y_train == c) for c in cfg["classes"]}
    maj_count = class_counts[cfg["majority_class"]]
    print(f"Loaded train embeddings: {X_train.shape}, Class distribution: {class_counts}")

    minority_classes = [c for c in cfg["classes"] if c != cfg["majority_class"]]
    quota_targets = {c: maj_count - class_counts[c] for c in minority_classes}

    methods = [
        ("method1_euclidean", "Method 1 (Euclidean)", 1, "adaptive"),
        ("method2_cosine",    "Method 2 (Cosine)",    2, "adaptive"),
        ("method3_ortho",     "Method 3 (Orthogonal)",3, "adaptive"),
        ("method4_blended",   "Method 4 (Blended)",   4, "adaptive"),
        ("deepsmote",         "DeepSMOTE (Original)", 5, "quota"),
        ("rae",               "Faithful RAE",         6, "rae")
    ]

    kinetics_records = []

    for m_key, m_name, m_id, m_type in methods:
        print(f"\n>>> Executing {m_name} across minority classes...")
        t_start = time.time()
        syn_embeddings_all = []
        syn_labels_all = []

        for cid in minority_classes:
            X_c = X_train[y_train == cid]
            X_foreign = X_train[y_train != cid]
            quota = quota_targets[cid]
            rng = np.random.RandomState(42 + cid * 10 + m_id)

            if m_type == "adaptive":
                syn_c, attempts, yld, reason = run_adaptive_stopping_core(
                    class_id=cid, X_class=X_c, X_foreign=X_foreign,
                    method_id=m_id, rng=rng, max_quota=quota
                )
            elif m_type == "quota":
                syn_c = run_deepsmote_quota(class_id=cid, X_class=X_c, target_quota=quota, rng=rng)
                attempts = quota
                yld = 100.0
                reason = "Exact Quota Parity"
            elif m_type == "rae":
                syn_c = run_faithful_rae_generation(class_id=cid, X_class=X_c, target_quota=quota, rng=rng, num_classes=len(cfg["classes"]))
                attempts = quota
                yld = 100.0
                reason = "Faithful RAE Parity"

            if len(syn_c) > 0:
                syn_embeddings_all.append(syn_c)
                syn_labels_all.extend([cid] * len(syn_c))

            kinetics_records.append({
                "dataset": cfg["name"],
                "method_key": m_key,
                "method_name": m_name,
                "class_id": cid,
                "real_samples": len(X_c),
                "target_quota": quota,
                "accepted_synthetic": len(syn_c),
                "total_attempts": attempts,
                "acceptance_yield_pct": round(yld, 2),
                "termination_reason": reason
            })
            print(f"    Class {cid}: Accepted {len(syn_c)} / {quota} target (Yield: {yld:.1f}%) -> {reason}")

        elapsed = time.time() - t_start

        if len(syn_embeddings_all) > 0:
            final_syn_embs = np.vstack(syn_embeddings_all)
            final_syn_lbls = np.array(syn_labels_all, dtype=np.int64)
        else:
            final_syn_embs = np.zeros((0, X_train.shape[1]), dtype=np.float32)
            final_syn_lbls = np.zeros(0, dtype=np.int64)

        out_syn_path = os.path.join(gen_dir, f"{m_key}_synthetic_embeddings.npz")
        np.savez_compressed(out_syn_path, embeddings=final_syn_embs, labels=final_syn_lbls)
        print(f"  ✓ Saved {m_name} ({len(final_syn_embs)} synthetic latents) in {elapsed:.2f}s to {out_syn_path}")

    df_kin = pd.DataFrame(kinetics_records)
    kin_path = os.path.join(results_dir, "stopping_kinetics_log.csv")
    df_kin.to_csv(kin_path, index=False)
    print(f"  ✓ Saved stopping kinetics log to {kin_path}")
    return kinetics_records

def main():
    print("=" * 80)
    print("EXPERIMENT 21: BATCH GENERATIVE OVERSAMPLING ACROSS ALL DATASETS")
    print("=" * 80)

    all_kinetics = []
    t0 = time.time()
    for cfg in DATASET_CONFIGS:
        records = execute_generative_pipeline_for_dataset(cfg)
        all_kinetics.extend(records)

    df_master_kin = pd.DataFrame(all_kinetics)
    master_kin_csv = os.path.join(SUMMARY_DIR, "consolidated_stopping_kinetics.csv")
    df_master_kin.to_csv(master_kin_csv, index=False)
    print("\n" + "=" * 80)
    print(f"ALL OVERSAMPLING COMPLETED IN {time.time()-t0:.1f}s")
    print(f"Master kinetics saved to: {master_kin_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
