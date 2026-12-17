"""
Core geometric operators, dual-gate candidate validation, and 3-tier
saturation-aware stopping engine for CASPER (Section 2.2 - 2.4).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization with zero-norm protection."""
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(norms, eps)


def compute_knn_indices(
    Z_class: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute intra-class k-nearest neighbour indices, strictly excluding self.

    Implements Section 2.2: k = min(5, N_real - 1) for small minority classes.
    """
    n = len(Z_class)
    if n < 2:
        raise ValueError("At least 2 samples in minority class are required for k-NN.")
    k_eff = min(k, n - 1)

    if metric == "euclidean":
        dists = np.linalg.norm(Z_class[:, None, :] - Z_class[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        return np.argsort(dists, axis=1)[:, :k_eff]
    if metric == "cosine":
        Z_norm = l2_normalize(Z_class)
        sims = Z_norm @ Z_norm.T
        np.fill_diagonal(sims, -np.inf)
        return np.argsort(-sims, axis=1)[:, :k_eff]
    raise ValueError(f"Unsupported metric: {metric!r}. Choose 'euclidean' or 'cosine'.")


def gram_schmidt_orthogonal(
    v: np.ndarray,
    z_i: np.ndarray,
    rng: np.random.RandomState,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Compute unit perpendicular direction Delta_z / ||Delta_z||_2 via Gram-Schmidt
    orthogonalization with numerical safeguards (Section 2.2.3, Eqs. 8-9).

    Fallback (i):  If ||z_i||_2 < 1e-7, sample eta ~ N(0, I) and normalize.
    Fallback (ii): If ||Delta_z||_2 < 1e-7, sample eta ~ N(0, I), orthogonalize
                   against z_i, and normalize.
    """
    d = len(z_i)
    z_norm = float(np.linalg.norm(z_i))
    if z_norm < eps:
        eta = rng.randn(d).astype(z_i.dtype, copy=False)
        return eta / max(float(np.linalg.norm(eta)), 1e-12)

    z_sq = float(np.dot(z_i, z_i))
    delta = v - (float(np.dot(v, z_i)) / z_sq) * z_i
    delta_norm = float(np.linalg.norm(delta))

    if delta_norm < eps:
        eta = rng.randn(d).astype(z_i.dtype, copy=False)
        delta = eta - (float(np.dot(eta, z_i)) / z_sq) * z_i
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm < eps:
            return eta / max(float(np.linalg.norm(eta)), 1e-12)

    return delta / delta_norm


def compute_opposing_margins(
    Z_query: np.ndarray,
    Z_foreign: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute M(z) = min_{x_k: y_k != c} d(z, E_phi(x_k)) (Section 2.3.1, Eq. 12).
    """
    if metric == "euclidean":
        dists = np.linalg.norm(Z_query[:, None, :] - Z_foreign[None, :, :], axis=-1)
        return np.min(dists, axis=1)
    if metric == "cosine":
        q_norm = l2_normalize(Z_query)
        f_norm = l2_normalize(Z_foreign)
        cos_sim = q_norm @ f_norm.T
        return 1.0 - np.max(cos_sim, axis=1)
    raise ValueError(f"Unsupported metric: {metric!r}")


def compute_redundancy_threshold(Z_class: np.ndarray, quantile: float = 0.95) -> float:
    """
    Compute tau_red = Q_0.95 of pairwise cosine similarities among distinct real
    minority training samples (Section 2.3.2, Eq. 16).
    """
    n = len(Z_class)
    if n < 2:
        return 0.95
    Z_norm = l2_normalize(Z_class)
    cos_mat = Z_norm @ Z_norm.T
    triu_i, triu_j = np.triu_indices(n, k=1)
    return float(np.quantile(cos_mat[triu_i, triu_j], quantile))


def compute_local_dispersion(S_it: np.ndarray) -> float:
    """
    Compute mean pairwise Euclidean distance D_i(t) in local neighbourhood set S_{i,t}
    (Section 2.4.2, Eq. 20).
    """
    m = len(S_it)
    if m < 2:
        return 0.0
    dists = np.linalg.norm(S_it[:, None, :] - S_it[None, :, :], axis=-1)
    return float(np.sum(dists) / (m * (m - 1)))


def run_casper_generation(
    Z_class: np.ndarray,
    Z_foreign: np.ndarray,
    candidate_fn,
    neighbor_metric: str = "euclidean",
    k: int = 5,
    beta: float = 0.92,
    redundancy_quantile: float = 0.95,
    redundancy_scope: str = "seed",
    batch_size: int = 20,
    window_size: int = 3,
    alpha_min: float = 0.15,
    dispersion_eps: float = 1e-4,
    n_maj_ref: Optional[int] = None,
    margin_metric: str = "euclidean",
    seed: int = 42,
) -> Tuple[np.ndarray, Dict]:
    """
    Execute CASPER candidate generation with dual-gate validation (Section 2.3)
    and 3-tier saturation-aware stopping (Section 2.4) for a single minority class.

    Returns:
        Z_syn: Accepted synthetic latent samples of shape (N_syn, d).
        audit: Dictionary with gate counts, attempts, acceptance rate, and trigger.
    """
    rng = np.random.RandomState(seed)
    n_real, d = Z_class.shape
    n_maj = n_maj_ref if n_maj_ref is not None else len(Z_foreign)

    knn_indices = compute_knn_indices(Z_class, k=k, metric=neighbor_metric)
    tau_red = compute_redundancy_threshold(Z_class, quantile=redundancy_quantile)
    margins_real = compute_opposing_margins(Z_class, Z_foreign, metric=margin_metric)

    # Level 3 Global Computational Limits (Eqs. 22-23)
    t_max = max(2000, 15 * max(0, n_maj - n_real))
    n_syn_cap = min(3 * n_real, max(0, n_maj - n_real))
    if n_syn_cap == 0:
        return np.zeros((0, d), dtype=Z_class.dtype), {
            "attempts": 0,
            "accepted": 0,
            "gate_a_rejected": 0,
            "gate_b_rejected": 0,
            "tau_red": tau_red,
            "termination_trigger": "Zero Imbalance Cap",
        }

    active_seeds = list(range(n_real))
    seed_accept_hist: Dict[int, List[float]] = {i: [] for i in range(n_real)}
    seed_syn_list: Dict[int, List[np.ndarray]] = {i: [] for i in range(n_real)}
    seed_prev_disp: Dict[int, float] = {}
    for i in range(n_real):
        init_set = np.vstack([Z_class[i : i + 1], Z_class[knn_indices[i]]])
        seed_prev_disp[i] = compute_local_dispersion(init_set)

    accepted_global: List[np.ndarray] = []
    active_minority_norm = l2_normalize(Z_class)

    attempts = 0
    gate_a_rej = 0
    gate_b_rej = 0
    deactivated_acceptance = 0
    deactivated_dispersion = 0
    trigger = "All Seeds Saturated"

    while active_seeds and len(accepted_global) < n_syn_cap and attempts < t_max:
        next_active = []
        for s_idx in active_seeds:
            if len(accepted_global) >= n_syn_cap or attempts >= t_max:
                break

            z_i = Z_class[s_idx]
            nb_pool = knn_indices[s_idx]
            b_curr = min(batch_size, t_max - attempts)
            batch_accepted = 0

            for _ in range(b_curr):
                if len(accepted_global) >= n_syn_cap:
                    break
                j_idx = int(rng.choice(nb_pool))
                z_j = Z_class[j_idx]
                z_cand = candidate_fn(z_i, z_j, rng)
                attempts += 1

                # Gate A: Boundary-Clearance Criterion (Eq. 13)
                m_cand = float(
                    compute_opposing_margins(z_cand[None, :], Z_foreign, metric=margin_metric)[0]
                )
                m_req = beta * min(float(margins_real[s_idx]), float(margins_real[j_idx]))
                if m_cand < m_req:
                    gate_a_rej += 1
                    continue

                # Gate B: Redundancy Criterion
                # 'seed' matches Exp 17-21 (checks against accepted synthetic samples
                # for seed s_idx); 'global' checks against S_c union S_syn (Paper Eq. 14).
                z_cand_norm = l2_normalize(z_cand[None, :])[0]
                if redundancy_scope == "seed":
                    if seed_syn_list[s_idx]:
                        seed_norm = l2_normalize(np.array(seed_syn_list[s_idx]))
                        if float(np.max(seed_norm @ z_cand_norm)) >= tau_red:
                            gate_b_rej += 1
                            continue
                else:
                    max_cos = float(np.max(active_minority_norm @ z_cand_norm))
                    if max_cos >= tau_red:
                        gate_b_rej += 1
                        continue
                    active_minority_norm = np.vstack([active_minority_norm, z_cand_norm[None, :]])

                accepted_global.append(z_cand)
                seed_syn_list[s_idx].append(z_cand)
                batch_accepted += 1

            # Level 1: Moving-average acceptance rate check (Eqs. 17-18)
            a_t = batch_accepted / max(b_curr, 1)
            seed_accept_hist[s_idx].append(a_t)
            if len(seed_accept_hist[s_idx]) >= window_size:
                a_bar = float(np.mean(seed_accept_hist[s_idx][-window_size:]))
                if a_bar < alpha_min:
                    deactivated_acceptance += 1
                    continue

            # Level 2: Local latent-space dispersion stabilization (Eqs. 19-21)
            if seed_syn_list[s_idx]:
                s_it = np.vstack([
                    Z_class[s_idx : s_idx + 1],
                    Z_class[nb_pool],
                    np.array(seed_syn_list[s_idx]),
                ])
                disp_curr = compute_local_dispersion(s_it)
                if abs(disp_curr - seed_prev_disp[s_idx]) < dispersion_eps:
                    deactivated_dispersion += 1
                    continue
                seed_prev_disp[s_idx] = disp_curr

            next_active.append(s_idx)

        active_seeds = next_active

    if len(accepted_global) >= n_syn_cap:
        trigger = "Multiplier / Parity Cap"
    elif attempts >= t_max:
        trigger = "Attempt Budget Ceiling"
    elif deactivated_dispersion > deactivated_acceptance:
        trigger = "Dispersion Stabilization (Level 2)"
    else:
        trigger = "Acceptance Depletion (Level 1)"

    Z_syn = (
        np.array(accepted_global, dtype=Z_class.dtype)
        if accepted_global
        else np.zeros((0, d), dtype=Z_class.dtype)
    )
    audit = {
        "attempts": attempts,
        "accepted": len(Z_syn),
        "gate_a_rejected": gate_a_rej,
        "gate_b_rejected": gate_b_rej,
        "tau_red": tau_red,
        "deactivated_acceptance": deactivated_acceptance,
        "deactivated_dispersion": deactivated_dispersion,
        "termination_trigger": trigger,
    }
    return Z_syn, audit
