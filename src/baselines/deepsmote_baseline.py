"""
DeepSMOTE latent-space 1:1 parity baseline (Dablain et al., 2023) as evaluated
in Experiments 18, 19, 20, and 21.
"""

from typing import Optional
import numpy as np
from sklearn.neighbors import NearestNeighbors


def generate_deepsmote_parity(
    Z_class: np.ndarray,
    target_quota: int,
    k: int = 5,
    lam_range: tuple = (0.15, 0.85),
    seed: int = 42,
) -> np.ndarray:
    """
    Generate target_quota synthetic minority latent samples via Euclidean k-NN
    SMOTE interpolation up to 1:1 parity with the majority class.
    """
    rng = np.random.RandomState(seed)
    n_class = len(Z_class)
    if target_quota <= 0 or n_class < 2:
        return np.zeros((0, Z_class.shape[1]), dtype=Z_class.dtype)

    k_eff = min(k, n_class - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z_class)
    _, indices = nn.kneighbors(Z_class)
    top_k = indices[:, 1:]

    syn = []
    for i in range(target_quota):
        seed_idx = i % n_class
        nb_idx = int(rng.choice(top_k[seed_idx]))
        lam = float(rng.uniform(lam_range[0], lam_range[1]))
        syn.append(Z_class[seed_idx] + lam * (Z_class[nb_idx] - Z_class[seed_idx]))
    return np.array(syn, dtype=Z_class.dtype)
