"""
Faithful Regularized Auto-Encoder (RAE) baseline (Mondal et al., AISTATS 2023).

Note: Full conditional RAE encoder/decoder/critic/mixer training is preserved in:
  - experiments/exp19_cardd_deepsmote_vs_rae/scripts/03_train_faithful_rae_cardd.py
  - experiments/exp20_catsdogs_caltech_flowers_rae/faithful_rae_mnist.py
This module provides the latent-space convex-combination / stochastic-mixer
sampling interface for lightweight benchmarking.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def generate_rae_convex_parity(
    Z_class: np.ndarray,
    target_quota: int,
    k: int = 5,
    noise_std: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate target_quota synthetic minority representations using same-class
    convex combinations with small stochastic perturbation in latent space.
    """
    rng = np.random.RandomState(seed)
    n_class, d = Z_class.shape
    if target_quota <= 0 or n_class < 2:
        return np.zeros((0, d), dtype=Z_class.dtype)

    k_eff = min(k, n_class - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z_class)
    _, indices = nn.kneighbors(Z_class)
    top_k = indices[:, 1:]

    syn = []
    for i in range(target_quota):
        seed_idx = i % n_class
        nb_idx = int(rng.choice(top_k[seed_idx]))
        lam = float(rng.uniform(0.0, 1.0))
        z_conv = (1.0 - lam) * Z_class[seed_idx] + lam * Z_class[nb_idx]
        if noise_std > 0:
            z_conv = z_conv + rng.randn(d).astype(Z_class.dtype) * noise_std
        syn.append(z_conv)
    return np.array(syn, dtype=Z_class.dtype)
