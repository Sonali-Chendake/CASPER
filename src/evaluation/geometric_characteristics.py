"""
Latent geometric characteristic profiling (COI & MNA) and empirical
strategy-selection policy pi(D) (Section 3.3, Eq. 28).
"""

from typing import Dict
import numpy as np
from sklearn.neighbors import NearestNeighbors

from ..methods.common_geometry import l2_normalize


def compute_coi_and_mna(
    X: np.ndarray,
    y: np.ndarray,
    minority_class: int,
    k: int = 5,
) -> Dict[str, float]:
    """
    Compute Class Overlap Index (COI %) and Minority Neighborhood Alignment (MNA)
    for a minority class in latent space.

    - COI (%): Percentage of minority samples whose global 1-NN belongs to a
      different class (y != minority_class).
    - MNA: Mean intra-class cosine similarity between each minority sample and its
      k nearest minority neighbours.
    """
    mask_min = y == minority_class
    X_min = X[mask_min]
    n_min = len(X_min)
    if n_min < 2:
        raise ValueError("Minority class must contain at least 2 samples.")

    # Global 1-NN overlap (COI)
    nn_global = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X)
    _, global_idx = nn_global.kneighbors(X)
    nearest_other_labels = y[global_idx[:, 1]]
    coi_pct = float(np.mean(nearest_other_labels[mask_min] != minority_class) * 100.0)

    # Intra-class k-NN alignment (MNA)
    k_eff = min(k, n_min - 1)
    nn_intra = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(X_min)
    _, intra_idx = nn_intra.kneighbors(X_min)
    X_min_norm = l2_normalize(X_min)
    alignments = [
        float(np.mean(X_min_norm[intra_idx[i, 1:]] @ X_min_norm[i]))
        for i in range(n_min)
    ]
    mna = float(np.mean(alignments))

    return {"coi_pct": coi_pct, "mna": mna, "n_min": float(n_min)}


def select_strategy_policy(coi_pct: float, mna: float) -> str:
    """
    Empirical strategy-selection policy pi(D) (Section 3.3, Eq. 28):
      - M4 if MNA >= 0.80
      - M1 if COI >= 10% and MNA < 0.80
      - M2 if 4% <= COI < 10% and MNA < 0.80
      - M3 if COI < 4% and MNA < 0.80
    """
    if mna >= 0.80:
        return "M4: Cosine-Perpendicular"
    if coi_pct >= 10.0:
        return "M1: Euclidean"
    if coi_pct >= 4.0:
        return "M2: Cosine"
    return "M3: Perpendicular"
