"""M1: Euclidean Generation (Section 2.2.1, Eqs. 4-5)."""

from typing import Dict, Optional, Tuple
import numpy as np

from ..common_geometry import run_casper_generation


def m1_candidate(
    z_i: np.ndarray,
    z_j: np.ndarray,
    rng: np.random.RandomState,
    lam_range: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """
    Generate candidate via Euclidean linear chord interpolation (Eq. 5):
        z_syn = z_i + lambda * (z_j - z_i), lambda ~ U(lam_low, lam_high).
    """
    lam = float(rng.uniform(lam_range[0], lam_range[1]))
    return z_i + lam * (z_j - z_i)


def generate_m1_euclidean(
    Z_class: np.ndarray,
    Z_foreign: np.ndarray,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    n_maj_ref: Optional[int] = None,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, Dict]:
    """Run M1 (Euclidean k-NN + chord interpolation) with CASPER validation/stopping."""
    return run_casper_generation(
        Z_class=Z_class,
        Z_foreign=Z_foreign,
        candidate_fn=lambda zi, zj, r: m1_candidate(zi, zj, r, lam_range=lam_range),
        neighbor_metric="euclidean",
        n_maj_ref=n_maj_ref,
        seed=seed,
        **kwargs,
    )
