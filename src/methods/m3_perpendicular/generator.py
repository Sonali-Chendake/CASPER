"""M3: Perpendicular Generation (Section 2.2.3, Eqs. 8-10)."""

from typing import Dict, Optional, Tuple
import numpy as np

from ..common_geometry import gram_schmidt_orthogonal, run_casper_generation


def m3_candidate(
    z_i: np.ndarray,
    z_j: np.ndarray,
    rng: np.random.RandomState,
    lam_range: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """
    Generate candidate via Gram-Schmidt orthogonal perturbation (Eqs. 8-10):
        v = z_j - z_i
        Delta_z = v - ((v^T z_i) / (z_i^T z_i)) z_i
        z_syn = z_i + lambda * ||z_j - z_i||_2 * (Delta_z / ||Delta_z||_2)
    """
    v = z_j - z_i
    step_scale = float(np.linalg.norm(v))
    delta_unit = gram_schmidt_orthogonal(v, z_i, rng)
    lam = float(rng.uniform(lam_range[0], lam_range[1]))
    return z_i + lam * step_scale * delta_unit


def generate_m3_perpendicular(
    Z_class: np.ndarray,
    Z_foreign: np.ndarray,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    n_maj_ref: Optional[int] = None,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, Dict]:
    """Run M3 (Euclidean k-NN + perpendicular step) with CASPER validation/stopping."""
    return run_casper_generation(
        Z_class=Z_class,
        Z_foreign=Z_foreign,
        candidate_fn=lambda zi, zj, r: m3_candidate(zi, zj, r, lam_range=lam_range),
        neighbor_metric="euclidean",
        n_maj_ref=n_maj_ref,
        seed=seed,
        **kwargs,
    )
