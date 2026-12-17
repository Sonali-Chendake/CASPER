"""M4: Cosine-Perpendicular Generation — Proposed Method (Section 2.2.4, Eq. 11)."""

from typing import Dict, Optional, Tuple
import numpy as np

from ..common_geometry import gram_schmidt_orthogonal, run_casper_generation


def m4_candidate(
    z_i: np.ndarray,
    z_j: np.ndarray,
    rng: np.random.RandomState,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    alpha_std: float = 0.10,
    alpha_clip: Tuple[float, float] = (-0.25, 0.25),
) -> np.ndarray:
    """
    Generate candidate via combined Cosine-Perpendicular operator (Eq. 11):
        z_syn = z_i + lambda * (z_j - z_i) + alpha * ||z_j - z_i||_2 * (Delta_z / ||Delta_z||_2)
    where lambda ~ U(0, 1), alpha ~ N(0, sigma^2) clipped to [-0.25, 0.25] (sigma=0.10).
    """
    v = z_j - z_i
    step_scale = float(np.linalg.norm(v))
    delta_unit = gram_schmidt_orthogonal(v, z_i, rng)
    lam = float(rng.uniform(lam_range[0], lam_range[1]))
    alpha = float(np.clip(rng.normal(0.0, alpha_std), alpha_clip[0], alpha_clip[1]))
    return z_i + lam * v + alpha * step_scale * delta_unit


def generate_m4_cosine_perpendicular(
    Z_class: np.ndarray,
    Z_foreign: np.ndarray,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    alpha_std: float = 0.10,
    alpha_clip: Tuple[float, float] = (-0.25, 0.25),
    n_maj_ref: Optional[int] = None,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, Dict]:
    """Run proposed M4 (Cosine k-NN + chord + perpendicular) with CASPER stopping."""
    return run_casper_generation(
        Z_class=Z_class,
        Z_foreign=Z_foreign,
        candidate_fn=lambda zi, zj, r: m4_candidate(
            zi, zj, r, lam_range=lam_range, alpha_std=alpha_std, alpha_clip=alpha_clip
        ),
        neighbor_metric="cosine",
        n_maj_ref=n_maj_ref,
        seed=seed,
        **kwargs,
    )
