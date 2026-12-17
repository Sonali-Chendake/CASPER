"""M2: Cosine Generation (Section 2.2.2, Eqs. 6-7)."""

from typing import Dict, Optional, Tuple
import numpy as np

from ..common_geometry import l2_normalize, run_casper_generation


def m2_candidate(
    z_i: np.ndarray,
    z_j: np.ndarray,
    rng: np.random.RandomState,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    use_slerp: bool = False,
) -> np.ndarray:
    """
    Generate candidate from cosine-selected neighbour pair.

    Paper Eq. (7):
        z_syn = z_i + lambda * (z_j - z_i), lambda ~ U(0, 1).
    When use_slerp=True (as used in spherical manifold experiments), performs
    spherical linear interpolation along the great-circle arc.
    """
    lam = float(rng.uniform(lam_range[0], lam_range[1]))
    if not use_slerp:
        return z_i + lam * (z_j - z_i)

    zi_u = l2_normalize(z_i[None, :])[0]
    zj_u = l2_normalize(z_j[None, :])[0]
    dot = float(np.clip(np.dot(zi_u, zj_u), -1.0, 1.0))
    omega = float(np.arccos(dot))
    if omega < 1e-6:
        return z_i + lam * (z_j - z_i)
    sin_omega = np.sin(omega)
    return (np.sin((1.0 - lam) * omega) / sin_omega) * z_i + (
        np.sin(lam * omega) / sin_omega
    ) * z_j


def generate_m2_cosine(
    Z_class: np.ndarray,
    Z_foreign: np.ndarray,
    lam_range: Tuple[float, float] = (0.0, 1.0),
    use_slerp: bool = False,
    n_maj_ref: Optional[int] = None,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, Dict]:
    """Run M2 (Cosine k-NN + interpolation/SLERP) with CASPER validation/stopping."""
    return run_casper_generation(
        Z_class=Z_class,
        Z_foreign=Z_foreign,
        candidate_fn=lambda zi, zj, r: m2_candidate(
            zi, zj, r, lam_range=lam_range, use_slerp=use_slerp
        ),
        neighbor_metric="cosine",
        n_maj_ref=n_maj_ref,
        seed=seed,
        **kwargs,
    )
