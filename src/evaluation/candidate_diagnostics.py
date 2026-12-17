"""
Post-generation synthetic-sample diagnostic verification (Section 2.3.3 & 3.5,
Table 2 & Table 7).
"""

from typing import Dict
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC


def holm_bonferroni_pass(p_values: np.ndarray, alpha: float = 0.05) -> int:
    """Return number of PCs passing (not rejecting H0) under Holm-Bonferroni."""
    m = len(p_values)
    order = np.argsort(p_values)
    rejected = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[idx] <= threshold:
            rejected[idx] = True
        else:
            break
    return int(np.sum(~rejected))


def evaluate_synthetic_diagnostics(
    X_maj: np.ndarray,
    X_min: np.ndarray,
    X_syn: np.ndarray,
    dup_tol: float = 1e-5,
    n_pcs: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute CASPER post-generation diagnostic metrics:
      - 1-NN oracle purity (%)
      - Calibrated Logistic Regression minority confidence (%)
      - 5-NN neighbourhood purity (%)
      - Pairwise diversity ratio D_syn / D_real
      - Exact duplicate rate (%) at tolerance dup_tol
      - Mean signed linear SVM margin & boundary crossing rate (%)
      - Top-10 PC two-sample KS pass count (alpha=0.05, Holm-Bonferroni)
    """
    if len(X_syn) == 0:
        raise ValueError("X_syn must contain at least 1 synthetic sample for diagnostics.")

    X_real = np.vstack([X_maj, X_min])
    y_real = np.concatenate([np.zeros(len(X_maj)), np.ones(len(X_min))])

    # 1-NN Oracle Validity
    nn1 = NearestNeighbors(n_neighbors=1).fit(X_real)
    _, idx1 = nn1.kneighbors(X_syn)
    one_nn_purity = float(np.mean(y_real[idx1.ravel()] == 1) * 100.0)

    # Calibrated Logistic Regression confidence
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_real, y_real)
    logreg_conf = float(np.mean(lr.predict_proba(X_syn)[:, 1]) * 100.0)

    # 5-NN Neighbourhood Purity
    nn5 = NearestNeighbors(n_neighbors=min(5, len(X_real))).fit(X_real)
    _, idx5 = nn5.kneighbors(X_syn)
    five_nn_purity = float(np.mean([np.mean(y_real[row] == 1) for row in idx5]) * 100.0)

    # Pairwise Diversity Ratio & Minimum Distance / Duplicates
    real_pdist = pdist(X_min, metric="euclidean")
    syn_pdist = pdist(X_syn, metric="euclidean")
    div_ratio = float(np.mean(syn_pdist) / max(float(np.mean(real_pdist)), 1e-12))

    dists_to_real = cdist(X_syn, X_min, metric="euclidean")
    min_dists = np.min(dists_to_real, axis=1)
    min_dist_to_real = float(np.min(min_dists))
    mean_nearest_real_dist = float(np.mean(min_dists))
    dup_rate = float(np.mean(min_dists < dup_tol) * 100.0)

    # Linear SVM signed distance margin (positive = minority side)
    svm_lin = SVC(kernel="linear", random_state=seed).fit(X_real, y_real)
    signed_margins = svm_lin.decision_function(X_syn)
    mean_svm_margin = float(np.mean(signed_margins))
    crossing_rate = float(np.mean(signed_margins < 0.0) * 100.0)

    # Two-sample KS tests on top n_pcs principal components
    k_pcs = min(n_pcs, X_min.shape[0], X_syn.shape[0], X_min.shape[1])
    pca = PCA(n_components=k_pcs, random_state=seed).fit(X_min)
    z_real_pc = pca.transform(X_min)
    z_syn_pc = pca.transform(X_syn)
    p_vals = np.array([ks_2samp(z_real_pc[:, j], z_syn_pc[:, j]).pvalue for j in range(k_pcs)])
    ks_pass = holm_bonferroni_pass(p_vals, alpha=0.05)

    return {
        "n_syn": float(len(X_syn)),
        "one_nn_purity_pct": one_nn_purity,
        "logreg_conf_pct": logreg_conf,
        "five_nn_purity_pct": five_nn_purity,
        "diversity_ratio": div_ratio,
        "min_dist_to_real": min_dist_to_real,
        "mean_nearest_real_dist": mean_nearest_real_dist,
        "duplicate_rate_pct": dup_rate,
        "mean_signed_svm_margin": mean_svm_margin,
        "crossing_rate_pct": crossing_rate,
        "ks_pass_count": float(ks_pass),
        "ks_total_pcs": float(k_pcs),
    }
