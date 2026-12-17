"""
Lightweight unit tests verifying CASPER geometric operators, dual-gate validation,
3-tier stopping, COI/MNA policy, diagnostics, and imbalanced classification metrics.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.methods.common_geometry import (
    compute_knn_indices,
    compute_local_dispersion,
    compute_redundancy_threshold,
    gram_schmidt_orthogonal,
)
from src.methods import (
    generate_m1_euclidean,
    generate_m2_cosine,
    generate_m3_perpendicular,
    generate_m4_cosine_perpendicular,
)
from src.evaluation.geometric_characteristics import (
    compute_coi_and_mna,
    select_strategy_policy,
)
from src.evaluation.candidate_diagnostics import evaluate_synthetic_diagnostics
from src.evaluation.downstream_classifiers import compute_imbalanced_metrics


class TestCASPERCore(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.Z_maj = rng.normal(loc=0.0, scale=1.0, size=(80, 16)).astype(np.float32)
        self.Z_min = rng.normal(loc=3.0, scale=0.5, size=(15, 16)).astype(np.float32)

    def test_knn_excludes_self_and_handles_small_k(self):
        idx = compute_knn_indices(self.Z_min[:4], k=5, metric="euclidean")
        self.assertEqual(idx.shape, (4, 3))
        for i in range(4):
            self.assertNotIn(i, idx[i])

    def test_gram_schmidt_orthogonality_and_fallbacks(self):
        rng = np.random.RandomState(7)
        z_i = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
        v = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        ortho = gram_schmidt_orthogonal(v, z_i, rng)
        self.assertAlmostEqual(float(np.linalg.norm(ortho)), 1.0, places=5)
        self.assertAlmostEqual(float(np.dot(ortho, z_i)), 0.0, places=5)

        # Fallback (i): near-zero seed norm
        zero_seed = np.zeros(4, dtype=np.float32)
        out_zero = gram_schmidt_orthogonal(v, zero_seed, rng)
        self.assertAlmostEqual(float(np.linalg.norm(out_zero)), 1.0, places=5)

        # Fallback (ii): v parallel to z_i
        out_par = gram_schmidt_orthogonal(2.0 * z_i, z_i, rng)
        self.assertAlmostEqual(float(np.linalg.norm(out_par)), 1.0, places=5)
        self.assertAlmostEqual(float(np.dot(out_par, z_i)), 0.0, places=4)

    def test_all_four_methods_respect_multiplier_cap(self):
        cap = 3 * len(self.Z_min)
        for gen_fn in [
            generate_m1_euclidean,
            generate_m2_cosine,
            generate_m3_perpendicular,
            generate_m4_cosine_perpendicular,
        ]:
            Z_syn, audit = gen_fn(self.Z_min, self.Z_maj, n_maj_ref=len(self.Z_maj), seed=42)
            self.assertLessEqual(len(Z_syn), cap)
            self.assertEqual(Z_syn.shape[1], self.Z_min.shape[1])
            self.assertGreater(audit["attempts"], 0)

    def test_coi_mna_and_selection_policy(self):
        X = np.vstack([self.Z_maj, self.Z_min])
        y = np.concatenate([np.zeros(len(self.Z_maj)), np.ones(len(self.Z_min))])
        geom = compute_coi_and_mna(X, y, minority_class=1)
        self.assertGreaterEqual(geom["coi_pct"], 0.0)
        self.assertLessEqual(geom["coi_pct"], 100.0)

        self.assertEqual(select_strategy_policy(15.0, 0.6657), "M1: Euclidean")
        self.assertEqual(select_strategy_policy(5.0, 0.7020), "M2: Cosine")
        self.assertEqual(select_strategy_policy(2.5, 0.3638), "M3: Perpendicular")
        self.assertEqual(select_strategy_policy(1.33, 0.8712), "M4: Cosine-Perpendicular")

    def test_diagnostics_and_metrics(self):
        Z_syn, _ = generate_m4_cosine_perpendicular(
            self.Z_min, self.Z_maj, n_maj_ref=len(self.Z_maj), seed=42
        )
        if len(Z_syn) >= 5:
            diag = evaluate_synthetic_diagnostics(self.Z_maj, self.Z_min, Z_syn, n_pcs=5)
            self.assertGreaterEqual(diag["one_nn_purity_pct"], 90.0)
            self.assertEqual(diag["duplicate_rate_pct"], 0.0)

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        m = compute_imbalanced_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["ACSA"], 100.0)
        self.assertAlmostEqual(m["G_Mean"], 100.0)
        self.assertAlmostEqual(m["Macro_F1"], 100.0)


if __name__ == "__main__":
    unittest.main()
