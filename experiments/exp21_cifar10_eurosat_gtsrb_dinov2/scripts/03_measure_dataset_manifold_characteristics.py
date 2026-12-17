"""
EXPERIMENT 21: SCRIPT 03 - MEASURE DATASET MANIFOLD CHARACTERISTICS
===================================================================
Profiles the intrinsic geometry and distribution characteristics of the
minority class representation across all 3 datasets in DINOv2 latent space:
  1. Local minority density (mean & std of inverse k-NN distance)
  2. Neighbour cosine similarity (average cosine similarity to k-NN)
  3. Normalized neighbour distance (mean k-NN distance / cluster std)
  4. Class overlap (fraction of minority points whose 1-NN is majority/foreign)
  5. Density variation (coefficient of variation of local density)
  6. Latent dispersion (trace of covariance / mean sq dist from centroid)
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SUMMARY_DIR = os.path.join(EXP21_DIR, "unified_summary")
os.makedirs(SUMMARY_DIR, exist_ok=True)

DATASET_CONFIGS = [
    {
        "key": "cifar10",
        "folder": "dataset_cifar10",
        "name": "CIFAR-10",
        "majority_class": 0,
        "classes": [0, 1],
        "minority_classes": [1] # Horse
    },
    {
        "key": "eurosat",
        "folder": "dataset_eurosat",
        "name": "EuroSAT RGB",
        "majority_class": 0,
        "classes": [0, 1],
        "minority_classes": [1] # Residential
    },
    {
        "key": "gtsrb",
        "folder": "dataset_gtsrb",
        "name": "GTSRB",
        "majority_class": 0,
        "classes": [0, 1, 2, 3, 4],
        "minority_classes": [1, 2, 3, 4] # classes 1, 2, 3, 4 with terminal minority 4
    }
]

def profile_dataset_manifold(cfg, k=5):
    ds_root = os.path.join(EXP21_DIR, cfg["folder"])
    emb_file = os.path.join(ds_root, "embeddings", "train_embeddings.npz")
    
    if not os.path.exists(emb_file):
        raise FileNotFoundError(f"Embeddings file not found: {emb_file}")
        
    data = np.load(emb_file, allow_pickle=True)
    X = data["embeddings"]
    y = data["labels"]

    # Global 1-NN index for class overlap computation
    nn_global = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X)
    _, global_indices = nn_global.kneighbors(X)
    # The nearest neighbor other than the point itself
    nearest_other_label = y[global_indices[:, 1]]

    results = []

    for min_cid in cfg["minority_classes"]:
        mask_min = (y == min_cid)
        mask_foreign = (y != min_cid)
        X_min = X[mask_min]
        X_foreign = X[mask_foreign]
        n_min = len(X_min)

        k_eff = min(k, max(1, n_min - 1))

        # Intra-class k-NN Euclidean distance
        nn_intra = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(X_min)
        distances, indices = nn_intra.kneighbors(X_min)
        # Exclude self distance (index 0)
        intra_dists = distances[:, 1:]
        mean_knn_dist_per_point = np.mean(intra_dists, axis=1) # shape (n_min,)

        # 1. Local Minority Density: rho(x_i) = 1 / mean_knn_dist
        local_densities = 1.0 / np.maximum(mean_knn_dist_per_point, 1e-8)
        mean_density = float(np.mean(local_densities))
        std_density = float(np.std(local_densities))

        # 2. Neighbour Cosine Similarity
        # Normalize vectors for cosine
        X_min_norm = X_min / (np.linalg.norm(X_min, axis=1, keepdims=True) + 1e-9)
        top_k_indices = indices[:, 1:]
        cos_sims_per_point = []
        for i in range(n_min):
            cos_sims = np.dot(X_min_norm[top_k_indices[i]], X_min_norm[i])
            cos_sims_per_point.append(np.mean(cos_sims))
        mean_cos_sim = float(np.mean(cos_sims_per_point))
        std_cos_sim = float(np.std(cos_sims_per_point))

        # 3. Normalized Neighbour Distance: mean_knn_dist / cluster_std
        cluster_centroid = np.mean(X_min, axis=0, keepdims=True)
        dists_to_centroid = np.linalg.norm(X_min - cluster_centroid, axis=1)
        cluster_std = float(np.std(dists_to_centroid)) + 1e-9
        mean_norm_dist = float(np.mean(mean_knn_dist_per_point) / cluster_std)

        # 4. Class Overlap: fraction of minority points whose nearest global neighbor is foreign
        min_global_idx = np.where(mask_min)[0]
        nearest_labels_for_min = nearest_other_label[min_global_idx]
        overlap_fraction = float(np.mean(nearest_labels_for_min != min_cid)) * 100.0

        # 5. Density Variation: Coefficient of variation of local density
        cv_density = float(std_density / (mean_density + 1e-9))

        # 6. Latent Dispersion: Mean squared distance from centroid (total variance)
        latent_dispersion = float(np.mean(np.sum((X_min - cluster_centroid) ** 2, axis=1)))

        rec = {
            "dataset": cfg["name"],
            "dataset_key": cfg["key"],
            "class_id": min_cid,
            "sample_count": n_min,
            "local_minority_density_mean": round(mean_density, 4),
            "local_minority_density_std": round(std_density, 4),
            "neighbour_cosine_sim_mean": round(mean_cos_sim, 4),
            "neighbour_cosine_sim_std": round(std_cos_sim, 4),
            "normalized_neighbour_dist": round(mean_norm_dist, 4),
            "class_overlap_pct": round(overlap_fraction, 2),
            "density_variation_cv": round(cv_density, 4),
            "latent_dispersion": round(latent_dispersion, 4)
        }
        results.append(rec)

    return results

def main():
    print("=" * 80)
    print("EXPERIMENT 21: MEASURING DATASET MANIFOLD INTRINSIC CHARACTERISTICS")
    print("=" * 80)

    all_records = []
    for cfg in DATASET_CONFIGS:
        print(f"\nAnalyzing Manifold Geometry: {cfg['name']}...")
        records = profile_dataset_manifold(cfg)
        for r in records:
            print(f"  Class {r['class_id']} (N={r['sample_count']}): "
                  f"Density={r['local_minority_density_mean']:.3f} | "
                  f"CosSim={r['neighbour_cosine_sim_mean']:.3f} | "
                  f"NormDist={r['normalized_neighbour_dist']:.3f} | "
                  f"Overlap={r['class_overlap_pct']:.1f}% | "
                  f"CV_Density={r['density_variation_cv']:.3f} | "
                  f"Dispersion={r['latent_dispersion']:.2f}")
        all_records.extend(records)

    df_out = pd.DataFrame(all_records)
    out_csv = os.path.join(SUMMARY_DIR, "master_manifold_characteristics.csv")
    df_out.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"✓ Saved Intrinsic Manifold Characteristics to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
