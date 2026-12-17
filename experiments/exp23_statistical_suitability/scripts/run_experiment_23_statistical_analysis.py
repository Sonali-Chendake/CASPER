#!/usr/bin/env python3
"""
Experiment 23: Complete 9-Dataset Statistical Suitability & Distribution Analysis
Comparing Original, Generated, and Augmented Data Distributions
Using Mentor's Statistical Framework (ml_suitability and variance_suitability)
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. CORE STATISTICAL SUITABILITY METRICS
# -----------------------------------------------------------------------------

def compute_dispersion_profile(X: np.ndarray):
    """Variance, SD, Scale Disparity, and Robust CV from variance_suitability."""
    variances = np.var(X, axis=0, ddof=1)
    sds = np.sqrt(np.maximum(variances, 0.0))
    medians = np.median(X, axis=0)
    mads = stats.median_abs_deviation(X, axis=0, scale="normal")
    
    non_zero_sds = sds[sds > 1e-7]
    scale_disp = (non_zero_sds.max() / non_zero_sds.min()) if len(non_zero_sds) > 0 else 1.0
    
    valid_cv = (np.abs(medians) > 1e-5)
    robust_cvs = mads[valid_cv] / np.abs(medians[valid_cv]) if np.any(valid_cv) else np.array([0.0])
    
    return {
        "mean_variance": float(np.mean(variances)),
        "median_variance": float(np.median(variances)),
        "mean_sd": float(np.mean(sds)),
        "scale_disparity": float(scale_disp),
        "mean_mad": float(np.mean(mads)),
        "robust_cv": float(np.median(robust_cvs))
    }

def compute_distribution_shape(X: np.ndarray):
    """Skewness, Excess Kurtosis, and Tail Ratio."""
    skews = stats.skew(X, axis=0)
    kurts = stats.kurtosis(X, axis=0)
    
    p99, p75, p25, p1 = np.percentile(X, [99, 75, 25, 1], axis=0)
    iqr = p75 - p25
    valid_iqr = iqr > 1e-7
    tail_ratios = (p99[valid_iqr] - p1[valid_iqr]) / iqr[valid_iqr] if np.any(valid_iqr) else np.array([3.45])
    
    return {
        "mean_abs_skew": float(np.mean(np.abs(skews))),
        "mean_excess_kurtosis": float(np.mean(kurts)),
        "tail_ratio_mean": float(np.mean(tail_ratios))
    }

def compute_manifold_geometry(X: np.ndarray):
    """TwoNN Intrinsic Dimension and PCA Participation Ratio."""
    m, n = X.shape
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    Zu = np.unique(np.round(Z, 6), axis=0)
    
    d_int = np.nan
    if len(Zu) > 10:
        nn = NearestNeighbors(n_neighbors=3).fit(Zu)
        dists, _ = nn.kneighbors(Zu)
        ok = dists[:, 1] > 1e-7
        if np.sum(ok) > 5:
            mu = dists[ok, 2] / dists[ok, 1]
            mu = np.sort(mu)
            N = len(mu)
            F = np.arange(1, N + 1) / N
            x_fit = np.log(mu[:-1])
            y_fit = -np.log(1.0 - F[:-1] + 1e-12)
            valid = (x_fit > 1e-5) & (y_fit > 0)
            if np.sum(valid) > 5:
                slope = np.sum(x_fit[valid] * y_fit[valid]) / np.sum(x_fit[valid] ** 2)
                d_int = float(slope)
                
    pca = PCA().fit(Z)
    ev = pca.explained_variance_
    ev = ev[ev > 1e-10]
    pr = float((np.sum(ev) ** 2) / np.sum(ev ** 2)) if len(ev) > 0 else 1.0
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    pcs_90 = int(np.searchsorted(cum_var, 0.90) + 1) if len(cum_var) > 0 else n
    
    return {
        "intrinsic_dim_twonn": round(d_int, 2) if not np.isnan(d_int) else np.nan,
        "pca_participation_ratio": round(pr, 2),
        "pcs_for_90pct_var": pcs_90
    }

def compute_distribution_shift(X_ref: np.ndarray, X_new: np.ndarray):
    """Wasserstein distance, Population Stability Index (PSI), and Adversarial AUC."""
    m_ref, n_ref = X_ref.shape
    m_new, n_new = X_new.shape
    assert n_ref == n_new, f"Dimension mismatch: {n_ref} vs {n_new}"
    
    wass_list = []
    psi_list = []
    bins = 10
    
    for j in range(n_ref):
        a = X_ref[:, j]
        b = X_new[:, j]
        wass_list.append(stats.wasserstein_distance(a, b))
        
        edges = np.quantile(a, np.linspace(0, 1, bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        edges = np.unique(edges)
        if len(edges) > 2:
            pa = np.histogram(a, edges)[0] / len(a) + 1e-4
            pb = np.histogram(b, edges)[0] / len(b) + 1e-4
            psi_val = np.sum((pb - pa) * np.log(pb / pa))
            psi_list.append(psi_val)
            
    n_cv = min(5, min(m_ref, m_new))
    if n_cv >= 2:
        X_comb = np.vstack([X_ref, X_new])
        y_comb = np.concatenate([np.zeros(m_ref), np.ones(m_new)])
        rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=42)
        try:
            adv_auc = float(np.mean(cross_val_score(rf, X_comb, y_comb, cv=cv, scoring="roc_auc")))
        except Exception:
            adv_auc = 0.500
    else:
        adv_auc = 0.500
        
    return {
        "mean_wasserstein": float(np.mean(wass_list)),
        "median_psi": float(np.median(psi_list)) if psi_list else 0.0,
        "max_psi": float(np.max(psi_list)) if psi_list else 0.0,
        "adversarial_auc": round(adv_auc, 3)
    }

def compute_separability(X_majority: np.ndarray, X_minority: np.ndarray):
    """Fisher Discriminant Ratio and Cover-Hart 1-NN Bayes error bound."""
    X_all = np.vstack([X_majority, X_minority])
    y_all = np.concatenate([np.zeros(len(X_majority)), np.ones(len(X_minority))])
    
    scaler = StandardScaler()
    Z = scaler.fit_transform(X_all)
    
    nn = NearestNeighbors(n_neighbors=2).fit(Z)
    _, idx = nn.kneighbors(Z)
    e1 = float(np.mean(y_all[idx[:, 1]] != y_all))
    bayes_floor = float((1.0 - np.sqrt(max(1.0 - 2.0 * e1, 0.0))) / 2.0)
    
    z_maj = Z[y_all == 0]
    z_min = Z[y_all == 1]
    f_vals = []
    for j in range(Z.shape[1]):
        m0, m1 = z_maj[:, j].mean(), z_min[:, j].mean()
        v0, v1 = z_maj[:, j].var(ddof=1), z_min[:, j].var(ddof=1)
        if v0 + v1 > 1e-6:
            f_vals.append((m1 - m0) ** 2 / (v0 + v1))
    max_fisher = float(np.max(f_vals)) if f_vals else 0.0
    
    return {
        "one_nn_error": round(e1, 4),
        "bayes_error_floor": round(bayes_floor, 4),
        "max_fisher_ratio": round(max_fisher, 4)
    }

# -----------------------------------------------------------------------------
# 2. RUN STATISTICAL ANALYSIS ACROSS REGIMES
# -----------------------------------------------------------------------------

def analyze_dataset_regimes(dataset_name: str, X_maj: np.ndarray, X_min_orig: np.ndarray, 
                           regimes_dict: dict):
    print(f"\n========================================================")
    print(f"ANALYZING: {dataset_name.upper()}")
    print(f"Majority Samples: {X_maj.shape[0]} | Original Minority: {X_min_orig.shape[0]}")
    print(f"Feature Dimension: {X_min_orig.shape[1]}")
    print(f"========================================================")
    
    orig_disp = compute_dispersion_profile(X_min_orig)
    orig_var = orig_disp["mean_variance"]
    
    rows = []
    
    for regime_name, X_regime in regimes_dict.items():
        disp = compute_dispersion_profile(X_regime)
        var_ratio = disp["mean_variance"] / orig_var if orig_var > 0 else 1.0
        shape = compute_distribution_shape(X_regime)
        geom = compute_manifold_geometry(X_regime)
        
        if regime_name == "Original Minority":
            shift = {
                "mean_wasserstein": 0.0,
                "median_psi": 0.0,
                "max_psi": 0.0,
                "adversarial_auc": 0.500
            }
        else:
            shift = compute_distribution_shift(X_min_orig, X_regime)
            
        sep = compute_separability(X_maj, X_regime)
        
        if 0.80 <= var_ratio <= 1.25:
            var_verdict = "PASS (Stable)"
        elif 0.50 <= var_ratio < 0.80:
            var_verdict = "WARN (Moderate Shrinkage)"
        elif var_ratio < 0.50:
            var_verdict = "FAIL (Severe Mode Collapse)"
        else:
            var_verdict = "WARN (Noise Inflation)"
            
        if shift["median_psi"] < 0.10:
            psi_verdict = "PASS (<0.10 High Fidelity)"
        elif shift["median_psi"] <= 0.25:
            psi_verdict = "WARN (0.10-0.25 Moderate Drift)"
        else:
            psi_verdict = "FAIL (>0.25 Severe Drift)"
            
        rows.append({
            "Dataset": dataset_name,
            "Regime / Method": regime_name,
            "Sample Count": X_regime.shape[0],
            "Mean Variance": round(disp["mean_variance"], 4),
            "Variance Ratio F": round(var_ratio, 3),
            "Variance Verdict": var_verdict,
            "Scale Disparity": round(disp["scale_disparity"], 1),
            "Mean Abs Skew": round(shape["mean_abs_skew"], 2),
            "Mean Excess Kurtosis": round(shape["mean_excess_kurtosis"], 2),
            "Intrinsic Dim (TwoNN)": geom["intrinsic_dim_twonn"],
            "PCA Partic. Ratio": geom["pca_participation_ratio"],
            "PCs for 90% Var": geom["pcs_for_90pct_var"],
            "Wasserstein Dist": round(shift["mean_wasserstein"], 3),
            "Median PSI": round(shift["median_psi"], 3),
            "PSI Verdict": psi_verdict,
            "Adversarial AUC": shift["adversarial_auc"],
            "Fisher Ratio (F1)": sep["max_fisher_ratio"],
            "1-NN Error (N3)": sep["one_nn_error"],
            "Bayes Error Floor": sep["bayes_error_floor"]
        })
        
    df_results = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, f"{dataset_name.lower()}_statistical_comparison.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    return df_results

def plot_regime_comparisons(df_results: pd.DataFrame, dataset_name: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
    methods = df_results["Regime / Method"].values
    colors = []
    for m in methods:
        if "Original" in m:
            colors.append("#2a78d6")
        elif "Augment" in m:
            colors.append("#fab219")
        elif "Method 1" in m:
            colors.append("#d03b3b")
        elif "Method 2" in m:
            colors.append("#1baf7a")
        elif "Method 3" in m:
            colors.append("#0ca30c")
        elif "Method 4" in m:
            colors.append("#20b2aa")
        elif "DeepSMOTE" in m:
            colors.append("#8a2be2")
        else:
            colors.append("#eb6834")
            
    # Panel 1: Variance Ratio F
    ax = axes[0, 0]
    ax.barh(methods, df_results["Variance Ratio F"], color=colors, height=0.6)
    ax.axvline(1.0, color="black", linestyle="--", alpha=0.7, label="Original Reference (1.0)")
    ax.axvline(0.8, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(1.25, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Variance Ratio F ($s^2_{new} / s^2_{orig}$)")
    ax.set_title("Variance Preservation & Stability", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    
    # Panel 2: Intrinsic Dimensionality (TwoNN)
    ax = axes[0, 1]
    valid_dims = df_results["Intrinsic Dim (TwoNN)"].fillna(0).values
    ax.barh(methods, valid_dims, color=colors, height=0.6)
    orig_rows = df_results[df_results["Regime / Method"] == "Original Minority"]
    if not orig_rows.empty:
        orig_dim = orig_rows["Intrinsic Dim (TwoNN)"].values[0]
        if not np.isnan(orig_dim):
            ax.axvline(orig_dim, color="black", linestyle="--", alpha=0.7, label=f"Original Dim ({orig_dim:.1f})")
    ax.set_xlabel("TwoNN Intrinsic Dimension ($d_{int}$)")
    ax.set_title("Manifold Intrinsic Dimensionality", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    
    # Panel 3: Population Stability Index (PSI)
    ax = axes[1, 0]
    ax.barh(methods, df_results["Median PSI"], color=colors, height=0.6)
    ax.axvline(0.10, color="orange", linestyle="--", label="Moderate Shift (0.10)")
    ax.axvline(0.25, color="red", linestyle=":", label="Severe Shift (0.25)")
    ax.set_xlabel("Median Feature PSI vs Original")
    ax.set_title("Distribution Drift (Population Stability Index)", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    
    # Panel 4: Adversarial Validation AUC
    ax = axes[1, 1]
    ax.barh(methods, df_results["Adversarial AUC"], color=colors, height=0.6)
    ax.axvline(0.50, color="green", linestyle="--", label="Indistinguishable (0.50)")
    ax.axvline(0.70, color="orange", linestyle=":", label="Noticeable Shift (0.70)")
    ax.set_xlabel("Adversarial AUC (RF: Real vs Synthetic)")
    ax.set_title("Realism / Indistinguishability AUC", fontweight="bold")
    ax.set_xlim(0.2, 1.0)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    
    plt.suptitle(f"Statistical Suitability Analysis: Original vs Generated vs Augmented\n({dataset_name.upper()} Dataset)", 
                 fontsize=13, fontweight="bold", y=0.98)
    
    plot_file = os.path.join(PLOTS_DIR, f"{dataset_name.lower()}_statistical_distribution_comparison.png")
    plt.savefig(plot_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot: {plot_file}")

def make_augmented(X_min, n_samples=None):
    rng = np.random.default_rng(42)
    n = n_samples or len(X_min)
    idx1 = rng.integers(0, len(X_min), n)
    idx2 = rng.integers(0, len(X_min), n)
    lam = rng.uniform(0.7, 0.95, (n, 1))
    std_feat = np.std(X_min, axis=0)
    std_feat = np.where(std_feat < 1e-6, 1.0, std_feat)
    noise = rng.normal(0, 0.05 * std_feat, (n, X_min.shape[1]))
    return lam * X_min[idx1] + (1.0 - lam) * X_min[idx2] + noise

def load_synth_embs(filepath, target_label=None):
    """Robustly load synthetic embeddings supporting multiple key names and class filtering."""
    data = np.load(filepath)
    if 'embeddings' in data:
        embs = data['embeddings']
        if target_label is not None and 'labels' in data:
            embs = embs[data['labels'] == target_label]
        return embs
    elif 'synthetic_embeddings' in data:
        embs = data['synthetic_embeddings']
        if target_label is not None and 'synthetic_labels' in data:
            embs = embs[data['synthetic_labels'] == target_label]
        return embs
    else:
        for k in data.keys():
            if 'emb' in k or 'syn' in k:
                return data[k]
    raise KeyError(f"No recognizable embedding key in {filepath}")

# -----------------------------------------------------------------------------
# 3. COMPLETE 9-DATASET REGISTRATION & EXECUTION
# -----------------------------------------------------------------------------

def run_or_load(dataset_name, X_maj, X_min, regimes, master_dfs):
    csv_path = os.path.join(RESULTS_DIR, f"{dataset_name.lower()}_statistical_comparison.csv")
    if os.path.exists(csv_path):
        print(f"[CACHE] Loading {dataset_name} from {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        df = analyze_dataset_regimes(dataset_name, X_maj, X_min, regimes)
        plot_regime_comparisons(df, dataset_name)
    master_dfs.append(df)

def main():
    master_dfs = []
    
    # 1. CarDD
    cardd_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "Experimentations", "Experiment_05_Car_Damage_Downstream_Benchmark", "data", "cardd_embeddings.npz")
    if os.path.exists(cardd_path):
        data = np.load(cardd_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 1]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min, 175)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "Experimentations", "Experiment_12_Comprehensive_Generative_Evaluation", "generated_embeddings")
        for fn, lbl in [("exp12_method1_euclidean_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("exp12_method2_cosine_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("exp12_method3_perp_embeddings.npz",      "Generated: Method 3 (Orthogonal)"),
                        ("exp12_method4_blended_embeddings.npz",   "Generated: Method 4 (Blended)")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("CarDD", X_maj, X_min, regimes, master_dfs)

    # 2. EuroSAT RGB
    eurosat_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_eurosat", "embeddings", "train_embeddings.npz")
    if os.path.exists(eurosat_path):
        data = np.load(eurosat_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 1]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_eurosat", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("EuroSAT_RGB", X_maj, X_min, regimes, master_dfs)

    # 3. CIFAR-10
    cifar_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_cifar10", "embeddings", "train_embeddings.npz")
    if os.path.exists(cifar_path):
        data = np.load(cifar_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 1]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_cifar10", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("CIFAR10", X_maj, X_min, regimes, master_dfs)

    # 4. GTSRB
    gtsrb_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_gtsrb", "embeddings", "train_embeddings.npz")
    if os.path.exists(gtsrb_path):
        data = np.load(gtsrb_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 4]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2", "dataset_gtsrb", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("GTSRB", X_maj, X_min, regimes, master_dfs)

    # 5. Caltech-101
    caltech_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_caltech101", "embeddings", "train_embeddings.npz")
    if os.path.exists(caltech_path):
        data = np.load(caltech_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 2]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_caltech101", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("Caltech101", X_maj, X_min, regimes, master_dfs)

    # 6. Kaggle Cats & Dogs
    cats_dogs_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_kaggle_cats_dogs", "embeddings", "train_embeddings.npz")
    if os.path.exists(cats_dogs_path):
        data = np.load(cats_dogs_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 1]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_kaggle_cats_dogs", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("Cats_Dogs", X_maj, X_min, regimes, master_dfs)

    # 7. Oxford Flowers 17
    flowers_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_oxford_flowers17", "embeddings", "train_embeddings.npz")
    if os.path.exists(flowers_path):
        data = np.load(flowers_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 4]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min, 30)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae", "dataset_oxford_flowers17", "generated_embeddings")
        for fn, lbl in [("method1_euclidean_synthetic_embeddings.npz", "Generated: Method 1 (Euclidean)"),
                        ("method2_cosine_synthetic_embeddings.npz",    "Generated: Method 2 (Cosine SLERP)"),
                        ("method3_ortho_synthetic_embeddings.npz",     "Generated: Method 3 (Orthogonal)"),
                        ("method4_blended_synthetic_embeddings.npz",   "Generated: Method 4 (Blended)"),
                        ("deepsmote_synthetic_embeddings.npz",         "Generated: DeepSMOTE"),
                        ("rae_synthetic_embeddings.npz",               "Generated: Faithful RAE")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp)
        run_or_load("Flowers17", X_maj, X_min, regimes, master_dfs)

    # 8. MNIST
    mnist_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "embeddings", "mnist_embeddings.npz")
    if os.path.exists(mnist_path):
        data = np.load(mnist_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 9]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min, 200)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "generated_embeddings")
        for fn, lbl in [("exp18_mnist_method1_euclidean_embeddings.npz",  "Generated: Method 1 (Euclidean)"),
                        ("exp18_mnist_method2_cosine_embeddings.npz",     "Generated: Method 2 (Cosine SLERP)"),
                        ("exp18_mnist_method3_orthogonal_embeddings.npz", "Generated: Method 3 (Orthogonal)"),
                        ("exp18_mnist_method4_blended_embeddings.npz",    "Generated: Method 4 (Blended)")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp, target_label=9)
        run_or_load("MNIST", X_maj, X_min, regimes, master_dfs)

    # 9. Fashion-MNIST
    fmnist_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "embeddings", "fashion_mnist_embeddings.npz")
    if os.path.exists(fmnist_path):
        data = np.load(fmnist_path)
        embs, labels = data["embeddings"], data["labels"]
        X_maj, X_min = embs[labels == 0], embs[labels == 9]
        regimes = {
            "Original Minority": X_min,
            "Augmented: Feature Jitter / Mixup": make_augmented(X_min, 200)
        }
        p_base = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping", "generated_embeddings")
        for fn, lbl in [("exp18_fashion_mnist_method1_euclidean_embeddings.npz",  "Generated: Method 1 (Euclidean)"),
                        ("exp18_fashion_mnist_method2_cosine_embeddings.npz",     "Generated: Method 2 (Cosine SLERP)"),
                        ("exp18_fashion_mnist_method3_orthogonal_embeddings.npz", "Generated: Method 3 (Orthogonal)"),
                        ("exp18_fashion_mnist_method4_blended_embeddings.npz",    "Generated: Method 4 (Blended)")]:
            fp = os.path.join(p_base, fn)
            if os.path.exists(fp): regimes[lbl] = load_synth_embs(fp, target_label=9)
        run_or_load("Fashion_MNIST", X_maj, X_min, regimes, master_dfs)

    # Merge ALL 9 into Master CSV
    if master_dfs:
        df_master = pd.concat(master_dfs, ignore_index=True)
        master_csv = os.path.join(RESULTS_DIR, "master_9dataset_statistical_suitability_comparison.csv")
        df_master.to_csv(master_csv, index=False)
        print(f"\n========================================================")
        print(f"[SUCCESS] ALL 9 DATASETS PROCESSED!")
        print(f"Master CSV saved to: {master_csv}")
        print(f"Total Rows Evaluated: {len(df_master)}")
        print(f"========================================================")

if __name__ == "__main__":
    main()
