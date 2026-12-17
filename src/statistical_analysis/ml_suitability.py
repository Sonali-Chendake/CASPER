#!/usr/bin/env python3
"""
ml_suitability.py
=================
General statistical-suitability analysis of a dataset for machine learning.

The data set is a matrix X with
    m vectors (rows, observations)   x_1, x_2, ..., x_m
    n components (columns, features) x_i = (x_i1, x_i2, ..., x_in)
and, optionally, a target vector y of length m (classification or regression),
and optionally a second matrix X_new (m' x n) representing new / deployment data.

Every function works for arbitrary m and n (including n > m, where the
covariance-based tests switch to regularised versions or are skipped with a
note).  Nothing here is tied to a particular dataset.

Usage as a library
------------------
    from ml_suitability import SuitabilityAnalyzer
    rep = SuitabilityAnalyzer(X, y, X_new=None, task="auto",
                              time_ordered=False, groups=None).run(out_dir="report")
    print(rep.summary())

Usage from the command line (any CSV file)
------------------------------------------
    python ml_suitability.py data.csv --target label --out report
    python ml_suitability.py train.csv --target y --new new.csv --time-ordered
    python ml_suitability.py --demo --m 1500 --n 12          # synthetic m x n demo

Requirements: numpy, pandas, scipy, scikit-learn, matplotlib  (statsmodels optional)
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import clone
from sklearn.covariance import MinCovDet, LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import (IsolationForest, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GroupKFold, KFold, StratifiedKFold,
                                     TimeSeriesSplit, cross_val_predict,
                                     cross_val_score, learning_curve)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =============================================================================
# 0. Input handling: turn anything into an (m x n) numeric matrix
# =============================================================================


def as_frame(X, names=None) -> pd.DataFrame:
    """Accept ndarray (m x n), list of m vectors, or DataFrame; return DataFrame."""
    if isinstance(X, pd.DataFrame):
        return X.copy()
    X = np.asarray(X, dtype=object if np.asarray(X).dtype == object else float)
    if X.ndim == 1:                      # a single component -> m x 1
        X = X.reshape(-1, 1)
    n = X.shape[1]
    names = names or [f"x{j+1}" for j in range(n)]
    return pd.DataFrame(X, columns=names)


def split_types(X: pd.DataFrame, max_cat_levels: int = 50):
    """Numeric components vs categorical components."""
    num, cat = [], []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 2 or pd.api.types.is_bool_dtype(X[c]):
            num.append(c)
        elif pd.api.types.is_numeric_dtype(X[c]):
            num.append(c)                 # binary numeric kept as numeric
        else:
            cat.append(c)
    return num, cat


def infer_task(y) -> str:
    """'classification' if y has few distinct values, else 'regression'."""
    y = pd.Series(y)
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= max(2, min(20, int(0.05 * len(y)))):
        return "classification"
    return "regression"


def numeric_matrix(X: pd.DataFrame, cols=None) -> np.ndarray:
    cols = cols if cols is not None else X.columns
    return X[cols].astype(float).values


def impute_median(A: np.ndarray) -> np.ndarray:
    A = A.copy()
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    r, c = np.where(np.isnan(A))
    A[r, c] = med[c]
    return A


def standardize(A: np.ndarray) -> np.ndarray:
    sd = A.std(0)
    return (A - A.mean(0)) / np.where(sd == 0, 1, sd)


# =============================================================================
# 1. Data audit
# =============================================================================


def audit(X: pd.DataFrame, y=None) -> dict:
    """Shape, types, constant / ID-like columns, duplicates, ratios."""
    m, n = X.shape
    num, cat = split_types(X)
    res = dict(m_vectors=m, n_components=n, numeric=len(num), categorical=len(cat),
               m_over_n=m / max(n, 1),
               constant=[c for c in X if X[c].nunique(dropna=True) <= 1],
               quasi_constant=[c for c in X if X[c].value_counts(normalize=True, dropna=False).iloc[0] > 0.99],
               id_like=[c for c in X if X[c].nunique() > 0.95 * m and not pd.api.types.is_float_dtype(X[c])],
               duplicate_rows=int(X.duplicated().sum()),
               duplicate_columns=[c for c in X.T.duplicated().index[X.T.duplicated()]] if n <= 2000 else [])
    if y is not None and infer_task(y) == "classification":
        counts = pd.Series(y).value_counts()
        res["class_counts"] = counts.to_dict()
        res["epv"] = counts.min() / max(n, 1)         # events per variable
    return res


# =============================================================================
# 2. Missing data
# =============================================================================


def missing_profile(X: pd.DataFrame, y=None) -> pd.DataFrame:
    M = X.isna()
    out = pd.DataFrame({"missing_%": 100 * M.mean()})
    if y is not None and infer_task(y) == "classification":
        for k in pd.unique(y):
            out[f"missing_%_class_{k}"] = 100 * M[np.asarray(y) == k].mean()
    out["rows_complete_%"] = 100 * (~M.any(axis=1)).mean()
    return out


def em_mvn(A: np.ndarray, iters: int = 100, tol: float = 1e-6):
    """EM estimates of mean vector and covariance for multivariate normal data with NaNs."""
    m, n = A.shape
    miss = np.isnan(A)
    mu = np.nanmean(A, 0)
    S = np.cov(np.where(miss, mu, A).T).reshape(n, n) + 1e-6 * np.eye(n)
    pats, inv = np.unique(miss, axis=0, return_inverse=True)
    inv = inv.ravel()
    for _ in range(iters):
        Xh = np.where(miss, 0.0, A)
        C = np.zeros((n, n))
        for j, pat in enumerate(pats):
            rows = np.where(inv == j)[0]
            mm, oo = pat, ~pat
            if not mm.any():
                continue
            if not oo.any():
                Xh[np.ix_(rows, mm)] = mu[mm]
                C[np.ix_(mm, mm)] += S[np.ix_(mm, mm)] * len(rows)
                continue
            B = S[np.ix_(mm, oo)] @ np.linalg.pinv(S[np.ix_(oo, oo)])
            Xh[np.ix_(rows, mm)] = mu[mm] + (A[np.ix_(rows, oo)] - mu[oo]) @ B.T
            C[np.ix_(mm, mm)] += (S[np.ix_(mm, mm)] - B @ S[np.ix_(oo, mm)]) * len(rows)
        mu_new = Xh.mean(0)
        S_new = ((Xh - mu_new).T @ (Xh - mu_new) + C) / m + 1e-9 * np.eye(n)
        done = np.abs(mu_new - mu).max() < tol
        mu, S = mu_new, S_new
        if done:
            break
    return mu, S


def little_mcar_test(X: pd.DataFrame) -> dict:
    """Little (1988) chi-square test of MCAR for the numeric components."""
    A = numeric_matrix(X, split_types(X)[0])
    keep = np.isnan(A).mean(0) < 1.0
    A = A[:, keep]
    if not np.isnan(A).any():
        return dict(chi2=0.0, df=0, p_value=1.0, note="no missing values")
    m, n = A.shape
    if n >= m:
        return dict(chi2=np.nan, df=0, p_value=np.nan, note="n >= m: test not defined")
    mu, S = em_mvn(A)
    miss = np.isnan(A)
    pats, inv = np.unique(miss, axis=0, return_inverse=True)
    inv = inv.ravel()
    d2, df = 0.0, 0
    for j, pat in enumerate(pats):
        rows = np.where(inv == j)[0]
        oo = ~pat
        if not oo.any():
            continue
        diff = A[np.ix_(rows, oo)].mean(0) - mu[oo]
        d2 += len(rows) * diff @ np.linalg.pinv(S[np.ix_(oo, oo)]) @ diff
        df += oo.sum()
    df -= n
    p = 1 - stats.chi2.cdf(d2, df) if df > 0 else np.nan
    return dict(chi2=float(d2), df=int(df), p_value=float(p),
                note="reject MCAR" if p < 0.05 else "MCAR plausible")


def missingness_dependence(X: pd.DataFrame, min_rate: float = 0.01) -> pd.DataFrame:
    """For each component with missing values: can the other components predict
    whether it is missing?  AUC ~ 0.5 -> MCAR-like, AUC >> 0.5 -> MAR (or MNAR)."""
    num = split_types(X)[0]
    rows = []
    for c in num:
        r = X[c].isna()
        if r.mean() < min_rate or r.mean() > 1 - min_rate:
            continue
        others = [o for o in num if o != c]
        if not others:
            continue
        A = impute_median(numeric_matrix(X, others))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        auc = cross_val_score(RandomForestClassifier(200, random_state=0, n_jobs=-1), A, r.astype(int),
                              cv=cv, scoring="roc_auc").mean()
        rows.append(dict(component=c, missing_rate=r.mean(), missingness_AUC=auc,
                         verdict="MCAR-like" if auc < 0.6 else "MAR/MNAR suspected"))
    return pd.DataFrame(rows)


# =============================================================================
# 3. Univariate distribution of every component
# =============================================================================


def univariate_profile(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in split_types(X)[0]:
        v = X[c].dropna().astype(float).values
        if len(v) < 3:
            continue
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        mad = stats.median_abs_deviation(v, scale="normal")
        sd = v.std(ddof=1)
        rows.append(dict(
            component=c, count=len(v), mean=v.mean(), median=q2, sd=sd, mad=mad, iqr=iqr,
            min=v.min(), max=v.max(), skew=stats.skew(v), excess_kurtosis=stats.kurtosis(v),
            bowley_skew=(q3 + q1 - 2 * q2) / iqr if iqr > 0 else np.nan,
            tail_ratio=(np.percentile(v, 99) - np.percentile(v, 1)) / iqr if iqr > 0 else np.inf,
            shapiro_p=stats.shapiro(v[:5000]).pvalue if len(v) >= 3 else np.nan,
            dagostino_p=stats.normaltest(v).pvalue if len(v) >= 20 else np.nan,
            anderson_stat=stats.anderson(v).statistic,
            n_unique=len(np.unique(v)),
            top_value_share=pd.Series(v).value_counts(normalize=True).iloc[0]))
    prof = pd.DataFrame(rows)
    if len(prof):
        prof["sd_ratio_to_min"] = prof["sd"] / prof["sd"].replace(0, np.nan).min()
        prof["shape_flag"] = np.where((prof["skew"].abs() > 1) | (prof.excess_kurtosis.abs() > 3), "non-normal", "ok")
    return prof


def suggest_transform(v: np.ndarray) -> dict:
    """Compare raw, log, Box-Cox, Yeo-Johnson by resulting |skewness|."""
    v = v[~np.isnan(v)]
    out = {"raw": stats.skew(v)}
    if (v > 0).all():
        out["log"] = stats.skew(np.log(v))
        out["box-cox"] = stats.skew(stats.boxcox(v)[0])
    out["yeo-johnson"] = stats.skew(stats.yeojohnson(v)[0])
    best = min(out, key=lambda k: abs(out[k]))
    return dict(skew_by_transform=out, best=best)


# =============================================================================
# 4. Outliers and influence
# =============================================================================


def outliers_univariate(X: pd.DataFrame, z: float = 3.0, k_iqr: float = 1.5, z_mad: float = 3.5) -> pd.DataFrame:
    rows = []
    for c in split_types(X)[0]:
        v = X[c].astype(float).values
        ok = ~np.isnan(v)
        w = v[ok]
        sd = w.std()
        q1, q3 = np.percentile(w, [25, 75])
        med = np.median(w)
        mad = stats.median_abs_deviation(w, scale="normal")
        rows.append(dict(component=c,
                         zscore_pct=100 * (np.abs((w - w.mean()) / (sd if sd else 1)) > z).mean(),
                         iqr_pct=100 * ((w < q1 - k_iqr * (q3 - q1)) | (w > q3 + k_iqr * (q3 - q1))).mean(),
                         mad_pct=100 * (np.abs(w - med) / (mad if mad else 1) > z_mad).mean()))
    return pd.DataFrame(rows)


def outliers_multivariate(X: pd.DataFrame, alpha: float = 0.999, contamination="auto") -> dict:
    """Robust Mahalanobis distance (MCD; Ledoit-Wolf if n is large relative to m)
    and Isolation Forest.  Returns per-row scores and flags."""
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    m, n = A.shape
    med = np.median(A, 0)
    mad = stats.median_abs_deviation(A, axis=0, scale="normal")
    Z = (A - med) / np.where(mad == 0, 1, mad)
    if m > 5 * n:
        est, method = MinCovDet(random_state=0).fit(Z), "MCD"
    else:
        est, method = LedoitWolf().fit(Z), "Ledoit-Wolf (n large vs m)"
    d2 = est.mahalanobis(Z)
    cut = stats.chi2.ppf(alpha, n)
    iso = IsolationForest(contamination=contamination, random_state=0).fit(A)
    return dict(method=method, mahalanobis_d2=d2, cutoff=cut, maha_flag=d2 > cut,
                maha_pct=100 * (d2 > cut).mean(), iforest_score=-iso.score_samples(A),
                iforest_flag=iso.predict(A) == -1, iforest_pct=100 * (iso.predict(A) == -1).mean())


def cooks_distance(X: pd.DataFrame, y) -> dict:
    """Leverage h_ii and Cook's distance from an OLS fit of y on the numeric components."""
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    y = np.asarray(y, float)
    m, n = A.shape
    D = np.column_stack([np.ones(m), A])
    p = D.shape[1]
    if p >= m:
        return dict(note="n >= m: Cook's distance undefined")
    H = D @ np.linalg.pinv(D.T @ D) @ D.T
    h = np.clip(np.diag(H), 0, 0.999999)
    e = y - H @ y
    mse = e @ e / (m - p)
    cook = e ** 2 / (p * mse) * h / (1 - h) ** 2
    return dict(leverage=h, cooks_d=cook, threshold=4 / m,
                n_influential=int((cook > 4 / m).sum()), max_cooks=float(cook.max()))


# =============================================================================
# 5. Relationships among the n components
# =============================================================================


def distance_correlation(a, b) -> float:
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[:, None]
    A = np.abs(a - a.T)
    B = np.abs(b - b.T)
    A = A - A.mean(0) - A.mean(1)[:, None] + A.mean()
    B = B - B.mean(0) - B.mean(1)[:, None] + B.mean()
    den = np.sqrt((A * A).mean() * (B * B).mean())
    return float(np.sqrt(max((A * B).mean(), 0) / den)) if den > 0 else 0.0


def correlation_matrices(X: pd.DataFrame) -> dict:
    Xn = X[split_types(X)[0]].astype(float)
    return dict(pearson=Xn.corr("pearson"), spearman=Xn.corr("spearman"), kendall=Xn.corr("kendall")
                if Xn.shape[1] <= 30 else None)


def high_correlation_pairs(X: pd.DataFrame, thr: float = 0.9) -> pd.DataFrame:
    C = X[split_types(X)[0]].astype(float).corr("spearman").abs()
    cols = C.columns
    rows = [(cols[i], cols[j], C.iat[i, j]) for i in range(len(cols)) for j in range(i + 1, len(cols)) if C.iat[i, j] > thr]
    return pd.DataFrame(rows, columns=["component_a", "component_b", "abs_spearman"])


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of every numeric component: VIF_j = 1 / (1 - R_j^2)."""
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    m, n = A.shape
    cols = split_types(X)[0]
    if n >= m - 1:
        return pd.Series(np.inf, index=cols, name="VIF")
    out = {}
    for j, c in enumerate(cols):
        others = np.delete(A, j, axis=1)
        if others.shape[1] == 0:
            out[c] = 1.0
            continue
        r2 = LinearRegression().fit(others, A[:, j]).score(others, A[:, j])
        out[c] = 1 / max(1 - r2, 1e-12)
    return pd.Series(out, name="VIF")


def condition_number(X: pd.DataFrame) -> float:
    Z = standardize(impute_median(numeric_matrix(X, split_types(X)[0])))
    s = np.linalg.svd(Z, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 1e-12 else np.inf


def effective_dimension(X: pd.DataFrame) -> dict:
    """PCA spectrum, components for 90% variance, participation ratio, TwoNN intrinsic dimension."""
    Z = standardize(impute_median(numeric_matrix(X, split_types(X)[0])))
    p = PCA().fit(Z)
    ev = p.explained_variance_ratio_
    lam = p.explained_variance_
    nn = NearestNeighbors(n_neighbors=3).fit(Z)
    d, _ = nn.kneighbors(Z)
    mu = d[:, 2] / np.maximum(d[:, 1], 1e-12)
    mu = mu[mu > 1]
    twonn = len(mu) / np.log(mu).sum() if len(mu) else np.nan
    return dict(explained_variance_ratio=ev, k90=int(np.searchsorted(np.cumsum(ev), 0.9) + 1),
                participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()), twonn=float(twonn))


# =============================================================================
# 6. Target analysis
# =============================================================================


def target_profile(y, task=None) -> dict:
    y = np.asarray(y)
    task = task or infer_task(y)
    if task == "classification":
        counts = pd.Series(y).value_counts()
        p = counts.values / counts.sum()
        H = -(p * np.log2(p)).sum()
        return dict(task=task, counts=counts.to_dict(), imbalance_ratio=counts.max() / counts.min(),
                    minority_count=int(counts.min()), entropy_bits=H,
                    normalised_entropy=H / np.log2(len(counts)) if len(counts) > 1 else 0.0,
                    majority_baseline_accuracy=counts.max() / counts.sum())
    v = y.astype(float)
    return dict(task=task, mean=v.mean(), sd=v.std(), skew=stats.skew(v), excess_kurtosis=stats.kurtosis(v),
                zero_share=(v == 0).mean(), n_unique=len(np.unique(v)))


# =============================================================================
# 7. Relevance of each component for the target
# =============================================================================


def relevance(X: pd.DataFrame, y, task=None, fdr_q: float = 0.05) -> pd.DataFrame:
    """Per component: effect size, single-feature AUC (or |Spearman| for regression),
    mutual information, p-value and Benjamini-Hochberg q-value."""
    y = np.asarray(y)
    task = task or infer_task(y)
    num = split_types(X)[0]
    A = impute_median(numeric_matrix(X, num))
    if task == "classification":
        mi = mutual_info_classif(A, y, random_state=0)
    else:
        mi = mutual_info_regression(A, y.astype(float), random_state=0)
    rows = []
    classes = np.unique(y)
    for j, c in enumerate(num):
        v = X[c].astype(float).values
        ok = ~np.isnan(v)
        if task == "classification" and len(classes) == 2:
            a, b = v[ok & (y == classes[0])], v[ok & (y == classes[1])]
            sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            d = (b.mean() - a.mean()) / sp if sp > 0 else 0.0
            auc = roc_auc_score(y[ok] == classes[1], v[ok])
            p = stats.mannwhitneyu(a, b).pvalue
            rows.append(dict(component=c, cohen_d=d, auc=max(auc, 1 - auc), mutual_info=mi[j], p_value=p))
        elif task == "classification":
            groups = [v[ok & (y == k)] for k in classes]
            H, p = stats.kruskal(*groups)
            eps2 = (H - len(groups) + 1) / (ok.sum() - len(groups))
            rows.append(dict(component=c, epsilon2=eps2, mutual_info=mi[j], p_value=p))
        else:
            rho, p = stats.spearmanr(v[ok], y[ok].astype(float))
            r, _ = stats.pearsonr(v[ok], y[ok].astype(float))
            rows.append(dict(component=c, pearson_r=r, spearman_rho=rho, mutual_info=mi[j], p_value=p))
    t = pd.DataFrame(rows)
    if len(t):
        t["q_value_BH"] = benjamini_hochberg(t.p_value.values)
        t["relevant_at_FDR"] = t.q_value_BH < fdr_q
        key = "auc" if "auc" in t else "mutual_info"
        t = t.sort_values(key, ascending=False).reset_index(drop=True)
    return t


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    k = len(p)
    order = np.argsort(p)
    q = p[order] * k / np.arange(1, k + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(k)
    out[order] = np.clip(q, 0, 1)
    return out


def categorical_association(X: pd.DataFrame, y) -> pd.DataFrame:
    """Chi-square test and Cramer's V for every categorical component vs a categorical target."""
    rows = []
    for c in split_types(X)[1]:
        ct = pd.crosstab(X[c].fillna("<NA>"), np.asarray(y))
        chi2, p, dof, exp = stats.chi2_contingency(ct)
        V = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))) if min(ct.shape) > 1 else 0
        rows.append(dict(component=c, levels=ct.shape[0], chi2=chi2, dof=dof, p_value=p, cramers_v=V,
                         min_expected=exp.min(), rare_levels=int((X[c].value_counts() < 10).sum())))
    return pd.DataFrame(rows)


# =============================================================================
# 8. Separability / data complexity (classification)
# =============================================================================


def separability(X: pd.DataFrame, y) -> dict:
    y = np.asarray(y)
    Z = standardize(impute_median(numeric_matrix(X, split_types(X)[0])))
    classes = np.unique(y)
    # F1: maximum Fisher discriminant ratio over components (one-vs-rest for multiclass)
    f1 = 0.0
    for k in classes:
        a, b = Z[y == k], Z[y != k]
        num = (a.mean(0) - b.mean(0)) ** 2
        den = a.var(0) + b.var(0)
        f1 = max(f1, float(np.max(num / np.where(den == 0, np.inf, den))))
    # N3: 1-NN leave-one-out error;  Cover-Hart lower bound on Bayes error (2-class form)
    _, idx = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
    e1 = float((y[idx[:, 1]] != y).mean())
    bayes_low = (1 - np.sqrt(max(1 - 2 * e1, 0))) / 2
    # k-NN error with k = sqrt(m)
    from sklearn.neighbors import KNeighborsClassifier
    k = int(max(3, min(51, np.sqrt(len(y)))))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    ek = 1 - cross_val_score(KNeighborsClassifier(k), Z, y, cv=cv).mean()
    base = 1 - pd.Series(y).value_counts(normalize=True).iloc[0]
    return dict(max_fisher_ratio=f1, one_nn_error=e1, bayes_error_lower_bound=bayes_low,
                knn_k=k, knn_cv_error=float(ek), base_error=float(base),
                relative_error=float(ek / base) if base > 0 else np.nan,
                warning="n >= m: separability on training data is meaningless" if Z.shape[1] >= len(y) else "")


# =============================================================================
# 9. Label quality (classification)
# =============================================================================


def suspect_labels(X: pd.DataFrame, y, k: int = 10) -> dict:
    """Confident learning (Northcutt et al., 2021) with out-of-fold probabilities,
    plus k-NN label disagreement.

    t_j = mean out-of-fold P(class j) over vectors labelled j          (per-class threshold)
    a vector labelled i is suspect if, for some j != i, P(j) >= t_j and P(j) > P(i)
    """
    y = np.asarray(y)
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    classes, yi = np.unique(y, return_inverse=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(int(min(5, np.bincount(yi).min())), shuffle=True, random_state=0)
    P = cross_val_predict(model, A, yi, cv=cv, method="predict_proba")
    t = np.array([P[yi == c, c].mean() for c in range(len(classes))])
    self_conf = P[np.arange(len(yi)), yi]
    above = P >= t[None, :]
    above[np.arange(len(yi)), yi] = False
    cand = np.where(above, P, -1).max(1)
    flag = cand > self_conf
    # Baseline: flag rate expected from class overlap alone (labels drawn from P itself).
    # NOTE: symmetric random label noise is statistically confounded with class overlap,
    # so flagged rows are candidates for expert review, not proof of error.  Measure the
    # true noise rate with a doubly-labelled subset (Cohen's kappa) where possible.
    rng = np.random.default_rng(0)
    base = []
    for _ in range(20):
        ys = (rng.random(len(yi))[:, None] > np.cumsum(P, 1)).sum(1).clip(0, len(classes) - 1)
        ts = np.array([P[ys == c, c].mean() if (ys == c).any() else 1.0 for c in range(len(classes))])
        ab = P >= ts[None, :]
        ab[np.arange(len(ys)), ys] = False
        base.append((np.where(ab, P, -1).max(1) > P[np.arange(len(ys)), ys]).mean())
    expected = 100 * float(np.mean(base))
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(standardize(A)).kneighbors(standardize(A))
    disagree = (yi[idx[:, 1:]] != yi[:, None]).mean(1)
    return dict(self_confidence=self_conf, knn_disagreement=disagree, flagged_rows=np.where(flag)[0],
                flagged_pct=100 * flag.mean(), expected_pct_from_overlap=expected,
                excess_pct=100 * flag.mean() - expected, class_thresholds=t)


# =============================================================================
# 10. Leakage
# =============================================================================


def leakage_screen(X: pd.DataFrame, y, task=None, alarm: float = 0.95, model=None, n_perm: int = 5) -> dict:
    """'Too-good' single components and a shuffled-label null test of the whole pipeline.

    Classification: score = max one-vs-rest ROC-AUC of the component (0.5 = useless, 1 = perfect).
    Regression:     score = |Spearman rho| between component and target.
    """
    y = np.asarray(y)
    task = task or infer_task(y)
    num = split_types(X)[0]
    classes = np.unique(y)
    scores = {}
    for c in num:
        v = X[c].astype(float).values
        ok = ~np.isnan(v)
        if task == "classification":
            best = 0.5
            for k in (classes[1:] if len(classes) == 2 else classes):
                yy = y[ok] == k
                if 0 < yy.sum() < len(yy):
                    a = roc_auc_score(yy, v[ok])
                    best = max(best, a, 1 - a)
            scores[c] = best
        else:
            scores[c] = abs(stats.spearmanr(v[ok], y[ok].astype(float))[0])
    suspects = {c: s_ for c, s_ in scores.items() if s_ > alarm}
    A = impute_median(numeric_matrix(X, num))
    model = model or default_model(task)
    cv, scoring = default_cv(y, task)
    rng = np.random.default_rng(0)
    null = [cross_val_score(model, A, rng.permutation(y), cv=cv, scoring=scoring).mean() for _ in range(n_perm)]
    if scoring == "roc_auc":
        n1 = int((y == classes[1]).sum()); n0 = len(y) - n1
        expected, se = 0.5, np.sqrt((n0 + n1 + 1) / (12 * n0 * n1))
    elif scoring == "balanced_accuracy":
        expected, se = 1 / len(classes), np.sqrt((1 / len(classes)) * (1 - 1 / len(classes)) / len(y))
    else:                                   # r2: chance level is <= 0
        expected, se = 0.0, 0.02
    tol = max(0.03, 3 * se / np.sqrt(n_perm))
    return dict(single_component_score=scores, suspects=suspects, null_test_score=float(np.mean(null)),
                null_expected=expected, null_tolerance=float(tol),
                null_passed=bool(np.mean(null) <= expected + tol))


def nested_vs_naive_selection(X: pd.DataFrame, y, k: int = 20) -> dict:
    """Shows selection leakage: select k components on all data (wrong) vs inside CV (right)."""
    from sklearn.feature_selection import SelectKBest, f_classif
    y = np.asarray(y)
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    k = min(k, A.shape[1])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    wrong = cross_val_score(LogisticRegression(max_iter=3000), SelectKBest(f_classif, k=k).fit_transform(A, y), y,
                            cv=cv, scoring="roc_auc").mean()
    right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(max_iter=3000)), A, y,
                            cv=cv, scoring="roc_auc").mean()
    return dict(selection_outside_cv=float(wrong), selection_inside_cv=float(right), optimism=float(wrong - right))


# =============================================================================
# 11. Distribution shift (train vs new data) and dependence
# =============================================================================


def psi(a, b, bins: int = 10) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    e = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    e[0], e[-1] = -np.inf, np.inf
    pa = np.histogram(a, e)[0] / len(a) + 1e-4
    pb = np.histogram(b, e)[0] / len(b) + 1e-4
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def shift_report(X: pd.DataFrame, X_new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in split_types(X)[0]:
        a = X[c].astype(float).dropna()
        b = X_new[c].astype(float).dropna()
        ks = stats.ks_2samp(a, b)
        p_ = psi(a, b)
        rows.append(dict(component=c, ks_D=ks.statistic, ks_p=ks.pvalue, psi=p_,
                         wasserstein=stats.wasserstein_distance(a, b),
                         verdict="major" if p_ > 0.25 else "moderate" if p_ > 0.10 else "stable"))
    return pd.DataFrame(rows)


def adversarial_validation(X: pd.DataFrame, X_new: pd.DataFrame) -> dict:
    num = split_types(X)[0]
    A = np.vstack([numeric_matrix(X, num), numeric_matrix(X_new, num)])
    lab = np.r_[np.zeros(len(X)), np.ones(len(X_new))].astype(int)
    A = impute_median(A)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rf = RandomForestClassifier(300, random_state=0, n_jobs=-1)
    auc = cross_val_score(rf, A, lab, cv=cv, scoring="roc_auc").mean()
    imp = pd.Series(rf.fit(A, lab).feature_importances_, index=num).sort_values(ascending=False)
    return dict(adversarial_auc=float(auc), drivers=imp,
                verdict="no shift" if auc < 0.55 else "moderate shift" if auc < 0.7 else "strong shift")


def dependence_checks(X: pd.DataFrame, y=None, nlags: int = 20) -> dict:
    """Lag-1 autocorrelation of every component (rows in their given order),
    Durbin-Watson of OLS residuals if y is numeric, and ADF stationarity if statsmodels exists."""
    out = {}
    for c in split_types(X)[0]:
        v = X[c].astype(float).interpolate(limit_direction="both").values
        v = v - v.mean()
        out[c] = float((v[1:] @ v[:-1]) / (v @ v)) if (v @ v) > 0 else 0.0
    res = dict(lag1_autocorrelation=out, bound=1.96 / np.sqrt(len(X)))
    if y is not None and infer_task(y) == "regression":
        A = impute_median(numeric_matrix(X, split_types(X)[0]))
        e = np.asarray(y, float) - LinearRegression().fit(A, y).predict(A)
        res["durbin_watson"] = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
        try:
            from statsmodels.tsa.stattools import adfuller
            res["adf_p_target"] = float(adfuller(np.asarray(y, float))[1])
        except Exception:
            pass
    return res


# =============================================================================
# 12. Regression diagnostics
# =============================================================================


def regression_diagnostics(X: pd.DataFrame, y) -> dict:
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    y = np.asarray(y, float)
    m, n = A.shape
    fit = LinearRegression().fit(A, y)
    yh = fit.predict(A)
    e = y - yh
    # Breusch-Pagan: regress e^2 on X; LM = m * R^2 ~ chi2(n)
    r2 = LinearRegression().fit(A, e ** 2).score(A, e ** 2)
    lm = m * r2
    jb = stats.jarque_bera(e)
    return dict(r2_in_sample=fit.score(A, y), signal_to_noise=float(np.var(yh) / np.var(e)),
                breusch_pagan_LM=lm, breusch_pagan_p=float(1 - stats.chi2.cdf(lm, n)),
                residual_skew=stats.skew(e), residual_excess_kurtosis=stats.kurtosis(e),
                jarque_bera_p=float(jb.pvalue), durbin_watson=float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2)),
                fitted=yh, residuals=e)


# =============================================================================
# 13. Learning curves and model comparison
# =============================================================================


def default_model(task):
    if task == "classification":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return make_pipeline(StandardScaler(), Ridge())


def default_cv(y, task, time_ordered=False, groups=None):
    if time_ordered:
        return TimeSeriesSplit(5), ("roc_auc" if task == "classification" and len(np.unique(y)) == 2 else
                                    "accuracy" if task == "classification" else "r2")
    if groups is not None:
        return GroupKFold(5), ("roc_auc" if task == "classification" and len(np.unique(y)) == 2 else
                               "accuracy" if task == "classification" else "r2")
    if task == "classification":
        k = int(min(5, pd.Series(y).value_counts().min()))
        return StratifiedKFold(max(k, 2), shuffle=True, random_state=0), \
            ("roc_auc" if len(np.unique(y)) == 2 else "balanced_accuracy")
    return KFold(5, shuffle=True, random_state=0), "r2"


def learning_curve_data(X: pd.DataFrame, y, task=None, model=None, time_ordered=False, groups=None) -> pd.DataFrame:
    y = np.asarray(y)
    task = task or infer_task(y)
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    cv, scoring = default_cv(y, task, time_ordered, groups)
    sizes, tr, va = learning_curve(model or default_model(task), A, y, cv=cv, scoring=scoring,
                                   train_sizes=np.linspace(0.2, 1.0, 6), groups=groups)
    return pd.DataFrame(dict(train_size=sizes, train=tr.mean(1), valid=va.mean(1), valid_sd=va.std(1)))


def model_comparison(X: pd.DataFrame, y, task=None, time_ordered=False, groups=None) -> pd.DataFrame:
    """Linear model vs random forest: a large gap signals nonlinearity / interactions."""
    y = np.asarray(y)
    task = task or infer_task(y)
    A = impute_median(numeric_matrix(X, split_types(X)[0]))
    cv, scoring = default_cv(y, task, time_ordered, groups)
    models = {"linear": default_model(task),
              "random_forest": (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
                  300, random_state=0, n_jobs=-1)}
    rows = []
    for k, mdl in models.items():
        s = cross_val_score(mdl, A, y, cv=cv, scoring=scoring, groups=groups)
        rows.append(dict(model=k, metric=scoring, mean=s.mean(), sd=s.std()))
    return pd.DataFrame(rows)


def auc_confidence_interval(auc: float, n_pos: int, n_neg: int, level: float = 0.95) -> tuple:
    """Hanley-McNeil standard error and normal-approximation CI for an AUC."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg))
    z = stats.norm.ppf(0.5 + level / 2)
    return float(max(0, auc - z * se)), float(min(1, auc + z * se)), float(se)


# =============================================================================
# 14. Scorecard
# =============================================================================

THRESHOLDS = dict(epv=(20, 10), missing=(5, 30), kurt=(3, 10), minority=(0.30, 0.10), signal=(0.70, 0.60),
                  vif=(5, 10), leak=(0.90, 0.95), psi=(0.10, 0.25), adv=(0.55, 0.70), lag1=(0.2, 0.5))


def grade(value, good, bad, higher_is_better=True):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if higher_is_better:
        return "PASS" if value >= good else "WARN" if value >= bad else "FAIL"
    return "PASS" if value <= good else "WARN" if value <= bad else "FAIL"


@dataclass
class Report:
    results: dict = field(default_factory=dict)
    scorecard: pd.DataFrame = None

    def summary(self) -> str:
        lines = ["ML-SUITABILITY SCORECARD", "=" * 60]
        for _, r in self.scorecard.iterrows():
            lines.append(f"{r['criterion']:<40}{r['value']:<22}{r['grade']}")
        g = self.scorecard["grade"].value_counts()
        critical = self.scorecard[self.scorecard.criterion.str.contains("leakage|Null|Adversarial|PSI", regex=True)
                                  & (self.scorecard.grade == "FAIL")]
        if len(critical):
            verdict = "NOT SUITABLE AS IT STANDS (critical: " + ", ".join(critical.criterion) + ")"
        elif g.get("FAIL", 0) == 0 and g.get("WARN", 0) <= 1:
            verdict = "SUITABLE"
        elif g.get("FAIL", 0) <= 1:
            verdict = "CONDITIONALLY SUITABLE"
        else:
            verdict = "NOT SUITABLE AS IT STANDS"
        lines += ["-" * 60, f"Overall verdict: {verdict}"]
        return "\n".join(lines)


# =============================================================================
# 15. The analyzer: runs everything for an (m x n) data set
# =============================================================================


class SuitabilityAnalyzer:
    def __init__(self, X, y=None, X_new=None, task="auto", time_ordered=False, groups=None, names=None):
        self.X = as_frame(X, names)
        self.y = None if y is None else np.asarray(y)
        self.X_new = None if X_new is None else as_frame(X_new, list(self.X.columns))
        self.task = None if y is None else (infer_task(y) if task == "auto" else task)
        self.time_ordered = time_ordered
        self.groups = groups

    # ----------------------------------------------------------------------------------
    def run(self, out_dir: str | None = "suitability_report", figures: bool = True,
            heavy: bool = True) -> Report:
        X, y, task = self.X, self.y, self.task
        R = {}
        m, n = X.shape
        print(f"Analysing data set with m = {m} vectors and n = {n} components; task = {task}")
        R["audit"] = audit(X, y)
        R["missing"] = missing_profile(X, y)
        R["little"] = little_mcar_test(X) if n <= 200 else dict(note="skipped (n > 200)")
        if heavy and X.isna().any().any():
            R["missing_dependence"] = missingness_dependence(X)
        R["univariate"] = univariate_profile(X)
        R["outliers_uni"] = outliers_univariate(X)
        R["outliers_multi"] = outliers_multivariate(X)
        R["high_corr"] = high_correlation_pairs(X)
        R["vif"] = vif(X) if n <= 300 else None
        R["condition_number"] = condition_number(X)
        R["effective_dim"] = effective_dimension(X)
        if y is not None:
            R["target"] = target_profile(y, task)
            R["relevance"] = relevance(X, y, task)
            R["leakage"] = leakage_screen(X, y, task)
            if task == "classification":
                R["categorical"] = categorical_association(X, y)
                R["separability"] = separability(X, y)
                if heavy and len(np.unique(y)) <= 20:
                    R["labels"] = suspect_labels(X, y)
                if n > m / 5 and len(np.unique(y)) == 2:
                    R["selection_leakage"] = nested_vs_naive_selection(X, y)
            else:
                R["regression"] = regression_diagnostics(X, y)
                R["cooks"] = cooks_distance(X, y)
            R["learning_curve"] = learning_curve_data(X, y, task, time_ordered=self.time_ordered, groups=self.groups)
            R["models"] = model_comparison(X, y, task, time_ordered=self.time_ordered, groups=self.groups)
        R["dependence"] = dependence_checks(X, y)
        if self.X_new is not None:
            R["shift"] = shift_report(X, self.X_new)
            R["adversarial"] = adversarial_validation(X, self.X_new)
        rep = Report(results=R, scorecard=self._scorecard(R))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            self._save_tables(R, rep, out_dir)
            if figures:
                self._figures(R, out_dir)
            print(f"Report written to {os.path.abspath(out_dir)}")
        return rep

    # ----------------------------------------------------------------------------------
    def _scorecard(self, R) -> pd.DataFrame:
        X, y, task = self.X, self.y, self.task
        m, n = X.shape
        rows = []
        add = lambda c, v, g: rows.append(dict(criterion=c, value=v, grade=g))
        if y is not None and task == "classification":
            e = R["audit"]["epv"]
            add("Sample size (EPV)", f"{e:.1f}", grade(e, *THRESHOLDS["epv"]))
        else:
            add("Sample size (m/n)", f"{m/n:.1f}", grade(m / n, 20, 10))
        mx = float(R["missing"]["missing_%"].max())
        add("Max missing % (component)", f"{mx:.1f}", grade(mx, *THRESHOLDS["missing"], higher_is_better=False))
        if "p_value" in R["little"] and not np.isnan(R["little"]["p_value"]) and mx > 0:
            add("Little MCAR p-value", f"{R['little']['p_value']:.3g}", "PASS" if R["little"]["p_value"] > 0.05 else "WARN")
        uk = R["univariate"]
        if len(uk):
            k = float(uk.excess_kurtosis.abs().max())
            add("Max |excess kurtosis|", f"{k:.1f}", grade(k, *THRESHOLDS["kurt"], higher_is_better=False))
        if R.get("vif") is not None:
            v = float(R["vif"].replace(np.inf, 1e12).max())
            add("Max VIF", f"{v:.1f}" if v < 1e6 else "inf (n>=m)", grade(v, *THRESHOLDS["vif"], higher_is_better=False))
        add("Condition number", f"{R['condition_number']:.1f}" if np.isfinite(R["condition_number"]) else "inf",
            grade(R["condition_number"], 10, 30, higher_is_better=False))
        if y is not None:
            if task == "classification":
                mn = R["target"]["minority_count"] / m
                add("Minority-class share", f"{mn:.3f}", grade(mn, *THRESHOLDS["minority"]))
                sc = [s for s in R["leakage"]["single_component_score"].values() if s <= THRESHOLDS["leak"][1]]
                best = max(sc) if sc else 0.5
                add("Best single-component AUC", f"{best:.3f}", grade(best, *THRESHOLDS["signal"]))
                s = R["separability"]
                add("kNN error / base error", f"{s['relative_error']:.2f}", grade(s["relative_error"], 0.6, 0.9, higher_is_better=False))
                if "labels" in R:
                    fp = R["labels"]["flagged_pct"]
                    add("Labels flagged for review %", f"{fp:.1f}", "INFO")
            else:
                snr = R["regression"]["signal_to_noise"]
                add("Signal-to-noise (linear)", f"{snr:.2f}", grade(snr, 2, 1))
                bp = R["regression"]["breusch_pagan_p"]
                add("Breusch-Pagan p", f"{bp:.3g}", "PASS" if bp > 0.05 else "WARN")
            mx_leak = max(R["leakage"]["single_component_score"].values()) if R["leakage"]["single_component_score"] else 0
            add("Max single-component score (leakage)", f"{mx_leak:.3f}",
                grade(mx_leak, *THRESHOLDS["leak"], higher_is_better=False))
            ns = R["leakage"]["null_test_score"]
            add("Null (shuffled-y) test", f"{ns:.3f} (chance {R['leakage']['null_expected']:.2f})",
                "PASS" if R["leakage"]["null_passed"] else "FAIL")
            lc = R["learning_curve"]
            gap = float(lc.train.iloc[-1] - lc.valid.iloc[-1])
            add("Train-valid gap (full m)", f"{gap:.3f}", grade(gap, 0.05, 0.15, higher_is_better=False))
        la = [abs(v) for v in R["dependence"]["lag1_autocorrelation"].values()]
        lag = float(np.median(la)) if la else 0.0
        add("Median |lag-1 autocorrelation|", f"{lag:.2f}", grade(lag, *THRESHOLDS["lag1"], higher_is_better=False))
        if "shift" in R:
            p_ = float(R["shift"].psi.max())
            add("Max PSI (train vs new)", f"{p_:.3f}", grade(p_, *THRESHOLDS["psi"], higher_is_better=False))
            a_ = R["adversarial"]["adversarial_auc"]
            add("Adversarial AUC", f"{a_:.3f}", grade(a_, *THRESHOLDS["adv"], higher_is_better=False))
        return pd.DataFrame(rows)

    # ----------------------------------------------------------------------------------
    def _save_tables(self, R, rep, d):
        for k, v in R.items():
            if isinstance(v, pd.DataFrame):
                v.to_csv(os.path.join(d, f"{k}.csv"), index=k in ("missing",))
            elif isinstance(v, pd.Series):
                v.to_csv(os.path.join(d, f"{k}.csv"))
        rep.scorecard.to_csv(os.path.join(d, "scorecard.csv"), index=False)

        def clean(o):
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items()}
            if isinstance(o, (pd.DataFrame, pd.Series)):
                return "see csv"
            if isinstance(o, np.ndarray):
                return f"array(shape={o.shape})" if o.size > 20 else o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, (list, tuple)):
                return [clean(x) for x in o]
            return o
        json.dump(clean(R), open(os.path.join(d, "results.json"), "w"), indent=1, default=str)
        open(os.path.join(d, "summary.txt"), "w").write(rep.summary())

    # ----------------------------------------------------------------------------------
    def _figures(self, R, d):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "grid.color": "#e6e5e0", "savefig.dpi": 150,
                             "savefig.bbox": "tight"})
        C0, C1, RED = "#2a78d6", "#eb6834", "#d03b3b"
        X, y = self.X, self.y
        num = split_types(X)[0]
        show = num[:16]                        # plot at most 16 components

        # missingness map
        if X.isna().any().any():
            fig, ax = plt.subplots(figsize=(7, 0.25 * len(X.columns) + 1.2))
            ax.imshow(X.isna().values.T, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#e6e5e0", RED]),
                      interpolation="nearest")
            ax.set_yticks(range(len(X.columns)))
            ax.set_yticklabels(X.columns)
            ax.grid(False)
            ax.set_xlabel("vector (row) index")
            ax.set_title("Missingness map (red = missing)")
            plt.savefig(f"{d}/fig_missing.png")
            plt.close()

        # histograms + Q-Q
        k = len(show)
        cols = 4
        rows_ = int(np.ceil(k / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(8, 1.8 * rows_), squeeze=False)
        for ax, c in zip(axes.ravel(), show):
            v = X[c].dropna().astype(float)
            if y is not None and self.task == "classification" and len(np.unique(y)) <= 5:
                for i, cl in enumerate(np.unique(y)):
                    ax.hist(v[np.asarray(y)[X[c].notna()] == cl], 40, alpha=0.5, density=True, label=str(cl))
            else:
                ax.hist(v, 40, color=C0)
            ax.set_title(f"{c}  skew={stats.skew(v):.1f}", fontsize=7)
            ax.set_yticks([])
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{d}/fig_histograms.png")
        plt.close()
        fig, axes = plt.subplots(rows_, cols, figsize=(8, 1.8 * rows_), squeeze=False)
        for ax, c in zip(axes.ravel(), show):
            v = np.sort(X[c].dropna().astype(float).values)
            z = (v - v.mean()) / (v.std() or 1)
            q = stats.norm.ppf((np.arange(1, len(v) + 1) - 0.5) / len(v))
            ax.scatter(q, z, s=2, color=C0)
            ax.plot([-3.5, 3.5], [-3.5, 3.5], "k--", lw=0.8)
            ax.set_title(c, fontsize=7)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{d}/fig_qq.png")
        plt.close()

        # correlation heatmap + PCA scree
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
        Cm = X[num[:40]].astype(float).corr("spearman").values
        im = axes[0].imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[0].grid(False)
        nm = num[:40]
        fs = 7 if len(nm) <= 15 else 5 if len(nm) <= 25 else 3.5
        axes[0].set_xticks(range(len(nm))); axes[0].set_xticklabels(nm, rotation=90, fontsize=fs)
        axes[0].set_yticks(range(len(nm))); axes[0].set_yticklabels(nm, fontsize=fs)
        axes[0].set_title("Spearman correlation (first 40 components)")
        fig.colorbar(im, ax=axes[0], shrink=0.8)
        ev = R["effective_dim"]["explained_variance_ratio"][:40]
        axes[1].bar(range(1, len(ev) + 1), ev, color=C0)
        ax2 = axes[1].twinx()
        ax2.plot(range(1, len(ev) + 1), np.cumsum(ev), color=C1)
        ax2.set_ylim(0, 1.05)
        axes[1].set_title(f"PCA: {R['effective_dim']['k90']} PCs for 90% variance")
        plt.tight_layout()
        plt.savefig(f"{d}/fig_correlation_pca.png")
        plt.close()

        # outliers
        o = R["outliers_multi"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
        d2 = np.sort(o["mahalanobis_d2"])
        nn = len(num)
        qq = stats.chi2.ppf((np.arange(1, len(d2) + 1) - 0.5) / len(d2), nn)
        axes[0].scatter(qq, d2, s=3, color=C0)
        axes[0].axhline(o["cutoff"], color=RED)
        axes[0].set_yscale("log")
        axes[0].set_xlabel(f"chi-square({nn}) quantile")
        axes[0].set_title(f"Robust Mahalanobis D² ({o['method']})")
        axes[1].hist(o["iforest_score"], 50, color=C0)
        axes[1].set_title(f"Isolation-Forest scores ({o['iforest_pct']:.1f}% flagged)")
        plt.tight_layout()
        plt.savefig(f"{d}/fig_outliers.png")
        plt.close()

        if y is not None:
            # relevance
            rel = R["relevance"].head(20)
            key = "auc" if "auc" in rel else ("mutual_info")
            fig, ax = plt.subplots(figsize=(7, 0.25 * len(rel) + 1))
            ax.barh(rel.component, rel[key], color=[RED if v > 0.95 and key == "auc" else C0 for v in rel[key]])
            ax.invert_yaxis()
            ax.set_title(f"Relevance of components ({key})")
            plt.savefig(f"{d}/fig_relevance.png")
            plt.close()
            # learning curve
            lc = R["learning_curve"]
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(lc.train_size, lc.train, "o-", color=C0, label="training")
            ax.plot(lc.train_size, lc.valid, "o-", color=C1, label="validation")
            ax.fill_between(lc.train_size, lc.valid - lc.valid_sd, lc.valid + lc.valid_sd, color=C1, alpha=0.2)
            ax.set_xlabel("training vectors")
            ax.legend()
            ax.set_title("Learning curve")
            plt.savefig(f"{d}/fig_learning_curve.png")
            plt.close()
            if self.task == "regression":
                rg = R["regression"]
                fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
                axes[0].scatter(rg["fitted"], rg["residuals"], s=3, color=C0)
                axes[0].axhline(0, color="k", lw=0.8)
                axes[0].set_title("Residuals vs fitted")
                z = np.sort(rg["residuals"])
                z = (z - z.mean()) / z.std()
                q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
                axes[1].scatter(q, z, s=3, color=C0)
                axes[1].plot([-3.5, 3.5], [-3.5, 3.5], "k--", lw=0.8)
                axes[1].set_title("Residual Q-Q")
                plt.tight_layout()
                plt.savefig(f"{d}/fig_regression.png")
                plt.close()
        if "shift" in R:
            s = R["shift"]
            fig, ax = plt.subplots(figsize=(7, 2.6))
            ax.bar(s.component, s.psi, color=[RED if v > 0.25 else "#fab219" if v > 0.1 else "#0ca30c" for v in s.psi])
            ax.axhline(0.1, ls=":", color="k")
            ax.axhline(0.25, ls="--", color="k")
            ax.set_title(f"PSI train vs new (adversarial AUC = {R['adversarial']['adversarial_auc']:.2f})")
            plt.xticks(rotation=45)
            plt.savefig(f"{d}/fig_shift.png")
            plt.close()

        # scorecard figure
        sc = self._scorecard(R)
        colmap = {"PASS": "#0ca30c", "WARN": "#fab219", "FAIL": "#d03b3b", "N/A": "#b9b8b1", "INFO": "#6da7ec"}
        fig, ax = plt.subplots(figsize=(6, 0.32 * len(sc) + 0.6))
        ax.barh(sc.criterion, [1] * len(sc), color=[colmap[g] for g in sc.grade])
        for i, (v, g) in enumerate(zip(sc.value, sc.grade)):
            ax.text(0.03, i, f"{g}   {v}", va="center", color="white" if g != "WARN" else "black", fontsize=8,
                    weight="bold")
        ax.set_xticks([])
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_title("ML-suitability scorecard")
        plt.savefig(f"{d}/fig_scorecard.png")
        plt.close()


# =============================================================================
# 16. Synthetic m x n generator (for testing the module on any shape)
# =============================================================================


def make_synthetic(m: int = 1000, n: int = 10, n_informative: int | None = None, task: str = "classification",
                   effect: float = 0.8, rho: float = 0.2, p_pos: float = 0.5, missing_rate: float = 0.0,
                   outlier_rate: float = 0.0, seed: int = 0):
    """m vectors with n components; the first n_informative components carry signal."""
    rng = np.random.default_rng(seed)
    k = n_informative if n_informative is not None else max(1, n // 2)
    S = np.full((n, n), rho) + np.eye(n) * (1 - rho)
    X = rng.multivariate_normal(np.zeros(n), S, size=m)
    w = np.zeros(n)
    w[:k] = np.linspace(effect, effect / 3, k)
    if task == "classification":
        y = (rng.random(m) < p_pos).astype(int)
        X = X + np.outer(y, w)
    else:
        y = X @ w + rng.normal(0, 1, m)
    X = pd.DataFrame(X, columns=[f"x{j+1}" for j in range(n)])
    if missing_rate > 0:
        X = X.mask(rng.random(X.shape) < missing_rate)
    if outlier_rate > 0:
        idx = rng.random(m) < outlier_rate
        X.loc[idx, "x1"] = X.loc[idx, "x1"] * 10 + 20
    return X, y


# =============================================================================
# Command-line interface
# =============================================================================


def main():
    ap = argparse.ArgumentParser(description="Statistical suitability of an m x n data set for ML")
    ap.add_argument("csv", nargs="?", help="CSV file: m rows (vectors), n columns (components)")
    ap.add_argument("--target", help="name of the target column (optional)")
    ap.add_argument("--new", help="CSV with new/deployment data, same columns (optional)")
    ap.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    ap.add_argument("--time-ordered", action="store_true", help="rows are in time order")
    ap.add_argument("--group", help="column identifying groups (e.g. patient id) for grouped CV")
    ap.add_argument("--out", default="suitability_report")
    ap.add_argument("--demo", action="store_true", help="run on a synthetic m x n data set")
    ap.add_argument("--m", type=int, default=1000)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    if a.demo:
        X, y = make_synthetic(a.m, a.n, missing_rate=0.05, outlier_rate=0.02)
        X_new = None
    else:
        if not a.csv:
            ap.error("give a CSV file or --demo")
        df = pd.read_csv(a.csv)
        groups = df.pop(a.group).values if a.group else None
        y = df.pop(a.target).values if a.target else None
        X = df
        X_new = pd.read_csv(a.new)[X.columns] if a.new else None
    rep = SuitabilityAnalyzer(X, y, X_new=X_new, task=a.task, time_ordered=a.time_ordered,
                              groups=None if a.demo else groups).run(out_dir=a.out)
    print(rep.summary())


if __name__ == "__main__":
    main()
