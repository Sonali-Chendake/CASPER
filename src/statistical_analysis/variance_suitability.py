#!/usr/bin/env python3
"""
variance_suitability.py
=======================
Dispersion-based checks of ML suitability for a data set of m vectors with n components.

Standard deviation (SD), variance (Var = SD^2) and coefficient of variation (CV = SD / |mean|)
answer nine practical questions about a data set:

  1. dispersion_profile      Which components carry no or almost no variation?   (zero / near-zero variance)
  2. scale_disparity          Do components live on very different scales?        (SD ratio -> need for scaling)
  3. relative_variability     How large is the variation relative to the level?   (CV, robust CV; ratio scale only)
  4. sd_confidence_interval   How precisely is an SD / CV known?                   (chi-square and bootstrap CIs)
  5. variance_decomposition   Is variance between classes/groups or within them?  (eta^2, F, ICC)
  6. signal_noise_variance    How much of the target variance is learnable?       (R^2, SNR, noise floor)
  7. heteroscedasticity       Is the noise variance constant?                      (binned residual SD, Levene)
  8. variance_stability       Is the variance stable over time / between data sets? (rolling SD, Levene, F ratio)
  9. target_sd_vs_error       Is the model error small compared with the target SD? (RMSE / SD, skill)

Every function takes a pandas DataFrame X (m x n) and, where needed, a target y,
groups, or a second matrix X_new.  Requires numpy, pandas, scipy, scikit-learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict


# ---------------------------------------------------------------------------------------------
# 1. Dispersion profile and zero / near-zero variance
# ---------------------------------------------------------------------------------------------
def dispersion_profile(X: pd.DataFrame, freq_ratio_cut: float = 19.0, unique_pct_cut: float = 10.0,
                       rel_sd_cut: float = 1e-6) -> pd.DataFrame:
    """SD, variance, MAD, IQR, CV and near-zero-variance flags for every numeric component.

    Near-zero variance (Kuhn & Johnson 2013): freq_ratio = n(most common) / n(second most common)
    > 19 (i.e. 95/5) AND percent of distinct values < 10 %.
    Zero variance: SD <= rel_sd_cut * max(|mean|, 1).
    """
    rows = []
    for c in X.select_dtypes("number").columns:
        v = X[c].dropna().astype(float).values
        m = len(v)
        mean, sd = v.mean(), v.std(ddof=1) if m > 1 else 0.0
        med = np.median(v)
        mad = stats.median_abs_deviation(v, scale="normal")
        q1, q3 = np.percentile(v, [25, 75])
        counts = pd.Series(v).value_counts()
        fr = counts.iloc[0] / counts.iloc[1] if len(counts) > 1 else np.inf
        uniq_pct = 100 * len(counts) / m
        zero = sd <= rel_sd_cut * max(abs(mean), 1.0)
        nzv = (fr > freq_ratio_cut and uniq_pct < unique_pct_cut) and not zero
        rows.append(dict(component=c, mean=mean, sd=sd, variance=sd ** 2, mad=mad, iqr=q3 - q1,
                         cv=sd / abs(mean) if abs(mean) > 0 else np.nan,
                         robust_cv=mad / abs(med) if abs(med) > 0 else np.nan,
                         n_distinct=len(counts), freq_ratio=fr, unique_pct=uniq_pct,
                         zero_variance=bool(zero), near_zero_variance=bool(nzv)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 2. Scale disparity
# ---------------------------------------------------------------------------------------------
def scale_disparity(profile: pd.DataFrame) -> dict:
    """Ratio of the largest to the smallest SD among non-constant components.
    > 10: scale before distance-based or regularised models; > 1000: severe."""
    p = profile[~profile.zero_variance]
    smax, smin = p.sd.max(), p.sd.min()
    ratio = smax / smin if smin > 0 else np.inf
    return dict(sd_max=smax, sd_min=smin, component_max=p.loc[p.sd.idxmax(), "component"],
                component_min=p.loc[p.sd.idxmin(), "component"], sd_ratio=ratio,
                verdict="ok" if ratio < 10 else "scale before distance/regularised models" if ratio < 1000 else "severe")


# ---------------------------------------------------------------------------------------------
# 3. Relative variability (CV) - with the ratio-scale check
# ---------------------------------------------------------------------------------------------
def relative_variability(v, ratio_scale: bool = True) -> dict:
    """CV = SD / |mean| and robust CV = MAD / |median|.
    Only meaningful for ratio-scale, positive quantities (mass, length, kelvin, rpm),
    NOT for interval scales with an arbitrary zero (deg C, deg F, standardised values)."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    mean, sd = v.mean(), v.std(ddof=1)
    med, mad = np.median(v), stats.median_abs_deviation(v, scale="normal")
    valid = ratio_scale and (v > 0).all()
    return dict(mean=mean, sd=sd, cv=sd / abs(mean), cv_pct=100 * sd / abs(mean),
                robust_cv=mad / abs(med) if med else np.nan, cv_meaningful=bool(valid))


# ---------------------------------------------------------------------------------------------
# 4. Confidence intervals for SD and CV
# ---------------------------------------------------------------------------------------------
def sd_confidence_interval(v, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> dict:
    """Chi-square CI for SD (exact under normality) and percentile-bootstrap CIs for SD and CV."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    m = len(v)
    s = v.std(ddof=1)
    a = 1 - level
    lo = np.sqrt((m - 1) * s ** 2 / stats.chi2.ppf(1 - a / 2, m - 1))
    hi = np.sqrt((m - 1) * s ** 2 / stats.chi2.ppf(a / 2, m - 1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, (n_boot, m))
    bs = v[idx].std(1, ddof=1)
    bcv = bs / np.abs(v[idx].mean(1))
    return dict(sd=s, chi2_ci=(lo, hi), boot_sd_ci=tuple(np.percentile(bs, [100 * a / 2, 100 * (1 - a / 2)])),
                cv=s / abs(v.mean()), boot_cv_ci=tuple(np.percentile(bcv, [100 * a / 2, 100 * (1 - a / 2)])))


# ---------------------------------------------------------------------------------------------
# 5. Variance decomposition: between vs within classes or groups
# ---------------------------------------------------------------------------------------------
def variance_decomposition(v, labels) -> dict:
    """One-way decomposition SS_total = SS_between + SS_within.
    eta^2 = SS_between / SS_total            (share of variance explained by the labels)
    F     = MS_between / MS_within           (ANOVA)
    ICC(1)= (MSB - MSW) / (MSB + (k0 - 1) MSW)  with k0 = adjusted mean group size
    Use with class labels (relevance: high eta^2 is good) or with group ids such as
    machine, patient, engine (dependence: high ICC means rows of a group are not independent)."""
    v = np.asarray(v, float)
    lab = np.asarray(labels)
    ok = ~np.isnan(v)
    v, lab = v[ok], lab[ok]
    g = pd.Series(v).groupby(lab)
    n_i, mean_i = g.size().values, g.mean().values
    N, k = len(v), len(n_i)
    grand = v.mean()
    ssb = float((n_i * (mean_i - grand) ** 2).sum())
    sst = float(((v - grand) ** 2).sum())
    ssw = sst - ssb
    msb, msw = ssb / (k - 1), ssw / (N - k)
    F = msb / msw if msw > 0 else np.inf
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw) if (msb + (k0 - 1) * msw) > 0 else np.nan
    return dict(ss_total=sst, ss_between=ssb, ss_within=ssw, eta2=ssb / sst if sst > 0 else np.nan,
                F=F, p_value=float(stats.f.sf(F, k - 1, N - k)), icc=icc, groups=k,
                sd_between=float(np.sqrt(max(msb - msw, 0) / k0)), sd_within=float(np.sqrt(msw)))


# ---------------------------------------------------------------------------------------------
# 6. Signal and noise variance of the target
# ---------------------------------------------------------------------------------------------
def signal_noise_variance(X: pd.DataFrame, y, model=None, cv=None, measurement_sd: float | None = None) -> dict:
    """Var(y) = Var(signal) + Var(noise), estimated with out-of-fold predictions.
    R^2_oof = 1 - Var(e)/Var(y);  SNR = Var(y_hat)/Var(e).
    If the measurement repeatability SD of y is known, the noise floor share is
    measurement_sd^2 / Var(y): the best achievable R^2 is 1 - that share."""
    y = np.asarray(y, float)
    model = model or RandomForestRegressor(300, random_state=0, n_jobs=-1, min_samples_leaf=2)
    cv = cv or KFold(5, shuffle=True, random_state=0)
    yh = cross_val_predict(model, X, y, cv=cv)
    e = y - yh
    out = dict(var_y=y.var(), var_signal=yh.var(), var_noise=e.var(), r2_oof=1 - e.var() / y.var(),
               snr=yh.var() / e.var(), rmse=float(np.sqrt(np.mean(e ** 2))), sd_y=y.std())
    if measurement_sd is not None:
        out["noise_floor_share"] = measurement_sd ** 2 / y.var()
        out["max_achievable_r2"] = 1 - out["noise_floor_share"]
    return out


# ---------------------------------------------------------------------------------------------
# 7. Heteroscedasticity: does the noise SD change with the level?
# ---------------------------------------------------------------------------------------------
def heteroscedasticity(fitted, residuals, bins: int = 8) -> dict:
    """Residual SD in quantile bins of the fitted value, max/min SD ratio and the
    Brown-Forsythe (median-centred Levene) test of equal variances across bins."""
    f = np.asarray(fitted, float)
    e = np.asarray(residuals, float)
    edges = np.quantile(f, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, bins - 1)
    groups = [e[b == i] for i in range(bins) if (b == i).sum() > 2]
    sds = np.array([g.std(ddof=1) for g in groups])
    centres = np.array([f[b == i].mean() for i in range(bins) if (b == i).sum() > 2])
    W, p = stats.levene(*groups, center="median")
    return dict(bin_centre=centres, bin_sd=sds, sd_ratio=float(sds.max() / sds.min()),
                brown_forsythe_W=float(W), p_value=float(p),
                slope_sd_vs_level=float(np.polyfit(centres, sds, 1)[0]))


# ---------------------------------------------------------------------------------------------
# 8. Stability of variance over time or between data sets
# ---------------------------------------------------------------------------------------------
def variance_stability(X: pd.DataFrame, X_new: pd.DataFrame | None = None, window: int | None = None) -> pd.DataFrame:
    """For every component: SD in the reference data and in the new data, variance ratio
    F = s_new^2 / s_ref^2, Brown-Forsythe p-value, and (if window) the max/min rolling SD
    within the reference data (instability over time)."""
    rows = []
    for c in X.select_dtypes("number").columns:
        a = X[c].dropna().astype(float).values
        row = dict(component=c, sd_ref=a.std(ddof=1))
        if window:
            r = pd.Series(a).rolling(window).std().dropna()
            row["rolling_sd_max_over_min"] = float(r.max() / r.min()) if r.min() > 0 else np.inf
        if X_new is not None:
            b = X_new[c].dropna().astype(float).values
            row["sd_new"] = b.std(ddof=1)
            row["variance_ratio"] = (row["sd_new"] / row["sd_ref"]) ** 2 if row["sd_ref"] > 0 else np.inf
            row["brown_forsythe_p"] = float(stats.levene(a, b, center="median").pvalue) if a.std() > 0 or b.std() > 0 else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 9. Model error relative to the target SD
# ---------------------------------------------------------------------------------------------
def target_sd_vs_error(y, y_pred) -> dict:
    """RMSE / SD(y) (normalised error; 1 = no better than predicting the mean)
    and skill = 1 - (RMSE/SD)^2 (equals out-of-sample R^2)."""
    y = np.asarray(y, float)
    e = y - np.asarray(y_pred, float)
    rmse = float(np.sqrt(np.mean(e ** 2)))
    sd = float(y.std())
    return dict(sd_y=sd, rmse=rmse, rmse_over_sd=rmse / sd, skill=1 - (rmse / sd) ** 2,
                verdict="useful" if rmse / sd < 0.5 else "marginal" if rmse / sd < 0.8 else "not better than the mean")
