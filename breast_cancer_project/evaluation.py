"""
evaluation.py — Metrics and posterior fidelity measures.

Provides
--------
    compute_predictive_metrics(y_true, p_mean)
        → accuracy, ROC-AUC, Brier score, log predictive density

    compute_ece(y_true, p_mean, n_bins)
        → Expected Calibration Error (scalar)

    compute_reliability_data(y_true, p_mean, n_bins)
        → bin_centers, bin_accs, bin_counts  (for plotting)

    compare_posterior_variances(trace_ref, trace_other)
        → DataFrame comparing marginal std of alpha and each beta

    compute_wasserstein_distances(trace_ref, trace_other)
        → dict mapping parameter name → 1-D Wasserstein distance vs reference

    summarise_run(label, y_true, p_mean, elapsed, trace_ref, trace_other)
        → dict of all metrics in one call (convenient for regime loops)
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ---------------------------------------------------------------------------
# Predictive metrics
# ---------------------------------------------------------------------------

def compute_predictive_metrics(y_true: np.ndarray, p_mean: np.ndarray) -> dict:
    """
    Compute standard classification / probabilistic metrics.

    Parameters
    ----------
    y_true  : (n,) binary ground-truth labels
    p_mean  : (n,) posterior mean predicted probabilities P(y=1|x, data)

    Returns
    -------
    dict with keys: accuracy, roc_auc, brier_score, log_pred_density
    """
    y_pred = (p_mean >= 0.5).astype(int)

    # log_loss returns mean negative log-likelihood; negate for log pred density
    lpd = -log_loss(y_true, p_mean)

    return {
        "accuracy":         accuracy_score(y_true, y_pred),
        "roc_auc":          roc_auc_score(y_true, p_mean),
        "brier_score":      brier_score_loss(y_true, p_mean),
        "log_pred_density": lpd,
    }


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def compute_reliability_data(
    y_true: np.ndarray,
    p_mean: np.ndarray,
    n_bins: int = 10,
) -> tuple:
    """
    Bin predictions and compute observed accuracy per bin.

    Returns
    -------
    bin_centers : (n_bins,)  midpoint of each probability bin
    bin_accs    : (n_bins,)  observed fraction positive in each bin
                             (nan for empty bins)
    bin_counts  : (n_bins,)  number of samples in each bin
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_accs    = np.full(n_bins, np.nan)
    bin_counts  = np.zeros(n_bins, dtype=int)

    indices = np.digitize(p_mean, bins) - 1
    indices = np.clip(indices, 0, n_bins - 1)

    for b in range(n_bins):
        mask = indices == b
        bin_counts[b] = mask.sum()
        if bin_counts[b] > 0:
            bin_accs[b] = y_true[mask].mean()

    return bin_centers, bin_accs, bin_counts


def compute_ece(
    y_true: np.ndarray,
    p_mean: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error — weighted mean absolute deviation
    between predicted confidence and observed accuracy across bins.

    Lower is better; 0.0 = perfect calibration.
    """
    bin_centers, bin_accs, bin_counts = compute_reliability_data(
        y_true, p_mean, n_bins=n_bins
    )
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        if bin_counts[b] > 0:
            # predicted confidence = midpoint of the bin
            conf = bin_centers[b]
            acc  = bin_accs[b]
            ece += (bin_counts[b] / n) * abs(acc - conf)
    return float(ece)


# ---------------------------------------------------------------------------
# Posterior fidelity
# ---------------------------------------------------------------------------

def _extract_samples(trace) -> dict:
    """
    Pull flat (n_samples,) arrays for alpha and each beta from an ArviZ
    InferenceData object.  Works for both HMC and ADVI traces.
    """
    posterior = trace.posterior
    # Stack chains × draws into a single axis
    alpha_samples = posterior["alpha"].values.reshape(-1)          # (S,)
    beta_samples  = posterior["beta"].values.reshape(-1, posterior["beta"].shape[-1])  # (S, p)

    params = {"alpha": alpha_samples}
    for j in range(beta_samples.shape[1]):
        params[f"beta[{j}]"] = beta_samples[:, j]
    return params


def compare_posterior_variances(trace_ref, trace_other) -> pd.DataFrame:
    """
    Compare marginal standard deviations between a reference trace and
    another trace (VI or short HMC).

    Returns
    -------
    DataFrame with columns: parameter, std_ref, std_other, ratio
        ratio = std_other / std_ref   (<1 means the other method underestimates
        variance relative to the reference)
    """
    ref_params   = _extract_samples(trace_ref)
    other_params = _extract_samples(trace_other)

    rows = []
    for name in ref_params:
        std_ref   = float(np.std(ref_params[name]))
        std_other = float(np.std(other_params.get(name, [np.nan])))
        rows.append({
            "parameter": name,
            "std_ref":   std_ref,
            "std_other": std_other,
            "ratio":     std_other / std_ref if std_ref > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def compute_wasserstein_distances(trace_ref, trace_other) -> dict:
    """
    Compute the 1-D Wasserstein distance between the reference posterior
    and another posterior for each parameter (alpha, beta[0], ...).

    Returns
    -------
    dict  { parameter_name : wasserstein_distance (float) }
    """
    ref_params   = _extract_samples(trace_ref)
    other_params = _extract_samples(trace_other)

    distances = {}
    for name in ref_params:
        if name in other_params:
            distances[name] = float(
                wasserstein_distance(ref_params[name], other_params[name])
            )
    return distances


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def summarise_run(
    label: str,
    y_true: np.ndarray,
    p_mean: np.ndarray,
    elapsed: float,
    trace_ref=None,
    trace_other=None,
    n_bins: int = 10,
) -> dict:
    """
    Compute all metrics for one experimental run and return as a flat dict.

    Parameters
    ----------
    label       : human-readable name, e.g. "HMC | prior_sigma=1 | full data"
    y_true      : ground-truth labels
    p_mean      : posterior mean predicted probabilities
    elapsed     : wall-clock seconds taken by the fitting call
    trace_ref   : reference HMC trace (az.InferenceData); optional
    trace_other : trace being evaluated (az.InferenceData); optional
    n_bins      : number of calibration bins

    Returns
    -------
    dict — suitable for appending to a results list then converting to DataFrame
    """
    metrics = compute_predictive_metrics(y_true, p_mean)
    ece     = compute_ece(y_true, p_mean, n_bins=n_bins)

    result = {
        "label":            label,
        "elapsed_s":        round(elapsed, 2),
        "accuracy":         round(metrics["accuracy"],         4),
        "roc_auc":          round(metrics["roc_auc"],          4),
        "brier_score":      round(metrics["brier_score"],      4),
        "log_pred_density": round(metrics["log_pred_density"], 4),
        "ece":              round(ece,                         4),
    }

    # Posterior fidelity (only if both traces supplied)
    if trace_ref is not None and trace_other is not None:
        wass = compute_wasserstein_distances(trace_ref, trace_other)
        result["mean_wasserstein"] = round(float(np.mean(list(wass.values()))), 4)
        var_df = compare_posterior_variances(trace_ref, trace_other)
        result["mean_variance_ratio"] = round(float(var_df["ratio"].mean()), 4)

    return result
