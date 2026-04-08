"""
data.py — Data loading, preprocessing, and regime variant generation.

Provides:
    load_data()              — full dataset, standardized, train/test split
    get_correlated_subset()  — select features by correlation level
    get_subsampled_data()    — reduce training set size (for sample-size regime)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------------

def load_data(test_size=0.2, random_state=42):
    """
    Load the Breast Cancer Wisconsin dataset, standardize features,
    and return a train/test split.

    Returns
    -------
    X_train, X_test : np.ndarray  shape (n_train, 30), (n_test, 30)
    y_train, y_test : np.ndarray  shape (n_train,),  (n_test,)
        Labels: 1 = malignant, 0 = benign  (sklearn default is reversed —
        we flip so that 1 = the "positive" / event class throughout)
    feature_names   : list[str]
    scaler          : fitted StandardScaler (keep for inverse-transforming)
    """
    raw = load_breast_cancer()
    X = raw.data.astype(np.float64)
    # sklearn encodes malignant=0, benign=1  →  flip to the clinical convention
    y = (1 - raw.target).astype(np.float64)
    feature_names = list(raw.feature_names)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)

    return X_train, X_test, y_train, y_test, feature_names, scaler


# ---------------------------------------------------------------------------
# Regime helpers
# ---------------------------------------------------------------------------

def get_correlated_subset(X_train, X_test, feature_names, level="high"):
    """
    Return a feature subset grouped by inter-feature correlation level.

    The Wisconsin dataset has three groups of 10 features each
    (mean, SE, worst) that are highly correlated within groups.
    We expose three "regimes":

        level="high"   — only the 10 *worst* features (strongest within-group
                          correlation, ~0.9+ pairwise)
        level="medium" — 10 mean features  (~0.6–0.8 pairwise)
        level="low"    — mix of SE features  (lower pairwise correlation)
        level="all"    — all 30 features (default full model)

    Returns
    -------
    X_train_sub, X_test_sub : np.ndarray
    selected_names          : list[str]
    """
    mean_idx  = list(range(0, 10))   # mean features
    se_idx    = list(range(10, 20))  # standard-error features
    worst_idx = list(range(20, 30))  # worst features

    mapping = {
        "high":   worst_idx,
        "medium": mean_idx,
        "low":    se_idx,
        "all":    list(range(30)),
    }

    if level not in mapping:
        raise ValueError(f"level must be one of {list(mapping)}; got {level!r}")

    idx = mapping[level]
    selected_names = [feature_names[i] for i in idx]
    return X_train[:, idx], X_test[:, idx], selected_names


def get_subsampled_data(X_train, y_train, fraction=1.0, random_state=42):
    """
    Return a random subsample of the training set.

    Parameters
    ----------
    fraction : float in (0, 1]
        Proportion of training data to keep.
        E.g. fraction=0.25 → 25 % of training rows.

    Returns
    -------
    X_sub, y_sub : np.ndarray
    """
    if fraction <= 0 or fraction > 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1.0:
        return X_train, y_train

    rng = np.random.default_rng(random_state)
    n = X_train.shape[0]
    n_keep = max(1, int(np.round(fraction * n)))
    idx = rng.choice(n, size=n_keep, replace=False)
    return X_train[idx], y_train[idx]


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_names, scaler = load_data()
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"Class balance (train): {y_train.mean():.2%} malignant")

    for lvl in ("high", "medium", "low", "all"):
        Xs, _, names = get_correlated_subset(X_train, X_test, feature_names, level=lvl)
        print(f"  Correlation regime '{lvl}': {Xs.shape[1]} features")

    for frac in (0.25, 0.5, 0.75, 1.0):
        Xs, ys = get_subsampled_data(X_train, y_train, fraction=frac)
        print(f"  Subsample {frac:.0%}: n_train={len(ys)}")
