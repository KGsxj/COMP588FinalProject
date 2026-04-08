"""
models.py — Bayesian logistic regression model and fitting functions.

Model
-----
    y_i ~ Bernoulli(sigmoid(X_i @ beta + alpha))
    beta_j ~ Normal(0, prior_sigma)   for j = 1 ... p
    alpha   ~ Normal(0, prior_sigma)

Provides
--------
    fit_hmc()           — standard NUTS run (inference)
    fit_hmc_reference() — long NUTS run used as ground-truth posterior
    fit_advi_meanfield()— mean-field ADVI
    fit_advi_fullrank() — full-rank ADVI
    sample_posterior_predictive() — draw y_pred for a fitted model/trace
"""

import time
import numpy as np
import pymc as pm
import arviz as az


# ---------------------------------------------------------------------------
# Internal: build the PyMC model
# ---------------------------------------------------------------------------

def _build_model(X, y, prior_sigma=1.0):
    """
    Return a PyMC model for Bayesian logistic regression.

    Parameters
    ----------
    X           : np.ndarray  (n, p)  — standardized design matrix
    y           : np.ndarray  (n,)    — binary labels (0/1)
    prior_sigma : float               — std of Normal prior on all weights

    Returns
    -------
    pm.Model
    """
    n, p = X.shape
    with pm.Model() as model:
        # Data containers — makes it easy to swap in new X/y for predictions
        X_data = pm.Data("X", X)
        y_data = pm.Data("y", y)

        # Priors
        alpha = pm.Normal("alpha", mu=0.0, sigma=prior_sigma)
        beta  = pm.Normal("beta",  mu=0.0, sigma=prior_sigma, shape=p)

        # Likelihood
        logit_p = alpha + pm.math.dot(X_data, beta)
        pm.Bernoulli("obs", logit_p=logit_p, observed=y_data)

    return model


# ---------------------------------------------------------------------------
# Fitting functions
# ---------------------------------------------------------------------------

def fit_hmc(X, y, prior_sigma=1.0, draws=1000, tune=1000,
            chains=4, target_accept=0.9, random_seed=42):
    """
    Fit the model with NUTS (No-U-Turn Sampler).

    Returns
    -------
    trace   : az.InferenceData
    model   : pm.Model  (kept so callers can do posterior predictive later)
    elapsed : float     wall-clock seconds
    """
    model = _build_model(X, y, prior_sigma=prior_sigma)
    t0 = time.perf_counter()
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=True,
            return_inferencedata=True,
        )
    elapsed = time.perf_counter() - t0
    return trace, model, elapsed


def fit_hmc_reference(X, y, prior_sigma=1.0, draws=4000, tune=2000,
                      chains=4, target_accept=0.95, random_seed=0):
    """
    Long NUTS run intended as the reference / ground-truth posterior.

    Uses more draws and a tighter target_accept than fit_hmc().
    After sampling, prints R-hat and ESS diagnostics so you can verify
    convergence before treating this as ground truth.

    Returns
    -------
    trace   : az.InferenceData
    model   : pm.Model
    elapsed : float
    """
    model = _build_model(X, y, prior_sigma=prior_sigma)
    t0 = time.perf_counter()
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=True,
            return_inferencedata=True,
        )
    elapsed = time.perf_counter() - t0

    # Convergence diagnostics
    summary = az.summary(trace, var_names=["alpha", "beta"], round_to=3)
    max_rhat = summary["r_hat"].max()
    min_ess  = summary["ess_bulk"].min()
    print(f"[reference HMC] max R-hat: {max_rhat:.3f}  |  min ESS: {min_ess:.0f}")
    if max_rhat > 1.01:
        print("  WARNING: R-hat > 1.01 — reference posterior may not be reliable.")

    return trace, model, elapsed


def fit_advi_meanfield(X, y, prior_sigma=1.0, n_iterations=30_000,
                       random_seed=42):
    """
    Fit the model with mean-field ADVI.

    Returns
    -------
    approx  : pm.MeanField approximation object
    trace   : az.InferenceData  (10 000 samples drawn from the approximation)
    model   : pm.Model
    elapsed : float
    """
    model = _build_model(X, y, prior_sigma=prior_sigma)
    t0 = time.perf_counter()
    with model:
        approx = pm.fit(
            n=n_iterations,
            method="advi",
            random_seed=random_seed,
            progressbar=True,
        )
        trace = approx.sample(10_000, random_seed=random_seed)
    elapsed = time.perf_counter() - t0
    return approx, trace, model, elapsed


def fit_advi_fullrank(X, y, prior_sigma=1.0, n_iterations=30_000,
                      random_seed=42):
    """
    Fit the model with full-rank ADVI (captures posterior correlations).

    Note: full-rank ADVI scales as O(p^2) in memory and is substantially
    slower than mean-field ADVI. For p=30 this is still very manageable.

    Returns
    -------
    approx  : pm.FullRankADVI approximation object
    trace   : az.InferenceData  (10 000 samples)
    model   : pm.Model
    elapsed : float
    """
    model = _build_model(X, y, prior_sigma=prior_sigma)
    t0 = time.perf_counter()
    with model:
        approx = pm.fit(
            n=n_iterations,
            method="fullrank_advi",
            random_seed=random_seed,
            progressbar=True,
        )
        trace = approx.sample(10_000, random_seed=random_seed)
    elapsed = time.perf_counter() - t0
    return approx, trace, model, elapsed


# ---------------------------------------------------------------------------
# Posterior predictive helper
# ---------------------------------------------------------------------------

def sample_posterior_predictive(model, trace, X_new):
    """
    Draw posterior predictive samples for new inputs X_new.

    Parameters
    ----------
    model   : pm.Model   — the model used during fitting
    trace   : az.InferenceData
    X_new   : np.ndarray  (n_new, p)

    Returns
    -------
    ppc     : az.InferenceData containing 'obs' predictions
    p_mean  : np.ndarray (n_new,)  — posterior mean predicted probability
    """
    with model:
        pm.set_data({"X": X_new, "y": np.zeros(len(X_new))})
        ppc = pm.sample_posterior_predictive(trace, progressbar=False)

    # Average over chains × draws to get P(y=1 | x, data)
    obs_samples = ppc.posterior_predictive["obs"].values  # (chains, draws, n_new)
    p_mean = obs_samples.reshape(-1, len(X_new)).mean(axis=0)
    return ppc, p_mean


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data import load_data

    X_train, X_test, y_train, y_test, feature_names, _ = load_data()

    print("=== Mean-field ADVI (quick smoke test) ===")
    approx, trace_vi, model_vi, t_vi = fit_advi_meanfield(
        X_train, y_train, n_iterations=5_000
    )
    print(f"  ADVI done in {t_vi:.1f}s")
    print(az.summary(trace_vi, var_names=["alpha"], round_to=3))

    print("\n=== HMC (short run) ===")
    trace_hmc, model_hmc, t_hmc = fit_hmc(
        X_train, y_train, draws=200, tune=200, chains=2
    )
    print(f"  HMC done in {t_hmc:.1f}s")
    print(az.summary(trace_hmc, var_names=["alpha"], round_to=3))
