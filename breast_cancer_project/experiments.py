"""
experiments.py — Orchestrates the three regime experiments.
"""

import os
import time
import pandas as pd
import numpy as np
import arviz as az

from data import load_data, get_correlated_subset, get_subsampled_data
from models import fit_hmc, fit_advi_meanfield, sample_posterior_predictive

from evaluation import summarise_run

# Ensure output directories exist
os.makedirs("outputs/results", exist_ok=True)
os.makedirs("outputs/traces", exist_ok=True)


# Core Runner
def run_single_comparison(X_train, y_train, X_test, y_test, prior_sigma, exp_name, condition):
    """
    Runs both HMC and ADVI for a specific condition.
    Caches the traces to disk and computes the actual evaluation metrics.
    """
    results = []
    
    # HMC (The Ground Truth Baseline)
    print(f"\n[{exp_name} | {condition}] Running HMC...")
    trace_hmc, model_hmc, t_hmc = fit_hmc(X_train, y_train, prior_sigma=prior_sigma, draws=1000, tune=1000)
    
    trace_hmc_path = f"outputs/traces/{exp_name.replace(' ', '_')}_{condition}_HMC.nc"
    trace_hmc.to_netcdf(trace_hmc_path)
    
    # Generate predictions using the HMC trace
    print(f"[{exp_name} | {condition}] Evaluating HMC...")
    _, p_mean_hmc = sample_posterior_predictive(model_hmc, trace_hmc, X_test)
    
    metrics_hmc = summarise_run(
        label=f"{exp_name} - {condition} (HMC)",
        y_true=y_test,
        p_mean=p_mean_hmc,
        elapsed=t_hmc,
        trace_ref=None,   # HMC doesn't need a Wasserstein reference because it is the reference
        trace_other=None
    )
    metrics_hmc.update({"experiment": exp_name, "condition": condition, "method": "HMC", "trace_file": trace_hmc_path})
    results.append(metrics_hmc)
    
    # Mean-Field ADVI
    print(f"[{exp_name} | {condition}] Running ADVI...")
    approx, trace_advi, model_advi, t_advi = fit_advi_meanfield(X_train, y_train, prior_sigma=prior_sigma, n_iterations=30000)
    
    trace_advi_path = f"outputs/traces/{exp_name.replace(' ', '_')}_{condition}_ADVI.nc"
    trace_advi.to_netcdf(trace_advi_path)
    
    # Generate predictions using the ADVI trace
    print(f"[{exp_name} | {condition}] Evaluating ADVI...")
    _, p_mean_advi = sample_posterior_predictive(model_advi, trace_advi, X_test)
    
    metrics_advi = summarise_run(
        label=f"{exp_name} - {condition} (ADVI)",
        y_true=y_test,
        p_mean=p_mean_advi,
        elapsed=t_advi,
        trace_ref=trace_hmc,   # Pass HMC as the baseline ground-truth
        trace_other=trace_advi # Pass ADVI 
    )
    metrics_advi.update({"experiment": exp_name, "condition": condition, "method": "ADVI-MF", "trace_file": trace_advi_path})
    results.append(metrics_advi)
    
    return results

def run_experiment_priors():
    print("\n" + "="*50)
    print("STARTING EXPERIMENT 1: PRIOR VARIANCE")
    print("="*50)
    X_train, X_test, y_train, y_test, _, _ = load_data()
    all_results = []
    
    for sigma in [0.1, 1.0, 10.0]:
        res = run_single_comparison(X_train, y_train, X_test, y_test, prior_sigma=sigma, exp_name="Prior", condition=f"sigma_{sigma}")
        all_results.extend(res)
        
    df = pd.DataFrame(all_results)
    df.to_csv("outputs/results/exp1_priors.csv", index=False)
    return df

def run_experiment_sample_size():
    print("\n" + "="*50)
    print("STARTING EXPERIMENT 2: SAMPLE SIZE")
    print("="*50)
    X_train, X_test, y_train, y_test, _, _ = load_data()
    all_results = []
    
    for frac in [0.25, 0.50, 0.75, 1.0]:
        X_sub, y_sub = get_subsampled_data(X_train, y_train, fraction=frac)
        res = run_single_comparison(X_sub, y_sub, X_test, y_test, prior_sigma=1.0, exp_name="Sample Size", condition=f"frac_{frac}")
        all_results.extend(res)
        
    df = pd.DataFrame(all_results)
    df.to_csv("outputs/results/exp2_samples.csv", index=False)
    return df

def run_experiment_correlation():
    print("\n" + "="*50)
    print("STARTING EXPERIMENT 3: FEATURE CORRELATION")
    print("="*50)
    X_train_full, X_test_full, y_train, y_test, feature_names, _ = load_data()
    all_results = []
    
    for level in ["low", "medium", "high", "all"]:
        X_train_sub, X_test_sub, _ = get_correlated_subset(X_train_full, X_test_full, feature_names, level=level)
        res = run_single_comparison(X_train_sub, y_train, X_test_sub, y_test, prior_sigma=1.0, exp_name="Correlation", condition=f"corr_{level}")
        all_results.extend(res)
        
    df = pd.DataFrame(all_results)
    df.to_csv("outputs/results/exp3_correlation.csv", index=False)
    return df

# Execution
if __name__ == "__main__":
    t_start = time.perf_counter()
    
    df1 = run_experiment_priors()
    df2 = run_experiment_sample_size()
    df3 = run_experiment_correlation()
    
    final_df = pd.concat([df1, df2, df3], ignore_index=True)
    final_df.to_csv("outputs/results/master_results.csv", index=False)
    
    t_end = time.perf_counter()
    print(f"\nAll experiments complete in {(t_end - t_start)/60:.2f} minutes.")
    print("Results saved to outputs/results/")