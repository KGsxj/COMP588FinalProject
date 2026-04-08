import os
import time
import pandas as pd
import numpy as np
import arviz as az

from data import load_data, get_correlated_subset, get_subsampled_data
from models import fit_hmc, fit_advi_meanfield

os.makedirs("outputs/results", exist_ok=True)
os.makedirs("outputs/traces", exist_ok=True)


# The Mock Evaluation (Swap out when Person B is done)
def mock_compute_metrics(model, trace, X_test, y_test, elapsed_time):
    """
    Temporary stand-in for Person B's evaluation function.
    Returns dummy metrics so Person C can test the loop architecture.
    """
    return {
        "accuracy": np.round(np.random.uniform(0.7, 0.95), 3),
        "auc": np.round(np.random.uniform(0.7, 0.95), 3),
        "ece": np.round(np.random.uniform(0.01, 0.1), 3),
        "runtime_seconds": np.round(elapsed_time, 2)
    }

# Core Runner
def run_single_comparison(X_train, y_train, X_test, y_test, prior_sigma, exp_name, condition):
    """
    Runs both HMC and ADVI for a specific condition.
    Caches the traces to disk and returns the metrics.
    """
    results = []
    
    # HMC 
    print(f"\n[{exp_name} | {condition}] Running HMC...")
    trace_hmc, model_hmc, t_hmc = fit_hmc(X_train, y_train, prior_sigma=prior_sigma, draws=1000, tune=1000)
    
    # Save trace for Person B
    trace_hmc_path = f"outputs/traces/{exp_name.replace(' ', '_')}_{condition}_HMC.nc"
    trace_hmc.to_netcdf(trace_hmc_path)
    
    # Get metrics
    metrics_hmc = mock_compute_metrics(model_hmc, trace_hmc, X_test, y_test, t_hmc)
    metrics_hmc.update({"experiment": exp_name, "condition": condition, "method": "HMC", "trace_file": trace_hmc_path})
    results.append(metrics_hmc)
    
    # Mean-Field ADVI
    print(f"[{exp_name} | {condition}] Running ADVI...")
    approx, trace_advi, model_advi, t_advi = fit_advi_meanfield(X_train, y_train, prior_sigma=prior_sigma, n_iterations=30000)
    
    # Save trace for Person B
    trace_advi_path = f"outputs/traces/{exp_name.replace(' ', '_')}_{condition}_ADVI.nc"
    trace_advi.to_netcdf(trace_advi_path)
    
    # Get metrics
    metrics_advi = mock_compute_metrics(model_advi, trace_advi, X_test, y_test, t_advi)
    metrics_advi.update({"experiment": exp_name, "condition": condition, "method": "ADVI-MF", "trace_file": trace_advi_path})
    results.append(metrics_advi)
    
    return results

# The Three Regimes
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
    
    # 1.0 is omitted if you want to save time, as it overlaps with the prior=1.0 run above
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
    print("Traces saved to outputs/traces/ for Person B's plotting.")