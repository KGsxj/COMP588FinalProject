"""
plots.py — All visualisations for the VI vs HMC comparison project.

Provides
--------
    plot_reliability_diagram(y_true, p_mean_dict, n_bins, title, save_path)
        Reliability diagram for one or more methods overlaid.

    plot_posterior_marginals(traces_dict, param_indices, feature_names, save_path)
        KDE overlay of posterior marginals (HMC ref vs VI vs HMC).

    plot_roc_curves(y_true, p_mean_dict, save_path)
        ROC curves for multiple methods on one axes.

    plot_metrics_table(results_df, save_path)
        Renders a DataFrame as a clean matplotlib table figure.

    plot_regime_results(results_df, x_col, metric_col, hue_col, title, save_path)
        Line plot of a metric vs a regime variable, one line per method.

    plot_variance_ratios(var_df, title, save_path)
        Bar chart of std(VI) / std(HMC ref) per parameter.

    plot_wasserstein_by_regime(results_df, x_col, title, save_path)
        Mean Wasserstein distance vs a regime variable (e.g. correlation level).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe in scripts and notebooks
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import roc_curve, auc

from evaluation import compute_reliability_data


# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------

METHOD_COLORS = {
    "HMC":          "#2196F3",   # blue
    "HMC (ref)":    "#0D47A1",   # dark blue
    "Mean-field VI":"#F44336",   # red
    "Full-rank VI": "#FF9800",   # orange
}

def _color(label: str) -> str:
    for key, col in METHOD_COLORS.items():
        if key.lower() in label.lower():
            return col
    return "#555555"


def _savefig(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved → {save_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Reliability diagram
# ---------------------------------------------------------------------------

def plot_reliability_diagram(
    y_true: np.ndarray,
    p_mean_dict: dict,          # { method_label : p_mean array }
    n_bins: int = 10,
    min_bin_count: int = 5,
    title: str = "Reliability Diagram",
    save_path: str = None,
):
    """
    Reliability diagram overlaying multiple methods.

    A well-calibrated model sits on the diagonal (y = x).
    Points below the diagonal → overconfident.
    Points above → underconfident.

    Bins with fewer than min_bin_count samples are suppressed to avoid
    spurious spikes from nearly-empty bins.  HMC (ref) is skipped when
    its predictions are identical to HMC to avoid an invisible duplicate line.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    # Perfect calibration reference line
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")

    # Detect labels whose predictions are identical to "HMC (ref)" and skip them
    ref_label = next((l for l in p_mean_dict if "hmc (ref)" in l.lower()), None)
    seen_arrays = {}

    # Style overrides so the two HMC variants are visually distinct
    linestyles = {}
    if ref_label:
        linestyles[ref_label] = {"ls": "--", "ms": 5}

    for label, p_mean in p_mean_dict.items():
        # Skip exact duplicates (e.g. HMC vs HMC ref when predictions match)
        arr_key = p_mean.tobytes()
        if arr_key in seen_arrays:
            print(f"  [reliability] skipping '{label}' — identical predictions to '{seen_arrays[arr_key]}'")
            continue
        seen_arrays[arr_key] = label

        bin_centers, bin_accs, bin_counts = compute_reliability_data(
            y_true, p_mean, n_bins=n_bins
        )
        # Suppress bins with too few samples
        mask = (~np.isnan(bin_accs)) & (bin_counts >= min_bin_count)
        style = linestyles.get(label, {"ls": "-", "ms": 6})
        ax.plot(
            bin_centers[mask], bin_accs[mask],
            color=_color(label), label=label, lw=2,
            marker="o", ms=style["ms"], linestyle=style["ls"],
        )

    ax.set_xlabel("Mean predicted probability", fontsize=12)
    ax.set_ylabel("Observed fraction of positives", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 2. Posterior marginal KDE overlay
# ---------------------------------------------------------------------------

def plot_posterior_marginals(
    traces_dict: dict,           # { method_label : az.InferenceData }
    param_indices: list = None,  # which beta indices to plot; None → [0,1,2]
    feature_names: list = None,
    title: str = "Posterior Marginals",
    save_path: str = None,
):
    """
    KDE of marginal posteriors for alpha and selected beta coefficients.

    Shows how VI's marginals compare to the HMC reference.
    Narrow VI distributions relative to HMC = variance underestimation.
    """
    from scipy.stats import gaussian_kde

    if param_indices is None:
        param_indices = [0, 1, 2]

    # Build list of (param_name, samples_dict)
    params_to_plot = ["alpha"] + [f"beta[{i}]" for i in param_indices]
    n_params = len(params_to_plot)

    fig, axes = plt.subplots(1, n_params, figsize=(4 * n_params, 4), sharey=False)
    if n_params == 1:
        axes = [axes]

    # Extract samples for all methods
    def extract(trace, name):
        post = trace.posterior
        if name == "alpha":
            return post["alpha"].values.reshape(-1)
        else:
            j = int(name.split("[")[1].rstrip("]"))
            return post["beta"].values.reshape(-1, post["beta"].shape[-1])[:, j]

    for ax, pname in zip(axes, params_to_plot):
        for label, trace in traces_dict.items():
            samples = extract(trace, pname)
            xs = np.linspace(samples.min() - 0.5, samples.max() + 0.5, 300)
            kde = gaussian_kde(samples)
            ax.plot(xs, kde(xs), color=_color(label), label=label, lw=2)

        # Axis label
        if pname == "alpha":
            ax.set_title("α (intercept)", fontsize=11)
        else:
            j = int(pname.split("[")[1].rstrip("]"))
            fname = feature_names[j] if feature_names and j < len(feature_names) else pname
            ax.set_title(fname, fontsize=9)

        ax.set_xlabel("Parameter value", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)

    axes[0].legend(fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 3. ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    y_true: np.ndarray,
    p_mean_dict: dict,
    title: str = "ROC Curves",
    zoom: bool = True,
    save_path: str = None,
):
    """ROC curves for multiple methods overlaid on one axes.

    When zoom=True (default) the axes are tightened to the region where the
    curves actually live (xlim 0–0.20, ylim 0.90–1.00), making near-perfect
    classifiers easy to compare.  Set zoom=False for the standard 0–1 view.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    for label, p_mean in p_mean_dict.items():
        fpr, tpr, _ = roc_curve(y_true, p_mean)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=_color(label), lw=2,
                label=f"{label}  (AUC = {roc_auc:.3f})")

    if zoom:
        ax.set_xlim(0, 0.20)
        ax.set_ylim(0.90, 1.00)
        # Reference diagonal clipped to the zoomed region
        ax.plot([0, 0.20], [0, 0.20], "k--", lw=1)
    else:
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 4. Metrics summary table
# ---------------------------------------------------------------------------

def plot_metrics_table(
    results_df: pd.DataFrame,
    title: str = "Summary Metrics",
    save_path: str = None,
):
    """
    Render a pandas DataFrame as a clean matplotlib table.

    Columns displayed: label, accuracy, roc_auc, brier_score,
                       log_pred_density, ece, elapsed_s
    and optionally mean_wasserstein, mean_variance_ratio if present.
    """
    display_cols = [c for c in [
        "label", "accuracy", "roc_auc", "brier_score",
        "log_pred_density", "ece", "elapsed_s",
        "mean_wasserstein", "mean_variance_ratio",
    ] if c in results_df.columns]

    df = results_df[display_cols].copy()

    fig_w = max(8, len(display_cols) * 1.5)
    fig_h = max(2, len(df) * 0.5 + 1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    col_labels = [c.replace("_", "\n") for c in display_cols]
    cell_text  = df.astype(str).values.tolist()

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.6)

    # Header row styling
    for j in range(len(display_cols)):
        tbl[(0, j)].set_facecolor("#1565C0")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    ax.set_title(title, fontsize=13, pad=12)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 5. Regime line plot (generic)
# ---------------------------------------------------------------------------

def plot_regime_results(
    results_df: pd.DataFrame,
    x_col: str,
    metric_col: str,
    hue_col: str = "method",
    title: str = "",
    ylabel: str = None,
    save_path: str = None,
):
    """
    Line plot of metric_col vs x_col, one line per unique value of hue_col.

    Useful for visualising how ECE, Wasserstein, etc. change across
    prior_sigma / sample_fraction / correlation_level regimes.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for hue_val, grp in results_df.groupby(hue_col):
        grp_sorted = grp.sort_values(x_col)
        ax.plot(
            grp_sorted[x_col], grp_sorted[metric_col],
            "o-", color=_color(str(hue_val)), label=str(hue_val), lw=2, ms=6,
        )

    ax.set_xlabel(x_col.replace("_", " ").title(), fontsize=12)
    ax.set_ylabel(ylabel or metric_col.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 6. Variance ratio bar chart
# ---------------------------------------------------------------------------

def plot_variance_ratios(
    var_df: pd.DataFrame,
    title: str = "Posterior Variance Ratio (method / reference)",
    max_params: int = 15,
    save_path: str = None,
):
    """
    Bar chart of std_other / std_ref per parameter.

    A ratio < 1 means the evaluated method underestimates posterior variance
    relative to the long HMC reference — the classic VI failure mode.

    var_df is the output of evaluation.compare_posterior_variances().
    """
    df = var_df.dropna(subset=["ratio"]).head(max_params)

    fig, ax = plt.subplots(figsize=(max(6, len(df) * 0.5), 4))
    colors = ["#F44336" if r < 1 else "#4CAF50" for r in df["ratio"]]
    ax.bar(range(len(df)), df["ratio"], color=colors, edgecolor="white")
    ax.axhline(1.0, color="black", lw=1.2, linestyle="--", label="ratio = 1 (matches ref)")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["parameter"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("std(method) / std(reference)", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 7. Wasserstein by regime
# ---------------------------------------------------------------------------

def plot_wasserstein_by_regime(
    results_df: pd.DataFrame,
    x_col: str,
    hue_col: str = "method",
    title: str = "Mean Wasserstein Distance vs Reference",
    save_path: str = None,
):
    """
    Convenience wrapper around plot_regime_results for the Wasserstein metric.
    """
    return plot_regime_results(
        results_df,
        x_col=x_col,
        metric_col="mean_wasserstein",
        hue_col=hue_col,
        title=title,
        ylabel="Mean Wasserstein distance",
        save_path=save_path,
    )
