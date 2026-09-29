"""
Publication-quality univariate distribution comparison plots (original vs synthetic).

Mirrors the original/synthetic overlay style used in mostlyai-qa HTML reports
(KDE for numeric columns, side-by-side bars for categorical columns), but rendered
with matplotlib so you have full control over colors, fonts, and layout for a
figure in an academic paper.

Usage:
    from plot_univariate_comparison import plot_univariate_comparison

    fig, axes = plot_univariate_comparison(
        trn=train_df,
        syn=syn_df,
        columns=["age", "bmi", "diagnosis_code", "sex"],
        colors={"original": "#4C4C4C", "synthetic": "#3366CC"},
        ncols=2,
        save_path="fig_univariate_comparison.pdf",
    )
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from matplotlib.colors import LinearSegmentedColormap

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

from utility.tstr_trtr_benchmark import compare_pca


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _plot_numeric(ax, ori: pd.Series, syn: pd.Series, colors: dict, fill_alpha: float) -> None:
    ori = pd.to_numeric(ori, errors="coerce").dropna().astype(float)
    syn = pd.to_numeric(syn, errors="coerce").dropna().astype(float)

    if len(ori) < 2 or len(syn) < 2:
        ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", fontsize=7, transform=ax.transAxes)
        return

    lo = min(ori.min(), syn.min())
    hi = max(ori.max(), syn.max())
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    xs = np.linspace(lo, hi, 400)

    kde_ori = gaussian_kde(ori)(xs)
    kde_syn = gaussian_kde(syn)(xs)

    ax.plot(xs, kde_ori, color=colors["original"], lw=1.6, zorder=3)
    ax.fill_between(xs, kde_ori, alpha=fill_alpha, color=colors["original"], zorder=1)
    ax.plot(xs, kde_syn, color=colors["synthetic"], lw=1.6, zorder=3)
    ax.fill_between(xs, kde_syn, alpha=fill_alpha, color=colors["synthetic"], zorder=2)
    ax.set_yticks([])


def _plot_categorical(ax, ori: pd.Series, syn: pd.Series, colors: dict, max_categories: int) -> None:
    ori_pct = ori.value_counts(normalize=True, dropna=False)
    syn_pct = syn.value_counts(normalize=True, dropna=False)

    cats = ori_pct.sort_values(ascending=False).index[:max_categories]
    ori_vals = ori_pct.reindex(cats, fill_value=0.0)
    syn_vals = syn_pct.reindex(cats, fill_value=0.0)

    x = np.arange(len(cats))
    width = 0.38
    ax.bar(x - width / 2, ori_vals.values, width=width, color=colors["original"])
    ax.bar(x + width / 2, syn_vals.values, width=width, color=colors["synthetic"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in cats], rotation=45, ha="right", fontsize=7)
    ax.set_yticks([])


def plot_univariate_comparison(
    trn: pd.DataFrame,
    syn: pd.DataFrame,
    columns: list[str],
    colors: dict | None = None,
    ncols: int = 3,
    figsize_per_panel: tuple[float, float] = (3.0, 2.2),
    fill_alpha: float = 0.18,
    max_categories: int = 10,
    font_family: str = "serif",
    save_path: str | None = None,
    dpi: int = 300,
):
    """
    Parameters
    ----------
    trn, syn : DataFrames containing the original (training) and synthetic data.
    columns  : list of column names to plot, in order.
    colors   : dict with keys "original" and "synthetic" (hex or named colors).
               Defaults to grey / blue.
    ncols    : number of subplot columns; rows are computed automatically.
    save_path: if given, saves the figure (format inferred from extension,
               e.g. .pdf, .svg, .png).
    """
    colors = colors or {"original": "#4C4C4C", "synthetic": "#3366CC"}

    plt.rcParams["font.family"] = font_family

    n = len(columns)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )

    for i, col in enumerate(columns):
        r, c = divmod(i, ncols)
        ax = axes[r][c]

        if col not in trn.columns or col not in syn.columns:
            ax.axis("off")
            continue

        if _is_numeric(trn[col]) and _is_numeric(syn[col]):
            _plot_numeric(ax, trn[col], syn[col], colors, fill_alpha)
        else:
            _plot_categorical(ax, trn[col].astype(str), syn[col].astype(str), colors, max_categories)

        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # hide any unused panels
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].axis("off")

    legend_handles = [
        Line2D([0], [0], color=colors["original"], lw=2.5, label="Original"),
        Line2D([0], [0], color=colors["synthetic"], lw=2.5, label="Synthetic"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig, axes


def _is_numeric_column(series: pd.Series, coercion_threshold: float = 0.98) -> bool:
    """
    Same coercion-aware numeric check used for the univariate plots: trusts an
    already-numeric dtype, excludes deliberately-categorical dtypes, and for
    object/string columns checks whether the values themselves coerce cleanly
    to numeric (so numeric-looking strings aren't silently dropped).
    """
    if pd.api.types.is_numeric_dtype(series):
        return True
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return False
        coerced = pd.to_numeric(non_null, errors="coerce")
        return coerced.notna().mean() >= coercion_threshold
    return False


def get_common_numeric_vars(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    exclude: list[str] | None = None,
) -> list[str]:
    """
    Auto-detects all columns that are numeric (by content, not just dtype) in
    BOTH df_real and df_synth, instead of relying on a fixed predictor list.
    Use this when you want "every available shared numeric variable" rather
    than a curated NUMERIC_PREDICTORS list.
    """
    exclude = set(exclude or [])
    real_numeric = {c for c in df_real.columns if _is_numeric_column(df_real[c])}
    synth_numeric = {c for c in df_synth.columns if _is_numeric_column(df_synth[c])}
    return sorted((real_numeric & synth_numeric) - exclude)
 

def select_vars_by_missingness(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    candidate_vars: list[str],
    min_rows: int = 150,
    verbose: bool = True,
) -> list[str]:
    """
    Greedy backward elimination: starting from all `candidate_vars`, repeatedly
    drops the single variable with the highest missingness (max of its NaN rate
    in df_real and df_synth) until BOTH df_real[selected].dropna() and
    df_synth[selected].dropna() have at least `min_rows` complete-case rows,
    or no variables remain.
 
    This exists because dropna() across many variables compounds fast: with 180
    columns each independently ~3% missing, requiring all of them non-null
    typically leaves under 1% of rows. Dropping the worst few offenders usually
    recovers the vast majority of rows while keeping almost all variables.
 
    Returns the retained variable list (order preserved from candidate_vars).
    """
    remaining = list(candidate_vars)
 
    missing_frac = {
        v: max(df_real[v].isna().mean(), df_synth[v].isna().mean())
        for v in remaining
    }
 
    def n_complete_rows(vars_subset: list[str]) -> tuple[int, int]:
        if not vars_subset:
            return 0, 0
        return len(df_real[vars_subset].dropna()), len(df_synth[vars_subset].dropna())
 
    removed = []
    n_real, n_synth = n_complete_rows(remaining)
    while remaining and min(n_real, n_synth) < min_rows:
        worst = max(remaining, key=lambda v: missing_frac[v])
        remaining.remove(worst)
        removed.append((worst, missing_frac[worst]))
        n_real, n_synth = n_complete_rows(remaining)
 
    if verbose:
        print(f"[select_vars_by_missingness] removed {len(removed)}/{len(candidate_vars)} variable(s) "
              f"for missingness (worst first):")
        preview = removed[:8]
        for v, frac in preview:
            print(f"    {v}: {frac:.1%} missing")
        if len(removed) > len(preview):
            print(f"    ... and {len(removed) - len(preview)} more "
                  f"(down to {removed[-1][1]:.1%} missing)")
        print(f"[select_vars_by_missingness] retained {len(remaining)} variables "
              f"-> {n_real} real / {n_synth} synth complete-case rows")
 
    if min(n_real, n_synth) < min_rows and remaining:
        print(f"[select_vars_by_missingness] WARNING: could not reach min_rows={min_rows} "
              f"even after dropping all removable variables (best: {min(n_real, n_synth)} rows). "
              "Consider lowering min_rows or investigating why missingness is so widespread.")
 
    return remaining


def get_aligned_pca_scores(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    variables=None,
    n_components: int = 2,
    random_state: int = 0,
    exclude: list[str] | None = None,
):
    """
    Fits PCA independently on real and synthetic data (mirrors compare_pca), then
    reorders + sign-corrects the synthetic components to align with the real ones
    via Hungarian assignment on |cosine similarity|, and returns the *projected
    scores* (not just the components) in that aligned basis.
 
    If `variables` is None, auto-detects all common numeric variables between
    df_real and df_synth (see get_common_numeric_vars) instead of requiring a
    fixed predictor list.
 
    Returns
    -------
    scores_real   : (n_real, n_components) array, real data in real's own PC basis
    scores_synth  : (n_synth, n_components) array, synth data reordered/sign-flipped
                    to align with real's PC basis (so column 0 = "matches real PC1", etc.)
    pca_real, pca_synth : fitted PCA objects (for explained variance, etc.)
    row_ind, col_ind    : the Hungarian assignment (real_PC_idx -> synth_PC_idx)
    common_vars   : the actual list of variables used (useful to inspect/report)
    """
    if variables is None:
        common_vars = get_common_numeric_vars(df_real, df_synth, exclude=exclude)
    else:
        common_vars = [v for v in variables if v in df_real.columns and v in df_synth.columns]
 
    if len(common_vars) < 2:
        raise ValueError(
            f"Only {len(common_vars)} common numeric variable(s) found ({common_vars}) — "
            "need at least 2 for a PC1 vs PC2 plot. Check column naming/dtype mismatches "
            "between df_real and df_synth."
        )
 
    real_complete = df_real[common_vars].dropna()
    synth_complete = df_synth[common_vars].dropna()
 
    n_components = min(n_components, len(common_vars))
    Xr = StandardScaler().fit_transform(real_complete)
    Xs = StandardScaler().fit_transform(synth_complete)
 
    pca_real = PCA(n_components=n_components, random_state=random_state).fit(Xr)
    pca_synth = PCA(n_components=n_components, random_state=random_state).fit(Xs)
 
    cos_sim = pca_real.components_ @ pca_synth.components_.T
    abs_sim = np.abs(cos_sim)
    row_ind, col_ind = linear_sum_assignment(-abs_sim)
 
    # row_ind comes out sorted ascending already (0..k-1) from linear_sum_assignment
    # when cost matrix is square, but sort explicitly to be safe
    order = np.argsort(row_ind)
    row_ind = row_ind[order]
    col_ind = col_ind[order]
 
    signs = np.sign(cos_sim[row_ind, col_ind])
    signs[signs == 0] = 1.0
 
    scores_real = pca_real.transform(Xr)
    scores_synth_raw = pca_synth.transform(Xs)
    # reorder synth's columns to real's PC order, and flip sign to match
    scores_synth = scores_synth_raw[:, col_ind] * signs
 
    return scores_real, scores_synth, pca_real, pca_synth, row_ind, col_ind, common_vars


def _single_hue_cmap(color: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("_single_hue", ["white", color])


def _plot_2d_kde(ax, x: np.ndarray, y: np.ndarray, color: str, xlim, ylim, levels: int = 8, grid_n: int = 150):
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)
    xx, yy = np.mgrid[xlim[0]:xlim[1]:grid_n * 1j, ylim[0]:ylim[1]:grid_n * 1j]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    zz = np.reshape(kde(positions), xx.shape)

    ax.contourf(xx, yy, zz, levels=levels, cmap=_single_hue_cmap(color))
    ax.contour(xx, yy, zz, levels=levels, colors=color, linewidths=0.4, alpha=0.5)
    ax.scatter(x, y, s=3, color=color, alpha=0.15, linewidths=0)


def plot_pca_kde(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    variables=None,
    exclude: list[str] | None = None,
    colors: dict | None = None,
    figsize=(8.0, 4.0),
    save_path: str | None = None,
    dpi: int = 300,
    random_state: int = 0,
):
    """
    Plots real vs synthetic data projected onto their (aligned) PC1/PC2, each as a
    2D KDE density plot, side by side, with a shared axis scale for a fair
    visual comparison.
 
    If `variables` is None (default), auto-detects ALL common numeric variables
    between df_real and df_synth (via get_common_numeric_vars) rather than
    requiring a curated predictor list. Use `exclude` to drop specific columns
    (e.g. ID columns) from that auto-detection.
    """
    colors = colors or {"original": "#4C4C4C", "synthetic": "#3366CC"}
 
    scores_real, scores_synth, pca_real, pca_synth, row_ind, col_ind, common_vars = get_aligned_pca_scores(
        df_real, df_synth, variables=variables, n_components=2, random_state=random_state, exclude=exclude,
    )
    print(f"[plot_pca_kde] using {len(common_vars)} common numeric variables: {common_vars}")
 
    pc1_r, pc2_r = scores_real[:, 0], scores_real[:, 1]
    pc1_s, pc2_s = scores_synth[:, 0], scores_synth[:, 1]
 
    pad_x = 0.1 * max(np.ptp(pc1_r), np.ptp(pc1_s))
    pad_y = 0.1 * max(np.ptp(pc2_r), np.ptp(pc2_s))
    xlim = (min(pc1_r.min(), pc1_s.min()) - pad_x, max(pc1_r.max(), pc1_s.max()) + pad_x)
    ylim = (min(pc2_r.min(), pc2_s.min()) - pad_y, max(pc2_r.max(), pc2_s.max()) + pad_y)
 
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
 
    _plot_2d_kde(axes[0], pc1_r, pc2_r, colors["original"], xlim, ylim)
    axes[0].set_title("Original", fontsize=10)
 
    _plot_2d_kde(axes[1], pc1_s, pc2_s, colors["synthetic"], xlim, ylim)
    # synth's PC1/PC2 here are the *matched* components (via row_ind/col_ind), which
    # may not be synth's own natural PC1/PC2 order — label transparently
    synth_pc1_label = col_ind[0] + 1
    synth_pc2_label = col_ind[1] + 1
    axes[1].set_title(f"Synthetic (matched: PC{synth_pc1_label}/PC{synth_pc2_label})", fontsize=10)
 
    axes[0].set_xlabel(f"PC1 ({pca_real.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=8)
    axes[1].set_xlabel(f"PC1-matched ({pca_synth.explained_variance_ratio_[col_ind[0]]*100:.1f}% var)", fontsize=8)
    axes[0].set_ylabel(f"PC2 ({pca_real.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=8)
 
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7)
 
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
 
    return fig, axes


if __name__ == "__main__":
    trn = pd.read_csv("data/BP_processed_lou.csv")
    trn = trn[1:].astype(np.float64)  # drop first row with type info
    syn = pd.read_csv("exp_lou/diffusion/synthetic_data_full.csv")

    # fig, axes = plot_univariate_comparison(
    #     trn=trn,   # your original/training df
    #     syn=syn,     # your synthetic df
    #     columns=["mars_", "altman_", "csm_", "qt", "mathys_", "ymrs_", "fast_", "bmi", "psqi_", "sex", "edulevel", "somat_all"],  # any subset, in any order
    #     colors={"original": "#4C4C4C", "synthetic": "#3366CC"},  # pick your own hexes
    #     ncols=3,
    #     save_path="exp_lou/fig_univariate.png",  # .pdf/.svg for vector, .png for raster
    #     dpi=300,
    # )
    common_vars = list(set(trn.columns) & set(syn.columns))
    selected_vars = select_vars_by_missingness(trn, syn, common_vars, min_rows=100)
    plot_pca_kde(trn, syn, variables=selected_vars, save_path="exp_lou/pca_kde.png")
    